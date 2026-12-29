// Drives tests/VirglWorkerHost.fsx as a real child process over its VGW1 pipe protocol:
// framing, sequencing, generations, rollback, readback, presentation, leases and faults.
//
//   EGL_PLATFORM=surfaceless VIRGL_REQUIRE_RENDERER=<GL_RENDERER substring> \
//     dotnet fsi --exec tests/VirglWorker.fsx -- <dir of VirglHost.fsx> <dir of Rbt.Gpu.VirglWorker.dll>
//
// Everything on the wire is built and decoded here from raw little-endian words, sharing
// no code with the host. Expected images come from the captures in tests/virgl-input.

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.Diagnostics
open System.IO
open System.Text.Json
open System.Text.RegularExpressions
open System.Threading
open System.Threading.Tasks

let ensure label condition = if not condition then failwith label

// --- wire -----------------------------------------------------------------------

let Open = 1u
let Attach = 2u
let Write = 3u
let Submit = 4u
let Read = 5u
let Detach = 6u
let Close = 7u
let Present = 8u

let wire (values: uint32 list) : byte[] =
    [| for v in values do
        yield byte v
        yield byte (v >>> 8)
        yield byte (v >>> 16)
        yield byte (v >>> 24) |]

let word (bytes: byte[]) index = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan<byte>(bytes, 4 * index, 4))

type Request =
    { Op: uint32; Epoch: uint32; Seq: uint32; Ctx: uint32; Id: uint32; Gen: uint32; Payload: byte[] }

let header (r: Request) = [ 0x31574756u; r.Op; r.Epoch; r.Seq; r.Ctx; r.Id; r.Gen ]

// --- host process -----------------------------------------------------------------

type Presented = { Lease: uint32; Width: uint32; Height: uint32; Rgba: string }

/// With failRelease, the first lease release reports a failure to the worker.
type Host(scripts: string, worker: string, failRelease: bool) =
    let info = ProcessStartInfo("dotnet", UseShellExecute = false)
    do
        info.Environment.["VIRGL_WORKER_FAIL_RELEASE"] <- (if failRelease then "1" else "0")
        info.RedirectStandardInput <- true
        info.RedirectStandardOutput <- true
        info.RedirectStandardError <- true
        for argument in [ "fsi"; "-I:" + scripts; "-I:" + worker; "--exec"
                          Path.Combine(__SOURCE_DIRECTORY__, "VirglWorkerHost.fsx") ] do
            info.ArgumentList.Add argument
    let child = Process.Start info
    let input, output = child.StandardInput.BaseStream, child.StandardOutput.BaseStream
    let kill () = try child.Kill true with _ -> ()

    // Killing the child also ends any pipe read or write that is blocked on it.
    let mutable timedOut = false
    let watchdog =
        new Timer((fun _ ->
            timedOut <- true
            kill ()), null, 180000, Timeout.Infinite)

    let log = ResizeArray<string>()
    let drain =
        Task.Run(Action(fun () ->
            let mutable line = child.StandardError.ReadLine()
            while not (isNull line) do
                let current = line
                lock log (fun () ->
                    log.Add current
                    Monitor.PulseAll log)
                line <- child.StandardError.ReadLine()))

    let parse (line: string) : Presented option =
        if not (line.StartsWith("PRESENT", StringComparison.Ordinal)) then None
        else
            let found = Regex.Match(line, @"\APRESENT lease=([0-9]+) width=([0-9]+) height=([0-9]+) rgba=([0-9a-f]+)\z")
            ensure "Malformed PRESENT line on stderr" found.Success
            let number (group: int) = UInt32.Parse(found.Groups.[group].Value)
            Some { Lease = number 1; Width = number 2; Height = number 3; Rgba = found.Groups.[4].Value }

    let parseRelease (line: string) : uint32 option =
        let found = Regex.Match(line, @"\ARELEASE lease=([0-9]+)\z")
        if found.Success then Some(UInt32.Parse(found.Groups.[1].Value)) else None

    /// The first match on stderr, which may lag behind the reply.
    let await (label: string) (pick: string -> 'T option) : 'T =
        let clock = Stopwatch.StartNew()
        lock log (fun () ->
            let rec wait () =
                match log |> Seq.tryPick pick with
                | Some found -> found
                | None ->
                    let left = 10000 - int clock.ElapsedMilliseconds
                    ensure ("No " + label) (left > 0)
                    Monitor.Wait(log, left) |> ignore
                    wait ()
            wait ())

    let receive count =
        let bytes = Array.zeroCreate<byte> count
        try output.ReadExactly(bytes, 0, count)
        with :? EndOfStreamException ->
            failwith (if timedOut then "Host timed out" else "Host closed stdout instead of replying")
        bytes

    /// Send one request and return the status and result of its reply.
    member _.Exchange(r: Request) : uint32 * byte[] =
        let body = Array.append (wire (header r @ [ uint32 r.Payload.Length ])) r.Payload
        input.Write(ReadOnlySpan<byte>(Array.append (wire [ uint32 body.Length ]) body))
        input.Flush()
        let count = word (receive 4) 0
        ensure (sprintf "Reply of %d bytes; is something else writing to stdout?" count) (count >= 36u && count <= 1048576u)
        let reply = receive (int count)
        ensure "Reply does not echo its request" ([ for i in 0 .. 6 -> word reply i ] = header r)
        ensure "Reply payload length does not match its frame" (word reply 7 = count - 32u)
        let status, result = word reply 8, reply.[36..]
        ensure (sprintf "Unknown reply status %d" status) (status <= 2u)
        ensure "Failed request returned a result" (status = 0u || result.Length = 0)
        status, result

    /// The snapshot the host reported for a lease.
    member _.Presented(lease: uint32) : Presented =
        await (sprintf "PRESENT line for lease %d" lease) (fun line ->
            parse line |> Option.filter (fun shown -> shown.Lease = lease))

    /// The host must have dropped the lease's image, without any further request.
    member _.Released(lease: uint32) : unit =
        await (sprintf "RELEASE line for lease %d" lease) (fun line ->
            if parseRelease line = Some lease then Some() else None)

    /// End of input must end the host cleanly, with each lease released exactly once.
    /// Returns every PRESENT line.
    member _.Finish() : Presented list =
        child.StandardInput.Close()
        let trailing = output.ReadByte() // Until end of file, or the watchdog.
        ensure "Host timed out" (not timedOut)
        ensure "Host wrote more than its replies to stdout" (trailing = -1)
        ensure "Host did not exit after end of input" (child.WaitForExit 30000)
        ensure (sprintf "Host exited with status %d" child.ExitCode) (child.ExitCode = 0)
        ensure "Host stderr did not end" (drain.Wait 10000)
        lock log (fun () ->
            let presented = log |> Seq.choose parse |> List.ofSeq
            let released = log |> Seq.choose parseRelease |> List.ofSeq
            ensure "Leases were not each released exactly once"
                (List.sort released = List.sort [ for shown in presented -> shown.Lease ])
            presented)

    interface IDisposable with
        member _.Dispose() =
            watchdog.Dispose()
            if not child.HasExited then kill ()
            let ended = child.WaitForExit 10000
            let drained = try drain.Wait 10000 with _ -> false
            lock log (fun () ->
                for line in log do
                    eprintfn "host: %s" (if line.Length > 200 then line.Substring(0, 80) + "..." else line))
            if not (ended && drained) then eprintfn "host: cleanup did not complete"
            child.Dispose()

/// One epoch. Every request sent through Ok or Refused consumes a sequence number, so each
/// also checks that the host counted the ones before it in the same way.
type Session(host: Host, epoch: uint32, firstGeneration: uint32) =
    let mutable seq = 1u
    let mutable generation = firstGeneration
    let live = Dictionary<uint32, uint32>()

    let send label op id gen payload =
        let status, result =
            host.Exchange { Op = op; Epoch = epoch; Seq = seq; Ctx = 7u; Id = id; Gen = gen; Payload = payload }
        seq <- seq + 1u
        ensure (sprintf "%s was terminal" label) (status <> 2u)
        status, result

    /// The next request, for a caller to alter and pass to Ignored.
    member _.Next op id gen payload : Request =
        { Op = op; Epoch = epoch; Seq = seq; Ctx = 7u; Id = id; Gen = gen; Payload = payload }

    /// Must be refused without consuming a sequence number.
    member _.Ignored label (request: Request) =
        ensure (label + " was not refused as invalid") (fst (host.Exchange request) = 1u)

    member _.Ok label op id gen payload : byte[] =
        let status, result = send label op id gen payload
        ensure (label + " was refused") (status = 0u)
        result

    member this.Done label op id gen payload =
        ensure (label + " returned a result") ((this.Ok label op id gen payload).Length = 0)

    member _.Refused label op id gen payload =
        ensure (label + " was accepted") (fst (send label op id gen payload) = 1u)

    member _.Gen id = live.[id]
    member _.NextGeneration = generation

    /// Attach with a new generation, which an attach of the wrong length must not use up.
    member this.Attach(id: uint32, description: uint32 list, data: byte[]) =
        let wrong = if data.Length = 0 then [| 1uy |] else data.[1..]
        this.Refused "ATTACH with the wrong length" Attach id generation (Array.append (wire description) wrong)
        this.Done "ATTACH" Attach id generation (Array.append (wire description) data)
        live.[id] <- generation
        generation <- generation + 1u

// --- captures ---------------------------------------------------------------------

type Event =
    | Create of uint32 * uint32 list
    | Put of uint32 * uint32 list * byte[]
    | Stream of byte[]

type Capture = { Width: uint32; Height: uint32; Target: uint32; Events: Event list; Rgba: byte[] }

let load name : Capture =
    use document = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "virgl-input", name)))
    let number (e: JsonElement) (field: string) = e.GetProperty(field).GetUInt32()
    let hex (e: JsonElement) (field: string) = Convert.FromHexString(e.GetProperty(field).GetString())
    let event (e: JsonElement) =
        match e.GetProperty("op").GetString() with
        | "create" ->
            Create(number e "handle", [ "target"; "format"; "bind"; "width"; "height"; "depth"; "array_size"
                                        "last_level"; "nr_samples"; "flags" ] |> List.map (number e))
        | "put" ->
            ensure "Captured transfer is not a plain 2D box"
                (List.map (number e) [ "level"; "z"; "depth"; "layer_stride" ] = [ 0u; 0u; 1u; 0u ])
            let data = hex e "data"
            ensure "Captured transfer is not tightly packed" (uint32 data.Length = number e "stride" * number e "height")
            Put(number e "handle", List.map (number e) [ "x"; "y"; "width"; "height" ], data)
        | "submit" -> Stream(hex e "data")
        | op -> failwithf "Unknown capture event %s" op
    let root = document.RootElement
    { Width = number root "width"; Height = number root "height"; Target = number root "target"
      Events = [ for e in root.GetProperty("events").EnumerateArray() -> event e ]; Rgba = hex root "rgba" }

/// Replay a capture. Its uploads, which all fill a resource, are either sent as writes to
/// zeroed resources or as the snapshots that the resources are attached with.
let replay (s: Session) snapshots (capture: Capture) =
    for event in capture.Events do
        match event with
        | Create(id, description) ->
            let upload = capture.Events |> List.tryPick (function Put(at, _, data) when at = id -> Some data | _ -> None)
            s.Attach(id, description, (if snapshots then defaultArg upload [||] else [||]))
        | Put(id, box, data) ->
            if not snapshots then s.Done "Captured WRITE" Write id (s.Gen id) (Array.append (wire box) data)
        | Stream data ->
            ensure "Captured SUBMIT did not report exactly its target"
                (s.Ok "Captured SUBMIT" Submit 0u 0u data = wire [ capture.Target; s.Gen capture.Target ])

/// The descriptor that a capture creates a resource with.
let describe (capture: Capture) id : uint32 list =
    capture.Events |> List.pick (function Create(at, description) when at = id -> Some description | _ -> None)

// --- test ---------------------------------------------------------------------------

/// A failed lease release ends the epoch, but neither leaks nor affects the next epoch.
let runFault scripts worker =
    let capture = load "window.json"
    let target = capture.Target
    use host = new Host(scripts, worker, true)
    let present (s: Session) id =
        let lease = word (s.Ok "PRESENT before the fault" Present id (s.Gen id) [||]) 0
        host.Presented lease

    let s = Session(host, 1u, 1u)
    s.Done "OPEN" Open 0u 0u [||]
    replay s false capture
    let shown = present s target
    ensure "Snapshot before the fault is wrong" (Convert.FromHexString shown.Rgba = capture.Rgba)

    // A second lease, of contents that were only ever uploaded. Ending the epoch must release it.
    let extra = 1u + List.max [ for event in capture.Events do match event with Create(id, _) -> id | _ -> 0u ]
    let pattern = Array.init capture.Rgba.Length (fun i -> byte (5 + 73 * i))
    s.Attach(extra, describe capture target, pattern)
    ensure "READ of an upload is wrong" (s.Ok "READ of an upload" Read extra (s.Gen extra) [||] = pattern)
    let other = present s extra
    ensure "Snapshot of an upload is wrong" (Convert.FromHexString other.Rgba = pattern)

    let pixel = Array.append (wire [ 0u; 0u; 1u; 1u ]) (Array.create 4 255uy)
    let terminal label request = ensure (label + " was not terminal") (fst (host.Exchange request) = 2u)
    let write = s.Next Write target (s.Gen target) pixel
    terminal "WRITE with a failed release" write
    host.Released shown.Lease
    host.Released other.Lease
    terminal "Repeated WRITE" write
    terminal "READ after the fault" (s.Next Read target (s.Gen target) [||])
    terminal "CLOSE after the fault" (s.Next Close 0u 0u [||])
    terminal "OPEN of the failed epoch" { s.Next Open 0u 0u [||] with Seq = 1u }
    s.Ignored "Another context after the fault" { write with Ctx = 8u }

    let next = Session(host, 2u, 1u)
    next.Done "OPEN after the fault" Open 0u 0u [||]
    replay next true capture
    ensure "READ after the fault is wrong" (next.Ok "READ in the next epoch" Read target (next.Gen target) [||] = capture.Rgba)
    next.Done "CLOSE of the next epoch" Close 0u 0u [||]
    ensure "Fault test presented an unexpected number of images" ((host.Finish()).Length = 2)

let run scripts worker =
    let first, second = load "window.json", load "window-alt.json"
    let target, width = first.Target, int first.Width
    ensure "Captures cannot be told apart, or do not share a target"
        (first.Rgba <> second.Rgba && (first.Target, first.Width, first.Height) = (second.Target, second.Width, second.Height))
    use host = new Host(scripts, worker, false)

    let same label (expected: byte[]) (actual: byte[]) =
        ensure (sprintf "%s: %d bytes, expected %d" label actual.Length expected.Length) (actual.Length = expected.Length)
        match Seq.tryFind (fun i -> expected.[i] <> actual.[i]) (seq { 0 .. expected.Length - 1 }) with
        | Some i ->
            failwithf "%s: x=%d row=%d channel=%d is %d, expected %d"
                label (i / 4 % width) (i / 4 / width) (i % 4) actual.[i] expected.[i]
        | None -> ()

    /// Every lease so far with its pixels. Leases must stay unique across epochs too.
    let leases = Dictionary<uint32, byte[]>()

    /// READ and PRESENT the target. Returns the lease.
    let observe (s: Session) label expected =
        s.Ok (label + " READ") Read target (s.Gen target) [||] |> same (label + " READ") expected
        let result = s.Ok (label + " PRESENT") Present target (s.Gen target) [||]
        ensure (label + ": PRESENT result has the wrong length") (result.Length = 12)
        let lease = word result 0
        ensure (label + ": PRESENT has the wrong size") ((word result 1, word result 2) = (first.Width, first.Height))
        let shown = host.Presented lease
        ensure (label + ": presented snapshot has the wrong size") ((shown.Width, shown.Height) = (first.Width, first.Height))
        same (label + " presented snapshot") expected (Convert.FromHexString shown.Rgba)
        lease
    let changed s label expected =
        let lease = observe s label expected
        ensure (label + ": PRESENT returned a stale lease") (leases.TryAdd(lease, expected))
        lease
    let unchanged s label lease =
        ensure (label + ": lease changed without a mutation") (observe s label leases.[lease] = lease)

    let white = Array.create first.Rgba.Length 255uy
    /// CLEAR of color buffer 0 to opaque white, depth 1 and stencil 0.
    let clear =
        let one = 0x3F800000u
        wire [ 7u ||| (8u <<< 16); 4u; one; one; one; one; 0u; 0x3FF00000u; 0u ]
    let whitePixel = Array.append (wire [ 0u; 0u; 1u; 1u ]) (Array.create 4 255uy)

    // First epoch, with uploads as writes.
    let s = Session(host, 2u, 1u)
    s.Done "OPEN" Open 0u 0u [||]
    replay s false first
    let gen = s.Gen target
    let captured = changed s "First capture" first.Rgba
    unchanged s "Repeated PRESENT" captured

    // Each of these would paint a pixel if it ran, and breaks what follows if it is counted.
    let paint () = s.Next Write target gen whitePixel
    s.Ignored "Stale sequence" { paint () with Seq = (paint ()).Seq - 1u }
    s.Ignored "Skipped sequence" { paint () with Seq = (paint ()).Seq + 1u }
    s.Ignored "Wrong context" { paint () with Ctx = 8u }
    s.Ignored "Old epoch" { paint () with Epoch = 1u }
    unchanged s "After ignored requests" captured

    for label, suffix in [ "unknown command", wire [ 0xFFu ]
                           "truncated CLEAR", clear.[..3]
                           "partial word", [| 0uy |] ] do
        s.Refused ("CLEAR, then " + label) Submit 0u 0u (Array.append clear suffix)
        unchanged s ("After CLEAR, then " + label) captured

    for label, op, payload in
        [ "Unknown operation", 9u, [||]
          "READ with a payload", Read, wire [ 0u ]
          "WRITE missing a byte", Write, whitePixel.[.. whitePixel.Length - 2]
          "WRITE with an extra byte", Write, Array.append whitePixel [| 0uy |]
          "WRITE past the right edge", Write, Array.append (wire [ first.Width; 0u; 1u; 1u ]) whitePixel.[16..] ] do
        s.Refused label op target gen payload
    unchanged s "After refused operations" captured

    // Write over part of the rendered image. The rest of it must survive.
    let x, y, w, h = 5, 7, 3, 2
    let patch = Array.init (4 * w * h) (fun i -> byte (11 + 37 * i))
    let patched = Array.copy first.Rgba
    for row in 0 .. h - 1 do Array.blit patch (4 * w * row) patched (4 * ((y + row) * width + x)) (4 * w)
    let box = wire [ uint32 x; uint32 y; uint32 w; uint32 h ]
    s.Done "Partial WRITE" Write target gen (Array.append box patch)
    host.Released captured
    let written = changed s "Partial WRITE" patched
    unchanged s "Repeated PRESENT after partial WRITE" written

    // The CLEAR that was rolled back above does work alone.
    ensure "CLEAR did not report exactly its target" (s.Ok "CLEAR" Submit 0u 0u clear = wire [ target; gen ])
    host.Released written
    let cleared = changed s "CLEAR" white

    // Reuse the target's ID. Neither its old generation nor its old surface may reach the new one.
    s.Done "DETACH" Detach target gen [||]
    host.Released cleared
    s.Refused "READ after DETACH" Read target gen [||]
    s.Refused "PRESENT after DETACH" Present target gen [||]
    let description = describe first target
    // Valid in all but its generation, which the next ATTACH increases.
    s.Refused "ATTACH of the detached generation" Attach target gen (wire description)
    s.Attach(target, description, [||])
    let blank = changed s "Reused ID" (Array.zeroCreate first.Rgba.Length)
    for label, op, payload in [ "READ", Read, [||]; "PRESENT", Present, [||]
                                "WRITE", Write, whitePixel; "DETACH", Detach, [||] ] do
        s.Refused (label + " of a stale generation") op target gen payload
    s.Refused "CLEAR through a stale surface" Submit 0u 0u clear
    unchanged s "After stale requests" blank

    // Second epoch: the same IDs, with uploads as snapshots.
    let reused = s.Gen target
    s.Done "CLOSE" Close 0u 0u [||]
    host.Released blank
    let late = s.Next Write target reused whitePixel
    s.Ignored "Closed epoch" late
    let next = Session(host, 3u, s.NextGeneration)
    next.Done "Second OPEN" Open 0u 0u [||]
    next.Refused "READ of the previous epoch's resource" Read target reused [||]
    replay next true second
    let alternate = changed next "Second capture" second.Rgba
    next.Ignored "Closed epoch after a new one" late
    // Right in all but its epoch.
    next.Ignored "Closed epoch with current fields" { next.Next Write target (next.Gen target) whitePixel with Epoch = 2u }
    // The last sequence number is out of order here, so it must not end the epoch either.
    next.Ignored "Maximum sequence" { next.Next Write target (next.Gen target) whitePixel with Seq = UInt32.MaxValue }
    unchanged next "After ignored requests in the second epoch" alternate
    next.Done "Second CLOSE" Close 0u 0u [||]
    host.Released alternate

    // Also covers lines printed for repeated leases, which observe does not tell apart.
    for shown in host.Finish() do
        match leases.TryGetValue shown.Lease with
        | true, pixels -> same (sprintf "Lease %d on stderr" shown.Lease) pixels (Convert.FromHexString shown.Rgba)
        | _ -> failwithf "Host presented unknown lease %d" shown.Lease
    leases.Count

let status =
    try
        let variable name = Environment.GetEnvironmentVariable name
        ensure "Set EGL_PLATFORM=surfaceless" (variable "EGL_PLATFORM" = "surfaceless")
        ensure "Set VIRGL_REQUIRE_RENDERER to the hardware renderer" (not (String.IsNullOrWhiteSpace(variable "VIRGL_REQUIRE_RENDERER")))
        ensure "Unset LIBGL_ALWAYS_SOFTWARE" (String.IsNullOrEmpty(variable "LIBGL_ALWAYS_SOFTWARE"))
        match fsi.CommandLineArgs |> Array.skip 1 |> Array.filter (fun argument -> argument <> "--") with
        | [| scripts; worker |] ->
            let scripts, worker = Path.GetFullPath scripts, Path.GetFullPath worker
            for file in [ Path.Combine(scripts, "VirglHost.fsx"); Path.Combine(worker, "Rbt.Gpu.VirglWorker.dll") ] do
                ensure ("Missing " + file) (File.Exists file)
            let count = run scripts worker
            runFault scripts worker
            printfn "PASS: VirGL worker, 2 captures, %d distinct snapshots and a lane fault, all bytes exact" count
            0
        | _ -> failwith "Usage: VirglWorker.fsx -- <dir of VirglHost.fsx> <dir of Rbt.Gpu.VirglWorker.dll>"
    with error ->
        eprintfn "FAIL: VirGL worker: %s" (error.ToString())
        1

exit status
