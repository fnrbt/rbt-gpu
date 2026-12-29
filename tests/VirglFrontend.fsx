// Replays two Mesa captures through the VirGL frontend, Render and two devices.
// tests/VirglState.fsx covers resource, transfer and state edge cases.
// Build src/Frontends, src/Software and src/Render (Debug) first. Requires libvirglrenderer.so.1. No VM required.
// EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 dotnet fsi --exec tests/VirglFrontend.fsx
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#r "../src/Render/bin/Debug/net10.0/Rbt.Gpu.Render.dll"
#r "../src/Frontends/bin/Debug/net10.0/Rbt.Gpu.Frontends.dll"
#r "../src/Software/bin/Debug/net10.0/Rbt.Gpu.Software.dll"
#load "../src/Backends/Virgl.fs"
#load "../src/Backends/VirglDevice.fs"
#load "../src/Backends/VirglGpu1.fs"
#load "VirglFrontendHost.fsx"

open System
open System.Collections.Generic
open System.IO
open System.Text
open System.Text.Json
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Render

type Context = Rbt.Gpu.Frontends.Virgl.Context

let ensure label condition = if not condition then failwith label
let ok label = function Ok value -> value | Error message -> failwithf "%s: %s" label message
let rejected label (result: Result<unit, string>) = ensure (label + " was accepted") (Result.isError result)

// --- guest fixtures -------------------------------------------------------------

/// Numeric fields are in the argument order of the matching Context method.
type GuestEvent =
    | Create of uint32[]
    | Put of uint32[] * byte[]
    | Submit of uint32[]
    | Unref of uint32

/// Rgba is what glReadPixels returned: RGBA8, bottom row first.
type Fixture = { Name: string; Width: int; Target: uint32; Events: GuestEvent[]; Rgba: byte[] }

let loadFixture name : Fixture =
    use document = JsonDocument.Parse(File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "virgl-input", name)))
    let hex (element: JsonElement) (field: string) = Convert.FromHexString(element.GetProperty(field).GetString())
    let numbers (element: JsonElement) (fields: string[]) =
        fields |> Array.map (fun field -> element.GetProperty(field).GetUInt32())
    let event (element: JsonElement) =
        match element.GetProperty("op").GetString() with
        | "create" ->
            Create(numbers element [| "handle"; "target"; "format"; "bind"; "width"; "height"; "depth"
                                      "array_size"; "last_level"; "nr_samples"; "flags" |])
        | "put" ->
            Put(numbers element [| "handle"; "level"; "x"; "y"; "z"; "width"; "height"; "depth"
                                   "stride"; "layer_stride" |], hex element "data")
        | "submit" ->
            let bytes = hex element "data"
            Submit(Array.init (bytes.Length / 4) (fun i -> BitConverter.ToUInt32(bytes, 4 * i)))
        | "unref" -> Unref(element.GetProperty("handle").GetUInt32())
        | op -> failwithf "Unknown fixture event %s" op
    let root = document.RootElement
    { Name = name
      Width = root.GetProperty("width").GetInt32()
      Target = root.GetProperty("target").GetUInt32()
      Events = [| for element in root.GetProperty("events").EnumerateArray() do yield event element |]
      Rgba = hex root "rgba" }

let streams (fixture: Fixture) = [ for event in fixture.Events do match event with Submit words -> yield words | _ -> () ]

/// Fields and data of the only transfer, which fills the vertex buffer.
let vertexPut (fixture: Fixture) =
    match fixture.Events |> Array.choose (function Put(fields, data) -> Some(fields, data) | _ -> Option.None) with
    | [| put |] -> put
    | puts -> failwithf "%s has %d transfers, expected 1" fixture.Name puts.Length

let attempt (ctx: Context) event : Result<unit, string> =
    match event with
    | Create f -> ctx.CreateResource(f.[0], f.[1], f.[2], f.[3], f.[4], f.[5], f.[6], f.[7], f.[8], f.[9], f.[10])
    | Put(f, data) -> ctx.TransferWrite(f.[0], f.[1], f.[2], f.[3], f.[4], f.[5], f.[6], f.[7], f.[8], f.[9], data)
    | Submit words -> ctx.Submit words
    | Unref handle -> ctx.DestroyResource handle

let apply (ctx: Context) event = attempt ctx event |> ok "Guest event"

/// Exact bytes in exact order: no channel, row or alpha normalization.
let assertPixels label (fixture: Fixture) (expected: byte[]) (actual: byte[]) =
    ensure (sprintf "%s: got %d bytes, expected %d" label actual.Length expected.Length) (actual.Length = expected.Length)
    let wrong = [| for i in 0 .. expected.Length - 1 do if expected.[i] <> actual.[i] then yield i |]
    if wrong.Length > 0 then
        let i = wrong.[0]
        failwithf "%s: %d bytes differ, first at x=%d row=%d channel=%d: expected %d, got %d"
            label wrong.Length (i / 4 % fixture.Width) (i / 4 / fixture.Width) (i % 4) expected.[i] actual.[i]

/// Read the fixture's target back and compare all of it.
let shows (ctx: Context) (fixture: Fixture) label expected =
    ctx.Readback fixture.Target |> ok label |> assertPixels label fixture expected

let red, green, blue = [| 255uy; 0uy; 0uy; 255uy |], [| 0uy; 255uy; 0uy; 255uy |], [| 0uy; 0uy; 255uy; 255uy |]

/// Pixels that are not background.
let covered (rgba: byte[]) = rgba |> Array.chunkBySize 4 |> Array.filter (fun pixel -> pixel <> blue) |> Array.length

/// The reference image with the pixels of every row reversed, colors unchanged.
let mirror (fixture: Fixture) : byte[] =
    fixture.Rgba
    |> Array.chunkBySize 4
    |> Array.chunkBySize fixture.Width
    |> Array.collect Array.rev
    |> Array.collect id

/// The second capture is the first one mirrored horizontally, with green for red.
let assertPair (first: Fixture) (second: Fixture) =
    let a, b = Array.chunkBySize 4 first.Rgba, Array.chunkBySize 4 second.Rgba
    ensure "First capture is not a red triangle on blue" (set a = set [ red; blue ])
    let mirrored =
        mirror first
        |> Array.chunkBySize 4
        |> Array.map (fun pixel -> if pixel = red then green else pixel)
    ensure "Second capture is not the first one mirrored in green" (first.Width = second.Width && b = mirrored)
    ensure "Mirroring does not change the coverage" (Array.exists2 (fun p q -> p = blue && q <> blue) a b)

// --- Render evidence --------------------------------------------------------------

/// What one Render draw consumes: its fragment shader as canonical RGIR, and the
/// contents of every grant written to its vertex buffers.
type DrawInputs = { Fragment: byte[]; Grants: byte[][] }

/// Runs on the ring's worker. Read Draws only after a synchronous client call.
type Trace() =
    let shaders = Dictionary<uint64, byte[]>()
    let pipelines = Dictionary<uint64, RenderPipelineDescriptor>()
    let uploads = Dictionary<uint64, ResizeArray<byte[]>>()
    let vertexBuffers = Dictionary<uint32, uint64>()
    let mutable pipeline = 0UL
    let mutable work = 0
    let draws = ResizeArray<DrawInputs>()

    let grantsOf (buffer: uint64) =
        match uploads.TryGetValue buffer with
        | true, grants -> grants
        | _ ->
            let grants = ResizeArray<byte[]>()
            uploads.Add(buffer, grants)
            grants

    let draw count instances =
        if count > 0u && instances > 0u then
            let p = pipelines.[pipeline]
            let fragment =
                match p.FragmentShader with
                | Some shader -> shaders.[shader.Id]
                | Option.None -> Array.empty
            let grants = [| for slot in 0 .. p.VertexBuffers.Length - 1 do yield! grantsOf vertexBuffers.[uint32 slot] |]
            draws.Add { Fragment = fragment; Grants = grants }

    member _.Draws = draws
    /// Commands so far, except the WaitIdle that synchronizes with the worker.
    member _.Work = work

    member _.Record(batch: Protocol.Batch) =
        for command in Codec.decode batch.Commands |> ok "Render batch" do
            work <- work + (match command with Protocol.Command.WaitIdle -> 0 | _ -> 1)
            match command with
            | Protocol.Command.CreateShaderModule(shader, { Source = IrKernel kernel }) ->
                shaders.[shader.Id] <- Gpu.IrBinary.encode kernel
            | Protocol.Command.CreateRenderPipeline(p, descriptor) -> pipelines.[p.Id] <- descriptor
            | Protocol.Command.WriteBuffer(buffer, _, grant) -> (grantsOf buffer.Id).Add(batch.Grants.[grant])
            | Protocol.Command.CopyBufferToBuffer(source, _, target, _, _) ->
                (grantsOf target.Id).AddRange(grantsOf source.Id)
            | Protocol.Command.BeginRenderPass _ -> vertexBuffers.Clear()
            | Protocol.Command.SetRenderPipeline p -> pipeline <- p.Id
            | Protocol.Command.SetVertexBuffer(slot, buffer, _) -> vertexBuffers.[slot] <- buffer.Id
            | Protocol.Command.Draw(count, instances, _, _) -> draw count instances
            | Protocol.Command.DrawIndexed(count, instances, _, _, _) -> draw count instances
            | _ -> ()

// --- native evidence ----------------------------------------------------------------

let packets words = decodeAndValidateStream words |> ok "VirGL stream"

let hasDraw (words: uint32[]) =
    packets words |> List.exists (fun p ->
        p.Cmd = ContextCmd.DrawVbo && words.[p.Offset + 2] > 0u && words.[p.Offset + 5] > 0u)

/// Stage and TGSI text, without padding, of each shader a stream creates.
let shadersIn (words: uint32[]) =
    packets words
    |> List.filter (fun p -> p.Cmd = ContextCmd.CreateObject && p.ObjType = ObjectType.Shader)
    |> List.map (fun p ->
        let text = Array.zeroCreate<byte> (4 * (p.PayloadLen - 5))
        Buffer.BlockCopy(words, 4 * (p.Offset + 6), text, 0, text.Length)
        words.[p.Offset + 2], Encoding.ASCII.GetString(text).Split('\000').[0])

let bothStages = set [ Pipe.ShaderVertex; Pipe.ShaderFragment ]
let stagesOf shaders = shaders |> List.map fst |> Set.ofList

/// Only shader bodies tell a passthrough apart: a recompiled stream can legitimately
/// contain the same DRAW_VBO, and other packets, as the guest's.
let passedThrough (guest: uint32[] list) (backend: uint32[] list) =
    let guestShaders = List.collect shadersIn guest
    backend |> List.collect shadersIn |> List.filter (fun shader -> List.contains shader guestShaders) |> stagesOf

let assertTranslated (fixture: Fixture) (observed: ResizeArray<uint32[] * byte[]>) =
    let guest = streams fixture
    ensure "Guest never draws" (List.exists hasDraw guest)
    // The check must catch both raw guest shaders, or passing it means nothing.
    ensure "Passthrough check misses a raw guest shader" (passedThrough guest guest = bothStages)
    ensure "Backend received a raw guest shader" (passedThrough guest (observed |> Seq.map fst |> List.ofSeq)).IsEmpty

/// Check the submissions observed since the last call, of which the last draw must have
/// produced the expected image. Returns a summary.
let assertNative (fixture: Fixture) (observed: ResizeArray<uint32[] * byte[]>) label (expected: byte[]) =
    assertTranslated fixture observed
    let draws = observed |> Seq.filter (fun (words, _) -> hasDraw words) |> Array.ofSeq
    observed.Clear()
    match Array.tryLast draws with
    | Option.None -> failwithf "%s: no native submission draws" label
    | Some(words, pixels) ->
        ensure "Native draw lacks its own vertex or fragment shader" (stagesOf (shadersIn words) = bothStages)
        assertPixels (label + ", raw native readback") fixture expected pixels
        sprintf "; native: %d drawing submission(s), 0 of %d bytes differ" draws.Length pixels.Length

// --- rejected streams -----------------------------------------------------------------

let encode (build: VirglCommandBuffer -> unit) =
    let commands = VirglCommandBuffer()
    build commands
    commands.ToArray()

/// Malformed, malformed, and well-formed but unsupported.
let invalidSuffixes =
    [ "CLEAR without its payload", [| virglCmd0 ContextCmd.Clear 0 8 |]
      "unknown opcode", [| virglCmd0 0xFF 0 0 |]
      "compute dispatch", encode (fun c -> c.LaunchGrid(1u, 1u, 1u, 1u, 1u, 1u)) ]

/// Neither a guest stream nor a clear of the finished image may have any effect if
/// something invalid follows it.
let assertAtomic (client: IGpuDevice) (fixture: Fixture) =
    use ctx = new Context(client)
    let shows = shows ctx fixture
    for event in fixture.Events do
        match event with
        | Submit words ->
            for label, suffix in invalidSuffixes do
                ctx.Submit(Array.append words suffix) |> rejected ("Guest stream with " + label)
        | _ -> ()
        apply ctx event // Fails if a rejected copy left objects behind.
    shows "After rejected guest streams" fixture.Rgba

    let surface = 0x7FFF0001u
    let paintWhite =
        encode (fun c ->
            c.CreateSurface(surface, fixture.Target, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u)
            c.SetFramebufferState(0u, [| surface |])
            c.Clear(Pipe.ClearColor0, 1.f, 1.f, 1.f, 1.f, 1.0, 0u))
    for label, suffix in invalidSuffixes do
        ctx.Submit(Array.append paintWhite suffix) |> rejected ("Clear with " + label)
        shows ("After clear with " + label) fixture.Rgba
    // Only the suffixes were at fault, and the clear is visible when it does run.
    ctx.Submit paintWhite |> ok "Clear alone"
    shows "After clear alone" (Array.create fixture.Rgba.Length 255uy)

/// The only packet of this kind in the capture, verbatim and with its header.
let capturedPacket (fixture: Fixture) command =
    match [ for words in streams fixture do
                for p in packets words do
                    if p.Cmd = command then yield words.[p.Offset .. p.Offset + p.PayloadLen] ] with
    | [ packet ] -> packet
    | found -> failwithf "%s has %d packets of command %d, expected 1" fixture.Name found.Length command

/// The same stream, but the last MOV, which is the fragment shader's, is a TEX.
let withUnsupportedOpcode (words: uint32[]) =
    let bytes = Array.zeroCreate<byte> (4 * words.Length)
    Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length)
    let at = Encoding.Latin1.GetString(bytes).LastIndexOf(" MOV ", StringComparison.Ordinal)
    ensure "Guest stream has no MOV" (at >= 0)
    Encoding.ASCII.GetBytes(" TEX ").CopyTo(bytes, at)
    let changed = Array.zeroCreate<uint32> words.Length
    Buffer.BlockCopy(bytes, 0, changed, 0, bytes.Length)
    let expected =
        shadersIn words |> List.map (fun (stage, text) ->
            stage, (if stage = Pipe.ShaderFragment then text.Replace(" MOV ", " TEX ") else text))
    ensure "TEX is not the only change to the guest's shaders" (shadersIn changed = expected && expected <> shadersIn words)
    changed

/// Before a guest event is applied, its unsupported variant must be refused without any
/// Render command. The event itself then reuses the same resource, sub-context and object IDs.
let assertRefusedVariant (ctx: Context) (work: unit -> int) (fixture: Fixture) event =
    let refused label (reason: string) variant =
        let before = work ()
        match attempt ctx variant with
        | Error message when message.Contains(reason, StringComparison.Ordinal) -> ()
        | result -> failwithf "%s: expected Error containing '%s', got %A" label reason result
        ensure (label + " reached Render") (work () = before)
    match event with
    | Create f when f.[1] = Pipe.Buffer ->
        refused "4 MiB + 1 byte vertex buffer" "too large" (Create(Array.updateAt 4 4194305u f))
    | Create f ->
        refused "4097x1 texture" "too large" (Create(f |> Array.updateAt 4 4097u |> Array.updateAt 5 1u))
    | Submit words ->
        refused "guest stream with TEX" "unsupported instruction" (Submit(withUnsupportedOpcode words))
        // Draws if the refused stream left its sub-context current with bindings.
        ctx.Submit(capturedPacket fixture ContextCmd.DrawVbo) |> rejected "Draw after guest stream with TEX"
    | _ -> ()

// --- live vertex buffer -----------------------------------------------------------------

/// Change only the vertex buffer of a context that has just drawn the fixture. Every draw
/// is the captured CLEAR and DRAW_VBO alone, so it uses the shaders and bindings left behind.
/// draws counts the Render draws so far; observe checks and reports the image of a new one.
let assertLiveVertices (ctx: Context) (draws: unit -> int) (observe: string -> byte[] -> unit)
                       (fixture: Fixture) (other: Fixture) =
    let clear = capturedPacket fixture ContextCmd.Clear
    let draw = capturedPacket fixture ContextCmd.DrawVbo
    let fields, original = vertexPut fixture
    let mirrored = mirror fixture
    let redraw label expected =
        let before = draws ()
        ctx.Submit(Array.append clear draw) |> ok label
        observe label expected
        ensure (label + ": expected exactly one Render draw") (draws () = before + 1)
    /// The image is the mirrored one whenever something is refused.
    let refused label (action: unit -> Result<unit, string>) =
        let before = draws ()
        match action () with
        | Ok() -> failwithf "%s was accepted" label
        | Error reason ->
            shows ctx fixture ("After " + label) mirrored
            ensure (label + " reached Render as a draw") (draws () = before)
            printfn "  refused %s (%s), image unchanged" label reason

    let upload = Array.copy (snd (vertexPut other))
    apply ctx (Put(fields, upload))
    Array.fill upload 0 upload.Length 0uy // The transfer must have taken a snapshot.
    redraw "replaced vertices" mirrored

    // Any byte this wrote would distort the next draw. Clearing first proves that one ran.
    refused "transfer one byte past the end" (fun () ->
        attempt ctx (Put(Array.updateAt 2 (fields.[2] + 1u) fields, original)))
    ctx.Submit clear |> ok "Captured clear"
    shows ctx fixture "Captured clear" (Array.init mirrored.Length (fun i -> blue.[i % 4]))
    redraw "vertices after refused transfer" mirrored

    // Word 1 is the first vertex. The clear would erase the triangle if it ran.
    for label, first in [ "clear and draw past the vertex buffer", 1u
                          "clear and draw past uint32", UInt32.MaxValue ] do
        refused label (fun () -> ctx.Submit(Array.append clear (Array.updateAt 1 first draw)))

    // The same ID, size and original contents, but not the buffer that was bound.
    let handle = fields.[0]
    let create = fixture.Events |> Array.find (function Create f -> f.[0] = handle | _ -> false)
    for event in [ Unref handle; create; Put(fields, original) ] do apply ctx event
    refused "clear and draw with a stale vertex binding" (fun () -> ctx.Submit(Array.append clear draw))
    ctx.Submit(capturedPacket fixture ContextCmd.SetVertexBuffers) |> ok "Captured vertex binding"
    redraw "recreated and rebound vertices" fixture.Rgba

// --- cases ------------------------------------------------------------------------------

/// Owns device. Calls inspect after each draw it reports, first when nothing but the
/// capture has run. With another fixture, also tests replacing the vertices by its own.
/// The result describes only the captured draw.
let run name (device: IGpuDevice) (inspect: string -> byte[] -> string) (other: Fixture option) (fixture: Fixture) : DrawInputs =
    let trace = Trace()
    use connection = new Provider.Connection(device)
    let execute (batch: Protocol.Batch) =
        trace.Record batch
        connection.Execute batch
    use ring = new Transport.Ring(4, execute)
    use client = Client.create (ring :> Protocol.ITransport)
    let captured () =
        use ctx = new Context(client)
        let observe label expected =
            shows ctx fixture label expected
            client.WaitIdle() // The worker is done with the trace, and with anything inspect reads.
            let native = inspect label expected
            printfn "%s %s, %s: %d pixels covered, 0 of %d bytes differ%s"
                name fixture.Name label (covered expected) expected.Length native
        let work () =
            client.WaitIdle()
            trace.Work
        for event in fixture.Events do
            assertRefusedVariant ctx work fixture event
            apply ctx event
        observe "captured draw" fixture.Rgba
        let drawn =
            match Seq.tryLast trace.Draws with
            | Some drawn -> drawn
            | Option.None -> failwith "Render stream never draws"
        ensure "Render draw has no fragment shader" (drawn.Fragment.Length > 0)
        ensure "Render draw has no granted vertex input" (drawn.Grants.Length > 0)
        let draws () =
            client.WaitIdle()
            trace.Draws.Count
        other |> Option.iter (assertLiveVertices ctx draws observe fixture)
        drawn
    let drawn = captured ()
    assertAtomic client fixture
    drawn

let software other fixture =
    run "Software" (Rbt.Gpu.Software.SoftwareDevice.create () |> ok "Software device") (fun _ _ -> "") other fixture

let virgl other fixture =
    let observed = ResizeArray<uint32[] * byte[]>()
    let device = VirglFrontendHost.device (fun words pixels -> observed.Add((words, pixels)))
    let drawn = run "VirGL" device (assertNative fixture observed) other fixture
    assertTranslated fixture observed // Whatever ran after the last inspected draw.
    drawn

let triangle, alternate = loadFixture "triangle.json", loadFixture "triangle-alt.json"
assertPair triangle alternate
for fixture in [ triangle; alternate ] do
    printfn "Fixture %s: %dx%d RGBA8, %d vertex bytes, %d stream words"
        fixture.Name fixture.Width (fixture.Rgba.Length / 4 / fixture.Width)
        (snd (vertexPut fixture)).Length (streams fixture |> List.sumBy Array.length)

// Both devices run, so one failure cannot hide the other.
let failures =
    [ "Software", software; "VirGL", virgl ]
    |> List.filter (fun (name, render) ->
        try
            let first, second = render (Some alternate) triangle, render Option.None alternate
            ensure "Captures drew with the same vertex grants" (first.Grants <> second.Grants)
            ensure "Captures drew with the same fragment RGIR" (first.Fragment <> second.Fragment)
            printfn "PASS: %s" name
            false
        with error ->
            eprintfn "FAIL: %s: %O" name error
            true)

if not failures.IsEmpty then exit 1
