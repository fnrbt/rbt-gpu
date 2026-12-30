// Serves the VirGL worker over stdin/stdout, rendering with the real libvirglrenderer.
// Requires a hardware GL renderer, VirglHost.fsx and Rbt.Gpu.VirglWorker.dll (plus its dependencies):
//   VIRGL_REQUIRE_RENDERER=<GL_RENDERER substring> dotnet fsi --quiet --exec \
//       -I:<directory of VirglHost.fsx> -I:<directory of Rbt.Gpu.VirglWorker.dll> tests/VirglWorkerHost.fsx
//
// Each request and each reply is a uint32 LE byte count, then that many bytes of VGW1.
// Everything else goes to stderr. The exit code is 0 only if every Render frame succeeded,
// every lane was closed before end of input, the worker released every lease exactly once,
// and nothing leaked.
//
// With VIRGL_WORKER_FAIL_RELEASE=1, the first release the worker asks for reports a failure
// after dropping the image. This is how tests end an epoch by a lane fault.
//
// With VIRGL_WORKER_SCOPED=1, the transport leases geometry within its context. This requires
// a VirglHost.fsx whose callbacks implement and validate geometry leases; there is no fallback.
// Unset or 0 leaves it off, and any other value is refused before the renderer starts.
#load "VirglHost.fsx"
#r "Rbt.Gpu.VirglWorker.dll"

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open System.Runtime.InteropServices
open System.Security.Cryptography

module Codec = Rbt.Gpu.Render.Codec
module Protocol = Rbt.Gpu.Render.Protocol
module Service = Rbt.Gpu.Render.Service
module VirglWorker = Rbt.Gpu.Frontends.VirglWorker

// Reserve stdout for replies before anything can print to it.
let output = Console.OpenStandardOutput()
Console.SetOut Console.Error
let input = Console.OpenStandardInput()

let maxFrameBytes = 16 * 1024 * 1024
let maxCompletions = 16
let maxLoggedPixelBytes = 4096
let softwareRenderers =
    [| "llvmpipe"; "softpipe"; "lavapipe"; "swrast"; "OpenSWR"; "SwiftShader"; "Software Rasterizer" |]

let mutable failures = 0
/// Set when the host itself can't be trusted anymore. No further reply is sent.
let mutable fatal = false

let fail (message: string) =
    failures <- failures + 1
    eprintfn "FAIL %s" message

let failFatally message =
    fatal <- true
    fail message

/// Run a cleanup step. A failure must not keep later steps from running.
let cleanup (label: string) (action: unit -> unit) =
    try action ()
    with error -> failFatally (label + ": " + error.Message)

// --- counters ---------------------------------------------------------------

let mutable renderFrames = 0
let mutable reads = 0
let mutable presents = 0
let mutable shaders = 0
let mutable draws = 0
/// Leases whose native image has not been released yet.
let mutable liveLeases = 0

let printCounters () =
    eprintfn "COUNTERS native=%d rnd1=%d reads=%d presents=%d shaders=%d draws=%d leases=%d failures=%d"
        VirglHost.submissions renderFrames reads presents shaders draws liveLeases failures

/// Count the commands of a frame that the session executed.
let countCommands (serial: uint64) (frame: byte[]) =
    let commands =
        Service.decode serial frame frame.Length
        |> Result.bind (fun struct (batch, _) -> Codec.decode batch.Commands)
    match commands with
    | Error message -> fail (sprintf "Executed frame %d does not decode: %s" serial message)
    | Ok commands ->
        for command in commands do
            match command with
            | Protocol.Command.ReadBuffer _ -> reads <- reads + 1
            | Protocol.Command.CreateShaderModule _ -> shaders <- shaders + 1
            | Protocol.Command.Draw _
            | Protocol.Command.DrawIndexed _ -> draws <- draws + 1
            | _ -> ()

// --- renderer ---------------------------------------------------------------

let mutable rendererChecked = false

/// After the first native submission, when a GL context is current, refuse software
/// renderers. VirglHost checks VIRGL_REQUIRE_RENDERER itself on every submission.
let checkRenderer () =
    if not rendererChecked && VirglHost.submissions > 0 then
        rendererChecked <- true
        let name = Marshal.PtrToStringAnsi(VirglHost.glGetString(0x1F01u): nativeint)
        if String.IsNullOrWhiteSpace name then failFatally "No GL_RENDERER after a native submission"
        elif softwareRenderers |> Array.exists (fun part -> name.Contains(part, StringComparison.OrdinalIgnoreCase)) then
            failFatally ("Software renderer refused: " + name)
        else eprintfn "RENDERER %s" name

/// Read a retained image back from virglrenderer as tightly packed RGBA8.
let readImage (resourceId: int) (descriptor: Rbt.Gpu.Device.TextureDescriptor) : byte[] =
    let swapRedBlue =
        match descriptor.Format with
        | Rbt.Gpu.Device.TextureFormat.RGBA8Unorm
        | Rbt.Gpu.Device.TextureFormat.RGBA8UnormSrgb -> false
        | Rbt.Gpu.Device.TextureFormat.BGRA8Unorm
        | Rbt.Gpu.Device.TextureFormat.BGRA8UnormSrgb -> true
        | format -> failwithf "Presented image has unsupported format %A" format
    let width, height = int descriptor.Width, int descriptor.Height
    let pixels = Array.zeroCreate<byte> (Checked.(*) (Checked.(*) width height) 4)
    let status : int = VirglHost.virgl_renderer_context_create(1, 3, "RBT")
    if status <> 0 then failwithf "VirGL context creation for readback failed: %d" status
    try
        VirglHost.virgl_renderer_ctx_attach_resource(1, resourceId)
        VirglHost.transfer false 1 resourceId width height pixels
    finally VirglHost.virgl_renderer_context_destroy(1)
    // The transfer returns texels in the byte order of the resource's own format.
    if swapRedBlue then
        for i in 0 .. 4 .. pixels.Length - 4 do
            let blue = pixels.[i]
            pixels.[i] <- pixels.[i + 2]
            pixels.[i + 2] <- blue
    pixels

// --- broker -----------------------------------------------------------------

/// Presented images are named by lease. Unlike tickets, leases are never reused.
let mutable lastLease = 0u
/// Closes the open lane, if there is one.
let mutable closeOpenLane : (unit -> unit) option = None
/// Whether the next release that the worker asks for must report a failure.
let mutable failNextRelease = (Environment.GetEnvironmentVariable "VIRGL_WORKER_FAIL_RELEASE" = "1")

/// Whether to lease geometry. Checked at startup, and never exposed to the guest.
let scopedSetting = Environment.GetEnvironmentVariable "VIRGL_WORKER_SCOPED"

let hex (bytes: byte[]) = Convert.ToHexString(bytes).ToLowerInvariant()

let createLane () : VirglWorker.Lane =
    let transport =
        if scopedSetting = "1" then
            Rbt.Gpu.VirglGpu1.Gpu1Transport(VirglHost.submitImage, VirglHost.submit, VirglHost.releaseTexture, true)
        else
            Rbt.Gpu.VirglGpu1.Gpu1Transport(VirglHost.submitImage, VirglHost.submit, VirglHost.releaseTexture)
    let device = new Rbt.Gpu.Virgl.VirglDevice(transport)
    /// The native resource behind each outstanding lease of this lane.
    let leases = Dictionary<uint32, int>()

    let release (lease: uint32) : unit =
        match leases.TryGetValue lease with
        | false, _ ->
            let message = sprintf "Release of unknown lease %d" lease
            fail message
            invalidOp message
        | true, resourceId ->
            // Forget it first, so that nothing unreferences it twice. If this raises, the
            // lease stays counted as live, which closing the lane reports.
            leases.Remove lease |> ignore
            VirglHost.virgl_renderer_resource_unref(resourceId)
            liveLeases <- liveLeases - 1
            eprintfn "RELEASE lease=%d" lease

    /// Release for the worker, with the failure that a test may ask for.
    let releaseForWorker (lease: uint32) : unit =
        release lease
        if failNextRelease then
            failNextRelease <- false
            failwith "Requested release failure"

    // The session closes on any exception raised here, and reports it as the frame's error.
    let exportImage (texture: Rbt.Gpu.Device.GpuTexture) (descriptor: Rbt.Gpu.Device.TextureDescriptor) (_: uint64) : Result<uint64, string> =
        let lease = Checked.(+) lastLease 1u
        let ticket : int = device.ExportImage texture
        let resourceId : int = VirglHost.images.[ticket]
        // Take ownership at once. Tickets derive from the number of images, so an entry left
        // behind while others go would collide with a later export.
        lastLease <- lease
        leases.Add(lease, resourceId)
        liveLeases <- liveLeases + 1
        VirglHost.images.Remove ticket |> ignore
        // If the readback fails, closing the lane releases the image.
        let pixels = readImage resourceId descriptor
        presents <- presents + 1
        if pixels.Length <= maxLoggedPixelBytes then
            eprintfn "PRESENT lease=%d width=%d height=%d rgba=%s" lease descriptor.Width descriptor.Height (hex pixels)
        else
            eprintfn "PRESENT lease=%d width=%d height=%d sha256=%s" lease descriptor.Width descriptor.Height
                (hex (SHA256.HashData pixels))
        Ok(uint64 lease)
    let session =
        new Service.Session(device :> Rbt.Gpu.Device.IGpuDevice, Some exportImage, maxLiveBytes = 268435456UL)
    let completions = Queue<struct (uint64 * Result<Service.Output, string>)>()
    let closed = ref false

    let push (serial: uint64) (frame: byte[]) : Result<unit, string> =
        if closed.Value then Error "VirGL host lane is closed"
        elif fatal then Error "VirGL host failed"
        elif completions.Count >= maxCompletions then Error Protocol.QueueFull
        else
            renderFrames <- renderFrames + 1
            let result = session.Submit(serial, frame, frame.Length)
            match result with
            | Ok _ -> countCommands serial frame
            | Error message -> fail (sprintf "Render frame %d: %s" serial message)
            checkRenderer ()
            completions.Enqueue(struct (serial, result))
            Ok()

    // Push already ran the frame, so there is never anything to wait for.
    let wait (serial: uint64) (_: uint64) : Result<Service.Output, string> option =
        let refuse message =
            fail message
            Some(Error message)
        if completions.Count = 0 then refuse (sprintf "Wait for serial %d with no completion pending" serial)
        else
            let struct (next, result) = completions.Peek()
            if serial <> next then refuse (sprintf "Wait for serial %d, but %d is next" serial next)
            else
                completions.Dequeue() |> ignore
                Some result

    let close () =
        if not closed.Value then
            closed.Value <- true
            closeOpenLane <- None
            completions.Clear()
            cleanup "Session dispose" (fun () -> (session :> IDisposable).Dispose())
            if session.CleanupFailed then failFatally "Session device cleanup failed"
            // The worker releases every lease it was given, so any left here is a failure.
            for lease in Seq.toArray leases.Keys do
                fail (sprintf "Lease %d was not released before its lane closed" lease)
                cleanup (sprintf "Lease %d release" lease) (fun () -> release lease)
            // Only an export that failed before its lease existed leaves anything here.
            cleanup "Unleased image release" (fun () ->
                for resourceId in Seq.toArray VirglHost.images.Values do
                    VirglHost.virgl_renderer_resource_unref(resourceId)
                VirglHost.images.Clear())
            if liveLeases <> 0 then failFatally (sprintf "%d image leases still outstanding" liveLeases)
            cleanup "Persistent texture check" (fun () ->
                let live : int = VirglHost.livePersistent()
                if live <> 0 then failwithf "%d persistent textures still live" live)
            printCounters ()

    closeOpenLane <- Some close
    // Only the scoped transport supports more than the baseline.
    let profile =
        if scopedSetting = "1" then
            { Rbt.Gpu.Frontends.Virgl.Profile.Stencil = true
              Rbt.Gpu.Frontends.Virgl.Profile.ExtendedDescriptors = true }
        else Rbt.Gpu.Frontends.Virgl.Profile.Baseline
    { Backend = 2u; Profile = profile; Push = push; Wait = wait; Release = releaseForWorker; Close = close }

let openLane (_: uint32) (_: uint32) : Result<VirglWorker.Lane, string> =
    if closeOpenLane.IsSome then
        let message = "VirGL host already has an open lane"
        fail message
        Error message
    else
        try Ok(createLane ())
        with error ->
            failFatally ("Lane creation: " + error.Message)
            Error error.Message

// --- framing ----------------------------------------------------------------

/// The next request, or None if the input ended before it.
let tryReadFrame () : byte[] option =
    let header = Array.zeroCreate<byte> 4
    match input.ReadAtLeast(Span<byte>(header), header.Length, false) with
    | 0 -> None
    | 4 ->
        let length = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan<byte>(header))
        if length > uint32 maxFrameBytes then failwithf "Request of %d bytes exceeds 16 MiB" length
        let body = Array.zeroCreate<byte> (int length)
        let received = input.ReadAtLeast(Span<byte>(body), body.Length, false)
        if received <> body.Length then failwithf "Request truncated: %d of %d bytes" received body.Length
        Some body
    | received -> failwithf "Request header truncated: %d of 4 bytes" received

let writeFrame (body: byte[]) =
    if body.Length > maxFrameBytes then failwithf "Reply of %d bytes exceeds 16 MiB" body.Length
    let frame = Array.zeroCreate<byte> (4 + body.Length)
    BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(frame, 0, 4), uint32 body.Length)
    Buffer.BlockCopy(body, 0, frame, 4, body.Length)
    output.Write(frame, 0, frame.Length)
    output.Flush()

let frameWord (frame: byte[]) (offset: int) =
    BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan<byte>(frame, offset, 4))

/// Whether a request or reply has a whole VGW1 header for op 9, IMPORT. Requests are
/// untrusted and may be shorter than a header.
let isImportFrame (frame: byte[]) =
    frame.Length >= 32
    && frameWord frame 0 = 0x31574756u
    && frameWord frame 4 = 9u
    && frameWord frame 28 = uint32 (frame.Length - 32)

/// Successful imports, and the Render frames and native submissions measured across them.
let mutable imports = 0
let mutable importFrames = 0
let mutable importNative = 0

let serve () =
    try
        use worker = new VirglWorker.Worker(openLane)
        let mutable running = true
        while running do
            match tryReadFrame () with
            | None ->
                running <- false
                if closeOpenLane.IsSome then fail "Input ended with a lane still open"
            | Some request ->
                let isImport = isImportFrame request
                let framesBefore, nativeBefore = renderFrames, VirglHost.submissions
                let reply = worker.Handle request
                let framesDelta, nativeDelta = renderFrames - framesBefore, VirglHost.submissions - nativeBefore
                if isImport then
                    if framesDelta <> 0 || nativeDelta <> 0 then
                        fail (sprintf "IMPORT caused %d Render frames and %d native submissions" framesDelta nativeDelta)
                    if isImportFrame reply && reply.Length >= 36 && frameWord reply 32 = 0u then
                        imports <- imports + 1
                        importFrames <- importFrames + framesDelta
                        importNative <- importNative + nativeDelta
                if fatal then failwith "Stopped after a fatal host failure"
                writeFrame reply
    finally
        if imports > 0 then
            eprintfn "IMPORTS ok=%d rnd1_delta=%d native_delta=%d" imports importFrames importNative
        // Normally closed by now. Native resources must go before the renderer does.
        closeOpenLane |> Option.iter (fun close -> close ())

let exitCode =
    try
        if String.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable "VIRGL_REQUIRE_RENDERER") then
            failwith "VIRGL_REQUIRE_RENDERER must name the expected hardware renderer"
        match scopedSetting with
        | null | "0" | "1" -> ()
        | value -> failwithf "VIRGL_WORKER_SCOPED must be unset, 0 or 1, not '%s'" value
        VirglHost.withRenderer serve
        if failures = 0 then 0 else 1
    with error ->
        eprintfn "FATAL %O" error
        1
exit exitCode
