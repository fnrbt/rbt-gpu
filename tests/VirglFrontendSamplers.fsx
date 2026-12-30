// Proves independent vertex and fragment texture units, up to 8 + 8 in one draw: canonical
// RGIR through the Render client, codec and provider, on SoftwareDevice and on virglrenderer.
// VirGL uses the scoped image transport that production opts into: textures persist on the
// GPU between submissions, and rendering is separate from readback. The unscoped transport
// keeps its limit of 16 resources: it draws 6 + 8 exactly, and must refuse more by itself.
// Every unit samples its own 1x1 texture, and every unit changes the expected image.
// Build src/Software and src/Render (Debug) first. VirglHost.fsx, from the rbt-os checkout
// next to this one, supplies Rbt.Gpu.Core and the VirGL backend, which must come from this
// checkout. Requires libvirglrenderer.so.1 and a hardware renderer. No VM required.
// EGL_PLATFORM=surfaceless VIRGL_REQUIRE_RENDERER=NVIDIA dotnet fsi --exec tests/VirglFrontendSamplers.fsx
#load "../../rbt-os/scripts/VirglHost.fsx"
#r "../src/Render/bin/Debug/net10.0/Rbt.Gpu.Render.dll"
#r "../src/Software/bin/Debug/net10.0/Rbt.Gpu.Software.dll"

open System
open System.Runtime.InteropServices
open Gpu.Ir
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Render

let ensure label condition = if not condition then failwith label
let ok label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

let size = 4

// --- texture units and reference ------------------------------------------------------

/// A combined binding in set 0, visible to one stage. Only the red channel is used.
type TextureUnit = { Unit: int; Weight: int; Red: int; Scope: ShaderStage }

let fragmentUnits count = [| for i in 0 .. count - 1 -> { Unit = i; Weight = i + 1; Red = 8 - i; Scope = ShaderStage.Fragment } |]
let vertexUnits count = [| for i in 0 .. count - 1 -> { Unit = 8 + i; Weight = i + 1; Red = i + 1; Scope = ShaderStage.Vertex } |]

/// Green and blue identify the texture and must never reach the image.
let texel (u: TextureUnit) = [| byte u.Red; byte (100 + u.Unit); byte (200 + u.Unit); 255uy |]

/// Computed from the texels alone. Vertex weights rise with red and fragment weights fall,
/// so any permutation of either stage's textures changes its sum.
let reference vertex fragment : byte[] =
    let sum units = units |> Array.sumBy (fun u -> u.Weight * int (texel u).[0]) |> byte
    Array.replicate (size * size) [| sum vertex; sum fragment; 0uy; 255uy |] |> Array.concat

// --- shaders --------------------------------------------------------------------------

let float1, float4 = Scalar F32, Vec(F32, 4)

let define (b: Builder) (instruction: ValueId -> Instr) : ValueId =
    let id = b.Fresh()
    b.Emit(instruction id)
    id

let constant b value = define b (fun v -> Instr.Const(v, float1, CF32 value))

/// The sum of weight * red over the units, or zero without sampling if there are none.
let weightedRed (b: Builder) (units: TextureUnit[]) : ValueId =
    if units.Length = 0 then constant b 0.f
    else
        let uv = define b (fun v -> Instr.Const(v, Vec(F32, 2), CVec [ CF32 0.5f; CF32 0.5f ]))
        units
        |> Array.map (fun u ->
            let sample = define b (fun v -> Instr.SampleTexture(v, float4, u.Unit, uv))
            let red = define b (fun v -> Instr.Extract(v, float1, sample, 0))
            let weight = constant b (float32 u.Weight)
            define b (fun v -> Instr.Bin(v, float1, BinOp.Mul, red, weight)))
        |> Array.reduce (fun x y -> define b (fun v -> Instr.Bin(v, float1, BinOp.Add, x, y)))

let textureDecls (units: TextureUnit[]) : TextureDecl list =
    [ for u in units -> { Binding = u.Unit; Name = sprintf "texture%d" u.Unit } ]

let vertexKernel units : Kernel =
    let b = Builder()
    let position = define b (fun v -> Instr.LoadInput(v, float4, 0))
    b.Emit(Instr.StoreBuiltin(Builtin.Position, position))
    b.Emit(Instr.StoreOutput(0, weightedRed b units))
    b.Emit Instr.Return
    { Name = "vertex_samplers"; Stage = Stage.Vertex
      Inputs = [ { Index = 0; Ty = float4; Name = "position" } ]
      Outputs = [ { Index = 0; Ty = float1; Name = "vertexSum" } ]
      Uniforms = []; Buffers = []; Textures = textureDecls units
      Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }

let fragmentKernel units : Kernel =
    let b = Builder()
    let red = define b (fun v -> Instr.LoadInput(v, float1, 0))
    let green = weightedRed b units
    let blue, alpha = constant b 0.f, constant b 1.f
    let color = define b (fun v -> Instr.Compose(v, float4, [ red; green; blue; alpha ]))
    b.Emit(Instr.StoreOutput(0, color))
    b.Emit Instr.Return
    { Name = "fragment_samplers"; Stage = Stage.Fragment
      Inputs = [ { Index = 0; Ty = float1; Name = "vertexSum" } ]
      Outputs = [ { Index = 0; Ty = float4; Name = "color" } ]
      Uniforms = []; Buffers = []; Textures = textureDecls units
      Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }

// The sums are integers in units of 1/255, so the UNORM8 target holds them exactly.

// --- rendering ------------------------------------------------------------------------

/// Draw once with a Render client and return the target's pixels.
let render (vertex: TextureUnit[]) (fragment: TextureUnit[]) (d: IGpuDevice) : byte[] =
    let units = Array.append fragment vertex
    let shader (kernel: Kernel) =
        d.CreateShaderModule { Source = IrBytes(Gpu.IrBinary.encode kernel); Label = kernel.Name } |> ok kernel.Name
    let image extent usage label =
        let texture =
            d.CreateTexture { Width = extent; Height = extent; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                              Dimension = D2; Format = RGBA8Unorm; Usage = usage; Label = label }
        let view =
            d.CreateTextureView(texture, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u
                                           BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        texture, view

    let layout =
        d.CreateBindGroupLayout
            { Label = "samplers"
              Entries = [| for u in units -> { Binding = uint32 u.Unit; Visibility = u.Scope; Type = CombinedImageSampler } |] }
    let pipelineDescriptor : RenderPipelineDescriptor =
        { Label = "samplers"; BindGroupLayouts = [| layout |]
          VertexShader = shader (vertexKernel vertex); VertexEntryPoint = "main"
          FragmentShader = Some(shader (fragmentKernel fragment)); FragmentEntryPoint = "main"
          VertexBuffers =
            [| { ArrayStride = 16UL; StepMode = VertexStepMode.Vertex
                 Attributes = [| { Format = Float32x4; Offset = 0UL; ShaderLocation = 0u } |] } |]
          Targets = [| { Format = RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
          Primitive = { Topology = TriangleList; FrontFace = CCW; CullMode = CullMode.None }
          DepthStencil = Option.None }
    let pipeline = d.CreateRenderPipeline pipelineDescriptor |> ok "Pipeline"

    let samplerDescriptor : SamplerDescriptor =
        { AddressModeU = ClampToEdge; AddressModeV = ClampToEdge; AddressModeW = ClampToEdge
          MagFilter = Nearest; MinFilter = Nearest; MipmapFilter = Nearest; MaxAnisotropy = 1.f; Compare = Option.None }
    let sampler = d.CreateSampler samplerDescriptor
    let sampled =
        units |> Array.map (fun u ->
            let texture, view = image 1u (TextureUsage.TextureBinding ||| TextureUsage.CopyDst) (sprintf "unit%d" u.Unit)
            d.WriteTexture(texture, texel u, 4u, 1u, 1u)
            texture, view)
    let group =
        d.CreateBindGroup
            { Layout = layout; Label = "samplers"
              Entries =
                Array.map2 (fun (u: TextureUnit) (_, view) ->
                    { Binding = uint32 u.Unit; Resource = CombinedImageSamplerBinding(view, sampler) }) units sampled }

    let positions = [| -1.f; -1.f; 0.5f; 1.f;   3.f; -1.f; 0.5f; 1.f;   -1.f; 3.f; 0.5f; 1.f |]
    let vertexBytes = positions |> Array.collect BitConverter.GetBytes
    let vertices =
        d.CreateBuffer { Size = uint64 vertexBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "positions" }
    d.WriteBuffer(vertices, 0UL, vertexBytes)
    let extent = uint32 size
    let target, targetView = image extent (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc) "target"
    let pixels = Array.zeroCreate<byte> (4 * size * size)
    let readback = d.CreateBuffer { Size = uint64 pixels.Length; Usage = BufferUsage.CopyDst; Label = "readback" }

    let encoder = d.CreateCommandEncoder()
    for texture, _ in sampled do encoder.PrepareSampledTexture texture
    // No expected image has any blue, so a missing draw cannot pass.
    let pass =
        encoder.BeginRenderPass
            { Label = "samplers"; DepthStencilAttachment = Option.None
              ColorAttachments =
                [| { View = targetView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                     ClearValue = { R = 0.f; G = 0.f; B = 1.f; A = 1.f } } |] }
    pass.SetPipeline pipeline
    pass.SetBindGroup(0u, group)
    pass.SetVertexBuffer(0u, vertices, 0UL)
    pass.Draw(3u, 1u, 0u, 0u)
    pass.End()
    encoder.CopyTextureToBuffer(target, 0u, 0u, extent, extent, readback, 0UL, 4u * extent)
    let fence = d.Submit [| encoder.Finish() |]
    ensure "Draw timed out" (d.WaitFence(fence, 10_000_000_000UL))
    d.ReadBuffer(readback, 0UL, pixels)
    pixels

/// Run cleanup after action, always. The first failure is raised, and a later one only printed.
let finishing (label: string) (cleanup: unit -> unit) (action: unit -> 'T) : 'T =
    let result : Result<'T, exn> = try Ok(action ()) with error -> Error error
    match result with
    | Ok value ->
        cleanup ()
        value
    | Error first ->
        try cleanup ()
        with later -> eprintfn "  after a failure, %s also failed: %s" label later.Message
        raise first

/// Executes each batch during Push, on the caller's thread. Transport.Ring would use a worker
/// thread, where the renderer's GL context is not current.
type InlineTransport(execute: Protocol.Batch -> Protocol.Completion) =
    let completions = System.Collections.Generic.Queue<Protocol.Completion>()
    interface Protocol.ITransport with
        member _.Push(batch: Protocol.Batch) : Result<unit, string> =
            completions.Enqueue(execute batch)
            Ok()
        // The client checks the serial.
        member _.Wait(_: uint64, _: uint64) : Protocol.Completion option =
            if completions.Count = 0 then failwith "Wait without a completion"
            Some(completions.Dequeue())

/// Owns device. Everything runs on the calling thread, and the device is gone once this returns.
let throughRender (device: IGpuDevice) (body: IGpuDevice -> 'T) : 'T =
    let connection = new Provider.Connection(device)
    let cleanup () =
        (connection :> IDisposable).Dispose()
        // A failed batch has already disposed of the device, and then Dispose raises nothing.
        ensure "Device cleanup failed after a failed batch" (not connection.CleanupFailed)
    finishing "device cleanup" cleanup (fun () ->
        let client = Client.create (InlineTransport(connection.Execute) :> Protocol.ITransport)
        finishing "client cleanup" (fun () -> client.Dispose()) (fun () -> body client))

// --- native renderer ------------------------------------------------------------------

module Gpu1 = Rbt.Gpu.VirglGpu1

/// A submission that virglrenderer executed successfully.
type Submission =
    { /// Nine words per resource; see VirglGpu1.
      Descriptors: uint32[]
      Words: uint32[]
      /// For the read handler only: the index of the resource read, and its pixels as returned.
      Readback: (int * byte[]) option }

type NativeLog() =
    /// Every native submission attempted, whether or not it succeeded.
    member val Attempts = 0 with get, set
    member val Submissions = ResizeArray<Submission>()

type Native =
    /// Accepts a delegate or a function, just as Gpu1Transport's constructor does.
    static member Submit(submit: Gpu1.Gpu1Submit) = submit
    static member SubmitImage(submit: Gpu1.Gpu1SubmitImage) = submit

let nativeSubmit = Native.Submit(VirglHost.submit)
let nativeSubmitImage = Native.SubmitImage(VirglHost.submitImage)

let requiredRenderer = Environment.GetEnvironmentVariable "VIRGL_REQUIRE_RENDERER"
let softwareRenderers =
    [ "llvmpipe"; "softpipe"; "lavapipe"; "swrast"; "OpenSWR"; "SwiftShader"; "Software Rasterizer" ]
let mutable reportedRenderer = ""

/// Check the renderer that just executed a submission, in addition to VirglHost's own check.
let checkRenderer () =
    let name = Marshal.PtrToStringAnsi(VirglHost.glGetString(0x1F01u): nativeint)
    ensure "No GL_RENDERER after a native submission" (not (String.IsNullOrWhiteSpace name))
    let contains (part: string) = name.Contains(part, StringComparison.OrdinalIgnoreCase)
    if List.exists contains softwareRenderers then failwithf "Software renderer refused: %s" name
    if not (contains (requiredRenderer.Trim())) then
        failwithf "Renderer '%s' does not match VIRGL_REQUIRE_RENDERER='%s'" name requiredRenderer
    if name <> reportedRenderer then
        printfn "RENDERER %s" name
        reportedRenderer <- name

/// Run action with a renderer on this thread. As in finishing, its first failure wins.
let withRenderer (action: unit -> unit) : unit =
    let first : exn option ref = ref Option.None
    try VirglHost.withRenderer (fun () -> try action () with error -> first.Value <- Some error)
    with later ->
        if first.Value.IsNone then reraise ()
        eprintfn "  after a failure, renderer cleanup also failed: %s" later.Message
    Option.iter raise first.Value

/// The image transport over the real renderer, scoped as in production or unscoped. Create,
/// use and dispose of the device on one thread, within one withRenderer.
let createVirglDevice (scoped: bool) (log: NativeLog) : IGpuDevice =
    let owner = Environment.CurrentManagedThreadId
    let beginCall () =
        log.Attempts <- log.Attempts + 1
        ensure "Native call on another thread" (Environment.CurrentManagedThreadId = owner)
    let image =
        Gpu1.Gpu1SubmitImage(fun descriptors commands uploads imageIndex ->
            beginCall ()
            let status = nativeSubmitImage.Invoke(descriptors, commands, uploads, imageIndex)
            // The transport turns any other status into an error.
            if status >= 0 then
                checkRenderer ()
                log.Submissions.Add { Descriptors = descriptors; Words = commands; Readback = Option.None }
            status)
    let read =
        Gpu1.Gpu1Submit(fun descriptors commands uploads readbackIndex readback ->
            beginCall ()
            nativeSubmit.Invoke(descriptors, commands, uploads, readbackIndex, readback)
            checkRenderer ()
            log.Submissions.Add { Descriptors = descriptors; Words = commands; Readback = Some(readbackIndex, Array.copy readback) })
    let transport =
        if scoped then Gpu1.Gpu1Transport(image, read, VirglHost.releaseTexture, true)
        else Gpu1.Gpu1Transport(image, read, VirglHost.releaseTexture)
    new Rbt.Gpu.Virgl.VirglDevice(transport) :> IGpuDevice

// --- checks ---------------------------------------------------------------------------

let assertPixels label (expected: byte[]) (actual: byte[]) =
    ensure (sprintf "%s: got %d bytes, expected %d" label actual.Length expected.Length) (actual.Length = expected.Length)
    let wrong = [ for i in 0 .. expected.Length - 1 do if actual.[i] <> expected.[i] then yield i / 4 ] |> List.distinct
    match wrong with
    | [] -> ()
    | first :: _ ->
        let pixel (rgba: byte[]) = rgba.[4 * first .. 4 * first + 3]
        failwithf "%s: %d of %d pixels differ, first at (%d,%d): expected %A, got %A"
            label wrong.Length (size * size) (first % size) (first / size) (pixel expected) (pixel actual)

let isDraw (p: DecodedCommand) = p.Cmd = ContextCmd.DrawVbo
let isCopy (p: DecodedCommand) = p.Cmd = ContextCmd.ResourceCopyRegion
let isSamplerView (p: DecodedCommand) = p.Cmd = ContextCmd.CreateObject && p.ObjType = ObjectType.SamplerView

/// The descriptors of a submission by resource ID, which must be unique.
let descriptorTable (s: Submission) : Map<uint32, uint32[]> =
    ensure "Partial native descriptor" (s.Descriptors.Length % 9 = 0)
    let table = Map.ofList [ for i in 0 .. 9 .. s.Descriptors.Length - 9 -> s.Descriptors.[i], s.Descriptors.[i .. i + 8] ]
    ensure "Repeated native descriptor" (table.Count = s.Descriptors.Length / 9)
    table

/// The key of a texture in persistent storage.
let persistentKey (table: Map<uint32, uint32[]>) id =
    let descriptor = table.[id]
    ensure (sprintf "Resource %d is not persistent" id) (int descriptor.[7] < 0 && descriptor.[8] = 0u)
    descriptor.[7]

/// Exactly one native draw, which binds a different resource for the color target, the
/// vertex buffer and every unit of either stage, and one later readback of that target
/// whose raw pixels are the expected ones.
let assertNative (vertex: TextureUnit[]) (fragment: TextureUnit[]) expected (observed: seq<Submission>) =
    let units = vertex.Length + fragment.Length
    let decoded = [ for s in observed -> s, (decodeAndValidateStream s.Words |> ok "VirGL stream") ]
    let count predicate = decoded |> List.sumBy (fun (_, packets) -> packets |> List.filter predicate |> List.length)
    ensure (sprintf "%d native draws, expected 1" (count isDraw)) (count isDraw = 1)
    // Over all submissions, so that views outside the draw's submission count too.
    ensure (sprintf "%d native sampler views, expected %d" (count isSamplerView) units) (count isSamplerView = units)

    let drawIndex = decoded |> List.findIndex (fun (_, packets) -> List.exists isDraw packets)
    let submission, packets = decoded.[drawIndex]
    ensure "The read handler received the draw" submission.Readback.IsNone
    let at (p: DecodedCommand) i = submission.Words.[p.Offset + i]
    let draw = List.find isDraw packets
    ensure "Native draw is not one instance of 3 vertices" (at draw 2 = 3u && at draw 5 = 1u)

    let resources =
        dict [ for p in packets do
                if isSamplerView p || (p.Cmd = ContextCmd.CreateObject && p.ObjType = ObjectType.Surface) then
                    yield at p 1, at p 2 ]
    let views stage =
        [ for p in packets do
            if p.Cmd = ContextCmd.SetSamplerViews && at p 1 = stage then
                for i in 3 .. p.PayloadLen do yield resources.[at p i] ]
    let vertexViews, fragmentViews = views Pipe.ShaderVertex, views Pipe.ShaderFragment
    ensure (sprintf "Native draw binds %d vertex and %d fragment views" vertexViews.Length fragmentViews.Length)
        (vertexViews.Length = vertex.Length && fragmentViews.Length = fragment.Length)
    let targets =
        [ for p in packets do
            if p.Cmd = ContextCmd.SetFramebufferState then
                for i in 3 .. p.PayloadLen do yield resources.[at p i] ]
    let vertexBuffers =
        [ for p in packets do
            if p.Cmd = ContextCmd.SetVertexBuffers then
                for i in 3 .. 3 .. p.PayloadLen do yield at p i ]
    let sampled = vertexViews @ fragmentViews
    let bound = List.concat [ targets; vertexBuffers; sampled ]
    ensure (sprintf "Native draw aliases or misses resources: %A" bound)
        (targets.Length = 1 && vertexBuffers.Length = 1 && not (List.contains 0u bound) && (List.distinct bound).Length = bound.Length)

    // While its own limits allow, the transport uploads sampled textures in the draw's
    // submission, by copies from staging textures. Those have descriptors too, but the draw
    // does not use them. All other descriptors must be exactly what the draw binds.
    let table = descriptorTable submission
    let copies = packets |> List.filter isCopy
    let staged = copies |> List.map (fun p -> at p 6)
    ensure "Native draw precedes an upload" (copies |> List.forall (fun p -> p.Offset < draw.Offset))
    ensure "Native draw's submission copies to something it does not sample" (copies |> List.forall (fun p -> List.contains (at p 1) sampled))
    ensure "Native draw uses a staging texture, or two uploads share one"
        ((List.distinct staged).Length = staged.Length && not (staged |> List.exists (fun id -> List.contains id bound)))
    let drawn = [ for entry in table do if not (List.contains entry.Key staged) then yield entry.Key ]
    ensure (sprintf "Native draw has %d descriptors, expected %d" drawn.Length (units + 2)) (drawn.Length = units + 2)
    ensure (sprintf "Native descriptors %A differ from bound resources %A" drawn bound) (List.sort drawn = List.sort bound)
    ensure "Staging texture without a descriptor" (table.Count = drawn.Length + staged.Length)

    // Distinct resource IDs could still share storage through their keys.
    let target = List.head targets
    let keys = target :: sampled |> List.map (persistentKey table)
    ensure (sprintf "Native textures share storage: %A" keys) ((List.distinct keys).Length = keys.Length)

    match decoded |> List.indexed |> List.filter (fun (_, (s, _)) -> s.Readback.IsSome) with
    | [ readIndex, (read, [ copy ]) ] when isCopy copy ->
        ensure "Readback precedes the draw" (readIndex > drawIndex)
        let index, pixels = read.Readback.Value
        let source, destination = read.Words.[copy.Offset + 6], read.Words.[copy.Offset + 1]
        ensure "Readback is not of the drawn color target" (persistentKey (descriptorTable read) source = List.head keys)
        ensure "Readback returned another resource" (read.Descriptors.[9 * index] = destination)
        assertPixels "Raw native readback" expected pixels
    | reads -> failwithf "%d native readbacks, expected 1 that only copies the color target" reads.Length
    printfn "  native: %d submissions, 1 draw, %d sampler views, %d descriptors drawn with and %d staging"
        decoded.Length units drawn.Length staged.Length

// Each check creates its own device, and returns what it proved.

let drawsExactly vertex fragment (device: IGpuDevice) : unit =
    render vertex fragment device |> assertPixels "Render readback" (reference vertex fragment)

let describePixels vertex fragment = sprintf "every pixel is %A" (reference vertex fragment).[0..3]

let software vertex fragment : string =
    let device = Rbt.Gpu.Software.SoftwareDevice.create () |> ok "Software device"
    throughRender device (drawsExactly vertex fragment)
    describePixels vertex fragment

/// Run action on a new device, which must release every persistent texture afterwards.
let onVirgl (scoped: bool) (action: IGpuDevice -> unit) : NativeLog =
    let log = NativeLog()
    withRenderer (fun () ->
        throughRender (createVirglDevice scoped log) action
        let live : int = VirglHost.livePersistent()
        ensure (sprintf "%d persistent textures outlive their device" live) (live = 0))
    log

let virgl scoped vertex fragment : string =
    let log = onVirgl scoped (drawsExactly vertex fragment)
    assertNative vertex fragment (reference vertex fragment) log.Submissions
    describePixels vertex fragment

/// The unscoped transport must refuse the draw for its size, before any native call.
let unscopedRejects vertex fragment : string =
    let log =
        onVirgl false (fun device ->
            // Handled before cleanup, so that a cleanup failure still fails the case.
            // Any other error propagates.
            let accepted =
                try
                    render vertex fragment device |> ignore
                    true
                with error when error.Message.Contains("native limits", StringComparison.Ordinal) ->
                    printfn "  rejected: %s" error.Message
                    false
            ensure "The unscoped transport accepted a draw over its resource limit" (not accepted))
    ensure (sprintf "%d native submissions attempted for a rejected draw" log.Attempts) (log.Attempts = 0)
    "rejected without a native submission"

// --- cases ----------------------------------------------------------------------------

/// GL_RENDERER must contain this after every native submission; see checkRenderer.
let requireHardware () =
    ensure "Set VIRGL_REQUIRE_RENDERER to the hardware renderer" (not (String.IsNullOrWhiteSpace requiredRenderer))
    let required = requiredRenderer.Trim()
    let overlaps (name: string) =
        name.Contains(required, StringComparison.OrdinalIgnoreCase) || required.Contains(name, StringComparison.OrdinalIgnoreCase)
    softwareRenderers
    |> List.tryFind overlaps
    |> Option.iter (failwithf "VIRGL_REQUIRE_RENDERER='%s' admits the software renderer %s" required)

let passes name (check: TextureUnit[] -> TextureUnit[] -> string) (vertexCount, fragmentCount) =
    let vertex, fragment = vertexUnits vertexCount, fragmentUnits fragmentCount
    // The color target and the vertex buffer are the other two.
    let label = sprintf "%s VS=%d FS=%d, %d resources in the draw" name vertexCount fragmentCount (vertexCount + fragmentCount + 2)
    try
        let outcome = check vertex fragment
        printfn "PASS: %s: %s" label outcome
        true
    with error ->
        eprintfn "FAIL: %s: %s" label error.Message
        false

try requireHardware ()
with error ->
    eprintfn "FAIL: %s" error.Message
    exit 1

// Every case runs, so one failure cannot hide another.
let results =
    [ for case in [ 0, 8; 8, 0; 6, 8; 7, 8; 8, 8 ] do
        yield passes "Software" software case
        yield passes "VirGL scoped" (virgl true) case
      yield passes "VirGL unscoped" (virgl false) (6, 8)
      for case in [ 7, 8; 8, 8 ] do
        yield passes "VirGL unscoped limit" unscopedRejects case ]

let failed = results |> List.filter not |> List.length
printfn "%d of %d cases passed" (results.Length - failed) results.Length
if failed > 0 then exit 1
