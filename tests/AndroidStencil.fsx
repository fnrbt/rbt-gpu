// Packed D24S8 stencil, as Android requires it, on a hardware GL renderer through libvirglrenderer.
// Every case runs on VirglDevice directly and again through the Render client, provider and ring.
// One more, in image mode, needs stencil to persist on the GPU between submissions.
// Build src/Render (Debug) first. VirglHost.fsx supplies Rbt.Gpu.Core and the VirGL backend, which
// must come from this checkout:
//   EGL_PLATFORM=surfaceless VIRGL_REQUIRE_RENDERER=<GL_RENDERER substring> \
//     dotnet fsi --exec -I:<rbt-os>/scripts tests/AndroidStencil.fsx
#load "VirglHost.fsx"
#r "../src/Render/bin/Debug/net10.0/Rbt.Gpu.Render.dll"
#load "RenderFrontendsStream.fs"

open System
open System.Collections.Generic
open System.Runtime.InteropServices
open Gpu.Ir
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1

let ensure message condition = if not condition then failwith message
let ok label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

// --- hardware renderer --------------------------------------------------------

let requiredRenderer = Environment.GetEnvironmentVariable "VIRGL_REQUIRE_RENDERER"
let softwareRenderers =
    [| "llvmpipe"; "softpipe"; "lavapipe"; "swrast"; "OpenSWR"; "SwiftShader"; "Software Rasterizer" |]

/// Submissions known to have run on the required hardware.
let mutable hardwareSubmissions = 0

/// Requires the current GL context of a renderer that has executed a submission.
let checkRenderer () =
    let name = Marshal.PtrToStringAnsi(VirglHost.glGetString(0x1F01u): nativeint)
    ensure "No GL_RENDERER after a native submission" (not (String.IsNullOrWhiteSpace name))
    let contains (part: string) = name.Contains(part, StringComparison.OrdinalIgnoreCase)
    if Array.exists contains softwareRenderers then failwithf "Software renderer refused: %s" name
    if not (contains (requiredRenderer.Trim())) then
        failwithf "Renderer '%s' does not match VIRGL_REQUIRE_RENDERER='%s'" name requiredRenderer
    if hardwareSubmissions = 0 then printfn "RENDERER %s" name
    hardwareSubmissions <- hardwareSubmissions + 1

type Native =
    /// Accepts a delegate or a function, just as Gpu1Transport's constructor does.
    static member Submit(submit: Gpu1Submit) = submit
    static member SubmitImage(submit: Gpu1SubmitImage) = submit

let nativeSubmit = Native.Submit(VirglHost.submit)
let nativeSubmitImage = Native.SubmitImage(VirglHost.submitImage)

/// A GL context is current on one thread only, and the ring submits from its own worker. So each
/// submission has a renderer on the calling thread, which withRenderer cleans up even on failure.
/// This transport mode keeps nothing on the GPU between submissions.
let submitOnWorker =
    Gpu1Submit(fun descriptors commands uploads readbackIndex readback ->
        VirglHost.withRenderer (fun () ->
            nativeSubmit.Invoke(descriptors, commands, uploads, readbackIndex, readback)
            checkRenderer ()))

let createDevice () = new VirglDevice(Gpu1Transport(submitOnWorker)) :> IGpuDevice

/// Image mode keeps attachments on the GPU between submissions, so create, use and dispose
/// of this device within one withRenderer. Only draws are counted, not readbacks.
let createImageDevice () =
    let submit =
        Gpu1SubmitImage(fun descriptors commands uploads imageIndex ->
            let status = nativeSubmitImage.Invoke(descriptors, commands, uploads, imageIndex)
            checkRenderer ()
            status)
    new VirglDevice(Gpu1Transport(submit, VirglHost.submit, VirglHost.releaseTexture)) :> IGpuDevice

// --- cases --------------------------------------------------------------------

let width, height = 32, 24

// RGBA8 pixels as little-endian words.
let red, green, blue, white = 0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u, 0xFFFFFFFFu

/// A full-height quad over pixel columns Left up to, but excluding, Right.
type Quad = { Left: int; Right: int; FrontFacing: bool }

type References =
    /// IGpuRenderPass.SetStencilReference
    | Shared of byte
    /// IStencilRenderPass.SetStencilReferences
    | Separate of front: byte * back: byte

type Step =
    { Quads: Quad list
      Color: uint32
      Channels: ColorWriteMask
      Stencil: StencilState
      References: References
      /// x, y, width and height, from the top left.
      Scissor: uint32 * uint32 * uint32 * uint32 }

type Case =
    { Name: string
      InitialStencil: uint32
      Steps: Step list
      Expected: int -> int -> uint32 }

let columns left right = [ { Left = left; Right = right; FrontFacing = true } ]
let everywhere = columns 0 width
/// The left half faces the front, the right half the back.
let halves =
    [ { Left = 0; Right = width / 2; FrontFacing = true }
      { Left = width / 2; Right = width; FrontFacing = false } ]

let face compare readMask writeMask passOp : StencilFaceState =
    { Compare = compare; FailOp = StencilOperation.Keep; DepthFailOp = StencilOperation.Keep
      PassOp = passOp; ReadMask = readMask; WriteMask = writeMask }
let symmetric state : StencilState = { Front = state; Back = state }
let replace writeMask = symmetric (face CompareFunction.Always 0xFFuy writeMask StencilOperation.Replace)
let equalFace readMask = face CompareFunction.Equal readMask 0uy StencilOperation.Keep
let equal readMask = symmetric (equalFace readMask)

let step quads color stencil references =
    { Quads = quads; Color = color; Channels = ColorWriteMask.All; Stencil = stencil; References = references
      Scissor = (0u, 0u, uint32 width, uint32 height) }

let cases =
    [ { Name = "masked replace"
        InitialStencil = 0xA9u
        Steps =
            [ step (columns 0 24) red (replace 0x0Fuy) (Shared 0xF3uy) // A9 -> A3
              step everywhere green (equal 0x0Fuy) (Shared 0x73uy)
              // Passes only where the first step ignored its write mask.
              step everywhere red (equal 0xFFuy) (Shared 0xF3uy) ]
        Expected = fun x _ -> if x < 24 then green else blue }

      { Name = "scissored stencil-only draw"
        InitialStencil = 0xA5u
        Steps =
            [ { step everywhere red (replace 0x0Fuy) (Shared 0xC9uy) with // A5 -> A9
                  Channels = ColorWriteMask.None
                  Scissor = (3u, 2u, 19u, 15u) }
              // Leaves red alone, so any color written by the first step would show as yellow.
              { step everywhere green (equal 0xFFuy) (Shared 0xA9uy) with
                  Channels = ColorWriteMask.Green ||| ColorWriteMask.Blue ||| ColorWriteMask.Alpha }
              step everywhere red (equal 0xFFuy) (Shared 0xC9uy) ]
        Expected = fun x y -> if x >= 3 && x <= 21 && y >= 2 && y <= 16 then green else blue }

      // Each step passes on one side only. Sharing or exchanging the references, the read masks
      // or the faces changes the result of at least one of them.
      (let stencil = { Front = equalFace 0x0Fuy; Back = equalFace 0xF0uy }
       { Name = "separate references and read masks"
         InitialStencil = 0xA9u
         Steps =
             [ step halves green stencil (Separate(0xA9uy, 0x56uy)) // front 9 = 9, back 5 <> A
               step halves white stencil (Separate(0xA5uy, 0xA6uy)) ] // front 5 <> 9, back A = A
         Expected = fun x _ -> if x < width / 2 then green else white })

      (let stencil =
          { Front = face CompareFunction.Always 0xFFuy 0x0Fuy StencilOperation.Replace
            Back =
              { face CompareFunction.Never 0xFFuy 0xF0uy StencilOperation.Keep with
                  FailOp = StencilOperation.Replace } }
       { Name = "separate compares, operations and write masks"
         InitialStencil = 0xA9u
         Steps =
             [ { step halves red stencil (Separate(0xC3uy, 0x5Euy)) with // front A9 -> A3, back A9 -> 59
                   Channels = ColorWriteMask.None }
               step halves green (equal 0xFFuy) (Shared 0xA3uy)
               step halves white (equal 0xFFuy) (Shared 0x59uy) ]
         Expected = fun x _ -> if x < width / 2 then green else white }) ]

type Pass =
    { /// Clear color to blue and depth to one. Otherwise load both.
      ClearColorAndDepth: bool
      /// Clear stencil to this. Otherwise load it.
      ClearStencil: uint32 option
      Steps: Step list }

/// Passes encoded and submitted together, and the color they must leave behind.
type Submission = { Passes: Pass list; Expected: int -> int -> uint32 }

let persistentName = "persistent partial update and full stencil clear"
let persistentSubmissions =
    let greenLeft x = if x < 24 then green else blue
    [ { Passes =
          [ { ClearColorAndDepth = true; ClearStencil = Some 0xA9u
              Steps = [ { step (columns 0 24) red (replace 0x0Fuy) (Shared 0xF3uy) with // A9 -> A3
                            Channels = ColorWriteMask.None } ] } ]
        Expected = fun _ _ -> blue }

      { Passes =
          [ { ClearColorAndDepth = false; ClearStencil = Option.None
              Steps = [ step everywhere green (equal 0xFFuy) (Shared 0xA3uy) ] } ]
        Expected = fun x _ -> greenLeft x }

      // Each native submission has a fresh context, so only a draw in the same one can leave a
      // write mask behind for the clear. Under its mask, the clear would give AC instead of 5C.
      { Passes =
          [ { ClearColorAndDepth = false; ClearStencil = Option.None
              Steps = [ { step everywhere red (replace 0x0Fuy) (Shared 0xF6uy) with // A3 and A9 -> A6
                            Channels = ColorWriteMask.None } ] }
            { ClearColorAndDepth = false; ClearStencil = Some 0x5Cu
              Steps =
                [ { step everywhere red (equal 0xFFuy) (Shared 0x5Cuy) with Scissor = (8u, 4u, 20u, 16u) }
                  // Shows any pixel, also outside the scissor, that the clear missed.
                  step everywhere white (symmetric (face CompareFunction.NotEqual 0xFFuy 0uy StencilOperation.Keep))
                      (Shared 0x5Cuy) ] } ]
        Expected = fun x y -> if x >= 8 && x <= 27 && y >= 4 && y <= 19 then red else greenLeft x } ]

// --- drawing ------------------------------------------------------------------

let vec4 = Vec(F32, 4)
let input index name : InputDecl = { Index = index; Ty = vec4; Name = name }
let vertexKernel : Kernel =
    { Name = "main"; Stage = Stage.Vertex; Inputs = [ input 0 "position"; input 1 "color" ]
      Outputs = [ { Index = 0; Ty = vec4; Name = "color" } ]
      Textures = []; Uniforms = []; Buffers = []; SharedBytes = 0; NextId = 2
      Body = { Instrs = [ Instr.LoadInput(0, vec4, 0); Instr.LoadInput(1, vec4, 1)
                          Instr.StoreBuiltin(Builtin.Position, 0); Instr.StoreOutput(0, 1); Instr.Return ] } }
let fragmentKernel : Kernel =
    { vertexKernel with
        Stage = Stage.Fragment; Inputs = [ input 0 "color" ]; NextId = 1
        Body = { Instrs = [ Instr.LoadInput(0, vec4, 0); Instr.StoreOutput(0, 0); Instr.Return ] } }

/// Six vertices per quad: position, then color.
///
/// IGpuDevice puts NDC y = -1 at row zero, the top, and FrontFace.CCW means counterclockwise as
/// seen in that top-down image. With y pointing down, that is a negative signed area in NDC.
/// The software rasterizer, Vulkan and ColorPassFixture's culling checks all agree on this.
let vertices (step: Step) : float32[] =
    let color = [ for shift in 0 .. 8 .. 24 -> float32 ((step.Color >>> shift) &&& 255u) / 255.0f ]
    let ndc column = float32 column / float32 width * 2.0f - 1.0f
    [| for quad in step.Quads do
           let left, right = ndc quad.Left, ndc quad.Right
           let top, bottom = -1.0f, 1.0f
           let corners =
               [ left, top; left, bottom; right, bottom
                 left, top; right, bottom; right, top ]
           for x, y in (if quad.FrontFacing then corners else List.rev corners) do
               yield! [ x; y; 0.5f; 1.0f ]
               yield! color |]

/// Run submissions in order on one pair of attachments. Returns the RGBA8 pixels after each of
/// them, from the top down.
let render (device: IGpuDevice) (name: string) (submissions: Submission list) : byte[] list =
    let stencilDevice =
        match box device with
        | :? IStencilDevice as extension -> extension
        | _ -> failwithf "%s does not implement IStencilDevice" device.DeviceName
    // Released only on success. After a failure the device may refuse, hiding the
    // original error, and its owner disposes it anyway.
    let releases = Stack<unit -> unit>()
    let own destroy handle =
        releases.Push(fun () -> destroy handle)
        handle
    let w, h = uint32 width, uint32 height

    let attachment format usage =
        let texture =
            device.CreateTexture
                { Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u; Dimension = TextureDimension.D2
                  Format = format; Usage = TextureUsage.RenderAttachment ||| usage; Label = name }
            |> own device.DestroyTexture
        let view =
            device.CreateTextureView(texture,
                { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
            |> own device.DestroyTextureView
        texture, view
    let buffer size usage =
        device.CreateBuffer { Size = uint64 size; Usage = usage ||| BufferUsage.CopyDst; Label = name }
        |> own device.DestroyBuffer
    let shader kernel =
        device.CreateShaderModule { Source = IrKernel kernel; Label = name }
        |> ok "Shader" |> own device.DestroyShaderModule

    let color, colorView = attachment TextureFormat.RGBA8Unorm TextureUsage.CopySrc
    let _, stencilView = attachment TextureFormat.Depth24PlusStencil8 TextureUsage.None
    let pixelBytes = width * height * 4
    let readback = buffer pixelBytes BufferUsage.None
    let vertexShader, fragmentShader = shader vertexKernel, shader fragmentKernel
    let pipeline (step: Step) =
        let descriptor : RenderPipelineDescriptor =
            { Label = name; BindGroupLayouts = [||]
              VertexShader = vertexShader; VertexEntryPoint = "main"
              FragmentShader = Some fragmentShader; FragmentEntryPoint = "main"
              VertexBuffers =
                [| { ArrayStride = 32UL; StepMode = VertexStepMode.Vertex
                     Attributes = [| { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u }
                                     { Format = VertexFormat.Float32x4; Offset = 16UL; ShaderLocation = 1u } |] } |]
              Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = step.Channels } |]
              Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
              DepthStencil = Some { Format = TextureFormat.Depth24PlusStencil8; DepthWriteEnabled = false
                                    DepthCompare = CompareFunction.Always } }
        stencilDevice.CreateStencilRenderPipeline(descriptor, step.Stencil)
        |> ok "Stencil pipeline" |> own device.DestroyRenderPipeline
    let steps = [ for submission in submissions do for pass in submission.Passes do yield! pass.Steps ]
    // Consumed in the same order, as are the vertices.
    let pipelines = Queue<GpuRenderPipeline>(List.map pipeline steps)

    let vertexData = steps |> List.map vertices |> Array.concat
    let vertexBytes = Array.zeroCreate<byte> (Buffer.ByteLength vertexData)
    Buffer.BlockCopy(vertexData, 0, vertexBytes, 0, vertexBytes.Length)
    let vertexBuffer = buffer vertexBytes.Length BufferUsage.Vertex
    device.WriteBuffer(vertexBuffer, 0UL, vertexBytes)

    let loadOp clear = if clear then LoadOp.Clear else LoadOp.Load
    // A later submission may load depth and stencil.
    let depthStencilStore = if submissions.Length > 1 then StoreOp.Store else StoreOp.Discard
    let results = List<byte[]>()
    let mutable firstVertex = 0u
    for submission in submissions do
        let encoder = device.CreateCommandEncoder()
        for description in submission.Passes do
            let load = loadOp description.ClearColorAndDepth
            let pass =
                encoder.BeginRenderPass
                    { Label = name
                      ColorAttachments = [| { View = colorView; LoadOp = load; StoreOp = StoreOp.Store
                                              ClearValue = { R = 0.0f; G = 0.0f; B = 1.0f; A = 1.0f } } |]
                      DepthStencilAttachment =
                        Some { View = stencilView
                               DepthLoadOp = load; DepthStoreOp = depthStencilStore; DepthClearValue = 1.0f
                               StencilLoadOp = loadOp description.ClearStencil.IsSome
                               StencilStoreOp = depthStencilStore
                               StencilClearValue = defaultArg description.ClearStencil 0u } }
            pass.SetVertexBuffer(0u, vertexBuffer, 0UL)
            for step in description.Steps do
                pass.SetPipeline(pipelines.Dequeue())
                pass.SetScissorRect step.Scissor
                match step.References with
                | Shared reference -> pass.SetStencilReference(uint32 reference)
                | Separate(front, back) ->
                    match box pass with
                    | :? IStencilRenderPass as extension -> extension.SetStencilReferences(front, back)
                    | _ -> failwithf "%s render pass does not implement IStencilRenderPass" device.DeviceName
                let count = uint32 (6 * step.Quads.Length)
                pass.Draw(count, 1u, firstVertex, 0u)
                firstVertex <- firstVertex + count
            pass.End()
        encoder.CopyTextureToBuffer(color, 0u, 0u, w, h, readback, 0UL, w * 4u)
        let fence = device.Submit [| encoder.Finish() |]
        ensure "Draw timed out" (device.WaitFence(fence, 5_000_000_000UL))
        let pixels = Array.zeroCreate<byte> pixelBytes
        device.ReadBuffer(readback, 0UL, pixels)
        results.Add pixels

    while releases.Count > 0 do
        let release = releases.Pop()
        release ()
    List.ofSeq results

/// Render and compare every pixel after every submission. Returns a message for each mismatch.
let check (device: IGpuDevice) (name: string) (submissions: Submission list) : string list =
    let failures =
        [ for index, (submission, pixels) in List.indexed (List.zip submissions (render device name submissions)) do
              let wrong =
                  [ for y in 0 .. height - 1 do
                        for x in 0 .. width - 1 do
                            let actual = BitConverter.ToUInt32(pixels, 4 * (y * width + x))
                            let expected = submission.Expected x y
                            if actual <> expected then yield (x, y, actual, expected) ]
              match wrong with
              | [] -> ()
              | (x, y, actual, expected) :: _ ->
                  yield sprintf "%s, submission %d: %d wrong pixels, first (%d,%d) is %08x, expected %08x"
                            name (index + 1) wrong.Length x y actual expected ]
    if failures.IsEmpty then printfn "  ok: %s" name
    failures

let requireNone (failures: string list) =
    if not failures.IsEmpty then failwith (String.Join("; ", failures))

/// Run every case, each in one pass and submission, so that wrong pixels in one do not hide another.
let fixture (device: IGpuDevice) : unit =
    cases
    |> List.collect (fun case ->
        let pass = { ClearColorAndDepth = true; ClearStencil = Some case.InitialStencil; Steps = case.Steps }
        check device case.Name [ { Passes = [ pass ]; Expected = case.Expected } ])
    |> requireNone

// --- main ---------------------------------------------------------------------

let runDirect () =
    use device = createDevice ()
    fixture device

/// The stream takes ownership of its device, and joins its ring before it returns.
let runStreamed () = RenderFrontendsStream.run (createDevice ()) fixture

/// The device goes before the renderer, which then checks that no persistent texture is left.
let runPersistent () =
    VirglHost.withRenderer (fun () ->
        use device = createImageDevice ()
        check device persistentName persistentSubmissions |> requireNone)

let passes name caseCount submissionCount run =
    try
        let before = hardwareSubmissions
        run ()
        ensure "Fewer hardware submissions than expected" (hardwareSubmissions - before >= submissionCount)
        printfn "PASS: %s D24S8 stencil, %d cases, all pixels exact" name caseCount
        true
    with error ->
        eprintfn "FAIL: %s D24S8 stencil: %O" name error
        false

let succeeded =
    try
        if String.IsNullOrWhiteSpace requiredRenderer then
            eprintfn "FAIL: VIRGL_REQUIRE_RENDERER must name the expected hardware renderer"
            false
        else
            [ passes "direct" cases.Length cases.Length runDirect
              passes "streamed" cases.Length cases.Length runStreamed
              passes "persistent image-mode" 1 persistentSubmissions.Length runPersistent ]
            |> List.forall id
    // Shared by every renderer above. `exit` would skip this, so it comes after.
    finally VirglHost.callbacks.Free()
exit (if succeeded then 0 else 1)
