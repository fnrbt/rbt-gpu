// Native cube texture sampling on a hardware GL renderer through libvirglrenderer, exact to the
// byte: RGBA8 and BGRA8, on the transient readback transport and on the retained image one.
// VirglHost.fsx, from the rbt-os checkout next to this one, supplies Rbt.Gpu.Core and the VirGL
// backend, which must come from this checkout:
//   EGL_PLATFORM=surfaceless VIRGL_REQUIRE_RENDERER=<GL_RENDERER substring> \
//     dotnet fsi -I:../rbt-os/scripts --exec tests/VirglCube.fsx
#load "VirglHost.fsx"
#load "VirglFrontendHost.fsx"

open System
open System.Runtime.InteropServices
open Gpu.Ir
open Gpu.Virgl
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1
open Rbt.Gpu.Device

let ensure message condition = if not condition then failwith message
let ok label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

// --- hardware renderer --------------------------------------------------------

let requiredRenderer =
    match Environment.GetEnvironmentVariable "VIRGL_REQUIRE_RENDERER" with
    | name when String.IsNullOrWhiteSpace name -> failwith "Set VIRGL_REQUIRE_RENDERER to part of the GPU's GL_RENDERER"
    | name -> name.Trim()

/// Both hosts check VIRGL_REQUIRE_RENDERER too, but neither has to refuse software.
let requireHardware (name: string) =
    ensure "No GL_RENDERER after a native submission" (not (String.IsNullOrWhiteSpace name))
    let contains (part: string) = name.Contains(part, StringComparison.OrdinalIgnoreCase)
    let software = [ "llvmpipe"; "softpipe"; "lavapipe"; "swrast"; "OpenSWR"; "SwiftShader"; "Software Rasterizer" ]
    if List.exists contains software then failwithf "Software renderer refused: %s" name
    if not (contains requiredRenderer) then failwithf "Renderer '%s' is not '%s'" name requiredRenderer

// --- reference ----------------------------------------------------------------

let side = 5
let cubeBytes = 6 * side * side * 4

/// Direction, then the face, x and y of the texel whose exact center it hits. Written out by
/// hand from the cube map convention. With a major axis of 5, centers are at -4, -2, 0, 2, 4.
let probes : (single * single * single * int * int * int)[] =
    [|
        ( 5f,  0f,  0f,  0, 2, 2)
        ( 5f,  2f,  4f,  0, 0, 1)
        ( 5f,  4f, -4f,  0, 4, 0)
        ( 5f, -4f,  2f,  0, 1, 4)
        ( 5f, -2f, -2f,  0, 3, 3)
        (-5f,  0f,  0f,  1, 2, 2)
        (-5f,  2f, -4f,  1, 0, 1)
        (-5f,  4f,  4f,  1, 4, 0)
        (-5f, -4f, -2f,  1, 1, 4)
        (-5f, -2f,  2f,  1, 3, 3)
        ( 0f,  5f,  0f,  2, 2, 2)
        (-4f,  5f, -2f,  2, 0, 1)
        ( 4f,  5f, -4f,  2, 4, 0)
        (-2f,  5f,  4f,  2, 1, 4)
        ( 2f,  5f,  2f,  2, 3, 3)
        ( 0f, -5f,  0f,  3, 2, 2)
        (-4f, -5f,  2f,  3, 0, 1)
        ( 4f, -5f,  4f,  3, 4, 0)
        (-2f, -5f, -4f,  3, 1, 4)
        ( 2f, -5f, -2f,  3, 3, 3)
        ( 0f,  0f,  5f,  4, 2, 2)
        (-4f,  2f,  5f,  4, 0, 1)
        ( 4f,  4f,  5f,  4, 4, 0)
        (-2f, -4f,  5f,  4, 1, 4)
        ( 2f, -2f,  5f,  4, 3, 3)
        ( 0f,  0f, -5f,  5, 2, 2)
        ( 4f,  2f, -5f,  5, 0, 1)
        (-4f,  4f, -5f,  5, 4, 0)
        ( 2f, -4f, -5f,  5, 1, 4)
        (-2f, -2f, -5f,  5, 3, 3)
    |]
let count = probes.Length

/// RGBA of a cube texel, unique per generation of writes, face, x and y.
let cubeColor generation face x y =
    [| byte (10 + 40*face + 3*generation); byte (20 + 50*x + 3*generation); byte (30 + 45*y + 3*generation); 100uy |]

// The D2 texture next to the cube. Only its red may reach the image, added to the cube's alpha.
let flatWidth, flatHeight = 5, 3
let flatTexel probe = (7 * probe) % (flatWidth * flatHeight)
let flatRed texel = byte (3 + 9*texel)

// --- shaders and geometry -----------------------------------------------------

let vec4 = Vec(F32, 4)

let kernel name stage inputs outputs textures (b: Builder) : Kernel =
    { Name = name; Stage = stage; Uniforms = []; Buffers = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
      Inputs = [ for i in 0 .. inputs - 1 -> ({ Index = i; Ty = vec4; Name = sprintf "in%d" i } : InputDecl) ]
      Outputs = [ for i in 0 .. outputs - 1 -> ({ Index = i; Ty = vec4; Name = sprintf "out%d" i } : OutputDecl) ]
      Textures = [ for binding in textures -> ({ Binding = binding; Name = sprintf "texture%d" binding } : TextureDecl) ] }

/// Position, then the direction and the D2 coordinates passed through.
let vertexKernel =
    let b = Builder()
    for i in 0 .. 2 do
        let v = b.Fresh()
        b.Emit(Instr.LoadInput(v, vec4, i))
        b.Emit(if i = 0 then Instr.StoreBuiltin(Builtin.Position, v) else Instr.StoreOutput(i - 1, v))
    b.Emit Instr.Return
    kernel "cube_vs" Stage.Vertex 3 2 [] b

/// Cube texture 0 with sampler 1, and D2 texture 2 with sampler 3.
let fragmentKernel =
    let b = Builder()
    let def make =
        let v = b.Fresh()
        b.Emit(make v)
        v
    let direction = def (fun v -> Instr.LoadInput(v, Vec(F32, 3), 0))
    let uv = def (fun v -> Instr.LoadInput(v, Vec(F32, 2), 1))
    let cube = def (fun v -> Instr.SampleCubeWithSampler(v, vec4, 0, 1, direction))
    let flat = def (fun v -> Instr.SampleTextureWithSampler(v, vec4, 2, 3, uv))
    let lane source i = def (fun v -> Instr.Extract(v, Scalar F32, source, i))
    let rgb = [ for i in 0 .. 2 -> lane cube i ]
    let cubeAlpha, red = lane cube 3, lane flat 0
    let alpha = def (fun v -> Instr.Bin(v, Scalar F32, BinOp.Add, cubeAlpha, red))
    let color = def (fun v -> Instr.Compose(v, vec4, rgb @ [ alpha ]))
    b.Emit(Instr.StoreOutput(0, color))
    b.Emit Instr.Return
    kernel "cube_fs" Stage.Fragment 2 1 [ 0; 2 ] b

/// Probe i is a triangle with constant attributes that covers the center of pixel i of a
/// single row and no other, so one draw shows every direction. The unused lanes hold 99.
let vertices =
    [| for i in 0 .. count - 1 do
        let dx, dy, dz, _, _, _ = probes.[i]
        let texel = flatTexel i
        let u = (single (texel % flatWidth) + 0.5f) / single flatWidth
        let v = (single (texel / flatWidth) + 0.5f) / single flatHeight
        for px, y in [ 0.1f, -1f; 0.9f, -1f; 0.5f, 1f ] do
            yield! [| 2f * (single i + px) / single count - 1f; y; 0f; 1f;   dx; dy; dz; 99f;   u; v; 99f; 99f |] |]
    |> Array.collect BitConverter.GetBytes

// --- scenario -----------------------------------------------------------------

/// `attempts` counts native submissions. `drawn` checks those of one draw, given how many bytes
/// of texels a transport that retains textures has to upload for it, if that is known.
let scenario name format (device: IGpuDevice) (attempts: unit -> int) (drawn: string -> int option -> unit) =
    let writer =
        match box device with
        | :? ITextureLayerWriter as writer -> writer
        | _ -> failwithf "%s: the device has no ITextureLayerWriter" name
    let inOrder (c: byte[]) = if format = BGRA8Unorm then [| c.[2]; c.[1]; c.[0]; c.[3] |] else c

    let texture dimension format width height layers usage label =
        let descriptor : TextureDescriptor =
            { Width = uint32 width; Height = uint32 height; DepthOrArrayLayers = layers; MipLevelCount = 1u
              Dimension = dimension; Format = format; Usage = usage; Label = label }
        let whole : TextureViewDescriptor =
            { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = layers }
        let texture = device.CreateTexture descriptor
        texture, device.CreateTextureView(texture, whole)
    let sampled = TextureUsage.TextureBinding ||| TextureUsage.CopyDst
    let cube, cubeView = texture TextureDimension.Cube format side side 6u sampled "cube"
    let flat, flatView = texture TextureDimension.D2 format flatWidth flatHeight 1u sampled "flat"
    let target, targetView =
        texture TextureDimension.D2 RGBA8Unorm count 1 1u (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc) "target"
    let flatData = [| for i in 0 .. flatWidth * flatHeight - 1 do yield! inOrder [| flatRed i; 255uy; 254uy; 253uy |] |]
    device.WriteTexture(flat, flatData, uint32 (4 * flatWidth), uint32 flatWidth, uint32 flatHeight)

    let sampler filter =
        let descriptor : SamplerDescriptor =
            { AddressModeU = ClampToEdge; AddressModeV = ClampToEdge; AddressModeW = ClampToEdge
              MagFilter = filter; MinFilter = filter; MipmapFilter = FilterMode.Nearest
              MaxAnisotropy = 1f; Compare = Option.None }
        device.CreateSampler descriptor
    let nearest = sampler FilterMode.Nearest
    // Created here so that the first draw also creates it natively. See the rejections below.
    let linear = sampler FilterMode.Linear

    let layoutEntry i : BindGroupLayoutEntry =
        let kind = if i % 2u = 0u then BindingType.SampledTexture else BindingType.Sampler
        { Binding = i; Visibility = ShaderStage.Fragment; Type = kind }
    let layout = device.CreateBindGroupLayout { Label = "cube"; Entries = Array.map layoutEntry [| 0u .. 3u |] }
    let group cubeSlot cubeSampler flatSlot =
        device.CreateBindGroup
            { Layout = layout; Label = "cube"
              Entries = [| { Binding = 0u; Resource = TextureViewBinding cubeSlot }
                           { Binding = 1u; Resource = SamplerBinding cubeSampler }
                           { Binding = 2u; Resource = TextureViewBinding flatSlot }
                           { Binding = 3u; Resource = SamplerBinding nearest } |] }
    let shader (k: Kernel) =
        device.CreateShaderModule { Source = IrBytes(Gpu.IrBinary.encode k); Label = k.Name } |> ok k.Name
    let pipeline =
        device.CreateRenderPipeline
            { Label = "cube"; BindGroupLayouts = [| layout |]; DepthStencil = Option.None
              VertexShader = shader vertexKernel; VertexEntryPoint = "main"
              FragmentShader = Some(shader fragmentKernel); FragmentEntryPoint = "main"
              Primitive = { Topology = TriangleList; FrontFace = CCW; CullMode = CullMode.None }
              Targets = [| { Format = RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
              VertexBuffers =
                [| { ArrayStride = 48UL; StepMode = VertexStepMode.Vertex
                     Attributes = [| for i in 0 .. 2 -> { Format = Float32x4; Offset = uint64 (16*i); ShaderLocation = uint32 i } |] } |] }
        |> ok "pipeline"
    let vertexBuffer =
        device.CreateBuffer { Size = uint64 vertices.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vertices" }
    device.WriteBuffer(vertexBuffer, 0UL, vertices)
    let rowBytes = 4 * count
    let readback = device.CreateBuffer { Size = uint64 rowBytes; Usage = BufferUsage.CopyDst; Label = "readback" }

    let draw bindings =
        let encoder = device.CreateCommandEncoder()
        // No expected pixel has zero alpha, so a probe that draws nothing cannot pass.
        let pass =
            encoder.BeginRenderPass
                { Label = "cube"; DepthStencilAttachment = Option.None
                  ColorAttachments = [| { View = targetView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                                          ClearValue = { R = 1f; G = 0f; B = 1f; A = 0f } } |] }
        pass.SetPipeline pipeline
        pass.SetBindGroup(0u, bindings)
        pass.SetVertexBuffer(0u, vertexBuffer, 0UL)
        pass.Draw(uint32 (3 * count), 1u, 0u, 0u)
        pass.End()
        encoder.CopyTextureToBuffer(target, 0u, 0u, uint32 count, 1u, readback, 0UL, uint32 rowBytes)
        ensure "Draw timed out" (device.WaitFence(device.Submit [| encoder.Finish() |], 10_000_000_000UL))
        let pixels = Array.zeroCreate<byte> rowBytes
        device.ReadBuffer(readback, 0UL, pixels)
        pixels

    // What every texel must be by now, as RGBA. Texels never written are zero.
    let model = Array.init (6 * side * side) (fun _ -> Array.zeroCreate<byte> 4)
    /// Write a rectangle of one face from pitched rows of `data`, starting at `offset`.
    let write generation (data: byte[]) offset pitch face x y width height =
        for row in 0 .. height - 1 do
            for column in 0 .. width - 1 do
                let color = cubeColor generation face (x + column) (y + row)
                model.[(face * side + y + row) * side + x + column] <- color
                Array.blit (inOrder color) 0 data (offset + row * pitch + 4 * column) 4
        writer.WriteTextureLayer(cube, uint32 face, data, uint64 offset, uint32 pitch, uint32 x, uint32 y, uint32 width, uint32 height)

    let bindings = group cubeView nearest flatView
    let verify step stagedBytes =
        let pixels = draw bindings
        for i in 0 .. count - 1 do
            let _, _, _, face, x, y = probes.[i]
            let texel = model.[(face * side + y) * side + x]
            let expected = [| texel.[0]; texel.[1]; texel.[2]; texel.[3] + flatRed (flatTexel i) |]
            let actual = pixels.[4*i .. 4*i + 3]
            if actual <> expected then
                failwithf "%s, %s: probe %d (face %d, x %d, y %d): expected %A, got %A" name step i face x y expected actual
        drawn (sprintf "%s, %s" name step) stagedBytes

    // Padding, and everything else around the texels to upload, is 0xEE.
    write 0 (Array.create (7 + 13 + 8) 0xEEuy) 7 13 3 2 2 2 2
    verify "part of one face" Option.None
    verify "part of one face, again" (Some 0)

    let pitch = 4 * side + 7
    let faces = Array.create (3 + 6 * side * pitch) 0xEEuy
    for face in 0 .. 5 do write 1 faces (3 + face * side * pitch) pitch face 0 0 side side
    verify "all faces" (Some cubeBytes)
    verify "all faces, again" (Some 0)

    write 2 (Array.create (5 + 17 + 12) 0xEEuy) 5 17 4 0 1 3 2
    verify "patched face" (Some(3 * 2 * 4))
    verify "patched face, again" (Some 0)

    // By now every object these use exists natively, so only validation can refuse them. A
    // failure in either host or in F# collections has another exception type.
    let rejects label makeGroup =
        let before = attempts ()
        let reason =
            try
                draw (makeGroup ()) |> ignore
                Option.None
            with
            | :? InvalidOperationException as error -> Some error.Message
            | :? ArgumentException as error -> Some error.Message
        match reason with
        | Some message -> printfn "  %s rejected: %s" label message
        | Option.None -> failwithf "%s: %s was accepted" name label
        ensure (sprintf "%s: %s reached the renderer" name label) (attempts () = before)
    rejects "D2 view sampled as a cube" (fun () -> group flatView nearest flatView)
    rejects "cube view sampled as D2" (fun () -> group cubeView nearest cubeView)
    rejects "linear cube sampler" (fun () -> group cubeView linear flatView)
    verify "after rejections" (Some 0)
    printfn "PASS %s: %d directions, exact" name count

// --- transports ---------------------------------------------------------------

/// Every submission uploads all it uses and returns the target's pixels.
let transient format =
    let submissions = ref 0
    let checkedSubmissions = ref 0
    use device =
        VirglFrontendHost.device (fun _ _ ->
            requireHardware (VirglFrontendHost.rendererName ())
            submissions.Value <- submissions.Value + 1)
    scenario (sprintf "transient %A" format) format device (fun () -> submissions.Value) (fun step _ ->
        ensure (step + ": expected one native submission") (submissions.Value = checkedSubmissions.Value + 1)
        checkedSubmissions.Value <- submissions.Value)

type Native =
    /// Accepts a delegate or a function, just as Gpu1Transport's constructor does.
    static member SubmitImage(submit: Gpu1SubmitImage) = submit

let nativeSubmitImage = Native.SubmitImage(VirglHost.submitImage)

/// The cube and the D2 texture stay on the GPU between submissions. Call within withRenderer.
let retained format =
    let attempts = ref 0
    let cubeKey = ref 0
    /// Draws, whether the cube is bound, and bytes uploaded to textures, by submission.
    let log = ResizeArray<int * bool * int>()
    let formatCode = if format = BGRA8Unorm then 1u else 2u
    let submit =
        Gpu1SubmitImage(fun descriptors words uploads imageIndex ->
            attempts.Value <- attempts.Value + 1
            let status = nativeSubmitImage.Invoke(descriptors, words, uploads, imageIndex)
            requireHardware (Marshal.PtrToStringAnsi(VirglHost.glGetString(0x1F01u): nativeint))
            // ID, target, format, bind, width, height, size, upload offset or -key, upload size.
            let resources = Array.chunkBySize 9 descriptors
            let cubes = resources |> Array.filter (fun d -> d.[1] = 4u)
            ensure "More than one cube descriptor in a submission" (cubes.Length <= 1)
            for d in cubes do
                let key = int d.[7]
                if cubeKey.Value = 0 then cubeKey.Value <- key
                ensure (sprintf "Cube key %d, expected a negative one that stays %d" key cubeKey.Value) (key < 0 && key = cubeKey.Value)
                let actual = Array.append d.[1..6] d.[8..]
                let expected = [| 4u; formatCode; 8u; uint32 side; uint32 side; uint32 cubeBytes; 0u |]
                if actual <> expected then failwithf "Cube descriptor without ID and key: expected %A, got %A" expected actual
            let mutable staged = 0
            for i in 0 .. uploads.Length - 1 do
                let resource, bytes = resources.[i], uploads.[i].Length
                ensure "Upload size differs from its descriptor" (uint32 bytes = resource.[8])
                if resource.[1] <> Pipe.Buffer then staged <- staged + bytes
            let draws =
                decodeAndValidateStream words |> ok "VirGL stream"
                |> Seq.filter (fun p -> p.Cmd = ContextCmd.DrawVbo) |> Seq.length
            log.Add((draws, cubes.Length = 1, staged))
            status)
    let drawn step stagedBytes =
        let draws = [ for draws, hasCube, _ in log do if draws > 0 then yield draws, hasCube ]
        if draws <> [ 1, true ] then failwithf "%s: expected one draw with the retained cube, got %A" step draws
        let staged = log |> Seq.sumBy (fun (_, _, bytes) -> bytes)
        match stagedBytes with
        | Some bytes when staged <> bytes -> failwithf "%s: uploaded %d bytes of texels, expected %d" step staged bytes
        | _ -> ensure (step + ": nothing was uploaded") (stagedBytes.IsSome || staged > 0)
        log.Clear()
    do
        use device = new VirglDevice(Gpu1Transport(submit, VirglHost.submit, VirglHost.releaseTexture)) :> IGpuDevice
        scenario (sprintf "retained %A" format) format device (fun () -> attempts.Value) drawn
    let live : int = VirglHost.livePersistent()
    ensure (sprintf "%d persistent textures outlive their device" live) (live = 0)

for format in [ RGBA8Unorm; BGRA8Unorm ] do
    transient format
    VirglHost.withRenderer (fun () -> retained format)
printfn "VirglCube: all passed on %s" (VirglFrontendHost.rendererName ())
