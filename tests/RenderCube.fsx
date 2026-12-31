// Cube maps through the Render protocol, on the real software device: dotnet fsi tests/RenderCube.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs" "../src/Core/ColorPass.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "CubeSample.fs"
#load "../src/Render/Protocol.fs" "../src/Render/Codec.fs" "../src/Render/Client.fs" "../src/Render/Provider.fs" "../src/Render/Transport.fs" "../src/Render/Service.fs"

open Rbt.Gpu
open Rbt.Gpu.Device
open Rbt.Gpu.Render

// Device.CullMode.None shadows Option.None, so options are always qualified here.
type Cmd = Protocol.Command
type Ins = Gpu.Ir.Instr

let unwrap label = function Ok value -> value | Error message -> failwithf "%s: %s" label message
let software () = Software.SoftwareDevice.create () |> unwrap "software device"

let streamed () =
    use connection = new Provider.Connection(software ())
    use ring = new Transport.Ring(2, connection.Execute)
    use client = Client.create (ring :> Protocol.ITransport)
    CubeSample.run client
    printfn "PASS: cube sample over the ring"

// Handles must increase in creation order. Handle 1 is reserved for the trap in refused.
let cube, flat, target: GpuTexture * GpuTexture * GpuTexture = { Id = 2UL }, { Id = 3UL }, { Id = 4UL }
let cubeView, flatView, targetView: GpuTextureView * GpuTextureView * GpuTextureView = { Id = 5UL }, { Id = 6UL }, { Id = 7UL }
let cubeSampler, flatSampler: GpuSampler * GpuSampler = { Id = 8UL }, { Id = 9UL }
let vertexShader, mixedShader, flatShader: GpuShaderModule * GpuShaderModule * GpuShaderModule = { Id = 10UL }, { Id = 11UL }, { Id = 12UL }
let layout: GpuBindGroupLayout = { Id = 13UL }
let mixedGroup, flatGroup: GpuBindGroup * GpuBindGroup = { Id = 14UL }, { Id = 15UL }
let mixedPipeline, flatPipeline: GpuRenderPipeline * GpuRenderPipeline = { Id = 16UL }, { Id = 17UL }

// One centered point, colored by the sum of the textures in slots 8 and 9.
let vec n = Gpu.Ir.Ty.Vec(Gpu.Ir.ScalarTy.F32, n)
let constant id (values: float32 list) = Ins.Const(id, vec values.Length, Gpu.Ir.CVec(List.map Gpu.Ir.CF32 values))
let kernel stage outputs textures nextId instrs : Gpu.Ir.Kernel =
    { Name = "main"; Stage = stage; Inputs = []; Outputs = outputs; Uniforms = []; Buffers = []
      Textures = textures; Body = { Instrs = instrs }; NextId = nextId; SharedBytes = 0 }
let vertexKernel =
    kernel Gpu.Ir.Stage.Vertex [] [] 1 [ constant 0 [ 0.f; 0.f; 0.f; 1.f ]; Ins.StoreBuiltin(Gpu.Ir.Builtin.Position, 0); Ins.Return ]
/// sampleA samples slot 8 at value 0, into value 1.
let fragmentKernel coordinates sampleA =
    kernel Gpu.Ir.Stage.Fragment [ { Index = 0; Ty = vec 4; Name = "color" } ]
        [ { Binding = 8; Name = "a" }; { Binding = 9; Name = "b" } ] 5
        [ constant 0 coordinates; sampleA
          constant 2 [ 0.5f; 0.5f ]; Ins.SampleTextureWithSampler(3, vec 4, 9, 137, 2)
          Ins.Bin(4, vec 4, Gpu.Ir.BinOp.Add, 1, 3); Ins.StoreOutput(0, 4); Ins.Return ]
let mixedKernel = fragmentKernel [ 0.f; -1.f; 0.f ] (Ins.SampleCubeWithSampler(1, vec 4, 8, 136, 0))
let flatKernel = fragmentKernel [ 0.5f; 0.5f ] (Ins.SampleTextureWithSampler(1, vec 4, 8, 136, 0))

// Every cube face is one distinct texel. The 2x1 flat texture is sampled halfway between
// its texels, so its linear sampler returns their mean: 2, 30, 5, 40.
let grants =
    [| for face in 0 .. 5 do [| byte (10 + 20 * face); byte (100 - 15 * face); 90uy; 200uy |]
       [| 0uy; 20uy; 0uy; 0uy; 4uy; 40uy; 10uy; 80uy |] |]
// Presented pixels are BGRA. Passes clear to zero, so these also prove that the draw ran.
let mixedPixel = Service.Bytes [| 95uy; 85uy; 72uy; 240uy |] // -Y face + mean
let flatPixel = Service.Bytes [| 15uy; 70uy; 6uy; 120uy |] // nearest second texel + mean

type Setup = { SlotA: GpuTextureView; SlotB: GpuTextureView; SamplerA: SamplerDescriptor; Slots: BindGroupLayoutEntry[] }
let nearest: SamplerDescriptor =
    { AddressModeU = ClampToEdge; AddressModeV = ClampToEdge; AddressModeW = ClampToEdge
      MagFilter = Nearest; MinFilter = Nearest; MipmapFilter = Nearest; MaxAnisotropy = 1.f; Compare = Option.None }
let valid =
    let slot binding kind : BindGroupLayoutEntry = { Binding = binding; Visibility = ShaderStage.Fragment; Type = kind }
    { SlotA = cubeView; SlotB = flatView; SamplerA = nearest
      Slots = [| slot 8u BindingType.SampledTexture; slot 9u BindingType.SampledTexture
                 slot 136u BindingType.Sampler; slot 137u BindingType.Sampler |] }

let createImage texture view width dimension layers usage =
    Cmd.CreateTexture(
        texture,
        { Width = width; Height = 1u; DepthOrArrayLayers = layers; MipLevelCount = 1u; Dimension = dimension
          Format = RGBA8Unorm; Usage = usage; Label = "cube" }),
    Cmd.CreateTextureView(
        view, texture,
        { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = layers })
let createShader handle k = Cmd.CreateShaderModule(handle, { Source = IrKernel k; Label = "cube" })
let createPipeline handle fragment =
    Cmd.CreateRenderPipeline(
        handle,
        { BindGroupLayouts = [| layout |]; VertexShader = vertexShader; VertexEntryPoint = "main"; VertexBuffers = [||]
          FragmentShader = Some fragment; FragmentEntryPoint = "main"
          Targets = [| { Format = RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
          Primitive = { Topology = PointList; FrontFace = CCW; CullMode = CullMode.None }
          DepthStencil = Option.None; Label = "cube" })

let create (setup: Setup) =
    let sampled = TextureUsage.CopyDst ||| TextureUsage.TextureBinding
    let textures, views =
        [| createImage cube cubeView 1u TextureDimension.Cube 6u sampled
           createImage flat flatView 2u D2 1u sampled
           createImage target targetView 1u D2 1u (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc) |] |> Array.unzip
    // A binding missing from the layout is missing from the groups too.
    let createGroup handle slotA slotB =
        let entries: BindGroupEntry[] =
            [| { Binding = 8u; Resource = TextureViewBinding slotA }; { Binding = 9u; Resource = TextureViewBinding slotB }
               { Binding = 136u; Resource = SamplerBinding cubeSampler }; { Binding = 137u; Resource = SamplerBinding flatSampler } |]
        let declared (e: BindGroupEntry) = setup.Slots |> Array.exists (fun slot -> slot.Binding = e.Binding)
        Cmd.CreateBindGroup(handle, { Layout = layout; Entries = Array.filter declared entries; Label = "cube" })
    let rest =
        [| Cmd.CreateSampler(cubeSampler, setup.SamplerA)
           Cmd.CreateSampler(flatSampler, { nearest with MagFilter = Linear; MinFilter = Linear; AddressModeU = Repeat })
           createShader vertexShader vertexKernel; createShader mixedShader mixedKernel; createShader flatShader flatKernel
           Cmd.CreateBindGroupLayout(layout, { Entries = setup.Slots; Label = "cube" })
           createGroup mixedGroup setup.SlotA setup.SlotB; createGroup flatGroup flatView flatView
           createPipeline mixedPipeline mixedShader; createPipeline flatPipeline flatShader
           for face in 0 .. 5 do Cmd.WriteTextureLayer(cube, uint32 face, face, 0UL, 4u, 0u, 0u, 1u, 1u)
           Cmd.WriteTexture(flat, 6, 8u, 2u, 1u) |]
    Array.concat [ textures; views; rest ]

let render id prepared steps =
    let commandBuffer: GpuCommandBuffer = { Id = id }
    let color: RenderPassColorAttachment =
        { View = targetView; LoadOp = Clear; StoreOp = Store; ClearValue = { R = 0.f; G = 0.f; B = 0.f; A = 0.f } }
    let start = Cmd.BeginRenderPass { ColorAttachments = [| color |]; DepthStencilAttachment = Option.None; Label = "cube" }
    Array.concat [ [| Cmd.BeginEncoder |]; Array.map Cmd.PrepareSampledTexture prepared; [| start |]; steps
                   [| Cmd.EndRenderPass; Cmd.Finish commandBuffer; Cmd.Submit [| commandBuffer |] |] ]
let scene setup steps = Array.append (create setup) (render 18UL [| cube; flat |] steps)
let point = Cmd.Draw(1u, 1u, 0u, 0u)
let useFlatGroup, useFlatPipeline = Cmd.SetBindGroup(0u, flatGroup), Cmd.SetRenderPipeline flatPipeline
let drawMixed = [| Cmd.SetBindGroup(0u, mixedGroup); Cmd.SetRenderPipeline mixedPipeline; point |] // group before pipeline
let switched = Array.append drawMixed [| useFlatGroup; useFlatPipeline; point |]

let session () = new Service.Session(software (), Option.None)
/// Run one batch and present the target.
let submit (s: Service.Session) serial commands grants =
    let batch: Protocol.Batch = { Serial = serial; Commands = Codec.encode commands |> unwrap "commands"; Grants = grants }
    let bytes = Service.encode batch (uint32 target.Id) |> unwrap "frame"
    s.Submit(serial, bytes, bytes.Length)
let expect label (expected: Service.Output) actual =
    if actual <> Ok expected then failwithf "%s: expected %A, got %A" label expected actual
    printfn "PASS: %s" label

let accepted () =
    use s = session ()
    submit s 1UL (scene valid drawMixed) grants |> expect "cube beside a linear, repeating 2D texture" mixedPixel
    // From here on, only the group and pipeline keep these alive.
    let destroyed =
        [| Cmd.DestroyTexture cube; Cmd.DestroyTexture flat; Cmd.DestroyTextureView cubeView; Cmd.DestroyTextureView flatView
           Cmd.DestroySampler cubeSampler; Cmd.DestroySampler flatSampler
           Cmd.DestroyShaderModule vertexShader; Cmd.DestroyShaderModule mixedShader |]
    submit s 2UL (Array.append destroyed (render 19UL [||] drawMixed)) [||] |> expect "draw after destroying dependencies" mixedPixel
    use other = session ()
    submit other 1UL (scene valid switched) grants |> expect "switch to a 2D group and pipeline" flatPixel

let refused () =
    // Planning accepts this sampler but the software device refuses it. As the first command,
    // it turns any batch that gets past planning into exactly this error.
    let trap = Cmd.CreateSampler({ Id = 1UL }, { nearest with Compare = Some Less })
    let backendError: Result<Service.Output, string> = Error "Comparison and anisotropic samplers are unsupported"
    let attempt setup steps =
        use s = session ()
        submit s 1UL (Array.append [| trap |] (scene setup steps)) grants
    for steps in [ drawMixed; switched ] do
        if attempt valid steps <> backendError then failwith "Control batch did not reach the backend"
    let refuse label setup steps =
        match attempt setup steps with
        | Error message as outcome when outcome <> backendError -> printfn "PASS: refused %s (%s)" label message
        | outcome -> failwithf "%s: expected a refusal before execution, got %A" label outcome
    refuse "2D view in the cube slot" { valid with SlotA = flatView } drawMixed
    refuse "cube view in the 2D slot" { valid with SlotB = cubeView } drawMixed
    refuse "cube group kept for a 2D pipeline" valid (Array.append drawMixed [| useFlatPipeline; point |])
    refuse "2D group set under a cube pipeline" valid (Array.append drawMixed [| useFlatGroup; point |])
    refuse "linear cube sampler" { valid with SamplerA = { nearest with MagFilter = Linear } } drawMixed
    refuse "repeating cube sampler" { valid with SamplerA = { nearest with AddressModeU = Repeat } } drawMixed
    refuse "missing cube sampler" { valid with Slots = valid.Slots |> Array.filter (fun e -> e.Binding <> 136u) } drawMixed
    for binding in [ 8u; 136u ] do
        let hide (e: BindGroupLayoutEntry) = if e.Binding = binding then { e with Visibility = ShaderStage.Vertex } else e
        refuse (sprintf "vertex-only binding %d" binding) { valid with Slots = Array.map hide valid.Slots } drawMixed

streamed ()
accepted ()
refused ()
