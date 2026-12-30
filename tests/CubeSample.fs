/// Cube sampling checks for any IGpuDevice that also implements ITextureLayerWriter.
/// Callers own the device; resources created here live until it is disposed.
module CubeSample

open System
open Rbt.Gpu.Device
open Gpu.Ir

let ok = function Ok v -> v | Error e -> failwith e
let equal expected actual = if expected <> actual then failwithf "Expected %A, got %A" expected actual

let vec2,vec3,vec4 = Vec(F32,2),Vec(F32,3),Vec(F32,4)
let kernel stage count code : Kernel =
    { Stage=stage; Name="main"; NextId=count; Body={ Instrs=code }; SharedBytes=0
      Inputs=[]; Outputs=[]; Uniforms=[]; Buffers=[]; Textures=[] }
let vertexIr =
    { kernel Stage.Vertex 2 [
        Instr.LoadInput(0,vec4,0); Instr.StoreBuiltin(Builtin.Position,0)
        Instr.LoadInput(1,vec3,1); Instr.StoreOutput(0,1) ] with
        Inputs=[{Index=0;Ty=vec4;Name="p"};{Index=1;Ty=vec3;Name="d"}]
        Outputs=[{Index=0;Ty=vec3;Name="direction"}] }
// Cube texel plus a D2 texel chosen by the signs of the direction's x and y.
let fragmentIr =
    { kernel Fragment 7 [
        Instr.LoadInput(0,vec3,0)
        Instr.SampleCubeWithSampler(1,vec4,0,1,0)
        Instr.Extract(2,Scalar F32,0,0); Instr.Extract(3,Scalar F32,0,1); Instr.Compose(4,vec2,[2;3])
        Instr.SampleTextureWithSampler(5,vec4,2,1,4)
        Instr.Bin(6,vec4,BinOp.Add,1,5); Instr.StoreOutput(0,6) ] with
        Inputs=[{Index=0;Ty=vec3;Name="direction"}]
        Outputs=[{Index=0;Ty=vec4;Name="out"}]
        Textures=[{Binding=0;Name="cube"};{Binding=2;Name="flat"}] }

// Fixed expectations, in layer order: direction, face, texel.
let fixedSamples = [|
    (1,0,0),0,(2,2);   (-1,0,0),1,(2,2);   (0,1,0),2,(2,2);   (0,-1,0),3,(2,2);   (0,0,1),4,(2,2);   (0,0,-1),5,(2,2)
    (4,1,3),0,(0,1);   (-4,1,-3),1,(0,1);  (-3,4,-1),2,(0,1); (-3,-4,1),3,(0,1);  (-3,1,4),4,(0,1);  (3,1,-4),5,(0,1)
    (4,-1,-3),0,(3,2); (-4,-1,3),1,(3,2);  (3,4,1),2,(3,2);   (3,-4,-1),3,(3,2);  (3,-1,4),4,(3,2);  (-3,-1,-4),5,(3,2)
    (4,3,-1),0,(2,0);  (-4,3,1),1,(2,0);   (1,4,-3),2,(2,0);  (1,-4,3),3,(2,0);   (1,3,4),4,(2,0);   (-1,3,-4),5,(2,0) |]
// Every texel of -Y, the face that is partially updated.
let updatedFace = 3
let samples = Array.append fixedSamples [|for y in 0..3 do for x in 0..3 -> (2*x-3,-4,3-2*y),updatedFace,(x,y)|]

// Distinct per face and texel, and unequal under any flip, transpose or channel swap.
let rgba n = [|n+1;n+100;200-n;n|]
let original face x y = rgba (face*16+y*4+x)
// The update replaces texels (2..3, 1..2) of its face.
let inUpdate face x y = face = updatedFace && x >= 2 && (y = 1 || y = 2)
let updated face x y = if inUpdate face x y then rgba (96+(y-1)*2+x-2) else original face x y
// Cube regions never written read as zero, alpha included.
let unwritten (_:int) (_:int) (_:int) = [|0;0;0;0|]
let onlyUpdate face x y = if inUpdate face x y then updated face x y else unwritten face x y
let flatRgba k = [|k*10;k*11;k*12;50+k*20|]

let size = 8
let expected texel =
    let image = Array.zeroCreate<byte> (size*size*4)
    samples |> Array.iteri (fun i ((dx,dy,_),face,(x,y)) ->
        let flat = flatRgba ((if dy > 0 then 2 else 0)+(if dx > 0 then 1 else 0))
        Array.map2 (fun a b -> byte (a+b)) (texel face x y) flat |> Array.iteri (fun c v -> image[i*4+c] <- v))
    image

let cubeDesc format : TextureDescriptor =
    { Width=4u;Height=4u;DepthOrArrayLayers=6u;MipLevelCount=1u;Dimension=TextureDimension.Cube;Format=format
      Usage=TextureUsage.TextureBinding ||| TextureUsage.CopyDst;Label="" }
let flatDesc = { cubeDesc RGBA8Unorm with Width=2u;Height=2u;DepthOrArrayLayers=1u;Dimension=D2 }
let cubeViewDesc : TextureViewDescriptor =
    { Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=6u }
let flatViewDesc = { cubeViewDesc with ArrayLayerCount=1u }
let samplerDesc : SamplerDescriptor =
    { AddressModeU=ClampToEdge; AddressModeV=ClampToEdge; AddressModeW=ClampToEdge
      MagFilter=Nearest; MinFilter=Nearest; MipmapFilter=Nearest; MaxAnisotropy=1f; Compare=Option.None }

let compile (gpu:IGpuDevice) k = gpu.CreateShaderModule { Source=IrBytes(Gpu.IrBinary.encode k); Label="" }
let draw (pass:IGpuRenderPass) group =
    pass.SetBindGroup(0u,group)
    pass.Draw(uint32 samples.Length,1u,0u,0u)

/// One set of resources. The cube starts unwritten; everything else is ready to draw.
type Scene(gpu:IGpuDevice,format:TextureFormat) =
    let layers = match box gpu with :? ITextureLayerWriter as w -> w | _ -> failwith "No ITextureLayerWriter"
    let store (c:int[]) = (if format = BGRA8Unorm then [|c[2];c[1];c[0];c[3]|] else c) |> Array.map byte

    let cube = gpu.CreateTexture(cubeDesc format)
    let flat = gpu.CreateTexture flatDesc
    let cubeView = gpu.CreateTextureView(cube,cubeViewDesc)
    let flatView = gpu.CreateTextureView(flat,flatViewDesc)
    do gpu.WriteTexture(flat,[|for k in 0..3 do yield! flatRgba k |> Array.map byte|],8u,2u,2u)

    let layout =
        let entry binding kind : BindGroupLayoutEntry = { Binding=binding; Visibility=ShaderStage.Fragment; Type=kind }
        gpu.CreateBindGroupLayout { Entries=[|entry 0u SampledTexture; entry 1u Sampler; entry 2u SampledTexture|]; Label="" }
    let bind cubeSlot sampler flatSlot =
        gpu.CreateBindGroup {
            Layout=layout; Label=""
            Entries=[|{ Binding=0u; Resource=TextureViewBinding cubeSlot }
                      { Binding=1u; Resource=SamplerBinding(gpu.CreateSampler sampler) }
                      { Binding=2u; Resource=TextureViewBinding flatSlot }|] }
    let group = bind cubeView samplerDesc flatView

    let pipeline =
        gpu.CreateRenderPipeline {
            BindGroupLayouts=[|layout|]; Label=""; DepthStencil=Option.None
            VertexShader=compile gpu vertexIr |> ok; VertexEntryPoint="main"
            FragmentShader=Some (compile gpu fragmentIr |> ok); FragmentEntryPoint="main"
            VertexBuffers=[|{ ArrayStride=28UL; StepMode=VertexStepMode.Vertex
                              Attributes=[|{Format=Float32x4;Offset=0UL;ShaderLocation=0u};{Format=Float32x3;Offset=16UL;ShaderLocation=1u}|] }|]
            Targets=[|{Format=RGBA8Unorm;Blend=Option.None;WriteMask=ColorWriteMask.All}|]
            Primitive={Topology=PointList;FrontFace=CCW;CullMode=CullMode.None} } |> ok
    // Sample i is one point at the center of pixel (i % size, i / size).
    let points =
        samples
        |> Array.mapi (fun i ((dx,dy,dz),_,_) ->
            let center p = (float32 p+0.5f)*2f/float32 size-1f
            [|center (i%size);center (i/size);0f;1f;float32 dx;float32 dy;float32 dz|])
        |> Array.concat |> Array.collect BitConverter.GetBytes
    let vertices = gpu.CreateBuffer { Size=uint64 points.Length; Usage=BufferUsage.Vertex ||| BufferUsage.CopyDst; Label="" }
    do gpu.WriteBuffer(vertices,0UL,points)
    let target =
        gpu.CreateTexture { flatDesc with Width=uint32 size;Height=uint32 size;Usage=TextureUsage.RenderAttachment ||| TextureUsage.CopySrc }
    let targetView = gpu.CreateTextureView(target,flatViewDesc)
    let readback = gpu.CreateBuffer { Size=uint64 (size*size*4); Usage=BufferUsage.CopyDst; Label="" }
    let beginPass (encoder:IGpuCommandEncoder) =
        let pass = encoder.BeginRenderPass {
                        Label=""; DepthStencilAttachment=Option.None
                        ColorAttachments=[|{View=targetView;LoadOp=Clear;StoreOp=Store;ClearValue={R=0f;G=0f;B=0f;A=0f}}|] }
        pass.SetPipeline pipeline
        pass.SetVertexBuffer(0u,vertices,0UL)
        pass
    let submit group (beforeSubmit:unit -> unit) =
        let encoder = gpu.CreateCommandEncoder()
        let pass = beginPass encoder
        draw pass group
        pass.End()
        encoder.CopyTextureToBuffer(target,0u,0u,uint32 size,uint32 size,readback,0UL,uint32 size*4u)
        let commands = encoder.Finish()
        beforeSubmit ()
        gpu.WaitFence(gpu.Submit [|commands|],5_000_000_000UL)

    member _.Layers = layers
    member _.Cube = cube
    member _.Flat = flat
    member _.CubeView = cubeView
    member _.FlatView = flatView
    member _.Group = group
    member _.Bind cubeSlot sampler flatSlot = bind cubeSlot sampler flatSlot
    member _.BeginPass() = beginPass (gpu.CreateCommandEncoder())

    /// Writes all six faces in full.
    member _.WriteOriginal() =
        for face in 0..5 do
            let data = [|for y in 0..3 do for x in 0..3 do yield! store (original face x y)|]
            layers.WriteTextureLayer(cube,uint32 face,data,0UL,16u,0u,0u,4u,4u)

    /// 3 leading bytes, a 13-byte pitch for 8-byte rows, and an unpadded last row.
    member _.WriteUpdate() =
        let row y = [|for x in 2..3 do yield! store (updated updatedFace x y)|]
        let data = Array.concat [Array.create 3 0xEEuy; row 1; Array.create 5 0xEEuy; row 2]
        layers.WriteTextureLayer(cube,uint32 updatedFace,data,3UL,13u,2u,1u,2u,2u)

    /// Encodes, submits and waits; returns the fence result.
    member _.Submit group beforeSubmit = submit group beforeSubmit

    /// Draws with the retained bind group and returns the pixels.
    member _.Render beforeSubmit =
        equal true (submit group beforeSubmit)
        let pixels = Array.zeroCreate<byte> (size*size*4)
        gpu.ReadBuffer(readback,0UL,pixels)
        pixels

/// Valid commands only.
let run (gpu:IGpuDevice) : unit =
    for format in [RGBA8Unorm;BGRA8Unorm] do
        let scene = Scene(gpu,format)
        // The cube's first write is partial. A second clear would erase it from the repeated draw.
        scene.WriteUpdate()
        for _ in 1..2 do scene.Render ignore |> equal (expected onlyUpdate)

        scene.WriteOriginal()
        scene.Render ignore |> equal (expected original)

        // Same bind group, written between encoding and submit. The repeated draw writes nothing.
        scene.Render (fun () -> scene.WriteUpdate()) |> equal (expected updated)
        scene.Render ignore |> equal (expected updated)

/// Submits run's draw with one wrong texture dimension: the cube view in the D2 slot,
/// or the D2 view in the cube slot. The caller expects this to be rejected.
let drawMismatch (gpu:IGpuDevice) (cubeAt2D:bool) : unit =
    let scene = Scene(gpu,RGBA8Unorm)
    scene.WriteOriginal()
    let view = if cubeAt2D then scene.CubeView else scene.FlatView
    scene.Submit (scene.Bind view samplerDesc view) ignore |> ignore
