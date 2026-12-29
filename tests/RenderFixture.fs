module RenderFixture

open System
open Gpu.Ir
open Rbt.Gpu.Device
open Rbt.Gpu.Hardware

let ok = function Ok x -> x | Error e -> failwith e
let vec n = Vec(F32,n)
let attr index n name : InputDecl = { Index=index; Ty=vec n; Name=name }
let uv : OutputDecl = { Index=0; Ty=vec 2; Name="uv" }
let vs : Kernel =
    { Name="textured"; Stage=Stage.Vertex; Inputs=[attr 0 4 "pos"; attr 1 2 "uv"]; Outputs=[uv]
      Textures=[]; Uniforms=[]; Buffers=[]; SharedBytes=0; NextId=2
      Body={ Instrs=[Instr.LoadInput(0,vec 4,0); Instr.LoadInput(1,vec 2,1)
                     Instr.StoreBuiltin(Builtin.Position,0); Instr.StoreOutput(0,1); Instr.Return] } }
let ps : Kernel =
    { vs with Name="sample"; Stage=Stage.Fragment; Inputs=[attr 0 2 "uv"]; Outputs=[{Index=0;Ty=vec 4;Name="color"}]
              Textures=[{Binding=0;Name="tex"}]
              Body={ Instrs=[Instr.LoadInput(0,vec 2,0); Instr.SampleTexture(1,vec 4,0,0); Instr.StoreOutput(0,1); Instr.Return] } }

let samplerState =
    { AddressModeU=ClampToEdge;AddressModeV=ClampToEdge;AddressModeW=ClampToEdge;MagFilter=Nearest;MinFilter=Nearest;MipmapFilter=Nearest;MaxAnisotropy=1.f;Compare=Option.None }

let pipelineState vertex fragment layouts : RenderPipelineDescriptor =
    let blend = {SrcFactor=SrcAlpha;DstFactor=OneMinusSrcAlpha;Operation=BlendOperation.Add}
    {   Label="indexed"; VertexShader=vertex; VertexEntryPoint="main"; FragmentShader=Some fragment; FragmentEntryPoint="main"
        BindGroupLayouts=layouts; DepthStencil=Some {Format=Depth32Float;DepthWriteEnabled=true;DepthCompare=Less}
        Primitive={Topology=TriangleList;FrontFace=CCW;CullMode=CullMode.None}
        Targets=[|{Format=BGRA8Unorm;WriteMask=ColorWriteMask.All;Blend=Some {Color=blend;Alpha={blend with SrcFactor=One}}}|]
        VertexBuffers=[|{ArrayStride=24UL;StepMode=VertexStepMode.Vertex;Attributes=[|
                            {Format=Float32x4;Offset=0UL;ShaderLocation=0u};{Format=Float32x2;Offset=16UL;ShaderLocation=1u}|]}|] }

let run (device:IGpuDevice) =
    use d = device
    let shader (k:Kernel) = d.CreateShaderModule {Source=IrKernel k; Label=k.Name} |> ok
    let layout = d.CreateBindGroupLayout {Label="sample";Entries=[|{Binding=0u;Visibility=ShaderStage.Fragment;Type=CombinedImageSampler}|]}
    let pipeline = d.CreateRenderPipeline (pipelineState (shader vs) (shader ps) [|layout|]) |> ok
    let image w h fmt usage =
        let tex = d.CreateTexture {Width=w;Height=h;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=fmt;Usage=usage;Label="image"}
        tex,d.CreateTextureView(tex,{Format=Option.None;BaseMipLevel=0u;MipLevelCount=1u;BaseArrayLayer=0u;ArrayLayerCount=1u})
    let target = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc
    let color,cv = image 8u 8u BGRA8Unorm target
    let depth,dv = image 8u 8u Depth32Float target
    let sampled,sv = image 2u 1u RGBA8Unorm (TextureUsage.TextureBinding ||| TextureUsage.CopyDst)
    d.WriteTexture(sampled,[|255uy;0uy;0uy;128uy;0uy;255uy;0uy;128uy|],8u,2u,1u)
    let sampler = d.CreateSampler samplerState
    let group = d.CreateBindGroup {Layout=layout;Label="sample";Entries=[|{Binding=0u;Resource=CombinedImageSamplerBinding(sv,sampler)}|]}
    let buffer n usage = d.CreateBuffer {Size=uint64 n;Usage=usage;Label="data"}
    let upload (a:Array) usage =
        let bytes = Array.zeroCreate<byte> (Buffer.ByteLength a)
        Buffer.BlockCopy(a,0,bytes,0,bytes.Length)
        let b = buffer bytes.Length (usage ||| BufferUsage.CopyDst)
        d.WriteBuffer(b,0UL,bytes)
        b
    // First triangle covers x+y<7, with U varying from left to right. The
    // farther triangle samples green everywhere and must fail depth testing.
    let verts = upload [|for z in [0.25f;0.75f] do
                             for x,y in [1.f,-1.f; -1.f,1.f; -1.f,-1.f] do
                                 yield! [|x;y;z;1.f;(if z>0.5f then 1.f else (x+1.f)/2.f);0.5f|]|] BufferUsage.Vertex
    let idx = upload [|99us;2us;0us;1us;5us;3us;4us;99us|] BufferUsage.Index
    let readback = buffer 512 BufferUsage.CopyDst
    let enc = d.CreateCommandEncoder()
    let pass = enc.BeginRenderPass {
        Label="draw"; ColorAttachments=[|{View=cv;LoadOp=Clear;StoreOp=Store;ClearValue={R=0.f;G=0.f;B=1.f;A=1.f}}|]
        DepthStencilAttachment=Some {View=dv;DepthLoadOp=Clear;DepthStoreOp=Store;DepthClearValue=1.f;StencilLoadOp=Clear;StencilStoreOp=Discard;StencilClearValue=0u} }
    pass.SetPipeline pipeline
    pass.SetBindGroup(0u,group)
    pass.SetVertexBuffer(0u,verts,0UL)
    pass.SetIndexBuffer(idx,Uint16,0UL)
    pass.DrawIndexed(6u,1u,1u,0,0u)
    pass.End()
    enc.CopyTextureToBuffer(color,0u,0u,8u,8u,readback,0UL,32u)
    enc.CopyTextureToBuffer(depth,0u,0u,8u,8u,readback,256UL,32u)
    let fence = d.Submit [|enc.Finish()|]
    if not (d.WaitFence(fence,5_000_000_000UL)) then failwith "draw timed out"
    let bytes = Array.zeroCreate<byte> 512
    d.ReadBuffer(readback,0UL,bytes)
    for y in 0..7 do
        for x in 0..7 do
            if x+y <> 7 then // don't rely on the edge tie convention
                let off = (y*8+x)*4
                let pixel,z = BitConverter.ToUInt32(bytes,off),BitConverter.ToSingle(bytes,off+256)
                let expected = if x+y>7 then 0xff0000ffu elif x<4 then 0xff80007fu else 0xff00807fu
                let depth = if x+y>7 then 1.f else 0.25f
                if pixel <> expected || abs(z-depth)>0.00001f || not (Single.IsFinite z) then
                    failwithf "%s (%d,%d) pixel=%08x depth=%g; expected %08x %g" d.DeviceName x y pixel z expected depth
    printfn "%s indexed texture, interpolation, blend and depth passed" d.DeviceName
