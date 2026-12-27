#load "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"

open System
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Gpu.Ir

let ok = function Ok v -> v | Error e -> failwith e
let equal expected actual = if expected <> actual then failwithf "Expected %A, got %A" expected actual
let rejected f =
    try f (); failwith "Expected validation failure" with :? InvalidOperationException -> ()
let kernel stage count code : Kernel =
    { Stage=stage; Name="main"; NextId=count; Body={ Instrs=code }; SharedBytes=0
      Inputs=[]; Outputs=[]; Uniforms=[]; Buffers=[]; Textures=[] }
let test () =
    use gpu = SoftwareDevice.create () |> ok
    let shader k = gpu.CreateShaderModule { Source=IrBytes(Gpu.IrBinary.encode k); Label="" } |> ok
    let buffer n usage = gpu.CreateBuffer { Size=uint64 n; Usage=usage ||| BufferUsage.CopyDst; Label="" }
    let read b n =
        let data = Array.zeroCreate n
        gpu.ReadBuffer(b,0UL,data)
        data
    let submit (encoder:IGpuCommandEncoder) =
        let cmds = [|encoder.Finish()|]
        let f = gpu.Submit cmds
        equal true (gpu.WaitFence(f,0UL))
        rejected (fun () -> gpu.Submit cmds |> ignore)
    let u = Scalar U32
    let sum =
        kernel (Compute(4,1,1)) 8 [
            Instr.Const(0,u,CU32 0u); Instr.Const(1,u,CU32 4u)
            Instr.LoadBuiltin(2,u,Builtin.GlobalInvocationIdX)
            Instr.AtomicShared(3,u,AAdd,0,2); Instr.Barrier
            Instr.LoadShared(4,u,0); Instr.Bin(5,u,BinOp.Mul,2,1)
            Instr.LoadBuffer(6,u,0,5); Instr.Bin(7,u,BinOp.Add,6,4); Instr.StoreBuffer(0,5,7) ]
    let sm = shader { sum with Buffers=[{ Name="out"; Binding=0; ElementTy=u }]; SharedBytes=4 }
    let layout ro = gpu.CreateBindGroupLayout { Entries=[|{ Binding=0u; Visibility=ShaderStage.Compute; Type=StorageBuffer ro }|]; Label="" }
    let pipe l = gpu.CreateComputePipeline { BindGroupLayouts=[|l|]; Shader=sm; EntryPoint="main"; Label="" }
    equal true (Result.isError (pipe (layout true)))
    let rw = layout false
    let cp = pipe rw |> ok
    let b = buffer 40 BufferUsage.Storage
    let group = gpu.CreateBindGroup { Layout=rw; Entries=[|{ Binding=0u; Resource=BufferBinding(b,4UL,32UL) }|]; Label="" }
    let enc = gpu.CreateCommandEncoder()
    let compute = enc.BeginComputePass ""
    compute.SetPipeline cp
    compute.SetBindGroup(0u,group)
    compute.DispatchWorkgroups(2u,1u,1u)
    rejected (fun () -> enc.Finish() |> ignore)
    compute.End()
    gpu.WriteBuffer(b,4UL,BitConverter.GetBytes 5u)
    submit enc
    let bytes = read b 40
    equal [|0u;11u;6u;6u;6u;22u;22u;22u;22u;0u|] (Array.init 10 (fun i -> BitConverter.ToUInt32(bytes,i*4)))
    rejected (fun () -> gpu.WriteBuffer(b,UInt64.MaxValue,[|1uy|]))
    let vec = Vec(F32,4)
    let vs = kernel Stage.Vertex 2 [Instr.LoadInput(0,vec,0); Instr.StoreBuiltin(Builtin.Position,0); Instr.LoadInput(1,vec,1); Instr.StoreOutput(0,1)]
    let fs = kernel Fragment 1 [Instr.LoadInput(0,vec,0); Instr.StoreOutput(0,0)]
    let vertex = shader { vs with Inputs=[{Index=0;Ty=vec;Name="p"};{Index=1;Ty=vec;Name="c"}]; Outputs=[{Index=0;Ty=vec;Name="color"}] }
    let fragment = shader { fs with Inputs=[{Index=0;Ty=vec;Name="color"}]; Outputs=[{Index=0;Ty=vec;Name="out"}] }
    let alpha = { SrcFactor=SrcAlpha; DstFactor=OneMinusSrcAlpha; Operation=Add }
    let rp = gpu.CreateRenderPipeline {
                BindGroupLayouts=[||]; Label=""; VertexShader=vertex; VertexEntryPoint="main"; FragmentShader=Some fragment; FragmentEntryPoint="main"
                VertexBuffers=[|{ ArrayStride=32UL; StepMode=VertexStepMode.Vertex; Attributes=[|{Format=Float32x4;Offset=0UL;ShaderLocation=0u};{Format=Float32x4;Offset=16UL;ShaderLocation=1u}|] }|]
                Targets=[|{Format=RGBA8Unorm;Blend=Some { Color=alpha; Alpha=alpha };WriteMask=ColorWriteMask.Red ||| ColorWriteMask.Green}|]
                DepthStencil=Some {Format=Depth32Float;DepthWriteEnabled=true;DepthCompare=Less}
                Primitive={Topology=TriangleList;FrontFace=CCW;CullMode=CullMode.None} } |> ok
    let points = [|for z in [0.3f;0.8f] do
                      for x,y in [(-1f,-1f);(1f,-1f);(1f,1f);(-1f,1f)] do
                          yield! [|x;y;z;1f;1f;z;0f;0.5f|]|] |> Array.collect BitConverter.GetBytes
    let vb,ib = buffer points.Length BufferUsage.Vertex,buffer 14 BufferUsage.Index
    gpu.WriteBuffer(vb,0UL,points)
    gpu.WriteBuffer(ib,0UL,[|99us;0us;1us;2us;0us;2us;3us|] |> Array.collect BitConverter.GetBytes)
    let texture fmt = gpu.CreateTexture {Width=4u;Height=4u;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=fmt;Usage=TextureUsage.CopySrc ||| TextureUsage.CopyDst ||| TextureUsage.RenderAttachment;Label=""}
    let view t = gpu.CreateTextureView(t,{ Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
    let target,depth = texture RGBA8Unorm,texture Depth32Float
    let encoder = gpu.CreateCommandEncoder()
    let pass = encoder.BeginRenderPass {
                    Label=""; ColorAttachments=[|{View=view target;LoadOp=Clear;StoreOp=Store;ClearValue={R=0f;G=0f;B=1f;A=1f}}|]
                    DepthStencilAttachment=Some {View=view depth;DepthLoadOp=Clear;DepthStoreOp=Store;DepthClearValue=1f;StencilLoadOp=Clear;StencilStoreOp=Store;StencilClearValue=0u} }
    pass.SetPipeline rp
    pass.SetVertexBuffer(0u,vb,0UL)
    pass.SetIndexBuffer(ib,Uint16,2UL)
    pass.SetScissorRect(1u,1u,2u,2u)
    for baseVertex in [0;4] do pass.DrawIndexed(6u,1u,0u,baseVertex,0u)
    pass.End()
    let rb = buffer 24 BufferUsage.CopySrc
    encoder.CopyTextureToBuffer(target,1u,1u,2u,2u,rb,4UL,12u)
    submit encoder
    let pixels = read rb 24
    let pixel = [|128uy;38uy;255uy;255uy|]
    equal (Array.concat [Array.zeroCreate 4;pixel;pixel;Array.zeroCreate 4;pixel;pixel]) pixels
    let copy = gpu.CreateCommandEncoder()
    let tmp = texture RGBA8Unorm
    copy.CopyBufferToTexture(rb,4UL,12u,tmp,2u,2u,2u,2u)
    copy.CopyTextureToTexture(tmp,target,4u,4u)
    copy.CopyTextureToBuffer(target,1u,2u,2u,1u,rb,0UL,8u)
    submit copy
    equal (Array.append (Array.zeroCreate 4) pixel) (read rb 8)

    // Filter a two-texel sRGB image in linear space, then write a BGRA storage image.
    let input = gpu.CreateTexture {Width=2u;Height=1u;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=RGBA8UnormSrgb;Usage=TextureUsage.CopyDst ||| TextureUsage.TextureBinding;Label=""}
    gpu.WriteTexture(input,[|255uy;0uy;0uy;255uy;0uy;128uy;0uy;255uy|],8u,2u,1u)
    let output = gpu.CreateTexture {Width=1u;Height=1u;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=BGRA8Unorm;Usage=TextureUsage.CopySrc ||| TextureUsage.StorageBinding;Label=""}
    let sampler = gpu.CreateSampler {
                    AddressModeU=ClampToEdge; AddressModeV=ClampToEdge; AddressModeW=ClampToEdge
                    MagFilter=Linear; MinFilter=Nearest; MipmapFilter=Nearest; MaxAnisotropy=1f; Compare=Option.None }
    let sampleLayout = gpu.CreateBindGroupLayout {
                            Entries=[|{ Binding=4u; Visibility=ShaderStage.Compute; Type=CombinedImageSampler }
                                      { Binding=7u; Visibility=ShaderStage.Compute; Type=StorageTexture }|];Label="" }
    let sampleGroup = gpu.CreateBindGroup {
                        Layout=sampleLayout; Label=""
                        Entries=[|{ Binding=7u; Resource=TextureViewBinding(view output) }
                                  { Binding=4u; Resource=CombinedImageSamplerBinding(view input,sampler) }|] }
    let sample = kernel (Compute(1,1,1)) 3 [
        Instr.Const(0,Vec(F32,2),CVec [CF32 0.5f;CF32 0.5f]); Instr.SampleTexture(1,vec,4,0)
        Instr.Const(2,Vec(I32,2),CVec [CI32 0;CI32 0]); Instr.StoreImage(7,2,1) ]
    let sampleModule = shader { sample with Textures=[{Binding=4;Name="in"};{Binding=7;Name="out"}] }
    let samplePipeline = gpu.CreateComputePipeline { BindGroupLayouts=[|sampleLayout|]; Shader=sampleModule; EntryPoint="main"; Label="" } |> ok
    let submitImage = gpu.CreateCommandEncoder()
    let task = submitImage.BeginComputePass ""
    task.SetPipeline samplePipeline
    task.SetBindGroup(0u,sampleGroup)
    task.DispatchWorkgroups(1u,1u,1u)
    task.End()
    submitImage.CopyTextureToBuffer(output,0u,0u,1u,1u,rb,0UL,4u)
    submit submitImage
    equal [|0uy;28uy;128uy;255uy|] (read rb 4)
    let bad = kernel (Compute(1,1,1)) 3 [
        Instr.Const(0,Scalar Bool,CBool false)
        Instr.If(0,{Instrs=[Instr.Const(1,u,CU32 1u)]},{Instrs=[]})
        Instr.Bin(2,u,BinOp.Add,1,1) ]
    equal true (Result.isError (gpu.CreateShaderModule { Source=IrKernel bad; Label="" }))
    let stale = gpu.CreateCommandEncoder()
    stale.CopyBufferToBuffer(rb,0UL,b,0UL,4UL)
    let cmd = stale.Finish()
    gpu.DestroyBuffer rb
    rejected (fun () -> gpu.Submit [|cmd|] |> ignore)

test ()
