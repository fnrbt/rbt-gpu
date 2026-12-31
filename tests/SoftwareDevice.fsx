#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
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
    let pipelineDesc : RenderPipelineDescriptor = {
                BindGroupLayouts=[||]; Label=""; VertexShader=vertex; VertexEntryPoint="main"; FragmentShader=Some fragment; FragmentEntryPoint="main"
                VertexBuffers=[|{ ArrayStride=32UL; StepMode=VertexStepMode.Vertex; Attributes=[|{Format=Float32x4;Offset=0UL;ShaderLocation=0u};{Format=Float32x4;Offset=16UL;ShaderLocation=1u}|] }|]
                Targets=[|{Format=RGBA8Unorm;Blend=Some { Color=alpha; Alpha=alpha };WriteMask=ColorWriteMask.Red ||| ColorWriteMask.Green}|]
                DepthStencil=Some {Format=Depth32Float;DepthWriteEnabled=true;DepthCompare=Less}
                Primitive={Topology=TriangleList;FrontFace=CCW;CullMode=CullMode.None} }
    let rp = gpu.CreateRenderPipeline pipelineDesc |> ok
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

    // Draw vertices, given in pixel coordinates with a color, over a cleared 4x4 target and read it all back.
    let drawVertices (desc:RenderPipelineDescriptor) blend (clear:Color4) (points:(float32*float32*float32[])[]) =
        let target = { desc.Targets[0] with Blend=blend; WriteMask=ColorWriteMask.All }
        let pipeline = gpu.CreateRenderPipeline { desc with Targets=[|target|]; DepthStencil=Option.None } |> ok
        let data =
            points
            |> Array.collect (fun (x,y,rgba) -> Array.append [|x/2f-1f;y/2f-1f;0f;1f|] rgba)
            |> Array.collect BitConverter.GetBytes
        let vertices,image,result = buffer data.Length BufferUsage.Vertex,texture RGBA8Unorm,buffer 64 BufferUsage.CopySrc
        gpu.WriteBuffer(vertices,0UL,data)
        let e = gpu.CreateCommandEncoder()
        let p = e.BeginRenderPass {
                    Label=""; DepthStencilAttachment=Option.None
                    ColorAttachments=[|{View=view image;LoadOp=Clear;StoreOp=Store;ClearValue=clear}|] }
        p.SetPipeline pipeline
        p.SetVertexBuffer(0u,vertices,0UL)
        p.Draw(uint32 points.Length,1u,0u,0u)
        p.End()
        e.CopyTextureToBuffer(image,0u,0u,4u,4u,result,0UL,16u)
        submit e
        read result 64
    let drawQuad blend clear (left,top,right,bottom) rgba =
        [|(left,top);(right,top);(right,bottom);(left,top);(right,bottom);(left,bottom)|]
        |> Array.map (fun (x,y) -> x,y,rgba)
        |> drawVertices pipelineDesc (Some { Color=blend; Alpha=blend }) clear

    // UNORM blending clamps the source first (red 2, blue -1), then rounds each product.
    // Green is round(1*128/255) + round(2*127/255) = 2; rounding only the sum would give 1.
    drawQuad alpha {R=0f;G=2f/255f;B=10f/255f;A=0f} (0f,0f,4f,4f) [|2f;1f/255f;-1f;128f/255f|]
    |> equal (Array.replicate 16 [|128uy;2uy;5uy;64uy|] |> Array.concat)

    // Edges 1/1024 px past pixel centers snap back onto them with 8 subpixel bits. The top-left
    // rule then keeps centers 1.5 and 2.5 but not 3.5. Additive blending exposes double shading
    // on the diagonal, which also runs through pixel centers.
    let additive = { SrcFactor=BlendFactor.One; DstFactor=BlendFactor.One; Operation=BlendOperation.Add }
    let near,far = 1.5f+1f/1024f,3.5f+1f/1024f
    drawQuad additive {R=0f;G=0f;B=0f;A=0f} (near,near,far,far) (Array.create 4 (64f/255f))
    |> equal [|for y in 0..3 do
                   for x in 0..3 do
                       let covered = (x = 1 || x = 2) && (y = 1 || y = 2)
                       yield! Array.create 4 (if covered then 64uy else 0uy)|]

    // Integer varyings take the first vertex's value: here, the bits of its color.
    let uvec = Vec(U32,4)
    let bitsVs =
        kernel Stage.Vertex 3 [
            Instr.LoadInput(0,vec,0); Instr.StoreBuiltin(Builtin.Position,0); Instr.LoadInput(1,vec,1)
            Instr.Un(2,uvec,UnOp.BitcastFToU,1); Instr.StoreOutput(0,2) ]
    let bitsFs = kernel Fragment 2 [Instr.LoadInput(0,uvec,0); Instr.Un(1,vec,UnOp.BitcastUToF,0); Instr.StoreOutput(0,1)]
    let bitsVertex = shader { bitsVs with Inputs=[{Index=0;Ty=vec;Name="p"};{Index=1;Ty=vec;Name="c"}]; Outputs=[{Index=0;Ty=uvec;Name="bits"}] }
    let bitsFragment = shader { bitsFs with Inputs=[{Index=0;Ty=uvec;Name="bits"}]; Outputs=[{Index=0;Ty=vec;Name="out"}] }
    let red,green,blue,yellow,black = [|1f;0f;0f;1f|],[|0f;1f;0f;1f|],[|0f;0f;1f;1f|],[|1f;1f;0f;1f|],[|0f;0f;0f;1f|]
    let expectProvoked topology points (expected:int -> int -> float32[]) =
        let desc = { pipelineDesc with VertexShader=bitsVertex; FragmentShader=Some bitsFragment; Primitive={ pipelineDesc.Primitive with Topology=topology } }
        drawVertices desc Option.None {R=0f;G=0f;B=0f;A=1f} points
        |> equal [|for y in 0..3 do
                       for x in 0..3 do
                           for c in expected x y do yield byte (c*255f)|]
    // Both windings, covering the target between them. Only the first vertex of each triangle is red.
    expectProvoked TriangleList
        [|0f,0f,red; 4f,0f,green; 4f,4f,blue
          0f,0f,red; 0f,4f,blue; 4f,4f,green|] (fun _ _ -> red)
    // The strip and fan cover the 4x2 pixels from (0,0). The 2:1 diagonal passes every pixel center
    // at least a quarter pixel above or below, so no fill rule matters.
    // Center (x+0.5, y+0.5) is in the strip's first triangle if x+0.5 + 2(y+0.5) < 4.
    expectProvoked TriangleStrip [|0f,0f,red; 4f,0f,green; 0f,2f,blue; 4f,2f,yellow|]
        (fun x y -> if y >= 2 then black elif x+2*y <= 2 then red else green)
    // D3D9 fans expand with the center last, so vertices 1 and 2 provoke. The first triangle has x+0.5 > 2(y+0.5).
    let fan = [|0f,0f,red; 4f,0f,green; 4f,2f,blue; 0f,2f,yellow|]
    expectProvoked TriangleList ([|1;2;0; 2;3;0|] |> Array.map (fun i -> fan[i]))
        (fun x y -> if y >= 2 then black elif x > 2*y then green else blue)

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
    let runSample pipeline group =
        let e = gpu.CreateCommandEncoder()
        let p = e.BeginComputePass ""
        p.SetPipeline pipeline
        p.SetBindGroup(0u,group)
        p.DispatchWorkgroups(1u,1u,1u)
        p.End()
        e.CopyTextureToBuffer(output,0u,0u,1u,1u,rb,0UL,4u)
        submit e
        read rb 4
    let sampleWith group = runSample samplePipeline group
    equal [|0uy;28uy;128uy;255uy|] (sampleWith sampleGroup)

    // UNORM filtering rounds after each axis: the top row's 0.5 becomes 1, then 0.5 becomes 1 again.
    // Rounding once would turn the exact average, 0.25, into 0.
    let quad = gpu.CreateTexture {Width=2u;Height=2u;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=RGBA8Unorm;Usage=TextureUsage.CopyDst ||| TextureUsage.TextureBinding;Label=""}
    gpu.WriteTexture(quad,Array.concat [Array.zeroCreate 4;Array.create 4 1uy;Array.zeroCreate 8],8u,2u,2u)
    let quadGroup = gpu.CreateBindGroup {
                        Layout=sampleLayout; Label=""
                        Entries=[|{ Binding=4u; Resource=CombinedImageSamplerBinding(view quad,sampler) }
                                  { Binding=7u; Resource=TextureViewBinding(view output) }|] }
    equal (Array.create 4 1uy) (sampleWith quadGroup)

    // 243 times this scale is just above 138.5. Normalizing by the rounded reciprocal keeps it above
    // the midpoint; dividing by 255 loses the last bit and rounds to even, 138.
    let modulated =
        { sample with
            NextId=5; Textures=[{Binding=4;Name="in"};{Binding=7;Name="out"}]
            Body={ Instrs=[
                    Instr.Const(0,Vec(F32,2),CVec [CF32 0.5f;CF32 0.5f]); Instr.SampleTexture(1,vec,4,0)
                    Instr.Const(2,vec,CVec (List.replicate 4 (CF32 0.5699588656425476f))); Instr.Bin(3,vec,BinOp.Mul,1,2)
                    Instr.Const(4,Vec(I32,2),CVec [CI32 0;CI32 0]); Instr.StoreImage(7,4,3) ] } }
    let modulatedPipeline = gpu.CreateComputePipeline { BindGroupLayouts=[|sampleLayout|]; Shader=shader modulated; EntryPoint="main"; Label="" } |> ok
    let texel = gpu.CreateTexture {Width=1u;Height=1u;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=RGBA8Unorm;Usage=TextureUsage.CopyDst ||| TextureUsage.TextureBinding;Label=""}
    gpu.WriteTexture(texel,Array.create 4 243uy,4u,1u,1u)
    for filter in [Nearest;Linear] do
        let texelSampler = gpu.CreateSampler {
                            AddressModeU=ClampToEdge; AddressModeV=ClampToEdge; AddressModeW=ClampToEdge
                            MagFilter=filter; MinFilter=filter; MipmapFilter=Nearest; MaxAnisotropy=1f; Compare=Option.None }
        let texelGroup = gpu.CreateBindGroup {
                            Layout=sampleLayout; Label=""
                            Entries=[|{ Binding=4u; Resource=CombinedImageSamplerBinding(view texel,texelSampler) }
                                      { Binding=7u; Resource=TextureViewBinding(view output) }|] }
        equal (Array.create 4 139uy) (runSample modulatedPipeline texelGroup)

    // Linear and sRGB views of one linear texture read the same live bytes.
    let viewAs t format = gpu.CreateTextureView(t,{ Format=Some format; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
    for format,srgb,otherSrgb in [RGBA8Unorm,RGBA8UnormSrgb,BGRA8UnormSrgb; BGRA8Unorm,BGRA8UnormSrgb,RGBA8UnormSrgb] do
        let linear = gpu.CreateTexture {Width=1u;Height=1u;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=format;Usage=TextureUsage.CopyDst ||| TextureUsage.TextureBinding;Label=""}
        let bind v =
            gpu.CreateBindGroup {
                Layout=sampleLayout; Label=""
                Entries=[|{ Binding=4u; Resource=CombinedImageSamplerBinding(v,sampler) }
                          { Binding=7u; Resource=TextureViewBinding(view output) }|] }
        let decodedView = viewAs linear srgb
        let raw,decoded = bind (viewAs linear format),bind decodedView
        // The output is BGRA8Unorm, so it stores sampled values without encoding them.
        let expect (bytes:byte[]) group =
            equal (if format = RGBA8Unorm then [|bytes[2];bytes[1];bytes[0];bytes[3]|] else bytes) (sampleWith group)
        gpu.WriteTexture(linear,[|64uy;128uy;188uy;128uy|],4u,1u,1u)
        expect [|64uy;128uy;188uy;128uy|] raw
        expect [|13uy;55uy;128uy;128uy|] decoded
        gpu.WriteTexture(linear,[|188uy;64uy;128uy;64uy|],4u,1u,1u)
        expect [|128uy;13uy;55uy;64uy|] decoded
        expect [|188uy;64uy;128uy;64uy|] raw
        for incompatible in [otherSrgb;R8Unorm;Depth32Float] do rejected (fun () -> viewAs linear incompatible |> ignore)
        rejected (fun () ->
            gpu.CreateCommandEncoder().BeginRenderPass {
                Label=""; DepthStencilAttachment=Option.None
                ColorAttachments=[|{View=decodedView;LoadOp=Clear;StoreOp=Store;ClearValue={R=0f;G=0f;B=0f;A=1f}}|] } |> ignore)
        gpu.DestroyTexture linear
        rejected (fun () -> bind decodedView |> ignore)

    // A differently formatted view still aliases the texture being rendered.
    let shared () =
        gpu.CreateTexture {Width=4u;Height=4u;DepthOrArrayLayers=1u;MipLevelCount=1u;Dimension=D2;Format=RGBA8Unorm;Usage=TextureUsage.RenderAttachment ||| TextureUsage.TextureBinding;Label=""}
    let attached,separate = shared (),shared ()
    let textureLayout = gpu.CreateBindGroupLayout { Entries=[|{ Binding=0u; Visibility=ShaderStage.Fragment; Type=SampledTexture }|]; Label="" }
    let textureGroup t = gpu.CreateBindGroup { Layout=textureLayout; Entries=[|{ Binding=0u; Resource=TextureViewBinding(viewAs t RGBA8UnormSrgb) }|]; Label="" }
    let texturePipeline = gpu.CreateRenderPipeline {
                            BindGroupLayouts=[|textureLayout|]; Label=""; VertexShader=vertex; VertexEntryPoint="main"; FragmentShader=Some fragment; FragmentEntryPoint="main"
                            VertexBuffers=[|{ ArrayStride=32UL; StepMode=VertexStepMode.Vertex; Attributes=[|{Format=Float32x4;Offset=0UL;ShaderLocation=0u};{Format=Float32x4;Offset=16UL;ShaderLocation=1u}|] }|]
                            Targets=[|{Format=RGBA8Unorm;Blend=Option.None;WriteMask=ColorWriteMask.All}|]; DepthStencil=Option.None
                            Primitive={Topology=TriangleList;FrontFace=CCW;CullMode=CullMode.None} } |> ok
    let feedback = gpu.CreateCommandEncoder().BeginRenderPass {
                    Label=""; DepthStencilAttachment=Option.None
                    ColorAttachments=[|{View=view attached;LoadOp=Clear;StoreOp=Store;ClearValue={R=0f;G=0f;B=0f;A=1f}}|] }
    feedback.SetPipeline texturePipeline
    feedback.SetVertexBuffer(0u,vb,0UL)
    feedback.SetBindGroup(0u,textureGroup separate)
    feedback.Draw(3u,1u,0u,0u)
    feedback.SetBindGroup(0u,textureGroup attached)
    rejected (fun () -> feedback.Draw(3u,1u,0u,0u))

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
