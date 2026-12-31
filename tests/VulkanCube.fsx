// Cube sampling and layered uploads on the real Vulkan device, with exact RGBA8 readback.
// dotnet fsi tests/VulkanCube.fsx [path for the fragment SPIR-V, for spirv-val]
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Backends/SpirV.fs" "../src/Vulkan/VkNative.fs" "../src/Vulkan/VulkanDevice.fs"

open System
open System.IO
open Gpu.Ir
open Rbt.Gpu.Device

let ok = function Ok value -> value | Error message -> failwith message

let rejects name action =
    let rejected = try action (); false with :? ArgumentException -> true
    if not rejected then failwithf "%s was not rejected" name

// --- samples: direction, then the face and texel Vulkan's cube face table selects ----
// Off-axis directions all have u=0.9, v=0.3, the center of texel (4,1). Any flipped or
// exchanged face axis selects a different texel.

let samples =
    [| ( 1f,  0f,    0f),   (0,2,2)
       ( 1f,  0.4f, -0.8f), (0,4,1)   // +X: s=-z, t=-y
       (-1f,  0f,    0f),   (1,2,2)
       (-1f,  0.4f,  0.8f), (1,4,1)   // -X: s=+z, t=-y
       ( 0f,  1f,    0f),   (2,2,2)
       ( 0.8f, 1f,  -0.4f), (2,4,1)   // +Y: s=+x, t=+z
       ( 0f, -1f,    0f),   (3,2,2)
       ( 0.8f,-1f,   0.4f), (3,4,1)   // -Y: s=+x, t=-z
       ( 0f,  0f,    1f),   (4,2,2)
       ( 0.8f, 0.4f, 1f),   (4,4,1)   // +Z: s=+x, t=-y
       ( 0f,  0f,   -1f),   (5,2,2)
       (-0.8f, 0.4f,-1f),   (5,4,1) |] // -Z: s=-x, t=-y

let color face x y = [|byte (16+32*face); byte (10+40*x); byte (5+40*y); byte (100+25*face+5*y+x)|]

// The shader adds the 2D texel's RGB; its alpha must not reach the output.
let expected =
    samples |> Array.collect (fun (_,(face,x,y)) -> Array.map2 (+) (color face x y) [|7uy;11uy;13uy;0uy|])

// Rows are 23 bytes apart, the first face starts at byte 5, and the last row has no padding.
let pitch = 23
let faceOffset face = 5 + face*5*pitch
let faces = Array.create (faceOffset 5 + 4*pitch + 20) 0xEEuy
for face in 0..5 do
    for y in 0..4 do
        for x in 0..4 do Array.blit (color face x y) 0 faces (faceOffset face + y*pitch + x*4) 4

// --- shaders --------------------------------------------------------------------

let float2,float3,float4 = Vec(F32,2),Vec(F32,3),Vec(F32,4)

let vertexKernel : Kernel =
    { Name="main"; Stage=Stage.Vertex; NextId=2; SharedBytes=0; Uniforms=[]; Buffers=[]; Textures=[]
      Inputs=[{ Index=0; Ty=float4; Name="clip" };{ Index=1; Ty=float3; Name="direction" }]
      Outputs=[{ Index=0; Ty=float3; Name="direction" }]
      Body={ Instrs=[Instr.LoadInput(0,float4,0); Instr.StoreBuiltin(Builtin.Position,0)
                     Instr.LoadInput(1,float3,1); Instr.StoreOutput(0,1); Instr.Return] } }

let fragmentKernel : Kernel =
    { Name="main"; Stage=Stage.Fragment; NextId=7; SharedBytes=0; Uniforms=[]; Buffers=[]
      Textures=[{ Binding=0; Name="cube" };{ Binding=1; Name="offset" }]
      Inputs=[{ Index=0; Ty=float3; Name="direction" }]
      Outputs=[{ Index=0; Ty=float4; Name="color" }]
      Body={ Instrs=[Instr.LoadInput(0,float3,0)
                     Instr.SampleCubeWithSampler(1,float4,0,2,0)
                     Instr.Const(2,float2,CVec [CF32 0.5f; CF32 0.5f])
                     Instr.SampleTextureWithSampler(3,float4,1,2,2)
                     Instr.Const(4,float4,CVec [CF32 1f; CF32 1f; CF32 1f; CF32 0f])
                     Instr.Bin(5,float4,BinOp.Mul,3,4)
                     Instr.Bin(6,float4,BinOp.Add,1,5)
                     Instr.StoreOutput(0,6); Instr.Return] } }

let fragmentBytes = Gpu.IrBinary.encode fragmentKernel

match fsi.CommandLineArgs with
| [|_;path|] ->
    let words = Gpu.IrBinary.decode fragmentBytes |> ok |> Gpu.SpirV.emit |> ok
    File.WriteAllBytes(path,words |> Array.collect BitConverter.GetBytes)
| _ -> ()

// --- resources, all created once --------------------------------------------------

let gpu = ok (Rbt.Gpu.Vulkan.VulkanDevice.create ())
printfn "%s" gpu.DeviceName
let writer =
    match box gpu with
    | :? ITextureLayerWriter as writer -> writer
    | _ -> failwith "the Vulkan device does not implement ITextureLayerWriter"

let cubeDesc : TextureDescriptor =
    { Width=5u; Height=5u; DepthOrArrayLayers=6u; MipLevelCount=1u; Dimension=TextureDimension.Cube; Format=RGBA8Unorm
      Usage=TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label="cube" }
let cubeViewDesc : TextureViewDescriptor =
    { Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=6u }
let flatViewDesc = { cubeViewDesc with ArrayLayerCount=1u }

let cube = gpu.CreateTexture cubeDesc
let cubeView = gpu.CreateTextureView(cube,cubeViewDesc)

let flat = gpu.CreateTexture { cubeDesc with Width=1u; Height=1u; DepthOrArrayLayers=1u; Dimension=D2; Label="offset" }
gpu.WriteTexture(flat,[|7uy;11uy;13uy;99uy|],4u,1u,1u)
let flatView = gpu.CreateTextureView(flat,flatViewDesc)

let nearest : SamplerDescriptor =
    { AddressModeU=ClampToEdge; AddressModeV=ClampToEdge; AddressModeW=ClampToEdge
      MagFilter=Nearest; MinFilter=Nearest; MipmapFilter=Nearest; MaxAnisotropy=1f; Compare=Option.None }

let layout =
    gpu.CreateBindGroupLayout {
        Label=""
        Entries=[|{ Binding=0u; Visibility=ShaderStage.Fragment; Type=BindingType.SampledTexture }
                  { Binding=1u; Visibility=ShaderStage.Fragment; Type=BindingType.SampledTexture }
                  { Binding=2u; Visibility=ShaderStage.Fragment; Type=BindingType.Sampler }|] }
let group view0 view1 sampler =
    gpu.CreateBindGroup {
        Layout=layout; Label=""
        Entries=[|{ Binding=0u; Resource=TextureViewBinding view0 }
                  { Binding=1u; Resource=TextureViewBinding view1 }
                  { Binding=2u; Resource=SamplerBinding sampler }|] }
let nearestSampler = gpu.CreateSampler nearest
let validGroup = group cubeView flatView nearestSampler

let pipeline =
    let shader source = gpu.CreateShaderModule { Source=source; Label="" } |> ok
    gpu.CreateRenderPipeline {
        Label=""; BindGroupLayouts=[|layout|]; DepthStencil=Option.None
        VertexShader=shader (IrKernel vertexKernel); VertexEntryPoint="main"
        FragmentShader=Some (shader (IrBytes fragmentBytes)); FragmentEntryPoint="main"
        VertexBuffers=[|{ ArrayStride=28UL; StepMode=VertexStepMode.Vertex
                          Attributes=[|{ Format=Float32x4; Offset=0UL; ShaderLocation=0u }
                                       { Format=Float32x3; Offset=16UL; ShaderLocation=1u }|] }|]
        Targets=[|{ Format=RGBA8Unorm; Blend=Option.None; WriteMask=ColorWriteMask.All }|]
        Primitive={ Topology=TriangleList; FrontFace=CCW; CullMode=CullMode.None } } |> ok

// One pixel-wide quad per sample. All its vertices share a direction, so derivatives are zero.
let vertices =
    let edge i = 2f * float32 i / float32 samples.Length - 1f
    [|for i in 0..samples.Length-1 do
          let (dx,dy,dz),_ = samples[i]
          let left,right = edge i,edge (i+1)
          for x,y in [left,-1f; right,-1f; left,1f; left,1f; right,-1f; right,1f] do
              yield! [|x;y;0f;1f;dx;dy;dz|]|]
    |> Array.collect BitConverter.GetBytes
let vertexCount = uint32 (6*samples.Length)
let vertexBuffer = gpu.CreateBuffer { Size=uint64 vertices.Length; Usage=BufferUsage.Vertex ||| BufferUsage.CopyDst; Label="" }
gpu.WriteBuffer(vertexBuffer,0UL,vertices)

let width = uint32 samples.Length
let target =
    gpu.CreateTexture { cubeDesc with Width=width; Height=1u; DepthOrArrayLayers=1u; Dimension=D2; Label="target"
                                      Usage=TextureUsage.RenderAttachment ||| TextureUsage.CopySrc }
let targetView = gpu.CreateTextureView(target,flatViewDesc)
let readback = gpu.CreateBuffer { Size=uint64 expected.Length; Usage=BufferUsage.CopyDst; Label="" }

/// Draw every sample and compare all output bytes. The invalid groups are tried first in
/// the same pass; one that is accepted throws here, so its draw is never submitted.
let check name invalidGroups (expected:byte[]) =
    let encoder = gpu.CreateCommandEncoder()
    let pass =
        encoder.BeginRenderPass {
            Label=""; DepthStencilAttachment=Option.None
            ColorAttachments=[|{ View=targetView; LoadOp=LoadOp.Clear; StoreOp=StoreOp.Store; ClearValue={ R=1f; G=1f; B=1f; A=1f } }|] }
    pass.SetPipeline pipeline
    pass.SetVertexBuffer(0u,vertexBuffer,0UL)
    for label,invalid in invalidGroups do
        rejects label (fun () ->
            pass.SetBindGroup(0u,invalid)
            pass.Draw(vertexCount,1u,0u,0u))
    pass.SetBindGroup(0u,validGroup)
    pass.Draw(vertexCount,1u,0u,0u)
    pass.End()
    encoder.CopyTextureToBuffer(target,0u,0u,width,1u,readback,0UL,width*4u)
    if not (gpu.WaitFence(gpu.Submit [|encoder.Finish()|],5_000_000_000UL)) then failwithf "%s: timed out" name
    let actual = Array.zeroCreate<byte> expected.Length
    gpu.ReadBuffer(readback,0UL,actual)
    for i in 0..expected.Length-1 do
        if actual[i] <> expected[i] then
            failwithf "%s: sample %A channel %d: expected %d, got %d" name samples[i/4] (i%4) expected[i] actual[i]
    printfn "ok %s" name

// --- tests ----------------------------------------------------------------------

// The cube's first upload is one texel, +Y (4,1). The rejected upload to +Y (2,2) is one byte
// short. Every sample but the first texel's must read zero from the cube, leaving only the D2 RGB.
writer.WriteTextureLayer(cube,2u,color 2 4 1,0UL,4u,4u,1u,1u,1u)
rejects "short second upload" (fun () ->
    writer.WriteTextureLayer(cube,2u,Array.create 4 0x55uy,1UL,4u,2u,2u,1u,1u))
samples
|> Array.collect (fun (_,texel) ->
    Array.map2 (+) (if texel = (2,4,1) then color 2 4 1 else Array.zeroCreate 4) [|7uy;11uy;13uy;0uy|])
|> check "first texel only" []

for face in 0..5 do
    writer.WriteTextureLayer(cube,uint32 face,faces,uint64 (faceOffset face),uint32 pitch,0u,0u,5u,5u)
check "six faces" [] expected

// A 5x5 region at this pitch needs 112 bytes. The poison would show up in the next draw.
let poison = Array.create 112 0x55uy
let rejectsWrite name texture layer data offset pitch x y width height =
    rejects name (fun () -> writer.WriteTextureLayer(texture,layer,data,offset,pitch,x,y,width,height))
rejectsWrite "face 6" cube 6u poison 0UL 23u 0u 0u 5u 5u
rejectsWrite "huge offset" cube 0u poison UInt64.MaxValue 23u 0u 0u 5u 5u
rejectsWrite "one-byte overrun" cube 0u poison 1UL 23u 0u 0u 5u 5u
rejectsWrite "short source" cube 0u poison[..110] 0UL 23u 0u 0u 5u 5u
rejectsWrite "short pitch" cube 0u poison 0UL 19u 0u 0u 5u 5u
rejectsWrite "x past the edge" cube 0u poison 0UL 20u 1u 0u 5u 5u
rejectsWrite "y past the edge" cube 0u poison 0UL 20u 0u 1u 5u 5u
rejectsWrite "wrapping x" cube 0u poison 0UL 20u UInt32.MaxValue 0u 1u 1u
rejectsWrite "wrapping y" cube 0u poison 0UL 20u 0u UInt32.MaxValue 1u 1u
rejectsWrite "layer write to D2" flat 0u poison 0UL 4u 0u 0u 1u 1u
rejects "WriteTexture on a cube" (fun () -> gpu.WriteTexture(cube,poison,20u,5u,5u))

for name,desc in [ "nonsquare cube",{ cubeDesc with Height=4u }
                   "five-layer cube",{ cubeDesc with DepthOrArrayLayers=5u }
                   "oversized cube",{ cubeDesc with Width=1u<<<20; Height=1u<<<20 } ] do
    rejects name (fun () -> gpu.CreateTexture desc |> ignore)
for name,desc in [ "five-layer cube view",{ cubeViewDesc with ArrayLayerCount=5u }
                   "cube view past the last layer",{ cubeViewDesc with BaseArrayLayer=1u } ] do
    rejects name (fun () -> gpu.CreateTextureView(cube,desc) |> ignore)
printfn "ok rejected uploads, textures and views"

check "retained draw" [] expected

// Replace only face 5, texel (4,1): the last sample.
writer.WriteTextureLayer(cube,5u,[|0xEEuy;0xEEuy;0xEEuy;201uy;33uy;77uy;141uy|],3UL,7u,4u,1u,1u,1u)
let updated = Array.append expected[..expected.Length-5] [|208uy;44uy;90uy;141uy|]
check "one-texel update" [] updated

let withSampler desc = group cubeView flatView (gpu.CreateSampler desc)
check "rejected bind groups"
    [ "swapped cube and D2 views",group flatView cubeView nearestSampler
      "linear mag cube sampler",withSampler { nearest with MagFilter=Linear }
      "linear min cube sampler",withSampler { nearest with MinFilter=Linear }
      "linear mip cube sampler",withSampler { nearest with MipmapFilter=Linear } ]
    updated

gpu.Dispose()
