// dotnet fsi tests/DxbcIntel.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/DxbcFormat.fs" "../src/Frontends/DxbcAlu.fs" "../src/Frontends/DxbcReader.fs" "DxbcFixtures.fsx"
#load "../src/Intel/IntelCompat.fs" "../src/Intel/Gen12Types.fs" "../src/Intel/Gen12Tables.fs" "../src/Intel/Gen12Decode.fs"
#load "../src/Intel/Gen9Encode.fs" "../src/Intel/Gen12Print.fs" "../src/Intel/Gen12Encode.fs" "../src/Intel/Gen12Swsb.fs"
#load "../src/Intel/Gen12Math.fs" "../src/Intel/Gen12Emu.fs" "../src/Intel/LegacyEu.fs"
#load "../src/Intel/Gen12Payload.fs" "../src/Intel/Gen12Package.fs" "../src/Backends/IntelBackend.fs"
#load "../src/Backends/AmdGcn3.fs" "../src/Backends/AmdEmu.fs" "../src/Backends/AmdBackend.fs" "../src/Backends/Rdna.fs" "../src/Backends/Nvidia.fs"
#load "../src/Backends/ComputeRaster.fs" "../src/Backends/ShaderRaster.fs" "../src/Backends/HardwareRender.fs" "../src/Backends/HardwareDevices.fs"

open System
open Gpu.DxbcReader
open Rbt.Gpu.Device
open Rbt.Gpu.Hardware

let ok = function Ok x -> x | Error e -> failwith e

type Fixture(d:IGpuDevice) =
    let shader bytes =
        let k = decodeBytes bytes |> ok
        d.CreateShaderModule { Source=IrKernel k; Label="DXBC" } |> ok
    let buffer size usage = d.CreateBuffer { Size=size; Usage=usage; Label="data" }
    let upload usage (bytes:byte[]) =
        let b = buffer (uint64 bytes.Length) (usage ||| BufferUsage.CopyDst)
        d.WriteBuffer(b,0UL,bytes)
        b
    let submit (encoder:IGpuCommandEncoder) =
        let fence = d.Submit [|encoder.Finish()|]
        if not (d.WaitFence(fence,5_000_000_000UL)) then failwithf "%s timeout" d.DeviceName
    member _.Device = d
    member _.Shader bytes = shader bytes
    member _.Upload(usage,bytes) = upload usage bytes
    member _.Submit encoder = submit encoder

    /// Draw indexed position/color vertices over a 4x4 blue clear and compare every pixel.
    member _.Draw(label,fragment,frontFace,vertices:single[],indices:uint16[],(sx,sy,sw,sh),expected:int -> int -> uint32) =
        let pipeline = d.CreateRenderPipeline {
            Label="FXC color"; VertexShader=shader DxbcFixtures.colorVertex; VertexEntryPoint="main"
            FragmentShader=Some (shader fragment); FragmentEntryPoint="main"
            BindGroupLayouts=[||]; DepthStencil=Option.None
            Primitive={Topology=TriangleList;FrontFace=frontFace;CullMode=CullMode.None}
            Targets=[|{Format=RGBA8Unorm;WriteMask=ColorWriteMask.All;Blend=Option.None}|]
            VertexBuffers=[|{ArrayStride=32UL;StepMode=VertexStepMode.Vertex;Attributes=[|
                                {Format=Float32x4;Offset=0UL;ShaderLocation=0u};{Format=Float32x4;Offset=16UL;ShaderLocation=1u}|]}|] } |> ok
        let vertexBuffer = vertices |> Array.collect BitConverter.GetBytes |> upload BufferUsage.Vertex
        let indexBuffer = indices |> Array.collect BitConverter.GetBytes |> upload BufferUsage.Index
        let target = d.CreateTexture { Width=4u; Height=4u; DepthOrArrayLayers=1u; MipLevelCount=1u; Dimension=D2
                                       Format=RGBA8Unorm; Usage=TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label="color" }
        let view = d.CreateTextureView(target,{ Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
        let readback = buffer 64UL BufferUsage.CopyDst
        let enc = d.CreateCommandEncoder()
        let draw = enc.BeginRenderPass {
            Label=label; DepthStencilAttachment=Option.None
            ColorAttachments=[|{View=view;LoadOp=Clear;StoreOp=Store;ClearValue={R=0f;G=0f;B=1f;A=1f}}|] }
        draw.SetPipeline pipeline
        draw.SetVertexBuffer(0u,vertexBuffer,0UL)
        draw.SetIndexBuffer(indexBuffer,Uint16,0UL)
        draw.SetScissorRect(sx,sy,sw,sh)
        draw.DrawIndexed(uint32 indices.Length,1u,0u,0,0u)
        draw.End()
        enc.CopyTextureToBuffer(target,0u,0u,4u,4u,readback,0UL,16u)
        submit enc
        let bytes = Array.zeroCreate 64
        d.ReadBuffer(readback,0UL,bytes)
        for y in 0..3 do
            for x in 0..3 do
                let wanted = expected x y
                let actual = BitConverter.ToUInt32(bytes,4*(4*y+x))
                if actual <> wanted then failwithf "%s %s pixel (%d,%d): expected %08x got %08x" d.DeviceName label x y wanted actual

let clearColor = 0xffff0000u

let gradient (f:Fixture) =
    // COLOR0 passes through register 1 in both shaders. Interpolating these
    // four corner values gives an independently predictable XY gradient.
    let vertices =
        [|for x,y in [-1f,-1f;1f,-1f;1f,1f;-1f,1f] do
              yield! [|x;y;0.25f;1f;(x+1f)*0.5f;(y+1f)*0.5f;0.25f;1f|]|]
    let levels = [|32u;96u;159u;223u|]
    let expected x y = if x = 0 then clearColor else 0xff400000u ||| (levels[y] <<< 8) ||| levels[x]
    f.Draw("gradient",DxbcFixtures.colorPixel,CCW,vertices,[|0us;1us;2us;2us;3us;0us|],(1u,0u,3u,4u),expected)
    printfn "%s FXC indexed VS/PS: 16 RGBA pixels matched" f.Device.DeviceName

let frontBack (f:Fixture) =
    // Two half-width quads in one draw. +Y points down, so the left one is
    // wound counterclockwise on screen and the right one clockwise. Their
    // shared edge and diagonals miss all pixel centers. The vertex color is
    // white, which the pixel shader must ignore.
    let vertices =
        [|for left in [-1f;0f] do
              for x,y in [left,-1f;left+1f,-1f;left+1f,1f;left,1f] do
                  yield! [|x;y;0.25f;1f;1f;1f;1f;1f|]|]
    let indices = [|0us;3us;2us; 2us;1us;0us; 4us;5us;6us; 6us;7us;4us|]
    // The shader writes zero alpha, unlike the opaque clear left in row 0.
    let red,green = 0x000000ffu,0x0000ff00u
    for frontFace,left,right in [CCW,red,green; CW,green,red] do
        let expected x y = if y = 0 then clearColor elif x < 2 then left else right
        f.Draw(sprintf "front=%A" frontFace,DxbcFixtures.frontBack,frontFace,vertices,indices,(0u,1u,4u,3u),expected)
    printfn "%s FXC SV_IsFrontFace: both windings matched for CCW and CW front faces" f.Device.DeviceName

let groupIds (f:Fixture) =
    let d = f.Device
    let layout = d.CreateBindGroupLayout { Label="u0"; Entries=[|{Binding=0u; Visibility=ShaderStage.Compute; Type=StorageBuffer false}|] }
    let cs = d.CreateComputePipeline { BindGroupLayouts=[|layout|]; Shader=f.Shader DxbcFixtures.compute; EntryPoint="main"; Label="FXC raw" } |> ok
    let storage = f.Upload(BufferUsage.Storage ||| BufferUsage.CopySrc,Array.create 48 0xffuy)
    let group = d.CreateBindGroup { Layout=layout; Label="u0"; Entries=[|{Binding=0u;Resource=BufferBinding(storage,0UL,48UL)}|] }
    let commands = d.CreateCommandEncoder()
    let pass = commands.BeginComputePass "group IDs"
    pass.SetPipeline cs
    pass.SetBindGroup(0u,group)
    pass.DispatchWorkgroups(2u,3u,2u)
    pass.End()
    f.Submit commands
    let data = Array.zeroCreate 48
    d.ReadBuffer(storage,0UL,data)
    for i in 0..11 do
        let actual = BitConverter.ToUInt32(data,4*i)
        if actual <> uint32 i then failwithf "%s u0[%d]: got %08x" d.DeviceName i actual
    printfn "%s FXC raw CS: 12 workgroups matched" d.DeviceName

let run tests (device:IGpuDevice) =
    use d = device
    let fixture = Fixture d
    for test in tests do test fixture

run [gradient;groupIds;frontBack] (new IntelGen9Device(Gen9EmuTransport()))
run [gradient;groupIds;frontBack] (new IntelGen12Device(Gen12EmuTransport(true)))
// The other emulated Intel devices share the programmable raster path.
// AmdGcnDevice and NvidiaDevice reject graphics.
run [frontBack] (new IntelGen8Device(Gen8EmuTransport()))
run [frontBack] (new IntelGen11Device(Gen11EmuTransport()))
run [frontBack] (new IntelXeHpgDevice(XeHpgEmuTransport()))
