// Shared by fragment quotation tests: #load this file, then call FragmentParity.check.
// Loading it only creates the devices. Define VULKAN to include the Vulkan device.
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/Quotation.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#if VULKAN
#load "../src/Backends/SpirV.fs" "../src/Vulkan/VkNative.fs" "../src/Vulkan/VulkanDevice.fs"
#endif

open System
open System.Numerics
open Microsoft.FSharp.Quotations
open Gpu.Ir
open Gpu.Quotation
open Rbt.Gpu.Device
open Rbt.Gpu.Software

let ok = function Ok value -> value | Error message -> failwith message

// --- harness: F# is the reference for the interpreter and for each device --------

/// Each device with its tolerance. The software device interpolates the position;
/// Vulkan also approximates pow, sin and cos, so allow half an 8-bit color step.
let devices : (IGpuDevice * float32) list = [
    ok (SoftwareDevice.create ()), 2e-4f
#if VULKAN
    ok (Rbt.Gpu.Vulkan.VulkanDevice.create ()), 1f/512f
#endif
]

let size = 32
let float4 = Vec(F32,4)

/// Centers of a size x size grid of pixels stretched over an area, row by row.
let samples (left,top,right,bottom) =
    let at lo hi i = lo + (hi-lo) * (float32 i+0.5f) / float32 size
    [|for y in 0..size-1 do for x in 0..size-1 -> at left right x,at top bottom y|]

let interpret kernel points =
    let shader = Shader.compile kernel
    let lane = Execution.Lane shader
    points |> Array.map (fun (x,y) ->
        lane.Inputs[0] <- Vector4(x,y,0f,1f)
        Execution.run shader (Memory.Bindings()) Unchecked.defaultof<Memory.Slice> [|lane|]
        let color = lane.Outputs[0]
        [|color.X;color.Y;color.Z;color.W|])

let vertexKernel : Kernel =
    { Name="main"; Stage=Stage.Vertex; NextId=2; SharedBytes=0; Uniforms=[]; Buffers=[]; Textures=[]
      Inputs=[{ Index=0; Ty=float4; Name="clip" };{ Index=1; Ty=float4; Name="pixel" }]
      Outputs=[{ Index=0; Ty=float4; Name="position" }]
      Body={ Instrs=[Instr.LoadInput(0,float4,0); Instr.StoreBuiltin(Builtin.Position,0)
                     Instr.LoadInput(1,float4,1); Instr.StoreOutput(0,1); Instr.Return] } }

/// Draw one triangle that covers a float target, with positions spanning the area.
let render (gpu:IGpuDevice) bytes (left,top,right,bottom) =
    let shader source = gpu.CreateShaderModule { Source=source; Label="" } |> ok
    let pipeline =
        gpu.CreateRenderPipeline {
            Label=""; BindGroupLayouts=[||]; DepthStencil=Option.None
            VertexShader=shader (IrKernel vertexKernel); VertexEntryPoint="main"
            FragmentShader=Some (shader (IrBytes bytes)); FragmentEntryPoint="main"
            VertexBuffers=[|{ ArrayStride=32UL; StepMode=VertexStepMode.Vertex
                              Attributes=[|{ Format=Float32x4; Offset=0UL; ShaderLocation=0u }
                                           { Format=Float32x4; Offset=16UL; ShaderLocation=1u }|] }|]
            Targets=[|{ Format=RGBA32Float; Blend=Option.None; WriteMask=ColorWriteMask.All }|]
            Primitive={ Topology=TriangleList; FrontFace=CCW; CullMode=CullMode.None } } |> ok
    let vertices =
        [|for u,v in [0f,0f; 2f,0f; 0f,2f] do
              yield! [|2f*u-1f; 2f*v-1f; 0f; 1f; left+u*(right-left); top+v*(bottom-top); 0f; 1f|]|]
        |> Array.collect BitConverter.GetBytes
    let vertexBuffer = gpu.CreateBuffer { Size=uint64 vertices.Length; Usage=BufferUsage.Vertex ||| BufferUsage.CopyDst; Label="" }
    gpu.WriteBuffer(vertexBuffer,0UL,vertices)
    let side,stride = uint32 size,size*16
    let target =
        gpu.CreateTexture { Width=side; Height=side; DepthOrArrayLayers=1u; MipLevelCount=1u; Dimension=D2; Format=RGBA32Float
                            Usage=TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label="" }
    let view = gpu.CreateTextureView(target,{ Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
    let data = Array.zeroCreate<byte> (size*stride)
    let readback = gpu.CreateBuffer { Size=uint64 data.Length; Usage=BufferUsage.CopyDst ||| BufferUsage.CopySrc; Label="" }
    let encoder = gpu.CreateCommandEncoder()
    let pass =
        encoder.BeginRenderPass {
            Label=""; DepthStencilAttachment=Option.None
            ColorAttachments=[|{ View=view; LoadOp=Clear; StoreOp=Store; ClearValue={ R= -9f; G= -9f; B= -9f; A= -9f } }|] }
    pass.SetPipeline pipeline
    pass.SetVertexBuffer(0u,vertexBuffer,0UL)
    pass.Draw(3u,1u,0u,0u)
    pass.End()
    encoder.CopyTextureToBuffer(target,0u,0u,side,side,readback,0UL,uint32 stride)
    if not (gpu.WaitFence(gpu.Submit [|encoder.Finish()|],5_000_000_000UL)) then failwithf "%s timed out" gpu.DeviceName
    gpu.ReadBuffer(readback,0UL,data)
    Array.init (size*size) (fun i -> Array.init 4 (fun c -> BitConverter.ToSingle(data,i*16+c*4)))

let expectClose label tolerance points (expected:float32[][]) (actual:float32[][]) =
    for i in 0..expected.Length-1 do
        // Written so that NaN fails.
        if not (Array.forall2 (fun e a -> abs (e-a) <= tolerance) expected[i] actual[i]) then
            failwithf "%s at %A: expected %A, got %A" label (Array.item i points) expected[i] actual[i]

/// Compare a shader with its F# reference over an area. Slack loosens only the device comparisons.
let check name slack area (reference:float32 -> float32 -> float32[]) (expr:Expr) =
    let kernel = Compile.fragment expr
    if kernel.Stage <> Fragment then failwithf "%s: expected a fragment kernel" name
    if [for i in kernel.Inputs -> i.Index,i.Ty] <> [0,float4] then failwithf "%s: inputs %A" name kernel.Inputs
    if [for o in kernel.Outputs -> o.Index,o.Ty] <> [0,float4] then failwithf "%s: outputs %A" name kernel.Outputs
    let bytes = Compile.compile expr |> Option.defaultWith (fun () -> failwithf "%s: compile rejected it" name)
    let points = samples area
    let expected = points |> Array.map (fun (x,y) -> reference x y)
    expectClose (name + ", fragment") 1e-5f points expected (interpret kernel points)
    expectClose (name + ", compile") 1e-5f points expected (interpret (ok (Gpu.IrBinary.decode bytes)) points)
    for gpu,tolerance in devices do
        expectClose $"{name}, {gpu.DeviceName}" (max slack tolerance) points expected (render gpu bytes area)
