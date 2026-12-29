// dotnet fsi tests/QuotationFragment.fsx  (interpreter and software device)
// dotnet fsi --define:VULKAN tests/QuotationFragment.fsx  (also Vulkan, e.g. Mesa lavapipe)
#load "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/Quotation.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#if VULKAN
#load "../src/Backends/SpirV.fs" "../src/Vulkan/VkNative.fs" "../src/Vulkan/VulkanDevice.fs"
#endif

open System
open System.Numerics
open Microsoft.FSharp.Linq.RuntimeHelpers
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

// --- shader vocabulary: matched by name, like the renderer's Gpu module ---------------

module Gpu =
    [<Struct>]
    type vec2 =
        { x: float32; y: float32 }
        static member (-) (a:vec2,b:vec2) : vec2 = { x=a.x-b.x; y=a.y-b.y }

    [<Struct>]
    type vec4 =
        { x: float32; y: float32; z: float32; w: float32 }
        static member (+) (a:vec4,b:vec4) : vec4 = { x=a.x+b.x; y=a.y+b.y; z=a.z+b.z; w=a.w+b.w }
        static member (*) (a:vec4,s:float32) : vec4 = { x=a.x*s; y=a.y*s; z=a.z*s; w=a.w*s }

    let mkVec2 x y : vec2 = { x=x; y=y }
    let mkVec4 x y z w : vec4 = { x=x; y=y; z=z; w=w }

    module GpuMath =
        let length (a:vec2) : float32 = sqrt (a.x*a.x + a.y*a.y)
        let dot (a:vec2) (b:vec2) : float32 = a.x*b.x + a.y*b.y
        let mix (a:float32) (b:float32) (t:float32) : float32 = a + (b-a)*t
        let clamp (v:float32) (lo:float32) (hi:float32) : float32 = max lo (min hi v)
        let min' (a:float32) (b:float32) : float32 = min a b
        let max' (a:float32) (b:float32) : float32 = max a b
        let abs' (v:float32) : float32 = abs v
        let floor' (v:float32) : float32 = floor v
        let fract (v:float32) : float32 = v - floor v
        let sqrt' (v:float32) : float32 = sqrt v
        let sin' (v:float32) : float32 = sin v
        let cos' (v:float32) : float32 = cos v
        let pow' (a:float32) (b:float32) : float32 = a ** b
        let step (edge:float32) (v:float32) : float32 = if v < edge then 0f else 1f
        let mod' (a:float32) (b:float32) : float32 = a - b * floor (a/b)
        let smoothstep (e0:float32) (e1:float32) (v:float32) : float32 =
            let t = max 0f (min 1f ((v-e0)/(e1-e0)))
            t*t*(3f-2f*t)
        let texture2D (_sampler:int) (_uv:vec2) : vec4 = mkVec4 0f 0f 0f 0f

open Gpu

let unknown (v:float32) : float32 = v

// --- accepted shaders -----------------------------------------------------------------

// Samples fall on odd coordinates from 1 to 63; the discontinuities below avoid them.
let test name (shader:Expr<vec2 -> vec4>) =
    let run = LeafExpressionConverter.EvaluateQuotation shader :?> (vec2 -> vec4)
    let reference x y = let c = run (mkVec2 x y) in [|c.x;c.y;c.z;c.w|]
    check name 0f (0f,0f,64f,64f) reference shader

let captures (width:float32) (gain:float32) =
    <@ fun (p:vec2) -> mkVec4 (p.x/width) (p.y/width*gain) gain 1f @>
test "captures" (captures 64f 0.25f)
test "other captures" (captures 128f 0.75f)

test "vectors"
    <@ fun (p:vec2) ->
        let q = mkVec2 (p.x/64f) (p.y/64f) - mkVec2 0.5f 0.25f
        mkVec4 q.x q.y (GpuMath.length q) (GpuMath.dot q q) * 0.5f + mkVec4 0.1f 0.2f 0.3f 0.4f @>

test "scalar math"
    <@ fun (p:vec2) ->
        let u = p.x/64f
        let v = p.y/64f
        mkVec4 (GpuMath.mix (GpuMath.sin' (u*9f)) (GpuMath.cos' (v*7f)) 0.3f)
               (GpuMath.pow' u 1.4f + GpuMath.sqrt' v)
               (GpuMath.min' u v - GpuMath.max' (GpuMath.abs' (u-0.5f)) 0.2f)
               (GpuMath.clamp (u+v) 0.4f 1.1f + GpuMath.step 32f p.x + GpuMath.floor' (p.y/4f) / 16f) @>

test "conditional" <@ fun (p:vec2) -> if p.x < 32f then mkVec4 (-p.x/64f) 0f 0f 1f else mkVec4 0f (p.y/64f) 1f 1f @>

// Every binding is called a. Leaving a nested scope must restore the outer one,
// whether that is a local, the parameter or a captured value.
let shadowed (a:float32) =
    <@ fun (p:vec2) ->
        let captured = a
        let nested = (let a = p.x/64f in let a = a*a in a + 0.125f)
        let restored = a
        let a = nested + a
        let branch = if p.y < 32f then (let a = a*0.5f in a) else a
        let p = mkVec2 (p.y/64f) a
        mkVec4 (captured + nested) restored (branch + a) (p.x + p.y) @>
test "shadowing" (shadowed 0.0625f)

// mod' is floored, so it takes the sign of the divisor; a truncated remainder would not.
test "mod"
    <@ fun (p:vec2) ->
        mkVec4 (GpuMath.mod' (p.x-32f) 10f / 10f) (GpuMath.mod' (p.y-32f) -10f / 10f)
               (GpuMath.fract (-p.x/8f)) 1f @>

// GLSL leaves smoothstep undefined for reversed edges; here it must fall from 1 to 0.
test "reversed smoothstep"
    <@ fun (p:vec2) ->
        mkVec4 (GpuMath.smoothstep 48f 16f p.x) (GpuMath.smoothstep 16f 48f p.x)
               (GpuMath.smoothstep 20f 0f p.y) 1f @>

// --- rejected shaders: fragment raises and compile returns None -------------------------

let reject name (expr:Expr) =
    if (Compile.compile expr).IsSome then failwithf "%s: compile accepted it" name
    let raised = try Compile.fragment expr |> ignore; false with _ -> true
    if not raised then failwithf "%s: fragment accepted it" name

reject "unknown function" <@ fun (p:vec2) -> mkVec4 (unknown p.x) 0f 0f 1f @>
reject "texture" <@ fun (p:vec2) -> GpuMath.texture2D 0 p @>
reject "double" <@ fun (p:vec2) -> mkVec4 (float32 (float p.x * 2.0)) 0f 0f 1f @>
reject "vec4 parameter" <@ fun (p:vec4) -> p @>
reject "scalar result" <@ fun (p:vec2) -> p.x @>
reject "two parameters" <@ fun (p:vec2) (q:vec2) -> mkVec4 p.x q.y 0f 1f @>
reject "not a function" <@ mkVec4 0f 0f 0f 1f @>
let parameter,free = Var("p",typeof<vec2>),Var("p",typeof<vec4>)
reject "free variable" (Expr.Lambda(parameter,Expr.Var free))

printfn "Fragment quotations matched F# on the interpreter and %s" (String.Join(", ",[for gpu,_ in devices -> gpu.DeviceName]))
