// dotnet fsi tests/QuotationFragment.fsx  (interpreter and software device)
// dotnet fsi --define:VULKAN tests/QuotationFragment.fsx  (also Vulkan, e.g. Mesa lavapipe)
#load "FragmentParity.fsx"

open System
open Microsoft.FSharp.Linq.RuntimeHelpers
open Microsoft.FSharp.Quotations
open Gpu.Ir
open Gpu.Quotation
open FragmentParity

// The shader vocabulary below also defines a module called Gpu.
module IrBinary = Gpu.IrBinary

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

// Negative bases with whole exponents, exponent 0 and base 0 must all follow F#.
// floor' keeps the exponent whole when a device interpolates p.
test "pow"
    <@ fun (p:vec2) ->
        let q = (p.x-33f)/40f
        mkVec4 (GpuMath.pow' q 2f) (GpuMath.pow' q 3f) (GpuMath.pow' q (GpuMath.floor' (p.y/8f)))
               (GpuMath.pow' 0f 2f + GpuMath.pow' 0f 0f * 0.5f) @>

// GLSL leaves smoothstep undefined for reversed edges; here it must fall from 1 to 0.
test "reversed smoothstep"
    <@ fun (p:vec2) ->
        mkVec4 (GpuMath.smoothstep 48f 16f p.x) (GpuMath.smoothstep 16f 48f p.x)
               (GpuMath.smoothstep 20f 0f p.y) 1f @>

// --- templates: patching the bytes must equal quoting the new values ------------------

// The first values make gain, bias and the 0.5f literals equal, so a patch found by
// value rather than by capture would change the wrong constants. width and gain repeat.
let tinted (width:float32) (gain:float32) (bias:float32) =
    <@ fun (p:vec2) ->
        let u = p.x/width
        mkVec4 (u*gain + 0.5f) (p.y/width*bias) (gain-bias+0.5f) (GpuMath.pow' gain bias * 0.5f) @>

let templateBytes,patches = Compile.template (tinted 64f 0.5f 0.5f)
if List.sort (List.map fst patches) <> ["bias";"gain";"width"] then failwithf "template captures: %A" patches
if (List.distinctBy snd patches).Length <> patches.Length then failwithf "template offsets overlap: %A" patches

for width,gain,bias in [64f,0.5f,0.5f; 64f,0.25f,0.75f; 128f,0.75f,0.25f; 96f,0.5f,1f] do
    let values = Map ["width",width; "gain",gain; "bias",bias]
    let bytes = Array.copy templateBytes
    for name,offset in patches do
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(Span<byte>(bytes,offset,4),values[name])
    if (width,gain,bias) = (64f,0.5f,0.5f) && bytes <> templateBytes then failwith "template does not hold the captured values"
    let run = LeafExpressionConverter.EvaluateQuotation (tinted width gain bias) :?> (vec2 -> vec4)
    let area = 0f,0f,64f,64f
    let points = samples area
    let expected = points |> Array.map (fun (x,y) -> let c = run (mkVec2 x y) in [|c.x;c.y;c.z;c.w|])
    let label = $"template {width} {gain} {bias}"
    expectClose label 1e-5f points expected (interpret (ok (IrBinary.decode bytes)) points)
    for gpu,tolerance in devices do
        expectClose $"{label}, {gpu.DeviceName}" tolerance points expected (render gpu bytes area)

if snd (Compile.template <@ fun (p:vec2) -> mkVec4 p.x 0.5f 0f 1f @>) <> [] then failwith "literals are not captures"

// Offsets leave the wire format alone and also cover vectors and nested blocks.
let constants =
    let pair = Instr.Const(1,Vec(F32,2),CVec [CF32 1f;CF32 2f])
    { vertexKernel with
        Stage=Fragment; Inputs=[]; Outputs=[]; NextId=3
        Body={ Instrs=[Instr.Const(0,Scalar Bool,CBool true)
                       Instr.If(0,{ Instrs=[pair] },{ Instrs=[Instr.Const(2,Scalar F32,CF32 3f)] })
                       Instr.Return] } }
let encoded,offsets = IrBinary.encodeWithOffsets constants
if encoded <> IrBinary.encode constants then failwith "encodeWithOffsets changed the wire format"
let located = [for o in offsets -> o.Value,o.Lane,BitConverter.ToSingle(encoded,o.Offset)]
if located <> [1,0,1f; 1,1,2f; 2,0,3f] then failwithf "constant offsets: %A" located

// These captures bake in, but a named float32 patch cannot describe them.
let rejectTemplate name (expr:Expr) =
    if (Compile.compile expr).IsNone then failwithf "%s: compile rejected it" name
    let raised = try Compile.template expr |> ignore; false with Compile.UnsupportedQuotation _ -> true
    if not raised then failwithf "%s: template accepted it" name

let intCapture (n:int) = <@ fun (p:vec2) -> mkVec4 (p.x*float32 n) 0f 0f 1f @>
rejectTemplate "int capture" (intCapture 2)
let vectorCapture (v:vec4) = <@ fun (p:vec2) -> v * p.x @>
rejectTemplate "vector capture" (vectorCapture (mkVec4 1f 2f 3f 4f))
let sameName (a:float32) =
    let inner = <@ fun (p:vec2) -> p.x*a @>
    let a = a+1f
    <@ fun (p:vec2) -> mkVec4 ((%inner) p) a 0f 1f @>
rejectTemplate "captures sharing a name" (sameName 1f)

// --- rejected shaders: fragment and template raise and compile returns None -------------

let reject name (expr:Expr) =
    if (Compile.compile expr).IsSome then failwithf "%s: compile accepted it" name
    let raised = try Compile.fragment expr |> ignore; false with _ -> true
    if not raised then failwithf "%s: fragment accepted it" name
    let raised = try Compile.template expr |> ignore; false with Compile.UnsupportedQuotation _ -> true
    if not raised then failwithf "%s: template accepted it" name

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
