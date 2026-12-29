// dotnet fsi tests/D3D9Reader.fsx   (after a Debug build of Core and Frontends)
// Legacy D3D9 VS/PS 2.0/3.0 tokens, assembled here independently of D3D9Fixtures.
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#r "../src/Frontends/bin/Debug/net10.0/Rbt.Gpu.Frontends.dll"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "D3D9Fixtures.fsx" "D3D9Draw.fsx"

open System
open System.Numerics
open Gpu.Ir
open Gpu.D3D9Reader
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

let ok = function Ok x -> x | Error e -> failwith e
let equal what expected actual = if actual <> expected then failwithf "%s: expected %A; got %A" what expected actual

// --- token assembly -----------------------------------------------------------

let vs20,vs30,ps20,ps30 = 0xfffe0200u,0xfffe0300u,0xffff0200u,0xffff0300u
let toBytes (words:uint32 list) = words |> List.toArray |> Array.collect BitConverter.GetBytes
let program version body = toBytes (version::List.concat body @ [0x0000ffffu])
let op opcode (operands:uint32 list) = (uint32 opcode ||| (uint32 operands.Length <<< 24))::operands
let compare opcode comparison operands = op (opcode ||| (comparison <<< 16)) operands

// Register files; address doubles as the ps_2_0 texture coordinate file.
let temp,input,constant,address,rastOut,output,constInt,colorOut,sampler = 0u,1u,2u,3u,4u,6u,7u,8u,10u
let register file index = 0x80000000u ||| ((file &&& 7u) <<< 28) ||| ((file >>> 3) <<< 11) ||| uint32 (index:int)
let lane (c:char) = "xyzw".IndexOf c
let dst file index mask = register file index ||| (mask |> Seq.fold (fun m c -> m ||| (0x10000u <<< lane c)) 0u)
let src file index swizzle = register file index ||| (swizzle |> Seq.mapi (fun i c -> uint32 (lane c) <<< (16+2*i)) |> Seq.fold (|||) 0u)
let full file index = dst file index "xyzw"
let all file index = src file index "xyzw"
let neg x = x ||| 0x01000000u
let absolute x = x ||| 0x0b000000u
let saturate x = x ||| 0x00100000u
let relative x = x ||| 0x2000u

let mov d s = op 1 [d;s]
let add d a b = op 2 [d;a;b]
let dcl usage target = op 31 [0x80000000u ||| usage;target]
let def index (values:float32 list) = op 81 (full constant index::List.map bits values)
let defi index (count:int) = op 48 [full constInt index;uint32 count;0u;0u;0u]
let rep index = op 38 [all constInt index]
let endrep,elseOp,endif,breakOp = op 39 [],op 42 [],op 43 [],op 44 []
let ifc comparison a b = compare 41 comparison [a;b]
// Predication: flag the instruction and insert the predicate after its destination.
let p0,p0s = full 19u 0,all 19u 0
let p0at swizzle = src 19u 0 swizzle
let no x = x ||| 0x0d000000u
let setp comparison target a b = compare 94 comparison [target;a;b]
let when' guard = function
    | token::target::sources -> (token + 0x11000000u)::target::guard::sources
    | words -> failwithf "not predicable: %A" words
let ifp guard = op 40 [guard]
let breakp guard = op 96 [guard]
let comparisons : (int*(float32 -> float32 -> bool)) list = [1,(>);2,(=);3,(>=);4,(<);5,(<>);6,(<=)]
let r0,r0s,v0,c0 =full temp 0,all temp 0,all input 0,all constant 0
let color = full colorOut 0
let dclV0 = dcl 5u (full input 0) // texcoord0
let finish = mov color r0s
let ps body = program ps30 (dclV0::body)
let vs body = program vs30 (dcl 0u (full input 0)::dcl 0u (full output 0)::body)

// --- decode and execute -------------------------------------------------------

let corpus = ResizeArray<byte[]>()
/// Continue only with what survives the canonical IR encoding.
let load bytes =
    corpus.Add bytes
    let encoded = decodeBytes bytes |> ok |> Gpu.IrBinary.encode
    let kernel = Gpu.IrBinary.decode encoded |> ok
    equal "IR round trip" encoded (Gpu.IrBinary.encode kernel)
    kernel
let row i = Vector4(float32 i,float32 i+0.25f,float32 i+0.5f,float32 i+0.75f)
let internal execute bytes (value:Vector4) =
    let kernel = load bytes
    let shader = Shader.compile kernel
    let constants = [|for i in 0..255 do for j in 0..3 -> (row i)[j]|] |> Array.collect BitConverter.GetBytes
    let bindings = Bindings()
    // Only the stage's own c file is bound: 152 for vertex, 153 for pixel shaders.
    bindings[struct(0,(if kernel.Stage = Fragment then 153 else 152))] <- Storage { Bytes=constants; Start=0; Size=constants.Length }
    let l = Lane shader
    for i in kernel.Inputs do l.Inputs[i.Index] <- value
    run shader bindings Unchecked.defaultof<Slice> [|l|]
    l
let pixel bytes value = (execute bytes value).Outputs[0]
let vertex bytes value = (execute bytes value).Position
let reject what bytes =
    match (try decodeBytes bytes with e -> failwithf "%s escaped decodeBytes: %O" what e) with
    | Error _ -> ()
    | Ok k -> failwithf "%s: expected rejection; got %s" what (Print.kernel k)

let p = Vector4(1f,-2f,3f,0.5f)

let testAlu () =
    let check what expected body = equal what expected (pixel (ps (body @ [finish])) p)
    equal "mov token" [0x02000001u;0x800f0800u;0x80e40000u] finish
    check "swizzle" (Vector4(0.5f,3f,-2f,1f)) [mov r0 (src input 0 "wzyx")]
    check "masked mov" (Vector4(3f,-2f,1f,0.5f)) [mov r0 v0;mov (dst temp 0 "xz") (src input 0 "zyxw")]
    // Every source component is read before any destination component is written.
    check "self rotate" (Vector4(-2f,3f,0.5f,1f)) [mov r0 v0;mov r0 (src temp 0 "yzwx")]
    check "self swap" (Vector4(-2f,1f,3f,0.5f)) [mov r0 v0;mov (dst temp 0 "xy") (src temp 0 "yxzw")]
    check "aliased add" (Vector4(2.5f,-2f,-2.5f,0.5f)) [mov r0 v0;add (dst temp 0 "xz") (src temp 0 "wzyx") (neg (src temp 0 "yxwz"))]
    check "absolute" (Vector4(1f,2f,3f,0.5f)) [mov r0 (absolute v0)]
    check "mad_sat" (Vector4(0.75f,0f,1f,0.5f))
        [def 0 [0.5f;0.5f;0.5f;0.5f];def 1 [0.25f;0.25f;0.25f;0.25f];op 4 [saturate r0;v0;c0;all constant 1]]
    check "dp3 replicates" (Vector4 14f) [op 8 [r0;v0;v0]]
    check "aliased dp4" (Vector4(1f,14.25f,14.25f,0.5f)) [mov r0 v0;op 9 [dst temp 0 "yz";r0s;r0s]]
    check "rcp" (Vector4 2f) [op 6 [r0;src input 0 "wwww"]]
    check "cmp" (Vector4(10f,-1f,10f,10f))
        [def 0 [10f;10f;10f;10f];def 1 [-1f;-1f;-1f;-1f];op 88 [r0;v0;c0;all constant 1]]
    // DEF overrides the bound c0; c1 still comes from the register file.
    check "def" (Vector4(11f,21.25f,31.5f,41.75f)) [def 0 [10f;20f;30f;40f];add r0 c0 (all constant 1)]
    check "comment" p [[0x0002fffeu;0xdeadbeefu;0x0000ffffu];mov r0 v0]
    equal "ps_2_0" p (pixel (program ps20 [dcl 0u (full address 0);mov r0 (all address 0);finish]) p)
    equal "vs_2_0" p (vertex (program vs20 [dcl 0u (full input 0);mov (full rastOut 0) v0]) p)

let testFlow () =
    let x,half = src input 0 "xxxx",src constant 0 "xxxx"
    let defs = [def 0 [0.5f;0f;0f;0f];def 1 [1f;2f;3f;4f];def 2 [5f;6f;7f;8f]]
    for code,test in comparisons do
        let shader = ps (defs @ [ifc code x half;mov r0 (all constant 1);elseOp;mov r0 (all constant 2);endif;finish])
        for value in [0.25f;0.5f;0.75f] do
            let expected = if test value 0.5f then Vector4(1f,2f,3f,4f) else Vector4(5f,6f,7f,8f)
            equal (sprintf "ifc %d %g" code value) expected (pixel shader (Vector4 value))
    let partial = ps (defs @ [mov r0 v0;ifc 1 x half;mov (dst temp 0 "y") (all constant 1);endif;finish])
    equal "if without else" [Vector4(0.75f,2f,0.75f,0.75f);Vector4 0.25f] [for v in [0.75f;0.25f] -> pixel partial (Vector4 v)]

    // Definitions precede all other instructions.
    let start outer inner = [def 0 [0f;0f;0f;0f];def 1 [3f;3f;3f;3f];defi 0 outer;defi 1 inner;mov r0 c0]
    let accumulate = add r0 r0s v0
    let repeat what (times:float32) outer inner body = equal what (times*p) (pixel (ps (start outer inner @ body @ [finish])) p)
    repeat "rep" 5f 5 0 [rep 0;accumulate;endrep]
    repeat "rep zero" 0f 0 0 [rep 0;accumulate;endrep]
    repeat "nested rep" 6f 2 3 [rep 0;rep 1;accumulate;endrep;endrep]
    repeat "inner break" 2f 2 3 [rep 0;rep 1;accumulate;breakOp;endrep;endrep]
    repeat "break_ge" 3f 5 0 [rep 0;accumulate;compare 45 3 [src temp 0 "xxxx";src constant 1 "xxxx"];endrep]

    let start = start 2 3
    let bad what body = reject what (ps (start @ body @ [finish]))
    let condition = ifc 1 x half
    bad "unterminated if" [condition]
    bad "unterminated else" [condition;elseOp]
    bad "unterminated rep" [rep 0]
    bad "stray else" [elseOp]
    bad "stray endif" [endif]
    bad "stray endrep" [endrep]
    bad "second else" [condition;elseOp;elseOp;endif]
    bad "else in rep" [condition;rep 0;elseOp;endrep;endif]
    bad "crossed if/rep" [condition;rep 0;endif;endrep]
    bad "crossed rep/if" [rep 0;condition;endrep;endif]
    bad "break outside rep" [breakOp]
    bad "breakc outside rep" [compare 45 1 [x;half]]
    bad "rep float register" [op 38 [c0];endrep]
    bad "rep without count" [op 38 [];endrep]
    for code in [0;7] do bad "comparison" [ifc code x half;endif]
    let one = mov (full temp 1) v0
    let useOne = mov r0 (all temp 1)
    pixel (ps (start @ [condition;one;elseOp;one;endif;useOne;finish])) p |> equal "initialized by both" p
    bad "initialized by then only" [condition;one;endif;useOne]
    bad "initialized by else only" [condition;elseOp;one;endif;useOne]

let testPredicate () =
    let c1,c2 = all constant 1,all constant 2
    let on,off = Vector4(1f,2f,3f,4f),Vector4(5f,6f,7f,8f)
    let defs limits = [def 0 limits;def 1 [1f;2f;3f;4f];def 2 [5f;6f;7f;8f]]
    equal "setp token" [0x0301005eu;0xb00f1000u;0x90e40000u;0xa0e40000u] (setp 1 p0 v0 c0)
    equal "predicated token" [0x13000001u;0x800f0000u;0xbde41000u;0xa0e40001u] (when' (no p0s) (mov r0 c1))

    // Each component compares separately; p against these is >, =, <, =.
    let limits = [0.5f;-2f;4f;0.5f]
    for code,test in comparisons do
        for inverted in [false;true] do
            let guard = if inverted then no p0s else p0s
            let shader = ps (defs limits @ [setp code p0 v0 c0;mov r0 c2;when' guard (mov r0 c1);finish])
            for value in [p;Vector4(-1f,-3f,5f,0f);Vector4 nanf] do
                let mutable expected = off
                for i in 0..3 do
                    if test (value[i]) (limits[i]) <> inverted then expected[i] <- on[i]
                equal (sprintf "setp %d %A, inverted %b" code value inverted) expected (pixel shader value)

    // r0 = c2 and p0 = (true,false,true,false).
    let start = defs [0.5f;0.5f;0.5f;0.5f] @ [mov r0 c2;setp 1 p0 v0 c0]
    let check what expected body = equal what expected (pixel (ps (start @ body @ [finish])) p)
    let px,py = p0at "xxxx",p0at "yyyy"
    check "replicated true" on [when' px (mov r0 c1)]
    check "replicated false" off [when' py (mov r0 c1)]
    check "replicated !true" off [when' (no px) (mov r0 c1)]
    check "replicated !false" on [when' (no py) (mov r0 c1)]
    check "predicate and write mask" (Vector4(5f,6f,3f,8f)) [when' p0s (mov (dst temp 0 "yz") c1)]
    check "predicated swap" (Vector4(7f,6f,5f,8f)) [when' p0s (mov r0 (src temp 0 "zyxw"))]
    // The kept components are not results, so they are not saturated.
    check "predicated saturate" (Vector4(1f,6f,1f,8f)) [when' p0s (mov (saturate r0) c1)]
    check "predicated dp3" (Vector4(14f,6f,14f,8f)) [when' p0s (op 8 [r0;c1;c1])]
    check "masked setp" (Vector4(1f,2f,3f,8f)) [setp 4 (dst 19u 0 "yw") v0 c0;when' p0s (mov r0 c1)]
    check "setp source modifier" (Vector4(5f,2f,7f,8f)) [setp 1 p0 (neg v0) c0;when' p0s (mov r0 c1)]
    equal "predicated output" (Vector4(1f,6f,3f,8f)) (pixel (ps (start @ [mov color v0;when' (no p0s) (mov color c2)])) p)

    check "if p0.x" on [ifp px;mov r0 c1;endif]
    check "if !p0.y" on [ifp (no py);mov r0 c1;endif]
    check "if p0.y else" on [ifp py;mov r0 c0;elseOp;mov r0 c1;endif]
    check "p0 kept across a branch" (Vector4(1f,6f,3f,8f)) [ifp py;mov r0 c0;endif;when' p0s (mov r0 c1)]
    for guard,expected in [px,on;py,off] do
        check "p0 set by both branches" expected
            [ifp guard;setp 1 p0 c1 c0;elseOp;setp 1 p0 c0 c1;endif;when' p0s (mov r0 c1)]

    // Up to five iterations, each adding p. All of these stop adding once r0.x = 3.
    let x,setX = src temp 0 "xxxx",dst 19u 0 "x"
    let loop body = ps ([def 0 [0f;0f;0f;0f];def 1 [3f;3f;3f;3f];defi 0 5;mov r0 c0;rep 0] @ body @ [endrep;finish])
    let accumulate = add r0 r0s v0
    for what,body in
        ["breakp",[accumulate;setp 3 setX x c1;breakp px]
         "breakp negated",[accumulate;setp 4 setX x c1;breakp (no px)]
         "breakp second component",[accumulate;setp 3 (dst 19u 0 "y") x c1;breakp py]
         "break in if p0",[accumulate;setp 3 setX x c1;ifp px;breakOp;endif]
         "predicated loop body",[setp 4 p0 x c1;when' p0s accumulate]] do
        equal what (3f*p) (pixel (loop body) p)

    // Vertex shaders, including a predicated write to a0.
    let mova channel = op 46 [dst address 0 "x";src input 0 channel]
    let choose =
        vs [mova "xxxx";setp 1 setX (src input 0 "yyyy") (src constant 0 "xxxx");when' px (mova "zzzz")
            op 1 [full output 0;relative c0;src address 0 "xxxx"]]
    equal "predicated mova, true" (row 5) (vertex choose (Vector4(2f,1f,5f,0f)))
    equal "predicated mova, false" (row 2) (vertex choose (Vector4(2f,-1f,5f,0f)))

    // Pixels of a quad with different predicates still take derivatives together.
    let derivative =
        load (ps [def 0 [1f;1f;1f;1f];def 1 [-1f;-1f;-1f;-1f];setp 1 p0 v0 c0;mov r0 c1;when' px (op 91 [r0;v0]);finish])
        |> Shader.compile
    let quad =
        [|for value in [0f;2f;10f;14f] do
            let l = Lane derivative
            l.Inputs[0] <- Vector4 value
            yield l|]
    run derivative (Bindings()) Unchecked.defaultof<Slice> quad
    equal "predicated dsx" [|-1f;2f;4f;4f|] (quad |> Array.map (fun l -> l.Outputs[0].X))
    load (ps (dcl 0x10000000u (full sampler 0)::start @ [when' p0s (op 66 [r0;v0;all sampler 0]);finish])) |> ignore

    // --- rejections ---
    let bad what body = reject what (ps (start @ body @ [finish]))
    let set = mov r0 c1
    for code in [0;7;8;9;0x21;0x81] do bad (sprintf "setp comparison %x" code) [setp code p0 v0 c0]
    for modifier in [0x00100000u;0x00200000u;0x00400000u;0x01000000u;0x2000u] do
        bad (sprintf "setp destination %08x" modifier) [setp 1 (p0 ||| modifier) v0 c0]
    bad "setp empty mask" [setp 1 (register 19u 0) v0 c0]
    bad "setp p1" [setp 1 (full 19u 1) v0 c0]
    bad "setp to temp" [setp 1 r0 v0 c0]
    bad "setp missing operand" [compare 94 1 [p0;v0]]
    bad "setp extra operand" [compare 94 1 [p0;v0;c0;c0]]
    bad "setp from p0" [setp 1 p0 p0s c0]
    bad "mov to p0" [mov p0 v0]
    bad "mov from p0" [mov r0 p0s]
    bad "if_comp on p0" [ifc 1 px py;endif]
    for what,guard in
        ["swizzle yxzw",p0at "yxzw"
         "swizzle xxyy",p0at "xxyy"
         "negated",neg p0s
         "absolute",absolute p0s
         "negated absolute",p0s ||| 0x0c000000u
         "relative",relative p0s
         "temp",r0s
         "boolean constant",all 14u 0
         "p1",all 19u 1
         "unmarked",p0s &&& 0x7fffffffu] do
        bad ("predicate operand: " + what) [when' guard set]
    bad "missing predicate" [[0x12000001u;r0;c1]]
    bad "missing source after predicate" [[0x12000001u;r0;p0s]]
    bad "predicate without its flag" [op 1 [r0;p0s;c1]]
    let flag extra = function token::rest -> (token ||| extra)::rest | [] -> []
    for extra in [0x20000000u;0x40000000u;0x80000000u] do
        bad (sprintf "instruction flags %08x" extra) [flag extra (when' p0s set)]

    // Each instruction is accepted as it is, but not predicated.
    let a,b = src input 0 "xxxx",src input 0 "yyyy"
    for what,before,instruction,after in
        ["nop",[],op 0 [],[]
         "texkill",[],op 65 [full input 0],[]
         "if",[],ifp px,[endif]
         "if_comp",[],ifc 1 a b,[endif]
         "else",[ifp px],elseOp,[endif]
         "endif",[ifp px],endif,[]
         "rep",[],rep 0,[endrep]
         "endrep",[rep 0],endrep,[]
         "break",[rep 0;ifp px],breakOp,[endif;endrep]
         "break_comp",[rep 0],compare 45 1 [a;b],[endrep]
         "breakp",[rep 0],breakp px,[endrep]] do
        let shader instruction = ps (defi 0 2::start @ before @ [instruction] @ after @ [finish])
        load (shader instruction) |> ignore
        reject ("predicated " + what) (shader (flag 0x10000000u instruction))
    bad "predicated setp" [when' p0s (setp 1 p0 v0 c0)]
    reject "predicated def" (ps [flag 0x10000000u (def 0 [1f;1f;1f;1f]);mov color v0])

    let inLoop body = reject "breakp operand" (ps (defi 0 2::start @ [rep 0] @ body @ [endrep;finish]))
    bad "breakp outside a loop" [breakp px]
    inLoop [breakp p0s]
    inLoop [breakp (neg px)]
    inLoop [breakp (all 14u 0)]
    inLoop [breakp (src temp 0 "xxxx")]
    inLoop [op 96 []]
    inLoop [compare 96 1 [px]]
    bad "if p0 without a component" [ifp p0s;endif]

    // Unwritten predicate components, and old values that do not exist.
    let fresh body = ps (defi 0 0::defs [0.5f;0.5f;0.5f;0.5f] @ body)
    let setX = setp 1 setX v0 c0
    equal "only the written lanes are read" (Vector4(5f,-2f,3f,0.5f))
        (pixel (fresh [mov r0 v0;setX;when' p0s (mov (dst temp 0 "x") c2);finish]) p)
    let unwritten what body = reject ("unwritten: " + what) (fresh (mov r0 v0::body @ [finish]))
    unwritten "p0" [when' p0s set]
    unwritten "p0.y" [setX;when' p0s (mov (dst temp 0 "xy") c1)]
    unwritten "if p0.y" [setX;ifp py;endif]
    unwritten "p0 after one branch" [ifc 1 a b;setp 1 p0 v0 c0;endif;when' p0s set]
    unwritten "p0 after an empty loop" [rep 0;setp 1 p0 v0 c0;endrep;when' p0s set]
    let all1 = all temp 1
    unwritten "temp" [setp 1 p0 v0 c0;when' p0s (mov (full temp 1) c1);mov r0 all1]
    unwritten "temp component" [setp 1 p0 v0 c0;mov (dst temp 1 "x") v0;when' p0s (mov (dst temp 1 "xy") c1)]
    unwritten "temp written under p0 and !p0" [setX;when' px (mov (full temp 1) c1);when' (no px) (mov (full temp 1) c2);mov r0 all1]
    reject "unwritten: color" (fresh [setp 1 p0 v0 c0;when' p0s (mov color c1)])
    reject "unwritten: position" (vs [setp 1 p0 v0 c0;when' p0s (mov (full output 0) v0)])

    // Shader model 2.
    let t0 = all address 0
    let sm2 body = program ps20 (dcl 0u (full address 0)::mov r0 t0::body @ [finish])
    load (sm2 []) |> ignore
    reject "ps_2_0 setp" (sm2 [setp 1 p0 t0 t0])
    reject "ps_2_0 predication" (sm2 [when' p0s (mov r0 t0)])
    reject "vs_2_0 setp" (program vs20 [dcl 0u (full input 0);setp 1 p0 v0 v0;mov (full rastOut 0) v0])
    reject "vs_2_0 if p0" (program vs20 [dcl 0u (full input 0);ifp px;endif;mov (full rastOut 0) v0])

    let good = ps (start @ [when' p0s set;ifp px;endif;finish])
    pixel good p |> equal "truncation baseline" (Vector4(1f,6f,3f,8f))
    for n in 0..good.Length-1 do reject (sprintf "predicated, truncated to %d" n) (Array.take n good)

let testCalls () =
    let target n = 0xa0e41000u ||| uint32 (n:int)
    let call n = op 25 [target n]
    let callnz n guard = op 26 [target n;guard]
    let ret = op 28 []
    let label n = op 30 [target n]
    let sub n body = label n::body @ [ret]
    let defb index value = op 47 [full 14u index;value]
    let loopDef index (count:int) (first:int) (step:int) = op 48 [full constInt index;uint32 count;uint32 first;uint32 step;0u]
    let loop index = op 27 [all 15u 0;all constInt index]
    let endloop = op 29 []
    let accumulate = add r0 r0s v0
    let c1,c2 = all constant 1,all constant 2
    let on,off = Vector4(1f,2f,3f,4f),Vector4(5f,6f,7f,8f)
    let defs = [def 0 [0f;0f;0f;0f];def 1 [1f;2f;3f;4f];def 2 [5f;6f;7f;8f];defi 0 3;defi 1 2;defb 0 1u;defb 1 0u]
    /// r0 = v0 on entry; subs follow main's ret.
    let shader main subs = ps (defs @ mov r0 v0::main @ [finish;ret] @ List.concat subs)
    let check what expected main subs = equal what expected (pixel (shader main subs) p)
    let rejectFor reason what bytes =
        match (try decodeBytes bytes with e -> failwithf "%s escaped decodeBytes: %O" what e) with
        | Error message when message.Contains(reason:string) -> ()
        | Error message -> failwithf "%s: expected '%s'; got '%s'" what reason message
        | Ok _ -> failwithf "%s: expected rejection" what

    // --- caller state ---
    check "ret without subroutines" p [] []
    check "call" (2f*p) [call 0] [sub 0 [accumulate]]
    check "call twice" (3f*p) [call 0;call 0] [sub 0 [accumulate]]
    check "caller continues" (Vector4(5f,-2f,3f,0.5f)) [call 0;mov (dst temp 0 "x") c2] [sub 0 [mov (dst temp 0 "x") c1]]
    check "shared and nested" (4f*p) [call 7;call 2047] [sub 7 [accumulate;call 2047];sub 2047 [accumulate]]
    check "empty subroutine" p [call 0] [sub 0 []]
    check "comments around subroutines" (3f*p) [call 0;call 0]
        [[0x0001fffeu;0x0000001eu]::sub 0 [[0x0000fffeu];[0x0001fffeu;0x0000ffffu];accumulate;[0x0000fffeu]]]
    check "temp first written by callee" on [call 0;mov r0 (all temp 1)] [sub 0 [mov (full temp 1) c1]]
    check "call in rep" (4f*p) [rep 0;call 0;endrep] [sub 0 [accumulate]]
    check "rep in callee" (7f*p) [rep 0;call 0;endrep] [sub 0 [rep 1;accumulate;endrep]]
    check "break inside callee" (4f*p) [rep 0;call 0;endrep] [sub 0 [rep 1;accumulate;breakOp;endrep]]
    equal "output written by callee" on (pixel (ps (defs @ [call 0;ret] @ List.concat [sub 0 [mov color c1]])) p)

    // --- callnz and predicates; p > 0 is (true,false,true,true) ---
    let set = setp 1 p0 v0 c0
    let px,py = p0at "xxxx",p0at "yyyy"
    for what,guard,taken in
        ["p0.x",px,true;"p0.y",py,false;"!p0.x",no px,false;"!p0.y",no py,true
         "b0",all 14u 0,true;"!b0",no (all 14u 0),false;"b1",all 14u 1,false;"!b1",no (all 14u 1),true] do
        check ("callnz " + what) (if taken then on else p) [set;callnz 0 guard] [sub 0 [mov r0 c1]]
    check "setp in callee" (Vector4(1f,-2f,3f,4f)) [call 0;when' p0s (mov r0 c1)] [sub 0 [set]]
    check "setp in untaken callee" (Vector4(1f,-2f,3f,4f)) [set;callnz 0 py;when' p0s (mov r0 c1)] [sub 0 [setp 1 p0 c0 c1]]
    check "callee clears its own condition" on [set;callnz 0 px;callnz 1 px] [sub 0 [setp 1 p0 c0 c1;mov r0 c1];sub 1 [mov r0 c2]]
    check "call inside branches" off [set;ifp py;call 0;elseOp;call 1;endif] [sub 0 [mov r0 c1];sub 1 [mov r0 c2]]
    check "temp from both branches" on [set;ifp py;call 0;elseOp;call 0;endif;mov r0 (all temp 1)] [sub 0 [mov (full temp 1) c1]]
    rejectFor "not written on all paths" "temp from callnz" (shader [set;callnz 0 px;mov r0 (all temp 1)] [sub 0 [mov (full temp 1) c1]])
    rejectFor "not written on all paths" "predicate from callnz" (shader [callnz 0 (all 14u 0);when' p0s (mov r0 c1)] [sub 0 [set]])

    // --- aL ---
    let addConstant index = op 2 [r0;r0s;relative (all constant index);all 15u 0]
    let position = mov (full output 0) r0s
    let vertexCalls main subs = vs ([loopDef 0 3 2 3;loopDef 1 1 20 0;mov r0 v0] @ main @ [position;ret] @ List.concat subs)
    equal "aL in callee" (p+row 3+row 6+row 9)
        (vertex (vertexCalls [loop 0;call 0;endloop] [sub 0 [addConstant 1]]) p)
    equal "aL in conditional nested callee" (p+row 3+row 6+row 9)
        (vertex (vertexCalls [setp 1 p0 v0 (neg v0);loop 0;callnz 0 px;endloop] [sub 0 [call 1];sub 1 [addConstant 1]]) p)
    equal "aL restored after the callee's loop" (p+3f*row 20+row 2+row 5+row 8)
        (vertex (vertexCalls [loop 0;call 0;endloop] [sub 0 [loop 1;addConstant 0;endloop;addConstant 0]]) p)
    rejectFor "aL used outside a loop" "aL without the caller's loop" (vertexCalls [loop 0;call 0;endloop;call 0] [sub 0 [addConstant 1]])

    // --- nesting ---
    let nested levels body = List.foldBack (fun _ inner -> [rep 1] @ inner @ [endrep]) [1..levels] body
    check "three loops around a callee's loop" (17f*p) (nested 3 [call 0]) [sub 0 (nested 1 [accumulate])]
    rejectFor "loop nesting" "five loops across a call" (shader (nested 3 [call 0]) [sub 0 (nested 2 [accumulate])])
    for what,exit in ["break",breakOp;"break_comp",compare 45 1 [src input 0 "xxxx";src input 0 "yyyy"];"breakp",breakp px] do
        rejectFor "break outside loop" (what + " into the caller's loop") (shader [set;rep 0;call 0;endrep] [sub 0 [exit]])
    /// l0 calls l1, which calls l2, ...
    let chain count = [for i in 0..count-1 -> sub i (if i = count-1 then [accumulate] else [call (i+1)])]
    check "four calls deep" (3f*p) [call 0;call 0] (chain 4)
    rejectFor "call nesting" "five calls deep" (shader [call 0] (chain 5))

    // --- vs_2_0 ---
    let vs2 main subs = program vs20 ([dcl 0u (full input 0);defi 0 3;defb 0 1u;mov r0 v0] @ main @ [mov (full rastOut 0) r0s;ret] @ List.concat subs)
    equal "vs_2_0 calls" (6f*p) (vertex (vs2 [call 15;callnz 0 (all 14u 0)] [sub 15 [accumulate];sub 0 [rep 0;accumulate;endrep;accumulate]]) p)
    load (vs2 [] []) |> ignore
    rejectFor "call nesting" "vs_2_0 nested call" (vs2 [call 0] (chain 2))
    rejectFor "loop nesting" "vs_2_0 loops across a call" (vs2 [rep 0;call 0;endrep] [sub 0 [rep 0;accumulate;endrep]])
    rejectFor "label index" "vs_2_0 l16" (vs2 [call 16] [sub 16 []])
    reject "vs_2_0 callnz p0" (vs2 [callnz 0 px] [sub 0 []])
    let ps2 rest = program ps20 ([dcl 0u (full address 0);mov r0 (all address 0)] @ rest)
    load (ps2 [finish]) |> ignore
    reject "ps_2_0 ret" (ps2 [finish;ret])
    reject "ps_2_0 call" (ps2 ([call 0;finish;ret] @ sub 0 []))
    reject "ps_2_0 callnz" (ps2 ([callnz 0 (all 14u 0);finish;ret] @ sub 0 []))

    // --- layout ---
    let raw what reason body = rejectFor reason what (ps (defs @ mov r0 v0::body))
    let l0 = sub 0 [accumulate]
    raw "undefined label" "undefined label" [call 0;call 1;finish;ret;label 0;ret]
    raw "duplicate label" "duplicate label" ([call 0;finish;ret] @ l0 @ l0)
    raw "unused label" "unused label" ([call 0;finish;ret] @ l0 @ sub 1 [])
    raw "unused label without calls" "unused label" ([finish;ret] @ l0)
    raw "label called only by itself" "unused label" ([call 0;finish;ret] @ l0 @ sub 1 [call 1])
    raw "label called only by an unused one" "unused label" ([call 0;finish;ret] @ l0 @ sub 1 [call 2] @ sub 2 [])
    raw "recursion" "recursive" ([call 0;finish;ret] @ sub 0 [call 0])
    raw "mutual recursion" "recursive" ([call 0;finish;ret] @ sub 0 [call 1] @ sub 1 [call 0])
    raw "backward call" "backward" ([call 0;call 1;finish;ret] @ l0 @ sub 1 [call 0])
    raw "main without ret" "end in ret" ([call 0;finish] @ l0)
    raw "main without ret or calls" "preceding ret" (finish::l0)
    raw "subroutine without ret" "end in ret" [call 0;finish;ret;label 0;accumulate]
    raw "subroutine without ret before label" "end in ret" ([call 0;call 1;finish;ret;label 0;accumulate] @ sub 1 [])
    raw "code after main" "after ret" [finish;ret;finish]
    raw "code after main with calls" "after ret" ([call 0;finish;ret;finish] @ l0)
    raw "second ret" "after ret" [finish;ret;ret]
    raw "code after subroutine" "after ret" ([call 0;finish;ret] @ l0 @ [accumulate])
    let branch = ifc 1 (src input 0 "xxxx") (src input 0 "yyyy")
    raw "ret in if" "endif" [finish;branch;ret;endif]
    raw "ret in rep" "end of loop" [finish;rep 0;ret;endrep]
    raw "ret in callee's if" "after ret" ([call 0;finish;ret] @ [label 0;branch;ret;endif;ret])
    raw "if open at callee's ret" "endif" ([call 0;finish;ret] @ sub 0 [branch])
    raw "if open at main's ret" "endif" ([call 0;finish;branch;ret] @ l0)
    raw "label in if" "end in ret" ([call 0;finish;branch;label 0;endif;ret])
    for what,opening,closing in ["endif",branch,endif;"else",branch,elseOp;"endrep",rep 0,endrep] do
        raw (what + " in callee") "delimiter in subroutine" ([opening;call 0;closing;finish;ret] @ sub 0 [closing])
    raw "def in callee" "declaration after" ([call 0;finish;ret] @ sub 0 [def 3 [0f;0f;0f;0f]])
    raw "dcl in callee" "declaration after" ([call 0;finish;ret] @ sub 0 [dcl 0x10000000u (full sampler 0)])
    raw "defb in callee" "declaration after" ([call 0;finish;ret] @ sub 0 [defb 2 1u])

    // --- operands and instruction tokens ---
    let bad what instruction = reject what (shader [set;instruction] [l0])
    load (shader [set;call 0] [l0]) |> ignore
    load (shader [set;callnz 0 px] [l0]) |> ignore
    for what,operand in
        ["swizzle",src 18u 0 "xxxx";"unmarked",target 0 &&& 0x7fffffffu;"negated",neg (target 0);"not",no (target 0)
         "relative",relative (target 0);"reserved bit",target 0 ||| 0x4000u;"temp",r0s;"l2048",target 0 ||| 0x800u] do
        bad ("call operand: " + what) (op 25 [operand])
        bad ("callnz operand: " + what) (op 26 [operand;px])
        reject ("label operand: " + what) (shader [set;call 0] [[op 30 [operand];ret]])
    bad "call without label" (op 25 [])
    bad "call with extra operand" (op 25 [target 0;px])
    bad "callnz without condition" (op 26 [target 0])
    bad "callnz with extra operand" (op 26 [target 0;px;px])
    for what,guard in
        ["p0.xyzw",p0s;"negated p0",neg px;"p1",src 19u 1 "xxxx";"temp",src temp 0 "xxxx"
         "integer",all constInt 0;"b2 without defb",all 14u 2;"b16",all 14u 16] do
        bad ("callnz condition: " + what) (callnz 0 guard)
    reject "callnz on unwritten p0" (shader [callnz 0 px] [l0])
    let flag extra = function token::rest -> (token ||| extra)::rest | [] -> []
    for extra in [0x00010000u;0x00800000u;0x10000000u;0x20000000u;0x40000000u;0x80000000u] do
        bad (sprintf "call flags %08x" extra) (flag extra (call 0))
        bad (sprintf "callnz flags %08x" extra) (flag extra (callnz 0 px))
        reject (sprintf "ret flags %08x" extra) (ps [mov color v0;flag extra ret])
        reject (sprintf "callee ret flags %08x" extra) (shader [call 0] [[label 0;flag extra ret]])
        reject (sprintf "label flags %08x" extra) (shader [call 0] [[flag extra (label 0);ret]])
    reject "predicated call" (shader [set;when' px [0x02000019u;target 0;target 0]] [l0])
    reject "ret operand" (ps [mov color v0;op 28 [v0]])
    reject "label without operand" (shader [call 0] [[op 30 [];ret]])
    reject "label with extra operand" (shader [call 0] [[op 30 [target 0;target 0];ret]])
    let good = shader [set;callnz 0 px] [sub 0 [call 1];sub 1 [accumulate]]
    pixel good p |> equal "truncation baseline" (2f*p)
    for n in 0..good.Length-1 do reject (sprintf "calls, truncated to %d" n) (Array.take n good)

    // --- expansion limits; decoded directly, to keep these out of the damage corpus ---
    let accept what bytes = match decodeBytes bytes with Ok _ -> () | Error e -> failwithf "%s: %s" what e
    let nops count = List.replicate count (op 0 [])
    // dcl, mov, finish and ret, then 4 calls of 8189 nops and a ret: exactly 32768.
    let expanded extra = ps (mov r0 v0::nops extra @ [call 0;call 0;call 0;call 0;finish;ret] @ sub 0 ([0x0000fffeu]::nops 8189))
    accept "32768 expanded instructions" (expanded 0)
    rejectFor "too many instructions" "32769 expanded instructions" (expanded 1)
    // Without ret the end token counts as an instruction; after ret it does not.
    let flat count = ps (nops (count-3) @ [mov r0 v0;finish])
    accept "32767 instructions and end" (flat 32767)
    rejectFor "too many instructions" "32768 instructions and end" (flat 32768)
    let flatRet count = ps (nops (count-4) @ [mov r0 v0;finish;ret])
    accept "32768 instructions with ret" (flatRet 32768)
    rejectFor "too many instructions" "32769 instructions with ret" (flatRet 32769)
    // The budget ends indexing before the missing ret at the end is noticed.
    raw "oversized source after a call" "too many instructions" ([call 0;finish;ret;label 0] @ nops 32768)
    let calls count n = List.replicate count (call n)
    rejectFor "too many instructions" "fan-out"
        (shader (calls 200 0) [sub 0 (calls 200 1);sub 1 (calls 200 2);sub 2 (calls 200 3);sub 3 [accumulate]])
    // Comments are free, but must not be walked again by each of the calls.
    accept "repeated comments" (ps (mov r0 v0::calls 10000 0 @ [finish;ret] @ sub 0 [List.replicate 200000 0x0000fffeu]))

    // Plain calls add no control flow nesting; conditional ones add one level each.
    let deep levels guard = shader ([set] @ List.replicate levels branch @ [guard] @ List.replicate levels endif) [l0]
    accept "call at the nesting limit" (deep 64 (call 0))
    accept "callnz at the nesting limit" (deep 63 (callnz 0 px))
    rejectFor "control flow nesting" "callnz past the nesting limit" (deep 64 (callnz 0 px))

let testRelative () =
    let mova mask = op 46 [dst address 0 mask;v0]
    let position = full output 0
    let load' index swizzle by = op 1 [position;relative (src constant index swizzle);src address 0 by]
    equal "relative token" [0x03000001u;0xe00f0000u;0xa0e42002u;0xb0000000u] (load' 2 "xyzw" "xxxx")
    let shader = vs [mova "x";load' 2 "xyzw" "xxxx"]
    // MOVA rounds to nearest; ties are left out.
    for x,expected in [0f,2;2.6f,5;3.4f,5;-1.4f,1;-1.6f,0;253f,255] do
        equal (sprintf "c[a0.x+2], %g" x) (row expected) (vertex shader (Vector4(x,0f,0f,0f)))
    // The value past the file is unspecified, but the access must stay in bounds.
    for x in [-3f;254f;100000f] do vertex shader (Vector4(x,0f,0f,0f)) |> ignore
    equal "c[a0.y].wzyx" (Vector4(7.75f,7.5f,7.25f,7f)) (vertex (vs [mova "xy";load' 0 "wzyx" "yyyy"]) (Vector4(1f,7f,0f,0f)))
    let sum = vs [mova "x";op 2 [position;relative c0;src address 0 "xxxx";all constant 1]]
    equal "operand after address token" (row 4 + row 1) (vertex sum (Vector4 4f))

    reject "a0 unwritten" (vs [load' 2 "xyzw" "xxxx"])
    reject "a0.y unwritten" (vs [mova "x";load' 2 "xyzw" "yyyy"])
    reject "missing address token" (vs [mova "x";op 1 [position;relative c0]])
    reject "vector address" (vs [mova "x";load' 2 "xyzw" "xyzw"])
    reject "temp as address" (vs [mov r0 v0;op 1 [position;relative c0;src temp 0 "xxxx"]])
    reject "relative temp" (vs [mov r0 v0;mova "x";op 1 [position;relative r0s;src address 0 "xxxx"]])
    reject "mov to a0" (vs [mov (dst address 0 "x") v0;mov position v0])
    reject "mova to temp" (vs [op 46 [r0;v0];mov position r0s])
    reject "mova in pixel shader" (ps [mova "x";mov color v0])

/// Vertex s0 and pixel s0 are independent, in both texture and sampler state.
let testVertexTexture () =
    let texldl = [dcl 0x10000000u (full sampler 0);op 95 [r0;v0;all sampler 0]]
    let vertexKernel = load (vs (texldl @ [mov (full output 0) r0s]))
    let pixelKernel = load (ps (texldl @ [finish]))
    let declared (k:Kernel) = k.Textures |> List.map (fun t -> t.Binding)
    equal "vertex texture declaration" [24] (declared vertexKernel)
    equal "pixel texture declaration" [8] (declared pixelKernel)

    let bindings = Bindings()
    let bind texture state mode (left:Vector4) (right:Vector4) =
        let data = [|for texel in [left;right] do for i in 0..3 -> texel[i]|] |> Array.collect BitConverter.GetBytes
        let image = { Width=2; Height=1; Format=Rbt.Gpu.Device.TextureFormat.RGBA32Float; Data=data }
        let nearest = Rbt.Gpu.Device.FilterMode.Nearest
        let filter : Rbt.Gpu.Device.SamplerDescriptor =
            { AddressModeU=mode; AddressModeV=mode; AddressModeW=mode
              MagFilter=nearest; MinFilter=nearest; MipmapFilter=nearest; MaxAnisotropy=1f; Compare=Option.None }
        bindings[struct(0,texture)] <- Texture(image,Option.None)
        bindings[struct(0,state)] <- Filter filter
    // u = 1.25 repeats to the left texel, but clamps to the right one.
    bind 24 154 Rbt.Gpu.Device.AddressMode.Repeat (row 10) (row 20)
    bind 8 136 Rbt.Gpu.Device.AddressMode.ClampToEdge (row 30) (row 40)
    let sampled kernel =
        let shader = Shader.compile kernel
        let l = Lane shader
        l.Inputs[0] <- Vector4(1.25f,0.5f,0f,0f)
        run shader bindings Unchecked.defaultof<Slice> [|l|]
        l
    equal "vertex texldl" (row 10) (sampled vertexKernel).Position
    equal "pixel texldl" (row 40) (sampled pixelKernel).Outputs[0]

/// Several semantics in disjoint components of one vs_3_0 output or ps_3_0 input register.
let testPacked () =
    let tex index = 5u ||| (uint32 (index:int) <<< 16)
    let col index = 10u ||| (uint32 (index:int) <<< 16)
    let o (mask:string) = dst output 4 mask
    let v (mask:string) = dst input 2 mask
    /// Every permutation of a list, for the declaration order.
    let rec orders = function
        | [] -> [[]]
        | items -> [for x in items do for rest in orders (List.except [x] items) -> x::rest]
    let runWith bytes (inputs:(int*Vector4) list) =
        let kernel = load bytes
        let shader = Shader.compile kernel
        let l = Lane shader
        equal "input slots" (inputs |> List.map fst |> List.sort) (kernel.Inputs |> List.map (fun i -> i.Index) |> List.sort)
        for d in kernel.Inputs do equal "input type" (Vec(F32,4)) d.Ty
        for slot,value in inputs do l.Inputs[slot] <- value
        run shader (Bindings()) Unchecked.defaultof<Slice> [|l|]
        kernel,l
    let rejectFor reason what bytes =
        match (try decodeBytes bytes with e -> failwithf "%s escaped decodeBytes: %O" what e) with
        | Error message when message.Contains(reason:string) -> ()
        | Error message -> failwithf "%s: expected '%s'; got '%s'" what reason message
        | Ok _ -> failwithf "%s: expected rejection" what

    // --- vertex outputs; vs declares position v0 and o0 ---
    let position = mov (full output 0) v0
    let vsOut what (expected:(int*Vector4) list) body =
        let kernel,l = runWith (vs (body @ [position])) [0,p]
        equal (what + ": position") p l.Position
        equal (what + ": slots") (expected |> List.map fst) (kernel.Outputs |> List.map (fun x -> x.Index))
        for d in kernel.Outputs do equal (what + ": type") (Vec(F32,4)) d.Ty
        for slot,value in expected do equal (sprintf "%s: slot %d" what slot) value l.Outputs[slot]
    let halves = [0,Vector4(1f,-2f,0f,1f);1,Vector4(0f,0f,3f,0.5f)]
    let xy,zw = dcl (tex 0) (o "xy"),dcl (tex 1) (o "zw")
    let whole = mov (o "xyzw") v0
    for declarations in orders [xy;zw] do
        vsOut "one mov across two semantics" halves (declarations @ [whole])
        vsOut "one mov per component" halves (declarations @ [for c in ["w";"y";"x";"z"] -> mov (o c) v0])
        vsOut "mov straddling the masks" halves (declarations @ [mov (o "yz") v0;mov (o "xw") v0])
    // Noncontiguous masks, each keeping its components in place.
    for declarations in orders [dcl (tex 7) (o "xz");dcl (col 1) (o "y");dcl (tex 3) (o "w")] do
        vsOut "noncontiguous outputs" [3,Vector4(0f,0f,0f,0.5f);7,Vector4(1f,0f,3f,1f);9,Vector4(0f,-2f,0f,1f)] (declarations @ [whole])
    vsOut "four outputs" [0,Vector4(1f,0f,0f,1f);1,Vector4(0f,-2f,0f,1f);2,Vector4(0f,0f,3f,1f);8,Vector4(0f,0f,0f,0.5f)]
        [dcl (col 0) (o "w");dcl (tex 2) (o "z");dcl (tex 1) (o "y");dcl (tex 0) (o "x");whole]
    vsOut "partly declared register" [0,Vector4(1f,0f,0f,1f);1,Vector4(0f,0f,3f,1f)]
        [dcl (tex 0) (o "x");dcl (tex 1) (o "z");mov (o "xz") v0]
    vsOut "two packed registers" [0,Vector4(1f,-2f,0f,1f);1,Vector4(0f,0f,3f,0.5f);2,Vector4(0f,0f,3f,0.5f);3,Vector4(1f,-2f,0f,1f)]
        [xy;dcl (tex 2) (dst output 5 "zw");zw;dcl (tex 3) (dst output 5 "xy");whole;mov (full output 5) v0]

    let branch = ifc 1 (src input 0 "xxxx") (src input 0 "yyyy") // taken for p
    let set = setp 1 p0 v0 (neg v0) // p > 0: (true,false,true,true)
    let negative = neg v0
    vsOut "outputs written by both branches" halves [xy;zw;branch;whole;elseOp;mov (o "xyzw") negative;endif]
    vsOut "outputs written before a branch" [0,Vector4(1f,2f,0f,1f);1,Vector4(0f,0f,-3f,0.5f)]
        [xy;zw;whole;branch;mov (o "yz") negative;endif]
    vsOut "predicated write across semantics" [0,Vector4(-1f,-2f,0f,1f);1,Vector4(0f,0f,-3f,-0.5f)]
        [xy;zw;set;whole;when' p0s (mov (o "xyzw") negative)]

    let bad reason what body = rejectFor reason what (vs (body @ [position]))
    let overlap,duplicate = "overlapping output declaration","duplicate output semantic"
    bad overlap "output overlap" [xy;dcl (tex 1) (o "yz");whole]
    bad overlap "same output mask" [xy;dcl (tex 1) (o "xy");mov (o "xy") v0]
    bad overlap "output overlapping the second mask" [xy;dcl (tex 1) (o "z");dcl (tex 2) (o "zw");whole]
    bad overlap "output packed with position" [dcl (tex 0) (dst output 0 "w")]
    bad duplicate "output semantic twice in one register" [xy;dcl (tex 0) (o "zw");whole]
    bad duplicate "output semantic in two registers" [xy;dcl (tex 0) (dst output 5 "zw");mov (o "xy") v0;mov (dst output 5 "zw") v0]
    bad duplicate "second position" [dcl 0u (full output 4);whole]
    bad "position output" "partial second position" [xy;dcl 0u (o "zw");whole]
    let undeclared = "undeclared output component"
    bad undeclared "undeclared output lane" [xy;dcl (tex 1) (o "z");whole]
    bad undeclared "undeclared output register" [xy;zw;whole;mov (dst output 5 "x") v0]
    bad "not readable" "read of an output" [xy;zw;whole;mov r0 (all output 4)]
    for missing,rest in ["x","yzw";"y","xzw";"z","xyw";"w","xyz"] do
        bad "unwritten" ("unwritten output lane " + missing) [xy;zw;mov (o rest) v0]
    let paths = "not written on all paths"
    bad paths "output lane written by one branch" [xy;zw;mov (o "xyz") v0;branch;mov (o "w") v0;endif]
    bad paths "output lane never written before flow" [xy;zw;mov (o "xyz") v0;branch;endif]
    bad paths "different semantics in each branch" [xy;zw;branch;mov (o "xy") v0;elseOp;mov (o "zw") v0;endif]
    bad "unwritten" "output lane written under a predicate" [xy;zw;mov (o "xyz") v0;set;when' p0s (mov (o "w") v0)]
    // Vertex inputs are not split.
    let vertexInputs first second =
        program vs30 [dcl 0u (full input 0);dcl 0u (full output 0);dcl (tex 0) (dst input 1 first);dcl (tex 1) (dst input second "zw");position]
    load (vertexInputs "xy" 2) |> ignore
    rejectFor "duplicate input register" "packed vertex input" (vertexInputs "xy" 1)

    // --- pixel inputs ---
    let a,b,c = Vector4(1f,2f,3f,4f),Vector4(5f,6f,7f,8f),Vector4(9f,10f,11f,12f)
    let psIn what expected inputs body =
        equal what expected (snd (runWith (program ps30 body) inputs)).Outputs[0]
    let v2 = all input 2
    let xy,zw = dcl (tex 0) (v "xy"),dcl (tex 1) (v "zw")
    for declarations in orders [xy;zw] do
        psIn "two inputs" (Vector4(1f,2f,7f,8f)) [0,a;1,b] (declarations @ [mov color v2])
        psIn "swizzle across inputs" (Vector4(8f,7f,2f,1f)) [0,a;1,b] (declarations @ [mov color (src input 2 "wzyx")])
    for declarations in orders [dcl (tex 7) (v "xz");dcl (col 1) (v "y");dcl (tex 3) (v "w")] do
        psIn "noncontiguous inputs" (Vector4(1f,6f,3f,12f)) [7,a;9,b;3,c] (declarations @ [mov color v2])
    psIn "input mask subset" (Vector4(8f,8f,1f,1f)) [0,a;1,b]
        [dcl (tex 1) (v "w");dcl (tex 0) (v "x");mov color (src input 2 "wwxx")]
    psIn "inputs read in a branch" (Vector4(1f,2f,7f,8f)) [0,a;1,b]
        [zw;xy;ifc 4 (src input 2 "xxxx") (src input 2 "wwww");mov r0 v2;elseOp;mov r0 (neg v2);endif;finish]

    let bad reason what body = rejectFor reason what (program ps30 body)
    let overlap,duplicate = "overlapping input declaration","duplicate input semantic"
    let use' = mov color (src input 2 "xxxx")
    bad overlap "input overlap" [xy;dcl (tex 1) (v "yz");use']
    bad overlap "same input mask" [xy;dcl (tex 1) (v "xy");use']
    bad overlap "input overlapping the second mask" [xy;dcl (tex 1) (v "z");dcl (tex 2) (v "zw");use']
    bad duplicate "input semantic twice in one register" [xy;dcl (tex 0) (v "zw");use']
    bad duplicate "input semantic in two registers" [xy;dcl (tex 0) (dst input 3 "zw");use']
    let undeclared = "undeclared or unwritten"
    bad undeclared "undeclared input lane" [xy;dcl (tex 1) (v "w");mov color v2]
    bad undeclared "undeclared input lane in a branch"
        [xy;dcl (tex 1) (v "w");mov r0 (src input 2 "xyww");ifc 1 (src input 2 "xxxx") (src input 2 "yyyy");mov r0 v2;endif;finish]
    // ps_2_0 has no semantics to pack.
    rejectFor "duplicate input register" "ps_2_0 split input"
        (program ps20 [dcl 0u (dst address 0 "xy");dcl 0u (dst address 0 "zw");mov color (all address 0)])

let testMalformed () =
    let good = program ps30 [dclV0;def 0 [1f;2f;3f;4f];add r0 v0 c0;finish]
    equal "baseline" (p+Vector4(1f,2f,3f,4f)) (pixel good p)
    for n in 0..good.Length-1 do reject (sprintf "truncated to %d" n) (Array.take n good)
    reject "trailing byte" (Array.append good [|0uy|])
    reject "trailing token" (Array.append good (toBytes [0u]))
    for version in [0u;0xfffe0101u;0xffff0104u;0xffff0201u;0xfffe0400u;0x43425844u] do
        reject (sprintf "version %08x" version) (program version [dclV0;mov color v0])

    let bad what body = reject what (ps (body @ [mov color v0]))
    pixel (ps [mov r0 v0;mov color v0]) p |> equal "rejection baseline" p
    for length in [0u;1u;3u;15u] do bad (sprintf "mov length %d" length) [[1u ||| (length <<< 24);r0;v0]]
    bad "extra operand" [op 1 [r0;v0;v0]]
    bad "missing operand" [op 2 [r0;v0]]
    bad "short def" [op 81 [full constant 0;0u;0u;0u]]
    bad "short dcl" [op 31 [0x80000005u]]
    bad "endif operand" [ifc 1 (src input 0 "xxxx") (src input 0 "yyyy");op 43 [v0]]
    bad "comment past the end" [[0x7ffffffeu]]

    // Parameter tokens and register files.
    bad "destination marker" [mov (r0 &&& 0x7fffffffu) v0]
    bad "source marker" [mov r0 (v0 &&& 0x7fffffffu)]
    bad "write input" [mov (full input 0) v0]
    bad "write constant" [mov (full constant 0) v0]
    bad "write sampler" [mov (full sampler 0) v0]
    bad "read color output" [mov color v0;mov r0 (all colorOut 0)]
    bad "read sampler" [dcl 0x10000000u (full sampler 0);mov r0 (all sampler 0)]
    bad "integer constant in ALU" [defi 0 1;mov r0 (all constInt 0)]
    bad "unknown file" [mov r0 (all 31u 0)]
    bad "r32" [mov (full temp 32) v0]
    bad "c224" [mov r0 (all constant 224)]
    bad "oC4" [mov (full colorOut 4) v0]
    bad "source modifier" [mov r0 (v0 ||| 0x0f000000u)]
    bad "def of temp" [op 81 [r0;0u;0u;0u;0u]]

    // Initialization and declarations.
    bad "unwritten temp" [mov r0 (all temp 1)]
    bad "self read" [add r0 r0s v0]
    bad "unwritten component" [mov (dst temp 1 "xyz") v0;mov r0 (all temp 1)]
    pixel (ps [mov (dst temp 1 "xyz") v0;mov color (src temp 1 "xyzz")]) p |> equal "only read components matter" (Vector4(1f,-2f,3f,3f))
    bad "duplicate dcl" [dclV0]
    bad "undeclared v1" [mov r0 (all input 1)]
    let texld = op 66 [r0;v0;all sampler 0]
    load (ps [dcl 0x10000000u (full sampler 0);texld;finish]) |> ignore
    reject "undeclared sampler" (ps [texld;finish])
    reject "undeclared vertex input" (program vs30 [dcl 0u (full output 0);mov (full output 0) v0])
    reject "undeclared vertex output" (program vs30 [dcl 0u (full input 0);mov (full output 0) v0])
    reject "vertex position unwritten" (vs [mov r0 v0])
    reject "color output in vertex shader" (vs [mov (full output 0) v0;mov color v0])

    // Instructions.
    for opcode in [67;97;127;0xfffd] do bad (sprintf "opcode %d" opcode) [op opcode [r0;v0]]
    bad "undefined label" [op 25 [all 18u 0]]
    bad "co-issue" [[0x42000001u;r0;v0]]
    bad "unwritten predicate" [[0x13000001u;r0;all 19u 0;v0]]

/// Damaged tokens must be an Error or a well-formed kernel, never an exception.
let testDamage () =
    let mutable count,accepted = 0,0
    for bytes in corpus.ToArray() |> Array.distinct do
        for at in 0..4..bytes.Length-4 do
            let old = read32 bytes at
            for value in [0u;0xffffu;0x7fffffffu;0xffffffffu] @ [for bit in 0..31 -> old ^^^ (1u <<< bit)] do
                let damaged = Array.copy bytes
                write32 damaged at value
                count <- count+1
                try
                    match decodeBytes damaged with
                    | Error _ -> ()
                    | Ok kernel ->
                        accepted <- accepted+1
                        Gpu.IrBinary.encode kernel |> Gpu.IrBinary.decode |> ok |> Shader.compile |> ignore
                with e -> failwithf "word %d = %08x of %s: %O" (at/4) value (Convert.ToHexString bytes) e
    printfn "D3D9 damage: %d mutations, %d still valid" count accepted

testAlu()
testFlow()
testPredicate()
testCalls()
testRelative()
testVertexTexture()
testPacked()
testMalformed()
testDamage()
printfn "D3D9 reader: ALU, control flow, predication, calls, relative constants, packed varyings and malformed streams passed"
let device = SoftwareDevice.create() |> ok
try D3D9Draw.run Gpu.D3D9Reader.decodeBytes device
finally device.Dispose()
printfn "D3D9 software draw passed"
