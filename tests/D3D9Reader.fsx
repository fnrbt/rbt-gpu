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
let roundTrip (kernel:Kernel) =
    let encoded = Gpu.IrBinary.encode kernel
    let kernel = Gpu.IrBinary.decode encoded |> ok
    equal "IR round trip" encoded (Gpu.IrBinary.encode kernel)
    kernel
let load bytes =
    corpus.Add bytes
    decodeBytes bytes |> ok |> roundTrip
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

/// Pixel-shader cube maps: plain texld only, with every declared cube sampled.
let testCube () =
    let flat,cube,volume = 0x90000000u,0x98000000u,0xa0000000u
    let dclS kind index = dcl kind (full sampler index)
    let s0,r1 = all sampler 0,full temp 1
    let texld target coord state = op 66 [target;coord;state]

    // Red and green identify the column and row; blue is constant over an image and identifies it.
    let image id =
        let data =
            [|for y in 0..3 do
                for x in 0..3 do
                    yield! [|10+60*x+8*id+y;20+50*y+3*id;30*(id+1);255-16*x-4*y-id|]|]
            |> Array.map byte
        { Width=4; Height=4; Format=Rbt.Gpu.Device.TextureFormat.RGBA8Unorm; Data=data }
    let faces = Array.init 6 image // +X,-X,+Y,-Y,+Z,-Z
    let flatImage = image 6
    let nearestClamp : Rbt.Gpu.Device.SamplerDescriptor =
        let clamp,nearest = Rbt.Gpu.Device.AddressMode.ClampToEdge,Rbt.Gpu.Device.FilterMode.Nearest
        { AddressModeU=clamp; AddressModeV=clamp; AddressModeW=clamp
          MagFilter=nearest; MinFilter=nearest; MipmapFilter=nearest; MaxAnisotropy=1f; Compare=Option.None }
    /// Run a quad of equal lanes, because texld takes implicit derivatives.
    let sampled bytes textures (value:Vector4) =
        let shader = Shader.compile (load bytes)
        let bindings = Bindings()
        textures |> List.iteri (fun i texture ->
            bindings[struct(0,8+i)] <- texture
            bindings[struct(0,136+i)] <- Filter nearestClamp)
        let lanes = Array.init 4 (fun _ -> Lane shader)
        for l in lanes do l.Inputs[0] <- value
        run shader bindings Unchecked.defaultof<Slice> lanes
        lanes[0].Outputs[0]

    // --- ps_2_0: dcl t0.xyz; dcl_cube s0; texld r0, t0, s0 ---
    let ps2 mask kind = program ps20 [dcl 0u (dst address 0 mask);dclS kind 0;texld r0 (all address 0) s0;finish]
    // The major axis is 2, so skipping the division would select other texels.
    for what,face,(x,y,z),(column,row) in
        ["+X",0,( 2f,  -1.5f, 0.5f),(1,3)
         "-X",1,(-2f,  -1.5f, 0.5f),(2,3)
         "+Y",2,(-1.5f, 2f,   0.5f),(0,2)
         "-Y",3,(-1.5f,-2f,   0.5f),(0,1)
         "+Z",4,( 0.5f, 1.5f, 2f),  (2,0)
         "-Z",5,( 0.5f, 1.5f,-2f),  (1,0)] do // same x and y as +Z
        sampled (ps2 "xyz" cube) [CubeMap faces] (Vector4(x,y,z,-7f))
        |> equal ("cube texel " + what) (faces[face].Read(column,row))
    // An exact axis lies between the four central texels, so only identify the face.
    for face,(x,y,z) in [0,(1f,0f,0f);1,(-1f,0f,0f);2,(0f,1f,0f);3,(0f,-1f,0f);4,(0f,0f,1f);5,(0f,0f,-1f)] do
        let texel = sampled (ps2 "xyz" cube) [CubeMap faces] (Vector4(x,y,z,-7f))
        equal (sprintf "cube axis, face %d" face) (faces[face].Read(0,0).Z) texel.Z

    // --- ps_3_0 ---
    // The 2D lookup uses (0.875,0.375); the cube lookup uses v0.zyx = (1,0.375,0.875), on +X.
    let combined =
        ps [dclS flat 0;dclS cube 1
            texld r0 v0 s0
            texld r1 (src input 0 "zyxw") (src sampler 1 "zyxw")
            add r0 r0s (all temp 1);finish]
    let a,b = flatImage.Read(3,1),faces[0].Read(0,1)
    sampled combined [Texture(flatImage,Option.None);CubeMap faces] (Vector4(0.875f,0.375f,1f,0.5f))
    |> equal "2D and swizzled cube" (a+Vector4(b.Z,b.Y,b.X,b.W))
    // One cube twice: v0 is on -Z and v0.zyx on -X. Keep red and green of each.
    let repeated =
        ps [dclS cube 0;texld r0 v0 s0;texld r1 (src input 0 "zyxw") s0
            mov (dst temp 0 "zw") (src temp 1 "xxxy");finish]
    let a,b = faces[5].Read(1,0),faces[1].Read(2,0)
    sampled repeated [CubeMap faces] (Vector4(0.5f,1.5f,-2f,1f))
    |> equal "repeated cube texld" (Vector4(a.X,a.Y,b.X,b.Y))

    // --- rejections; where a 2D sampler makes the same shader valid, check that too ---
    let onlyFlat what shader =
        load (shader flat) |> ignore
        reject what (shader cube)
    for what,instruction in
        ["texldp",compare 66 1 [r0;v0;s0]
         "texldb",compare 66 2 [r0;v0;s0]
         "texldd",op 93 [r0;v0;s0;v0;v0]
         "texldl",op 95 [r0;v0;s0]] do
        onlyFlat ("cube " + what) (fun kind -> ps [dclS kind 0;instruction;finish])
    onlyFlat "vertex cube" (fun kind -> vs [dclS kind 0;op 95 [r0;v0;s0];mov (full output 0) r0s])
    onlyFlat "cube coordinate without z" (ps2 "xy")

    let plain declarations = ps (declarations @ [texld r0 v0 s0;finish])
    load (plain [dclS cube 0]) |> ignore
    for what,declarations in
        ["volume",[dclS volume 0]
         "cube dcl with a usage",[dclS (cube ||| 5u) 0]
         "cube dcl with a usage index",[dclS (cube ||| 0x10000u) 0]
         "cube dcl without its marker",[op 31 [cube &&& 0x7fffffffu;full sampler 0]]
         "partial cube dcl mask",[dcl cube (dst sampler 0 "xyz")]
         "saturated cube dcl",[dcl cube (saturate (full sampler 0))]
         "duplicate cube",[dclS cube 0;dclS cube 0]
         "2D then cube",[dclS flat 0;dclS cube 0]
         "cube then 2D",[dclS cube 0;dclS flat 0]
         "unused cube beside a sampled cube",[dclS cube 0;dclS cube 1]
         "unused cube beside a sampled 2D texture",[dclS flat 0;dclS cube 1]] do
        reject what (plain declarations)
    reject "unused cube" (ps [dclS cube 0;mov color v0])

/// texldd and texldb, observed through point minification and linear magnification.
let testLod () =
    let dclS = dcl 0x10000000u (full sampler 0)
    let s0 = all sampler 0
    let texldd target uv dx dy = op 93 [target;uv;s0;dx;dy]
    let texldb target uv = compare 66 2 [target;uv;s0]
    let mag,min' = Vector4(0.25f,0.25f,0.25f,1f),Vector4(0f,0f,0f,1f)
    /// Run one lane, or a quad. The first column of the texture is black, the others white.
    let sampled width height bytes (inputs:Vector4 list) =
        let data =
            [|for _ in 1..height do for x in 0..width-1 do yield! (if x = 0 then [|0f;0f;0f;1f|] else [|1f;1f;1f;1f|])|]
            |> Array.collect BitConverter.GetBytes
        let image = { Width=width; Height=height; Format=Rbt.Gpu.Device.TextureFormat.RGBA32Float; Data=data }
        let clamp,nearest = Rbt.Gpu.Device.AddressMode.ClampToEdge,Rbt.Gpu.Device.FilterMode.Nearest
        let filter : Rbt.Gpu.Device.SamplerDescriptor =
            { AddressModeU=clamp; AddressModeV=clamp; AddressModeW=clamp
              MagFilter=Rbt.Gpu.Device.FilterMode.Linear; MinFilter=nearest; MipmapFilter=nearest; MaxAnisotropy=1f; Compare=Option.None }
        let bindings = Bindings()
        bindings[struct(0,8)] <- Texture(image,Option.None)
        bindings[struct(0,136)] <- Filter filter
        let shader = Shader.compile (load bytes)
        let lanes =
            [|for value in inputs do
                let l = Lane shader
                l.Inputs[0] <- value
                yield l|]
        run shader bindings Unchecked.defaultof<Slice> lanes
        [for l in lanes -> l.Outputs[0]]
    let rejectFor reason what bytes =
        match (try decodeBytes bytes with e -> failwithf "%s escaped decodeBytes: %O" what e) with
        | Error message when message.Contains(reason:string) -> ()
        | Error message -> failwithf "%s: expected '%s'; got '%s'" what reason message
        | Ok _ -> failwithf "%s: expected rejection" what

    // --- texldd; v0 is (du/dx, dv/dx, du/dy, dv/dy) on an 8x2 texture ---
    let uv8 = def 0 [0.09375f;0.5f;0f;0f]
    let supplied = ps [dclS;uv8;texldd r0 c0 v0 (src input 0 "zwzw");finish]
    for what,(a,b,c,d),expected in
        ["zero",(0f,0f,0f,0f),mag
         "underflow",(1e-30f,0f,0f,1e-30f),mag
         "one texel",(0.125f,0f,0f,0f),mag
         "du/dx uses width",(0.2f,0f,0f,0f),min'
         "dv/dx uses height",(0f,0.4f,0f,0f),mag
         "du/dy uses width",(0f,0f,0.2f,0f),min'
         "dv/dy uses height",(0f,0f,0f,0.4f),mag
         "tall dv/dx",(0f,0.6f,0f,0f),min'
         "tall dv/dy",(0f,0f,0f,0.6f),min'
         "negative",(-0.2f,0f,0f,0f),min'
         "length along x",(0.1f,0.4f,0f,0f),min'
         "length along y",(0f,0f,-0.1f,0.4f),min'
         "axes are not added",(0.1f,0f,0f,0.4f),mag] do
        equal ("texldd " + what) [expected] (sampled 8 2 supplied [Vector4(a,b,c,d)])

    // v0 = (v, u, 0, du) needs a different swizzle for each operand.
    let packed = Vector4(0.5f,0.09375f,0f,0.2f)
    let check what expected body = equal what [expected] (sampled 8 2 (ps ([dclS;def 0 [0f;0f;0f;0f]] @ body @ [finish])) [packed])
    let uv,du,dv = src input 0 "yxzz",src input 0 "wzzz",src input 0 "zwzz"
    check "swizzled du" min' [texldd r0 uv du c0]
    check "swizzled dv" mag [texldd r0 uv dv c0]
    check "modified gradient" min' [texldd r0 uv c0 (neg du)]
    check "aliased texldd" min' [mov r0 v0;texldd r0 (src temp 0 "yxzz") (src temp 0 "wzzz") (src temp 0 "zzzz")]
    check "masked texldd" (Vector4(0f,0.09375f,0f,0.2f)) [mov r0 v0;texldd (dst temp 0 "xz") uv du c0]
    check "texldd result swizzle" (Vector4(1f,0f,0f,0f)) [op 93 [r0;uv;src sampler 0 "wzyx";du;c0]]
    check "predicated texldd" (Vector4(0.5f,0f,0f,1f)) [mov r0 v0;setp 4 p0 v0 (src input 0 "xxxx");when' p0s (texldd r0 uv du c0)]
    check "only xy of a gradient" min' [mov (dst temp 1 "xy") du;texldd r0 uv (all temp 1) c0]

    // Neighbouring pixels take different branches: v0 = (u, v, z, 0).
    let gradients = [uv8;def 1 [0.2f;0f;0.5f;0f];defi 0 2]
    let big,zero = all constant 1,src constant 1 "yyyy"
    let small = ifc 4 (src input 0 "zzzz") (src constant 1 "zzzz")
    let divergent = [for z in [0f;1f;1f;0f] -> Vector4(0.09375f,0.5f,z,0f)]
    let target = 0xa0e41000u
    let call,label,ret = op 25 [target],op 30 [target],op 28 []
    let callnz = op 26 [target;p0at "xxxx"]
    let setLeft = setp 4 (dst 19u 0 "x") (src input 0 "zzzz") (src constant 1 "zzzz")
    let start = texldd r0 v0 zero zero
    for what,body in
        ["if/else",[small;texldd r0 v0 big zero;elseOp;texldd r0 v0 zero zero;endif;finish]
         "rep",[start;rep 0;small;texldd r0 v0 zero big;breakOp;endif;endrep;finish]
         "callnz",[start;setLeft;callnz;finish;ret;label;texldd r0 v0 big zero;ret]] do
        equal ("texldd in divergent " + what) [min';mag;mag;min'] (sampled 8 2 (ps (dclS::gradients @ body)) divergent)

    // --- texldb; v0 = (u, v, _, bias) ---
    let implicit = ps [dclS;texldb r0 v0;finish]
    /// A quad with the given (u,v) steps along x and y.
    let quad (u,v) (ux,vx) (uy,vy) bias =
        [for i in 0..3 ->
            let x,y = float32 (i &&& 1),float32 (i >>> 1)
            Vector4(u+ux*x+uy*y,v+vx*x+vy*y,0f,bias)]
    for what,step,bias,expected in
        ["bias -6",0.125f,-6f,mag
         "bias 6",0.125f,6f,min'
         "no bias",0.125f,0f,mag
         "below the threshold",0.125f,2.9f,mag
         "above the threshold",0.125f,3.1f,min'
         "minified without bias",4f,0f,min'
         "minified, bias -6",4f,-6f,mag
         "zero, bias 15",0f,15f,mag] do
        for axis,dx,dy in ["x",(0f,step),(0f,0f);"y",(0f,0f),(0f,step)] do
            equal (sprintf "texldb %s along %s" what axis) (List.replicate 4 expected)
                (sampled 2 1 implicit (quad (0.375f,0f) dx dy bias))
    // u stays in the right half of the black column, where only point filtering is black.
    let u,v = (0.05f,0f),(0f,0.2f) // 0.4 texel each
    let none = (0f,0f)
    for what,dx,dy,bias,minified in
        ["u uses width",u,none,1.5f,true
         "u uses width along y",none,u,1.5f,true
         "u below the threshold",u,none,1.2f,false
         "v uses height",v,none,1.2f,false
         "length of a gradient",(0.05f,0.2f),none,1f,true
         "axes are not added",u,v,1f,false] do
        let black = sampled 8 2 implicit (quad (0.065f,0.5f) dx dy bias) |> List.map (fun x -> x.X = 0f)
        equal ("texldb " + what) (List.replicate 4 minified) black

    let steep = quad (0.375f,0f) (0f,0.125f) none 6f
    let biased what expected body inputs = equal what expected (sampled 2 1 (ps (dclS::def 0 [0.5f;0.5f;0.5f;0.5f]::body)) inputs)
    let all4 = List.replicate 4 min'
    biased "swizzled texldb" all4 [texldb r0 (src input 0 "zyxx");finish] (steep |> List.map (fun x -> Vector4(6f,x.Y,x.X,-6f)))
    biased "aliased texldb" all4 [mov r0 v0;texldb r0 r0s;finish] steep
    biased "masked texldb" (steep |> List.map (fun x -> Vector4(x.X,x.Y,0f,1f))) [mov r0 v0;texldb (dst temp 0 "zw") v0;finish] steep
    biased "texldb in an unconditional call" all4 [call;finish;ret;label;texldb r0 v0;ret] steep
    // Lanes with a false predicate still take part in the derivatives of the others.
    let alternating = steep |> List.mapi (fun i x -> Vector4(x.X,x.Y,float32 (i &&& 1),x.W))
    biased "predicated texldb" [min';Vector4 0.5f;min';Vector4 0.5f]
        [mov r0 c0;setp 4 (dst 19u 0 "x") (src input 0 "zzzz") c0;when' (p0at "xxxx") (texldb r0 v0);finish] alternating

    // --- rejections ---
    let shader body = ps (dclS::gradients @ body @ [finish])
    for what,body in
        ["if",[small;texldb r0 v0;endif]
         "else",[small;elseOp;texldb r0 v0;endif]
         "rep",[rep 0;texldb r0 v0;endrep]
         "loop",[op 27 [all 15u 0;all constInt 0];texldb r0 v0;op 29 []]] do
        rejectFor "uniform control flow" ("texldb in " + what) (shader (start::body))
    let called body = ps (dclS::gradients @ [start;setLeft] @ body @ [finish;ret;label;texldb r0 v0;ret])
    load (called [call]) |> ignore
    rejectFor "uniform control flow" "texldb in callnz" (called [callnz])
    rejectFor "uniform control flow" "texldb in a call from if" (called [small;call;endif])

    let bad reason what instruction = rejectFor reason what (shader [mov (dst temp 1 "x") v0;mov (dst temp 2 "xyz") v0;mov (dst temp 3 "y") v0;instruction])
    let r1,r2,r3 = all temp 1,all temp 2,all temp 3
    for control in [1;2;3;4;0x80] do bad "controls" (sprintf "texldd control %x" control) (compare 93 control [r0;v0;s0;v0;v0])
    for control in [3;4;6;0x12;0x82] do bad "controls" (sprintf "texld control %x" control) (compare 66 control [r0;v0;s0])
    bad "controls" "texldl control 2" (compare 95 2 [r0;v0;s0])
    for name,instruction in ["texldd",texldd r0 v0 v0 v0;"texldb",texldb r0 v0] do
        for flags in [0x20000000u;0x40000000u;0x80000000u] do
            bad "instruction flags" (sprintf "%s flags %08x" name flags) ((List.head instruction ||| flags)::List.tail instruction)
        bad "truncated instruction operand" (name + " missing operand") ((List.head instruction - 0x01000000u)::List.take (List.length instruction-2) (List.tail instruction))
        bad "trailing instruction words" (name + " extra operand") ((List.head instruction + 0x01000000u)::List.tail instruction @ [v0])
    let unwritten = "undeclared or unwritten"
    for what,coordinate in ["y",r1;"x",r3] do
        bad unwritten ("texldd without coordinate " + what) (texldd r0 coordinate v0 v0)
        bad unwritten ("texldb without coordinate " + what) (texldb r0 coordinate)
        bad unwritten ("texldd without dx " + what) (texldd r0 v0 coordinate v0)
        bad unwritten ("texldd without dy " + what) (texldd r0 v0 v0 coordinate)
    bad unwritten "texldb without bias" (texldb r0 r2)
    bad "not readable" "sampler as gradient" (texldd r0 v0 s0 v0)
    for what,operand in ["undeclared",all sampler 1;"negated",neg s0;"temp",r2] do
        bad "expected declared sampler" ("texldd sampler: " + what) (op 93 [r0;v0;operand;v0;v0])
        bad "expected declared sampler" ("texldb sampler: " + what) (compare 66 2 [r0;v0;operand])

    let t0 = all address 0
    let sm2 instruction = program ps20 [dcl 0u (full address 0);dclS;instruction;finish]
    load (sm2 (op 66 [r0;t0;s0])) |> ignore
    rejectFor "controls" "ps_2_0 texldb" (sm2 (texldb r0 t0))
    rejectFor "opcode 93" "ps_2_0 texldd" (sm2 (texldd r0 t0 t0 t0))
    let vertexSample instruction = vs [dclS;instruction;mov (full output 0) r0s]
    rejectFor "opcode 66" "vs_3_0 texldb" (vertexSample (texldb r0 v0))
    rejectFor "opcode 93" "vs_3_0 texldd" (vertexSample (texldd r0 v0 v0 v0))

    let good = shader [texldb r0 v0;texldd (dst temp 0 "x") v0 v0 v0]
    load good |> ignore
    for n in 0..good.Length-1 do reject (sprintf "texldb and texldd, truncated to %d" n) (Array.take n good)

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

/// vs_2_0 oFog linked to ps_3_0 dcl_fog0 v2.x. The final colors were measured with Wine 9.
let testFog () =
    let col index = 10u ||| (uint32 (index:int) <<< 16)
    let attrOut,b0 = 5u,all 14u 0
    let fogTo mask = mov (dst rastOut 1 mask) (src constant 5 "xxxx")
    // Literal tokens from the measured shaders: mov oFog.x, c5.x and dcl_fog0 v2.x.
    let fogX = [0x02000001u;0xc0010001u;0xa0000005u]
    let fogDcl = [0x0200001fu;0x8000000bu;0x90010002u]
    let def5 = def 5 [0.75f;0.75f;0.75f;0.75f]
    let vs2 definitions body =
        program vs20
            ([dcl 0u (full input 0);dcl (col 0) (full input 1);dcl (col 1) (full input 2);dcl 5u (full input 3);def5]
             @ definitions @
             [mov (full rastOut 0) v0;mov (dst output 0 "xy") (all input 3)
              mov (full attrOut 0) (all input 1);mov (full attrOut 1) (all input 2)] @ body)
    let ps3 fog body =
        let r1,r1s,rgb = full temp 1,all temp 1,dst temp 1 "xyz"
        program ps30
            ([dcl (col 0) (full input 0);dcl (col 1) (full input 1)] @ fog @ [mov r1 v0] @ body @
             [op 3 [rgb;r1s;c0];op 4 [rgb;r1s;src input 2 "xxxx";c0];mov color r1s])
    let argb (x:uint32) =
        let channel shift = float32 ((x >>> shift) &&& 255u)/255f
        Vector4(channel 16,channel 8,channel 0,channel 24)
    // Vertex colors are Unorm8x4 attributes: multiply by the rounded reciprocal, as Raster.fs does.
    let vertexColor (x:uint32) =
        let channel shift = float32 ((x >>> shift) &&& 255u)
        Vector4(channel 16,channel 8,channel 0,channel 24)*unorm8Scale
    let quantized (x:Vector4) =
        let channel (value:float32) shift = uint32 (MathF.Round(255f*Math.Clamp(value,0f,1f))) <<< shift // ties to even
        channel x.W 24 ||| channel x.X 16 ||| channel x.Y 8 ||| channel x.Z 0
    let invoke bytes (c0:Vector4) (feed:InputDecl -> Vector4) =
        let kernel = load bytes
        let shader = Shader.compile kernel
        let data = [|for i in 0..3 -> c0[i]|] |> Array.collect BitConverter.GetBytes
        let bindings = Bindings()
        bindings[struct(0,153)] <- Storage { Bytes=data; Start=0; Size=data.Length }
        let l = Lane shader
        for d in kernel.Inputs do l.Inputs[d.Index] <- feed d
        run shader bindings Unchecked.defaultof<Slice> [|l|]
        kernel,l

    let position,uv = Vector4(0.25f,-0.5f,0.125f,1f),Vector4(0.375f,0.625f,0f,1f)
    let diffuse,specular = vertexColor 0xc04080e0u,vertexColor 0x4d123456u
    /// Check all outputs for v3 = uv. The result feeds each pixel input from the
    /// vertex output with the same slot, name and type.
    let vertexOutputs what (uv:Vector4) fog body =
        let attributes = [|position;diffuse;specular;uv|]
        let varyings = [0,"TEXCOORD0",uv;8,"COLOR0",diffuse;9,"COLOR1",specular]
        let fog = fog |> List.map (fun x -> 10,"FOG0",Vector4(x,0f,0f,1f))
        let kernel,l = invoke (vs2 [] body) Vector4.Zero (fun d -> attributes[d.Index])
        equal (what + ": position") position l.Position
        equal what [for slot,name,value in varyings @ fog -> slot,name,Vec(F32,4),value]
            [for o in kernel.Outputs -> o.Index,o.Name,o.Ty,l.Outputs[o.Index]]
        let link (d:InputDecl) =
            match kernel.Outputs |> List.tryFind (fun o -> (o.Index,o.Name,o.Ty) = (d.Index,d.Name,d.Ty)) with
            | Some o -> l.Outputs[o.Index]
            | None -> failwithf "unlinked pixel input %A" d
        link
    vertexOutputs "no oFog write" uv [] [] |> ignore
    let link = vertexOutputs "oFog.x" uv [0.75f] [fogX]
    // A full mask is still scalar: r0.yzw are never written, so must not be read.
    vertexOutputs "oFog from r0.x" uv [0.75f] [mov (dst temp 0 "x") (src constant 5 "xxxx");mov (full rastOut 1) r0s] |> ignore
    // The sum exceeds 1 in blue, so clamping it before the fog would show.
    for what,body,expected in ["fog",[],0xc05260b9u;"fog after specular",[add (dst temp 1 "xyz") (all temp 1) (all input 1)],0xc06087fau] do
        let kernel,l = invoke (ps3 [fogDcl] body) (argb 0x00880044u) link
        equal (what + ": input slots") [8;9;10] (kernel.Inputs |> List.map (fun d -> d.Index))
        equal what (sprintf "%08x" expected) (sprintf "%08x" (quantized l.Outputs[0]))

    // Wine 9 gradient over four pixels, with v3.x from -0.5 to 1.5: oFog is
    // clamped to 0 and 1 per vertex, before interpolation.
    for mask,token in ["x",0xc0010001u;"xyzw",0xc00f0001u] do
        let what = "oFog." + mask + " gradient"
        let write = [0x02000001u;token;0x90000003u] // mov oFog.mask, v3.x
        let endpoint x fog = vertexOutputs (sprintf "%s: v3.x = %g" what x) (Vector4(x,0.625f,0f,1f)) [fog] [write]
        let first,last = endpoint -0.5f 0f,endpoint 1.5f 1f
        for t,reference in [0.125f,0xc07f1058u;0.375f,0xc06d307fu;0.625f,0xc05b50a6u;0.875f,0xc04970cdu] do
            let _,l = invoke (ps3 [fogDcl] []) (argb 0x00880044u) (fun d -> Vector4.Lerp(first d,last d,t))
            // Blue is halfway between two codes in all four pixels, so its rounding
            // depends on the exact vertex color normalization.
            equal (sprintf "%s at %g" what t) (sprintf "%08x" reference) (sprintf "%08x" (quantized l.Outputs[0]))

    // --- fog appended to ps_2_0, with its color in c32.rgb ---
    let ps2 body = program ps20 (dcl 0u (full input 0)::body)
    // The application's shader: color0 * c3.
    let measured =
        toBytes [0xffff0200u;0x0200001fu;0x80000000u;0x900f0000u;0x03000005u;0x800f0000u;0x90e40000u;0xa0e40003u
                 0x02000001u;0x800f0800u;0x80e40000u;0x0000ffffu]
    /// Compile once; each call then updates some constants in place and runs with the given
    /// color0. Everything else, including c32.w, stays NaN. Other inputs come from the vertex shader.
    let fogged what source slots bytes =
        let kernel = decodeWithFog source bytes |> ok |> roundTrip
        equal (what + ": input slots") slots (kernel.Inputs |> List.map (fun d -> d.Index) |> List.sort)
        equal (what + ": constants") [0,153] [for u in kernel.Uniforms -> u.Set,u.Binding]
        equal (what + ": outputs") [0] [for o in kernel.Outputs -> o.Index]
        let shader = Shader.compile kernel
        let data = Array.replicate (33*4) nanf |> Array.collect BitConverter.GetBytes
        let bindings = Bindings()
        bindings[struct(0,153)] <- Storage { Bytes=data; Start=0; Size=data.Length }
        fun (constants:(int*Vector4) list) (color0:Vector4) (expected:uint32) ->
            for index,x in constants do
                for i in 0..(if index = 32 then 2 else 3) do write32 data (16*index+4*i) (bits (x[i]))
            let l = Lane shader
            for d in kernel.Inputs do l.Inputs[d.Index] <- if d.Index = 8 then color0 else link d
            run shader bindings Unchecked.defaultof<Slice> [|l|]
            equal what (sprintf "%08x" expected) (sprintf "%08x" (quantized l.Outputs[0]))
            l.Depth
    let purple,orange = argb 0x00880044u,argb 0x00ff8020u
    // The first Zero and VertexFog colors were measured with Wine 9. The factors are 0,
    // 0x4d/255 (COLOR1.w) and 0.75 (FOG0.x); alpha is only ever scaled by c3.
    for source,slots,expected in
        [PixelFog.Zero,[8],[0xc0880044u;0x60880044u;0x60ff8020u;0x80ff8020u]
         PixelFog.SpecularAlpha,[8;9],[0xc0722773u;0x60721340u;0x60c56d27u;0x80ffa663u]
         PixelFog.VertexFog,[8;10],[0xc05260b9u;0x6052303bu;0x60705032u;0x80ffdfc7u]] do
        let draw = fogged (sprintf "ps_2_0 %A" source) source slots measured
        let steps =
            [[3,Vector4.One;32,purple],diffuse;[3,Vector4(1f,0.5f,0.25f,0.5f)],diffuse
             [32,orange],diffuse;[3,Vector4.One],vertexColor 0x80ffffffu]
        for (constants,color0),reference in List.zip steps expected do draw constants color0 reference |> ignore
    // Fog reads COLOR1.w through the same varying, whether or not the shader declares it.
    let specularRgb mask = ps2 [dcl 0u (dst input 1 mask);mov r0 v0;mov (dst temp 0 "xyz") (all input 1);finish]
    for mask in ["xyz";"xyzw"] do
        fogged ("ps_2_0 v1." + mask) PixelFog.SpecularAlpha [8;9] (specularRgb mask) [32,purple] diffuse 0xc0641049u |> ignore
    // c31 is still the shader's own, and depth is not fogged.
    let depthOut = mov (dst 9u 0 "x") (src input 0 "xxxx")
    fogged "ps_2_0 c31 and oDepth" PixelFog.VertexFog [8;10] (ps2 [mov r0 (all constant 31);depthOut;finish])
        [31,argb 0xc04080e0u;32,purple] diffuse 0xc05260b9u
    |> equal "ps_2_0 oDepth" diffuse.X

    // Two targets: oC0 = v0*c3 is fogged in rgb only, while oC1 = c31 passes through.
    // Every value is dyadic, so the raw float results are exact, and none is clamped.
    let mrt = [op 5 [r0;v0;all constant 3];finish;mov (full colorOut 1) (all constant 31)]
    for source,slots,fogged0 in
        [PixelFog.Zero,[8],[Vector4(0.5f,0f,0.25f,0.25f);Vector4(0.5f,0f,0.25f,0.375f)]
         PixelFog.SpecularAlpha,[8;9],[Vector4(-0.25f,0.75f,0.8125f,0.25f);Vector4(1f,1.5f,2.6875f,0.375f)]
         PixelFog.VertexFog,[8;10],[Vector4(-1.75f,2.25f,1.9375f,0.25f);Vector4(2f,4.5f,7.5625f,0.375f)]] do
        for depth in [[];[mov (dst 9u 0 "x") (src input 0 "wwww")]] do
            let what = sprintf "ps_2_0 MRT %A%s" source (if depth.IsEmpty then "" else " and oDepth")
            let kernel = decodeWithFog source (ps2 (mrt @ depth)) |> ok |> roundTrip
            equal (what + ": input slots") slots (kernel.Inputs |> List.map (fun d -> d.Index) |> List.sort)
            equal (what + ": outputs") [0;1] [for o in kernel.Outputs -> o.Index]
            let shader = Shader.compile kernel
            // Unused constants and c32.w stay NaN.
            let data = Array.replicate (33*4) nanf |> Array.collect BitConverter.GetBytes
            let write index (values:float32 list) = values |> List.iteri (fun i x -> write32 data (16*index+4*i) (bits x))
            write 3 [-5f;3f;10f;0.5f]
            write 32 [0.5f;0f;0.25f]
            let bindings = Bindings()
            bindings[struct(0,153)] <- Storage { Bytes=data; Start=0; Size=data.Length }
            // Before fog, oC0 is (-2.5,3,2.5,0.25), then (2.5,6,10,0.375).
            let draws =
                [Vector4(0.5f,1f,0.25f,0.5f),[-3f;0.125f;6f;-2f]
                 Vector4(-0.5f,2f,1f,0.75f),[7f;-0.5f;-4f;3f]]
            for (color0,c31),expected in List.zip draws fogged0 do
                write 31 c31
                let l = Lane shader
                for d in kernel.Inputs do
                    l.Inputs[d.Index] <-
                        match d.Index with
                        | 8 -> color0
                        | 9 -> Vector4(9f,9f,9f,0.25f)
                        | _ -> Vector4(0.75f,9f,9f,9f)
                run shader bindings Unchecked.defaultof<Slice> [|l|]
                equal (what + ": oC0") expected l.Outputs[0]
                equal (what + ": oC1") (Vector4(c31[0],c31[1],c31[2],c31[3])) l.Outputs[1]
                if not depth.IsEmpty then equal (what + ": depth") color0.W l.Depth

    let rejectFog what bytes =
        for source in [PixelFog.Zero;PixelFog.SpecularAlpha;PixelFog.VertexFog;PixelFog.Linear;PixelFog.Exp;PixelFog.Exp2] do
            match (try decodeWithFog source bytes with e -> failwithf "%s escaped decodeWithFog: %O" what e) with
            | Error _ -> ()
            | Ok k -> failwithf "%s, %A: expected rejection; got %s" what source (Print.kernel k)
    // Valid shaders which only fog rules out.
    for what,bytes in
        ["fog without oC0",ps2 [depthOut];"fog on oC1",ps2 [mov (full colorOut 1) v0]
         "fog on oC0 and oC2",ps2 [mov color v0;mov (full colorOut 2) v0]
         "fog on oC0, oC1 and oC2",ps2 [mov color v0;mov (full colorOut 1) v0;mov (full colorOut 2) v0]
         "fog in ps_3_0",ps [mov color v0];"fog in vs_2_0",vs2 [] [fogX];"fog in vs_3_0",vs [mov (full output 0) v0]] do
        load bytes |> ignore
        rejectFog what bytes
    // Appending fog must not make anything else valid.
    for what,body in
        ["v1.w outside its declaration",[dcl 0u (dst input 1 "xyz");mov color (all input 1)]
         "undeclared v1",[mov color (all input 1)]
         "c32 as a source",[mov color (all constant 32)]
         "def c32",[def 32 [1f;1f;1f;1f];mov color v0]
         "c33 as a source",[mov color (all constant 33)]
         "def c33",[def 33 [1f;1f;1f;1f];mov color v0]
         "oC0.w only",[mov (dst colorOut 0 "w") v0];"oC0.xyw",[mov (dst colorOut 0 "xyw") v0]
         "oC1.xyz beside oC0",[mov color v0;mov (dst colorOut 1 "xyz") v0]
         "unwritten RGB",[mov (dst temp 0 "w") v0;finish]] do
        reject what (ps2 body)
        rejectFog what (ps2 body)
    for n in 0..measured.Length-1 do rejectFog (sprintf "fog, truncated to %d" n) (Array.take n measured)
    rejectFog "fog, trailing token" (Array.append measured (toBytes [0u]))

    // --- rejections ---
    for mask in ["y";"w";"xy";"yz"] do reject ("oFog." + mask) (vs2 [] [fogTo mask])
    reject "oFog.x, then oFog.y" (vs2 [] [fogX;fogTo "y"])
    reject "oPts" (vs2 [] [mov (dst rastOut 2 "x") (src constant 5 "xxxx")])
    reject "read of oFog" (vs2 [] [fogX;mov r0 (src rastOut 1 "xxxx")])
    let branch body = vs2 [op 47 [full 14u 0;1u]] (ifp b0::body @ [endif])
    load (branch [fogX;elseOp;fogX]) |> ignore
    reject "oFog written by one branch" (branch [fogX])
    reject "oFog in vs_3_0" (vs [def5;mov (full output 0) v0;fogX])
    reject "FOG output in vs_3_0" (vs [dcl 11u (dst output 4 "x");mov (full output 0) v0;mov (dst output 4 "x") v0])
    reject "oFog in ps_3_0" (ps [def5;fogX;mov color v0])
    reject "oFog in ps_2_0" (program ps20 [dcl 0u (full address 0);def5;fogX;mov color (all address 0)])
    reject "FOG1" (ps3 [dcl (11u ||| 0x10000u) (dst input 2 "x")] [])
    reject "FOG0 twice" (ps3 [fogDcl;dcl 11u (dst input 3 "x")] [])
    for mask in ["y";"xy";"xyzw"] do reject ("dcl_fog0 v2." + mask) (ps3 [dcl 11u (dst input 2 mask)] [])
    let readFog swizzle = program ps30 [fogDcl;mov color (src input 2 swizzle)]
    load (readFog "xxxx") |> ignore
    reject "undeclared fog lane" (readFog "xxxy")

module FogTarget =
    open Rbt.Gpu.Device

    /// Compile one pipeline drawing a full-screen quad to 4x1 pixels, whose centers are at
    /// s = 0.125, 0.375, 0.625 and 0.875. v1 is the Unorm8x4 color 0xc04080e0. Only pixels of
    /// depth 0.875 are drawn; others stay white. Each call sets the clip-space (z,w) of the
    /// left and right edges and the pixel constants, and returns the ARGB pixels.
    let create (dev:IGpuDevice) (vertexKernel:Kernel) (pixelKernel:Kernel) =
        let texture format usage =
            let t = dev.CreateTexture { Label="fog"; Width=4u; Height=1u; DepthOrArrayLayers=1u; MipLevelCount=1u
                                        Dimension=TextureDimension.D2; Format=format; Usage=usage }
            t,dev.CreateTextureView(t,{ Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
        let buffer usage (size:int) = dev.CreateBuffer { Label="fog"; Size=uint64 size; Usage=usage ||| BufferUsage.CopyDst }
        let target,targetView = texture RGBA8Unorm (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc)
        let _,depthView = texture Depth32Float TextureUsage.RenderAttachment
        let constants,vertices,readback = buffer BufferUsage.Uniform (34*16),buffer BufferUsage.Vertex (6*20),buffer BufferUsage.CopyDst 16
        let layout = dev.CreateBindGroupLayout { Label="fog"; Entries=[|{ Binding=153u; Type=UniformBuffer; Visibility=ShaderStage.Fragment }|] }
        let group =
            dev.CreateBindGroup { Label="fog"; Layout=layout
                                  Entries=[|{ Binding=153u; Resource=BufferBinding(constants,0UL,uint64 (34*16)) }|] }
        let compiled kernel = dev.CreateShaderModule { Label="fog"; Source=IrKernel kernel } |> ok
        let pipeline =
            dev.CreateRenderPipeline {
                Label="fog"; VertexShader=compiled vertexKernel; FragmentShader=Some(compiled pixelKernel)
                VertexEntryPoint="main"; FragmentEntryPoint="main"; BindGroupLayouts=[|layout|]
                VertexBuffers=[|{ ArrayStride=20UL; StepMode=VertexStepMode.Vertex
                                  Attributes=[|{ ShaderLocation=0u; Format=VertexFormat.Float32x4; Offset=0UL }
                                               { ShaderLocation=1u; Format=VertexFormat.Unorm8x4; Offset=16UL }|] }|]
                Targets=[|{ Format=RGBA8Unorm; WriteMask=ColorWriteMask.All; Blend=Option.None }|]
                Primitive={ Topology=TriangleList; FrontFace=FrontFace.CCW; CullMode=CullMode.None }
                DepthStencil=Some { Format=Depth32Float; DepthWriteEnabled=false; DepthCompare=CompareFunction.Equal } } |> ok
        fun (left:float32*float32) (right:float32*float32) (rows:(int*float32 list) list) ->
            // Everything the shader has no business reading is NaN.
            let data = Array.replicate (34*4) nanf |> Array.collect BitConverter.GetBytes
            for index,values in rows do values |> List.iteri (fun i x -> write32 data (16*index+4*i) (bits x))
            dev.WriteBuffer(constants,0UL,data)
            let corner (x:float32,y:float32) =
                let z,w = if x < 0f then left else right
                let position = [|x*w;y*w;z;w|] |> Array.collect BitConverter.GetBytes
                Array.append position [|0x40uy;0x80uy;0xe0uy;0xc0uy|]
            dev.WriteBuffer(vertices,0UL,[|-1f,-1f;1f,-1f;1f,1f;-1f,-1f;1f,1f;-1f,1f|] |> Array.collect corner)
            let encoder = dev.CreateCommandEncoder()
            let pass =
                encoder.BeginRenderPass {
                    Label="fog"
                    ColorAttachments=[|{ View=targetView; LoadOp=LoadOp.Clear; StoreOp=StoreOp.Store; ClearValue={ R=1f; G=1f; B=1f; A=1f } }|]
                    DepthStencilAttachment=
                        Some { View=depthView; DepthLoadOp=LoadOp.Clear; DepthStoreOp=StoreOp.Store; DepthClearValue=0.875f
                               StencilLoadOp=LoadOp.Load; StencilStoreOp=StoreOp.Discard; StencilClearValue=0u } }
            pass.SetPipeline pipeline
            pass.SetBindGroup(0u,group)
            pass.SetVertexBuffer(0u,vertices,0UL)
            pass.Draw(6u,1u,0u,0u)
            pass.End()
            encoder.CopyTextureToBuffer(target,0u,0u,4u,1u,readback,0UL,16u)
            if not (dev.WaitFence(dev.Submit [|encoder.Finish()|],1000000000UL)) then failwith "fog: fence timeout"
            let pixels = Array.zeroCreate<byte> 16
            dev.ReadBuffer(readback,0UL,pixels)
            [for i in 0..4..12 -> sprintf "%02x%02x%02x%02x" pixels[i+3] pixels[i] pixels[i+1] pixels[i+2]]

/// Table fog: FOGDEPTH.x (slot 11) from decodeFogVertex, consumed by the ps_2_0 fog epilogue.
let testTableFog () =
    let o11 mask = dst output 11 mask
    let fogDcl = [0x0200001fu;0x8000000bu;0xe001000bu] // dcl_fog0 o11.x
    equal "dcl_fog0 o11.x token" fogDcl (dcl 11u (o11 "x"))
    let position2,position3 = full rastOut 0,full output 0
    let z,w = src input 0 "zzzz",src input 0 "wwww"

    // --- vertex shaders ---
    let decodeVertex bytes = decodeFogVertex bytes |> ok |> roundTrip
    let check what bytes (v0:Vector4) (position:Vector4) (expected:(int*float32) list) =
        let kernel = decodeVertex bytes
        let shader = Shader.compile kernel
        let l = Lane shader
        l.Inputs[0] <- v0
        run shader (Bindings()) Unchecked.defaultof<Slice> [|l|]
        equal (what + ": position") position l.Position
        equal what [for slot,x in expected -> slot,Vec(F32,4),Vector4(x,0f,0f,1f)]
            [for o in kernel.Outputs |> List.sortBy (fun o -> o.Index) -> o.Index,o.Ty,l.Outputs[o.Index]]
    let vs2 body = program vs20 (dcl 0u (full input 0)::body)
    let vs3 declarations body = vs (declarations @ [mov position3 v0] @ body)
    let writeFog = mov (o11 "x") w
    let plain2,good3 = vs2 [mov position2 v0],vs3 [fogDcl] [writeFog]
    equal "no FOGDEPTH by default" [] (load plain2).Outputs
    for x in [-3f;0.125f;7.5f] do
        // vs_2_0 takes raw clip z, here with w = 2; vs_3_0 takes o11.x, here from v0.w.
        let a,b = Vector4(0.25f,-0.5f,x,2f),Vector4(0.25f,-0.5f,0.125f,x)
        check (sprintf "vs_2_0 depth %g" x) plain2 a a [11,x]
        check (sprintf "vs_3_0 depth %g" x) good3 b b [11,x]
        check (sprintf "vs_2_0 depth %g beside oFog" x) (vs2 [mov position2 v0;mov (dst rastOut 1 "x") w]) a a [10,1f;11,x]
    let v = Vector4(0.25f,-0.5f,0.125f,2f)
    check "vs_2_0 final oPos.z" (vs2 [mov position2 v0;mov (dst rastOut 0 "z") w]) v (Vector4(0.25f,-0.5f,2f,2f)) [11,2f]

    let rejectVertex what bytes =
        match (try decodeFogVertex bytes with e -> failwithf "%s escaped decodeFogVertex: %O" what e) with
        | Error _ -> ()
        | Ok k -> failwithf "%s: expected rejection; got %s" what (Print.kernel k)
    reject "table fog output in ordinary vs_3_0" good3
    let x,y = src input 0 "xxxx",src input 0 "yyyy"
    let texcoord = dcl 5u (o11 "yz")
    for what,declarations,body in
        ["no fog output",[],[]
         "undeclared fog output",[],[writeFog]
         "TEXCOORD0 in o11",[dcl 5u (o11 "x")],[writeFog]
         "unwritten fog",[fogDcl],[]
         "fog written by one branch",[fogDcl],[ifc 1 x y;writeFog;endif]
         "fog written under a predicate",[fogDcl],[setp 1 p0 v0 (neg v0);when' p0s writeFog]
         "write of o11.y",[fogDcl],[writeFog;mov (o11 "y") v0]
         "write of o11.xy",[fogDcl],[mov (o11 "xy") v0]
         "write of o11.xyzw",[fogDcl],[mov (o11 "xyzw") v0]
         "FOG1",[dcl 0x1000bu (o11 "x")],[writeFog]
         "FOG1 beside FOG0",[fogDcl;dcl 0x1000bu (dst output 10 "x")],[writeFog;mov (dst output 10 "x") w]
         "FOG0 twice in o11",[fogDcl;fogDcl],[writeFog]
         "FOG0 in two registers",[fogDcl;dcl 11u (dst output 10 "x")],[writeFog;mov (dst output 10 "x") w]
         "fog packed before TEXCOORD0",[fogDcl;texcoord],[writeFog;mov (o11 "yz") v0]
         "fog packed after TEXCOORD0",[texcoord;fogDcl],[writeFog;mov (o11 "yz") v0]] do
        rejectVertex what (vs3 declarations body)
    for mask in ["y";"w";"xy";"xyzw"] do
        rejectVertex ("dcl_fog0 o11." + mask) (vs3 [dcl 11u (o11 mask)] [mov (o11 mask) v0])
    for index in [1;10] do
        rejectVertex (sprintf "dcl_fog0 o%d.x" index) (vs3 [dcl 11u (dst output index "x")] [mov (dst output index "x") w])
    let pixel2 = program ps20 [dcl 0u (full input 0);mov color v0;mov (dst 9u 0 "x") (src constant 31 "xxxx")]
    for what,bytes in ["ps_2_0",pixel2;"ps_3_0",ps [mov color v0]] do
        load bytes |> ignore
        rejectVertex (what + " as a fog vertex shader") bytes
    rejectVertex "dcl_fog0 o11.x in ps_3_0" (ps [fogDcl;mov color v0])
    rejectVertex "dcl_fog0 o11.x in vs_2_0" (vs2 [fogDcl;mov position2 v0])
    for good in [plain2;good3] do
        for n in 0..good.Length-1 do rejectVertex (sprintf "fog vertex, truncated to %d" n) (Array.take n good)

    // --- draws; oDepth is c31.x = 0.875, whatever the fog depth ---
    let colorIn = dcl 10u (full input 1)
    let vertex2 = decodeVertex (vs2 [colorIn;mov position2 v0;mov (full 5u 0) (all input 1)])
    let vertex3 =
        decodeVertex (vs3 [colorIn;dcl 10u (full output 1);fogDcl] [mov (full output 1) (all input 1);mov (o11 "x") z])
    let device = SoftwareDevice.create() |> ok
    try
        // One pipeline per call; the returned function only updates buffers.
        let pipelineWith (fogColor:float32 list) source (vertexKernel:Kernel) =
            let kernel = decodeWithFog source pixel2 |> ok |> roundTrip
            equal (sprintf "%A: input slots" source) [8;11] (kernel.Inputs |> List.map (fun d -> d.Index) |> List.sort)
            equal (sprintf "%A: constants" source) [0,153] [for u in kernel.Uniforms -> u.Set,u.Binding]
            for d in kernel.Inputs do
                equal (sprintf "%A: %s is linked" source d.Name) true
                    (vertexKernel.Outputs |> List.exists (fun o -> (o.Index,o.Name,o.Ty) = (d.Index,d.Name,d.Ty)))
            let draw = FogTarget.create device vertexKernel kernel
            fun what left right parameters expected ->
                draw left right [31,[0.875f];32,fogColor;33,parameters]
                |> equal (sprintf "%A: %s" source what) expected
        let pipeline source vertexKernel = pipelineWith [136f/255f;0f;68f/255f] source vertexKernel
        let near,far = (0f,1f),(1f,1f) // (z,w), so that the fog depth is s
        // Measured with Wine 9, including equal endpoints 0, 0.25, 0.5 and 1, Exp densities 0
        // and -1, and Exp2 density -1. Exp2 density 0, which leaves the color alone, was not.
        let linear = ["c04080e0";"c05260b9";"c076206b";"c0880044"]
        for vertexKernel in [vertex2;vertex3] do
            let draw = pipeline PixelFog.Linear vertexKernel
            draw "0.25 to 0.75" near far [0.25f;0.75f] linear
            draw "0.75 to 0.25" near far [0.75f;0.25f] (List.rev linear)
            for x in [0f;0.25f;0.5f;1f] do
                draw (sprintf "equal endpoints %g" x) near far [x;x] (List.replicate 4 "c0880044")
            // The fog depth is s/(1-s/2), while FragCoord.z is still s.
            draw "perspective" near (2f,2f) [0f;1f] ["c04a6fcb";"c0614598";"c0810c52";"c0880044"]
        let diffuse = List.replicate 4 "c04080e0"
        for source,cases in
            [PixelFog.Exp,[1f,["c04871ce";"c05758af";"c0614598";"c06a3585"];0f,diffuse;-1f,diffuse]
             PixelFog.Exp2,[2f,["c04478d7";"c05f499d";"c0791b65";"c085064b"]
                            0f,diffuse;-1f,["c0417ede";"c0496fcc";"c05757ae";"c0673c8d"]]] do
            let draw = pipeline source vertex2
            for density,expected in cases do
                draw (sprintf "density %g" density) near far [nanf;nanf;density] expected

        // Unlit XYZ vertices: the fog depth is |eye z|, or with range fog the length of eye.xyz,
        // taken per vertex and then interpolated. Clip position is still v0. Measured with Wine 9.
        let eyeVertex offset range =
            let r0x,r0y = src temp 0 "xxxx",src temp 0 "yyyy"
            let distance =
                if range then
                    [op 8 [dst temp 0 "x";r0s;r0s];op 7 [dst temp 0 "y";r0x] // dp3, rsq
                     op 5 [o11 "x";r0x;r0y]]
                else [op 35 [o11 "x";src temp 0 "zzzz"]] // abs
            decodeVertex
                (vs3 [colorIn;dcl 10u (full output 1);fogDcl;def 0 [0.375f;0.5f;1f;7f];def 1 [0f;0f;offset;0f]]
                    ([mov (full output 1) (all input 1);op 5 [r0;v0;c0];add r0 r0s (all constant 1)] @ distance))
        for source,offset,range,parameters,expected in
            [PixelFog.Linear,0f,true,[0f;1f],["c0722771";"c07c155b";"c0860445";"c0880040"]
             PixelFog.Exp,0f,true,[nanf;nanf;1f],["c0644090";"c0693886";"c06d307d";"c0702a75"]
             PixelFog.Exp2,0f,true,[nanf;nanf;2f],["c07e1357";"c084084a";"c0860344";"c0870141"]
             // Eye z crosses zero, from -0.5 to 0.5: both edges are equally far away.
             PixelFog.Linear,-0.5f,false,[0f;1f],List.replicate 4 "c0644090"
             PixelFog.Linear,-0.5f,true,[0f;1f],List.replicate 4 "c07a1a60"] do
            let draw = pipelineWith [136f/255f;0f;64f/255f] source (eyeVertex offset range)
            draw (sprintf "eye z offset %g, range %b" offset range) near far parameters expected
    finally device.Dispose()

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
testCube()
testLod()
testPacked()
testFog()
testTableFog()
testMalformed()
testDamage()
printfn "D3D9 reader: ALU, control flow, predication, calls, relative constants, packed varyings, fog, table fog and malformed streams passed"
let device = SoftwareDevice.create() |> ok
try D3D9Draw.run Gpu.D3D9Reader.decodeBytes device
finally device.Dispose()
printfn "D3D9 software draw passed"
