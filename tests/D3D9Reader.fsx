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
let r0,r0s,v0,c0 = full temp 0,all temp 0,all input 0,all constant 0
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
    let comparisons : (int*(float32 -> float32 -> bool)) list = [1,(>);2,(=);3,(>=);4,(<);5,(<>);6,(<=)]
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
testRelative()
testVertexTexture()
testMalformed()
testDamage()
printfn "D3D9 reader: ALU, control flow, relative constants and malformed streams passed"
let device = SoftwareDevice.create() |> ok
try D3D9Draw.run Gpu.D3D9Reader.decodeBytes device
finally device.Dispose()
printfn "D3D9 software draw passed"
