// dotnet fsi tests/DxbcGraphics.fsx
// Texture2D.Load, derivatives, SV_IsFrontFace, SV_Depth and relative constant rows.
// Token streams follow FXC's encodings, but except for DxbcFixtures they are assembled here.
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/DxbcFormat.fs" "../src/Frontends/DxbcAlu.fs" "../src/Frontends/DxbcReader.fs" "DxbcFixtures.fsx"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "../src/Intel/IntelCompat.fs" "../src/Intel/Gen12Types.fs" "../src/Intel/Gen12Tables.fs" "../src/Intel/Gen12Decode.fs"
#load "../src/Intel/Gen9Encode.fs" "../src/Intel/Gen12Print.fs" "../src/Intel/Gen12Encode.fs" "../src/Intel/Gen12Swsb.fs"
#load "../src/Intel/Gen12Math.fs" "../src/Intel/Gen12Emu.fs" "../src/Intel/LegacyEu.fs"
#load "../src/Intel/Gen12Payload.fs" "../src/Intel/Gen12Package.fs" "../src/Backends/IntelBackend.fs"
#load "../src/Backends/AmdGcn3.fs" "../src/Backends/AmdEmu.fs" "../src/Backends/AmdBackend.fs" "../src/Backends/Rdna.fs" "../src/Backends/Nvidia.fs"
#load "../src/Backends/ComputeRaster.fs" "../src/Backends/ShaderRaster.fs" "../src/Backends/HardwareRender.fs" "../src/Backends/HardwareDevices.fs"
#load "../src/Backends/SpirV.fs"

open System
open System.Numerics
open Gpu.Ir
open Gpu.DxbcReader
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

let ok = function Ok x -> x | Error e -> failwith e
let equal what expected actual = if actual <> expected then failwithf "%s: expected %A; got %A" what expected actual

// --- container assembly -------------------------------------------------------

// name, index, system value, component type (1=uint 2=int 3=float), register, mask, usage
type Element = string * int * int * int * int * int * int
let signature (elements:Element list) =
    let names = ResizeArray<byte>()
    let table = 8+24*elements.Length
    let words =
        [ uint32 elements.Length; 8u
          for name,index,system,kind,register,mask,usage in elements do
              uint32 (table+names.Count); uint32 index; uint32 system; uint32 kind; uint32 register; uint32 (mask ||| (usage <<< 8))
              names.AddRange(Text.Encoding.ASCII.GetBytes name)
              names.Add 0uy ]
    while names.Count%4 <> 0 do names.Add 0xabuy
    Array.append (words |> List.toArray |> Array.collect BitConverter.GetBytes) (names.ToArray())
let container ins outs (code:uint32[]) =
    let chunk (tag:string) (body:byte[]) =Array.concat [Text.Encoding.ASCII.GetBytes tag;BitConverter.GetBytes body.Length;body]
    let chunks = [chunk "ISGN" (signature ins)
                  chunk "OSGN" (signature outs)
                  chunk (if code[0] &&& 0xffffu < 0x50u then "SHDR" else "SHEX") (code |> Array.collect BitConverter.GetBytes)]
    let offsets = chunks |> List.scan (fun p c -> p+Array.length c) 44
    let header = [0x43425844u;0u;0u;0u;0u;1u;uint32 (List.last offsets);3u] @ (List.take 3 offsets |> List.map uint32)
    Array.concat ((header |> List.toArray |> Array.collect BitConverter.GetBytes)::chunks)

let instruction extensions opcode operands =
    let words = List.concat (extensions::operands)
    (uint32 opcode ||| (uint32 (words.Length+1) <<< 24) ||| (if List.isEmpty extensions then 0u else 0x80000000u))::words
let op opcode operands = instruction [] opcode operands
let program version ins outs instructions =
    let code = List.concat (instructions @ [[0x0100003eu]]) |> List.toArray
    container ins outs (Array.append [|version;uint32 (code.Length+2)|] code)
let ps40,ps41,ps50,ps51,vs40,vs50,vs51 = 0x40u,0x41u,0x50u,0x51u,0x10040u,0x10050u,0x10051u

let swizzle text = text |> Seq.mapi (fun i c -> uint32 ("xyzw".IndexOf(c:char)) <<< (4+2*i)) |> Seq.fold (|||) 0u
let operand file mode index = [0x00100000u ||| (file <<< 12) ||| mode;uint32 index]
let dst file mask index = operand file (2u ||| (uint32 mask <<< 4)) index
let src file text index = operand file (6u ||| swizzle text) index
let one file lane index = operand file (10u ||| (uint32 lane <<< 4)) index
let temp,input,output,resource = 0u,1u,2u,7u
let scalar x = [0x4001u;x]
let vector a b c d = [0x4002u;a;b;c;d]
let depth = [0xc001u]
let row slot index = [0x00208e46u;slot;index]
let based slot nested = [0x04208e46u;slot] @ nested                // cb[r]
let offset slot index nested = [0x06208e46u;slot;index] @ nested   // cb[r+index]
let temps n = [0x02000068u;uint32 n]
let dclOut n = op 101 [dst output 15 n]
let dclConstants dynamic rows = op (if dynamic then 0x859 else 0x59) [row 0u rows]
let dclTexture = [0x04001858u;0x00107000u;0u;0x5555u]
let color : Element = "SV_Target",0,0,3,0,15,0
let position : Element = "SV_Position",0,1,3,0,15,0
let mov d s = op 54 [d;s]

// --- decode and execute -------------------------------------------------------

/// Decode, and continue only with what survives the canonical IR encoding.
let load bytes =
    let encoded = decodeBytes bytes |> ok |> Gpu.IrBinary.encode
    let kernel = Gpu.IrBinary.decode encoded |> ok
    equal "IR round trip" encoded (Gpu.IrBinary.encode kernel)
    Validate.kernel kernel |> ok
    kernel
/// Shaders accepted here must also be expressible by the SPIR-V emitter.
let internal compile bytes =
    let kernel = load bytes
    if (Gpu.SpirV.emit kernel |> ok).Length < 5 then failwith "empty SPIR-V module"
    Shader.compile kernel
let reject (reason:string) bytes =
    match decodeBytes bytes with
    | Error e when e.Contains reason -> ()
    | Error e -> failwithf "expected rejection '%s'; got '%s'" reason e
    | Ok k -> failwithf "expected rejection '%s'; got %s" reason (Print.kernel k)
let internal storage (words:uint32[]) =
    let bytes = words |> Array.collect BitConverter.GetBytes
    Storage { Bytes=bytes; Start=0; Size=bytes.Length }
let internal execute count shader bindings init =
    let p = compile shader
    let lanes = Array.init count (fun _ -> Lane p)
    lanes |> Array.iteri init
    run p bindings Unchecked.defaultof<Slice> lanes
    lanes
let internal single shader bindings init = (execute 1 shader bindings (fun _ l -> init l))[0]
let words (v:Vector4) = [for i in 0..3 -> bits v[i]]
/// Vector4 inputs hold raw register bits, also for integer semantics.
let raw a b c d = Vector4(word a,word b,word c,word d)

let corpus = ResizeArray<byte[]>()
let keep bytes = corpus.Add bytes; bytes

// --- Texture2D.Load -----------------------------------------------------------

let indexable = [0x800000c2u;0x00155543u]
let ld version extensions operands =
    program version [] [color] [dclConstants false 1u;dclTexture;dclOut 0;instruction extensions 45 operands]
let target,coords,texture = dst output 15 0,row 0u 0u,src resource "xyzw" 0
let testLoad () =
    // Asymmetric extents and values expose transposed axes or swizzles.
    let texel x y = Vector4(float32 x+1f,float32 y+10f,float32 (10*x+y)+100f,0.5f)
    let data = [|for y in 0..2 do for x in 0..1 do for i in 0..3 -> (texel x y)[i]|]
    let image = { Width=2; Height=3; Format=RGBA32Float; Data=(data |> Array.collect BitConverter.GetBytes) }
    let fetch shader (x:int,y:int,mip:int) =
        let bindings = Bindings()
        bindings[struct(0,resourceBinding 0)] <- Texture(image,Option.None)
        // z is not the mip level, and must be ignored.
        bindings[struct(0,constantBinding 0)] <- storage [|uint32 x;uint32 y;99u;uint32 mip|]
        (single shader bindings ignore).Outputs[0]
    let fxc = keep (ld ps50 indexable [target;coords;texture])
    equal "ld_indexable token" 0x8a00002du (instruction indexable 45 [target;coords;texture]).Head
    for shader in [fxc;keep (ld ps40 [] [target;coords;texture]);ld ps41 [] [target;coords;texture];ld ps50 [] [target;coords;texture]] do
        for y in 0..2 do for x in 0..1 do equal "ld" (texel x y) (fetch shader (x,y,0))
        for p in [2,0;0,3;-1,0;0,-1;Int32.MinValue,Int32.MaxValue;0x7fc00001,0] do
            equal "ld outside" Vector4.Zero (fetch shader (fst p,snd p,0))
    // Coordinate swizzle, result swizzle and partial mask are independent.
    let swizzled = ld ps50 indexable [target;[0x00208006u ||| swizzle "yxzw";0u;0u];src resource "wzyx" 0]
    equal "ld swizzle" (Vector4(0.5f,112f,12f,2f)) (fetch swizzled (2,1,0))
    let masked =
        program ps50 [] [color] [dclConstants false 1u;dclTexture;dclOut 0;mov target (vector (bits 7f) (bits 7f) (bits 7f) (bits 7f))
                                 instruction indexable 45 [dst output 5 0;coords;texture]]
    equal "ld mask" (Vector4(2f,7f,112f,7f)) (fetch masked (1,2,0))
    // ld_aoffimmi(-1,2,0), alone and followed by the resource annotation.
    let shift u v = 1u ||| ((uint32 u &&& 15u) <<< 9) ||| ((uint32 v &&& 15u) <<< 13)
    for shader in [ld ps40 [shift -1 2] [target;coords;texture];keep (ld ps50 ((0x80000000u ||| shift -1 2)::indexable) [target;coords;texture])] do
        equal "ld offset" (texel 0 2) (fetch shader (1,0,0))
        equal "ld offset into range" (texel 1 1) (fetch shader (2,-1,0))
        equal "ld offset outside" Vector4.Zero (fetch shader (0,0,0))
    equal "ld extreme offset" (texel 1 0) (fetch (ld ps40 [shift 7 -8] [target;coords;texture]) (-6,8,0))
    // Texture fetches need no derivatives, so vertex shaders have them too.
    let vertex = keep (program vs40 [] [position] [dclConstants false 1u;dclTexture;op 103 [dst output 15 0;[1u]];op 45 [target;coords;texture]])
    let bindings = Bindings()
    bindings[struct(0,resourceBinding 0)] <- Texture(image,Option.None)
    bindings[struct(0,constantBinding 0)] <- storage [|1u;2u;0u;0u|]
    equal "vertex ld" (texel 1 2) (single vertex bindings ignore).Position
    // The software provider has one level, and refuses other mips loudly.
    let refused = try fetch fxc (0,0,1) |> ignore; false with :? InvalidOperationException -> true
    equal "absent mip refused" true refused

    let bad reason extensions operands = reject reason (ld ps50 extensions operands)
    bad "load offset" [0x00020001u] [target;coords;texture]                    // w offset
    bad "load offset" [0x00000041u] [target;coords;texture]                    // reserved bits
    bad "instruction extension" [0x80000102u;0x00155543u] [target;coords;texture] // another dimension
    bad "instruction extension" [0x800000c2u;0x00111103u] [target;coords;texture] // integer result
    bad "resource extension" [0x000000c2u;0x00155543u] [target;coords;texture] // unterminated chain
    bad "resource extension" [0x80000201u;0x000000c2u;0x00155543u] [target;coords;texture]
    reject "resource extension" (ld ps40 indexable [target;coords;texture])    // SM5 annotation in SM4
    bad "declared Texture2D" [] [target;coords;src resource "xyzw" 1]
    bad "source swizzle" [] [target;coords;dst resource 15 0]
    bad "declared Texture2D" [] [target;coords;[0x80107e46u;0x41u;0u]]         // -t0
    bad "resource register" [] [target;coords;row 0u 0u]
    bad "write mask" [] [src output "xyzw" 0;coords;texture]
    bad "operand modifier" [] [target;[0x80208e46u;0x81u;0u;0u];texture]       // |coordinate|
    bad "trailing" [] [target;coords;texture;scalar 0u]
    reject "unsupported opcode 45" (program ps50 [] [color] [dclConstants false 1u;dclTexture;dclOut 0;op (45 ||| 0x2000) [target;coords;texture]])
    reject "unsupported opcode 46" (program ps50 [] [color] [dclConstants false 1u;dclTexture;dclOut 0;op 46 [target;coords;texture;scalar 0u]])
    for dimension in [2u;4u;5u;8u] do // 1D, multisampled, 3D, array
        reject "resource dimension" (program ps50 [] [color] [dclConstants false 1u;[0x04000058u ||| (dimension <<< 11);0x00107000u;0u;0x5555u];dclOut 0;op 45 [target;coords;texture]])
    reject "float Texture2D" (program ps50 [] [color] [dclConstants false 1u;[0x04001858u;0x00107000u;0u;0x4444u];dclOut 0;op 45 [target;coords;texture]])

// --- derivatives --------------------------------------------------------------

let uv : Element = "TEXCOORD",0,0,3,0,15,15
let dclUv = op (98 ||| 0x1000) [dst input 15 0]
let testDerivatives () =
    let quad version body = program version [uv] [color] ([dclUv;dclOut 0;temps 1] @ body)
    // Lanes are (0,0),(1,0),(0,1),(1,1). Neither coordinate is linear.
    let values = [|Vector4(1f,-2f,0f,0f);Vector4(4f,-5f,0f,0f);Vector4(10f,3f,0f,0f);Vector4(20f,3.5f,0f,0f)|]
    let start i (l:Lane) = l.Inputs[0] <- values[i]
    let gradients = [op 11 [dst output 3 0;src input "xyxx" 0];op 12 [dst output 12 0;src input "xxxy" 0]]
    for version in [ps40;ps41;ps50;ps51] do
        let lanes = execute 4 (keep (quad version gradients)) (Bindings()) start
        for i in 0..3 do
            let x,y = values[i|||1]-values[i&&&2],values[i|||2]-values[i&&&1]
            equal "gradient" (Vector4(x.X,x.Y,y.X,y.Y)) lanes[i].Outputs[0]
    // Source modifiers apply before the difference, saturation after it.
    let modified = quad ps40 [op (11 ||| 0x2000) [dst output 5 0;[0x80101006u ||| swizzle "xxyx";0x41u;0u]]
                              op 12 [dst output 10 0;[0x80101006u ||| swizzle "xyxx";0x81u;0u]]]
    let lanes = execute 4 modified (Bindings()) start
    equal "modified gradient" (Vector4(0f,1f,1f,9f)) lanes[0].Outputs[0]
    // The first pixel is discarded, but still supplies its neighbours' differences.
    let below limit = op 49 [dst temp 1 0;one input 0 0;scalar (bits limit)]
    let discard = [0x0304000du ||| 0u] @ one temp 0 0
    let killed = keep (quad ps40 ([below 2f;discard] @ gradients))
    let lanes = execute 4 killed (Bindings()) start
    equal "discarded" [|true;false;false;false|] (lanes |> Array.map (fun l -> l.Helper))
    equal "gradient beside discard" (Vector4(3f,-3f,16f,8.5f)) lanes[1].Outputs[0]
    // A discard inside a loop must survive a return that precedes it in the code.
    let count = op 30 [dst temp 2 0;one temp 1 0;scalar 1u]
    let loop = quad ps40 (gradients @ [mov (dst temp 2 0) (scalar 0u);[0x01000030u]
                                       op 32 [dst temp 4 0;one temp 1 0;scalar 1u];[0x0304003fu] @ one temp 2 0 // retc_nz
                                       below 2f;discard;count;[0x01000016u]])
    let lanes = execute 4 loop (Bindings()) start
    equal "discard then return" [|true;false;false;false|] (lanes |> Array.map (fun l -> l.Helper))

    for opcode in 122..125 do
        reject "coarse/fine" (quad ps50 [op opcode [target;src input "xyzw" 0]])
        reject "SM5 opcode" (quad ps40 [op opcode [target;src input "xyzw" 0]])
    reject "outside pixel shader" (program vs50 [] [position] [op 103 [dst output 15 0;[1u]];op 11 [target;vector 0u 0u 0u 0u]])
    reject "outside pixel shader" (program 0x50050u [] [] [temps 1;[0x0400009bu;1u;1u;1u];op 12 [dst temp 15 0;vector 0u 0u 0u 0u]])
    reject "trailing" (quad ps40 [op 11 [target;src input "xyzw" 0;scalar 0u]])
    reject "truncated" (quad ps40 [[0x0300000bu] @ target;src input "xyzw" 0])

// --- SV_IsFrontFace -----------------------------------------------------------

let face : Element = "SV_IsFrontFace",0,9,1,1,1,1
let dclFace = op (99 ||| 0x800) [dst input 1 1;[9u]]
let testFrontFace () =
    equal "dcl_input_ps_sgv constant" [0x04000863u;0x00101012u;1u;9u] dclFace
    let shader faces declaration = program ps50 [position;faces] [color] [declaration;dclOut 0;mov target (src input "xxxx" 1)]
    let run front = (single (keep (shader face dclFace)) (Bindings()) (fun l -> l.Front <- front)).Outputs[0] |> words
    equal "front" (List.replicate 4 0xffffffffu) (run true)
    equal "back" (List.replicate 4 0u) (run false)
    // An unused input keeps its signature entry, but has no declaration.
    let unused : Element = "SV_IsFrontFace",0,9,1,1,1,0
    equal "unused face" [] (load (program ps40 [position;unused] [color] [dclOut 0;mov target (scalar 0u)])).Inputs
    let bad reason faces declaration = reject reason (shader faces declaration)
    for mode in [0x1000;0x2000;0x1800] do bad "interpolation" face (op (99 ||| mode) [dst input 1 1;[9u]])
    for system in [0u;7u;10u] do bad "pixel system value" face (op (99 ||| 0x800) [dst input 1 1;[system]])
    bad "pixel system value" face (op (100 ||| 0x1000) [dst input 1 1;[9u]])
    bad "semantic mismatch" face (op (98 ||| 0x1000) [dst input 1 1])
    bad "mask mismatch" face (op (99 ||| 0x800) [dst input 3 1;[9u]])
    bad "stage mismatch" face (op 96 [dst input 1 1;[9u]])
    bad "system input" ("SV_IsFrontFace",0,9,3,1,1,1) dclFace
    bad "system input" ("SV_IsFrontFace",1,9,1,1,1,1) dclFace
    bad "system input" ("SV_PrimitiveID",0,9,1,1,1,1) dclFace
    bad "missing input" face []
    reject "system input" (program vs50 [face] [position] [op 96 [dst input 1 1;[9u]];op 103 [dst output 15 0;[1u]];mov target (src input "xxxx" 1)])

// --- SV_Depth -----------------------------------------------------------------

let depthOut : Element = "SV_Depth",0,0,3,-1,1,14
let dclDepth = [0x02000065u;0xc001u]
let testDepth () =
    let shader outs body = program ps50 [uv] outs ([dclUv;temps 1] @ body)
    let body = [dclOut 0;dclDepth;mov target (src input "yyyy" 0);mov depth (one input 0 0)]
    let run shader x =
        let l = single shader (Bindings()) (fun l -> l.Depth <- 0.125f; l.Inputs[0] <- Vector4(x,0.75f,0f,0f))
        l.Depth,l.Outputs
    let both = keep (shader [color;depthOut] body)
    let z,out = run both 0.25f
    equal "depth and color" (0.25f,Vector4 0.75f) (z,out[0])
    equal "color declarations" [0] ((load both).Outputs |> List.map (fun o -> o.Index))
    // Named value (65), depth without color, saturate, and arithmetic straight into oDepth.
    let only = shader [("SV_DEPTH",0,65,3,-1,1,14)] [dclDepth;op (0 ||| 0x2000) [depth;one input 0 0;scalar (bits 0.5f)]]
    equal "depth only" (0.75f,0) (let z,out = run only 0.25f in z,out.Length)
    equal "saturated depth" 1f (fst (run only 0.875f))
    // Every path writes depth; one leaves early.
    let test = op 49 [dst temp 1 0;one input 0 0;scalar (bits 0.5f)]
    let branch yes no = [dclOut 0;dclDepth;mov target (scalar 0u);test;[0x0304001fu] @ one temp 0 0] @ yes @ [[0x01000012u]] @ no @ [[0x01000015u]]
    let paths = keep (shader [color;depthOut] (branch [mov depth (scalar (bits 0.125f));[0x0100003eu]] [mov depth (scalar (bits 0.625f))]))
    equal "branched depth" [0.125f;0.625f] [for x in [0.25f;0.75f] -> fst (run paths x)]

    let bad reason outs body = reject reason (shader outs body)
    bad "not written on all paths" [color;depthOut] (branch [mov depth (scalar 0u)] [])
    bad "unwritten" [color;depthOut] [dclOut 0;dclDepth;mov target (scalar 0u)]
    bad "depth declaration" [color;depthOut] [dclOut 0;mov target (scalar 0u)]
    bad "depth declaration" [color] [dclOut 0;dclDepth;mov target (scalar 0u);mov depth (scalar 0u)]
    bad "depth declaration" [color;depthOut] ([dclDepth] @ body)
    bad "write mask" [color] [dclOut 0;mov target (scalar 0u);mov depth (scalar 0u)]
    bad "depth declaration" [color;depthOut] [dclOut 0;[0x03000067u;0xc001u;65u];mov target (scalar 0u)]
    for token in [0xc012u;0xc000u;0xc00au] do bad "depth operand" [color;depthOut] (body @ [mov [token] (scalar 0u)])
    bad "relative register address" [color;depthOut] (body @ [mov [0x0010c001u;0u] (scalar 0u)])
    bad "depth operand" [color;depthOut] (body @ [mov [0x8000c001u;0x41u] (scalar 0u)])
    bad "arithmetic source" [color;depthOut] (body @ [mov target depth])
    // Conservative depth and coverage have their own register files.
    for file in [15u;38u;39u] do bad "register file" [color;depthOut] (body @ [mov [(file <<< 12) ||| 1u] (scalar 0u)])
    for element in [("SV_DepthGreaterEqual",0,0,3,-1,1,14);("SV_Coverage",0,0,1,-1,1,14);("SV_Depth",1,0,3,-1,1,14)
                    ("SV_Depth",0,0,1,-1,1,14);("SV_Depth",0,0,3,-1,3,12);("SV_Depth",0,64,3,-1,1,14)] do
        bad "signature register" [color;element] body
    bad "signature register" [color;("SV_Depth",0,0,3,-2,1,14)] body
    bad "semantic" [color;depthOut;depthOut] body
    reject "signature register" (program ps50 [("SV_Depth",0,0,3,-1,1,1)] [color] [dclOut 0;mov target (scalar 0u)])
    reject "depth declaration" (program vs50 [] [position;depthOut] [op 103 [dst output 15 0;[1u]];dclDepth;mov target (scalar 0u)])
    reject "global flags" (shader [color;depthOut] ([[0x0100206au]] @ body)) // forced early depth would ignore oDepth

// --- relative constant buffer rows --------------------------------------------

let bones : Element = "BLENDINDICES",0,0,1,1,15,15
let vertexPosition : Element = "POSITION",0,0,3,0,15,15
let dclVertex = [op 95 [dst input 15 0];op 95 [dst input 15 1];op 103 [dst output 15 0;[1u]];temps 2]
let testConstants () =
    let shader version constants body = program version [vertexPosition;bones] [position] ([constants] @ dclVertex @ body)
    let rows = 12
    let matrix = Array.init (4*rows) (fun i -> float32 ((i*7)%11-4))
    let bindings = Bindings()
    bindings[struct(0,constantBinding 0)] <- storage (Array.map bits matrix)
    let at i = if i < uint32 rows then Vector4(matrix.AsSpan(4*int i,4)) else Vector4.Zero
    let p = Vector4(1f,-2f,3f,0.5f)
    let run shader x y = (single shader bindings (fun l -> l.Inputs[0] <- p; l.Inputs[1] <- raw x y 0u 0u)).Position
    // The usual skinning form: r0.x = bone*4, then four rows at cb0[r0.x+n].
    let r0x = one temp 0 0
    let skin = [op 41 [dst temp 1 0;one input 0 1;scalar 2u]
                for i in 0..3 do
                    op 17 [dst output (1<<<i) 0;src input "xyzw" 0;(if i = 0 then based 0u r0x else offset 0u (uint32 i) r0x)]]
    equal "dcl_constantbuffer dynamicIndexed" [0x04000859u;0x00208e46u;0u;12u] (dclConstants true 12u)
    for version in [vs40;vs50] do
        let shader = keep (shader version (dclConstants true 12u) skin)
        for bone in [0u..3u] @ [0x10000000u;0x3fffffffu;0xffffffffu] do
            // Bone 3 is past the end; the byte addresses of the huge ones would wrap.
            let row i = at (bone*4u+i)
            equal (sprintf "bone %x" bone) (Vector4(Vector4.Dot(p,row 0u),Vector4.Dot(p,row 1u),Vector4.Dot(p,row 2u),Vector4.Dot(p,row 3u))) (run shader bone 0u)
    let one' body x y = run (shader vs50 (dclConstants true 12u) body) x y
    let v1 lane = one input lane 1
    equal "input index" (at 5u) (one' [mov target (based 0u (v1 0))] 5u 0u)
    equal "negative base" (at 4u) (one' [mov target (offset 0u 0xffffffffu (v1 0))] 5u 0u)
    equal "negative row" Vector4.Zero (one' [mov target (offset 0u 0xffffffffu (v1 0))] 0u 0u)
    equal "last row" (at 11u) (one' [mov target (offset 0u 11u (v1 0))] 0u 0u)
    equal "past the end" Vector4.Zero (one' [mov target (offset 0u 11u (v1 0))] 1u 0u)
    equal "two addresses" (at 2u - at 9u) (one' [op 0 [target;based 0u (v1 0);[0x86208e46u;0x41u;0u;1u] @ v1 1]] 2u 8u)
    let swizzled = [(0x06208006u ||| swizzle "wzyx");0u;1u] @ v1 0
    let r = at 4u in equal "swizzled row" (Vector4(r.W,r.Z,r.Y,r.X)) (one' [mov target swizzled] 3u 0u)
    // Every component uses the old r0.x, though the instruction overwrites it.
    equal "aliased index" (at 7u) (one' [mov (dst temp 15 0) (src input "xyzw" 1);mov (dst temp 15 0) (offset 0u 1u r0x);mov target (src temp "xyzw" 0)] 6u 0u)
    // The index comes from a join, and the row is read inside a branch and as a condition.
    let joined = [[0x0304001fu] @ v1 1;mov (dst temp 1 0) (scalar 2u);[0x01000012u];mov (dst temp 1 0) (scalar 6u);[0x01000015u]
                  mov target (based 0u r0x);[0x0304001fu] @ v1 1;mov target (offset 0u 3u r0x);[0x01000015u]]
    equal "joined index" [at 6u;at 5u] [for y in [0u;1u] -> one' joined 0u y]

    // SM5.1 addresses are id, slot, row, so the relative row moves up three bits.
    let dcl51 pattern = [0x07000059u ||| pattern;0x00308e46u;0u;0u;0u;12u;0u]
    let sm51 pattern operand = shader vs51 (dcl51 pattern) [mov target operand]
    equal "SM5.1 row" (at 8u) (run (keep (sm51 0x800u ([0x30308e46u;0u;0u;3u] @ v1 0))) 5u 0u)
    equal "SM5.1 row without base" (at 5u) (run (sm51 0x800u ([0x20308e46u;0u;0u] @ v1 0)) 5u 0u)
    reject "immediate-indexed" (sm51 0u ([0x20308e46u;0u;0u] @ v1 0))
    reject "relative register address" (sm51 0x800u ([0x04308e46u;0u;0u] @ v1 0)) // relative descriptor slot

    let bad reason body = reject reason (shader vs50 (dclConstants true 12u) body)
    let index reason nested = bad reason [mov target ([0x06208e46u;0u;1u] @ nested)]
    index "relative address operand" [0x8010000au;0x41u;0u]        // modified index
    index "relative address operand" [0x00100e46u;0u]              // vector index
    index "relative address operand" [0x00100012u;0u]              // write mask
    index "relative address operand" [0x0090000au;0x0010000au;0u]  // nested relative index
    index "relative address operand" [0x0020800au;0u;0u]           // index from a constant buffer
    index "relative address operand" [0x0020300au;0u;0u]           // index from an indexable temp
    index "relative address operand" (scalar 1u)
    index "relative address operand" (one output 0 0)
    index "relative address register" (one temp 0 (-1))
    index "unwritten" (one temp 3 0)
    index "unwritten" (one temp 0 9)
    index "unwritten" (one input 0 7)
    index "truncated" []
    index "truncated" [0x0010100au]
    index "trailing" (v1 0 @ [0u])
    for token in [0x02208e46u;0x08208e46u] do bad "address representation" [mov target ([token;0u;0u;0u] @ v1 0)] // 64-bit rows
    bad "relative register address" [mov target ([0x00a08e46u;0u;0u] @ v1 0)] // relative slot
    bad "undeclared constant buffer" [mov target (based 1u (v1 0))]
    bad "constant buffer address" [mov target (row 0u 12u)]
    bad "relative register address" [mov target ([0x00900e46u] @ v1 0)] // r[v1.x]
    reject "immediate-indexed" (shader vs50 (dclConstants false 12u) [mov target (based 0u (v1 0))])
    reject "constant buffer declaration" (shader vs50 (op 0x1059 [row 0u 12u]) [mov target (row 0u 0u)])
    reject "relative register address" (shader vs50 (op 0x859 [[0x04208e46u;0u;12u]]) [mov target (row 0u 0u)])

// --- whole draws --------------------------------------------------------------

// Skinned vertices with a color; the pixel loads t0 at SV_Position, keeps it
// only on front faces, and replaces the rasterized depth by COLOR.x.
let drawVertex =
    program vs50 [vertexPosition;bones;("COLOR",0,0,3,2,15,15)] [position;("COLOR",0,0,3,1,15,0)] [
        yield dclConstants true 8u
        yield! dclVertex
        yield op 95 [dst input 15 2]
        yield dclOut 1
        yield op 41 [dst temp 1 0;one input 0 1;scalar 2u]
        for i in 0..3 do yield op 17 [dst output (1<<<i) 0;src input "xyzw" 0;offset 0u (uint32 i) (one temp 0 0)]
        yield mov (dst output 15 1) (src input "xyzw" 2) ]
let drawPixel =
    program ps50 [("SV_Position",0,1,3,0,15,3);("COLOR",0,0,3,1,15,1);("SV_IsFrontFace",0,9,1,2,1,1)] [color;depthOut] [
        dclTexture
        op (100 ||| 0x2000) [dst input 3 0;[1u]]
        op (98 ||| 0x1000) [dst input 1 1]
        op (99 ||| 0x800) [dst input 1 2;[9u]]
        dclOut 0; dclDepth; temps 1
        op 27 [dst temp 3 0;src input "xyxx" 0]
        mov (dst temp 12 0) (vector 0u 0u 0u 0u)
        instruction indexable 45 [dst temp 15 0;src temp "xyzw" 0;texture]
        op 1 [target;src temp "xyzw" 0;src input "xxxx" 2]
        mov depth (one input 0 1) ]
let draw (device:IGpuDevice) =
    use d = device
    let shader bytes = d.CreateShaderModule { Source=IrBytes(Gpu.IrBinary.encode (load bytes)); Label="DXBC" } |> ok
    let vs,ps = shader drawVertex,shader drawPixel
    let upload usage (bytes:byte[]) =
        let b = d.CreateBuffer { Size=uint64 bytes.Length; Usage=usage ||| BufferUsage.CopyDst; Label="" }
        d.WriteBuffer(b,0UL,bytes)
        b
    let image format usage = d.CreateTexture { Width=2u; Height=2u; DepthOrArrayLayers=1u; MipLevelCount=1u; Dimension=D2; Format=format; Usage=usage; Label="" }
    let view t = d.CreateTextureView(t,{ Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
    let texels = [|for i in 1..16 -> byte (i*15)|]
    let source = image RGBA8Unorm (TextureUsage.CopyDst ||| TextureUsage.TextureBinding)
    d.WriteTexture(source,texels,8u,2u,2u)
    // Bone 0 collapses everything; bone 1 is the identity. Rows as in cbuffer row_major.
    let identity = [|for r in 0..3 do for c in 0..3 -> if r = c then 1f else 0f|]
    let constants = Array.append (Array.zeroCreate 16) identity |> Array.collect BitConverter.GetBytes |> upload BufferUsage.Uniform
    let layout = d.CreateBindGroupLayout { Label=""; Entries=[|
                    { Binding=uint32 (constantBinding 0); Visibility=ShaderStage.Vertex; Type=UniformBuffer }
                    { Binding=uint32 (resourceBinding 0); Visibility=ShaderStage.Fragment; Type=SampledTexture }|] }
    let group = d.CreateBindGroup { Layout=layout; Label=""; Entries=[|
                    { Binding=uint32 (constantBinding 0); Resource=BufferBinding(constants,0UL,128UL) }
                    { Binding=uint32 (resourceBinding 0); Resource=TextureViewBinding(view source) }|] }
    let render front z shaderDepth bone =
        let pipeline = d.CreateRenderPipeline {
                            Label=""; VertexShader=vs; VertexEntryPoint="main"; FragmentShader=Some ps; FragmentEntryPoint="main"; BindGroupLayouts=[|layout|]
                            DepthStencil=Some { Format=Depth32Float; DepthWriteEnabled=true; DepthCompare=Less }
                            Primitive={ Topology=TriangleList; FrontFace=front; CullMode=CullMode.None }
                            Targets=[|{ Format=RGBA8Unorm; WriteMask=ColorWriteMask.All; Blend=Option.None }|]
                            VertexBuffers=[|{ ArrayStride=48UL; StepMode=VertexStepMode.Vertex; Attributes=[|
                                                { Format=Float32x4; Offset=0UL; ShaderLocation=0u }
                                                { Format=Uint32x4; Offset=16UL; ShaderLocation=1u }
                                                { Format=Float32x4; Offset=32UL; ShaderLocation=2u }|] }|] } |> ok
        // Clockwise on a target whose y axis points down.
        let vertices =
            [|for x,y in [-1f,-1f;3f,-1f;-1f,3f] do
                  yield! [|bits x;bits y;bits z;bits 1f;bone;0u;0u;0u;bits shaderDepth;0u;0u;0u|]|]
            |> Array.collect BitConverter.GetBytes |> upload BufferUsage.Vertex
        let target = image RGBA8Unorm (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc)
        let depthTarget = image Depth32Float TextureUsage.RenderAttachment
        let readback = d.CreateBuffer { Size=16UL; Usage=BufferUsage.CopyDst; Label="" }
        let encoder = d.CreateCommandEncoder()
        let pass = encoder.BeginRenderPass {
                        Label=""; ColorAttachments=[|{ View=view target; LoadOp=Clear; StoreOp=Store; ClearValue={ R=1f; G=1f; B=1f; A=1f } }|]
                        DepthStencilAttachment=Some { View=view depthTarget; DepthLoadOp=Clear; DepthStoreOp=Store; DepthClearValue=0.5f
                                                      StencilLoadOp=Clear; StencilStoreOp=Store; StencilClearValue=0u } }
        pass.SetPipeline pipeline
        pass.SetBindGroup(0u,group)
        pass.SetVertexBuffer(0u,vertices,0UL)
        pass.Draw(3u,1u,0u,0u)
        pass.End()
        encoder.CopyTextureToBuffer(target,0u,0u,2u,2u,readback,0UL,8u)
        let fence = d.Submit [|encoder.Finish()|]
        equal "fence" true (d.WaitFence(fence,5_000_000_000UL))
        let bytes = Array.zeroCreate 16
        d.ReadBuffer(readback,0UL,bytes)
        bytes
    let clear,black = Array.create 16 255uy,Array.zeroCreate<byte> 16
    let check what expected actual = equal (d.DeviceName + " " + what) expected actual
    check "front face, shader depth passes" texels (render FrontFace.CW 0.9f 0.25f 1u)
    check "back face" black (render FrontFace.CCW 0.9f 0.25f 1u)
    check "shader depth fails" clear (render FrontFace.CW 0.1f 0.75f 1u)
    check "degenerate bone" clear (render FrontFace.CW 0.9f 0.25f 0u)
    printfn "%s: skinned VS, Texture2D.Load, front face and shader depth matched" d.DeviceName

// --- robustness ---------------------------------------------------------------

/// Damaged input must be an Error or a well-formed kernel, never an exception.
let testDamage () =
    let counts = [|0;0|] // decoded, accepted
    let decode what bytes =
        Threading.Interlocked.Increment(&counts[0]) |> ignore
        match (try decodeBytes bytes with e -> failwithf "%s escaped decodeBytes: %O" what e) with
        | Error _ -> ()
        | Ok kernel ->
            Threading.Interlocked.Increment(&counts[1]) |> ignore
            let encoded = Gpu.IrBinary.encode kernel
            equal what encoded (Gpu.IrBinary.decode encoded |> ok |> Gpu.IrBinary.encode)
            // Accepted code must be typed and scoped correctly as well.
            try Shader.compile kernel |> ignore with e -> failwithf "%s produced ill-typed IR: %s" what e.Message
    // Decoding is pure; half the cores keep this short without starving anything else.
    let options = Threading.Tasks.ParallelOptions(MaxDegreeOfParallelism=max 1 (Environment.ProcessorCount/2))
    Threading.Tasks.Parallel.For(0,corpus.Count,options,fun index ->
        let bytes = corpus[index]
        for n in 0..bytes.Length-1 do
            match decodeBytes (Array.take n bytes) with
            | Error _ -> ()
            | Ok _ -> failwithf "shader %d accepted after truncation to %d bytes" index n
        for at in 32..4..bytes.Length-4 do
            let old = read32 bytes at
            for value in [0u;1u;old+1u;old-1u;0x7fffffffu;0x80000000u;0xffffffffu] @ [for bit in 0..31 -> old ^^^ (1u <<< bit)] do
                let damaged = Array.copy bytes
                write32 damaged at value
                decode (sprintf "shader %d word %d = %08x" index (at/4) value) damaged) |> ignore
    printfn "DXBC damage: %d mutations, %d still valid" counts[0] counts[1]

for name,bytes in ["vertex",DxbcFixtures.vertex;"pixel",DxbcFixtures.pixel;"sampled",DxbcFixtures.sampled;"fullscreen",DxbcFixtures.fullscreen
                   "colorVertex",DxbcFixtures.colorVertex;"colorPixel",DxbcFixtures.colorPixel;"compute",DxbcFixtures.compute;"clear",DxbcFixtures.clear] do
    try load (keep bytes) |> ignore with e -> failwithf "fixture %s: %s" name e.Message
testLoad()
testDerivatives()
testFrontFace()
testDepth()
testConstants()
printfn "DXBC graphics: load, derivatives, front face, depth and relative constants passed"
for bytes in [drawVertex;drawPixel] do keep bytes |> compile |> ignore
// These share nothing but the finished corpus. Every failure is reported.
Threading.Tasks.Parallel.Invoke(
    (fun () -> draw (SoftwareDevice.create () |> ok)),
    (fun () -> draw (new Rbt.Gpu.Hardware.IntelGen9Device(Rbt.Gpu.Hardware.Gen9EmuTransport()))),
    (fun () -> draw (new Rbt.Gpu.Hardware.IntelGen12Device(Rbt.Gpu.Hardware.Gen12EmuTransport(true)))),
    (fun () -> testDamage()))
