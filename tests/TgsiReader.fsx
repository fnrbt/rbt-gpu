// dotnet fsi tests/TgsiReader.fsx
#load "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/TgsiReader.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open System.Numerics
open Gpu
open Gpu.Ir
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

let ok = function Ok x -> x | Error e -> failwith e
let equal what expected actual = if actual <> expected then failwithf "%s: expected %A; got %A" what expected actual

// Shaders are written by hand in Mesa's dump style, not produced by Gpu.Virgl,
// so a mistake shared by the emitter and reader cannot cancel out.

// Register numbers deliberately disagree with semantic indices, and position is
// completed by a second write: depth mapping needs the final z and w.
let vertexText = "VERT
DCL IN[0]
DCL IN[3]
DCL OUT[0], GENERIC[5]
DCL OUT[1], POSITION
DCL OUT[2], COLOR[1]
  0: MOV OUT[1].xyz, IN[0]
  1: MOV OUT[1].w, IN[0]
  2: MOV OUT[0], IN[3]
  3: MOV OUT[2], IN[3].wzyx
  4: END
"

let varyingText = "FRAG
DCL IN[0], COLOR[1], PERSPECTIVE
DCL IN[1], GENERIC[5], PERSPECTIVE
DCL OUT[0], COLOR
DCL TEMP[0], LOCAL
  0: MUL TEMP[0], IN[0], IN[1].wwww
  1: ADD OUT[0], TEMP[0], IN[1]
  2: END
"

let constantText = "FRAG
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1
DCL OUT[0], COLOR
IMM[0] FLT32 {0x3f800000, 0x00000000, 0x00000000, 0x3f800000}
  0: MOV OUT[0], IMM[0]
  1: END
"

let arithmeticText = "FRAG
DCL IN[0], GENERIC[3], PERSPECTIVE
DCL OUT[0], COLOR
DCL TEMP[0..1], LOCAL
IMM[0] FLT32 {-2.5e-1, 1.5e+1, 4.0, -0.5}
  0: MOV TEMP[0], IN[0]
  1: MOV TEMP[0].xy, TEMP[0].yxzw
  2: ADD TEMP[1].xz, TEMP[0], IMM[0]
  3: MUL TEMP[1].yw, TEMP[0].wzyx, IMM[0].yyww
  4: MOV OUT[0], TEMP[1]
  5: END
"

// Exact dumps captured from Mesa's virpipe driver.
let nativeVertexText = "VERT
DCL IN[0]
DCL OUT[0], POSITION
DCL TEMP[0..3]
  0: MOV OUT[0], IN[0]
  1: END
"

let nativeRedText = "FRAG
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1
DCL OUT[0], COLOR
IMM[0] UINT32 {1065353216, 0, 0, 0}
DCL TEMP[0..3]
  0: MOV OUT[0], IMM[0].xyyx
  1: END
"

let nativeGreenText = "FRAG
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1
DCL OUT[0], COLOR
IMM[0] UINT32 {0, 1065353216, 0, 0}
DCL TEMP[0..3]
  0: MOV OUT[0], IMM[0].xyxy
  1: END
"

/// Valid baseline for single-fault rejections.
let baseHeader = "FRAG
DCL IN[0], GENERIC[5], PERSPECTIVE
DCL OUT[0], COLOR
DCL TEMP[0..1], LOCAL
"
let withBody instructions =
    baseHeader + (instructions @ ["END"] |> List.mapi (sprintf "%3d: %s\n") |> String.concat "")
let baseText = withBody ["MOV TEMP[0], IN[0]";"MOV OUT[0], TEMP[0]"]

/// Continue only with what survives the canonical IR encoding.
let roundTrip kernel = IrBinary.encode kernel |> IrBinary.decode |> ok
let load stage text = TgsiReader.read stage text |> ok |> roundTrip

let internal execute kernel (inputs:(int*Vector4) list) =
    let shader = Shader.compile kernel
    let lane = Lane shader
    for slot,value in inputs do lane.Inputs[slot] <- value
    run shader (Bindings()) Unchecked.defaultof<Slice> [|lane|]
    lane
let pixel text inputs = (execute (load Stage.Fragment text) inputs).Outputs[0]

let rejectWith what read (text:string) =
    match (try read text with e -> failwithf "%s escaped the reader: %O" what e) with
    | Error (_:string) -> ()
    | Ok kernel -> failwithf "%s: expected rejection; got %s" what (Print.kernel kernel)
let reject what text = rejectWith what (TgsiReader.read Stage.Fragment) text
let rejectVertex what text = rejectWith what (TgsiReader.read Stage.Vertex) text
/// Replace part of a valid shader, failing if the edit would do nothing.
let edit (before:string) (after:string) (text:string) =
    if not (text.Contains before) then failwithf "Test edit %A does not apply" before
    text.Replace(before,after)

let p = Vector4(1f,-2f,3f,0.5f)

let testVertexAndLink () =
    let inputs = [0,Vector4(2f,-3f,1f,4f);3,Vector4(10f,20f,30f,0.5f)]
    let vertex = load Stage.Vertex vertexText
    let lane = execute vertex inputs
    // GL depth -4..4 becomes 0..4 while x, y and w stay homogeneous.
    equal "position" (Vector4(2f,-3f,2.5f,4f)) lane.Position
    equal "GENERIC[5]" (Vector4(10f,20f,30f,0.5f)) lane.Outputs[5]
    equal "COLOR[1]" (Vector4(0.5f,30f,20f,10f)) lane.Outputs[9]
    for flip,y in [false,-3f;true,3f] do
        let kernel = TgsiReader.readVertex flip vertexText |> ok |> roundTrip
        equal (sprintf "flipY=%b" flip) (Vector4(2f,y,2.5f,4f)) (execute kernel inputs).Position

    let fragment = load Stage.Fragment varyingText
    TgsiReader.link vertex fragment |> ok
    let varyings = [for i in fragment.Inputs -> i.Index,lane.Outputs[i.Index]]
    equal "linked color" (Vector4(10.25f,35f,40f,5.5f)) (execute fragment varyings).Outputs[0]

    let rejectLink what vs fs =
        match (try TgsiReader.link vs fs with e -> failwithf "%s escaped link: %O" what e) with
        | Error _ -> ()
        | Ok () -> failwithf "%s: expected link rejection" what
    rejectLink "unmatched generic" vertex (load Stage.Fragment (edit "GENERIC[5]" "GENERIC[6]" varyingText))
    rejectLink "unmatched color" vertex (load Stage.Fragment (edit "COLOR[1]" "COLOR" varyingText))
    rejectLink "swapped stages" fragment vertex

let testFragment () =
    equal "hex immediate" (Vector4(1f,0f,0f,1f)) (pixel constantText [])
    equal "masked arithmetic" (Vector4(-2.25f,45f,7f,1f)) (pixel arithmeticText [3,p])

let testNative () =
    let position = (execute (load Stage.Vertex nativeVertexText) [0,Vector4(2f,-3f,1f,4f)]).Position
    equal "native position" (Vector4(2f,-3f,2.5f,4f)) position
    equal "native red" (Vector4(1f,0f,0f,1f)) (pixel nativeRedText [])
    equal "native green" (Vector4(0f,1f,0f,1f)) (pixel nativeGreenText [])

    // The last pattern is the most negative finite float32.
    let patterns =
        nativeRedText
        |> edit "{1065353216, 0, 0, 0}" "{3223322624, 1042284544, 1036831949, 4286578687}"
        |> edit "IMM[0].xyyx" "IMM[0]"
    equal "UINT32 bit patterns" (Vector4(-2.5f,0.15625f,0.1f,Single.MinValue)) (pixel patterns [])

    // Infinities and NaNs, malformed numbers, then overflows that would wrap to
    // valid bits in 32 or 64 bits.
    for value in ["2139095040";"4286578688";"2143289344";"4294967295"
                  "";"-1";"+1";"1.0";".5";"1e0";"0x3f800000";"3f800000";"01";"1u";"1 0";"\u0661"
                  "4294967296";"5360320512";"18446744073709551616"] do
        reject (sprintf "UINT32 immediate %A" value) (edit "{1065353216" ("{" + value) nativeRedText)
    reject "three UINT32 components" (edit ", 0, 0, 0}" ", 0, 0}" nativeRedText)
    reject "five UINT32 components" (edit ", 0, 0, 0}" ", 0, 0, 0, 0}" nativeRedText)
    reject "unsupported immediate type" (edit "UINT32" "INT32" nativeRedText)

    let interleaved =
        nativeRedText
        |> edit "DCL TEMP[0..3]\n" "DCL TEMP[0..3]\nIMM[1] FLT32 {0.25, 0.5, -2.0, 4.0}\nDCL TEMP[4]\n"
        |> edit "IMM[0].xyyx" "IMM[1]"
    equal "interleaved declarations" (Vector4(0.25f,0.5f,-2f,4f)) (pixel interleaved [])
    reject "interleaved immediate out of sequence" (edit "IMM[1] FLT32" "IMM[2] FLT32" interleaved)
    reject "interleaved overlapping temporaries" (edit "DCL TEMP[4]" "DCL TEMP[3]" interleaved)
    for line in ["DCL TEMP[4]";"IMM[1] UINT32 {0, 0, 0, 0}"] do
        reject (line + " after instruction") (edit "  1: END" (line + "\n  1: END") nativeRedText)
    reject "property after immediate" (edit "DCL TEMP[0..3]" "PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1" (edit "PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n" "" nativeRedText))

let testTokenCounts () =
    let modifiers = withBody ["MAD OUT[0].xyzw, -IN[0].wzyx, IN[0], -IN[0]"]
    for what,stage,required,text in
        ["native vertex",Stage.Vertex,13u,nativeVertexText
         "native red",Stage.Fragment,18u,nativeRedText
         "native green",Stage.Fragment,18u,nativeGreenText
         "linked vertex",Stage.Vertex,28u,vertexText
         "varying arithmetic",Stage.Fragment,24u,varyingText
         "masked arithmetic",Stage.Fragment,34u,arithmeticText
         "MAD with modifiers",Stage.Fragment,17u,modifiers] do
        let expected = TgsiReader.read stage text |> ok |> IrBinary.encode
        for capacity in [required;required+1u;300u;65536u] do
            let actual = TgsiReader.readCounted stage capacity text |> ok |> IrBinary.encode
            equal (sprintf "%s with %d tokens" what capacity) expected actual
        for capacity in [0u;1u;required-1u;65537u;UInt32.MaxValue] do
            rejectWith (sprintf "%s with %d tokens" what capacity) (TgsiReader.readCounted stage capacity) text
    rejectWith "counted invalid shader" (TgsiReader.readCounted Stage.Fragment 300u) (edit "MUL" "FROB" varyingText)

let testStructure () =
    equal "baseline" p (pixel baseText [5,p])
    rejectVertex "fragment header read as vertex" baseText
    rejectWith "fragment header in readVertex" (TgsiReader.readVertex true) baseText
    reject "vertex header read as fragment" vertexText
    rejectWith "compute stage" (TgsiReader.read (Compute(1,1,1))) vertexText
    reject "empty" ""
    reject "embedded NUL" (edit "MOV OUT" "MOV\000 OUT" baseText)
    reject "trailing NUL" (baseText + "\000")
    reject "missing END" (edit "  2: END\n" "" baseText)
    reject "instruction after END" (baseText + "  3: MOV OUT[0], IN[0]\n")
    reject "unknown property" (edit "FS_COLOR0_WRITES_ALL_CBUFS" "NOT_A_PROPERTY" constantText)
    reject "malformed property value" (edit "CBUFS 1" "CBUFS x" constantText)

let testDeclarations () =
    let bad what before after = reject what (edit before after baseText)
    bad "oversized range" "TEMP[0..1]" "TEMP[0..2147483647]"
    bad "reversed range" "TEMP[0..1]" "TEMP[1..0]"
    bad "register index overflow" "MOV TEMP[0], IN[0]" "MOV TEMP[0], IN[4294967296]"
    // 2^32+5 would alias GENERIC[5] if truncated.
    bad "semantic index overflow" "GENERIC[5]" "GENERIC[4294967301]"
    bad "missing input" "DCL IN[0], GENERIC[5], PERSPECTIVE\n" ""
    bad "missing output" "DCL OUT[0], COLOR\n" ""
    bad "missing temporary" "DCL TEMP[0..1], LOCAL\n" ""
    bad "missing immediate" "MOV TEMP[0], IN[0]" "MOV TEMP[0], IMM[0]"
    bad "overlapping temporaries" "DCL TEMP[0..1], LOCAL\n" "DCL TEMP[0..1], LOCAL\nDCL TEMP[1], LOCAL\n"
    bad "duplicate input semantic" "DCL OUT[0]" "DCL IN[1], GENERIC[5], PERSPECTIVE\nDCL OUT[0]"
    rejectVertex "duplicate output semantic" (edit "COLOR[1]" "GENERIC[5]" vertexText)
    for mode in ["";", LINEAR";", CONSTANT";", COLOR"] do
        bad (sprintf "interpolation %A" mode) ", PERSPECTIVE" mode
    for semantic in ["COLOR[1]";"GENERIC[0]";"POSITION"] do
        bad ("fragment output " + semantic) "OUT[0], COLOR" ("OUT[0], " + semantic)
    rejectVertex "vertex without position" (edit "POSITION" "GENERIC[6]" vertexText)
    rejectVertex "position without w" (edit "MOV OUT[1].w" "MOV OUT[1].x" vertexText)

    for value in ["0x7f800000";"0xffc00000";"0x13f800000"] do
        reject ("immediate " + value) (edit "{0x3f800000" ("{" + value) constantText)
    for value in ["1e39";"NaN";"-Infinity"] do
        reject ("immediate " + value) (edit "-2.5e-1" value arithmeticText)
    reject "three-component immediate" (edit ", 4.0, -0.5" ", 4.0" arithmeticText)

let testInstructions () =
    let bad what instructions = reject what (withBody instructions)
    let copy = "MOV TEMP[0], IN[0]"
    let finish = "MOV OUT[0], TEMP[0]"
    bad "unknown opcode" ["FROB TEMP[0], IN[0]";finish]
    bad "missing source" [copy;"ADD TEMP[0], IN[0]";finish]
    bad "extra source" ["MOV TEMP[0], IN[0], IN[0]";finish]
    bad "write to input" [copy;"MOV IN[0], TEMP[0]";finish]

    // Every lane is already initialized, so only the mask itself can be at fault.
    let masked mask = [copy;"MOV TEMP[0]" + mask + ", IN[0].wzyx";finish]
    equal "valid mask" (Vector4(0.5f,-2f,3f,1f)) (pixel (withBody (masked ".xw")) [5,p])
    for mask in [".";".q";".xx";".yx"] do bad ("mask " + mask) (masked mask)
    for swizzle in [".";".x";".xyz";".xyzq";".xyzww"] do
        bad ("swizzle " + swizzle) ["MOV TEMP[0], IN[0]" + swizzle;finish]
    for label in ["";"  1 ";"  x: ";"  0: ";"  2: "] do
        reject (sprintf "label %A" label) (edit "  1: " label baseText)
    let unlabelled instructions = baseHeader + String.concat "\n" (instructions @ ["END";""])
    let plain = unlabelled [copy;finish]
    equal "unlabelled program" p (pixel plain [5,p])
    reject "unlabelled first instruction" (edit "  0: " "" baseText)
    reject "unlabelled END" (edit "  2: " "" baseText)
    reject "only END labelled" (edit "END" "2: END" plain)

    // Each limit is the only difference between the accepted and rejected program.
    let counted n = List.replicate (n-1) copy @ [finish]
    for program in [withBody;unlabelled] do
        equal "256 instructions" p (pixel (program (counted 256)) [5,p])
        reject "257 instructions" (program (counted 257))
    let padded (length:int) = unlabelled [copy.PadRight length;finish]
    equal "1024-character line" p (pixel (padded 1024) [5,p])
    reject "1025-character line" (padded 1025)
    // Trailing spaces reach the text limit within the line and instruction limits.
    let sized total =
        let text = unlabelled (List.replicate 79 (copy + String(' ',800)) @ [finish])
        let result = edit finish (finish + String(' ',total-text.Length)) text
        equal "padded text length" total result.Length
        result
    equal "65536-character text" p (pixel (sized 65536) [5,p])
    reject "65537-character text" (sized 65537)

    // Only TEMP[1].x is defined; the pair differs only in the lane feeding w.
    let partial source = ["MOV TEMP[1].x, IN[0]";"MOV OUT[0].xyz, IN[0]";"MOV OUT[0].w, " + source]
    equal "defined masked read" (Vector4(1f,-2f,3f,1f)) (pixel (withBody (partial "TEMP[1].xxxx")) [5,p])
    bad "undefined masked read" (partial "TEMP[1]")
    bad "undefined full read" ["MOV TEMP[0].xyz, IN[0]";finish]
    bad "undefined self read" ["ADD TEMP[0], TEMP[0], IN[0]";finish]

testVertexAndLink ()
testFragment ()
testNative ()
testTokenCounts ()
testStructure ()
testDeclarations ()
testInstructions ()
printfn "TGSI reader: vertex, link, fragment and rejection semantics passed"
