// dotnet fsi tests/TgsiReader.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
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

let windowVertexText = "VERT
DCL IN[0]
DCL IN[1]
DCL OUT[0], POSITION
DCL OUT[1].xy, GENERIC[0]
DCL TEMP[0..3]
  0: MOV OUT[0], IN[0]
  1: MOV OUT[1].xy, IN[1].xyxx
  2: END
"

let windowFragmentText = "FRAG
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1
DCL IN[0].xy, GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
DCL SAMP[0]
DCL SVIEW[0], 2D, FLOAT
DCL TEMP[0..3]
  0: TEX OUT[0], IN[0].xyyy, SAMP[0], 2D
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

let internal executeWith (bindings:Bindings) shader (inputs:(int*Vector4) list) =
    let lane = Lane shader
    for slot,value in inputs do lane.Inputs[slot] <- value
    run shader bindings Unchecked.defaultof<Slice> [|lane|]
    lane
let internal execute kernel inputs = executeWith (Bindings()) (Shader.compile kernel) inputs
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

let testVertexInputWidths () =
    // Every raw lane differs from its GL default, so reading an unfetched tail shows.
    let a,b = Vector4(2f,-3f,1f,4f),Vector4(10f,20f,30f,0.5f)
    let fetched width (v:Vector4) =
        let lane i missing = if i < width then v[i] else missing
        Vector4(v.X,lane 1 0f,lane 2 0f,lane 3 1f)
    let widths first third = Array.init 16 (function 0 -> first | 3 -> third | i -> 99-i*20) // the rest is ignored
    let typed n = if n = 1 then Scalar F32 else Vec(F32,n)
    let rejectWidths what kernel widths = rejectWith what (fun _ -> TgsiReader.specializeVertexInputs kernel widths) ""
    for flip in [false;true] do
        let original = TgsiReader.readVertex flip vertexText |> ok
        let draw what kernel first third =
            let what = sprintf "%s flipY=%b widths %d,%d" what flip first third
            let kernel = roundTrip kernel
            equal (what + " types") [0,typed first;3,typed third] [for i in kernel.Inputs -> i.Index,i.Ty]
            let lane,p,q = execute kernel [0,a;3,b],fetched first a,fetched third b
            equal (what + " position") (Vector4(p.X,(if flip then -p.Y else p.Y),(p.Z+p.W)*0.5f,p.W)) lane.Position
            equal (what + " varying") q lane.Outputs[5]
            equal (what + " swizzle") (Vector4(q.W,q.Z,q.Y,q.X)) lane.Outputs[9]
        for first,third in (3,2) :: List.allPairs [1..4] [1..4] do
            let narrowed = TgsiReader.specializeVertexInputs original (widths first third) |> ok
            draw "narrowed" narrowed first third
            draw "original" original 4 4
            if (first,third) <> (4,4) then
                for again in [widths first third;widths 4 4] do rejectWidths "already narrowed" narrowed again
        for bad in [null;[||];[|3|];[|3;4;4|]] do rejectWidths (sprintf "widths %A" bad) original bad
        for bad in [Int32.MinValue;-1;0;5;Int32.MaxValue] do
            rejectWidths (sprintf "width %d at 0" bad) original (widths bad 4)
            rejectWidths (sprintf "width %d at 3" bad) original (widths 4 bad)
    rejectWidths "fragment widths" (load Stage.Fragment varyingText) (Array.create 16 4)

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
         "window vertex",Stage.Vertex,21u,windowVertexText
         "window fragment",Stage.Fragment,24u,windowFragmentText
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

let samplingText = "FRAG
DCL IN[0], GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
DCL SAMP[0]
DCL SVIEW[0], 2D, FLOAT
  0: TEX OUT[0], IN[0].xyyy, SAMP[0], 2D
  1: END
"

// TEMP[0] first holds only the UV, in zw, then is overwritten by its own sample.
let mixedSamplingText = "FRAG
DCL IN[0], GENERIC[5], PERSPECTIVE
DCL OUT[0], COLOR
DCL SAMP[11]
DCL SAMP[2]
DCL SAMP[15]
DCL SVIEW[2], 2D, FLOAT
DCL SVIEW[15], 2D, FLOAT
DCL SVIEW[11], 2D, FLOAT
DCL TEMP[0..1], LOCAL
  0: MOV TEMP[0].zw, IN[0].xxyx
  1: TEX TEMP[1].xw, TEMP[0].wzxx, SAMP[11], 2D
  2: TEX TEMP[1].y, IN[0].zwww, SAMP[2], 2D
  3: TEX TEMP[0], TEMP[0].zwww, SAMP[11], 2D
  4: TEX TEMP[1].z, IN[0].zyyy, SAMP[15], 2D
  5: MOV OUT[0], TEMP[1]
  6: END
"

/// RGBA8 texel `i` of the 2x2 texture in `slot`. The odd factor permutes 0..255, so
/// no two channels, texels or slots share a byte.
let texel slot i = [|for c in 0..3 -> byte ((slot*16+i*4+c)*37 &&& 255)|]

let internal boundTexture slot =
    let image : Image =
        { Width=2; Height=2; Format=Rbt.Gpu.Device.TextureFormat.RGBA8Unorm
          Data=Array.collect (texel slot) [|0..3|] }
    let clamp = Rbt.Gpu.Device.AddressMode.ClampToEdge
    let nearest = Rbt.Gpu.Device.FilterMode.Nearest
    let sampler : Rbt.Gpu.Device.SamplerDescriptor =
        { AddressModeU=clamp; AddressModeV=clamp; AddressModeW=clamp
          MagFilter=nearest; MinFilter=nearest; MipmapFilter=nearest
          MaxAnisotropy=1f; Compare=None }
    Resource.Texture(image,Some sampler)

let internal boundTextures slots =
    let bindings = Bindings()
    for slot in slots do bindings.Add(struct(0,slot),boundTexture slot)
    bindings
let toBytes (color:Vector4) = [|for c in 0..3 -> int (MathF.Round(color[c]*255f))|]

/// RGBA8 colors of a 2x2 quad.
let internal sampleQuadWith bindings kernel location (input:int -> Vector4) =
    let shader = Shader.compile kernel
    let lanes = Array.init 4 (fun i ->
        let lane = Lane shader
        lane.Inputs[location] <- input i
        lane)
    run shader bindings Unchecked.defaultof<Slice> lanes
    lanes |> Array.map (fun lane -> toBytes lane.Outputs[0])
/// The same, with only the given slots bound.
let sampleQuad text slots location input =
    sampleQuadWith (boundTextures slots) (load Stage.Fragment text) location input

let testSampling () =
    let colors f = Array.init 4 (fun i -> f i |> Array.map int)
    // Coordinates inside the texture, then beyond both edges.
    for lo,hi in [0.25f,0.75f;-0.5f,1.5f] do
        let at bit = if bit = 0 then lo else hi
        let uv i = Vector4(at (i &&& 1),at (i >>> 1),9f,9f)
        for text in [samplingText;edit "DCL IN[0]" "DCL IN[0].xy" samplingText] do
            equal "sampled quad" (colors (texel 0)) (sampleQuad text [0] 0 uv)

        // xy addresses texel i and zw the opposite one, so zy mirrors horizontally.
        let coords i =
            let x,y = i &&& 1,i >>> 1
            Vector4(at x,at y,at (1-x),at (1-y))
        let mixed text = sampleQuad text [2;11;15] 5 coords
        let merged i =
            let first = texel 11 i
            [|first[0];(texel 2 (3-i))[1];(texel 15 (i ^^^ 1))[2];first[3]|]
        equal "masked samples" (colors merged) (mixed mixedSamplingText)
        let transposed i = texel 11 ((i &&& 1)*2+(i >>> 1))
        equal "in-place sample" (colors transposed) (mixed (edit "MOV OUT[0], TEMP[1]" "MOV OUT[0], TEMP[0]" mixedSamplingText))

    for what,required,text in ["sampling",20u,samplingText;"mixed sampling",53u,mixedSamplingText] do
        let counted capacity = TgsiReader.readCounted Stage.Fragment capacity
        let expected = TgsiReader.read Stage.Fragment text |> ok |> IrBinary.encode
        equal (what + " token count") expected (counted required text |> ok |> IrBinary.encode)
        rejectWith (what + " one token short") (counted (required-1u)) text

// Every output lane is 0.5*A + 0.25*B from two slots. TEMP[0] mirrors the input, and
// the last immediate adds 1/8 of a byte, so no result is near a rounding tie.
let eightSamplersText = "FRAG
DCL IN[0], GENERIC[3], PERSPECTIVE
DCL OUT[0], COLOR
DCL SAMP[0..7]
DCL SVIEW[3], 2D, FLOAT
DCL SVIEW[7], 2D, FLOAT
DCL SVIEW[0], 2D, FLOAT
DCL SVIEW[6], 2D, FLOAT
DCL SVIEW[2], 2D, FLOAT
DCL SVIEW[5], 2D, FLOAT
DCL SVIEW[1], 2D, FLOAT
DCL SVIEW[4], 2D, FLOAT
DCL TEMP[0..2], LOCAL
IMM[0] FLT32 {1.0, 0.5, 0.25, 0.00049019608}
  0: MAD TEMP[0], -IN[0], IMM[0].xxxx, IMM[0].xxxx
  1: TEX TEMP[1].x, IN[0].ywww, SAMP[5], 2D
  2: TEX TEMP[2].x, TEMP[0].yxxx, SAMP[2], 2D
  3: TEX TEMP[2].y, TEMP[0].wxxx, SAMP[7], 2D
  4: TEX TEMP[1].y, IN[0].xyyy, SAMP[0], 2D
  5: TEX TEMP[1].z, IN[0].zxxx, SAMP[3], 2D
  6: TEX TEMP[1].w, TEMP[0].zyyy, SAMP[6], 2D
  7: TEX TEMP[2].w, IN[0].wzzz, SAMP[1], 2D
  8: TEX TEMP[2].z, TEMP[0].xwww, SAMP[4], 2D
  9: MUL TEMP[1], TEMP[1], IMM[0].yyyy
 10: MAD TEMP[1], TEMP[2], IMM[0].zzzz, TEMP[1]
 11: ADD OUT[0], TEMP[1], IMM[0].wwww
 12: END
"

let testEightSamplers () =
    // Low/high choice of each input component in quad pixel i. The four patterns and
    // their complements all differ, so no two slots follow the same texel sequence.
    let bits i = [|i &&& 1;i >>> 1;min i 1;i/3|]
    // By slot: mirrored, then the input components used as u and v.
    let coordinates = [|0,0,1;0,3,2;1,1,0;0,2,0;1,0,3;0,1,3;1,2,1;1,3,0|]
    // By output lane: the slots weighted 0.5 and 0.25.
    let pairs = [|5,2;0,7;3,4;6,1|]
    let expected samplerOf uvOf =
        Array.init 4 (fun i ->
            Array.init 4 (fun c ->
                let read slot =
                    let mirror,u,v = coordinates[uvOf slot]
                    let b = bits i
                    let color = texel (samplerOf slot) ((b[u] ^^^ mirror) + 2*(b[v] ^^^ mirror))
                    int (color[c])
                let half,quarter = pairs[c]
                // Round (2A+B)/4 + 1/8 to the nearest integer.
                (4*read half + 2*read quarter + 5)/8))
    let coords lo hi i =
        let v = bits i |> Array.map (fun bit -> if bit = 0 then lo else hi)
        Vector4(v[0],v[1],v[2],v[3])
    let sample lo hi text = sampleQuad text [0..7] 3 (coords lo hi)
    let baseline = expected id id
    for lo,hi in [0.25f,0.75f;-0.5f,1.5f] do
        equal "eight samplers" baseline (sample lo hi eightSamplersText)

    // Miswired shaders must follow the model to a different color.
    let operands =
        [|"IN[0].xyyy";"IN[0].wzzz";"TEMP[0].yxxx";"IN[0].zxxx"
          "TEMP[0].xwww";"IN[0].ywww";"TEMP[0].zyyy";"TEMP[0].wxxx"|]
    let tex uv sampler = sprintf ", %s, SAMP[%d], 2D" operands[uv] sampler
    let rewire slot uv sampler = edit (tex slot slot) (tex uv sampler)
    let differs what samplerOf uvOf text =
        let colors = expected samplerOf uvOf
        if colors = baseline then failwithf "%s is not observable" what
        equal what colors (sample 0.25f 0.75f text)
    for a in 0..7 do
        if a > 0 then
            differs (sprintf "slot %d replaced by 0" a) (fun s -> if s = a then 0 else s) id
                (rewire a a 0 eightSamplersText)
        for b in 0..7 do
            if a <> b then
                differs (sprintf "slot %d reusing UV %d" a b) id (fun s -> if s = a then b else s)
                    (rewire a b a eightSamplersText)
            if a < b then
                differs (sprintf "slots %d and %d swapped" a b) (fun s -> if s = a then b elif s = b then a else s) id
                    (eightSamplersText |> rewire a a b |> rewire b b a)

    // Only sampled slots are bound: once each, ascending, whatever the declarations.
    let bound text = [for t in (load Stage.Fragment text).Textures -> t.Binding]
    equal "eight bindings" [0..7] (bound eightSamplersText)
    let unusedSlot = edit "DCL SAMP[2]\n" "DCL SAMP[4]\nDCL SVIEW[4], 2D, FLOAT\nDCL SAMP[2]\n" mixedSamplingText
    for text in [mixedSamplingText;unusedSlot] do equal "mixed bindings" [2;11;15] (bound text)

    let samplers,lastView = "DCL SAMP[0..7]\n","DCL SVIEW[4], 2D, FLOAT\n"
    let extended samp view =
        eightSamplersText
        |> edit samplers (samplers + sprintf "DCL SAMP[%s]\n" samp)
        |> edit lastView (lastView + sprintf "DCL SVIEW[%s], 2D, FLOAT\n" view)
    let control = extended "8..9" "8..9"
    equal "adjacent range bindings" [0..7] (bound control)
    equal "adjacent ranges" baseline (sample 0.25f 0.75f control)
    reject "sampler range overlapping slot 7" (extended "7..9" "8..9")
    reject "view range overlapping slot 7" (extended "8..9" "7..9")
    reject "missing sampler 7" (edit "SAMP[0..7]" "SAMP[0..6]" eightSamplersText)
    reject "missing view 7" (edit "DCL SVIEW[7], 2D, FLOAT\n" "" eightSamplersText)

    // The same body as a vertex shader: slot n moves to binding 8+n, beside the fragment's.
    let vertex =
        eightSamplersText
        |> edit "FRAG\nDCL IN[0], GENERIC[3], PERSPECTIVE\nDCL OUT[0], COLOR\n" "VERT\nDCL IN[0..1]\nDCL OUT[0], GENERIC[3]\nDCL OUT[1], POSITION\n"
        |> edit " 12: END" " 12: MOV OUT[1], IN[1]\n 13: END"
        |> load Stage.Vertex
    let fragment = load Stage.Fragment eightSamplersText
    TgsiReader.link vertex fragment |> ok
    equal "vertex bindings" [8..15] [for t in vertex.Textures -> t.Binding]
    equal "fragment bindings" [0..7] [for t in fragment.Textures -> t.Binding]
    let shared,shader = boundTextures [0..15],Shader.compile vertex
    let vertexColors = expected (fun slot -> 8+slot) id
    for i in 0..3 do
        let lane = executeWith shared shader [0,coords 0.25f 0.75f i;1,Vector4(2f,-3f,1f,4f)]
        equal (sprintf "vertex samples %d" i) vertexColors[i] (toBytes lane.Outputs[3])
        equal "sampling vertex position" (Vector4(2f,-3f,2.5f,4f)) lane.Position
    equal "fragment samples beside vertex textures" baseline (sampleQuadWith shared fragment 3 (coords 0.25f 0.75f))

    // Fragment slot 8 is valid alone, but shares binding 8 with vertex slot 0.
    let overlapping =
        eightSamplersText
        |> edit samplers "DCL SAMP[1..8]\n"
        |> edit "DCL SVIEW[0]" "DCL SVIEW[8]"
        |> edit "SAMP[0], 2D" "SAMP[8], 2D"
    equal "overlapping fragment bindings" [1..8] (bound overlapping)
    equal "overlapping link rejected" true (Result.isError (TgsiReader.link vertex (load Stage.Fragment overlapping)))

let testSamplingRejections () =
    let bad what before after = reject what (edit before after samplingText)
    let samp,view = "DCL SAMP[0]\n","DCL SVIEW[0], 2D, FLOAT\n"
    for line in [samp;view] do
        bad ("missing " + line) line ""
        bad ("duplicate " + line) line (line + line)
        bad ("unpaired " + line) line (line + line.Replace("[0]","[1]"))
    bad "undeclared sampler" ", SAMP[0]" ", SAMP[1]"
    bad "sampler index overflow" ", SAMP[0]" ", SAMP[4294967296]"
    reject "sampler slot 16" (samplingText |> edit "SAMP[0]" "SAMP[16]" |> edit "SVIEW[0]" "SVIEW[16]")
    for target in ["1D";"3D";"CUBE";"RECT";"2D_ARRAY";"SHADOW2D"] do
        bad ("view target " + target) "SVIEW[0], 2D" ("SVIEW[0], " + target)
        bad ("instruction target " + target) ", SAMP[0], 2D" (", SAMP[0], " + target)
    for kind in ["";", UINT";", SINT";", UNORM"] do bad (sprintf "view type %A" kind) ", FLOAT" kind
    let vertexSampling slot =
        vertexText
        |> edit "DCL OUT[0], GENERIC[5]\n" (sprintf "DCL OUT[0], GENERIC[5]\nDCL SAMP[%d]\nDCL SVIEW[%d], 2D, FLOAT\n" slot slot)
        |> edit "MOV OUT[0], IN[3]" (sprintf "TEX OUT[0], IN[3], SAMP[%d], 2D" slot)
    TgsiReader.read Stage.Vertex (vertexSampling 7) |> ok |> ignore
    rejectVertex "vertex sampler slot 8" (vertexSampling 8)

    // Follow a complete sample, so that only the appended instruction is at fault.
    let append line = edit "  1: END" (sprintf "  1: %s\n  2: END" line) samplingText
    TgsiReader.read Stage.Fragment (append "TEX OUT[0], IN[0], SAMP[0], 2D") |> ok |> ignore
    for line in
        [ // Samplers and general registers are not interchangeable.
          "MOV OUT[0], SAMP[0]";"MOV OUT[0], SVIEW[0]";"ADD OUT[0], IN[0], SAMP[0]"
          "MOV SAMP[0], IN[0]";"MOV SVIEW[0], IN[0]";"TEX SAMP[0], IN[0], SAMP[0], 2D"
          "TEX OUT[0], SAMP[0], SAMP[0], 2D";"TEX OUT[0], IN[0], IN[0], 2D";"TEX OUT[0], IN[0], SVIEW[0], 2D"
          // Samplers take no modifiers.
          "TEX OUT[0], IN[0], -SAMP[0], 2D";"TEX OUT[0], IN[0], SAMP[0].xyzw, 2D";"TEX OUT[0], IN[0], SAMP[0].x, 2D"
          // Missing, then extra operands.
          "TEX IN[0], SAMP[0], 2D";"TEX OUT[0], SAMP[0], 2D";"TEX OUT[0], IN[0], 2D";"TEX OUT[0], IN[0], SAMP[0]"
          "TEX OUT[0], IN[0], IN[0], SAMP[0], 2D";"TEX OUT[0], IN[0], SAMP[0], SAMP[0], 2D";"TEX OUT[0], IN[0], SAMP[0], 2D, 2D"
          "MOV OUT[0], IN[0], SAMP[0], 2D"
          // Other sampling instructions.
          "TXP OUT[0], IN[0], SAMP[0], 2D";"TXB OUT[0], IN[0], SAMP[0], 2D";"TXL OUT[0], IN[0], SAMP[0], 2D"
          "TXF OUT[0], IN[0], SAMP[0], 2D";"TEX_LZ OUT[0], IN[0], SAMP[0], 2D" ] do
        reject line (append line)

    for lane in ["x";"y"] do bad ("only UV lane " + lane + " declared") "DCL IN[0]" ("DCL IN[0]." + lane)
    for lane in ["z";"w"] do
        reject ("only UV lane " + lane + " written") (edit "MOV TEMP[0].zw" ("MOV TEMP[0]." + lane) mixedSamplingText)

let testPartialVaryings () =
    // The captured xy mask, then a sparse one: VS source and FS coordinate swizzles
    // keep the UV in the declared lanes.
    let masks = ["xy","xyxx","xyyy";"xz","xxyx","xzzz"]
    let at bit = if bit = 0 then 0.75f else 0.25f
    for (written,source,_),(read,_,coordinates) in List.allPairs masks masks do
        let what = sprintf "varying .%s read as .%s" written read
        let vertex =
            windowVertexText
            |> edit "OUT[1].xy" ("OUT[1]." + written)
            |> edit "IN[1].xyxx" ("IN[1]." + source)
            |> load Stage.Vertex
        let fragmentText =
            windowFragmentText
            |> edit "IN[0].xyyy" ("IN[0]." + coordinates)
            |> edit "DCL IN[0].xy" ("DCL IN[0]." + read)
        let fragment = load Stage.Fragment fragmentText
        equal (what + " output type") [Vec(F32,2)] [for o in vertex.Outputs -> o.Ty]
        equal (what + " input type") [Vec(F32,2)] [for i in fragment.Inputs -> i.Ty]
        equal (what + " links") (written = read) (TgsiReader.link vertex fragment = Ok ())
        if written = read then
            // Quad pixel i samples the opposite texel, through the varying the VS wrote.
            let varying i =
                let uv = Vector4(at (i &&& 1),at (i >>> 1),9f,9f)
                let lane = execute vertex [0,Vector4(float32 i,-2f,0f,1f);1,uv]
                equal (what + " position") (Vector4(float32 i,-2f,0.5f,1f)) lane.Position
                lane.Outputs[0]
            let expected = Array.init 4 (fun i -> texel 0 (3-i) |> Array.map int)
            equal (what + " texels") expected (sampleQuad fragmentText [0] 0 varying)

    rejectVertex "declared varying lane unwritten" (edit "MOV OUT[1].xy" "MOV OUT[1].x" windowVertexText)
    for mask in [".xyz";""] do
        rejectVertex (sprintf "write %A outside varying declaration" mask) (edit "MOV OUT[1].xy" ("MOV OUT[1]" + mask) windowVertexText)
    // Declaration and write agree, so only the partial declaration is at fault.
    rejectVertex "partial position" (edit "OUT[0]" "OUT[0].xyz" windowVertexText)
    reject "partial fragment target" (edit "OUT[0]" "OUT[0].xyz" windowFragmentText)

// Exact dump captured from Mesa's virpipe driver.
let nativeUniformText = "FRAG
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1
DCL OUT[0], COLOR
DCL CONST[0]
DCL TEMP[0..3]
  0: MOV OUT[0], CONST[0]
  1: END
"

let uniformText = "FRAG
DCL IN[0], GENERIC[3], PERSPECTIVE
DCL OUT[0], COLOR
DCL CONST[0..3]
  0: MOV OUT[0], CONST[2].wzyx
  1: MOV OUT[0].x, CONST[1].yyyy
  2: MAD OUT[0].w, IN[0].xxxx, -CONST[3].zzzz, CONST[1].wwww
  3: END
"

let uniformVertexText = "VERT
DCL IN[0]
DCL OUT[0], POSITION
DCL OUT[1], GENERIC[3]
DCL CONST[0][0..2]
  0: MAD OUT[0], IN[0], CONST[0][1], CONST[0][0]
  1: MOV OUT[1], -CONST[0][2].wzyx
  2: END
"

// Exact matrix shader from Mesa.
let nativeMatrixText = "VERT
DCL IN[0]
DCL OUT[0], POSITION
DCL CONST[0..3]
DCL TEMP[0..5]
DCL TEMP[6..9]
  0: MUL TEMP[0], CONST[0], IN[0].xxxx
  1: MUL TEMP[1], CONST[1], IN[0].yyyy
  2: ADD TEMP[2], TEMP[1], TEMP[0]
  3: MUL TEMP[3], CONST[2], IN[0].zzzz
  4: ADD TEMP[4], TEMP[3], TEMP[2]
  5: MUL TEMP[5], CONST[3], IN[0].wwww
  6: ADD OUT[0], TEMP[5], TEMP[4]
  7: END
"

let internal constants (rows:Vector4 list) : Slice =
    let slice = { Bytes=Array.zeroCreate (16*rows.Length); Start=0; Size=16*rows.Length }
    rows |> List.iteri (fun i row -> slice.Write(16*i,4,row))
    slice

let testUniforms () =
    let layout stage tokens text =
        let struct(kernel,bytes) = TgsiReader.readCountedWithLayout stage tokens text |> ok
        struct(roundTrip kernel,bytes)
    let rejectLayout what tokens text =
        rejectWith what (TgsiReader.readCountedWithLayout Stage.Fragment tokens >> Result.map (fun struct(kernel,_) -> kernel)) text

    // One compiled shader and one binding; only the buffer contents change.
    let struct(native,nativeBytes) = layout Stage.Fragment 15u nativeUniformText
    equal "native uniform bytes" 16 nativeBytes
    rejectLayout "native uniform one token short" 14u nativeUniformText
    let shader,buffer,bindings = Shader.compile native,constants [Vector4.Zero],Bindings()
    bindings.Add(struct(0,16),Storage buffer)
    for color in [Vector4(1f,0f,0f,1f);Vector4(0f,1f,0f,1f);Vector4(0.1f,0.625f,-0.3f,0.75f)] do
        buffer.Write(0,4,color)
        equal "native uniform color" color (executeWith bindings shader []).Outputs[0]

    // The buffer holds exactly the reported bytes, so reading beyond them throws.
    let rows = [Vector4(9f);Vector4(9f,0.25f,9f,10f);Vector4(7f,0.5f,-2f,6f);Vector4(9f,9f,3f,9f)]
    let evaluate what tokens rows text =
        let struct(kernel,bytes) = layout Stage.Fragment tokens text
        equal (what + " bytes") (16*List.length rows) bytes
        let bindings = Bindings()
        bindings.Add(struct(0,16),Storage(constants rows))
        equal what (Vector4(0.25f,-2f,0.5f,4f)) (executeWith bindings (Shader.compile kernel) [3,Vector4(2f,9f,9f,9f)]).Outputs[0]
    for what,tokens,text in ["direct",23u,uniformText;"dimensioned",28u,edit "CONST[" "CONST[0][" uniformText] do
        evaluate what tokens rows text
        rejectLayout (what + " one token short") (tokens-1u) text
    let declared = "DCL CONST[0..3]\n"
    let declare lines = edit declared (lines + "\n") uniformText
    evaluate "adjacent mixed declarations" 26u rows (declare "DCL CONST[0][2..3]\nDCL CONST[0..1]")
    let full = declare "DCL CONST[0..255]"
    evaluate "unread declaration" 23u rows full
    let last = List.init 256 (fun i -> if i = 255 then rows[3] elif i < 3 then rows[i] else Vector4(9f))
    evaluate "last constant" 23u last (edit "CONST[3]" "CONST[255]" full)
    rejectLayout "read past the limit" 65536u (edit "CONST[3]" "CONST[256]" full)
    for text in [constantText;edit "IMM[0] FLT32" "DCL CONST[0..255]\nIMM[0] FLT32" constantText] do
        let struct(kernel,bytes) = layout Stage.Fragment 65536u text
        equal "unused uniform bytes" 0 bytes
        equal "unused uniforms" (Vector4(1f,0f,0f,1f)) (execute kernel []).Outputs[0]

    let struct(matrix,matrixBytes) = layout Stage.Vertex 42u nativeMatrixText
    equal "matrix bytes" 64 matrixBytes
    let columns = Bindings()
    columns.Add(struct(0,17),Storage(constants [Vector4(1f,2f,-1f,0.5f);Vector4(0.5f,-1f,2f,0.25f);Vector4(3f,0.25f,1f,2f);Vector4(-1f,4f,0.5f,2f)]))
    // GL z is -6.75 and w is 7, so the IR z is 0.125.
    equal "matrix position" (Vector4(8.5f,10.75f,0.125f,7f)) (executeWith columns (Shader.compile matrix) [0,Vector4(2f,-4f,3f,0.5f)]).Position

    // Both stages share the bindings but read different buffers.
    let struct(vertex,vertexBytes) = layout Stage.Vertex 65536u uniformVertexText
    equal "vertex uniform bytes" 48 vertexBytes
    let struct(fragment,_) = layout Stage.Fragment 65536u (withBody ["MAD OUT[0], IN[0], CONST[1].yyyy, -CONST[0].wzyx"] |> edit "GENERIC[5]" "GENERIC[3]" |> edit "DCL TEMP[0..1], LOCAL" "DCL CONST[0..1]")
    TgsiReader.link vertex fragment |> ok
    let both = Bindings()
    both.Add(struct(0,17),Storage(constants [Vector4(1f,4f,-1f,0f);Vector4(2f,-1f,0.5f,1f);Vector4(0.25f,-2f,8f,1f)]))
    both.Add(struct(0,16),Storage(constants [Vector4(4f,3f,2f,1f);Vector4(9f,0.5f,9f,9f)]))
    let lane = executeWith both (Shader.compile vertex) [0,Vector4(2f,-3f,1f,4f)]
    // GL z is -0.5 and w is 4, so the IR z is 1.75.
    equal "uniform position" (Vector4(5f,7f,1.75f,4f)) lane.Position
    equal "uniform varying" (Vector4(-1f,-8f,2f,-0.25f)) lane.Outputs[3]
    equal "uniform linked color" (Vector4(-1.5f,-6f,-2f,-4.125f)) (executeWith both (Shader.compile fragment) [3,lane.Outputs[3]]).Outputs[0]

    // 2^32 and above would alias valid registers if truncated.
    for lines in ["DCL CONST[0..3]\nDCL CONST[3]";"DCL CONST[0..3]\nDCL CONST[0][3]";"DCL CONST[0][0..3]\nDCL CONST[2..4]"
                  "DCL CONST[0..1]\nDCL CONST[3]";"DCL CONST[0..3].xyz";"DCL CONST[0][0..3].x";"DCL CONST[0..3], LOCAL"
                  "DCL CONST[1][0..3]";"DCL CONST[4294967296][0..3]";"DCL CONST[0..0][0..3]";"DCL CONST[0][0][0..3]"
                  "DCL CONST[0..256]";"DCL CONST[0][0..256]";"DCL CONST[0..4294967299]";"DCL CONST[3..0]";"DCL CONST[]"] do
        rejectLayout lines 65536u (declare lines)
    for operand in ["CONST[4]";"CONST[0][4]";"CONST[4294967298]";"CONST[0][4294967298]";"CONST[1][2]";"CONST[4294967296][2]"
                    "CONST[ADDR[0].x]";"CONST[0][ADDR[0].x]";"CONST[ADDR[0].x+2]";"CONST[IN[0].x]"
                    "CONST[0..2]";"CONST[-1]";"CONST[]";"CONST";"CONST[2"] do
        rejectLayout operand 65536u (edit "CONST[2].wzyx" operand uniformText)
    let append line = edit "  3: END" (sprintf "  3: %s\n  4: END" line) uniformText
    layout Stage.Fragment 65536u (append "ADD OUT[0], CONST[0], CONST[1]") |> ignore
    for line in ["MOV CONST[0], IN[0]";"MOV CONST[0][0], IN[0]";"MOV OUT[0][0], CONST[0]";"MOV -OUT[0], CONST[0]";"MOV OUT[0].xx, CONST[0]"
                 // Constants are floats: integer operations must not become float ones.
                 "UADD OUT[0], CONST[0], CONST[1]";"UMUL OUT[0], CONST[0], CONST[1]";"UMAD OUT[0], CONST[0], CONST[1], CONST[2]"
                 "AND OUT[0], CONST[0], CONST[1]";"INEG OUT[0], CONST[0]";"I2F OUT[0], CONST[0]";"U2F OUT[0], CONST[0]";"F2I OUT[0], CONST[0]"] do
        rejectLayout line 65536u (append line)

testUniforms ()
testVertexAndLink ()
testVertexInputWidths ()
testFragment ()
testNative ()
testTokenCounts ()
testStructure ()
testDeclarations ()
testInstructions ()
testSampling ()
testEightSamplers ()
testSamplingRejections ()
testPartialVaryings ()
printfn "TGSI reader: vertex, link, fragment and rejection semantics passed"
