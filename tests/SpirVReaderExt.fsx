// dotnet fsi tests/SpirVReaderExt.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/SpirVReader.fs"
#load "../src/Backends/SpirV.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open System.Numerics
open Gpu
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

// Assembled by hand rather than with Gpu.SpirV, so a numbering mistake shared
// by the writer and reader cannot cancel out.
let op opcode operands = (uint32 (List.length operands + 1) <<< 16 ||| opcode)::operands
let text (s:string) =
    let bytes = Array.zeroCreate<byte> ((s.Length/4+1)*4)
    Text.Encoding.ASCII.GetBytes(s,0,s.Length,bytes,0) |> ignore
    [for i in 0..4..bytes.Length-4 -> BitConverter.ToUInt32(bytes,i)]

// layout(location=0) in vec4 x; layout(location=0) out vec4 y; y = ext(x);
let fragment extOp =
    [|yield! [0x07230203u;0x00010000u;0u;14u;0u]
      yield! op 17u [1u]                              // OpCapability Shader
      yield! op 11u (1u::text "GLSL.std.450")         // OpExtInstImport
      yield! op 14u [0u;1u]                           // OpMemoryModel Logical GLSL450
      yield! op 15u ([4u;2u] @ text "main" @ [3u;4u]) // OpEntryPoint Fragment
      yield! op 16u [2u;7u]                           // OpExecutionMode OriginUpperLeft
      yield! op 71u [3u;30u;0u]                       // OpDecorate Location 0
      yield! op 71u [4u;30u;0u]
      yield! op 19u [5u]                              // OpTypeVoid
      yield! op 33u [6u;5u]                           // OpTypeFunction
      yield! op 22u [7u;32u]                          // OpTypeFloat 32
      yield! op 23u [8u;7u;4u]                        // OpTypeVector 4
      yield! op 32u [9u;1u;8u]                        // OpTypePointer Input
      yield! op 32u [10u;3u;8u]                       // OpTypePointer Output
      yield! op 59u [9u;3u;1u]                        // OpVariable Input
      yield! op 59u [10u;4u;3u]                       // OpVariable Output
      yield! op 54u [5u;2u;0u;6u]                     // OpFunction
      yield! op 248u [11u]                            // OpLabel
      yield! op 61u [8u;12u;3u]                       // OpLoad
      yield! op 12u [8u;13u;1u;extOp;12u]             // OpExtInst
      yield! op 62u [4u;13u]                          // OpStore
      yield! op 253u []                               // OpReturn
      yield! op 56u []|]                              // OpFunctionEnd

let expect name extOp (expected:float32 list) =
    let kernel = match SpirVReader.decode (fragment extOp) with Ok k -> k | Error msg -> failwith msg
    let p = Shader.compile kernel
    let lane = Lane p
    lane.Inputs[0] <- Vector4(1f,2f,8f,0.25f)
    run p (Bindings()) Unchecked.defaultof<Slice> [|lane|]
    let actual = [for i in 0..3 -> lane.Outputs[0].[i]]
    // Negated <= so that NaN fails.
    if List.exists2 (fun (e:float32) a -> not (abs (a-e) <= 1e-6f * max 1f (abs e))) expected actual then
        failwithf "%s (GLSL.std.450 %d): expected %A, got %A" name extOp expected actual

// Opcode numbers from the GLSL.std.450 extended instruction set specification.
expect "Log" 28u [0f;0.6931472f;2.0794415f;-1.3862944f]
expect "Exp2" 29u [2f;4f;256f;1.1892071f]
printfn "SPIR-V reader: GLSL.std.450 Log and Exp2 numerical semantics passed"

// in vec4 x (%12), z (%13); out vec4 y. The body defines the result as %49 and may use %30-%48
// and %50-%63.
let typed body =
    [|yield! [0x07230203u;0x00010000u;0u;64u;0u]
      yield! op 17u [1u]                                  // OpCapability Shader
      yield! op 14u [0u;1u]                               // OpMemoryModel Logical GLSL450
      yield! op 15u ([4u;2u] @ text "main" @ [3u;22u;4u]) // OpEntryPoint Fragment
      yield! op 16u [2u;7u]                               // OpExecutionMode OriginUpperLeft
      yield! op 71u [3u;30u;0u]                           // OpDecorate Location
      yield! op 71u [22u;30u;1u]
      yield! op 71u [4u;30u;0u]
      yield! op 19u [5u]                                  // OpTypeVoid
      yield! op 33u [6u;5u]                               // OpTypeFunction
      yield! op 22u [7u;32u]                              // %7 = float
      yield! op 23u [8u;7u;4u]                            // %8 = vec4
      yield! op 20u [14u]                                 // %14 = bool
      yield! op 23u [15u;14u;4u]                          // %15 = bvec4
      yield! op 23u [18u;14u;2u]                          // %18 = bvec2
      yield! op 21u [16u;32u;1u]                          // %16 = int
      yield! op 23u [17u;16u;4u]                          // %17 = ivec4
      yield! op 24u [19u;8u;4u]                           // %19 = mat4
      yield! op 23u [20u;7u;2u]                           // %20 = vec2
      yield! op 24u [21u;8u;2u]                           // %21 = mat2x4: two vec4 columns
      yield! op 23u [27u;7u;3u]                           // %27 = vec3
      yield! op 24u [28u;20u;3u]                          // %28 = mat3x2: three vec2 columns
      yield! op 24u [29u;8u;3u]                           // %29 = mat3x4: three vec4 columns
      yield! op 32u [9u;1u;8u]                            // OpTypePointer Input
      yield! op 32u [10u;3u;8u]                           // OpTypePointer Output
      yield! op 43u [7u;23u;0x3f800000u]                  // %23 = 1.0f
      yield! op 43u [7u;24u;0u]                           // %24 = 0.0f
      yield! op 43u [7u;25u;0x41100000u]                  // %25 = 9.0f
      yield! op 43u [16u;26u;9u]                          // %26 = 9
      yield! op 59u [9u;3u;1u]                            // OpVariable Input
      yield! op 59u [9u;22u;1u]
      yield! op 59u [10u;4u;3u]                           // OpVariable Output
      yield! op 54u [5u;2u;0u;6u]                         // OpFunction
      yield! op 248u [11u]                                // OpLabel
      yield! op 61u [8u;12u;3u]                           // OpLoad
      yield! op 61u [8u;13u;22u]
      yield! body
      yield! op 62u [4u;49u]                              // OpStore
      yield! op 253u []                                   // OpReturn
      yield! op 56u []|]                                  // OpFunctionEnd

let execute kernel (x:Vector4) (z:Vector4) : float32 list =
    let p = Shader.compile kernel
    let lane = Lane p
    lane.Inputs[0] <- x
    lane.Inputs[1] <- z
    run p (Bindings()) Unchecked.defaultof<Slice> [|lane|]
    [for i in 0..3 -> lane.Outputs[0].[i]]

let expectTyped name body (x:Vector4) (z:Vector4) (expected:float32 list) =
    let kernel = match SpirVReader.decode (typed body) with Ok k -> k | Error msg -> failwithf "%s: %s" name msg
    let actual = execute kernel x z
    if actual <> expected then failwithf "%s: expected %A, got %A" name expected actual

// Each rejection follows an accepted control from the same fixture, so a
// malformed module cannot pass as a semantic rejection.
let reject name words =
    match SpirVReader.decode words with
    | Error _ -> ()
    | Ok _ -> failwithf "%s: expected the decoder to return Error" name

// OpCompositeInsert: result type, result, Object, Composite, index.
let insert object composite index = op 82u [8u;49u;object;composite;index]
expectTyped "CompositeInsert" (insert 25u 12u 2u) (Vector4(1f,2f,3f,4f)) Vector4.Zero [1f;2f;9f;4f]
reject "CompositeInsert int into vec4" (typed (insert 26u 12u 2u))
reject "CompositeInsert swapped operands" (typed (insert 12u 25u 2u))
reject "CompositeInsert index 4" (typed (insert 25u 12u 4u))
reject "CompositeInsert index 0xffffffff" (typed (insert 25u 12u 0xffffffffu))
reject "CompositeInsert without index" (typed (op 82u [8u;49u;25u;12u]))
reject "CompositeInsert extra index" (typed (op 82u [8u;49u;25u;12u;2u;0u]))

// OpFOrdLessThan gives the mask (true,false,false,true).
expectTyped "Select per lane" (op 184u [15u;30u;12u;13u] @ op 169u [8u;49u;30u;12u;13u])
    (Vector4(1f,9f,8f,2f)) (Vector4(5f,4f,3f,6f)) [1f;4f;3f;2f]

// %30 = x < z as bvec4, %31 = its first lane.
let mask = op 184u [15u;30u;12u;13u] @ op 81u [14u;31u;30u;0u]
expectTyped "Select scalar condition" (mask @ op 169u [8u;49u;31u;12u;13u])
    (Vector4(1f,9f,8f,2f)) (Vector4(5f,4f,3f,6f)) [1f;9f;8f;2f]
let rejectSelect name body = reject ("Select " + name) (typed (mask @ body))
rejectSelect "float condition" (op 169u [8u;49u;23u;12u;13u])
rejectSelect "int condition" (op 169u [8u;49u;26u;12u;13u])
rejectSelect "vec4 condition" (op 169u [8u;49u;12u;12u;13u])
rejectSelect "ivec4 condition" (op 110u [17u;32u;12u] @ op 169u [8u;49u;32u;12u;13u])
rejectSelect "bvec2 condition for vec4"             // OpVectorShuffle lanes 0,1
    (op 79u [18u;32u;30u;30u;0u;1u] @ op 169u [8u;49u;32u;12u;13u])
rejectSelect "bvec4 condition for float"
    (op 169u [7u;32u;30u;23u;24u] @ op 80u [8u;49u;32u;32u;32u;32u])
rejectSelect "float object for vec4" (op 169u [8u;49u;30u;12u;23u])
rejectSelect "ivec4 object for vec4" (op 110u [17u;32u;12u] @ op 169u [8u;49u;30u;32u;13u])
rejectSelect "missing object" (op 169u [8u;49u;30u;12u])
rejectSelect "extra operand" (op 169u [8u;49u;30u;12u;13u;13u])

// Scalar comparisons and selects keep this independent of vector OpSelect.
let ordNotEqual =
    [for i in 0u..3u do
        yield! op 81u [7u;30u+i;12u;i]              // OpCompositeExtract
        yield! op 81u [7u;34u+i;13u;i]
        yield! op 182u [14u;38u+i;30u+i;34u+i]      // OpFOrdNotEqual
        yield! op 169u [7u;42u+i;38u+i;23u;24u]     // OpSelect 1.0 / 0.0
     yield! op 80u [8u;49u;42u;43u;44u;45u]]        // OpCompositeConstruct
expectTyped "FOrdNotEqual" ordNotEqual
    (Vector4(nanf,1f,1f,3f)) (Vector4(1f,nanf,2f,3f)) [0f;0f;1f;0f]

// Vector comparison to 1.0 / 0.0. Lanes are NaN, less, equal, greater. Each
// unordered opcode is its ordered counterpart + 1 and differs only in the NaN
// lane, where it is true.
let compare4 opcode =
    op opcode [15u;30u;12u;13u]
    @ op 80u [8u;31u;23u;23u;23u;23u] @ op 80u [8u;32u;24u;24u;24u;24u]
    @ op 169u [8u;49u;30u;31u;32u]
for name, ordered, expected in
    ["Equal",180u,[0f;0f;1f;0f]; "NotEqual",182u,[0f;1f;0f;1f]
     "LessThan",184u,[0f;1f;0f;0f]; "GreaterThan",186u,[0f;0f;0f;1f]
     "LessThanEqual",188u,[0f;1f;1f;0f]; "GreaterThanEqual",190u,[0f;0f;1f;1f]] do
    expectTyped ("FOrd" + name + " vec4") (compare4 ordered) (Vector4(nanf,1f,2f,3f)) (Vector4(1f,2f,2f,2f)) expected
    expectTyped ("FUnord" + name + " vec4") (compare4 (ordered+1u)) (Vector4(nanf,1f,2f,3f)) (Vector4(1f,2f,2f,2f)) (1f::List.tail expected)

// Remainder takes the dividend's sign; modulo takes the divisor's sign.
let signedOp opcode =
    op 110u [17u;30u;12u] @ op 110u [17u;31u;13u]   // OpConvertFToS
    @ op opcode [17u;32u;30u;31u]
    @ op 111u [8u;49u;32u]                          // OpConvertSToF
expectTyped "SRem" (signedOp 138u) (Vector4(-7f,7f,-7f,7f)) (Vector4(3f,-3f,-3f,3f)) [-1f;1f;-1f;1f]
expectTyped "SMod" (signedOp 139u) (Vector4(-7f,7f,-7f,7f)) (Vector4(3f,-3f,-3f,3f)) [2f;-2f;-1f;1f]

let floatOp opcode = op opcode [8u;49u;12u;13u]
expectTyped "FRem" (floatOp 140u) (Vector4(-5.5f,5.5f,-5.5f,5.5f)) (Vector4(2f,-2f,-2f,2f)) [-1.5f;1.5f;-1.5f;1.5f]
expectTyped "FMod" (floatOp 141u) (Vector4(-5.5f,5.5f,-5.5f,5.5f)) (Vector4(2f,-2f,-2f,2f)) [0.5f;-0.5f;-1.5f;1.5f]

let toInts id source = op 110u [17u;id;source]      // OpConvertFToS to ivec4
let xy id source = op 79u [20u;id;source;source;0u;1u] // OpVectorShuffle lanes 0,1

// OpVectorTimesScalar: result type, result, Vector, Scalar.
let timesScalar = op 142u
expectTyped "VectorTimesScalar constant" (timesScalar [8u;49u;12u;25u])
    (Vector4(1f,-2f,3f,0.5f)) Vector4.Zero [9f;-18f;27f;4.5f]
expectTyped "VectorTimesScalar variable" (op 81u [7u;30u;13u;1u] @ timesScalar [8u;49u;12u;30u])
    (Vector4(1f,-2f,3f,0.5f)) (Vector4(7f,-4f,5f,6f)) [-4f;8f;-12f;-2f]
let rejectTimesScalar name body = reject ("VectorTimesScalar " + name) (typed body)
rejectTimesScalar "float result" (timesScalar [7u;30u;23u;25u] @ op 80u [8u;49u;30u;30u;30u;30u])
rejectTimesScalar "ivec4 result" (timesScalar [17u;30u;12u;25u] @ op 111u [8u;49u;30u])
rejectTimesScalar "ivec4 vector" (toInts 30u 12u @ timesScalar [8u;49u;30u;25u])
rejectTimesScalar "vec2 vector for vec4" (xy 30u 12u @ timesScalar [8u;49u;30u;25u])
rejectTimesScalar "int scalar" (timesScalar [8u;49u;12u;26u])
rejectTimesScalar "vector for scalar" (timesScalar [8u;49u;12u;13u])
rejectTimesScalar "swapped operands" (timesScalar [8u;49u;25u;12u])
rejectTimesScalar "missing scalar" (timesScalar [8u;49u;12u])
rejectTimesScalar "extra operand" (timesScalar [8u;49u;12u;25u;25u])

// OpOuterProduct: result type, result, Vector 1, Vector 2. Column i is Vector 1 * Vector 2[i].
let outerProduct = op 147u
let column i = op 81u [8u;49u;48u;i]                // Column i of the matrix %48
for i, expected in [0u,[5f;10f;15f;20f]; 1u,[-6f;-12f;-18f;-24f]; 2u,[7f;14f;21f;28f]; 3u,[8f;16f;24f;32f]] do
    expectTyped (sprintf "OuterProduct mat4 column %d" i) (outerProduct [19u;48u;12u;13u] @ column i)
        (Vector4(1f,2f,3f,4f)) (Vector4(5f,-6f,7f,8f)) expected
for i, expected in [0u,[5f;10f;15f;20f]; 1u,[-6f;-12f;-18f;-24f]] do
    expectTyped (sprintf "OuterProduct mat2x4 column %d" i) (xy 30u 13u @ outerProduct [21u;48u;12u;30u] @ column i)
        (Vector4(1f,2f,3f,4f)) (Vector4(5f,-6f,7f,8f)) expected
let rejectOuterProduct name body = reject ("OuterProduct " + name) (typed (body @ column 0u))
rejectOuterProduct "ivec4 first vector" (toInts 30u 12u @ outerProduct [19u;48u;30u;13u])
rejectOuterProduct "ivec4 second vector" (toInts 30u 13u @ outerProduct [19u;48u;12u;30u])
rejectOuterProduct "float first operand" (outerProduct [19u;48u;23u;13u])
rejectOuterProduct "float second operand" (outerProduct [19u;48u;12u;23u])
rejectOuterProduct "vec2 second vector for mat4" (xy 30u 13u @ outerProduct [19u;48u;12u;30u])
rejectOuterProduct "swapped operands for mat2x4" (xy 30u 13u @ outerProduct [21u;48u;30u;12u])
rejectOuterProduct "missing vector" (outerProduct [19u;48u;12u])
rejectOuterProduct "extra operand" (outerProduct [19u;48u;12u;13u;13u])

// Matrix products must stay one primitive per result column through the reader, IrBinary, the
// SPIR-V writer and the reader again, and every kernel on the way must compute the same thing.
let opcodes (words:uint32[]) =
    let rec from at =
        if at >= words.Length then []
        else (words[at] &&& 0xffffu)::from (at + int (words[at] >>> 16))
    from 5
let countOp opcode words = opcodes words |> List.filter ((=) opcode) |> List.length

/// Result type and column count of each matrix-vector product.
let rec products (block:Ir.Block) =
    block.Instrs |> List.collect (function
        | Ir.Instr.MatrixTimesVector(_,ty,columns,_) -> [ty,columns.Length]
        | Ir.Instr.If(_,t,e) -> products t @ products e
        | Ir.Instr.Loop body -> products body
        | _ -> [])

/// Checks all three kernels and returns the re-emitted SPIR-V.
let roundtrip name body x z expectedProducts (check:float32 list -> bool) =
    let ok step = function Ok v -> v | Error msg -> failwithf "%s, %s: %s" name step msg
    let decoded = SpirVReader.decode (typed body) |> ok "decode"
    let copy = IrBinary.encode decoded |> IrBinary.decode |> ok "IrBinary.decode"
    if copy <> decoded then failwithf "%s: IrBinary roundtrip changed the kernel" name
    let words = SpirV.emit copy |> ok "SpirV.emit"
    let again = SpirVReader.decode words |> ok "decode of re-emitted SPIR-V"
    for step, (kernel:Ir.Kernel) in ["decoded",decoded; "IrBinary",copy; "re-emitted",again] do
        let actual = products kernel.Body
        if actual <> expectedProducts then
            failwithf "%s, %s: expected matrix products %A, got %A" name step expectedProducts actual
        let result = execute kernel x z
        if not (check result) then failwithf "%s, %s: unexpected result %A" name step result
    let emitted = countOp 145u words                // OpMatrixTimesVector
    if emitted <> List.length expectedProducts then
        failwithf "%s: expected %d OpMatrixTimesVector, got %d" name (List.length expectedProducts) emitted
    words

let vec n = Ir.Vec(Ir.F32,n)
let shuffle = op 79u                                // Result type, result, two vectors, lanes
let timesVector = op 145u                           // Result type, result, matrix, vector
let timesMatrix = op 146u                           // Result type, result, left, right
let mx, mz = Vector4(1f,2f,3f,4f), Vector4(5f,-6f,7f,8f)

// Four rows, two columns: %30 = (x, z), %31 = (x.w, z.y) = (4, -6). The product is 4x - 6z.
let tall = op 80u [21u;30u;12u;13u] @ shuffle [20u;31u;12u;13u;3u;5u]
roundtrip "MatrixTimesVector 4 rows, 2 columns" (tall @ timesVector [8u;49u;30u;31u])
    mx mz [vec 4,2] ((=) [-26f;44f;-30f;-32f]) |> ignore

// Two rows, three columns: %35 = (x.xy, x.zw, z.xy) = ((1,2), (3,4), (5,-6)).
let wide =
    xy 32u 12u @ shuffle [20u;33u;12u;12u;2u;3u] @ xy 34u 13u
    @ op 80u [28u;35u;32u;33u;34u]
// %36 = (z.z, z.w, x.x) = (7, 8, 1). The product (36, 40) is repeated to fill the output.
roundtrip "MatrixTimesVector 2 rows, 3 columns"
    (wide @ shuffle [27u;36u;13u;12u;2u;3u;4u] @ timesVector [20u;37u;35u;36u] @ shuffle [8u;49u;37u;37u;0u;1u;0u;1u])
    mx mz [vec 2,3] ((=) [36f;40f;36f;40f]) |> ignore

// Column i is x and z weighted by column i of the right matrix.
for i, expected in [0u,[11f;-10f;17f;20f]; 1u,[23f;-18f;37f;44f]; 2u,[-25f;46f;-27f;-28f]] do
    roundtrip (sprintf "MatrixTimesMatrix 4x2 by 2x3, column %d" i)
        (tall @ wide @ timesMatrix [29u;48u;30u;35u] @ column i)
        mx mz [vec 4,2; vec 4,2; vec 4,2] ((=) expected) |> ignore

// The first product p is defined in a loop, so it reaches the second, 4p - 6x, through a local.
let acrossLoop =
    tall @ op 249u [50u]                            // OpBranch
    @ op 248u [50u] @ op 246u [53u;52u;0u] @ op 249u [51u] // Header: OpLoopMerge, OpBranch
    @ op 248u [51u] @ timesVector [8u;38u;30u;31u] @ op 249u [53u] // Body, which breaks
    @ op 248u [52u] @ op 249u [50u]                 // Continue target
    @ op 248u [53u] @ op 80u [21u;39u;38u;12u] @ timesVector [8u;49u;39u;31u]
roundtrip "MatrixTimesVector across a loop" acrossLoop
    mx mz [vec 4,2; vec 4,2] ((=) [-110f;164f;-138f;-152f]) |> ignore

let rejectTimesVector name body = reject ("MatrixTimesVector " + name) (typed (tall @ body))
rejectTimesVector "vec4 for 2 columns" (timesVector [8u;49u;30u;13u])
rejectTimesVector "vec3 for 2 columns" (shuffle [27u;36u;12u;12u;0u;1u;2u] @ timesVector [8u;49u;30u;36u])
rejectTimesVector "float for 2 columns" (timesVector [8u;49u;30u;23u])
rejectTimesVector "vec2 result for 4 rows" (timesVector [20u;37u;30u;31u] @ shuffle [8u;49u;37u;37u;0u;1u;0u;1u])
rejectTimesVector "ivec4 for 4 columns"
    (op 80u [19u;42u;12u;13u;12u;13u] @ toInts 43u 13u @ timesVector [8u;49u;42u;43u])
rejectTimesVector "swapped operands" (timesVector [8u;49u;31u;30u])
rejectTimesVector "missing vector" (timesVector [8u;49u;30u])
rejectTimesVector "extra operand" (timesVector [8u;49u;30u;31u;31u])
let rejectTimesMatrix name body = reject ("MatrixTimesMatrix " + name) (typed (tall @ wide @ body @ column 0u))
rejectTimesMatrix "swapped operands" (timesMatrix [29u;48u;35u;30u])
rejectTimesMatrix "4 result columns for 3" (timesMatrix [19u;48u;30u;35u])
rejectTimesMatrix "2 result columns for 3" (timesMatrix [21u;48u;30u;35u])
rejectTimesMatrix "vector for right matrix" (timesMatrix [29u;48u;30u;31u])

// The body does not use %21, so its column count is the only thing wrong.
let withColumns count =
    let words = typed (insert 25u 12u 2u)
    let at = Array.windowed 4 words |> Array.findIndex ((=) (Array.ofList (op 24u [21u;8u;2u])))
    words[at+3] <- count
    words
match SpirVReader.decode (withColumns 2u) with Ok _ -> () | Error msg -> failwithf "Matrix type control: %s" msg
for count in [0u;1u;5u] do reject (sprintf "Matrix type with %d columns" count) (withColumns count)

// Rows 0 and 2 of the matrix are x, rows 1 and 3 are z, and every weight is 1. The products are
// exact, so fusing a multiply and add changes nothing. 2^25 + 2 is a tie that rounds to 2^25, so the
// x rows sum to 2 in descending order but 0 in ascending order, and the z rows to 0 and 2.
let cancelling =
    [for i in 0u..3u do
        yield! op 81u [7u;30u+i;12u;i]              // OpCompositeExtract
        yield! op 81u [7u;34u+i;13u;i]
        yield! op 80u [8u;38u+i;30u+i;34u+i;30u+i;34u+i] // Column i
     yield! op 80u [8u;43u;23u;23u;23u;23u]]        // Weights
let big = 33554432f                                 // 2^25
let bx, bz = Vector4(1f,1f,big,-big), Vector4(-big,big,1f,1f)

// The specification leaves the order within a matrix product open, so any order's result is
// valid (one that adds a 1 last gives 1). What is required is that the primitive survives.
let anyOrder = List.forall (fun r -> r = 0f || r = 1f || r = 2f)
let leftMatrix = op 80u [19u;42u;38u;39u;40u;41u]
roundtrip "MatrixTimesVector cancellation" (cancelling @ leftMatrix @ timesVector [8u;49u;42u;43u])
    bx bz [vec 4,4] anyOrder |> ignore
let productOrder =
    cancelling @ leftMatrix
    @ op 80u [19u;44u;43u;43u;43u;43u]              // Right matrix, all ones
    @ timesMatrix [19u;48u;42u;44u] @ column 0u
roundtrip "MatrixTimesMatrix cancellation" productOrder bx bz (List.replicate 4 (vec 4,4)) anyOrder |> ignore

// The same sum written out has the order it is written in. It must keep exactly that order, and
// must not become a matrix product.
let explicitSum a b c d =
    [yield! cancelling
     for i in 0u..3u do
        yield! op 81u [7u;50u+i;43u;i]              // Weight i
        yield! timesScalar [8u;54u+i;38u+i;50u+i]   // Term i
     yield! op 129u [8u;58u;54u+a;54u+b]            // OpFAdd
     yield! op 129u [8u;59u;58u;54u+c]
     yield! op 129u [8u;49u;59u;54u+d]]
for name, body, expected in
    ["ascending",explicitSum 0u 1u 2u 3u,[0f;2f;0f;2f]
     "descending",explicitSum 3u 2u 1u 0u,[2f;0f;2f;0f]] do
    let name = "Explicit sum, " + name
    let words = roundtrip name body bx bz [] ((=) expected)
    for opcode, count in [129u,3; 142u,4; 146u,0] do // OpFAdd, OpVectorTimesScalar, OpMatrixTimesMatrix
        let actual = countOp opcode words
        if actual <> count then failwithf "%s: expected %d of opcode %d, got %d" name count opcode actual

// Round leaves the direction of ties open; RoundEven does not.
expect "Round" 1u [1f;2f;8f;0f]
reject "RoundEven" (fragment 2u)
printfn "SPIR-V reader: composite, selection, comparison, remainder and matrix semantics passed"
