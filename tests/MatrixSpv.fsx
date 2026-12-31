// dotnet fsi tests/MatrixSpv.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Backends/SpirV.fs"

open System
open Gpu
open Gpu.Ir

// (rows, cols): rows outer, cols inner, then a repeated 2x3 to exercise type pooling.
let shapes : (int * int) list =
    [for rows in 2..4 do
        for cols in 2..4 do
            yield rows, cols
     yield 2, 3]

let columnValues rows col = [for row in 0..rows-1 -> float32 (10*(col+1) + row+1)]

// Binding 0: four f32 weights; an n-column product uses the first n.
// Binding 1: 29 f32 results, tightly packed in shapes order, rows ascending within each product.
let kernel : Kernel =
    let b = Builder()
    let value make =
        let id = b.Fresh()
        b.Emit(make id)
        id
    let offset index = value (fun id -> Instr.Const(id, Scalar I32, CI32(4*index)))
    let weights =
        [for i in 0..3 do
            let off = offset i
            yield value (fun id -> Instr.LoadBuffer(id, Scalar F32, 0, off))]
    let mutable next = 0
    for rows, cols in shapes do
        let ty = Vec(F32, rows)
        let columns =
            [for col in 0..cols-1 ->
                value (fun id -> Instr.Const(id, ty, CVec(List.map CF32 (columnValues rows col))))]
        let x = value (fun id -> Instr.Compose(id, Vec(F32, cols), List.take cols weights))
        let product = value (fun id -> Instr.MatrixTimesVector(id, ty, columns, x))
        for row in 0..rows-1 do
            let lane = value (fun id -> Instr.Extract(id, Scalar F32, product, row))
            b.Emit(Instr.StoreBuffer(1, offset next, lane))
            next <- next + 1
    b.Emit Instr.Return
    { Name = "matrix_times_vector"
      Stage = Compute(1, 1, 1)
      Inputs = []; Outputs = []; Uniforms = []; Textures = []
      Buffers = [{ Binding = 0; ElementTy = Scalar F32; Name = "weights" }
                 { Binding = 1; ElementTy = Scalar F32; Name = "results" }]
      Body = b.Take()
      NextId = b.NextId
      SharedBytes = 0 }

// Weights replaced by a column: defined, but the wrong width for every non-square product.
do
    let malform instr =
        match instr with
        | Instr.MatrixTimesVector(id, (Vec(_, rows) as ty), columns, _) when rows <> columns.Length ->
            Instr.MatrixTimesVector(id, ty, columns, List.head columns)
        | other -> other
    match SpirV.emit { kernel with Body = { Instrs = List.map malform kernel.Body.Instrs } } with
    | Error _ -> ()
    | Ok _ -> failwith "SpirV.emit accepted matrix products with wrong-width weights"

let words : uint32[] =match SpirV.emit kernel with Ok w -> w | Error msg -> failwith msg

// (opcode, operands) for each instruction after the five-word header.
let instructions =
    5 |> List.unfold (fun i ->
        if i = words.Length then None else
        let count = int (words[i] >>> 16)
        if count = 0 || i + count > words.Length then failwithf "bad word count %d at word %d" count i
        Some((words[i] &&& 0xffffu, words[i+1..i+count-1]), i + count))

let ops opcode = [for op, args in instructions do if op = opcode then yield args]
let byId idIndex opcode = dict [for args in ops opcode -> args[idIndex], args]
let expect what expected actual =
    if actual <> expected then failwithf "%s: expected %A, got %A" what expected actual

let floatTy = match ops 22u with [[|id; 32u|]] -> id | other -> failwithf "OpTypeFloat: %A" other
let vectors = byId 0 23u                                // OpTypeVector: id, component, count
let matrices = byId 0 24u                               // OpTypeMatrix: id, column type, count
let constants = byId 1 43u                              // OpConstant: type, id, bits
let composites = byId 1 44u                             // OpConstantComposite: type, id, members
let constructs = byId 1 80u                             // OpCompositeConstruct: type, id, members
let loads = [|for args in ops 61u -> args[1]|]          // OpLoad: the four weights, in order

let expectFloatVector what (size:int) ty = expect what [|ty; floatTy; uint32 size|] vectors[ty]

expect "pooled matrix shapes" (List.sort (List.distinct shapes))
    (List.sort [for m in matrices.Values -> int vectors[m[1]].[2], int m[2]])
expect "weight loads" 4 loads.Length

let products = ops 145u                                 // OpMatrixTimesVector: type, id, matrix, vector
expect "product count" shapes.Length products.Length
for (rows, cols), product in List.zip shapes products do
    let name = sprintf "%d rows x %d cols" rows cols
    expect (name + " operand count") 4 product.Length
    let resultTy, matrix, vector = product[0], constructs[product[2]], constructs[product[3]]
    expectFloatVector (name + " result type") rows resultTy
    expect (name + " matrix type") [|matrix[0]; resultTy; uint32 cols|] matrices[matrix[0]]
    expectFloatVector (name + " weights type") cols vector[0]
    expect (name + " weights") loads[..cols-1] vector[2..]
    let columns = [for id in matrix[2..] -> composites[id]]
    for column in columns do expect (name + " column type") resultTy column[0]
    expect (name + " columns") [for col in 0..cols-1 -> columnValues rows col]
        [for column in columns ->
            [for id in column[2..] -> BitConverter.UInt32BitsToSingle(constants[id].[2])]]

printfn "SPIR-V backend: MatrixTimesVector shapes, operands and column order passed"
