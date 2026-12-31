// dotnet fsi tests/QuotationComparisons.fsx
// Comparisons in quoted kernels must yield Bool. The emitted SPIR-V words are inspected directly, then
// each kernel runs on the software executor, before and after CSE and a SPIR-V round trip.
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/Quotation.fs" "../src/Frontends/SpirVReader.fs" "../src/Backends/SpirV.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open System.Numerics
open Microsoft.FSharp.Quotations
open Gpu
open Gpu.Ir
open Gpu.Quotation
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory

let ok = function Ok value -> value | Error (message: string) -> failwith message
let equal label expected actual =
    if expected <> actual then failwithf "%s: expected %A, got %A" label expected actual

/// Sorted comparison opcodes in the emitted words. Each result, and each branch condition, must be OpTypeBool.
let comparisons (kernel: Kernel) : int list =
    let words = SpirV.emit kernel |> ok
    equal "SPIR-V magic" 0x07230203u words[0]
    let rec split i found =
        if i = words.Length then List.rev found
        else
            let n = int (words[i] >>> 16)
            if n = 0 || i + n > words.Length then failwithf "malformed instruction at word %d" i
            split (i + n) (words[i .. i + n - 1] :: found)
    let code = split 5 []
    let opcode (ins: uint32[]) = int (ins[0] &&& 0xffffu)
    let operand op at = code |> List.filter (fun ins -> opcode ins = op) |> List.map (Array.item at) |> set
    let bools = operand 20 1 // OpTypeBool: result
    let found = code |> List.filter (fun ins -> opcode ins >= 170 && opcode ins <= 191)
    for ins in found do
        if not (bools.Contains ins[1]) then failwithf "opcode %d has result type %%%d, not OpTypeBool" (opcode ins) ins[1]
    let results = found |> List.map (Array.item 2) |> set
    if not (Set.isSubset (operand 250 1) results) then failwith "OpBranchConditional does not use a comparison result"
    found |> List.map opcode |> List.sort

let stages (kernel: Kernel) : (string * Kernel) list =
    let reload k = SpirV.emit k |> ok |> SpirVReader.decode |> ok
    let optimized = Optimize.cse kernel
    [ "compiled", kernel; "CSE", optimized; "SPIR-V", reload kernel; "CSE and SPIR-V", reload optimized ]

/// One lane per element. Inputs are bound from 0; the int32 output buffer comes last.
let execute (kernel: Kernel) (inputs: byte[] list) count : int[] =
    let output = Array.create (count * 4) 0x5Auy
    let bindings = Bindings()
    inputs @ [ output ] |> List.iteri (fun i data ->
        bindings[struct (0, i)] <- Storage { Bytes = data; Start = 0; Size = data.Length })
    let shader = Shader.compile kernel
    let lanes =
        Array.init count (fun i ->
            let lane = Execution.Lane shader
            lane.Local <- struct (i, 0, 0)
            lane)
    Execution.run shader bindings Unchecked.defaultof<Slice> lanes
    Array.init count (fun i -> BitConverter.ToInt32(output, i * 4))

/// Run every pair of values through (a, b, output) and compare with the same F# function.
let check label (kernel: Kernel) (values: 'T list) (toBytes: 'T -> byte[]) (native: 'T -> 'T -> int) =
    let pairs = List.allPairs values values |> List.toArray
    let inputs = [ Array.collect (fst >> toBytes) pairs; Array.collect (snd >> toBytes) pairs ]
    let expected = pairs |> Array.map (fun (a, b) -> native a b)
    for stage, k in stages kernel do
        equal (sprintf "%s, %s" label stage) expected (execute k inputs pairs.Length)

let compile (q: Expr) = Quotation.Compile.kernel "compare" (64, 1, 1) q

// --- every operator, for every numeric element type ----------------------------

let operators<'T when 'T: comparison> () : (string * Expr * ('T -> 'T -> bool)) list =
    [ ">", <@@ fun (a: Buf<'T>) (b: Buf<'T>) (c: Buf<int>) -> let i = workitemX () in if a.[i] > b.[i] then c.[i] <- 1 else c.[i] <- 0 @@>, (>)
      ">=", <@@ fun (a: Buf<'T>) (b: Buf<'T>) (c: Buf<int>) -> let i = workitemX () in if a.[i] >= b.[i] then c.[i] <- 1 else c.[i] <- 0 @@>, (>=)
      "<", <@@ fun (a: Buf<'T>) (b: Buf<'T>) (c: Buf<int>) -> let i = workitemX () in if a.[i] < b.[i] then c.[i] <- 1 else c.[i] <- 0 @@>, (<)
      "<=", <@@ fun (a: Buf<'T>) (b: Buf<'T>) (c: Buf<int>) -> let i = workitemX () in if a.[i] <= b.[i] then c.[i] <- 1 else c.[i] <- 0 @@>, (<=)
      "=", <@@ fun (a: Buf<'T>) (b: Buf<'T>) (c: Buf<int>) -> let i = workitemX () in if a.[i] = b.[i] then c.[i] <- 1 else c.[i] <- 0 @@>, (=)
      "<>", <@@ fun (a: Buf<'T>) (b: Buf<'T>) (c: Buf<int>) -> let i = workitemX () in if a.[i] <> b.[i] then c.[i] <- 1 else c.[i] <- 0 @@>, (<>) ]

let checkOperators<'T when 'T: comparison> (opcodes: int list) (values: 'T list) (toBytes: 'T -> byte[]) =
    for (name, q, native), opcode in List.zip (operators<'T> ()) opcodes do
        let label = sprintf "%s %s" typeof<'T>.Name name
        let kernel = compile q
        equal (label + " opcodes") [ opcode ] (comparisons kernel)
        check label kernel values toBytes (fun a b -> if native a b then 1 else 0)

let intBytes (x: int) = BitConverter.GetBytes x
checkOperators [ 173; 175; 177; 179; 170; 171 ] [ Int32.MinValue; -1; 0; 1; Int32.MaxValue ] intBytes
checkOperators [ 172; 174; 176; 178; 170; 171 ] [ 0u; 1u; 0x7FFFFFFFu; 0x80000000u; UInt32.MaxValue ] (fun (x: uint32) -> BitConverter.GetBytes x)
checkOperators [ 186; 190; 184; 188; 180; 182 ] [ -infinityf; -2.0f; -1.0f; -0.0f; 0.0f; 1.25f; 1.5f; infinityf ] (fun (x: float32) -> BitConverter.GetBytes x)

// --- CSE and nested branches ---------------------------------------------------

let repeated =
    compile <@@ fun (a: Buf<int>) (b: Buf<int>) (c: Buf<int>) ->
                    let i = workitemX ()
                    let x = a.[i]
                    let y = b.[i]
                    let first = x > y
                    let second = x > y
                    if first then (if second then c.[i] <- x - y else c.[i] <- -1) else c.[i] <- 0 @@>
equal "repeated comparison" [ 173; 173 ] (comparisons repeated)
equal "repeated comparison after CSE" [ 173 ] (comparisons (Optimize.cse repeated))
check "repeated comparison" repeated [ -7; -1; 0; 1; 7 ] intBytes (fun x y -> if x > y then x - y else 0)

let nested =
    compile <@@ fun (a: Buf<int>) (b: Buf<int>) (c: Buf<int>) ->
                    let i = workitemX ()
                    let x = a.[i]
                    let y = b.[i]
                    if x >= 0 then
                        if x = y then c.[i] <- x + 10
                        else if x > y then c.[i] <- x - y
                        else c.[i] <- x * 3
                    else if x <> -4 then c.[i] <- -x
                    else c.[i] <- 99 @@>
equal "nested opcodes" [ 170; 171; 173; 175 ] (comparisons nested)
check "nested" nested [ -5; -4; -1; 0; 4; 5; 6 ] intBytes (fun x y ->
    if x >= 0 then (if x = y then x + 10 elif x > y then x - y else x * 3)
    elif x <> -4 then -x
    else 99)

// --- vector lanes in a fragment shader -----------------------------------------

/// Quotation.fs recognizes the renderer's vectors by name: vecN and mkVecN declared in a module named Gpu.
module Fixture =
    module Gpu =
        type vec2 = { x: float32; y: float32 }
        type vec4 = { x: float32; y: float32; z: float32; w: float32 }
        let mkVec4 x y z w : vec4 = { x = x; y = y; z = z; w = w }

let fragment =
    Quotation.Compile.fragment
        <@@ fun (p: Fixture.Gpu.vec2) ->
                Fixture.Gpu.mkVec4
                    (if p.x > p.y then 1.0f else 0.0f)
                    (if p.x >= p.y then 1.0f else 0.0f)
                    (if p.x < p.y || p.x = p.y then 1.0f else 0.0f)
                    (if p.x <= p.y && p.x <> p.y then 1.0f else 0.0f) @@>
equal "fragment opcodes" [ 180; 182; 184; 186; 188; 190 ] (comparisons fragment)
for stage, kernel in stages fragment do
    let shader = Shader.compile kernel
    for x, y in List.allPairs [ -1.0f; -0.0f; 0.0f; 2.0f ] [ -1.0f; 0.0f; 2.0f ] do
        let lane = Execution.Lane shader
        lane.Inputs[0] <- Vector4(x, y, 99.0f, -99.0f)
        Execution.run shader (Bindings()) Unchecked.defaultof<Slice> [| lane |]
        let flag b = if b then 1.0f else 0.0f
        let expected = Vector4(flag (x > y), flag (x >= y), flag (x < y || x = y), flag (x <= y && x <> y))
        equal (sprintf "fragment (%g, %g), %s" x y stage) expected lane.Outputs[0]

printfn "Quotation comparisons: compute and fragment kernels passed"
