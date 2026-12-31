// LD_LIBRARY_PATH=src/Mobile/obj/mb/src/rbt_mobile dotnet fsi tests/MobileCompiler.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "Rbt.Gpu.Tests/IrKernels.fs"
#load "../src/Backends/SpirV.fs"
#load "../src/Backends/Mobile.fs"
open Gpu
open Gpu.Ir
open Gpu.Mobile

let binary op =
    let k = IrKernels.pointwiseBinary I32 op 64
    let index = function
        | Instr.LoadBuiltin(i,t,Builtin.WorkitemIdX) -> Instr.LoadBuiltin(i,t,Builtin.GlobalInvocationIdX)
        | i -> i
    { k with Body = { Instrs = List.map index k.Body.Instrs } }
let add = binary BinOp.Add
let mul = binary BinOp.Mul
let require = function Ok p -> p | Error e -> failwith e
let reject = function Error _ -> () | Ok _ -> failwith "unexpectedly accepted unsupported shader"
for target in [Mali 0x7202u; Mali 0xa807u; Adreno 630u; Adreno 740u] do
    let a = compile target add |> require
    let m = compile target mul |> require
    if a.Code.Length = 0 || a.Code.Length % 8 <> 0 || a.Code = m.Code || a.Registers = 0u then
        failwithf "%A: missing or invariant machine code" target
    if a.Code <> (compile target add |> require).Code then failwithf "%A: unstable codegen" target
    match target with
    | Mali _ when a.PushWords < 10u -> failwith "missing Mali buffer pointers"
    | _ -> ()
    printfn "%A: %d bytes, %d registers, %d push words" target a.Code.Length a.Registers a.PushWords
compile (Mali 0xffffu) add |> reject
compile (Adreno 1u) add |> reject
compile (Mali 0x7202u) {add with Stage = Compute(2048,1,1)} |> reject
