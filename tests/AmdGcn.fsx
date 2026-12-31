// dotnet fsi tests/AmdGcn.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "Rbt.Gpu.Tests/IrKernels.fs"
#load "../src/Backends/AmdGcn3.fs"
#load "../src/Backends/AmdEmu.fs"
#load "../src/Backends/AmdBackend.fs"

open System
open Gpu
open Gpu.Ir
open Gpu.AmdGcn3

let check expected actual =
    if expected <> actual then failwithf "Expected %A; got %A" expected actual
let unwrap = function Ok x -> x | Error e -> failwith e
let reject = function Error _ -> () | Ok x -> failwithf "Unexpected success: %A" x

let kernel ty op =
    let k = IrKernels.pointwiseBinary ty op 64
    let instrs = k.Body.Instrs |> List.map (function
        | Ir.Instr.LoadBuiltin(id, t, Builtin.WorkitemIdX) -> Ir.Instr.LoadBuiltin(id, t, Builtin.GlobalInvocationIdX)
        | ins -> ins)
    { k with Body = { Instrs = instrs } }

// llvm-mc 21.1.8 -triple=amdgcn-amd-amdhsa -mcpu=gfx802/gfx803/gfx900.
// .text for a global-X wave; the ALU instruction varies by operation.
let oracle target ty op =
    let gfx9 = target = Target.Gcn5
    [| 0xc00a0004u; 0u; 0xc0060104u; 16u; 0x24080082u; 0x8e06880au
       if gfx9 then
           0x68080806u; 0xbf8cc07fu; 0xdc508000u; 0x05000004u; 0xdc508000u; 0x02020004u
       else
           0x32080806u; 0xbf8c007fu; 0x7e020201u; 0x32000800u; 0x38020280u; 0x7e060203u
           0x32040802u; 0x38060680u; 0xdc500000u; 0x05000000u; 0xdc500000u; 0x02000002u
           0x7e020205u; 0x32000804u; 0x38020280u
       0xbf8c0f70u
       match ty, op with
       | F32, BinOp.Add -> 0x02040505u
       | F32, BinOp.Mul -> 0x0a040505u
       | _, BinOp.Add -> if gfx9 then 0x68040505u else 0x32040505u
       | _, BinOp.Mul -> 0xd2850002u; 0x00020505u
       | _ -> failwith "unexpected operation"
       if gfx9 then 0xdc708000u; 0x00040204u
       else 0xdc700000u; 0x00000200u
       0xbf810000u |]

let exercise target ty op =
    let compiled = AmdBackend.compile target (kernel ty op) |> unwrap
    check (oracle target ty op) compiled.Words
    let program = decodeFor target compiled.Words
    check compiled.Words (encodeFor target program.Instrs)
    let abi = compiled.Metadata
    // LLVM .amdhsa_kernel: 10 user SGPRs, TGID_X, 6 VGPRs, 11 next free
    // SGPRs, reserve VCC, no scratch, denorm modes 3. Descriptor +48/+52.
    check (if target = Target.Gcn3 then 0x00af02c1u else 0x00af0041u) abi.PgmRsrc1
    check 0x94u abi.PgmRsrc2
    let mem : AmdEmu.Memory = { Base = 0xfffffe80UL; Bytes = Array.zeroCreate 1792 }
    let bufs = Array.init 3 (fun i -> i, mem.Base + 256UL + uint64 i * 512UL, 512UL)
    AmdBackend.validateDispatch abi (2,1,1) bufs |> unwrap
    AmdBackend.validateDispatch abi (3,1,1) bufs |> reject
    AmdBackend.validateDispatch abi (1,2,1) bufs |> reject
    AmdBackend.validateDispatch abi (2,1,1) (Array.updateAt 2 (2, mem.Base + 260UL, 512UL) bufs) |> reject
    for binding, addr, _ in bufs do
        BitConverter.TryWriteBytes(mem.Bytes.AsSpan(binding * 8), addr) |> ignore
    let bits = BitConverter.SingleToUInt32Bits
    let inputs i =
        if ty = F32 then
            let a, b = float32 i - 50.25f, 1.125f
            bits a, bits b, bits (if op = BinOp.Add then a+b else a*b)
        else
            let a, b = 0xfffffffeu - uint32 i, uint32 i * 7u + 5u
            a, b, (if op = BinOp.Add then a+b else a*b)
    for i = 0 to 127 do
        let a,b,_ = inputs i
        BitConverter.TryWriteBytes(mem.Bytes.AsSpan(256 + i*4), a) |> ignore
        BitConverter.TryWriteBytes(mem.Bytes.AsSpan(768 + i*4), b) |> ignore
    for group = 0 to 1 do
        let wave = AmdEmu.initDispatchWave mem.Base group
        wave.Vcc <- 123UL
        AmdEmu.run wave mem program 64 |> unwrap |> ignore
        if target = Target.Gcn5 then check 123UL wave.Vcc
    for i = 0 to 127 do
        let _,_,expected = inputs i
        check expected (BitConverter.ToUInt32(mem.Bytes, 1280 + i*4))

for target in [Target.Gcn3; Target.Gcn4; Target.Gcn5] do
    for ty in [I32; U32; F32] do
        for op in [BinOp.Add; BinOp.Mul] do exercise target ty op
    let k = IrKernels.pointwiseBinaryI32 BinOp.Add 64
    let local = AmdBackend.compile target k |> unwrap
    check 0x14u local.Metadata.PgmRsrc2
    AmdBackend.validateDispatch local.Metadata (2,1,1) [|0,0UL,512UL; 1,512UL,512UL; 2,1024UL,512UL|] |> reject
    let wrong = k.Body.Instrs |> List.map (function
        | Ir.Instr.Bin(id, t, BinOp.Add, a, _) -> Ir.Instr.Bin(id, t, BinOp.Add, a, a)
        | ins -> ins)
    AmdBackend.compile target { k with Body = { Instrs = wrong } } |> reject

printfn "GCN wave64: LLVM gfx802/gfx803/gfx900 and two-workgroup execution passed"
