// PTXAS=/path/to/CUDA-12/bin/ptxas dotnet fsi tests/NvidiaCompiler.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "../src/Frontends/Glsl.fs"
#load "../src/Frontends/Wgsl.fs"
#load "../src/Backends/Nvidia.fs"

open System
open System.IO
open System.Diagnostics
open Gpu.Ir
open Gpu.Nvidia

let ok = function Ok v -> v | Error e -> failwith e
let equal expected actual = if expected <> actual then failwithf "Expected %A, got %A" expected actual
let saxpy =
    Gpu.Wgsl.compileEntryPoint (Some "main") None """
struct Params { alpha: f32, };
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(7) var<storage, read> xs: array<f32>;
@group(0) @binding(1) var<storage, read_write> ys: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    ys[i] = params.alpha * xs[i] + ys[i];
}
""" |> ok |> fun ep -> ep.Kernel

let u,i,f,b = Scalar U32, Scalar I32, Scalar F32, Scalar Bool
let block instrs = { Instrs=instrs }
let kernel body =
    { Name="workgroup"; Stage=Compute(4,2,2); Inputs=[]; Outputs=[]; Uniforms=[]; Textures=[]
      Buffers=[{ Name="data"; Binding=9; ElementTy=i }]; Body=block body; NextId=128; SharedBytes=64 }
let group = kernel [
    Instr.LoadBuiltin(0,u,Builtin.WorkitemIdX)
    Instr.LoadBuiltin(1,u,Builtin.WorkitemIdY)
    Instr.LoadBuiltin(2,u,Builtin.WorkitemIdZ)
    Instr.Const(3,u,CU32 4u)
    Instr.Const(4,u,CU32 2u)
    Instr.Bin(5,u,BinOp.Mul,2,4)
    Instr.Bin(6,u,BinOp.Add,5,1)
    Instr.Bin(7,u,BinOp.Mul,6,3)
    Instr.Bin(8,u,BinOp.Add,7,0)
    Instr.Bin(9,u,BinOp.Mul,8,3)
    Instr.LoadBuffer(10,i,9,9)
    Instr.StoreShared(9,10)
    Instr.Barrier
    Instr.Const(11,u,CU32 0u)
    Instr.LoadShared(12,i,9)
    Instr.Barrier
    Instr.AtomicShared(13,i,AMin,11,12)
    Instr.Barrier
    Instr.LoadShared(14,i,11)
    Instr.AtomicBuffer(15,i,AMax,9,9,14)
    Instr.AllocLocal(16,i)
    Instr.StoreLocal(16,15)
    Instr.Const(17,i,CI32 1)
    Instr.Loop (block [
        Instr.LoadLocal(18,i,16)
        Instr.Bin(19,b,BinOp.Le,18,17)
        Instr.If(19,block [Instr.Break],block [])
        Instr.Bin(20,i,BinOp.AShr,18,17)
        Instr.StoreLocal(16,20)
        Instr.Continue ])
    Instr.LoadLocal(21,i,16)
    Instr.StoreBuffer(9,9,21) ]
let vf = Vec(F32,2)
let vectors = kernel [
    Instr.Const(0,u,CU32 0u)
    Instr.LoadBuffer(1,vf,9,0)
    Instr.Const(2,f,CF32 -0.0f)
    Instr.Const(3,f,CF32 2.5f)
    Instr.Compose(4,vf,[2;3])
    Instr.Bin(5,Vec(Bool,2),BinOp.Ne,1,4)
    Instr.Select(6,vf,5,1,4)
    Instr.Bin(7,f,BinOp.Dot,6,6)
    Instr.Un(8,f,UnOp.Sqrt,7)
    Instr.Insert(9,vf,6,1,8)
    Instr.Un(10,vf,UnOp.Round,9)
    Instr.StoreBuffer(9,0,10) ]

let integerOps = kernel [
    Instr.Const(0,u,CU32 0u)
    Instr.LoadBuffer(1,b,9,0)
    Instr.Un(2,b,UnOp.Not,1)
    Instr.LoadBuiltin(3,u,Builtin.NumWorkgroupsZ)
    Instr.LoadBuiltin(4,u,Builtin.GlobalInvocationIdY)
    Instr.Bin(5,u,BinOp.Rem,4,3)
    Instr.Select(6,u,2,5,3)
    Instr.AtomicBuffer(7,u,AAdd,9,0,6)
    Instr.AtomicShared(8,u,AAnd,0,7)
    Instr.AtomicShared(9,u,AOr,0,8)
    Instr.AtomicShared(10,u,AXor,0,9)
    Instr.AtomicBuffer(11,u,AXchg,9,0,10)
    Instr.Un(12,f,UnOp.UToF,11)
    Instr.Un(13,f,UnOp.Rcp,12)
    Instr.Un(14,i,UnOp.FToI,13)
    Instr.StoreBuffer(9,0,14) ]

let rejected k = match compile Sm50 k with Error _ -> () | Ok _ -> failwithf "Unexpectedly compiled %s" k.Name
rejected { group with Stage=Compute(16,16,8) }
rejected { group with SharedBytes=0 }
rejected { group with Buffers=group.Buffers @ group.Buffers }
rejected (kernel [Instr.Const(0,u,CU32 0u); Instr.AtomicShared(1,f,AAdd,0,0)])
rejected (kernel [Instr.Const(0,b,CBool true); Instr.If(0,block [Instr.Const(1,u,CU32 0u)],block []); Instr.StoreBuffer(9,1,1)])
rejected (kernel [Instr.Break])
rejected { group with Stage=Vertex; Body=block [] }

let ptxas = match Environment.GetEnvironmentVariable "PTXAS" with null -> "ptxas" | path -> path
let assemble directory sm (compiled:CompiledKernel) =
    let source = Path.Combine(directory,"compute.ptx")
    let cubin = Path.Combine(directory,"compute.cubin")
    File.WriteAllText(source,compiled.Ptx)
    let start = ProcessStartInfo(ptxas,UseShellExecute=false)
    for arg in [$"-arch=sm_{sm}"; source; "-o"; cubin] do start.ArgumentList.Add arg
    use proc = Process.Start start
    proc.WaitForExit()
    if proc.ExitCode <> 0 then failwithf "ptxas rejected sm_%d:\n%s" sm compiled.Ptx
    let bytes = File.ReadAllBytes cubin
    equal [|0x7fuy;69uy;76uy;70uy;2uy;1uy|] bytes[0..5]
    equal 190us (BitConverter.ToUInt16(bytes,18)) // EM_CUDA
    equal sm (int bytes[48]) // ELF64 e_flags low byte: real SM, not virtual architecture
    if not (Text.Encoding.ASCII.GetString(bytes).Contains(".text." + compiled.Entry + "\000")) then
        failwith "Missing kernel text section"
    File.Delete cubin

let directory = Directory.CreateTempSubdirectory()
try
    for target,sm in [Sm50,50;Sm52,52;Sm53,53;Sm60,60;Sm61,61;Sm62,62;Sm70,70;Sm72,72;Sm75,75;Sm80,80;Sm86,86;Sm87,87] do
        let result = compile target saxpy |> ok
        equal [Storage 1; Storage 7; Uniform(0,2)] result.Resources
        equal (64,1,1) result.LocalSize
        assemble directory.FullName sm result
        for k in [group;vectors;integerOps] do compile target k |> ok |> assemble directory.FullName sm
finally directory.Delete true
printfn "NVIDIA: assembled WGSL SAXPY, atomics/control flow, vectors and integer conversions on 12 SM targets"
