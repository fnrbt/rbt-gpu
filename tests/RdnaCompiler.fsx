// dotnet fsi tests/RdnaCompiler.fsx  (LLVM 21.1, AMDGPU target)
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "../src/Backends/AmdGcn3.fs"
#load "../src/Backends/Rdna.fs"

#load "AmdDisasm.fs" "AmdGfx9.fs"
open System
open Gpu.Ir
open Gpu.Rdna
open AmdDisasm

let u = Scalar U32
let b = Scalar Bool
let buffer n = { Binding = n; ElementTy = u; Name = string n }
let kernel instructions =
    { Stage = Compute (8,4,2); Name = "test"; Inputs = []; Outputs = []; SharedBytes = 0
      Buffers = [buffer 5; buffer 1]; Textures = []; Uniforms = []; NextId = 50; Body = { Instrs = instructions } }
let ok = function Ok v -> v | Error e -> failwith e
let check message condition = if not condition then failwith message
let contains (s: string) (assembly: string) = check ("missing " + s + " in " + assembly) (assembly.Contains s)
let index = [Instr.LoadBuiltin(0,u,Builtin.GlobalInvocationIdX); Instr.Const(1,u,CU32 4u); Instr.Bin(2,u,BinOp.Mul,0,1)]
let add = kernel (index @ [Instr.LoadBuffer(3,u,1,2); Instr.Bin(4,u,BinOp.Add,3,0); Instr.StoreBuffer(5,2,4)])
let shared =
    { kernel [Instr.LoadBuiltin(0,u,Builtin.WorkitemIdX); Instr.Const(1,u,CU32 0u)
              Instr.AtomicShared(2,u,AAdd,1,0); Instr.Barrier; Instr.LoadShared(3,u,1)
              Instr.Bin(4,u,BinOp.Add,2,3); Instr.AtomicBuffer(5,u,AAdd,5,1,4)] with SharedBytes = 4 }
let flow =
    kernel (index @ [Instr.AllocLocal(3,u); Instr.StoreLocal(3,0); Instr.LoadBuiltin(4,u,Builtin.NumWorkgroupsZ)
                     Instr.Loop { Instrs = [Instr.LoadLocal(5,u,3); Instr.Bin(6,b,BinOp.Ge,5,4)
                                            Instr.If(6,{Instrs=[Instr.Break]},{Instrs=[]})
                                            Instr.Bin(7,u,BinOp.Add,5,1); Instr.StoreLocal(3,7); Instr.Continue] }
                     Instr.LoadLocal(8,u,3); Instr.StoreBuffer(5,2,8)])
let vector =
    let f, v = Scalar F32, Vec(F32,2)
    { kernel (index @ [Instr.LoadBuffer(3,v,1,2); Instr.LoadUniform(4,v,2,7)
                       Instr.Bin(5,f,BinOp.Dot,3,4); Instr.Un(6,f,UnOp.Sqrt,5); Instr.StoreBuffer(5,2,6)]) with
        Uniforms = [{Set=2;Binding=7;Ty=v;Name="weights"}] }
let shaderMath =
    let f = Scalar F32
    kernel (index @ [Instr.LoadBuffer(3,f,1,2); Instr.Un(4,f,UnOp.Log2,3)
                     Instr.Un(5,f,UnOp.Round,4); Instr.Un(6,f,UnOp.Exp2,5); Instr.StoreBuffer(5,2,6)])
for cpu in [Gfx902; Gfx1031; Gfx1100] do
    let assembly = compile cpu shaderMath |> ok |> disassemble
    contains "v_log" assembly
    contains "v_rndne" assembly
    contains "v_exp" assembly

// Sin and cos take radians, while v_sin and v_cos take turns.
let trig op =
    let f = Scalar F32
    { kernel [Instr.LoadBuiltin(0,u,Builtin.WorkitemIdX); Instr.Const(1,u,CU32 4u); Instr.Bin(2,u,BinOp.Mul,0,1)
              Instr.LoadBuffer(3,f,1,2); Instr.Un(4,f,op,3); Instr.StoreBuffer(5,2,4)] with Stage = Compute (64,1,1) }
let angles =
    let special = [|0.f; MathF.PI/6.f; MathF.PI/4.f; MathF.PI/2.f; MathF.PI; 1.5f*MathF.PI; 2.f*MathF.PI; 1.f; 7.f; 100.f; 1000.f; 2000.f|]
    let angles = Array.append special (Array.map (~-) special)
    Array.append angles (Array.init (64-angles.Length) (fun i -> -13.f + 0.67f * float32 i))
for op,name,reference in [UnOp.Sin,"v_sin",Math.Sin; UnOp.Cos,"v_cos",Math.Cos] do
    for cpu in [Gfx803; Gfx902; Gfx1031; Gfx1100] do
        let assembly = compile cpu (trig op) |> ok |> disassemble
        contains name assembly
        if cpu = Gfx803 then contains "v_fract" assembly
    let program = compile Gfx902 (trig op) |> ok
    let args = packKernargs program (1,1,1) (function Storage 1 -> 0x20000UL | Storage 5 -> 0x30000UL | a -> failwithf "%A" a)
    let results = Array.create 64 nan
    let read va =
        if va >= 0x20000UL then BitConverter.SingleToUInt32Bits(angles[int (va-0x20000UL) / 4])
        else BitConverter.ToUInt32(args, int (va-0x10000UL))
    let write va value = results[int (va-0x30000UL) / 4] <- float (BitConverter.UInt32BitsToSingle value)
    let user = Array.zeroCreate<uint32> (int (program.ComputePgmRsrc2 >>> 1) &&& 31)
    user[program.KernargSgpr] <- 0x10000u
    AmdGfx9.execute program user 0 read write
    for i in 0..63 do
        // Scaling to turns rounds, so the error grows with the angle. Fails on NaN.
        let expected, tolerance = reference (float (angles[i])), 1e-6 + 1.5e-7 * abs (float (angles[i]))
        check $"{name} {angles[i]}: expected {expected}, got {results[i]}" (abs (results[i]-expected) <= tolerance)

let gcn = [Gfx802; Gfx803; Gfx900; Gfx902; Gfx906; Gfx90c]
for cpu in gcn @ [Gfx1010; Gfx1011; Gfx1012; Gfx1013; Gfx1030; Gfx1031; Gfx1032; Gfx1033; Gfx1034; Gfx1035; Gfx1036; Gfx1100; Gfx1101; Gfx1102; Gfx1103] do
    let program = compile cpu add |> ok
    let assembly = disassemble program
    let mem = if cpu = Gfx802 || cpu = Gfx803 then "flat_" else "global_"
    contains (mem + "load") assembly
    contains (mem + "store") assembly
    let wave32 = not (List.contains cpu gcn)
    check "wrong wave mode" ((program.KernelCodeProperties &&& 0x400us <> 0us) = wave32)
    check "dispatch wave mismatch" ((program.DispatchInitiator &&& 0x8000u <> 0u) = wave32)
    contains "v_add" assembly
    contains "s_endpgm" assembly
    let pointer = program.KernargSgpr
    contains (sprintf ", s[%d:%d]," pointer (pointer+1)) assembly
    let userCount = int (program.ComputePgmRsrc2 >>> 1) &&& 31
    contains (sprintf "s%d," userCount) assembly
    check "missing workgroup X" (program.ComputePgmRsrc2 &&& 0x80u <> 0u)
    let lds = compile cpu shared |> ok
    check "LDS allocation" (lds.GroupSegmentBytes >= 4)
    check "LDS not enabled for dispatch" (lds.DispatchRsrc2 >>> 15 &&& 0x1ffu = 1u)
    let sync = disassemble lds
    if wave32 then contains "s_barrier" sync
    contains "ds_add" sync
    contains (mem + "atomic_add") sync
    compile cpu flow |> ok |> disassemble |> contains (mem + "store")
    let dot = compile cpu vector |> ok
    disassemble dot |> contains "v_sqrt"
    let args = packKernargs dot (3,4,5) (function Storage 1 -> 0x123456789ABCDEF0UL | Storage 5 -> 9UL | Uniform(2,7) -> 18UL | a -> failwithf "%A" a)
    check "sparse binding order" (BitConverter.ToUInt64(args,0) = 0x123456789ABCDEF0UL && BitConverter.ToUInt64(args,8) = 9UL && BitConverter.ToUInt64(args,16) = 18UL)
    check "dispatch sizes" (BitConverter.ToInt32(args,24) = 3 && BitConverter.ToInt32(args,28) = 4 && BitConverter.ToInt32(args,32) = 5)
    printfn "%A: verified %d bytes, props=%04x RSRC=%08x/%08x/%08x kernarg=%d" cpu program.Code.Length program.KernelCodeProperties program.ComputePgmRsrc1 program.ComputePgmRsrc2 program.ComputePgmRsrc3 program.KernargSize
for invalid in [{add with Stage=Fragment}; {add with Stage=Compute(1024,2,1)}; {shared with SharedBytes=0}; kernel [Instr.Break]] do
    check "invalid kernel accepted" (compile Gfx1030 invalid |> Result.isError)
