// dotnet fsi tests/RdnaCompiler.fsx  (LLVM 21.1, AMDGPU target)
#load "../src/Core/Ir.fs"
#load "../src/Backends/Rdna.fs"

open System
open System.Runtime.InteropServices
open System.Text
open Gpu.Ir
open Gpu.Rdna

[<Literal>]
let Lib = "libLLVM.so.21.1"
[<DllImport(Lib)>] extern void LLVMInitializeAMDGPUDisassembler()
[<DllImport(Lib)>] extern nativeint LLVMCreateDisasmCPU(string triple, string cpu, nativeint info, int tag, nativeint opInfo, nativeint symbol)
[<DllImport(Lib)>] extern unativeint LLVMDisasmInstruction(nativeint dc, nativeint bytes, uint64 size, uint64 pc, StringBuilder text, unativeint capacity)
[<DllImport(Lib)>] extern void LLVMDisasmDispose(nativeint dc)

let disassemble (p: Program) =
    LLVMInitializeAMDGPUDisassembler()
    let dc = LLVMCreateDisasmCPU("amdgcn-amd-amdhsa", targetName p.Target, 0n, 0, 0n, 0n)
    if dc = 0n then failwith "missing AMDGPU disassembler"
    let pinned = GCHandle.Alloc(p.Code, GCHandleType.Pinned)
    try
        let text = StringBuilder(512)
        let asm = StringBuilder()
        let mutable pos = 0
        while pos < p.Code.Length do
            let ptr = pinned.AddrOfPinnedObject() + nativeint pos
            let size = int (LLVMDisasmInstruction(dc, ptr, uint64 (p.Code.Length-pos), uint64 pos, text, 512un))
            if size = 0 then failwithf "%A invalid instruction at %x" p.Target pos
            asm.AppendLine(text.ToString()) |> ignore
            pos <- pos + size
        asm.ToString()
    finally
        pinned.Free()
        LLVMDisasmDispose dc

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
for cpu in [Gfx1010; Gfx1011; Gfx1012; Gfx1013; Gfx1030; Gfx1031; Gfx1032; Gfx1033; Gfx1034; Gfx1035; Gfx1036; Gfx1100; Gfx1101; Gfx1102; Gfx1103] do
    let program = compile cpu add |> ok
    let assembly = disassemble program
    contains "global_load" assembly
    contains "global_store" assembly
    contains "v_add" assembly
    contains "s_endpgm" assembly
    let pointer = program.KernargSgpr
    contains (sprintf ", s[%d:%d]," pointer (pointer+1)) assembly
    let userCount = int (program.ComputePgmRsrc2 >>> 1) &&& 31
    contains (sprintf "s%d," userCount) assembly
    check "missing workgroup X" (program.ComputePgmRsrc2 &&& 0x80u <> 0u)
    let lds = compile cpu shared |> ok
    check "LDS allocation" (lds.GroupSegmentBytes >= 4)
    let sync = disassemble lds
    contains "s_barrier" sync
    contains "ds_add" sync
    contains "global_atomic_add" sync
    compile cpu flow |> ok |> disassemble |> contains "global_store"
    let dot = compile cpu vector |> ok
    disassemble dot |> contains "v_sqrt"
    let args = packKernargs dot (3,4,5) (function Storage 1 -> 0x123456789ABCDEF0UL | Storage 5 -> 9UL | Uniform(2,7) -> 18UL | a -> failwithf "%A" a)
    check "sparse binding order" (BitConverter.ToUInt64(args,0) = 0x123456789ABCDEF0UL && BitConverter.ToUInt64(args,8) = 9UL && BitConverter.ToUInt64(args,16) = 18UL)
    check "dispatch sizes" (BitConverter.ToInt32(args,24) = 3 && BitConverter.ToInt32(args,28) = 4 && BitConverter.ToInt32(args,32) = 5)
    printfn "%A: verified %d bytes, props=%04x RSRC=%08x/%08x/%08x kernarg=%d" cpu program.Code.Length program.KernelCodeProperties program.ComputePgmRsrc1 program.ComputePgmRsrc2 program.ComputePgmRsrc3 program.KernargSize
for invalid in [{add with Stage=Fragment}; {add with Stage=Compute(1024,2,1)}; {shared with SharedBytes=0}; kernel [Instr.Break]] do
    check "invalid kernel accepted" (compile Gfx1030 invalid |> Result.isError)
