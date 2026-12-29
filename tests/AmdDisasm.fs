module AmdDisasm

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

let decode (p: Program) =
    LLVMInitializeAMDGPUDisassembler()
    let dc = LLVMCreateDisasmCPU("amdgcn-amd-amdhsa", targetName p.Target, 0n, 0, 0n, 0n)
    if dc = 0n then failwith "missing AMDGPU disassembler"
    let pinned = GCHandle.Alloc(p.Code, GCHandleType.Pinned)
    try
        let text = StringBuilder(512)
        let instructions = ResizeArray<int * int * string>()
        let mutable pos = 0
        while pos < p.Code.Length do
            let ptr = pinned.AddrOfPinnedObject() + nativeint pos
            let size = int (LLVMDisasmInstruction(dc, ptr, uint64 (p.Code.Length-pos), uint64 pos, text, 512un))
            if size = 0 then failwithf "%A invalid instruction at %x" p.Target pos
            instructions.Add(pos,size,text.ToString().Trim())
            pos <- pos + size
        instructions.ToArray()
    finally
        pinned.Free()
        LLVMDisasmDispose dc

let disassemble p = decode p |> Array.map (fun (_,_,text) -> text) |> String.concat "\n"
