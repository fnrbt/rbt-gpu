module Gpu.Mobile

open System
#if !RBT
open System.Runtime.InteropServices
#endif
open Gpu.Ir
open Gpu.RbtCompat

/// Mali product number (or GPU_ID with revision), or decimal Adreno model.
type Target = Mali of uint32 | Adreno of uint32

type Program = {
    Target: Target
    LocalSize: int * int * int
    Code: byte[]
    Registers: uint32
    SharedBytes: uint32
    ThreadLocalBytes: uint32
    PushWords: uint32
    PreloadMask: uint64
}

#if RBT
let private emit (_target: Target) (_size: int * int * int) (_words: uint32[]) : Result<Program, string> =
    Error "Mobile native ISA compiler requires host librbt_mobile; SPIR-V output is available directly"
#else
// rbt_binary's fixed prefix. A 256-byte diagnostic follows the prefix.
[<Struct; StructLayout(LayoutKind.Sequential)>]
type private Binary =
    val Code: nativeint
    val Size: unativeint
    val Registers: uint32
    val Shared: uint32
    val Tls: uint32
    val Push: uint32
    val Preload: uint64

module private Native =
    [<DllImport("rbt_mobile", CallingConvention=CallingConvention.Cdecl)>]
    extern int rbt_mobile_compile(uint32 family, uint32 id, uint32[] words, unativeint count, nativeint output)
    [<DllImport("rbt_mobile", CallingConvention=CallingConvention.Cdecl)>]
    extern void rbt_mobile_free(nativeint code)

let private emit target size (words: uint32[]) =
    let family, id = match target with Mali id -> 1u,id | Adreno id -> 2u,id
    let prefix = Marshal.SizeOf<Binary>()
    let output = Marshal.AllocHGlobal(prefix + 256)
    try
        try
            let status = Native.rbt_mobile_compile(family, id, words, unativeint words.Length, output)
            let binary = Marshal.PtrToStructure<Binary>(output)
            try
                if status <> 0 then Error (Marshal.PtrToStringUTF8(output + nativeint prefix))
                else
                    let code = Array.zeroCreate<byte> (int binary.Size)
                    Marshal.Copy(binary.Code, code, 0, code.Length)
                    Ok { Target = target; LocalSize = size; Code = code; Registers = binary.Registers
                         SharedBytes = binary.Shared; ThreadLocalBytes = binary.Tls
                         PushWords = binary.Push; PreloadMask = binary.Preload }
            finally
                if binary.Code <> 0n then Native.rbt_mobile_free binary.Code
        with
        | :? DllNotFoundException as e -> Error ("Build src/Mobile/build.sh and load librbt_mobile: " + e.Message)
    finally Marshal.FreeHGlobal output
#endif

/// Compile a buffer compute kernel offline without opening a DRM device.
let compile target (kernel: Kernel) =
    match kernel.Stage with
    | Compute (x,y,z) when x > 0 && x <= 1024 && y > 0 && y <= 1024 && z > 0 && z <= 64 && x*y*z <= 1024 ->
        let limit = match target with Mali _ -> 31 | Adreno _ -> 32
        if not kernel.Textures.IsEmpty || not kernel.Uniforms.IsEmpty then Error "mobile compute supports storage buffers only"
        elif kernel.Buffers |> List.exists (fun b -> b.Binding < 0 || b.Binding >= limit) then Error "mobile storage binding out of range"
        elif kernel.SharedBytes < 0 || kernel.SharedBytes > 32768 then Error "mobile shared memory exceeds 32 KiB"
        else SpirV.emit kernel |> resultBind (emit target (x,y,z))
    | Compute _ -> Error "unsupported mobile workgroup size"
    | _ -> Error "mobile ISA generation supports compute only"
