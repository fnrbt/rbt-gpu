// dotnet fsi tests/Gen9Compiler.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "../src/Intel/IntelCompat.fs" "../src/Intel/Gen12Types.fs"
#load "../src/Intel/Gen12Tables.fs"
#load "../src/Intel/Gen12Decode.fs"
#load "../src/Intel/Gen9Encode.fs"
#load "../src/Intel/Gen12Encode.fs"
#load "../src/Intel/Gen12Swsb.fs"
#load "../src/Intel/Gen12Package.fs"
#load "../src/Backends/IntelBackend.fs"

open System
open System.Buffers.Binary
open Gpu.Ir
open Gpu.IntelBackend
open Gpu.Intel.Gen12Package

let u = Scalar U32
let buf b = { Binding = b; ElementTy = u; Name = string b }
let kernel body =
    { Name = "gen9"; Stage = Compute (16, 1, 1); Inputs = []; Outputs = []; Uniforms = []
      Buffers = [buf 0; buf 1]; Textures = []; Body = { Instrs = body }; NextId = 100; SharedBytes = 0 }
let ok = function Ok v -> v | Error e -> failwith e
let compile body = kernel body |> compileGen9Kernel |> ok
let equal name expected actual =
    if actual <> expected then failwithf "%s: expected %A, got %A" name expected actual
let vector (g: Gen12Kernel) at words =
    words |> List.iteri (fun j expected ->
        let offset = at * 16 + j * 4
        let actual = BinaryPrimitives.ReadUInt32LittleEndian(g.Code.AsSpan(offset, 4))
        if actual <> expected then failwithf "byte %d: expected %08X, got %08X" offset expected actual)

// Independent vectors: Intel Graphics Assembler 1.1.0, iga64 -p=9 -a,
// uncompacted. DW0 first. No Gen12 or legacy decoder used as an oracle.
let zero = Instr.Const(0, u, CU32 0u)
let copy = kernel [zero; Instr.LoadBuffer(1, u, 0, 0); Instr.StoreBuffer(1, 0, 1)]
let g = compileGen9Kernel copy |> ok
vector g 0 [
    0x00800001u; 0x20400608u; 0u; 0u                         // mov (16) r2:ud 0:ud
    0x0c800031u; 0x20800208u; 0x06000040u; 0x04205e00u      // send (16) r4 r2 0xc ...
    0x0c800033u; 0x00004010u; 0x00000042u; 0x04025e01u      // sends (16) null:ud r2 r4 0x8c ...
    0x00600001u; 0x2fe0020cu; 0x008d0000u; 0u               // (W) mov (8) r127 r0
    0x07800031u; 0x20000204u; 0x06000fe0u; 0x82000000u      // (W) send (16) null r127 7 0x02000000 {EOT}
    0x7eu; 0u; 0u; 0u ]
let pkg = toPackage copy g |> write |> read |> ok
equal "GKP target" (900, 0x5917, g.Code) (pkg.GfxVersion, pkg.DeviceId, pkg.Isa)
equal "walker ABI" (16, 0, 1, [0; 1]) (pkg.Simd, pkg.CrossThreadRegs, pkg.PerThreadRegs, g.Bindings)

let ids = compile [Instr.LoadBuiltin(0, u, Builtin.GlobalInvocationIdX)]
// First instruction extracts workgroup X. Then build 16 lane IDs, add r1.0 << 4.
vector ids 1 [
    0x00600001u; 0x2080364cu; 0u; 0x76543210u
    0x00600040u; 0x2090124cu; 0x168d0080u; 0x00080008u
    0x00800001u; 0x20a01208u; 0x008d0080u; 0u
    0x00800009u; 0x20e00208u; 0x06000020u; 4u
    0x00800040u; 0x20a00208u; 0x028d00a0u; 0x008d00e0u ]

let control = compile [
    Instr.Const(0, Scalar Bool, CBool true)
    Instr.Loop { Instrs = [Instr.If(0, { Instrs = [Instr.Break] }, { Instrs = [Instr.Continue] })] } ]
// cmp, if, break, else, cont, nop, endif, while. ELSE sets BranchControl
// (PRM bit 28) in addition to the IGA vector for Wa_220160235.
vector control 1 [
    0x02800010u; 0x20000a20u; 0x0e8d0040u; 0u
    0x00810022u; 0x20000e00u; 80u; 48u
    0x00800028u; 0x20000e00u; 80u; 16u
    0x10800024u; 0x20000e00u; 48u; 32u
    0x00800029u; 0x20000e00u; 48u; 32u
    0x7eu; 0u; 0u; 0u
    0x00800025u; 0x20000000u; 0x0e000000u; 16u
    0x00800027u; 0x20000000u; 0x0e000000u; 0xffffff90u ]

// The same SSA value can supply both payloads, but SENDS cannot alias them.
let aliased = compile [zero; Instr.StoreBuffer(1, 0, 0)]
vector aliased 1 [0x00800001u; 0x20800208u; 0x008d0040u; 0u
                  0x0c800033u; 0x4010u; 0x42u; 0x04025e01u]
let atomic = compile [zero; Instr.Const(1, u, CU32 1u); Instr.AtomicBuffer(2, u, AAdd, 0, 0, 1)]
vector atomic 2 [0x0c800033u; 0x00c04018u; 0x42u; 0x0420a700u]

let dotBody = [
    Instr.Const(0, Vec(F32, 2), CVec [CF32 1f; CF32 2f])
    Instr.Const(1, Vec(F32, 2), CVec [CF32 3f; CF32 4f])
    Instr.Bin(2, Scalar F32, BinOp.Dot, 0, 1)
    Instr.Un(3, Scalar F32, UnOp.Sqrt, 2) ]
let dot = compile dotBody
let icl = compileGen11Kernel (kernel dotBody) |> ok
vector icl 4 [
    0x00800041u; 0x21404b28u; 0x4a8d0040u; 0x008d00c0u
    0x0080005bu; 0x0a004008u; 0x0720a039u; 0x02008408u ]
let bdw = compileGen8Kernel copy |> ok
vector bdw 4 [0x0c800031u; 0x20000200u; 0x060000c0u; 0x08025e01u]
for target, pci, compiler in [800, 0x1616, compileGen8Kernel; 1100, 0x8a52, compileGen11Kernel] do
    let package = compiler copy |> ok |> toPackage copy |> write |> read |> ok
    equal "pre-Xe IP and PCI" (target, pci) (package.GfxVersion, package.DeviceId)
vector dot 4 [
    0x00800041u; 0x21403ae8u; 0x3a8d0040u; 0x008d00c0u  // mul
    0x0080015bu; 0x0a1e0000u; 0x3900a1c8u; 0x02072008u  // Align16 mad
    0x04800038u; 0x20403ae8u; 0x008d0140u; 0u ]         // math.sqt

// The slot in r2 must survive both the update and the loop back edge.
let counter = compile [
    Instr.AllocLocal(0, u)
    Instr.Loop { Instrs = [Instr.LoadLocal(1, u, 0); Instr.Const(2, u, CU32 1u)
                           Instr.Bin(3, u, BinOp.Add, 1, 2); Instr.StoreLocal(0, 3); Instr.Break] }
    Instr.LoadLocal(4, u, 0) ]
vector counter 3 [
    0x00800040u; 0x21000208u; 0x028d0080u; 0x008d00c0u
    0x00800001u; 0x20400208u; 0x008d0100u; 0u
    0x00800028u; 0x20000e00u; 16u; 16u
    0x00800027u; 0x20000000u; 0x0e000000u; 0xffffffb0u
    0x00800001u; 0x20800208u; 0x008d0040u; 0u ]

let reject k =
    match compileGen9Kernel k with
    | Error _ -> ()
    | Ok _ -> failwithf "unexpected Gen9 kernel: %A" k
reject { copy with Stage = Compute (1024, 2, 1) }
reject { copy with SharedBytes = 4096 }
reject (kernel [Instr.Barrier])
reject (kernel [zero; Instr.Extract(1, u, 0, 2)])
reject (kernel [Instr.Const(0, Vec(U32, 2), CVec [CU32 1u])])
reject (kernel [Instr.LoadBuiltin(0, u, Builtin.NumWorkgroupsX)])
reject { kernel [zero; Instr.StoreBuffer(254, 0, 0)] with Buffers = [buf 254] }
let pressure n =
    { kernel [for j in 0..n do yield Instr.Const(j, u, CU32 (uint32 j))
              for j in 1..n do yield Instr.StoreBuffer(1, 0, j)] with NextId = n+1 }
let narrow = compileGen9Kernel (pressure 64) |> ok
equal "high-pressure walker" (8,2,255u) (narrow.Simd,threadsPerGroup (toPackage (pressure 64) narrow),rightMask (toPackage (pressure 64) narrow))
reject (pressure 128)
printfn "Gen9 compiler vectors passed"
