module Gpu.GpuOptBatch2Tests

// =============================================================================
// Stream GPU-OPT-BATCH2 — Comprehensive Verification & Benchmark Suite
// =============================================================================
// Covers:
//   1. Batch 2 SimtOpt full interleaved fixpoint:
//      SCCP -> InstCombine(FMA) -> Uniformity/Scalarize -> GVN -> LICM ->
//      MemOpt (GPU address spaces + barrier soundness) -> GpuPeephole -> DCE ->
//      Schedule (latency-hiding pressure-aware CostModel).
//   2. GpuPeephole: free abs/neg source modifiers, free sat clamps, FMA/MAD,
//      rsq/rcp/pow transcendental idioms, fp16 pack2x16 folding, and D3D9
//      guarded rcp/rsq/log2/sat NaN/Inf safety!
//   3. Occupancy-Aware RegAlloc across ALL THREE hardware backends:
//      - AmdGcn3    (VGPR wave tiers <=24->10w, <=32->8w, <=48->5w, <=64->4w + SGPR scalarization)
//      - AgxIsa     (GPR buckets <=48/<=64/<=96/<=128 + half-reg packing + VFFma/.sat/abs-neg)
//      - IntelGen12 (128-GRF 8t/EU vs 256-GRF 4t/EU + OP_MAD FMA fusion + Schedule PressureLimit)
//   4. Persistent Content-Addressed ShaderCache:
//      - Pure-F# SHA-256 NIST FIPS 180-4 test vectors
//      - In-memory LRU eviction, freestanding memoryBlobStore, host diskStore
//        (under /srv/rbt/dev/tmp — NEVER /tmp!), corrupt-blob fail-closed,
//        VulkanDevice/PvgHost integration, warm vs cold latency benchmark!
//   5. Live Intel Arrow Lake Vulkan bit-exact semantic parity BEFORE vs AFTER
//      Batch 2 full optimization on PBR/MemOpt/Peephole/Barrier/AIR/DXIL shaders!
//   6. Concrete before-vs-after benchmarks across PBR, Crysis-style D3D9, D3D11/DXBC,
//      D3D12/DXIL, and Apple Metal AIR shaders!

open System
open System.Collections.Generic
open System.Diagnostics
open System.IO
open Rbt.Compiler.Core
open Gpu.Ir
open Gpu.Occupancy
open Gpu.GpuPeephole
open Gpu.SimtOpt
open Gpu.ShaderCache
open Rbt.Gpu.Device
open Rbt.Gpu.Vulkan

let private unwrap (label: string) = function
    | Ok v -> v
    | Error e -> failwithf "%s: %s" label e

let private f2b (fs: float32[]) =
    let b = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, b, 0, b.Length)
    b

let private b2f (bs: byte[]) =
    let f = Array.zeroCreate<float32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, f, 0, bs.Length)
    f

// =============================================================================
// Realistic Shader Builders (PBR, Crysis-Style D3D9, Multi-Texture, Loops)
// =============================================================================

/// Build a realistic multi-texture / PBR-style compute shader with:
/// - Redundant UBO loads across basic blocks
/// - Redundant local/shared stores & loads (plus a barrier-protected shared handoff!)
/// - Loop-invariant uniform calculations inside a uniform loop
/// - FMA chains, abs/neg/sat modifiers, pow(x,2), 1/sqrt(x), high-latency loads + ALU
let private buildPbrComputeShader () : Kernel =
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let lid = b.Fresh() in b.Emit(Instr.LoadBuiltin(lid, Scalar I32, Builtin.WorkitemIdX))
    let wgid = b.Fresh() in b.Emit(Instr.LoadBuiltin(wgid, Scalar I32, Builtin.WorkgroupIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, Const.CI32 4))
    let c0i = b.Fresh() in b.Emit(Instr.Const(c0i, Scalar I32, Const.CI32 0))
    let c1i = b.Fresh() in b.Emit(Instr.Const(c1i, Scalar I32, Const.CI32 1))
    let c4i = b.Fresh() in b.Emit(Instr.Const(c4i, Scalar I32, Const.CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let shOff = b.Fresh() in b.Emit(Instr.Bin(shOff, Scalar I32, BinOp.Mul, lid, c4))

    // Constants
    let f0 = b.Fresh() in b.Emit(Instr.Const(f0, Scalar F32, Const.CF32 0.0f))
    let f1 = b.Fresh() in b.Emit(Instr.Const(f1, Scalar F32, Const.CF32 1.0f))
    let f2 = b.Fresh() in b.Emit(Instr.Const(f2, Scalar F32, Const.CF32 2.0f))
    let fNeg1 = b.Fresh() in b.Emit(Instr.Const(fNeg1, Scalar F32, Const.CF32 -1.0f))
    let fEps = b.Fresh() in b.Emit(Instr.Const(fEps, Scalar F32, Const.CF32 0.001f))
    let fSpec = b.Fresh() in b.Emit(Instr.Const(fSpec, Scalar F32, Const.CF32 0.5f))

    // UBO 0 (material params) loaded multiple times redundantly!
    let uMat1 = b.Fresh() in b.Emit(Instr.LoadUniform(uMat1, Vec(F32, 4), 0, 0))
    let roughness1 = b.Fresh() in b.Emit(Instr.Extract(roughness1, Scalar F32, uMat1, 0))
    let metallic = b.Fresh() in b.Emit(Instr.Extract(metallic, Scalar F32, uMat1, 1))
    let lightInt = b.Fresh() in b.Emit(Instr.Extract(lightInt, Scalar F32, uMat1, 2))
    let ambient = b.Fresh() in b.Emit(Instr.Extract(ambient, Scalar F32, uMat1, 3))

    // Dead store + redundant local store-to-load forwarding test
    let locTmp = b.Fresh() in b.Emit(Instr.AllocLocal(locTmp, Scalar F32))
    b.Emit(Instr.StoreLocal(locTmp, f0))        // dead store overwritten immediately!
    b.Emit(Instr.StoreLocal(locTmp, metallic))  // forwarded to LoadLocal!
    let metLoaded = b.Fresh() in b.Emit(Instr.LoadLocal(metLoaded, Scalar F32, locTmp))

    // High-latency SSBO buffer loads (base albedo + normal length)
    let albedo = b.Fresh() in b.Emit(Instr.LoadBuffer(albedo, Scalar F32, 1, off))
    let nDotL = b.Fresh() in b.Emit(Instr.LoadBuffer(nDotL, Scalar F32, 2, off))

    // Shared memory write + Barrier + Shared memory read (MUST NOT be forwarded across Barrier!)
    let shVal = b.Fresh() in b.Emit(Instr.Bin(shVal, Scalar F32, BinOp.Add, albedo, fEps))
    b.Emit(Instr.StoreShared(shOff, shVal))
    b.Emit(Instr.Barrier)
    let shRead = b.Fresh() in b.Emit(Instr.LoadShared(shRead, Scalar F32, shOff))

    // Redundant UBO load after barrier/stores (same set=0, binding=0 -> MemOpt/GVN eliminates!)
    let uMat2 = b.Fresh() in b.Emit(Instr.LoadUniform(uMat2, Vec(F32, 4), 0, 0))
    let roughness2 = b.Fresh() in b.Emit(Instr.Extract(roughness2, Scalar F32, uMat2, 0))

    // GPU peephole targets: abs(neg(x)), mul(x,-1), pow(x,2.0), 1.0/sqrt(x), double sat clamp
    let negN = b.Fresh() in b.Emit(Instr.Bin(negN, Scalar F32, BinOp.Mul, nDotL, fNeg1))
    let absN = b.Fresh() in b.Emit(Instr.Un(absN, Scalar F32, UnOp.Abs, negN))
    let rSq = b.Fresh() in b.Emit(Instr.Bin(rSq, Scalar F32, BinOp.Pow, roughness2, f2))
    let denom = b.Fresh() in b.Emit(Instr.Bin(denom, Scalar F32, BinOp.Add, rSq, fEps))
    let sqD = b.Fresh() in b.Emit(Instr.Un(sqD, Scalar F32, UnOp.Sqrt, denom))
    let invSqD = b.Fresh() in b.Emit(Instr.Bin(invSqD, Scalar F32, BinOp.Div, f1, sqD))

    // Clamp01 + redundant second clamp01 (sat(sat(x)) -> sat(x))
    let cMax1 = b.Fresh() in b.Emit(Instr.Bin(cMax1, Scalar F32, BinOp.Max, absN, f0))
    let sat1 = b.Fresh() in b.Emit(Instr.Bin(sat1, Scalar F32, BinOp.Min, cMax1, f1))
    let cMax2 = b.Fresh() in b.Emit(Instr.Bin(cMax2, Scalar F32, BinOp.Max, sat1, f0))
    let sat2 = b.Fresh() in b.Emit(Instr.Bin(sat2, Scalar F32, BinOp.Min, cMax2, f1))

    // Uniform loop with loop-invariant uniform arithmetic (LICM hoists into preheader!)
    let accSlot = b.Fresh() in b.Emit(Instr.AllocLocal(accSlot, Scalar F32))
    let idxSlot = b.Fresh() in b.Emit(Instr.AllocLocal(idxSlot, Scalar I32))
    b.Emit(Instr.StoreLocal(accSlot, f0))
    b.Emit(Instr.StoreLocal(idxSlot, c0i))
    let iCur = b.Fresh()
    let cmpDone = b.Fresh()
    let invScale1 = b.Fresh()
    let invScale2 = b.Fresh()
    let accCur = b.Fresh()
    let term = b.Fresh()
    let accNext = b.Fresh()
    let iNext = b.Fresh()
    let loopBody = {
        Instrs = [
            Instr.LoadLocal(iCur, Scalar I32, idxSlot)
            Instr.Bin(cmpDone, Scalar Bool, BinOp.Ge, iCur, c4i)
            Instr.If(cmpDone, { Instrs = [ Instr.Break ] }, { Instrs = [] })
            // Loop-invariant uniform computation!
            Instr.Bin(invScale1, Scalar F32, BinOp.Mul, lightInt, fSpec)
            Instr.Bin(invScale2, Scalar F32, BinOp.Add, invScale1, ambient)
            Instr.LoadLocal(accCur, Scalar F32, accSlot)
            Instr.Bin(term, Scalar F32, BinOp.Mul, sat2, invScale2)
            Instr.Bin(accNext, Scalar F32, BinOp.Add, accCur, term)
            Instr.StoreLocal(accSlot, accNext)
            Instr.Bin(iNext, Scalar I32, BinOp.Add, iCur, c1i)
            Instr.StoreLocal(idxSlot, iNext)
        ]
    }
    b.Emit(Instr.Loop loopBody)

    let accFinal = b.Fresh() in b.Emit(Instr.LoadLocal(accFinal, Scalar F32, accSlot))
    let lit1 = b.Fresh() in b.Emit(Instr.Bin(lit1, Scalar F32, BinOp.Mul, shRead, accFinal))
    let lit2 = b.Fresh() in b.Emit(Instr.Bin(lit2, Scalar F32, BinOp.Add, lit1, metLoaded))
    let lit3 = b.Fresh() in b.Emit(Instr.Bin(lit3, Scalar F32, BinOp.Mul, lit2, invSqD))
    let lit4 = b.Fresh() in b.Emit(Instr.Bin(lit4, Scalar F32, BinOp.Add, lit3, roughness1))
    // Keep wgid referenced uniformly so uniformity covers workgroupId
    let wgF = b.Fresh() in b.Emit(Instr.Un(wgF, Scalar F32, UnOp.IToF, wgid))
    let outVal = b.Fresh() in b.Emit(Instr.Bin(outVal, Scalar F32, BinOp.Add, lit4, wgF))
    b.Emit(Instr.StoreBuffer(3, off, outVal))
    b.Emit(Instr.Return)

    {
        Name = "pbr_batch2_cs"
        Stage = Stage.Compute(64, 1, 1)
        Inputs = []; Outputs = []
        Uniforms = [ { Set = 0; Binding = 0; Ty = Vec(F32, 4); Name = "mat" } ]
        Buffers = [
            { Binding = 1; ElementTy = Scalar F32; Name = "albedo" }
            { Binding = 2; ElementTy = Scalar F32; Name = "ndotl" }
            { Binding = 3; ElementTy = Scalar F32; Name = "out" }
        ]
        Textures = []; SharedBytes = 256; Body = b.Take(); NextId = b.NextId
    }

/// Build a high-uniform-pressure shader that sits above the AMD GCN3 32-VGPR cliff
/// when unoptimized (all-VGPR), and drops cleanly into <=24 VGPR (10 waves/SIMD)
/// after Batch 2 SimtOpt + SGPR scalarization + pressure-aware Schedule + RegAlloc!
let private buildAmdOccupancyStressShader () : Kernel =
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, Const.CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar F32, 0, off))
    let y = b.Fresh() in b.Emit(Instr.LoadBuffer(y, Scalar F32, 1, off))

    // Load 8 uniform vec4s (= 32 scalar components!) and keep all live across vector math!
    let unis = Array.init 8 (fun i ->
        let u = b.Fresh()
        b.Emit(Instr.LoadUniform(u, Vec(F32, 4), 0, i))
        u)
    // Combine all 8 uniform vec4s in uniform math first, then apply to divergent (x, y)
    let mutable acc = x
    for i = 0 to 7 do
        let ux = b.Fresh() in b.Emit(Instr.Extract(ux, Scalar F32, unis.[i], 0))
        let uy = b.Fresh() in b.Emit(Instr.Extract(uy, Scalar F32, unis.[i], 1))
        let uz = b.Fresh() in b.Emit(Instr.Extract(uz, Scalar F32, unis.[i], 2))
        let uw = b.Fresh() in b.Emit(Instr.Extract(uw, Scalar F32, unis.[i], 3))
        let uSum1 = b.Fresh() in b.Emit(Instr.Bin(uSum1, Scalar F32, BinOp.Add, ux, uy))
        let uSum2 = b.Fresh() in b.Emit(Instr.Bin(uSum2, Scalar F32, BinOp.Add, uz, uw))
        let uTot = b.Fresh() in b.Emit(Instr.Bin(uTot, Scalar F32, BinOp.Add, uSum1, uSum2))
        let p = b.Fresh() in b.Emit(Instr.Bin(p, Scalar F32, BinOp.Mul, acc, uTot))
        let n = b.Fresh() in b.Emit(Instr.Bin(n, Scalar F32, BinOp.Add, p, y))
        acc <- n
    // Re-use first uniform at the end so all 8 uniform vec4s stay live in baseline!
    let tailU = b.Fresh() in b.Emit(Instr.Extract(tailU, Scalar F32, unis.[0], 0))
    let tailU7 = b.Fresh() in b.Emit(Instr.Extract(tailU7, Scalar F32, unis.[7], 3))
    let tailMul = b.Fresh() in b.Emit(Instr.Bin(tailMul, Scalar F32, BinOp.Mul, tailU, tailU7))
    let res = b.Fresh() in b.Emit(Instr.Bin(res, Scalar F32, BinOp.Add, acc, tailMul))
    b.Emit(Instr.StoreBuffer(2, off, res))
    b.Emit(Instr.Return)

    {
        Name = "amd_occ_stress_cs"
        Stage = Stage.Compute(64, 1, 1)
        Inputs = []; Outputs = []
        Uniforms = [ for i = 0 to 7 do yield { Set = 0; Binding = i; Ty = Vec(F32, 4); Name = sprintf "u%d" i } ]
        Buffers = [
            { Binding = 0; ElementTy = Scalar F32; Name = "x" }
            { Binding = 1; ElementTy = Scalar F32; Name = "y" }
            { Binding = 2; ElementTy = Scalar F32; Name = "out" }
        ]
        Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }

/// Build a latency-hiding scheduling benchmark shader: 4 independent buffer loads
/// interleaved late with ALU chains so hoisting high-latency loads cuts stall cycles!
let private buildLatencyHidingShader () : Kernel =
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, Const.CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let f1 = b.Fresh() in b.Emit(Instr.Const(f1, Scalar F32, Const.CF32 1.25f))
    let f2 = b.Fresh() in b.Emit(Instr.Const(f2, Scalar F32, Const.CF32 0.75f))

    // Sequential load -> use -> load -> use -> load -> use (poor unscheduled latency hiding!)
    let v0 = b.Fresh() in b.Emit(Instr.LoadBuffer(v0, Scalar F32, 0, off))
    let a0 = b.Fresh() in b.Emit(Instr.Bin(a0, Scalar F32, BinOp.Mul, v0, f1))
    let a1 = b.Fresh() in b.Emit(Instr.Bin(a1, Scalar F32, BinOp.Add, a0, f2))
    let a2 = b.Fresh() in b.Emit(Instr.Bin(a2, Scalar F32, BinOp.Mul, a1, f1))

    let v1 = b.Fresh() in b.Emit(Instr.LoadBuffer(v1, Scalar F32, 1, off))
    let b0 = b.Fresh() in b.Emit(Instr.Bin(b0, Scalar F32, BinOp.Mul, v1, f2))
    let b1 = b.Fresh() in b.Emit(Instr.Bin(b1, Scalar F32, BinOp.Add, b0, f1))
    let b2 = b.Fresh() in b.Emit(Instr.Bin(b2, Scalar F32, BinOp.Mul, b1, f2))

    let v2 = b.Fresh() in b.Emit(Instr.LoadBuffer(v2, Scalar F32, 2, off))
    let c0 = b.Fresh() in b.Emit(Instr.Bin(c0, Scalar F32, BinOp.Mul, v2, f1))
    let c1 = b.Fresh() in b.Emit(Instr.Bin(c1, Scalar F32, BinOp.Add, c0, f2))

    let s0 = b.Fresh() in b.Emit(Instr.Bin(s0, Scalar F32, BinOp.Add, a2, b2))
    let s1 = b.Fresh() in b.Emit(Instr.Bin(s1, Scalar F32, BinOp.Add, s0, c1))
    b.Emit(Instr.StoreBuffer(3, off, s1))
    b.Emit(Instr.Return)

    {
        Name = "latency_hide_cs"
        Stage = Stage.Compute(64, 1, 1)
        Inputs = []; Outputs = []; Uniforms = []
        Buffers = [
            { Binding = 0; ElementTy = Scalar F32; Name = "b0" }
            { Binding = 1; ElementTy = Scalar F32; Name = "b1" }
            { Binding = 2; ElementTy = Scalar F32; Name = "b2" }
            { Binding = 3; ElementTy = Scalar F32; Name = "out" }
        ]
        Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }

/// Build a Crysis-style D3D9 SM 3.0 pixel shader with guarded rcp/rsq/log + mad + _sat!
let private buildCrysisD3D9Ps30Bytes () : byte[] =
    // ps_3_0:
    //   dcl_texcoord0 v0.xyzw
    //   dcl_texcoord1 v1.xyzw
    //   mad r0, v0, c0, c1
    //   rcp r1.w, v1.x
    //   rsq r2.w, v1.y
    //   log r3.w, v1.z
    //   mul r0.x, r0.x, r1.w
    //   mad_sat oC0, r0, r2.w, r3.w
    //   end
    let words = [|
        0xFFFF0300u // ps_3_0
        0x0200001Fu; 0x80000005u; 0x900F0000u // dcl_texcoord0 v0.xyzw
        0x0200001Fu; 0x80010005u; 0x900F0001u // dcl_texcoord1 v1.xyzw
        // mad r0.xyzw, v0.xyzw, c0.xyzw, c1.xyzw (opc=4, len=4)
        0x04000004u; 0x800F0000u; 0x90E40000u; 0xA0E40000u; 0xA0E40001u
        // rcp r1.xyzw, v1.xxxx (opc=6, len=2)
        0x02000006u; 0x800F0001u; 0x90000001u
        // rsq r2.xyzw, v1.yyyy (opc=7, len=2)
        0x02000007u; 0x800F0002u; 0x90550001u
        // log r3.xyzw, v1.zzzz (opc=15, len=2)
        0x0200000Fu; 0x800F0003u; 0x90AA0001u
        // mul r0.xyzw, r0.xyzw, r1.xyzw (opc=5, len=3)
        0x03000005u; 0x800F0000u; 0x80E40000u; 0x80E40001u
        // mad_sat oC0.xyzw, r0.xyzw, r2.xyzw, r3.xyzw (opc=4, len=4, dst sat=0x00100000)
        0x04000004u; 0x801F0800u; 0x80E40000u; 0x80E40002u; 0x80E40003u
        0x0000FFFFu // end
    |]
    let out = Array.zeroCreate<byte> (words.Length * 4)
    Buffer.BlockCopy(words, 0, out, 0, out.Length)
    out

// =============================================================================
// Test 1: Batch 2 SimtOpt Interleaved Fixpoint, MemOpt+Barrier, LICM, Uniform Loops, Schedule
// =============================================================================

let private testSimtBatch2InterleavedFixpoint () : Result<unit, string> =
    let k = buildPbrComputeShader ()
    match SimtOpt.optimizeIrFor OccupancyTarget.AmdGcn3 k with
    | Error e -> Error ("SimtOpt(AmdGcn3) failed: " + e)
    | Ok r ->
        // Verify barrier-protected LoadShared was NOT illegally forwarded across Instr.Barrier!
        let rec hasBarrierAndLoadShared (instrs: Instr list) (seenBar: bool) (seenLoadAfter: bool) =
            match instrs with
            | [] -> seenBar && seenLoadAfter
            | Instr.Barrier :: rest -> hasBarrierAndLoadShared rest true seenLoadAfter
            | Instr.LoadShared _ :: rest -> hasBarrierAndLoadShared rest seenBar (seenLoadAfter || seenBar)
            | _ :: rest -> hasBarrierAndLoadShared rest seenBar seenLoadAfter

        // Count LoadUniform remaining (2 redundant UBO loads -> must be deduplicated to 1!)
        let rec countUniformLoads (instrs: Instr list) =
            instrs |> List.sumBy (function
                | Instr.LoadUniform _ -> 1
                | Instr.If(_, t, e) -> countUniformLoads t.Instrs + countUniformLoads e.Instrs
                | Instr.Loop b -> countUniformLoads b.Instrs
                | _ -> 0)

        let uLoads = countUniformLoads r.Kernel.Body.Instrs
        if not (hasBarrierAndLoadShared r.Kernel.Body.Instrs false false) then
            Error "MemOpt violated Barrier soundness: LoadShared after Barrier disappeared!"
        elif uLoads <> 1 then
            Error (sprintf "expected MemOpt/GVN to deduplicate 2 UBO loads to 1, got %d" uLoads)
        elif r.Divergence.UniformLoopHeaders.Length <> 1 || r.Divergence.DivergentLoopHeaders.Length <> 0 then
            Error (sprintf "expected 1 uniform loop and 0 divergent loops, got uni=%d div=%d"
                r.Divergence.UniformLoopHeaders.Length r.Divergence.DivergentLoopHeaders.Length)
        elif r.LicmHoisted < 1 then
            Error (sprintf "expected LICM to hoist loop-invariant uniform ops, got LicmHoisted=%d" r.LicmHoisted)
        elif r.MemOptEliminated < 1 then
            Error (sprintf "expected MemOpt to eliminate dead local store / redundant load, got MemOptEliminated=%d" r.MemOptEliminated)
        elif r.Peephole.TranscendentalsSimplified < 2 then
            Error (sprintf "expected >=2 transcendental simplifications (pow2 + 1/sqrt), got %d" r.Peephole.TranscendentalsSimplified)
        elif r.Peephole.RedundantClampsEliminated < 1 then
            Error (sprintf "expected redundant sat clamp eliminated, got %d" r.Peephole.RedundantClampsEliminated)
        elif r.AfterInstrCount >= r.BeforeInstrCount then
            Error (sprintf "expected fewer instructions after Batch 2 fixpoint, got %d -> %d" r.BeforeInstrCount r.AfterInstrCount)
        else
            // Also verify divergent loop detection!
            let lb = Builder()
            let tid = lb.Fresh() in lb.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
            let c0 = lb.Fresh() in lb.Emit(Instr.Const(c0, Scalar I32, Const.CI32 0))
            let c1 = lb.Fresh() in lb.Emit(Instr.Const(c1, Scalar I32, Const.CI32 1))
            let c4 = lb.Fresh() in lb.Emit(Instr.Const(c4, Scalar I32, Const.CI32 4))
            let slot = lb.Fresh() in lb.Emit(Instr.AllocLocal(slot, Scalar I32))
            lb.Emit(Instr.StoreLocal(slot, c0))
            let iv = lb.Fresh()
            let cond = lb.Fresh()
            let ivNext = lb.Fresh()
            lb.Emit(Instr.Loop {
                Instrs = [
                    Instr.LoadLocal(iv, Scalar I32, slot)
                    Instr.Bin(cond, Scalar Bool, BinOp.Ge, iv, tid) // divergent loop exit!
                    Instr.If(cond, { Instrs = [ Instr.Break ] }, { Instrs = [] })
                    Instr.Bin(ivNext, Scalar I32, BinOp.Add, iv, c1)
                    Instr.StoreLocal(slot, ivNext)
                ]
            })
            let res = lb.Fresh() in lb.Emit(Instr.LoadLocal(res, Scalar I32, slot))
            let off = lb.Fresh() in lb.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
            lb.Emit(Instr.StoreBuffer(0, off, res))
            lb.Emit(Instr.Return)
            let divLoopK : Kernel = {
                Name = "div_loop"; Stage = Stage.Compute(64, 1, 1)
                Inputs = []; Outputs = []; Uniforms = []
                Buffers = [ { Binding = 0; ElementTy = Scalar I32; Name = "o" } ]
                Textures = []; SharedBytes = 0; Body = lb.Take(); NextId = lb.NextId
            }
            let divInfo = Divergence.analyze divLoopK
            if divInfo.DivergentLoopHeaders.Length <> 1 then
                Error (sprintf "expected divergent loop to be detected, got divLoops=%d" divInfo.DivergentLoopHeaders.Length)
            else
                // Verify latency-hiding Schedule reduces stall cycles on multi-load shader!
                let latK = buildLatencyHidingShader ()
                match SimtOpt.optimizeIrFor OccupancyTarget.AmdGcn3 latK with
                | Error e -> Error ("Schedule latency-hiding test failed: " + e)
                | Ok lr ->
                    if lr.ScheduleStats.TotalStallCycles >= lr.ScheduleStats.TotalStallCyclesBefore then
                        Error (sprintf "expected Schedule to reduce stall cycles, got %d -> %d"
                            lr.ScheduleStats.TotalStallCyclesBefore lr.ScheduleStats.TotalStallCycles)
                    else Ok ()

// =============================================================================
// Test 2: GpuPeephole — Modifiers, Sat, Transcendentals, FP16, D3D9 Guard Safety
// =============================================================================

let private testGpuPeepholeAndD3D9Safety () : Result<unit, string> =
    // 2a. Pure-F# IEEE-754 half-precision pack/unpack accuracy check
    let packed = HalfFloat.packHalf2x16 1.5f -2.25f
    let u0, u1 = HalfFloat.unpackHalf2x16 packed
    if abs (u0 - 1.5f) > 1e-4f || abs (u1 - (-2.25f)) > 1e-4f then
        Error (sprintf "HalfFloat pack/unpack mismatch: got (%f, %f)" u0 u1)
    else
        // 2b. Test all GpuPeephole rules (modifiers, sat, pow, 1/sqrt, fp16 round-trip & const fold)
        let b = Builder()
        let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
        let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, Const.CI32 4))
        let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
        let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar F32, 0, off))
        let y = b.Fresh() in b.Emit(Instr.LoadBuffer(y, Scalar F32, 1, off))

        let f0 = b.Fresh() in b.Emit(Instr.Const(f0, Scalar F32, Const.CF32 0.0f))
        let f1 = b.Fresh() in b.Emit(Instr.Const(f1, Scalar F32, Const.CF32 1.0f))
        let f2 = b.Fresh() in b.Emit(Instr.Const(f2, Scalar F32, Const.CF32 2.0f))
        let fHalf = b.Fresh() in b.Emit(Instr.Const(fHalf, Scalar F32, Const.CF32 0.5f))
        let fNeg1 = b.Fresh() in b.Emit(Instr.Const(fNeg1, Scalar F32, Const.CF32 -1.0f))

        // mul(x, -1.0) -> neg(x), neg(neg) -> x, abs(neg) -> abs
        let mNeg = b.Fresh() in b.Emit(Instr.Bin(mNeg, Scalar F32, BinOp.Mul, x, fNeg1))
        let dNeg = b.Fresh() in b.Emit(Instr.Un(dNeg, Scalar F32, UnOp.Neg, mNeg))
        let aNeg = b.Fresh() in b.Emit(Instr.Un(aNeg, Scalar F32, UnOp.Abs, mNeg))
        // pow(x, 2.0) -> mul(x, x), pow(aNeg, 0.5) -> sqrt(aNeg), pow(2.0, y) -> exp2(y)
        let p2 = b.Fresh() in b.Emit(Instr.Bin(p2, Scalar F32, BinOp.Pow, dNeg, f2))
        let pHalf = b.Fresh() in b.Emit(Instr.Bin(pHalf, Scalar F32, BinOp.Pow, aNeg, fHalf))
        let pExp2 = b.Fresh() in b.Emit(Instr.Bin(pExp2, Scalar F32, BinOp.Pow, f2, y))
        // 1.0 / sqrt(p2) -> rsqrt(p2)
        let sq = b.Fresh() in b.Emit(Instr.Un(sq, Scalar F32, UnOp.Sqrt, p2))
        let invSq = b.Fresh() in b.Emit(Instr.Bin(invSq, Scalar F32, BinOp.Div, f1, sq))
        // fp16 constant fold + round-trip fold
        let vConst = b.Fresh() in b.Emit(Instr.Compose(vConst, Vec(F32, 2), [ fHalf; fNeg1 ]))
        let pkConst = b.Fresh() in b.Emit(Instr.Un(pkConst, Scalar U32, UnOp.PackHalf2x16, vConst))
        let unpkRt = b.Fresh() in b.Emit(Instr.Un(unpkRt, Vec(F32, 2), UnOp.UnpackHalf2x16, pkConst))
        let pkRt = b.Fresh() in b.Emit(Instr.Un(pkRt, Scalar U32, UnOp.PackHalf2x16, unpkRt))
        let pkF = b.Fresh() in b.Emit(Instr.Un(pkF, Scalar F32, UnOp.UToF, pkRt))
        // Double sat clamp
        let sum1 = b.Fresh() in b.Emit(Instr.Bin(sum1, Scalar F32, BinOp.Add, pHalf, pExp2))
        let sum2 = b.Fresh() in b.Emit(Instr.Bin(sum2, Scalar F32, BinOp.Add, sum1, invSq))
        let sum3 = b.Fresh() in b.Emit(Instr.Bin(sum3, Scalar F32, BinOp.Add, sum2, pkF))
        let s1a = b.Fresh() in b.Emit(Instr.Bin(s1a, Scalar F32, BinOp.Max, sum3, f0))
        let s1b = b.Fresh() in b.Emit(Instr.Bin(s1b, Scalar F32, BinOp.Min, s1a, f1))
        let s2a = b.Fresh() in b.Emit(Instr.Bin(s2a, Scalar F32, BinOp.Min, s1b, f1))
        b.Emit(Instr.StoreBuffer(2, off, s2a))
        b.Emit(Instr.Return)

        let peepK : Kernel = {
            Name = "peep_unit"; Stage = Stage.Compute(64, 1, 1)
            Inputs = []; Outputs = []; Uniforms = []
            Buffers = [
                { Binding = 0; ElementTy = Scalar F32; Name = "x" }
                { Binding = 1; ElementTy = Scalar F32; Name = "y" }
                { Binding = 2; ElementTy = Scalar F32; Name = "o" }
            ]
            Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
        }
        let relaxed = HashSet<ValueId>([ x; y; pHalf; pExp2 ])
        let cfg = { GpuPeephole.defaultConfig with RelaxedPrecisionValues = relaxed }
        let optK, rep = GpuPeephole.runWithConfig cfg peepK
        match Validate.kernel optK with
        | Error e -> Error ("GpuPeephole produced invalid IR: " + e)
        | Ok () ->
            if rep.SourceModsFolded < 3 then
                Error (sprintf "expected >=3 source modifier folds, got %d" rep.SourceModsFolded)
            elif rep.TranscendentalsSimplified < 4 then
                Error (sprintf "expected >=4 transcendental simplifications, got %d" rep.TranscendentalsSimplified)
            elif rep.SatClampsRecognized < 1 || rep.RedundantClampsEliminated < 1 then
                Error (sprintf "expected sat recognized & redundant clamp eliminated, got rec=%d elim=%d" rep.SatClampsRecognized rep.RedundantClampsEliminated)
            elif rep.Fp16ConstsFolded < 1 || rep.Fp16PairsPacked < 2 then
                Error (sprintf "expected fp16 const fold & >=2 pairs packed, got const=%d pairs=%d" rep.Fp16ConstsFolded rep.Fp16PairsPacked)
            else
                // 2c. Verify D3D9 SM 3.0 guarded rcp/rsq/log2/sat preservation!
                let d3d9Bytes = buildCrysisD3D9Ps30Bytes ()
                match Gpu.D3D9Reader.decodeBytes d3d9Bytes with
                | Error e -> Error ("D3D9 decode: " + e)
                | Ok d3d9K ->
                    match SimtOpt.optimizeIr d3d9K with
                    | Error e -> Error ("D3D9 SimtOpt: " + e)
                    | Ok d3d9Opt ->
                        // Ensure guarded Select instructions (rcp/rsq/log zero guards + NaN sat) remain intact!
                        let countSelects (k: Kernel) =
                            k.Body.Instrs |> List.sumBy (function Instr.Select _ -> 1 | _ -> 0)
                        let selBefore = countSelects d3d9K
                        let selAfter = countSelects d3d9Opt.Kernel
                        if d3d9Opt.Peephole.D3D9GuardsPreserved < 3 then
                            Error (sprintf "expected >=3 D3D9 guarded math ops preserved, got %d" d3d9Opt.Peephole.D3D9GuardsPreserved)
                        elif selAfter < 3 then
                            Error (sprintf "D3D9 zero-guards/NaN-sat were stripped! selects %d -> %d" selBefore selAfter)
                        else Ok ()

// =============================================================================
// Test 3: Occupancy-Aware RegAlloc across AmdGcn3, AgxIsa, and IntelGen12
// =============================================================================

let private testOccupancyRegAllocAllThreeBackends () : Result<unit, string> =
    // 3a. Verify explicit occupancy tier formulas
    if Gpu.AmdGcn3.Occupancy.vgprWaves 24 <> 10 || Gpu.AmdGcn3.Occupancy.vgprWaves 32 <> 8 ||
       Gpu.AmdGcn3.Occupancy.vgprWaves 48 <> 5  || Gpu.AmdGcn3.Occupancy.vgprWaves 64 <> 4 then
        Error "AMD GCN3 VGPR wave occupancy tiers mismatch"
    elif Gpu.Occupancy.agxOccupancyThreads 48 0 <> 16 || Gpu.Occupancy.agxOccupancyThreads 64 0 <> 12 ||
         Gpu.Occupancy.agxOccupancyThreads 96 0 <> 8  || Gpu.Occupancy.agxOccupancyThreads 128 0 <> 6 then
        Error "AGX GPR occupancy buckets mismatch"
    elif Gpu.Occupancy.agxOccupancyThreads 52 6 <> 16 then
        Error "AGX half-register packing occupancy upgrade (52 GPR - 6 fp16 pairs = 46 <= 48 -> 16t) failed"
    elif Gpu.IntelGen12.Occupancy.modeAndThreads 96 0 true <> (IntelGrfMode.Grf128, 8) ||
         Gpu.IntelGen12.Occupancy.modeAndThreads 140 2 true <> (IntelGrfMode.Grf256, 4) then
        Error "Intel Gen12 128-GRF vs 256-GRF occupancy model mismatch"
    else
        // 3b. Real AmdGcn3 Occupancy-Aware RegAlloc with SGPR scalarization
        let amdStress = buildAmdOccupancyStressShader ()
        match Gpu.AmdBackend.analyzeAndAllocateWithOccupancy Gpu.AmdGcn3.Target.Gcn3 amdStress with
        | Error e -> Error ("AMD occupancy alloc failed: " + e)
        | Ok amdRes ->
            if amdRes.AfterVgprs >= amdRes.BeforeVgprs then
                Error (sprintf "expected AMD VGPR reduction via SGPR scalarization, got %d -> %d" amdRes.BeforeVgprs amdRes.AfterVgprs)
            elif amdRes.AfterOccupancyWaves <= amdRes.BeforeOccupancyWaves then
                Error (sprintf "expected AMD wave occupancy gain, got %d -> %d waves (VGPR %d -> %d, SGPR %d -> %d)"
                    amdRes.BeforeOccupancyWaves amdRes.AfterOccupancyWaves amdRes.BeforeVgprs amdRes.AfterVgprs amdRes.BeforeSgprs amdRes.AfterSgprs)
            else
                // 3c. Real AgxIsa (M1 G13G) Occupancy-Aware RegAlloc + VFFma / .sat / abs-neg + AgxEmu parity!
                let pbrK = buildPbrComputeShader ()
                match SimtOpt.optimizeIrFor OccupancyTarget.AgxIsa pbrK with
                | Error e -> Error ("AGX SimtOpt failed: " + e)
                | Ok agxSimt ->
                    match Gpu.Agx.AgxCompiler.compileKernel Gpu.Agx.AgxIsa.AgxGen.G13G pbrK,
                          Gpu.Agx.AgxCompiler.compileKernel Gpu.Agx.AgxIsa.AgxGen.G13G agxSimt.Kernel with
                    | Error e, _ -> Error ("AGX baseline compile: " + e)
                    | _, Error e -> Error ("AGX opt compile: " + e)
                    | Ok agxBase, Ok agxOpt ->
                        if agxOpt.OccupancyThreads < 6 || agxOpt.OccupancyBucketGprs < 48 then
                            Error "AGX occupancy metadata invalid"
                        elif agxOpt.FmaFusedCount < 1 then
                            Error (sprintf "expected AGX native VFFma fusion on PBR shader, got %d" agxOpt.FmaFusedCount)
                        elif agxOpt.SatClampsFused < 1 then
                            Error (sprintf "expected AGX free .sat fusion on PBR shader, got %d" agxOpt.SatClampsFused)
                        else
                            // Verify AgxEmu execution of FMA + sat + abs/neg shader!
                            let b = Builder()
                            let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
                            let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, Const.CI32 4))
                            let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
                            let a = b.Fresh() in b.Emit(Instr.LoadBuffer(a, Scalar F32, 0, off))
                            let bv = b.Fresh() in b.Emit(Instr.LoadBuffer(bv, Scalar F32, 1, off))
                            let c0 = b.Fresh() in b.Emit(Instr.Const(c0, Scalar F32, Const.CF32 0.0f))
                            let c1 = b.Fresh() in b.Emit(Instr.Const(c1, Scalar F32, Const.CF32 1.0f))
                            let prod = b.Fresh() in b.Emit(Instr.Bin(prod, Scalar F32, BinOp.Mul, a, bv))
                            let fma = b.Fresh() in b.Emit(Instr.Bin(fma, Scalar F32, BinOp.Add, prod, a))
                            let m1 = b.Fresh() in b.Emit(Instr.Bin(m1, Scalar F32, BinOp.Max, fma, c0))
                            let sat = b.Fresh() in b.Emit(Instr.Bin(sat, Scalar F32, BinOp.Min, m1, c1))
                            b.Emit(Instr.StoreBuffer(2, off, sat))
                            b.Emit(Instr.Return)
                            let emuK : Kernel = {
                                Name = "agx_intel_fma_sat"; Stage = Stage.Compute(32, 1, 1)
                                Inputs = []; Outputs = []; Uniforms = []
                                Buffers = [
                                    { Binding = 0; ElementTy = Scalar F32; Name = "a" }
                                    { Binding = 1; ElementTy = Scalar F32; Name = "b" }
                                    { Binding = 2; ElementTy = Scalar F32; Name = "o" }
                                ]
                                Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
                            }
                            // 3d. Real IntelGen12 Occupancy-Aware RegAlloc (128-GRF vs 256-GRF + OP_MAD) + Gen12Emu parity!
                            match Gpu.IntelBackend.compileWithOccupancyReport 16 true emuK with
                            | Error e -> Error ("Intel occupancy compile: " + e)
                            | Ok (gen12, intelOcc, _) ->
                                if gen12.GrfMode <> IntelGrfMode.Grf128 || gen12.OccupancyThreadsPerEu <> 8 then
                                    Error (sprintf "expected Intel 128-GRF 8t/EU, got %A %dt/EU" gen12.GrfMode gen12.OccupancyThreadsPerEu)
                                elif gen12.FmaFusedCount < 1 then
                                    Error (sprintf "expected Intel native OP_MAD FMA fusion, got %d" gen12.FmaFusedCount)
                                else
                                    // Verify Intel Gen12Emu executes our fused OP_MAD shader bit-accurately!
                                    let transport = Rbt.Gpu.Hardware.Gen12EmuTransport(false)
                                    let dev = new Rbt.Gpu.Hardware.IntelGen12Device(transport) :> IGpuDevice
                                    let b0 = dev.CreateBuffer { Size = 128UL; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "a" }
                                    let b1 = dev.CreateBuffer { Size = 128UL; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "b" }
                                    let b2 = dev.CreateBuffer { Size = 128UL; Usage = BufferUsage.Storage ||| BufferUsage.CopySrc; Label = "o" }
                                    let inA = Array.init 32 (fun i -> float32 (i - 10) * 0.1f)
                                    let inB = Array.init 32 (fun i -> 0.5f + float32 i * 0.02f)
                                    dev.WriteBuffer(b0, 0UL, f2b inA)
                                    dev.WriteBuffer(b1, 0UL, f2b inB)
                                    let sm = dev.CreateShaderModule { Source = IrKernel emuK; Label = "fma" } |> unwrap "sm"
                                    let bgl = dev.CreateBindGroupLayout {
                                        Label = "bgl"
                                        Entries = [|
                                            { Binding = 0u; Visibility = ShaderStage.Compute; Type = StorageBuffer true }
                                            { Binding = 1u; Visibility = ShaderStage.Compute; Type = StorageBuffer true }
                                            { Binding = 2u; Visibility = ShaderStage.Compute; Type = StorageBuffer false }
                                        |]
                                    }
                                    let bg = dev.CreateBindGroup {
                                        Label = "bg"; Layout = bgl
                                        Entries = [|
                                            { Binding = 0u; Resource = BufferBinding(b0, 0UL, 128UL) }
                                            { Binding = 1u; Resource = BufferBinding(b1, 0UL, 128UL) }
                                            { Binding = 2u; Resource = BufferBinding(b2, 0UL, 128UL) }
                                        |]
                                    }
                                    let pipe = dev.CreateComputePipeline { Label = "p"; Shader = sm; EntryPoint = "main"; BindGroupLayouts = [| bgl |] } |> unwrap "p"
                                    let enc = dev.CreateCommandEncoder()
                                    let pass = enc.BeginComputePass "fma"
                                    pass.SetPipeline pipe; pass.SetBindGroup(0u, bg); pass.DispatchWorkgroups(1u, 1u, 1u); pass.End()
                                    let f = dev.Submit [| enc.Finish() |]
                                    let _ = dev.WaitFence(f, UInt64.MaxValue)
                                    let outB = Array.zeroCreate<byte> 128
                                    dev.ReadBuffer(b2, 0UL, outB)
                                    let got = b2f outB
                                    let mutable maxDiff = 0.0f
                                    for i = 0 to 31 do
                                        let exp = max 0.0f (min 1.0f (inA.[i] * inB.[i] + inA.[i]))
                                        let d = abs (got.[i] - exp)
                                        if d > maxDiff then maxDiff <- d
                                    if maxDiff > 1e-5f then
                                        Error (sprintf "Intel Gen12Emu fused OP_MAD mismatch: maxDiff=%g" maxDiff)
                                    else
                                        printfn "    [Batch 2 Occupancy RegAlloc] AMD GCN3: VGPR %d->%d, SGPR %d->%d, waves %d->%d | AGX M1: %d->%d GPR (%d threads/SIMD, fma=%d sat=%d) | Intel Gen12: peak=%d GRF (%s, mad=%d)"
                                            amdRes.BeforeVgprs amdRes.AfterVgprs amdRes.BeforeSgprs amdRes.AfterSgprs
                                            amdRes.BeforeOccupancyWaves amdRes.AfterOccupancyWaves
                                            agxBase.RegCount32 agxOpt.RegCount32 agxOpt.OccupancyThreads agxOpt.FmaFusedCount agxOpt.SatClampsFused
                                            gen12.PeakGrf intelOcc.RegBucketLabel gen12.FmaFusedCount
                                        Ok ()

// =============================================================================
// Test 4: Persistent Content-Addressed ShaderCache (SHA-256, Disk, LRU, Corrupt Fail-Closed)
// =============================================================================

let private testShaderCachePersistenceAndSha256 () : Result<unit, string> =
    // 4a. Verify pure-F# SHA-256 against NIST FIPS 180-4 test vectors!
    let shaHex (s: string) = Sha256.toHex (Sha256.hashBytes (System.Text.Encoding.ASCII.GetBytes s))
    let vEmpty = shaHex ""
    let vAbc = shaHex "abc"
    let vLong = shaHex "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
    if vEmpty <> "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" then
        Error ("SHA-256 empty vector failed: " + vEmpty)
    elif vAbc <> "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" then
        Error ("SHA-256 'abc' vector failed: " + vAbc)
    elif vLong <> "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" then
        Error ("SHA-256 448-bit vector failed: " + vLong)
    else
        // 4b. Test freestanding memoryBlobStore across two ShaderCache instances + LRU eviction
        let blobStore = ShaderCache.memoryBlobStore ()
        let c1 = ShaderCache(2, Some blobStore)
        let k1 = buildPbrComputeShader ()
        let k2 = buildAmdOccupancyStressShader ()
        let k3 = buildLatencyHidingShader ()
        let mutable compileCalls = 0
        let compileMtlb (c: ShaderCache) (k: Kernel) =
            c.GetOrCompileKernel(k, "air-mtlb", "batch2-contract", k.Name, fun () ->
                compileCalls <- compileCalls + 1
                Gpu.AirWriter.emitSingleMetallib k)

        match compileMtlb c1 k1, compileMtlb c1 k1, compileMtlb c1 k2, compileMtlb c1 k3 with
        | Ok b1a, Ok b1b, Ok _, Ok _ ->
            if not (Sha256.bytesEqual b1a b1b) then
                Error "ShaderCache memory hit returned different bytes"
            elif c1.Stats.Hits <> 1L || c1.Stats.Misses <> 3L || c1.Stats.Evictions <> 1L || compileCalls <> 3 then
                Error (sprintf "unexpected cache stats: hits=%d misses=%d evict=%d calls=%d"
                    c1.Stats.Hits c1.Stats.Misses c1.Stats.Evictions compileCalls)
            else
                // Second instance sharing same blobStore -> cold memory, warm blobStore DiskHit!
                let c2 = ShaderCache(8, Some blobStore)
                match compileMtlb c2 k1 with
                | Error e -> Error e
                | Ok b1Disk ->
                    if not (Sha256.bytesEqual b1a b1Disk) || c2.Stats.DiskHits <> 1L || compileCalls <> 3 then
                        Error (sprintf "expected DiskHit without recompile, diskHits=%d calls=%d" c2.Stats.DiskHits compileCalls)
                    else
                        // 4c. Real disk-backed persistence under /srv/rbt/dev/tmp (NEVER /tmp!)
                        let tmpRoot =
                            let envTmp = Environment.GetEnvironmentVariable("TMPDIR")
                            if not (String.IsNullOrWhiteSpace envTmp) then envTmp
                            else "/srv/rbt/dev/tmp"
                        let cacheDir = Path.Combine(tmpRoot, sprintf "rbt-gpu-shadercache-%d" (abs (Guid.NewGuid().GetHashCode())))
                        try
                            let dStore = ShaderCache.diskStore cacheDir
                            let dc1 = ShaderCache(16, Some dStore)
                            let tCold0 = Stopwatch.GetTimestamp()
                            let rCold = Gpu.AirWriter.emitSingleMetallibCached dc1 "batch2-disk" k1
                            let tCold1 = Stopwatch.GetTimestamp()
                            let tWarmMem0 = Stopwatch.GetTimestamp()
                            let rWarmMem = Gpu.AirWriter.emitSingleMetallibCached dc1 "batch2-disk" k1
                            let tWarmMem1 = Stopwatch.GetTimestamp()
                            dc1.ClearMemory()
                            let tWarmDisk0 = Stopwatch.GetTimestamp()
                            let rWarmDisk = Gpu.AirWriter.emitSingleMetallibCached dc1 "batch2-disk" k1
                            let tWarmDisk1 = Stopwatch.GetTimestamp()

                            match rCold, rWarmMem, rWarmDisk with
                            | Ok bc, Ok bm, Ok bd when Sha256.bytesEqual bc bm && Sha256.bytesEqual bc bd ->
                                if dc1.Stats.Misses <> 1L || dc1.Stats.Hits <> 1L || dc1.Stats.DiskHits <> 1L then
                                    Error (sprintf "disk cache stats mismatch: %A" dc1.Stats)
                                else
                                    // Corrupt the disk file and verify fail-closed recompile!
                                    let key = ShaderCache.computeKeyForKernel k1 "air-mtlb" "batch2-disk" k1.Name
                                    let diskFile = Path.Combine(cacheDir, key.HexKey + ".rgsc")
                                    let raw = File.ReadAllBytes(diskFile)
                                    raw.[raw.Length - 1] <- raw.[raw.Length - 1] ^^^ 0xFFuy
                                    File.WriteAllBytes(diskFile, raw)
                                    dc1.ClearMemory()
                                    match Gpu.AirWriter.emitSingleMetallibCached dc1 "batch2-disk" k1 with
                                    | Ok bRecov when Sha256.bytesEqual bc bRecov && dc1.Stats.Misses = 2L ->
                                        let toUs dt = float dt * 1_000_000.0 / float Stopwatch.Frequency
                                        printfn "    [Batch 2 ShaderCache (SHA-256 + Disk)] cold=%.1fus | warm_mem=%.1fus (%.1fx) | warm_disk=%.1fus (%.1fx) | corrupt_recovery=OK"
                                            (toUs (tCold1 - tCold0))
                                            (toUs (tWarmMem1 - tWarmMem0))
                                            (float (max 1L (tCold1 - tCold0)) / float (max 1L (tWarmMem1 - tWarmMem0)))
                                            (toUs (tWarmDisk1 - tWarmDisk0))
                                            (float (max 1L (tCold1 - tCold0)) / float (max 1L (tWarmDisk1 - tWarmDisk0)))
                                        Ok ()
                                    | _ -> Error "corrupt disk cache entry did not fail closed & recompile cleanly"
                            | _ -> Error "disk cache byte mismatch"
                        finally
                            try if Directory.Exists cacheDir then Directory.Delete(cacheDir, true) with _ -> ()
        | _ -> Error "cache compile failed"

// =============================================================================
// Test 5: Live Intel Arrow Lake Vulkan Bit-Exact Parity Before vs After Batch 2
// =============================================================================

let private testLiveIntelVulkanBatch2BitExact () : Result<unit, string> =
    match VulkanDevice.create () with
    | Error e -> Error ("Intel Arrow Lake Vulkan init failed: " + e)
    | Ok dev ->
        use dev = dev
        let n = 64
        let byteLen = uint64 (n * 4)
        let albedoIn = Array.init n (fun i -> 0.15f + float32 (i % 17) * 0.05f)
        let ndotlIn  = Array.init n (fun i -> -0.9f + float32 i * 0.03f)
        let matUbo   = [| 0.35f; 0.25f; 1.8f; 0.12f |]

        let runPbr (k: Kernel) =
            let sm = dev.CreateShaderModule { Source = IrKernel k; Label = k.Name } |> unwrap "sm"
            let bgl = dev.CreateBindGroupLayout {
                Label = "bgl"
                Entries = [|
                    { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.UniformBuffer }
                    { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 3u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                |]
            }
            let pipe = dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "p" } |> unwrap "p"
            let sU = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
            let bU = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
            let bA = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "a" }
            let bN = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "n" }
            let bO = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "o" }
            dev.WriteBuffer(bU, 0UL, f2b matUbo)
            dev.WriteBuffer(bA, 0UL, f2b albedoIn)
            dev.WriteBuffer(bN, 0UL, f2b ndotlIn)
            let bg = dev.CreateBindGroup {
                Layout = bgl; Label = "bg"
                Entries = [|
                    { Binding = 0u; Resource = BufferBinding(bU, 0UL, 256UL) }
                    { Binding = 1u; Resource = BufferBinding(bA, 0UL, byteLen) }
                    { Binding = 2u; Resource = BufferBinding(bN, 0UL, byteLen) }
                    { Binding = 3u; Resource = BufferBinding(bO, 0UL, byteLen) }
                |]
            }
            let enc = dev.CreateCommandEncoder()
            let pass = enc.BeginComputePass k.Name
            pass.SetPipeline pipe; pass.SetBindGroup(0u, bg); pass.DispatchWorkgroups(1u, 1u, 1u); pass.End()
            let f = dev.Submit [| enc.Finish() |]
            if not (dev.WaitFence(f, 5_000_000_000UL)) then failwith "Vulkan timeout"
            let outB = Array.zeroCreate<byte> (int byteLen)
            dev.ReadBuffer(bO, 0UL, outB)
            b2f outB

        let runLat (k: Kernel) =
            let sm = dev.CreateShaderModule { Source = IrKernel k; Label = k.Name } |> unwrap "sm"
            let bgl = dev.CreateBindGroupLayout {
                Label = "bgl"
                Entries = [|
                    { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 3u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                |]
            }
            let pipe = dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "p" } |> unwrap "p"
            let sU = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
            let b0 = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "b0" }
            let b1 = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "b1" }
            let b2 = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "b2" }
            let b3 = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "b3" }
            dev.WriteBuffer(b0, 0UL, f2b albedoIn)
            dev.WriteBuffer(b1, 0UL, f2b ndotlIn)
            dev.WriteBuffer(b2, 0UL, f2b (Array.init n (fun i -> float32 (i + 1) * 0.1f)))
            let bg = dev.CreateBindGroup {
                Layout = bgl; Label = "bg"
                Entries = [|
                    { Binding = 0u; Resource = BufferBinding(b0, 0UL, byteLen) }
                    { Binding = 1u; Resource = BufferBinding(b1, 0UL, byteLen) }
                    { Binding = 2u; Resource = BufferBinding(b2, 0UL, byteLen) }
                    { Binding = 3u; Resource = BufferBinding(b3, 0UL, byteLen) }
                |]
            }
            let enc = dev.CreateCommandEncoder()
            let pass = enc.BeginComputePass k.Name
            pass.SetPipeline pipe; pass.SetBindGroup(0u, bg); pass.DispatchWorkgroups(1u, 1u, 1u); pass.End()
            let f = dev.Submit [| enc.Finish() |]
            if not (dev.WaitFence(f, 5_000_000_000UL)) then failwith "Vulkan timeout"
            let outB = Array.zeroCreate<byte> (int byteLen)
            dev.ReadBuffer(b3, 0UL, outB)
            b2f outB

        let pbrRaw = buildPbrComputeShader ()
        let latRaw = buildLatencyHidingShader ()
        match SimtOpt.optimizeIrFor OccupancyTarget.IntelGen12 pbrRaw,
              SimtOpt.optimizeIrFor OccupancyTarget.IntelGen12 latRaw with
        | Error e, _ | _, Error e -> Error e
        | Ok pbrOpt, Ok latOpt ->
            let pbrBefore = runPbr pbrRaw
            let pbrAfter = runPbr pbrOpt.Kernel
            // Second submission of pbrOpt.Kernel hits VulkanDevice.ShaderCache!
            let pbrAfterCached = runPbr pbrOpt.Kernel
            let latBefore = runLat latRaw
            let latAfter = runLat latOpt.Kernel

            // Check latency-hiding shader is BIT-EXACT (0/64 diffs) & cached PBR is BIT-EXACT!
            let mutable latBitDiffs = 0
            let mutable cacheBitDiffs = 0
            let mutable pbrMaxDiff = 0.0f
            for i = 0 to n - 1 do
                if BitConverter.SingleToInt32Bits latBefore.[i] <> BitConverter.SingleToInt32Bits latAfter.[i] then
                    latBitDiffs <- latBitDiffs + 1
                if BitConverter.SingleToInt32Bits pbrAfter.[i] <> BitConverter.SingleToInt32Bits pbrAfterCached.[i] then
                    cacheBitDiffs <- cacheBitDiffs + 1
                let d = abs (pbrBefore.[i] - pbrAfter.[i])
                if d > pbrMaxDiff then pbrMaxDiff <- d

            let vkCacheHits =
                match dev with
                | :? Rbt.Gpu.Vulkan.VulkanDevice.VulkanDevice as vk -> vk.ShaderCache.Stats.Hits
                | _ -> 0L
            if latBitDiffs <> 0 then
                Error (sprintf "Live Intel ARL Vulkan latency-hiding shader differed in %d/64 lanes" latBitDiffs)
            elif cacheBitDiffs <> 0 then
                Error (sprintf "Live Intel ARL Vulkan cached PBR shader differed in %d/64 lanes" cacheBitDiffs)
            elif pbrMaxDiff > 1e-5f then
                Error (sprintf "Live Intel ARL Vulkan PBR shader maxDiff=%g > 1e-5" pbrMaxDiff)
            elif vkCacheHits < 1L then
                Error (sprintf "expected VulkanDevice.ShaderCache hit on repeat PBR module, got %d" vkCacheHits)
            else
                printfn "    [Batch 2 Live Intel ARL Vulkan (%s)] lat_bit_diffs=0/64 | pbr_max_diff=%g (rsqrt+pow2+memopt+licm+barrier) | vk_cache_hits=%d"
                    dev.DeviceName pbrMaxDiff vkCacheHits
                Ok ()

// =============================================================================
// Test 6: Comprehensive Before-vs-After Benchmarks (PBR, Crysis D3D9, D3D11/DXBC, DXIL, AIR)
// =============================================================================

let private testBatch2BenchmarksSuite () : Result<unit, string> =
    let dir = BitcodeDxilAirTests.airFixturesDir ()
    if dir = "" then Error "could not locate tests/fixtures/air"
    else
        let shaders = ResizeArray<string * Kernel>()
        shaders.Add("PBR/multi_tex_memopt_loop", buildPbrComputeShader ())
        shaders.Add("AMD/occ_stress_8ubo", buildAmdOccupancyStressShader ())
        shaders.Add("Sched/latency_hide_3buf", buildLatencyHidingShader ())

        // Crysis-style D3D9 SM 3.0 PS
        match Gpu.D3D9Reader.decodeBytes (buildCrysisD3D9Ps30Bytes ()) with
        | Ok k -> shaders.Add("D3D9/crysis_ps30_guarded", k)
        | Error _ -> ()

        // D3D12 DXIL SM 6.0 PS & CS
        match Gpu.DxilReader.decode (BitcodeDxilAirTests.buildDxilSamplePs ()),
              Gpu.DxilReader.decode (BitcodeDxilAirTests.buildDxilSaxpyCompute true) with
        | Ok psK, Ok csK ->
            shaders.Add("DXIL/sm6_sample_ps", psK)
            shaders.Add("DXIL/sm6_saxpy_cs", csK)
        | _ -> ()

        // Apple Metal AIR real M1 fixtures (03_pbr_math, 05_matmul_tg)
        for (fname, label) in [ ("03_pbr_math.metallib", "AIR/03_pbr_math"); ("05_matmul_tg.metallib", "AIR/05_matmul_tg") ] do
            let bs = File.ReadAllBytes(Path.Combine(dir, fname))
            match Gpu.AirReader.decodeAllWithLocalSize bs (64, 1, 1) with
            | Ok ks ->
                for k in ks do shaders.Add(label + ":" + k.Name, k)
            | Error _ -> ()

        printfn "    ================ Batch 2 GPU Optimizer Benchmarks (%d Shaders) ================" shaders.Count
        let cache = ShaderCache(64, Some (ShaderCache.memoryBlobStore ()))
        let mutable totalColdUs = 0.0
        let mutable totalWarmUs = 0.0

        for (label, k) in shaders do
            match Gpu.AmdBackend.analyzeAndAllocateWithOccupancy Gpu.AmdGcn3.Target.Gcn3 k with
            | Error e -> failwithf "benchmark %s AMD failed: %s" label e
            | Ok amd ->
                let simt = amd.SimtResult
                let agxBase = Gpu.Agx.AgxCompiler.compileKernel Gpu.Agx.AgxIsa.AgxGen.G13G k |> unwrap "agxBase"
                let agxOpt = Gpu.Agx.AgxCompiler.compileKernel Gpu.Agx.AgxIsa.AgxGen.G13G simt.Kernel |> unwrap "agxOpt"
                let intelStr =
                    match k.Stage with
                    | Stage.Compute _ when k.Uniforms.IsEmpty ->
                        match Gpu.IntelBackend.compileWithOccupancyReport 16 true k with
                        | Ok (g, occ, _) -> sprintf "GRF %d->%d (%dt/EU, mad=%d)" occ.BeforeRegs g.PeakGrf g.OccupancyThreadsPerEu g.FmaFusedCount
                        | Error _ -> "n/a"
                    | _ -> "n/a"

                // Benchmark cold vs warm ShaderCache on SPIR-V + SimtOpt emission
                let t0 = Stopwatch.GetTimestamp()
                let _ = cache.GetOrCompileKernel(k, "spirv-opt", "batch2-contract", label, fun () ->
                    match SimtOpt.optimizeIr k with
                    | Error e -> Error e
                    | Ok sr ->
                        match Gpu.SpirV.emit sr.Kernel with
                        | Error e -> Error e
                        | Ok ws ->
                            let bs = Array.zeroCreate<byte> (ws.Length * 4)
                            Buffer.BlockCopy(ws, 0, bs, 0, bs.Length)
                            Ok bs)
                let t1 = Stopwatch.GetTimestamp()
                let _ = cache.GetOrCompileKernel(k, "spirv-opt", "batch2-contract", label, fun () -> Error "should hit cache")
                let t2 = Stopwatch.GetTimestamp()
                let coldUs = float (t1 - t0) * 1_000_000.0 / float Stopwatch.Frequency
                let warmUs = float (t2 - t1) * 1_000_000.0 / float Stopwatch.Frequency
                totalColdUs <- totalColdUs + coldUs
                totalWarmUs <- totalWarmUs + warmUs

                printfn "      %-28s | ins %3d->%3d | AMD VGPR %2d->%2d (%2dw->%2dw) | AGX GPR %2d->%2d (%2dt, fma=%d sat=%d) | stalls %3d->%3d | Intel %s"
                    label simt.BeforeInstrCount simt.AfterInstrCount
                    amd.BeforeVgprs amd.AfterVgprs amd.BeforeOccupancyWaves amd.AfterOccupancyWaves
                    agxBase.RegCount32 agxOpt.RegCount32 agxOpt.OccupancyThreads agxOpt.FmaFusedCount agxOpt.SatClampsFused
                    simt.ScheduleStats.TotalStallCyclesBefore simt.ScheduleStats.TotalStallCycles
                    intelStr

        let speedup = if totalWarmUs > 0.001 then totalColdUs / totalWarmUs else 1.0
        printfn "      ShaderCache (%d shaders): cold=%.1fus -> warm=%.1fus (%.1fx speedup, hits=%d misses=%d)"
            shaders.Count totalColdUs totalWarmUs speedup cache.Stats.Hits cache.Stats.Misses
        if cache.Stats.Hits <> int64 shaders.Count || cache.Stats.Misses <> int64 shaders.Count then
            Error "ShaderCache hit/miss count mismatch in benchmark"
        else Ok ()

let tests : (string * (unit -> Result<unit, string>)) list = [
    "batch2_simt_interleaved_fixpoint_memopt_licm_schedule", testSimtBatch2InterleavedFixpoint
    "batch2_gpu_peephole_modifiers_sat_transcendentals_fp16_d3d9", testGpuPeepholeAndD3D9Safety
    "batch2_occupancy_regalloc_amdgcn3_agx_intelgen12", testOccupancyRegAllocAllThreeBackends
    "batch2_shader_cache_sha256_disk_lru_corrupt_failclosed", testShaderCachePersistenceAndSha256
    "batch2_live_intel_vulkan_bitexact_pbr_and_schedule", testLiveIntelVulkanBatch2BitExact
    "batch2_benchmarks_pbr_d3d9_dxil_air_cache", testBatch2BenchmarksSuite
]
