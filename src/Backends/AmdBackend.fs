module Gpu.AmdBackend

open Rbt.Compiler.Core
open Gpu.AmdGcn3
open Gpu.Occupancy
open Gpu.ShaderCache
open Gpu.SimtOpt

[<RequireQualifiedAccess>]
type PointwiseOp = Add | MulLo | AddF32 | MulF32

type PointwiseKernel = { Op: PointwiseOp }

/// Raw compute dispatch ABI. The first eight user SGPRs are unused, followed
/// by the kernarg pointer in s[8:9]. v0 is local X. No scratch or LDS.
type DispatchMetadata = {
    Target: Target
    LocalSize: int * int * int
    WaveSize: int
    KernargBytes: int
    KernargSgpr: int
    WorkgroupXSgpr: int option
    VgprCount: int
    SgprCount: int
    OccupancyWaves: int
    PgmRsrc1: uint32
    PgmRsrc2: uint32
}

type CompiledKernel = { Words: uint32[]; Metadata: DispatchMetadata }

let private metadata target globalX =
    // gfx802 needs the 96-SGPR allocation workaround (SGPR init bug).
    // Otherwise reserve s[0:9], optional system s10 and a VCC pair.
    let sgprs = if target = Target.Gcn3 then 96 elif globalX then 13 else 12
    let vgprs = 6
    // Wave64 register granules: four VGPRs, eight SGPRs. Use IEEE, DX10
    // clamp and round-to-nearest with input/output denormals preserved.
    let rsrc1 = 0x00AF0000u ||| uint32 ((vgprs - 1) / 4) ||| (uint32 ((sgprs - 1) / 8) <<< 6)
    let rsrc2 = (10u <<< 1) ||| (if globalX then 1u <<< 7 else 0u)
    { Target = target; LocalSize = (64, 1, 1); WaveSize = 64
      KernargBytes = 24; KernargSgpr = 8; WorkgroupXSgpr = if globalX then Some 10 else None
      VgprCount = vgprs; SgprCount = sgprs; OccupancyWaves = Occupancy.waveOccupancy vgprs sgprs
      PgmRsrc1 = rsrc1; PgmRsrc2 = rsrc2 }

/// Three 64-bit pointers in binding order. GFX8 needs explicit carry chains
/// to form flat addresses. GFX9 GLOBAL adds the VGPR offset to an SGPR pair.
let private emit target globalX op =
    let add = if target = Target.Gcn5 then Instr.VAddNoCarryU32 else Instr.VAddU32
    [ Instr.SLoadDword(4, 0, 4, 0, false)
      Instr.SLoadDword(2, 4, 4, 16, false)
      Instr.VLshlRevB32(4, OpInlineInt 2, 0)
      if globalX then
          Instr.SLshlB32(6, OpSgpr 10, OpInlineInt 8) // 256 bytes per group
          add (4, OpSgpr 6, 4)
      Instr.SWaitcnt(maxVmcnt target, 7, 0)
      if target = Target.Gcn5 then
          Instr.GlobalLoadDword(5, 4, 0)
          Instr.GlobalLoadDword(2, 4, 2)
      else
          Instr.VMovB32(1, OpSgpr 1)
          Instr.VAddU32(0, OpSgpr 0, 4)
          Instr.VAddcU32(1, OpInlineInt 0, 1)
          Instr.VMovB32(3, OpSgpr 3)
          Instr.VAddU32(2, OpSgpr 2, 4)
          Instr.VAddcU32(3, OpInlineInt 0, 3)
          Instr.FlatLoadDword(5, 0)
          Instr.FlatLoadDword(2, 2)
          Instr.VMovB32(1, OpSgpr 5)
          Instr.VAddU32(0, OpSgpr 4, 4)
          Instr.VAddcU32(1, OpInlineInt 0, 1)
      Instr.SWaitcnt(0, 7, 15)
      match op with
      | PointwiseOp.Add -> add (2, OpVgpr 5, 2)
      | PointwiseOp.MulLo -> Instr.VMulLoU32(2, OpVgpr 5, OpVgpr 2)
      | PointwiseOp.AddF32 -> Instr.VAddF32(2, OpVgpr 5, 2)
      | PointwiseOp.MulF32 -> Instr.VMulF32(2, OpVgpr 5, 2)
      if target = Target.Gcn5 then Instr.GlobalStoreDword(4, 2, 4)
      else Instr.FlatStoreDword(0, 2)
      Instr.SEndpgm ]

let emitPointwise (k: PointwiseKernel) = emit Target.Gcn3 false k.Op
let emitBytes k = emitPointwise k |> encode

open Gpu.Ir

/// Check the SSA edges, not just instruction kinds: e.g. a[i] + a[i]
/// must not become a[i] + b[i] merely because b was loaded as well.
let private recognize (k: Kernel) =
    match Validate.kernel k with
    | Error e -> Error (sprintf "ir validation: %s" e)
    | Ok () when k.Stage <> Compute (64, 1, 1) -> Error "GCN requires Compute<64,1,1>"
    | Ok () when k.SharedBytes <> 0 -> Error "GCN pointwise kernels do not allocate LDS"
    | Ok () ->
        match k.Body.Instrs with
        | [ Instr.LoadBuiltin(tid, Scalar I32, ((Builtin.WorkitemIdX | Builtin.GlobalInvocationIdX) as builtin))
            Instr.Const(scaleConst, Scalar I32, cVal)
            Instr.Bin(off, Scalar I32, scaleOp, i, scale)
            Instr.LoadBuffer(a, Scalar ty, 0, aOff)
            Instr.LoadBuffer(b, Scalar bTy, 1, bOff)
            Instr.Bin(result, Scalar resultTy, op, lhs, rhs)
            Instr.StoreBuffer(2, outOff, value)
            Instr.Return ] when
                ((scaleOp = BinOp.Mul && cVal = CI32 4 && ((i = tid && scale = scaleConst) || (i = scaleConst && scale = tid)))
                 || (scaleOp = BinOp.Shl && cVal = CI32 2 && i = tid && scale = scaleConst)) &&
                aOff = off && bOff = off && outOff = off && lhs = a && rhs = b && value = result &&
                ty = bTy && ty = resultTy && (k.Buffers |> List.forall (fun buf -> buf.ElementTy = Scalar ty)) &&
                (k.Buffers |> List.map (fun buf -> buf.Binding) |> List.sort) = [0; 1; 2] ->
            let globalX = builtin = Builtin.GlobalInvocationIdX
            match op, ty with
            | BinOp.Add, (I32 | U32) -> Ok (globalX, PointwiseOp.Add)
            | BinOp.Mul, (I32 | U32) -> Ok (globalX, PointwiseOp.MulLo)
            | BinOp.Add, F32 -> Ok (globalX, PointwiseOp.AddF32)
            | BinOp.Mul, F32 -> Ok (globalX, PointwiseOp.MulF32)
            | _ -> Error (sprintf "Unsupported GCN pointwise operation %s on %s" (Print.binOp op) (Print.scalarTy ty))
        | _ -> Error "Expected a pointwise operation from bindings 0 and 1 to binding 2"

let lowerKernel k = recognize k |> Gpu.RbtCompat.resultMap (fun (globalX, op) -> emit Target.Gcn3 globalX op)

let compile target k =
    k |> Optimize.cse |> recognize
    |> Gpu.RbtCompat.resultMap (fun (globalX, op) ->
        { Words = emit target globalX op |> encodeFor target
          Metadata = metadata target globalX })

let lowerKernelBytes k = compile Target.Gcn3 k |> Gpu.RbtCompat.resultMap (fun kernel -> kernel.Words)

/// Validate before submitting unguarded wave64 accesses. Exact in-place
/// binding is safe; partially overlapping output would race across lanes.
let validateDispatch (info: DispatchMetadata) (gx, gy, gz) (buffers: (int * uint64 * uint64)[]) =
    if gx < 1 || gy <> 1 || gz <> 1 then Error "GCN requires a nonempty 1D dispatch"
    elif gx <> 1 && info.WorkgroupXSgpr.IsNone then Error "Local-X indexing requires one workgroup"
    elif gx > 0x800000 then Error "GCN dispatch exceeds signed 32-bit byte offsets"
    elif buffers.Length <> 3 then Error "GCN requires exactly three buffers"
    else
        let bytes = uint64 gx * 256UL
        let valid index (binding, addr, size) =
            binding = index && addr % 4UL = 0UL && size >= bytes && addr <= System.UInt64.MaxValue - (bytes - 1UL)
        let _, output, _ = buffers.[2]
        let overlaps (_, addr, _) = output <> addr && max output addr - min output addr < bytes
        if not (valid 0 buffers.[0] && valid 1 buffers.[1] && valid 2 buffers.[2]) then
            Error "Expected aligned, full-sized GCN buffers in binding order 0, 1, 2"
        elif overlaps buffers.[0] || overlaps buffers.[1] then Error "GCN output partially overlaps an input"
        else Ok ()

// =============================================================================
// Batch 2 — Occupancy-Aware GCN3 Register Allocation (SGPR Scalarization + VGPR)
// =============================================================================

type AmdOccupancyAllocResult = {
    Target: Target
    SimtResult: SimtOptResult
    BeforeVgprs: int
    AfterVgprs: int
    BeforeSgprs: int
    AfterSgprs: int
    BeforeOccupancyWaves: int
    AfterOccupancyWaves: int
    VgprSpills: int
    SgprSpills: int
    PgmRsrc1: uint32
    Occupancy: OccupancyReport
}

/// Allocate VGPRs & SGPRs for an arbitrary `Gpu.Ir.Kernel` using `Rbt.Compiler.Core`
/// `Liveness.computeLinearRanges` + `RegAlloc.linearScanContigEx` + `verifyNoInterference`,
/// comparing baseline (unoptimized all-VGPR) vs Batch 2 (`SimtOpt` for `AmdGcn3` with
/// SGPR scalarization and pressure-aware scheduling).
let analyzeAndAllocateWithOccupancy (target: Target) (k: Kernel) : Result<AmdOccupancyAllocResult, string> =
    let allocClass (irCfg: IrCfg) (filterPred: int -> bool) (physCount: int) (reservedCount: int) : int * int * bool =
        let nv = irCfg.VRegCount
        let flat = irCfg.FlatInstrs
        let defUses = Array.zeroCreate<InstrDefUse> flat.Length
        for i = 0 to flat.Length - 1 do
            let du = flat.[i].DefUse
            let ds =
                du.Defs |> Array.filter (fun v -> let vi = VRegId.index v in vi >= 0 && vi < nv && filterPred vi)
            let us =
                du.Uses |> Array.filter (fun v -> let vi = VRegId.index v in vi >= 0 && vi < nv && filterPred vi)
            defUses.[i] <- { Id = InstrId.ofIndex i; Defs = ds; Uses = us }
        let regClasses = DenseMap.createForVRegs nv
        let spanWidths = DenseMap.createForVRegs nv
        let spanAligns = DenseMap.createForVRegs nv
        for v = 0 to nv - 1 do
            let vr = VRegId.ofIndex v
            DenseMap.set regClasses vr 0
            let w =
                match irCfg.ValueTypes.[v] with
                | Scalar _ -> 1
                | Vec (_, n) -> n
                | Ptr _ -> 2
            DenseMap.set spanWidths vr w
            DenseMap.set spanAligns vr (if w >= 2 then 2 else 1)
        // Map natural loops to instruction index spans so loop-carried values stay live
        let loopSpans = Array.zeroCreate<InstrId * InstrId> irCfg.Loops.Length
        for li = 0 to irCfg.Loops.Length - 1 do
            let lp = irCfg.Loops.[li]
            let mutable lo = flat.Length - 1
            let mutable hi = 0
            for i = 0 to flat.Length - 1 do
                if DenseBitset.contains lp.Body (BlockId.ofIndex flat.[i].BlockIdx) then
                    if i < lo then lo <- i
                    if i > hi then hi <- i
            if lo <= hi then loopSpans.[li] <- (InstrId.ofIndex lo, InstrId.ofIndex hi)
            else loopSpans.[li] <- (InstrId.ofIndex 0, InstrId.ofIndex 0)
        let ranges = Liveness.computeLinearRanges nv regClasses defUses loopSpans
        let reserved = DenseBitset.createForPhysRegs physCount
        for r = 0 to min (physCount - 1) (reservedCount - 1) do
            DenseBitset.add reserved (PhysReg.ofIndex r)
        let precolored = DenseMap.createForVRegs nv
        let res = RegAlloc.linearScanContigEx nv ranges spanWidths spanAligns physCount reserved precolored true
        let ok = RegAlloc.verifyNoInterference true nv ranges res.Allocations spanWidths
        let peak = max (reservedCount + 1) res.PeakRegs
        peak, res.SpillCount, ok

    // 1. Baseline: raw IR, all SSA values in VGPRs (no SGPR scalarization, no SimtOpt)
    let rawCfg = buildIrCfg k
    let baseVgprs, baseSpills, baseOk = allocClass rawCfg (fun _ -> true) 256 1
    let baseSgprs = if target = Target.Gcn3 then 16 else 12
    if not baseOk then Error "AMD baseline VGPR RegAlloc interference detected"
    else
        // 2. Batch 2: SimtOpt(AmdGcn3) + SGPR scalarization + pressure-aware Schedule + RegAlloc
        match SimtOpt.optimizeIrFor OccupancyTarget.AmdGcn3 k with
        | Error e -> Error ("AMD SimtOpt failed: " + e)
        | Ok simt ->
            let optCfg = simt.Divergence.IrCfg
            let isSgpr (v: int) =
                v >= 0 && v < simt.Scalarize.RegClasses.Length
                && simt.Scalarize.RegClasses.[v] = RegClass.UniformSgpr
            let isVgpr (v: int) = not (isSgpr v)
            let optVgprs, vSpills, vOk = allocClass optCfg isVgpr 256 1
            let optSgprs, sSpills, sOk = allocClass optCfg isSgpr 96 10
            if not vOk then Error "AMD optimized VGPR RegAlloc interference detected"
            elif not sOk then Error "AMD optimized SGPR RegAlloc interference detected"
            else
                let finalSgprs = max 12 optSgprs
                let finalVgprs = max 4 optVgprs
                let beforeWaves = Occupancy.waveOccupancy baseVgprs baseSgprs
                let afterWaves = Occupancy.waveOccupancy finalVgprs finalSgprs
                let rsrc1 =
                    0x00AF0000u
                    ||| uint32 ((finalVgprs - 1) / 4)
                    ||| (uint32 ((finalSgprs - 1) / 8) <<< 6)
                let occ : OccupancyReport = {
                    Target = OccupancyTarget.AmdGcn3
                    BeforeRegs = baseVgprs
                    AfterRegs = finalVgprs
                    BeforeScalarRegs = baseSgprs
                    AfterScalarRegs = finalSgprs
                    BeforeOccupancy = beforeWaves
                    AfterOccupancy = afterWaves
                    OccupancyUnit = "waves/SIMD"
                    RegBucketLabel = Occupancy.bucketLabel finalVgprs finalSgprs
                    SpillsBefore = baseSpills
                    SpillsAfter = vSpills
                    HalfRegPairsPacked = simt.Peephole.Fp16PairsPacked
                }
                Ok {
                    Target = target
                    SimtResult = simt
                    BeforeVgprs = baseVgprs
                    AfterVgprs = finalVgprs
                    BeforeSgprs = baseSgprs
                    AfterSgprs = finalSgprs
                    BeforeOccupancyWaves = beforeWaves
                    AfterOccupancyWaves = afterWaves
                    VgprSpills = vSpills
                    SgprSpills = sSpills
                    PgmRsrc1 = rsrc1
                    Occupancy = occ
                }

/// Content-addressed cached compilation of an AMD GCN kernel (`words` serialized LE).
let compileCached (cache: ShaderCache) (target: Target) (optProfile: string) (k: Kernel) : Result<byte[], string> =
    let targetStr =
        match target with
        | Target.Gcn3 -> "amd-gcn3"
        | Target.Gcn4 -> "amd-gcn4"
        | Target.Gcn5 -> "amd-gcn5"
    cache.GetOrCompileKernel(k, targetStr, optProfile, k.Name, fun () ->
        match compile target k with
        | Error e -> Error e
        | Ok ck ->
            let out = Array.zeroCreate<byte> (ck.Words.Length * 4)
            for i = 0 to ck.Words.Length - 1 do
                Gpu.RbtCompat.writeU32LE out (i * 4) ck.Words.[i]
            Ok out)
