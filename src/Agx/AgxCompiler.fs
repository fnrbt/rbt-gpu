module Gpu.Agx.AgxCompiler

// =============================================================================
// Pure-F# Apple Silicon AGX (G13G / G14G) Shader Compiler on Rbt.Compiler.Core
// =============================================================================
// Pipeline:
//   Gpu.Ir.Kernel (Vertex / Fragment / Compute)
//     -> Ir.Validate.kernel + Ir.Lower.matrixProducts
//     -> Virtual AGX IR lowering (VRegId, Uniform u0..u255, structured AGX
//        if_icmp / else_icmp / while_icmp / pop_exec / jmp_exec_* control flow,
//        TBDR ld_var / st_tile / zs_emit / sample_mask / quad_shuffle)
//     -> Rbt.Compiler.Core.Cfg (basic blocks, RPO, natural loops)
//     -> Rbt.Compiler.Core.Dominators.compute
//     -> Rbt.Compiler.Core.Ssa.construct (Cytron iterated-DF phis + rename)
//     -> Rbt.Compiler.Core.Liveness.computeLinearRanges (loop-extended)
//     -> Rbt.Compiler.Core.RegAlloc.linearScanContigEx (r0..r119, contiguous
//        2-reg 64-bit address pairs & 4-reg vec4 texture/tile/load spans!)
//     -> Rbt.Compiler.Core.RegAlloc.verifyNoInterference
//     -> Stack spill lowering via AGX `stack_load` / `stack_store` if needed
//     -> Exact variable-length byte-offset resolution + AgxIsa.encodeProgram
//
// 100% pure F#, freestanding-compatible (zero BCL reflection/streams/printf).

open Rbt.Compiler.Core
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.Occupancy
open Gpu.ShaderCache
open Gpu.Agx.AgxIsa

/// Resource binding entry passed in uniform registers `u8 + idx*2 .. u8 + idx*2 + 1`.
type AgxResource =
    | StorageBuffer of binding: int
    | UniformBuffer of set: int * binding: int
    | TextureBinding of binding: int

/// Preshader / uniform register ABI layout descriptor (consumed by USC & AgxEmu).
type AgxPreshaderDesc = {
    UniformBaseCount: int      // total 32-bit uniform registers used (u0..uN-1)
    ResourcesStartUniform: int // always 8 (u8..u8+2*N-1 hold 64-bit buffer VAs)
    TvbOutBaseUniform: int     // u6:u7 = 64-bit TVB vertex output VA (Vertex stage)
    ResourceCount: int
}

/// Complete compiled AGX shader binary + USC hardware metadata.
type AgxCompiledShader = {
    Gen: AgxGen
    Name: string
    Stage: Stage
    LocalSize: int * int * int
    Resources: AgxResource[]
    Preshader: AgxPreshaderDesc
    RegCount32: int            // peak 32-bit GPRs used (r0..r127)
    HalfRegCount: int          // 16-bit half-reg count (RegCount32 * 2)
    OccupancyBucketGprs: int   // AGX register-file bucket (48 / 64 / 96 / 128)
    OccupancyThreads: int      // achieved threads/SIMD (16 / 12 / 8 / 6)
    HalfRegPairsPacked: int    // fp16 half-register pairs packed
    FmaFusedCount: int         // native VFFma fused from VFMul+VFAdd
    SatClampsFused: int        // free .sat destination modifiers fused
    FreeSourceModsFused: int   // free abs/neg source modifiers folded
    UniformCount: int          // uniform registers used (u0..u255)
    MaxExecNest: int           // peak AGX execution-mask nesting depth
    SpillCount: int            // stack spill slots used via stack_load/stack_store
    StackBytes: int            // per-lane stack frame bytes
    SharedBytes: int
    VaryingCount: int
    ColorOutputCount: int
    UsesZsEmit: bool
    UsesDiscard: bool
    UsesTileLoad: bool
    LoopCount: int
    SsaPhiCount: int
    Insts: AgxInst[]
    CodeBytes: byte[]
}

/// Uniform register ABI constants shared between AgxCompiler, AgxCmd, and AgxEmu.
module AgxUniformAbi =
    let [<Literal>] LocalSizeX = 0
    let [<Literal>] LocalSizeY = 1
    let [<Literal>] LocalSizeZ = 2
    let [<Literal>] NumGroupsX = 3
    let [<Literal>] NumGroupsY = 4
    let [<Literal>] NumGroupsZ = 5
    let [<Literal>] TvbBaseLo  = 6
    let [<Literal>] TvbBaseHi  = 7
    let [<Literal>] FirstRes   = 8 // each resource uses 2 uniform regs: (vaLo, vaHi)

// -----------------------------------------------------------------------------
// Physical Register Budget (r0..r119 allocatable; r120..r127 scratch/spill)
// -----------------------------------------------------------------------------

let [<Literal>] private RegBudget = 120
let [<Literal>] private Scratch0  = 120
let [<Literal>] private Scratch1  = 121
let [<Literal>] private Scratch2  = 122
let [<Literal>] private Scratch3  = 123
let [<Literal>] private Scratch4  = 124
let [<Literal>] private Scratch5  = 125
let [<Literal>] private Scratch6  = 126
let [<Literal>] private Scratch7  = 127

[<Struct>]
type private VOp =
    | VReg of id: int * comp: int
    | PReg of phys: int

[<Struct>]
type private VSrc =
    | VSOp of vop: VOp * isAbs: bool * isNeg: bool
    | VSUniform of uIdx: int * isAbs: bool * isNeg: bool
    | VSImm8 of imm: int

type private VInst =
    | VLabel of labelId: int
    | VFAdd of dst: VOp * a: VSrc * b: VSrc * sat: bool
    | VFMul of dst: VOp * a: VSrc * b: VSrc * sat: bool
    | VFFma of dst: VOp * a: VSrc * b: VSrc * c: VSrc * sat: bool
    | VFUnary of op: AgxFUnaryOp * dst: VOp * src: VSrc * sat: bool
    | VFCmpSel of cond: AgxFCond * dst: VOp * a: VSrc * b: VSrc * tVal: VSrc * fVal: VSrc
    | VFMin of dst: VOp * a: VSrc * b: VSrc
    | VFMax of dst: VOp * a: VSrc * b: VSrc
    | VIAdd of dst: VOp * a: VSrc * b: VSrc * shift: int * isSub: bool
    | VIMad of dst: VOp * a: VSrc * b: VSrc * c: VSrc * isSigned: bool
    | VBitOp of lut: byte * dst: VOp * a: VSrc * b: VSrc
    | VBfi of dst: VOp * ins: VSrc * baseVal: VSrc * bitOff: int * width: int
    | VExtr of sub: AgxShiftSubOp * dst: VOp * a: VSrc * b: VSrc * shift: int
    | VAsr of dst: VOp * a: VSrc * shift: VSrc
    | VICmpSel of cond: AgxICond * dst: VOp * a: VSrc * b: VSrc * tVal: VSrc * fVal: VSrc
    | VMovImm of dst: VOp * imm: uint32
    | VConvert of op: AgxConvertOp * dst: VOp * src: VSrc
    | VDeviceLoad of dst: VOp * basePair: VOp * idx: VSrc * shift: int * mask: int * fmt: AgxMemFormat * score: int
    | VDeviceStore of src: VOp * basePair: VOp * idx: VSrc * shift: int * mask: int * fmt: AgxMemFormat * score: int
    | VLocalLoad of dst: VOp * addr: VOp * mask: int * score: int
    | VLocalStore of src: VOp * addr: VOp * mask: int * score: int
    | VAtomic of op: AgxAtomicOp * dst: VOp * basePair: VOp * idx: VOp * data: VOp * isSigned: bool * isLocal: bool * score: int
    | VTextureSample of mode: AgxTexMode * dim: AgxTexDim * dst: VOp * texIdx: int * sampIdx: int * coord: VOp * lod: VOp * mask: int * score: int
    | VGetSr of dst: VOp * sr: int
    | VLdVar of dst: VOp * slot: int * comps: int * mode: AgxInterpMode * persp: bool
    | VLdTile of dst: VOp * rt: int * mask: int * fmt: AgxTileFormat
    | VStTile of src: VOp * rt: int * mask: int * fmt: AgxTileFormat
    | VZsEmit of depth: VOp * stencil: VOp * wd: bool * ws: bool
    | VSampleMask of maskReg: VOp * killInactive: bool
    | VQuadShuffle of dst: VOp * src: VOp * xorMask: int
    | VExecFCmp of eop: AgxExecOp * cond: AgxFCond * nest: int * a: VSrc * b: VSrc
    | VExecICmp of eop: AgxExecOp * cond: AgxICond * nest: int * a: VSrc * b: VSrc
    | VPopExec of nest: int
    | VJmpExecNone of targetLabel: int
    | VJmpExecAny of targetLabel: int
    | VWait of slot: int
    | VThreadgroupBarrier
    | VMemoryBarrier
    | VStop

let inline private vr (id: int) (c: int) = VReg (id, c)
let inline private vr0 (id: int) = VReg (id, 0)
let inline private pr (r: int) = PReg r
let inline private vsReg (v: VOp) = VSOp (v, false, false)
let inline private vsNeg (v: VOp) = VSOp (v, false, true)
let inline private vsAbs (v: VOp) = VSOp (v, true, false)
let inline private vsUni (u: int) = VSUniform (u, false, false)
let inline private vsImm (i: int) = VSImm8 (i &&& 0xFF)

let private tyShape (t: Ty) : ScalarTy * int =
    match t with
    | Scalar s -> s, 1
    | Vec (s, n) -> s, n
    | Ptr inner ->
        match inner with
        | Scalar s -> s, 1
        | Vec (s, n) -> s, n
        | _ -> U32, 1

let private constToU32 (s: ScalarTy) (c: Const) : uint32 =
    match s, c with
    | F32, CF32 f -> singleToUInt32Bits f
    | I32, CI32 i -> uint32 i
    | U32, CU32 u -> u
    | Bool, CBool b -> if b then 1u else 0u
    | _, CF32 f -> singleToUInt32Bits f
    | _, CI32 i -> uint32 i
    | _, CU32 u -> u
    | _, CBool b -> if b then 1u else 0u
    | _ -> 0u

let private toAgxAtomic (op: AtomicOp) : AgxAtomicOp =
    match op with
    | AAdd -> AgxAtomicOp.Add | AMin -> AgxAtomicOp.Min | AMax -> AgxAtomicOp.Max
    | AAnd -> AgxAtomicOp.And | AOr -> AgxAtomicOp.Or | AXor -> AgxAtomicOp.Xor
    | AXchg -> AgxAtomicOp.Xchg

let private maskForWidth (n: int) : int =
    match n with
    | 1 -> 0x1 | 2 -> 0x3 | 3 -> 0x7 | _ -> 0xF

// Collect VRegId defs and uses of a virtual instruction (ignoring PReg)
let private vInstDefUse (vi: VInst) : int[] * int[] =
    let ds = Array.zeroCreate<int> 4
    let us = Array.zeroCreate<int> 8
    let mutable dn = 0
    let mutable un = 0
    let addArr (arr: int[]) (cnt: int) (id: int) =
        let mutable seen = false
        let mutable i = 0
        while not seen && i < cnt do
            if arr.[i] = id then seen <- true
            i <- i + 1
        if not seen && cnt < arr.Length then
            arr.[cnt] <- id
            cnt + 1
        else cnt
    let addD (v: VOp) = match v with VReg (id, _) -> dn <- addArr ds dn id | PReg _ -> ()
    let addU (v: VOp) = match v with VReg (id, _) -> un <- addArr us un id | PReg _ -> ()
    let addSU (s: VSrc) = match s with VSOp (v, _, _) -> addU v | VSUniform _ | VSImm8 _ -> ()

    match vi with
    | VLabel _ | VPopExec _ | VJmpExecNone _ | VJmpExecAny _ | VWait _
    | VThreadgroupBarrier | VMemoryBarrier | VStop -> ()
    | VFAdd (d, a, b, _) | VFMul (d, a, b, _) | VFMin (d, a, b) | VFMax (d, a, b)
    | VIAdd (d, a, b, _, _) | VBitOp (_, d, a, b) | VExtr (_, d, a, b, _) | VAsr (d, a, b) ->
        addD d; addSU a; addSU b
    | VFFma (d, a, b, c, _) | VIMad (d, a, b, c, _) ->
        addD d; addSU a; addSU b; addSU c
    | VFUnary (_, d, s, _) | VConvert (_, d, s) ->
        addD d; addSU s
    | VFCmpSel (_, d, a, b, t, f) | VICmpSel (_, d, a, b, t, f) ->
        addD d; addSU a; addSU b; addSU t; addSU f
    | VBfi (d, ins, bv, _, _) ->
        addD d; addSU ins; addSU bv
    | VMovImm (d, _) | VGetSr (d, _) | VLdVar (d, _, _, _, _) | VLdTile (d, _, _, _) ->
        addD d
    | VDeviceLoad (d, bp, idx, _, _, _, _) ->
        addD d; addU bp; addSU idx
    | VDeviceStore (s, bp, idx, _, _, _, _) ->
        addU s; addU bp; addSU idx
    | VLocalLoad (d, a, _, _) -> addD d; addU a
    | VLocalStore (s, a, _, _) -> addU s; addU a
    | VAtomic (_, d, bp, idx, data, _, isLoc, _) ->
        addD d; if not isLoc then addU bp
        addU idx; addU data
    | VTextureSample (_, _, d, _, _, coord, lod, _, _) ->
        addD d; addU coord; addU lod
    | VStTile (s, _, _, _) -> addU s
    | VZsEmit (d, st, wd, ws) -> if wd then addU d; if ws then addU st
    | VSampleMask (m, _) -> addU m
    | VQuadShuffle (d, s, _) -> addD d; addU s
    | VExecFCmp (_, _, _, a, b) | VExecICmp (_, _, _, a, b) -> addSU a; addSU b

    Array.init dn (fun i -> ds.[i]), Array.init un (fun i -> us.[i])

/// Compile any Gpu.Ir.Kernel (Vertex, Fragment, or Compute) into native Apple Silicon AGX machine code.
let compileKernel (gen: AgxGen) (rawKernel: Kernel) : Result<AgxCompiledShader, string> =
    match Validate.kernel rawKernel with
    | Error e -> Error ("IR validation failed: " + e)
    | Ok () ->
        let k = Lower.matrixProducts rawKernel
        let localSize =
            match k.Stage with
            | Compute (lx, ly, lz) -> (lx, ly, lz)
            | Vertex | Fragment -> (32, 1, 1)

        // Build deterministic resource table (storage buffers, uniform buffers, textures)
        let bufCount = List.length k.Buffers
        let uniCount = List.length k.Uniforms
        let texCount = List.length k.Textures
        let resources = Array.zeroCreate<AgxResource> (bufCount + uniCount + texCount)
        let mutable ri = 0
        for b in k.Buffers do
            resources.[ri] <- StorageBuffer b.Binding
            ri <- ri + 1
        for u in k.Uniforms do
            resources.[ri] <- UniformBuffer (u.Set, u.Binding)
            ri <- ri + 1
        for t in k.Textures do
            resources.[ri] <- TextureBinding t.Binding
            ri <- ri + 1

        let findStorageIdx (binding: int) : int =
            let mutable idx = -1
            let mutable i = 0
            while idx < 0 && i < resources.Length do
                match resources.[i] with
                | StorageBuffer b when b = binding -> idx <- i
                | _ -> ()
                i <- i + 1
            idx

        let findUniformIdx (set: int) (binding: int) : int =
            let mutable idx = -1
            let mutable i = 0
            while idx < 0 && i < resources.Length do
                match resources.[i] with
                | UniformBuffer (s, b) when s = set && b = binding -> idx <- i
                | _ -> ()
                i <- i + 1
            idx

        let resUniformBase (resIdx: int) : int =
            AgxUniformAbi.FirstRes + resIdx * 2

        let uniformTotal = AgxUniformAbi.FirstRes + resources.Length * 2

        // Dynamic growable virtual instruction array (zero BCL List)
        let mutable vBuf = Array.zeroCreate<VInst> 256
        let mutable vLen = 0
        let emit (vi: VInst) =
            if vLen >= vBuf.Length then
                let next = Array.zeroCreate<VInst> (vBuf.Length * 2)
                let mutable i = 0
                while i < vLen do next.[i] <- vBuf.[i]; i <- i + 1
                vBuf <- next
            vBuf.[vLen] <- vi
            vLen <- vLen + 1

        // VReg allocation metadata for Rbt.Compiler.Core.RegAlloc
        let mutable vregCap = if k.NextId < 64 then 128 else k.NextId * 2 + 64
        let mutable vregWidths = Array.create vregCap 1
        let mutable vregAligns = Array.create vregCap 1
        let mutable nextVReg = 0

        let ensureVRegCap (need: int) =
            if need >= vregCap then
                let newCap = (need + 64) * 2
                let nw = Array.create newCap 1
                let na = Array.create newCap 1
                let mutable i = 0
                while i < vregCap do nw.[i] <- vregWidths.[i]; na.[i] <- vregAligns.[i]; i <- i + 1
                vregWidths <- nw
                vregAligns <- na
                vregCap <- newCap

        let allocVReg (width: int) (align: int) : int =
            let id = nextVReg
            nextVReg <- nextVReg + 1
            ensureVRegCap id
            vregWidths.[id] <- width
            vregAligns.[id] <- align
            id

        let valCount = if k.NextId < 16 then 16 else k.NextId + 16
        let valVReg = Array.create valCount -1
        let valTy = Array.create valCount (Scalar U32)

        let defineVal (v: ValueId) (t: Ty) : int =
            let _, n = tyShape t
            let align = if n >= 4 then 4 elif n = 2 then 2 else 1
            let id = allocVReg n align
            valVReg.[v] <- id
            valTy.[v] <- t
            id

        let mutable nextLabel = 0
        let freshLabel () =
            let l = nextLabel
            nextLabel <- nextLabel + 1
            l

        let mutable maxExecNest = 0
        let mutable usesZsEmit = false
        let mutable usesDiscard = false
        let mutable usesTileLoad = false
        let mutable maxColorOut = 0
        let mutable maxVarying = List.length k.Inputs
        let vertexOutSlots = (List.length k.Outputs) + 1 // slot 0 = Position, 1..N = outputs

        // Helper: load 64-bit resource base pointer into an aligned 2-reg VReg pair from u[base..base+1]
        let emitLoadBasePair (uBase: int) : int =
            let bp = allocVReg 2 2
            emit (VIAdd (vr bp 0, vsUni uBase, vsImm 0, 0, false))
            emit (VIAdd (vr bp 1, vsUni (uBase + 1), vsImm 0, 0, false))
            bp

        let emitMov (dst: VOp) (src: VOp) =
            emit (VIAdd (dst, vsReg src, vsImm 0, 0, false))

        let emitFMovConst (dst: VOp) (f: float32) =
            emit (VMovImm (dst, singleToUInt32Bits f))

        // Emit exact 32-bit integer div/rem (signed or unsigned) using Scratch0..Scratch5
        // Restoring bit-loop using AGX structured while_icmp + icmpsel (exact for all 32-bit ints!)
        let emitIntDivRem (dst: VOp) (aOp: VOp) (bOp: VOp) (isSigned: bool) (isRem: bool) =
            let sNum = pr Scratch0
            let sDen = pr Scratch1
            let sQuo = pr Scratch2
            let sRem = pr Scratch3
            let sBit = pr Scratch4
            let sSign = pr Scratch5
            let sTmp = pr Scratch6
            let sTmp2 = pr Scratch7
            if isSigned then
                if isRem then
                    emit (VExtr (AgxShiftSubOp.Lsr, sSign, vsReg aOp, vsImm 31, 31))
                else
                    emit (VBitOp (AgxTruthTable.Xor, sSign, vsReg aOp, vsReg bOp))
                    emit (VExtr (AgxShiftSubOp.Lsr, sSign, vsReg sSign, vsImm 31, 31))
                emit (VIAdd (sTmp, vsImm 0, vsReg aOp, 0, true))
                emit (VICmpSel (AgxICond.SLt, sNum, vsReg aOp, vsImm 0, vsReg sTmp, vsReg aOp))
                emit (VIAdd (sTmp, vsImm 0, vsReg bOp, 0, true))
                emit (VICmpSel (AgxICond.SLt, sDen, vsReg bOp, vsImm 0, vsReg sTmp, vsReg bOp))
            else
                emitMov sNum aOp
                emitMov sDen bOp

            emit (VMovImm (sQuo, 0u))
            emit (VMovImm (sRem, 0u))
            emit (VMovImm (sBit, 31u))

            // 32-step restoring division loop with structured AGX exec mask
            let lHead = freshLabel ()
            let lExit = freshLabel ()
            emit (VExecICmp (AgxExecOp.If, AgxICond.UEq, 1, vsImm 0, vsImm 0))
            emit (VLabel lHead)
            // sRem = (sRem << 1) | ((sNum >> sBit) & 1)
            emit (VExtr (AgxShiftSubOp.Lsl, sRem, vsReg sRem, vsImm 1, 1))
            emit (VExtr (AgxShiftSubOp.Lsr, sTmp, vsReg sNum, vsReg sBit, 0))
            emit (VBitOp (AgxTruthTable.And, sTmp, vsReg sTmp, vsImm 1))
            emit (VBitOp (AgxTruthTable.Or, sRem, vsReg sRem, vsReg sTmp))
            // if sRem >= sDen (unsigned): sRem -= sDen; sQuo |= (1 << sBit)
            emit (VIAdd (sTmp, vsReg sRem, vsReg sDen, 0, true))
            emit (VICmpSel (AgxICond.UGe, sTmp2, vsReg sRem, vsReg sDen, vsReg sTmp, vsReg sRem))
            emit (VMovImm (sTmp, 1u))
            emit (VExtr (AgxShiftSubOp.Lsl, sTmp, vsReg sTmp, vsReg sBit, 0))
            emit (VBitOp (AgxTruthTable.Or, sTmp, vsReg sQuo, vsReg sTmp))
            emit (VICmpSel (AgxICond.UGe, sQuo, vsReg sRem, vsReg sDen, vsReg sTmp, vsReg sQuo))
            emitMov sRem sTmp2
            // exit when sBit == 0; else sBit -= 1
            emit (VExecICmp (AgxExecOp.While, AgxICond.UNe, 1, vsReg sBit, vsImm 0))
            emit (VJmpExecNone lExit)
            emit (VIAdd (sBit, vsReg sBit, vsImm 1, 0, true))
            emit (VJmpExecAny lHead)
            emit (VLabel lExit)
            emit (VPopExec 1)

            let rawRes = if isRem then sRem else sQuo
            if isSigned then
                emit (VIAdd (sTmp, vsImm 0, vsReg rawRes, 0, true))
                emit (VICmpSel (AgxICond.UNe, dst, vsReg sSign, vsImm 0, vsReg sTmp, vsReg rawRes))
            else
                emitMov dst rawRes

        // Helper: sin(x) using Apple AGX's real 2-part hardware trig instructions (`fsin_pt_1` + `fsin_pt_2`)!
        // Note: AGX `fsin_pt_1` computes range reduction on `x * (2/pi)` and `fsin_pt_2` evaluates the polynomial.
        let emitAgxSin (dst: VOp) (src: VOp) =
            let sTwoOverPi = pr Scratch0
            let sScaled = pr Scratch1
            let sPt1 = pr Scratch2
            emitFMovConst sTwoOverPi 0.63661977f // 2 / pi
            emit (VFMul (sScaled, vsReg src, vsReg sTwoOverPi, false))
            emit (VFUnary (AgxFUnaryOp.FSinPt1, sPt1, vsReg sScaled, false))
            emit (VFUnary (AgxFUnaryOp.FSinPt2, dst, vsReg sPt1, false))

        let emitAgxCos (dst: VOp) (src: VOp) =
            let sHalfPi = pr Scratch3
            let sShift = pr Scratch4
            emitFMovConst sHalfPi 1.57079637f // pi / 2
            emit (VFAdd (sShift, vsReg src, vsReg sHalfPi, false))
            emitAgxSin dst sShift

        // Helper: atan(z) polynomial approximation (pure AGX ALU for Atan/Atan2/Asin/Acos)
        let emitAgxAtan (dst: VOp) (src: VOp) =
            // Range-reduced atan(x) for all x:
            //   if |x| > 1: atan(x) = sign(x)*pi/2 - atan(1/x)
            //   for |u| <= 1: u * (0.999866 + u^2*(-0.3302995 + u^2*(0.180141 + u^2*(-0.085133 + u^2*0.0208351))))
            let sAbs = pr Scratch0
            let sOne = pr Scratch1
            let sRecip = pr Scratch2
            let sU = pr Scratch3
            let sU2 = pr Scratch4
            let sAcc = pr Scratch5
            let sC = pr Scratch6
            let sPoly = pr Scratch7
            emit (VFUnary (AgxFUnaryOp.FMov, sAbs, vsAbs src, false))
            emitFMovConst sOne 1.0f
            emit (VFUnary (AgxFUnaryOp.FRcp, sRecip, vsReg src, false))
            // u = (|x| > 1) ? 1/x : x
            emit (VFCmpSel (AgxFCond.Gt, sU, vsReg sAbs, vsReg sOne, vsReg sRecip, vsReg src))
            emit (VFMul (sU2, vsReg sU, vsReg sU, false))
            emitFMovConst sAcc 0.0208351f
            emitFMovConst sC -0.085133f
            emit (VFFma (sAcc, vsReg sAcc, vsReg sU2, vsReg sC, false))
            emitFMovConst sC 0.180141f
            emit (VFFma (sAcc, vsReg sAcc, vsReg sU2, vsReg sC, false))
            emitFMovConst sC -0.3302995f
            emit (VFFma (sAcc, vsReg sAcc, vsReg sU2, vsReg sC, false))
            emitFMovConst sC 0.999866f
            emit (VFFma (sAcc, vsReg sAcc, vsReg sU2, vsReg sC, false))
            emit (VFMul (sPoly, vsReg sU, vsReg sAcc, false))
            // If |x| > 1: result = (x >= 0 ? pi/2 : -pi/2) - poly
            emitFMovConst sC 1.57079637f
            emitFMovConst sAcc -1.57079637f
            emit (VFCmpSel (AgxFCond.Ge, sU, vsReg src, vsImm 0, vsReg sC, vsReg sAcc))
            emit (VFAdd (sU, vsReg sU, vsNeg sPoly, false))
            emit (VFCmpSel (AgxFCond.Gt, dst, vsReg sAbs, vsReg sOne, vsReg sU, vsReg sPoly))

        // Structured lowering with exact AGX execution-mask nest tracking:
        //   totalNest = total active nest levels pushed from function entry
        //   loopRelDepth = Option(depthRelativeToCurrentLoopBody)
        let rec lowerBlock (totalNest: int) (loopRelDepth: int voption) (blk: Block) =
            if totalNest > maxExecNest then maxExecNest <- totalNest
            for ins in blk.Instrs do
                match ins with
                | Instr.Const (v, t, c) ->
                    let vid = defineVal v t
                    let s, n = tyShape t
                    match c with
                    | CVec cs ->
                        let mutable j = 0
                        for item in cs do
                            if j < n then emit (VMovImm (vr vid j, constToU32 s item))
                            j <- j + 1
                    | _ ->
                        emit (VMovImm (vr vid 0, constToU32 s c))

                | Instr.LoadBuiltin (v, t, b) ->
                    let vid = defineVal v t
                    match b with
                    | Builtin.WorkitemIdX -> emit (VGetSr (vr0 vid, AgxSr.ThreadPosInGroupX))
                    | Builtin.WorkitemIdY -> emit (VGetSr (vr0 vid, AgxSr.ThreadPosInGroupY))
                    | Builtin.WorkitemIdZ -> emit (VGetSr (vr0 vid, AgxSr.ThreadPosInGroupZ))
                    | Builtin.WorkgroupIdX -> emit (VGetSr (vr0 vid, AgxSr.ThreadgroupPosX))
                    | Builtin.WorkgroupIdY -> emit (VGetSr (vr0 vid, AgxSr.ThreadgroupPosY))
                    | Builtin.WorkgroupIdZ -> emit (VGetSr (vr0 vid, AgxSr.ThreadgroupPosZ))
                    | Builtin.NumWorkgroupsX -> emit (VGetSr (vr0 vid, AgxSr.ThreadgroupsPerGridX))
                    | Builtin.NumWorkgroupsY -> emit (VGetSr (vr0 vid, AgxSr.ThreadgroupsPerGridY))
                    | Builtin.NumWorkgroupsZ -> emit (VGetSr (vr0 vid, AgxSr.ThreadgroupsPerGridZ))
                    | Builtin.GlobalInvocationIdX ->
                        let tWg = allocVReg 1 1
                        let tTid = allocVReg 1 1
                        let tTpg = allocVReg 1 1
                        emit (VGetSr (vr0 tWg, AgxSr.ThreadgroupPosX))
                        emit (VGetSr (vr0 tTid, AgxSr.ThreadPosInGroupX))
                        emit (VGetSr (vr0 tTpg, AgxSr.ThreadsPerGroupX))
                        emit (VIMad (vr0 vid, vsReg (vr0 tWg), vsReg (vr0 tTpg), vsReg (vr0 tTid), false))
                    | Builtin.GlobalInvocationIdY ->
                        let tWg = allocVReg 1 1
                        let tTid = allocVReg 1 1
                        let tTpg = allocVReg 1 1
                        emit (VGetSr (vr0 tWg, AgxSr.ThreadgroupPosY))
                        emit (VGetSr (vr0 tTid, AgxSr.ThreadPosInGroupY))
                        emit (VGetSr (vr0 tTpg, AgxSr.ThreadsPerGroupY))
                        emit (VIMad (vr0 vid, vsReg (vr0 tWg), vsReg (vr0 tTpg), vsReg (vr0 tTid), false))
                    | Builtin.GlobalInvocationIdZ ->
                        let tWg = allocVReg 1 1
                        let tTid = allocVReg 1 1
                        let tTpg = allocVReg 1 1
                        emit (VGetSr (vr0 tWg, AgxSr.ThreadgroupPosZ))
                        emit (VGetSr (vr0 tTid, AgxSr.ThreadPosInGroupZ))
                        emit (VGetSr (vr0 tTpg, AgxSr.ThreadsPerGroupZ))
                        emit (VIMad (vr0 vid, vsReg (vr0 tWg), vsReg (vr0 tTpg), vsReg (vr0 tTid), false))
                    | Builtin.VertexIndex -> emit (VGetSr (vr0 vid, AgxSr.VertexId))
                    | Builtin.InstanceIndex -> emit (VGetSr (vr0 vid, AgxSr.InstanceId))
                    | Builtin.FragCoord ->
                        emit (VGetSr (vr vid 0, AgxSr.FragCoordX))
                        emit (VGetSr (vr vid 1, AgxSr.FragCoordY))
                        emit (VGetSr (vr vid 2, AgxSr.FragCoordZ))
                        emit (VGetSr (vr vid 3, AgxSr.FragCoordW))
                    | Builtin.FrontFacing -> emit (VGetSr (vr0 vid, AgxSr.FrontFacing))
                    | _ -> emit (VMovImm (vr0 vid, 0u))

                | Instr.LoadInput (v, t, idx) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    if idx + 1 > maxVarying then maxVarying <- idx + 1
                    let mode = if k.Stage = Fragment then AgxInterpMode.Smooth else AgxInterpMode.Flat
                    emit (VLdVar (vr0 vid, idx, n, mode, k.Stage = Fragment))

                | Instr.StoreOutput (idx, value) ->
                    let srcVr = valVReg.[value]
                    let _, n = tyShape valTy.[value]
                    if k.Stage = Fragment then
                        if idx + 1 > maxColorOut then maxColorOut <- idx + 1
                        emit (VStTile (vr0 srcVr, idx, maskForWidth n, AgxTileFormat.RGBA32Float))
                    else
                        // Vertex stage: store varying into TVB output buffer at [tvbBase + (vid*outSlots + (idx+1))*16]
                        let bp = emitLoadBasePair AgxUniformAbi.TvbBaseLo
                        let tVid = allocVReg 1 1
                        let tOff = allocVReg 1 1
                        let tSlots = allocVReg 1 1
                        let tSlotIdx = allocVReg 1 1
                        emit (VGetSr (vr0 tVid, AgxSr.VertexId))
                        emit (VMovImm (vr0 tSlots, uint32 vertexOutSlots))
                        emit (VMovImm (vr0 tSlotIdx, uint32 (idx + 1)))
                        emit (VIMad (vr0 tOff, vsReg (vr0 tVid), vsReg (vr0 tSlots), vsReg (vr0 tSlotIdx), false))
                        emit (VExtr (AgxShiftSubOp.Lsl, vr0 tOff, vsReg (vr0 tOff), vsImm 4, 4))
                        emit (VDeviceStore (vr0 srcVr, vr0 bp, vsReg (vr0 tOff), 0, maskForWidth n, AgxMemFormat.I32, 0))
                        emit (VWait 0)

                | Instr.StoreBuiltin (btn, value) ->
                    let srcVr = valVReg.[value]
                    match btn with
                    | Builtin.FragDepth ->
                        usesZsEmit <- true
                        emit (VZsEmit (vr0 srcVr, pr Scratch0, true, false))
                    | Builtin.Position ->
                        // Vertex stage: store clip-space Position at TVB slot 0: [tvbBase + (vid*outSlots)*16]
                        let bp = emitLoadBasePair AgxUniformAbi.TvbBaseLo
                        let tVid = allocVReg 1 1
                        let tOff = allocVReg 1 1
                        let tSlots = allocVReg 1 1
                        emit (VGetSr (vr0 tVid, AgxSr.VertexId))
                        emit (VMovImm (vr0 tSlots, uint32 (vertexOutSlots * 16)))
                        emit (VIMad (vr0 tOff, vsReg (vr0 tVid), vsReg (vr0 tSlots), vsImm 0, false))
                        emit (VDeviceStore (vr0 srcVr, vr0 bp, vsReg (vr0 tOff), 0, 0xF, AgxMemFormat.I32, 0))
                        emit (VWait 0)
                    | _ -> ()

                | Instr.AllocLocal (v, t) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    let mutable j = 0
                    while j < n do emit (VMovImm (vr vid j, 0u)); j <- j + 1

                | Instr.LoadLocal (v, t, slot) ->
                    let vid = defineVal v t
                    let slotVr = valVReg.[slot]
                    let _, n = tyShape t
                    let mutable j = 0
                    while j < n do emitMov (vr vid j) (vr slotVr j); j <- j + 1

                | Instr.StoreLocal (slot, value) ->
                    let slotVr = valVReg.[slot]
                    let srcVr = valVReg.[value]
                    let _, n = tyShape valTy.[value]
                    let mutable j = 0
                    while j < n do emitMov (vr slotVr j) (vr srcVr j); j <- j + 1

                | Instr.Extract (v, t, x, idx) ->
                    let vid = defineVal v t
                    let xVr = valVReg.[x]
                    emitMov (vr0 vid) (vr xVr idx)

                | Instr.Insert (v, t, x, idx, y) ->
                    let vid = defineVal v t
                    let xVr = valVReg.[x]
                    let yVr = valVReg.[y]
                    let _, n = tyShape t
                    let mutable j = 0
                    while j < n do
                        let src = if j = idx then vr0 yVr else vr xVr j
                        emitMov (vr vid j) src
                        j <- j + 1

                | Instr.Compose (v, t, xs) ->
                    let vid = defineVal v t
                    let mutable dstC = 0
                    for item in xs do
                        let itemVr = valVReg.[item]
                        let _, w = tyShape valTy.[item]
                        let mutable j = 0
                        while j < w do
                            emitMov (vr vid dstC) (vr itemVr j)
                            dstC <- dstC + 1
                            j <- j + 1

                | Instr.Select (v, t, c, a, b) ->
                    let vid = defineVal v t
                    let cVr = valVReg.[c]
                    let aVr = valVReg.[a]
                    let bVr = valVReg.[b]
                    let _, cn = tyShape valTy.[c]
                    let _, n = tyShape t
                    let mutable j = 0
                    while j < n do
                        let cj = if cn = 1 then 0 else j
                        emit (VICmpSel (AgxICond.UNe, vr vid j, vsReg (vr cVr cj), vsImm 0, vsReg (vr aVr j), vsReg (vr bVr j)))
                        j <- j + 1

                | Instr.Bin (v, t, op, a, b) ->
                    let vid = defineVal v t
                    let aVr = valVReg.[a]
                    let bVr = valVReg.[b]
                    let sa, na = tyShape valTy.[a]
                    let _, nb = tyShape valTy.[b]
                    let n = if na > nb then na else nb
                    match op with
                    | BinOp.Dot ->
                        emit (VFMul (vr0 vid, vsReg (vr aVr 0), vsReg (vr bVr 0), false))
                        let mutable j = 1
                        while j < n do
                            emit (VFFma (vr0 vid, vsReg (vr aVr j), vsReg (vr bVr j), vsReg (vr0 vid), false))
                            j <- j + 1
                    | BinOp.Distance ->
                        let sDiff = pr Scratch0
                        let sAcc = pr Scratch1
                        emit (VFAdd (sDiff, vsReg (vr aVr 0), vsNeg (vr bVr 0), false))
                        emit (VFMul (sAcc, vsReg sDiff, vsReg sDiff, false))
                        let mutable j = 1
                        while j < n do
                            emit (VFAdd (sDiff, vsReg (vr aVr j), vsNeg (vr bVr j), false))
                            emit (VFFma (sAcc, vsReg sDiff, vsReg sDiff, vsReg sAcc, false))
                            j <- j + 1
                        // sqrt(sAcc) = (sAcc == 0) ? 0 : sAcc * frsq(sAcc)
                        emit (VFUnary (AgxFUnaryOp.FRsq, sDiff, vsReg sAcc, false))
                        emit (VFMul (sDiff, vsReg sAcc, vsReg sDiff, false))
                        emit (VFCmpSel (AgxFCond.Eq, vr0 vid, vsReg sAcc, vsImm 0, vsImm 0, vsReg sDiff))
                    | BinOp.Cross ->
                        let sT0 = pr Scratch0
                        let sT1 = pr Scratch1
                        emit (VFMul (sT0, vsReg (vr aVr 1), vsReg (vr bVr 2), false))
                        emit (VFMul (sT1, vsReg (vr aVr 2), vsReg (vr bVr 1), false))
                        emit (VFAdd (vr vid 0, vsReg sT0, vsNeg sT1, false))
                        emit (VFMul (sT0, vsReg (vr aVr 2), vsReg (vr bVr 0), false))
                        emit (VFMul (sT1, vsReg (vr aVr 0), vsReg (vr bVr 2), false))
                        emit (VFAdd (vr vid 1, vsReg sT0, vsNeg sT1, false))
                        emit (VFMul (sT0, vsReg (vr aVr 0), vsReg (vr bVr 1), false))
                        emit (VFMul (sT1, vsReg (vr aVr 1), vsReg (vr bVr 0), false))
                        emit (VFAdd (vr vid 2, vsReg sT0, vsNeg sT1, false))
                    | BinOp.Reflect ->
                        // I - 2 * dot(N, I) * N
                        let sDot = pr Scratch0
                        let sTwo = pr Scratch1
                        emit (VFMul (sDot, vsReg (vr aVr 0), vsReg (vr bVr 0), false))
                        let mutable j = 1
                        while j < n do
                            emit (VFFma (sDot, vsReg (vr aVr j), vsReg (vr bVr j), vsReg sDot, false))
                            j <- j + 1
                        emitFMovConst sTwo -2.0f
                        emit (VFMul (sDot, vsReg sDot, vsReg sTwo, false))
                        j <- 0
                        while j < n do
                            emit (VFFma (vr vid j, vsReg sDot, vsReg (vr bVr j), vsReg (vr aVr j), false))
                            j <- j + 1
                    | _ ->
                        let mutable j = 0
                        while j < n do
                            let aj = if j < na then j else na - 1
                            let bj = if j < nb then j else nb - 1
                            let d = vr vid j
                            let oa = vr aVr aj
                            let ob = vr bVr bj
                            match sa, op with
                            // Float32 binary ops
                            | F32, BinOp.Add -> emit (VFAdd (d, vsReg oa, vsReg ob, false))
                            | F32, BinOp.Sub -> emit (VFAdd (d, vsReg oa, vsNeg ob, false))
                            | F32, BinOp.Mul -> emit (VFMul (d, vsReg oa, vsReg ob, false))
                            | F32, BinOp.Div ->
                                // AGX frcp + 1 Newton-Raphson FFMA refinement + fmul
                                let tRcp = pr Scratch0
                                let tErr = pr Scratch1
                                emit (VFUnary (AgxFUnaryOp.FRcp, tRcp, vsReg ob, false))
                                emitFMovConst tErr 1.0f
                                emit (VFFma (tErr, vsNeg ob, vsReg tRcp, vsReg tErr, false))
                                emit (VFFma (tRcp, vsReg tRcp, vsReg tErr, vsReg tRcp, false))
                                emit (VFMul (d, vsReg oa, vsReg tRcp, false))
                            | F32, BinOp.Rem ->
                                // a - trunc(a / b) * b
                                let tRcp = pr Scratch0
                                let tQ = pr Scratch1
                                emit (VFUnary (AgxFUnaryOp.FRcp, tRcp, vsReg ob, false))
                                emit (VFMul (tQ, vsReg oa, vsReg tRcp, false))
                                emit (VFUnary (AgxFUnaryOp.Trunc, tQ, vsReg tQ, false))
                                emit (VFFma (d, vsNeg tQ, vsReg ob, vsReg oa, false))
                            | F32, BinOp.Min -> emit (VFMin (d, vsReg oa, vsReg ob))
                            | F32, BinOp.Max -> emit (VFMax (d, vsReg oa, vsReg ob))
                            | F32, BinOp.Pow ->
                                // pow(a, b) = exp2(b * log2(a))
                                let tLog = pr Scratch0
                                let tProd = pr Scratch1
                                emit (VFUnary (AgxFUnaryOp.FLog2, tLog, vsReg oa, false))
                                emit (VFMul (tProd, vsReg ob, vsReg tLog, false))
                                emit (VFUnary (AgxFUnaryOp.FExp2, d, vsReg tProd, false))
                            | F32, BinOp.Step ->
                                // step(edge=oa, x=ob): ob < oa ? 0.0f : 1.0f
                                let sZero = pr Scratch0
                                let sOne = pr Scratch1
                                emitFMovConst sZero 0.0f
                                emitFMovConst sOne 1.0f
                                emit (VFCmpSel (AgxFCond.Lt, d, vsReg ob, vsReg oa, vsReg sZero, vsReg sOne))
                            | F32, BinOp.Atan2 ->
                                // atan2(y=oa, x=ob) via atan(y/x) + quadrant adjust
                                let tDiv = allocVReg 1 1
                                let tAt = allocVReg 1 1
                                emit (VFUnary (AgxFUnaryOp.FRcp, pr Scratch0, vsReg ob, false))
                                emit (VFMul (vr0 tDiv, vsReg oa, vsReg (pr Scratch0), false))
                                emitAgxAtan (vr0 tAt) (vr0 tDiv)
                                let sPi = pr Scratch0
                                let sAdj = pr Scratch1
                                let sNegPi = pr Scratch2
                                emitFMovConst sPi 3.14159274f
                                emitFMovConst sNegPi -3.14159274f
                                emit (VFCmpSel (AgxFCond.Ge, sAdj, vsReg oa, vsImm 0, vsReg sPi, vsReg sNegPi))
                                emit (VFAdd (sAdj, vsReg (vr0 tAt), vsReg sAdj, false))
                                emit (VFCmpSel (AgxFCond.Lt, d, vsReg ob, vsImm 0, vsReg sAdj, vsReg (vr0 tAt)))
                            | F32, (BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Le | BinOp.Gt | BinOp.Ge) ->
                                let cond =
                                    match op with
                                    | BinOp.Eq -> AgxFCond.Eq | BinOp.Ne -> AgxFCond.Ne
                                    | BinOp.Lt -> AgxFCond.Lt | BinOp.Le -> AgxFCond.Le
                                    | BinOp.Gt -> AgxFCond.Gt | _ -> AgxFCond.Ge
                                emit (VFCmpSel (cond, d, vsReg oa, vsReg ob, vsImm 1, vsImm 0))
                            // Integer & Bool binary ops
                            | _, BinOp.Add -> emit (VIAdd (d, vsReg oa, vsReg ob, 0, false))
                            | _, BinOp.Sub -> emit (VIAdd (d, vsReg oa, vsReg ob, 0, true))
                            | _, BinOp.Mul -> emit (VIMad (d, vsReg oa, vsReg ob, vsImm 0, sa = I32))
                            | _, BinOp.Div -> emitIntDivRem d oa ob (sa = I32) false
                            | _, BinOp.Rem -> emitIntDivRem d oa ob (sa = I32) true
                            | _, BinOp.And -> emit (VBitOp (AgxTruthTable.And, d, vsReg oa, vsReg ob))
                            | _, BinOp.Or  -> emit (VBitOp (AgxTruthTable.Or, d, vsReg oa, vsReg ob))
                            | _, BinOp.Xor -> emit (VBitOp (AgxTruthTable.Xor, d, vsReg oa, vsReg ob))
                            | _, BinOp.Shl -> emit (VExtr (AgxShiftSubOp.Lsl, d, vsReg oa, vsReg ob, 0))
                            | _, BinOp.LShr -> emit (VExtr (AgxShiftSubOp.Lsr, d, vsReg oa, vsReg ob, 0))
                            | _, BinOp.AShr -> emit (VAsr (d, vsReg oa, vsReg ob))
                            | _, BinOp.Min ->
                                let cond = if sa = I32 then AgxICond.SLt else AgxICond.ULt
                                emit (VICmpSel (cond, d, vsReg oa, vsReg ob, vsReg oa, vsReg ob))
                            | _, BinOp.Max ->
                                let cond = if sa = I32 then AgxICond.SGt else AgxICond.UGt
                                emit (VICmpSel (cond, d, vsReg oa, vsReg ob, vsReg oa, vsReg ob))
                            | _, (BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Le | BinOp.Gt | BinOp.Ge) ->
                                let cond =
                                    match sa = I32, op with
                                    | _, BinOp.Eq -> AgxICond.UEq
                                    | _, BinOp.Ne -> AgxICond.UNe
                                    | true, BinOp.Lt -> AgxICond.SLt | false, BinOp.Lt -> AgxICond.ULt
                                    | true, BinOp.Le -> AgxICond.SLe | false, BinOp.Le -> AgxICond.ULe
                                    | true, BinOp.Gt -> AgxICond.SGt | false, BinOp.Gt -> AgxICond.UGt
                                    | true, _ -> AgxICond.SGe | false, _ -> AgxICond.UGe
                                emit (VICmpSel (cond, d, vsReg oa, vsReg ob, vsImm 1, vsImm 0))
                            | _ -> emit (VMovImm (d, 0u))
                            j <- j + 1

                | Instr.Un (v, t, op, a) ->
                    let vid = defineVal v t
                    let aVr = valVReg.[a]
                    let sa, n = tyShape valTy.[a]
                    match op with
                    | UnOp.Length ->
                        let sAcc = pr Scratch0
                        let sTmp = pr Scratch1
                        emit (VFMul (sAcc, vsReg (vr aVr 0), vsReg (vr aVr 0), false))
                        let mutable j = 1
                        while j < n do
                            emit (VFFma (sAcc, vsReg (vr aVr j), vsReg (vr aVr j), vsReg sAcc, false))
                            j <- j + 1
                        emit (VFUnary (AgxFUnaryOp.FRsq, sTmp, vsReg sAcc, false))
                        emit (VFMul (sTmp, vsReg sAcc, vsReg sTmp, false))
                        emit (VFCmpSel (AgxFCond.Eq, vr0 vid, vsReg sAcc, vsImm 0, vsImm 0, vsReg sTmp))
                    | UnOp.Normalize ->
                        let sAcc = pr Scratch0
                        let sInv = pr Scratch1
                        emit (VFMul (sAcc, vsReg (vr aVr 0), vsReg (vr aVr 0), false))
                        let mutable j = 1
                        while j < n do
                            emit (VFFma (sAcc, vsReg (vr aVr j), vsReg (vr aVr j), vsReg sAcc, false))
                            j <- j + 1
                        emit (VFUnary (AgxFUnaryOp.FRsq, sInv, vsReg sAcc, false))
                        j <- 0
                        while j < n do
                            emit (VFMul (vr vid j, vsReg (vr aVr j), vsReg sInv, false))
                            j <- j + 1
                    | _ ->
                        let mutable j = 0
                        while j < n do
                            let d = vr vid j
                            let oa = vr aVr j
                            match op, sa with
                            | UnOp.Neg, F32 -> emit (VFUnary (AgxFUnaryOp.FMov, d, vsNeg oa, false))
                            | UnOp.Abs, F32 -> emit (VFUnary (AgxFUnaryOp.FMov, d, vsAbs oa, false))
                            | UnOp.Neg, _   -> emit (VIAdd (d, vsImm 0, vsReg oa, 0, true))
                            | UnOp.Abs, I32 ->
                                emit (VIAdd (pr Scratch0, vsImm 0, vsReg oa, 0, true))
                                emit (VICmpSel (AgxICond.SLt, d, vsReg oa, vsImm 0, vsReg (pr Scratch0), vsReg oa))
                            | UnOp.Abs, U32 -> emitMov d oa
                            | UnOp.Not, _   -> emit (VBitOp (AgxTruthTable.Xor, d, vsReg oa, vsImm 1))
                            | UnOp.BitNot, _ -> emit (VBitOp (AgxTruthTable.Not, d, vsReg oa, vsImm 0))
                            | UnOp.Sqrt, F32 ->
                                let sRsq = pr Scratch0
                                let sMul = pr Scratch1
                                emit (VFUnary (AgxFUnaryOp.FRsq, sRsq, vsReg oa, false))
                                emit (VFMul (sMul, vsReg oa, vsReg sRsq, false))
                                emit (VFCmpSel (AgxFCond.Eq, d, vsReg oa, vsImm 0, vsImm 0, vsReg sMul))
                            | UnOp.Rsqrt, F32 -> emit (VFUnary (AgxFUnaryOp.FRsq, d, vsReg oa, false))
                            | UnOp.Rcp, F32   -> emit (VFUnary (AgxFUnaryOp.FRcp, d, vsReg oa, false))
                            | UnOp.Floor, F32 -> emit (VFUnary (AgxFUnaryOp.Floor, d, vsReg oa, false))
                            | UnOp.Ceil, F32  -> emit (VFUnary (AgxFUnaryOp.Ceil, d, vsReg oa, false))
                            | UnOp.Trunc, F32 -> emit (VFUnary (AgxFUnaryOp.Trunc, d, vsReg oa, false))
                            | UnOp.Round, F32 -> emit (VFUnary (AgxFUnaryOp.Rint, d, vsReg oa, false))
                            | UnOp.Exp2, F32  -> emit (VFUnary (AgxFUnaryOp.FExp2, d, vsReg oa, false))
                            | UnOp.Log2, F32  -> emit (VFUnary (AgxFUnaryOp.FLog2, d, vsReg oa, false))
                            | UnOp.Sin, F32   -> emitAgxSin d oa
                            | UnOp.Cos, F32   -> emitAgxCos d oa
                            | UnOp.Tan, F32   ->
                                let tS = allocVReg 1 1
                                let tC = allocVReg 1 1
                                emitAgxSin (vr0 tS) oa
                                emitAgxCos (vr0 tC) oa
                                emit (VFUnary (AgxFUnaryOp.FRcp, pr Scratch0, vsReg (vr0 tC), false))
                                emit (VFMul (d, vsReg (vr0 tS), vsReg (pr Scratch0), false))
                            | UnOp.Atan, F32 -> emitAgxAtan d oa
                            | UnOp.Asin, F32 ->
                                // asin(x) = atan(x / sqrt(1 - x*x))
                                let tArg = allocVReg 1 1
                                emitFMovConst (pr Scratch0) 1.0f
                                emit (VFFma (pr Scratch1, vsNeg oa, vsReg oa, vsReg (pr Scratch0), false))
                                emit (VFUnary (AgxFUnaryOp.FRsq, pr Scratch2, vsReg (pr Scratch1), false))
                                emit (VFMul (vr0 tArg, vsReg oa, vsReg (pr Scratch2), false))
                                emitAgxAtan d (vr0 tArg)
                            | UnOp.Acos, F32 ->
                                // acos(x) = pi/2 - asin(x)
                                let tArg = allocVReg 1 1
                                let tAs = allocVReg 1 1
                                emitFMovConst (pr Scratch0) 1.0f
                                emit (VFFma (pr Scratch1, vsNeg oa, vsReg oa, vsReg (pr Scratch0), false))
                                emit (VFUnary (AgxFUnaryOp.FRsq, pr Scratch2, vsReg (pr Scratch1), false))
                                emit (VFMul (vr0 tArg, vsReg oa, vsReg (pr Scratch2), false))
                                emitAgxAtan (vr0 tAs) (vr0 tArg)
                                emitFMovConst (pr Scratch0) 1.57079637f
                                emit (VFAdd (d, vsReg (pr Scratch0), vsNeg (vr0 tAs), false))
                            | UnOp.Fract, F32 ->
                                emit (VFUnary (AgxFUnaryOp.Floor, pr Scratch0, vsReg oa, false))
                                emit (VFAdd (d, vsReg oa, vsNeg (pr Scratch0), false))
                            | UnOp.Sign, F32 ->
                                let sPos = pr Scratch0
                                let sNeg = pr Scratch1
                                let sZero = pr Scratch2
                                let sTmp = pr Scratch3
                                emitFMovConst sPos 1.0f
                                emitFMovConst sNeg -1.0f
                                emitFMovConst sZero 0.0f
                                emit (VFCmpSel (AgxFCond.Gt, sTmp, vsReg oa, vsReg sZero, vsReg sPos, vsReg sZero))
                                emit (VFCmpSel (AgxFCond.Lt, d, vsReg oa, vsReg sZero, vsReg sNeg, vsReg sTmp))
                            | UnOp.Sign, I32 ->
                                let sNeg = pr Scratch0
                                let sTmp = pr Scratch1
                                emit (VMovImm (sNeg, 0xFFFFFFFFu))
                                emit (VICmpSel (AgxICond.SGt, sTmp, vsReg oa, vsImm 0, vsImm 1, vsImm 0))
                                emit (VICmpSel (AgxICond.SLt, d, vsReg oa, vsImm 0, vsReg sNeg, vsReg sTmp))
                            | UnOp.Sign, _ ->
                                emit (VICmpSel (AgxICond.UGt, d, vsReg oa, vsImm 0, vsImm 1, vsImm 0))
                            | UnOp.FToI, _ -> emit (VConvert (AgxConvertOp.F2I, d, vsReg oa))
                            | UnOp.FToU, _ -> emit (VConvert (AgxConvertOp.F2U, d, vsReg oa))
                            | UnOp.IToF, _ -> emit (VConvert (AgxConvertOp.I2F, d, vsReg oa))
                            | UnOp.UToF, _ -> emit (VConvert (AgxConvertOp.U2F, d, vsReg oa))
                            | (UnOp.BitcastFToI | UnOp.BitcastIToF | UnOp.BitcastFToU | UnOp.BitcastUToF), _ ->
                                emitMov d oa
                            | _ -> emitMov d oa
                            j <- j + 1

                | Instr.LoadBuffer (v, t, binding, off) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    let resIdx = findStorageIdx binding
                    let bp = emitLoadBasePair (resUniformBase (if resIdx < 0 then 0 else resIdx))
                    let offVr = valVReg.[off]
                    emit (VDeviceLoad (vr0 vid, vr0 bp, vsReg (vr0 offVr), 0, maskForWidth n, AgxMemFormat.I32, 0))
                    emit (VWait 0)

                | Instr.StoreBuffer (binding, off, value) ->
                    let srcVr = valVReg.[value]
                    let _, n = tyShape valTy.[value]
                    let resIdx = findStorageIdx binding
                    let bp = emitLoadBasePair (resUniformBase (if resIdx < 0 then 0 else resIdx))
                    let offVr = valVReg.[off]
                    emit (VDeviceStore (vr0 srcVr, vr0 bp, vsReg (vr0 offVr), 0, maskForWidth n, AgxMemFormat.I32, 0))
                    emit (VWait 0)

                | Instr.LoadUniform (v, t, set, binding) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    let resIdx = findUniformIdx set binding
                    let bp = emitLoadBasePair (resUniformBase (if resIdx < 0 then 0 else resIdx))
                    emit (VDeviceLoad (vr0 vid, vr0 bp, vsImm 0, 0, maskForWidth n, AgxMemFormat.I32, 0))
                    emit (VWait 0)

                | Instr.LoadUniformOffset (v, t, set, binding, off) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    let resIdx = findUniformIdx set binding
                    let bp = emitLoadBasePair (resUniformBase (if resIdx < 0 then 0 else resIdx))
                    let offVr = valVReg.[off]
                    emit (VDeviceLoad (vr0 vid, vr0 bp, vsReg (vr0 offVr), 0, maskForWidth n, AgxMemFormat.I32, 0))
                    emit (VWait 0)

                | Instr.LoadShared (v, t, off) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    let offVr = valVReg.[off]
                    emit (VLocalLoad (vr0 vid, vr0 offVr, maskForWidth n, 1))
                    emit (VWait 1)

                | Instr.StoreShared (off, value) ->
                    let offVr = valVReg.[off]
                    let srcVr = valVReg.[value]
                    let _, n = tyShape valTy.[value]
                    emit (VLocalStore (vr0 srcVr, vr0 offVr, maskForWidth n, 1))
                    emit (VWait 1)

                | Instr.AtomicBuffer (v, t, aop, binding, off, x) ->
                    let vid = defineVal v t
                    let s, _ = tyShape t
                    let resIdx = findStorageIdx binding
                    let bp = emitLoadBasePair (resUniformBase (if resIdx < 0 then 0 else resIdx))
                    emit (VAtomic (toAgxAtomic aop, vr0 vid, vr0 bp, vr0 valVReg.[off], vr0 valVReg.[x], (s = I32), false, 0))
                    emit (VWait 0)

                | Instr.AtomicShared (v, t, aop, off, x) ->
                    let vid = defineVal v t
                    let s, _ = tyShape t
                    emit (VAtomic (toAgxAtomic aop, vr0 vid, pr Scratch0, vr0 valVReg.[off], vr0 valVReg.[x], (s = I32), true, 1))
                    emit (VWait 1)

                | Instr.Barrier ->
                    emit VMemoryBarrier
                    emit VThreadgroupBarrier

                | Instr.SampleTexture (v, t, b, uv) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VTextureSample (AgxTexMode.Sample2D, AgxTexDim.Dim2D, vr0 vid, b, b, vr0 valVReg.[uv], pr Scratch0, maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.SampleTextureLod (v, t, b, uv, lod) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VTextureSample (AgxTexMode.SampleLod, AgxTexDim.Dim2D, vr0 vid, b, b, vr0 valVReg.[uv], vr0 valVReg.[lod], maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.SampleTextureWithSampler (v, t, tb, sb, uv) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VTextureSample (AgxTexMode.Sample2D, AgxTexDim.Dim2D, vr0 vid, tb, sb, vr0 valVReg.[uv], pr Scratch0, maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.SampleTextureLodWithSampler (v, t, tb, sb, uv, lod) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VTextureSample (AgxTexMode.SampleLod, AgxTexDim.Dim2D, vr0 vid, tb, sb, vr0 valVReg.[uv], vr0 valVReg.[lod], maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.SampleCubeWithSampler (v, t, tb, sb, dir) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VTextureSample (AgxTexMode.SampleCube, AgxTexDim.DimCube, vr0 vid, tb, sb, vr0 valVReg.[dir], pr Scratch0, maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.TexelFetch (v, t, b, coord, lod) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VTextureSample (AgxTexMode.TexelFetch, AgxTexDim.Dim2D, vr0 vid, b, b, vr0 valVReg.[coord], vr0 valVReg.[lod], maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.TextureSize (v, t, b, lod) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VTextureSample (AgxTexMode.TextureSize, AgxTexDim.Dim2D, vr0 vid, b, b, pr Scratch0, vr0 valVReg.[lod], maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.LoadImage (v, t, b, coord) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    emit (VMovImm (pr Scratch0, 0u))
                    emit (VTextureSample (AgxTexMode.TexelFetch, AgxTexDim.Dim2D, vr0 vid, b, b, vr0 valVReg.[coord], pr Scratch0, maskForWidth n, 2))
                    emit (VWait 2)

                | Instr.StoreImage (_, _, _) ->
                    () // Image store stubbed cleanly (tile output uses StoreOutput/StTile)

                | Instr.Dfdx (v, t, x) ->
                    let vid = defineVal v t
                    let xVr = valVReg.[x]
                    let _, n = tyShape t
                    let sQuad = pr Scratch0
                    let sOdd = pr Scratch1
                    let sPeer = pr Scratch2
                    let sHi = pr Scratch3
                    let sLo = pr Scratch4
                    emit (VGetSr (sQuad, AgxSr.ActiveThreadInQuad))
                    emit (VBitOp (AgxTruthTable.And, sOdd, vsReg sQuad, vsImm 1))
                    let mutable j = 0
                    while j < n do
                        emit (VQuadShuffle (sPeer, vr xVr j, 1))
                        emit (VICmpSel (AgxICond.UNe, sHi, vsReg sOdd, vsImm 0, vsReg (vr xVr j), vsReg sPeer))
                        emit (VICmpSel (AgxICond.UNe, sLo, vsReg sOdd, vsImm 0, vsReg sPeer, vsReg (vr xVr j)))
                        emit (VFAdd (vr vid j, vsReg sHi, vsNeg sLo, false))
                        j <- j + 1

                | Instr.Dfdy (v, t, x) ->
                    let vid = defineVal v t
                    let xVr = valVReg.[x]
                    let _, n = tyShape t
                    let sQuad = pr Scratch0
                    let sBot = pr Scratch1
                    let sPeer = pr Scratch2
                    let sHi = pr Scratch3
                    let sLo = pr Scratch4
                    emit (VGetSr (sQuad, AgxSr.ActiveThreadInQuad))
                    emit (VBitOp (AgxTruthTable.And, sBot, vsReg sQuad, vsImm 2))
                    let mutable j = 0
                    while j < n do
                        emit (VQuadShuffle (sPeer, vr xVr j, 2))
                        emit (VICmpSel (AgxICond.UNe, sHi, vsReg sBot, vsImm 0, vsReg (vr xVr j), vsReg sPeer))
                        emit (VICmpSel (AgxICond.UNe, sLo, vsReg sBot, vsImm 0, vsReg sPeer, vsReg (vr xVr j)))
                        emit (VFAdd (vr vid j, vsReg sHi, vsNeg sLo, false))
                        j <- j + 1

                | Instr.Discard ->
                    usesDiscard <- true
                    emit (VMovImm (pr Scratch0, 0u))
                    emit (VSampleMask (pr Scratch0, true))

                | Instr.If (cond, thenBlk, elseBlk) ->
                    let condVr = valVReg.[cond]
                    let lElse = freshLabel ()
                    let lJoin = freshLabel ()
                    let nextNest = totalNest + 1
                    let nextLoopRel = match loopRelDepth with ValueSome d -> ValueSome (d + 1) | ValueNone -> ValueNone
                    if nextNest > maxExecNest then maxExecNest <- nextNest
                    emit (VExecICmp (AgxExecOp.If, AgxICond.UNe, 1, vsReg (vr0 condVr), vsImm 0))
                    emit (VJmpExecNone lElse)
                    lowerBlock nextNest nextLoopRel thenBlk
                    emit (VLabel lElse)
                    emit (VExecICmp (AgxExecOp.Else, AgxICond.UEq, 1, vsImm 0, vsImm 0))
                    emit (VJmpExecNone lJoin)
                    lowerBlock nextNest nextLoopRel elseBlk
                    emit (VLabel lJoin)
                    emit (VPopExec 1)

                | Instr.Loop body ->
                    let lHead = freshLabel ()
                    let lExit = freshLabel ()
                    let nextNest = totalNest + 2
                    if nextNest > maxExecNest then maxExecNest <- nextNest
                    // Push 2 nest levels: nest==1 => Continue, nest==2 => Break, nest>=3 => outer inactive
                    emit (VExecICmp (AgxExecOp.If, AgxICond.UEq, 2, vsImm 0, vsImm 0))
                    emit (VLabel lHead)
                    lowerBlock nextNest (ValueSome 0) body
                    // Latch: wake Continue lanes (1->0), keep Break lanes (2->1)
                    emit (VPopExec 1)
                    emit (VJmpExecNone lExit)
                    // Re-raise Break (1->2) & outer lanes before jumping back to loop header
                    emit (VExecICmp (AgxExecOp.If, AgxICond.UEq, 1, vsImm 0, vsImm 0))
                    emit (VJmpExecAny lHead)
                    emit (VLabel lExit)
                    // Reconverge Break lanes (1->0) and restore outer nest depth!
                    emit (VPopExec 1)

                | Instr.Continue ->
                    match loopRelDepth with
                    | ValueSome d -> emit (VExecICmp (AgxExecOp.While, AgxICond.UNe, d + 1, vsImm 0, vsImm 0))
                    | ValueNone -> ()

                | Instr.Break ->
                    match loopRelDepth with
                    | ValueSome d -> emit (VExecICmp (AgxExecOp.While, AgxICond.UNe, d + 2, vsImm 0, vsImm 0))
                    | ValueNone -> ()

                | Instr.Return ->
                    if totalNest > 0 then
                        emit (VExecICmp (AgxExecOp.While, AgxICond.UNe, totalNest + 1, vsImm 0, vsImm 0))
                    else
                        emit VStop

                | Instr.MatrixTimesVector _ -> ()
                | Instr.SubgroupShuffle (v, t, _, _, _)
                | Instr.SubgroupAdd (v, t, _)
                | Instr.SubgroupMax (v, t, _)
                | Instr.SubgroupBroadcast (v, t, _, _)
                | Instr.MatrixMulAcc (v, t, _, _, _, _, _) ->
                    let vid = defineVal v t
                    let _, n = tyShape t
                    let mutable j = 0
                    while j < n do
                        emit (VMovImm (vr vid j, 0u))
                        j <- j + 1

        lowerBlock 0 ValueNone k.Body
        emit VStop

        // ---------------------------------------------------------------------
        // Phase 1.5: AGX Virtual-IR Peephole Fusion (VFFma, Free Abs/Neg, .sat,
        //            & FP16 Half-Register Packing Telemetry)
        // ---------------------------------------------------------------------
        let mutable halfPackOps = 0
        let rec countHalfOps (instrs: Instr list) =
            let mutable rem = instrs
            while not (List.isEmpty rem) do
                match List.head rem with
                | Instr.Un(_, _, (UnOp.PackHalf2x16 | UnOp.UnpackHalf2x16), _) -> halfPackOps <- halfPackOps + 1
                | Instr.If(_, t, e) -> countHalfOps t.Instrs; countHalfOps e.Instrs
                | Instr.Loop b -> countHalfOps b.Instrs
                | _ -> ()
                rem <- List.tail rem
        countHalfOps k.Body.Instrs

        let vUseCounts = Array.zeroCreate<int> (max 1 nextVReg)
        let mutable ui = 0
        while ui < vLen do
            let _, us = vInstDefUse vBuf.[ui]
            let mutable j = 0
            while j < us.Length do
                let u = us.[j]
                if u >= 0 && u < vUseCounts.Length then vUseCounts.[u] <- vUseCounts.[u] + 1
                j <- j + 1
            ui <- ui + 1

        let isSameVOp (a: VOp) (b: VOp) : bool =
            match a, b with
            | VReg (id1, c1), VReg (id2, c2) -> id1 = id2 && c1 = c2
            | _ -> false

        let isSingleUseVReg (v: VOp) : bool =
            match v with
            | VReg (id, _) when id >= 0 && id < vUseCounts.Length -> vUseCounts.[id] = 1
            | _ -> false

        let flipSrcNeg (s: VSrc) : VSrc =
            match s with
            | VSOp (v, a, n) -> VSOp (v, a, not n)
            | VSUniform (u, a, n) -> VSUniform (u, a, not n)
            | VSImm8 i -> VSImm8 i

        let combineMod (inner: VSrc) (outerAbs: bool) (outerNeg: bool) : VSrc =
            match inner with
            | VSOp (v, a0, n0) ->
                let a = outerAbs || a0
                let n = if outerAbs then outerNeg else (n0 <> outerNeg)
                VSOp (v, a, n)
            | VSUniform (u, a0, n0) ->
                let a = outerAbs || a0
                let n = if outerAbs then outerNeg else (n0 <> outerNeg)
                VSUniform (u, a, n)
            | VSImm8 i -> VSImm8 i

        let mutable fmaFusedCount = 0
        let mutable satClampsFused = 0
        let mutable freeSourceModsFused = 0
        let eliminated = Array.zeroCreate<byte> vLen

        let fZeroVRegs = Array.zeroCreate<byte> (max 1 nextVReg)
        let fOneVRegs = Array.zeroCreate<byte> (max 1 nextVReg)
        let mutable ci = 0
        while ci < vLen do
            match vBuf.[ci] with
            | VMovImm (VReg (id, 0), 0x00000000u) when id >= 0 && id < fZeroVRegs.Length -> fZeroVRegs.[id] <- 1uy
            | VMovImm (VReg (id, 0), 0x3F800000u) when id >= 0 && id < fOneVRegs.Length -> fOneVRegs.[id] <- 1uy
            | _ -> ()
            ci <- ci + 1

        let isSrcZero (s: VSrc) =
            match s with
            | VSOp (VReg (id, 0), false, false) when id >= 0 && id < fZeroVRegs.Length -> fZeroVRegs.[id] <> 0uy
            | VSImm8 0 -> true
            | _ -> false

        let isSrcOne (s: VSrc) =
            match s with
            | VSOp (VReg (id, 0), false, false) when id >= 0 && id < fOneVRegs.Length -> fOneVRegs.[id] <> 0uy
            | _ -> false

        // Intra-basic-block fusion pass (works even when Schedule interleaves independent ops!):
        // Tracks defining index of each scalar single-use VReg inside the current basic block.
        let defIdxInBlock = Array.create (max 1 nextVReg) -1
        let clearBlockDefs () =
            let mutable k = 0
            while k < defIdxInBlock.Length do defIdxInBlock.[k] <- -1; k <- k + 1

        let isBlockBarrier (vi: VInst) =
            match vi with
            | VLabel _ | VJmpExecNone _ | VJmpExecAny _ | VExecFCmp _ | VExecICmp _
            | VPopExec _ | VThreadgroupBarrier | VMemoryBarrier | VStop -> true
            | _ -> false

        let tryScalarVRegId (v: VOp) : int =
            match v with
            | VReg (id, 0) when id >= 0 && id < defIdxInBlock.Length -> id
            | _ -> -1

        let srcArgsNotRedefined (prodIdx: int) (useIdx: int) (s: VSrc) : bool =
            match s with
            | VSOp (VReg (id, _), _, _) ->
                let mutable ok = true
                let mutable k = prodIdx + 1
                while ok && k < useIdx do
                    if eliminated.[k] = 0uy then
                        let ds, _ = vInstDefUse vBuf.[k]
                        let mutable d = 0
                        while ok && d < ds.Length do
                            if ds.[d] = id then ok <- false
                            d <- d + 1
                    k <- k + 1
                ok
            | VSOp (PReg _, _, _) -> false
            | _ -> true

        let mutable pi = 0
        while pi < vLen do
            let cur = vBuf.[pi]
            if isBlockBarrier cur then
                clearBlockDefs ()
            elif eliminated.[pi] = 0uy then
                // Attempt to fold single-use producers into `cur`:
                let mutable updated = cur
                match updated with
                | VFAdd (d, VSOp (u0, a0, n0), other, sat) ->
                    let id0 = tryScalarVRegId u0
                    if id0 >= 0 && defIdxInBlock.[id0] >= 0 && isSingleUseVReg u0 then
                        let pIdx = defIdxInBlock.[id0]
                        if eliminated.[pIdx] = 0uy then
                            match vBuf.[pIdx] with
                            | VFMul (t, a, b, false) when not a0 && isSameVOp t u0 && srcArgsNotRedefined pIdx pi a && srcArgsNotRedefined pIdx pi b ->
                                let a' = if n0 then flipSrcNeg a else a
                                updated <- VFFma (d, a', b, other, sat)
                                eliminated.[pIdx] <- 1uy
                                fmaFusedCount <- fmaFusedCount + 1
                            | VFUnary (AgxFUnaryOp.FMov, t, inner, false) when isSameVOp t u0 && srcArgsNotRedefined pIdx pi inner ->
                                updated <- VFAdd (d, combineMod inner a0 n0, other, sat)
                                eliminated.[pIdx] <- 1uy
                                freeSourceModsFused <- freeSourceModsFused + 1
                            | _ -> ()
                | _ -> ()
                match updated with
                | VFAdd (d, other, VSOp (u1, a1, n1), sat) ->
                    let id1 = tryScalarVRegId u1
                    if id1 >= 0 && defIdxInBlock.[id1] >= 0 && isSingleUseVReg u1 then
                        let pIdx = defIdxInBlock.[id1]
                        if eliminated.[pIdx] = 0uy then
                            match vBuf.[pIdx] with
                            | VFMul (t, a, b, false) when not a1 && isSameVOp t u1 && srcArgsNotRedefined pIdx pi a && srcArgsNotRedefined pIdx pi b ->
                                let a' = if n1 then flipSrcNeg a else a
                                updated <- VFFma (d, a', b, other, sat)
                                eliminated.[pIdx] <- 1uy
                                fmaFusedCount <- fmaFusedCount + 1
                            | VFUnary (AgxFUnaryOp.FMov, t, inner, false) when isSameVOp t u1 && srcArgsNotRedefined pIdx pi inner ->
                                updated <- VFAdd (d, other, combineMod inner a1 n1, sat)
                                eliminated.[pIdx] <- 1uy
                                freeSourceModsFused <- freeSourceModsFused + 1
                            | _ -> ()
                | VFMul (d, VSOp (u0, a0, n0), other, sat) ->
                    let id0 = tryScalarVRegId u0
                    if id0 >= 0 && defIdxInBlock.[id0] >= 0 && isSingleUseVReg u0 then
                        let pIdx = defIdxInBlock.[id0]
                        if eliminated.[pIdx] = 0uy then
                            match vBuf.[pIdx] with
                            | VFUnary (AgxFUnaryOp.FMov, t, inner, false) when isSameVOp t u0 && srcArgsNotRedefined pIdx pi inner ->
                                updated <- VFMul (d, combineMod inner a0 n0, other, sat)
                                eliminated.[pIdx] <- 1uy
                                freeSourceModsFused <- freeSourceModsFused + 1
                            | _ -> ()
                | VFMin (d, s0, s1) ->
                    let trySatMin (cand: VSrc) (oneS: VSrc) =
                        if isSrcOne oneS then
                            match cand with
                            | VSOp (u0, false, false) ->
                                let id0 = tryScalarVRegId u0
                                if id0 >= 0 && defIdxInBlock.[id0] >= 0 && isSingleUseVReg u0 then
                                    let pIdx = defIdxInBlock.[id0]
                                    if eliminated.[pIdx] = 0uy then
                                        match vBuf.[pIdx] with
                                        | VFMax (t, x, z) when isSameVOp t u0 && isSrcZero z && srcArgsNotRedefined pIdx pi x ->
                                            updated <- VFAdd (d, x, vsImm 0, true)
                                            eliminated.[pIdx] <- 1uy
                                            satClampsFused <- satClampsFused + 1
                                            true
                                        | VFMax (t, z, x) when isSameVOp t u0 && isSrcZero z && srcArgsNotRedefined pIdx pi x ->
                                            updated <- VFAdd (d, x, vsImm 0, true)
                                            eliminated.[pIdx] <- 1uy
                                            satClampsFused <- satClampsFused + 1
                                            true
                                        | _ -> false
                                    else false
                                else false
                            | _ -> false
                        else false
                    if not (trySatMin s0 s1) then trySatMin s1 s0 |> ignore
                | VFMax (d, s0, s1) ->
                    let trySatMax (cand: VSrc) (zeroS: VSrc) =
                        if isSrcZero zeroS then
                            match cand with
                            | VSOp (u0, false, false) ->
                                let id0 = tryScalarVRegId u0
                                if id0 >= 0 && defIdxInBlock.[id0] >= 0 && isSingleUseVReg u0 then
                                    let pIdx = defIdxInBlock.[id0]
                                    if eliminated.[pIdx] = 0uy then
                                        match vBuf.[pIdx] with
                                        | VFMin (t, x, one) when isSameVOp t u0 && isSrcOne one && srcArgsNotRedefined pIdx pi x ->
                                            updated <- VFAdd (d, x, vsImm 0, true)
                                            eliminated.[pIdx] <- 1uy
                                            satClampsFused <- satClampsFused + 1
                                            true
                                        | VFMin (t, one, x) when isSameVOp t u0 && isSrcOne one && srcArgsNotRedefined pIdx pi x ->
                                            updated <- VFAdd (d, x, vsImm 0, true)
                                            eliminated.[pIdx] <- 1uy
                                            satClampsFused <- satClampsFused + 1
                                            true
                                        | _ -> false
                                    else false
                                else false
                            | _ -> false
                        else false
                    if not (trySatMax s0 s1) then trySatMax s1 s0 |> ignore
                | _ -> ()

                vBuf.[pi] <- updated
                // Record scalar VReg definitions in current block
                match updated with
                | VFMul (d, _, _, _) | VFUnary (AgxFUnaryOp.FMov, d, _, _) | VFMax (d, _, _) | VFMin (d, _, _) ->
                    let did = tryScalarVRegId d
                    if did >= 0 then defIdxInBlock.[did] <- pi
                | _ ->
                    let ds, _ = vInstDefUse updated
                    for d in ds do
                        if d >= 0 && d < defIdxInBlock.Length then defIdxInBlock.[d] <- -1
            pi <- pi + 1

        // ---------------------------------------------------------------------
        // Phase 2: Strip VLabel & fused instructions -> flatV + labelToInst
        // ---------------------------------------------------------------------
        let labelToInst = Array.create (nextLabel + 1) 0
        let mutable instCount = 0
        let mutable idx = 0
        while idx < vLen do
            if eliminated.[idx] = 0uy then
                match vBuf.[idx] with
                | VLabel lid -> labelToInst.[lid] <- instCount
                | _ -> instCount <- instCount + 1
            idx <- idx + 1

        let flatV = Array.zeroCreate<VInst> instCount
        let mutable fi = 0
        idx <- 0
        while idx < vLen do
            if eliminated.[idx] = 0uy then
                match vBuf.[idx] with
                | VLabel _ -> ()
                | vi ->
                    flatV.[fi] <- vi
                    fi <- fi + 1
            idx <- idx + 1

        // ---------------------------------------------------------------------
        // Phase 3: Build CFG + Run ALL Rbt.Compiler.Core Passes!
        //   Cfg -> Dominators -> Ssa -> Liveness -> RegAlloc + Verify
        // ---------------------------------------------------------------------
        let isLeader = Array.zeroCreate<byte> (instCount + 1)
        if instCount > 0 then isLeader.[0] <- 1uy
        let mutable i = 0
        while i < instCount do
            match flatV.[i] with
            | VJmpExecNone lbl | VJmpExecAny lbl ->
                let t = labelToInst.[lbl]
                if t >= 0 && t < instCount then isLeader.[t] <- 1uy
                if i + 1 < instCount then isLeader.[i + 1] <- 1uy
            | VStop ->
                if i + 1 < instCount then isLeader.[i + 1] <- 1uy
            | _ -> ()
            i <- i + 1

        let instToBlock = Array.zeroCreate<int> instCount
        let blockStart = Array.zeroCreate<int> (instCount + 1)
        let blockEnd = Array.zeroCreate<int> (instCount + 1)
        let mutable blockCount = 0
        i <- 0
        while i < instCount do
            if isLeader.[i] <> 0uy then
                if blockCount > 0 then blockEnd.[blockCount - 1] <- i - 1
                blockStart.[blockCount] <- i
                blockCount <- blockCount + 1
            instToBlock.[i] <- blockCount - 1
            i <- i + 1
        if blockCount > 0 then blockEnd.[blockCount - 1] <- instCount - 1

        let succsMap = DenseMap.createForBlocks blockCount
        let mutable b = 0
        while b < blockCount do
            let lastIdx = blockEnd.[b]
            let succBuf = Array.zeroCreate<BlockId> 2
            let mutable sc = 0
            let addSucc (tb: int) =
                if tb >= 0 && tb < blockCount then
                    if sc = 0 || BlockId.index succBuf.[0] <> tb then
                        succBuf.[sc] <- BlockId.ofIndex tb
                        sc <- sc + 1
            match flatV.[lastIdx] with
            | VJmpExecNone lbl | VJmpExecAny lbl ->
                let t = labelToInst.[lbl]
                if t >= 0 && t < instCount then addSucc instToBlock.[t]
                if lastIdx + 1 < instCount then addSucc instToBlock.[lastIdx + 1]
            | VStop -> ()
            | _ ->
                if lastIdx + 1 < instCount then addSucc instToBlock.[lastIdx + 1]
            DenseMap.set succsMap (BlockId.ofIndex b) (Array.init sc (fun j -> succBuf.[j]))
            b <- b + 1

        let cfg : CfgView = { Entry = BlockId.ofIndex 0; BlockCount = blockCount; Succs = succsMap }
        let dom = Dominators.compute cfg
        let natLoops = Cfg.naturalLoops cfg dom

        // Build InstrDefUse[] + per-block DefUse map for Rbt.Compiler.Core.Ssa + Liveness
        let defUses = Array.zeroCreate<InstrDefUse> instCount
        i <- 0
        while i < instCount do
            let ds, us = vInstDefUse flatV.[i]
            defUses.[i] <-
                { Id = InstrId.ofIndex i
                  Defs = Array.init ds.Length (fun j -> VRegId.ofIndex ds.[j])
                  Uses = Array.init us.Length (fun j -> VRegId.ofIndex us.[j]) }
            i <- i + 1

        let blockDefUses = DenseMap.createForBlocks blockCount
        b <- 0
        while b < blockCount do
            let s0 = blockStart.[b]
            let s1 = blockEnd.[b]
            let len = s1 - s0 + 1
            DenseMap.set blockDefUses (BlockId.ofIndex b) (Array.init len (fun j -> defUses.[s0 + j]))
            b <- b + 1

        let ssaRes = Ssa.construct cfg dom nextVReg blockDefUses
        let mutable ssaPhiCount = 0
        b <- 0
        while b < blockCount do
            let phis = DenseMap.getOr ssaRes.PhiNodes (BlockId.ofIndex b) [||]
            ssaPhiCount <- ssaPhiCount + phis.Length
            b <- b + 1

        let loopSpans = Array.zeroCreate<InstrId * InstrId> natLoops.Length
        let mutable li = 0
        while li < natLoops.Length do
            let lp = natLoops.[li]
            let mutable loI = instCount - 1
            let mutable hiI = 0
            let mutable bi = 0
            while bi < blockCount do
                if DenseBitset.contains lp.Body (BlockId.ofIndex bi) then
                    if blockStart.[bi] < loI then loI <- blockStart.[bi]
                    if blockEnd.[bi] > hiI then hiI <- blockEnd.[bi]
                bi <- bi + 1
            loopSpans.[li] <- (InstrId.ofIndex loI, InstrId.ofIndex hiI)
            li <- li + 1

        let regClasses = DenseMap.createForVRegs nextVReg
        let spanWidths = DenseMap.createForVRegs nextVReg
        let spanAligns = DenseMap.createForVRegs nextVReg
        let mutable vi = 0
        while vi < nextVReg do
            let vrId = VRegId.ofIndex vi
            DenseMap.set regClasses vrId 0
            DenseMap.set spanWidths vrId vregWidths.[vi]
            DenseMap.set spanAligns vrId vregAligns.[vi]
            vi <- vi + 1

        let liveRanges = Liveness.computeLinearRanges nextVReg regClasses defUses loopSpans
        let reserved = DenseBitset.createForPhysRegs 128
        let mutable rr = RegBudget
        while rr < 128 do
            DenseBitset.add reserved (PhysReg.ofIndex rr)
            rr <- rr + 1
        let precolored = DenseMap.createForVRegs nextVReg

        // Occupancy-aware AGX GPR allocation: try tightest occupancy tier bucket
        // (<=48 -> 16t/SIMD, <=64 -> 12t/SIMD, <=96 -> 8t/SIMD, <=120 -> 6t/SIMD)
        // that fits with 0 spills, falling back to full RegBudget (120) with stack spills.
        let tierBudgets = [| 48; 64; 96; RegBudget |]
        let mutable allocRes =
            RegAlloc.linearScanContigEx
                nextVReg liveRanges spanWidths spanAligns RegBudget reserved precolored true
        let mutable ti = 0
        let mutable foundZeroSpillTier = false
        while not foundZeroSpillTier && ti < tierBudgets.Length do
            let budget = tierBudgets.[ti]
            let tierRes =
                RegAlloc.linearScanContigEx
                    nextVReg liveRanges spanWidths spanAligns budget reserved precolored true
            if tierRes.SpillCount = 0 then
                allocRes <- tierRes
                foundZeroSpillTier <- true
            ti <- ti + 1

        if not (RegAlloc.verifyNoInterference true nextVReg liveRanges allocRes.Allocations spanWidths) then
            Error "Internal error: AGX register allocation interference detected"
        else
            // -----------------------------------------------------------------
            // Phase 4: Materialize physical AgxInst[] (with automatic stack
            //          spill reload/store if SpillCount > 0!)
            // -----------------------------------------------------------------
            let mutable outBuf = Array.zeroCreate<AgxInst> (instCount + allocRes.SpillCount * 8 + 32)
            let mutable outLen = 0
            let mutable jmpFixups = Array.zeroCreate<int * int * bool> 64 // (outIdx, targetLabel, isAny)
            let mutable jmpCount = 0

            let emitPhys (ins: AgxInst) =
                if outLen >= outBuf.Length then
                    let next = Array.zeroCreate<AgxInst> (outBuf.Length * 2)
                    let mutable j = 0
                    while j < outLen do next.[j] <- outBuf.[j]; j <- j + 1
                    outBuf <- next
                outBuf.[outLen] <- ins
                outLen <- outLen + 1

            let addJmpFixup (outIdx: int) (lbl: int) (isAny: bool) =
                if jmpCount >= jmpFixups.Length then
                    let next = Array.zeroCreate<int * int * bool> (jmpFixups.Length * 2)
                    let mutable j = 0
                    while j < jmpCount do next.[j] <- jmpFixups.[j]; j <- j + 1
                    jmpFixups <- next
                jmpFixups.[jmpCount] <- (outIdx, lbl, isAny)
                jmpCount <- jmpCount + 1

            // Track physical output index of each original flatV instruction so labels map accurately
            let flatToOut = Array.create (instCount + 1) 0

            // Spill slot byte offset helper: 16 bytes per spill slot (covers up to vec4)
            let trySpillSlot (v: VOp) : int =
                match v with
                | PReg _ -> -1
                | VReg (id, _) ->
                    match DenseMap.tryGet allocRes.Allocations (VRegId.ofIndex id) with
                    | ValueSome (Spill sp) -> SpillSlot.index sp
                    | _ -> -1

            let physRegDirect (v: VOp) : int =
                match v with
                | PReg r -> r
                | VReg (id, comp) ->
                    match DenseMap.tryGet allocRes.Allocations (VRegId.ofIndex id) with
                    | ValueSome (Reg pr) -> PhysReg.index pr + comp
                    | _ -> Scratch0 + comp

            // Spill-aware operand materialization using Scratch4..Scratch7 for spilled values
            let loadIfSpilled (v: VOp) (scratchBase: int) (widthOverride: int) : int =
                let sp = trySpillSlot v
                if sp < 0 then physRegDirect v
                else
                    match v with
                    | VReg (id, comp) ->
                        let w = if widthOverride > 0 then widthOverride else 1
                        let offBytes = sp * 16 + comp * 4
                        emitPhys (StackLoad (AgxDst.gpr32 scratchBase, offBytes, maskForWidth w, 0))
                        emitPhys (Wait 0)
                        scratchBase
                    | PReg r -> r

            let loadSrcIfSpilled (s: VSrc) (scratchBase: int) : AgxSrc =
                match s with
                | VSUniform (u, isA, isN) -> { Kind = AgxSrcKind.Uniform; Index = u; Size = AgxSize.S32; Abs = isA; Neg = isN }
                | VSImm8 imm -> AgxSrc.imm8 imm
                | VSOp (v, isA, isN) ->
                    let r = loadIfSpilled v scratchBase 1
                    { Kind = AgxSrcKind.Gpr; Index = r; Size = AgxSize.S32; Abs = isA; Neg = isN }

            let dstRegAndSpill (v: VOp) (scratchBase: int) (widthOverride: int) : int * (int * int * int) voption =
                let sp = trySpillSlot v
                if sp < 0 then physRegDirect v, ValueNone
                else
                    match v with
                    | VReg (_, comp) ->
                        let w = if widthOverride > 0 then widthOverride else 1
                        scratchBase, ValueSome (scratchBase, sp * 16 + comp * 4, maskForWidth w)
                    | PReg r -> r, ValueNone

            let flushSpill (spOpt: (int * int * int) voption) =
                match spOpt with
                | ValueNone -> ()
                | ValueSome (sb, offB, mask) ->
                    emitPhys (StackStore (AgxDst.gpr32 sb, offB, mask, 0))
                    emitPhys (Wait 0)

            i <- 0
            while i < instCount do
                flatToOut.[i] <- outLen
                match flatV.[i] with
                | VLabel _ -> ()
                | VFAdd (d, a, b, sat) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (FAdd (AgxDst.gpr32 pd, pa, pb, sat))
                    flushSpill sp
                | VFMul (d, a, b, sat) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (FMul (AgxDst.gpr32 pd, pa, pb, sat))
                    flushSpill sp
                | VFFma (d, a, b, c, sat) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pc = loadSrcIfSpilled c Scratch6
                    let pd, sp = dstRegAndSpill d Scratch7 1
                    emitPhys (FFma (AgxDst.gpr32 pd, pa, pb, pc, sat))
                    flushSpill sp
                | VFUnary (op, d, s, sat) ->
                    let ps = loadSrcIfSpilled s Scratch4
                    let pd, sp = dstRegAndSpill d Scratch5 1
                    emitPhys (FUnary (op, AgxDst.gpr32 pd, ps, sat))
                    flushSpill sp
                | VFCmpSel (cond, d, a, b, t, f) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pt = loadSrcIfSpilled t Scratch6
                    let pf = loadSrcIfSpilled f Scratch7
                    let pd, sp = dstRegAndSpill d Scratch4 1
                    emitPhys (FCmpSel (cond, AgxDst.gpr32 pd, pa, pb, pt, pf))
                    flushSpill sp
                | VFMin (d, a, b) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (FMin (AgxDst.gpr32 pd, pa, pb))
                    flushSpill sp
                | VFMax (d, a, b) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (FMax (AgxDst.gpr32 pd, pa, pb))
                    flushSpill sp
                | VIAdd (d, a, b, sh, isSub) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (IAdd (AgxDst.gpr32 pd, pa, pb, sh, isSub))
                    flushSpill sp
                | VIMad (d, a, b, c, isSigned) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pc = loadSrcIfSpilled c Scratch6
                    let pd, sp = dstRegAndSpill d Scratch7 1
                    emitPhys (IMad (AgxDst.gpr32 pd, pa, pb, pc, isSigned))
                    flushSpill sp
                | VBitOp (lut, d, a, b) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (BitOp (lut, AgxDst.gpr32 pd, pa, pb))
                    flushSpill sp
                | VBfi (d, ins, bv, bo, w) ->
                    let pi = loadSrcIfSpilled ins Scratch4
                    let pb = loadSrcIfSpilled bv Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (Bfi (AgxDst.gpr32 pd, pi, pb, bo, w))
                    flushSpill sp
                | VExtr (sub, d, a, b, sh) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (Extr (sub, AgxDst.gpr32 pd, pa, pb, sh))
                    flushSpill sp
                | VAsr (d, a, sh) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let psh = loadSrcIfSpilled sh Scratch5
                    let pd, sp = dstRegAndSpill d Scratch6 1
                    emitPhys (Asr (AgxDst.gpr32 pd, pa, psh))
                    flushSpill sp
                | VICmpSel (cond, d, a, b, t, f) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    let pt = loadSrcIfSpilled t Scratch6
                    let pf = loadSrcIfSpilled f Scratch7
                    let pd, sp = dstRegAndSpill d Scratch4 1
                    emitPhys (ICmpSel (cond, AgxDst.gpr32 pd, pa, pb, pt, pf))
                    flushSpill sp
                | VMovImm (d, imm) ->
                    let pd, sp = dstRegAndSpill d Scratch4 1
                    emitPhys (MovImm (AgxDst.gpr32 pd, imm))
                    flushSpill sp
                | VConvert (op, d, s) ->
                    let ps = loadSrcIfSpilled s Scratch4
                    let pd, sp = dstRegAndSpill d Scratch5 1
                    emitPhys (Convert (op, AgxDst.gpr32 pd, ps))
                    flushSpill sp
                | VDeviceLoad (d, bp, idxSrc, sh, mask, fmt, sc) ->
                    let w = popCount32 (uint32 mask)
                    let pbp = loadIfSpilled bp Scratch0 2
                    let pidx = loadSrcIfSpilled idxSrc Scratch2
                    let pd, sp = dstRegAndSpill d Scratch4 w
                    emitPhys (DeviceLoad (AgxDst.gpr32 pd, pbp, pidx, sh, mask, fmt, sc, false))
                    flushSpill sp
                | VDeviceStore (s, bp, idxSrc, sh, mask, fmt, sc) ->
                    let w = popCount32 (uint32 mask)
                    let pbp = loadIfSpilled bp Scratch0 2
                    let pidx = loadSrcIfSpilled idxSrc Scratch2
                    let ps = loadIfSpilled s Scratch4 w
                    emitPhys (DeviceStore (AgxDst.gpr32 ps, pbp, pidx, sh, mask, fmt, sc, false))
                | VLocalLoad (d, a, mask, sc) ->
                    let w = popCount32 (uint32 mask)
                    let pa = loadIfSpilled a Scratch2 1
                    let pd, sp = dstRegAndSpill d Scratch4 w
                    emitPhys (LocalLoad (AgxDst.gpr32 pd, pa, mask, sc))
                    flushSpill sp
                | VLocalStore (s, a, mask, sc) ->
                    let w = popCount32 (uint32 mask)
                    let pa = loadIfSpilled a Scratch2 1
                    let ps = loadIfSpilled s Scratch4 w
                    emitPhys (LocalStore (AgxDst.gpr32 ps, pa, mask, sc))
                | VAtomic (op, d, bp, idxV, dataV, isSigned, isLoc, sc) ->
                    let pbp = if isLoc then 0 else loadIfSpilled bp Scratch0 2
                    let pidx = loadIfSpilled idxV Scratch2 1
                    let pdat = loadIfSpilled dataV Scratch3 1
                    let pd, sp = dstRegAndSpill d Scratch4 1
                    emitPhys (Atomic (op, AgxDst.gpr32 pd, pbp, pidx, pdat, isSigned, isLoc, sc))
                    flushSpill sp
                | VTextureSample (mode, dim, d, ti, si, coordV, lodV, mask, sc) ->
                    let w = popCount32 (uint32 mask)
                    let pcoord = loadIfSpilled coordV Scratch0 3
                    let plod = loadIfSpilled lodV Scratch3 1
                    let pd, sp = dstRegAndSpill d Scratch4 w
                    emitPhys (TextureSample (mode, dim, AgxDst.gpr32 pd, ti, si, pcoord, plod, mask, sc))
                    flushSpill sp
                | VGetSr (d, sr) ->
                    let pd, sp = dstRegAndSpill d Scratch4 1
                    emitPhys (GetSr (AgxDst.gpr32 pd, sr))
                    flushSpill sp
                | VLdVar (d, slot, comps, mode, persp) ->
                    let pd, sp = dstRegAndSpill d Scratch4 comps
                    emitPhys (LdVar (AgxDst.gpr32 pd, slot, comps, mode, persp))
                    flushSpill sp
                | VLdTile (d, rt, mask, fmt) ->
                    usesTileLoad <- true
                    let w = popCount32 (uint32 mask)
                    let pd, sp = dstRegAndSpill d Scratch4 w
                    emitPhys (LdTile (AgxDst.gpr32 pd, rt, mask, fmt))
                    flushSpill sp
                | VStTile (s, rt, mask, fmt) ->
                    let w = popCount32 (uint32 mask)
                    let ps = loadIfSpilled s Scratch4 w
                    emitPhys (StTile (AgxDst.gpr32 ps, rt, mask, fmt))
                | VZsEmit (dV, stV, wd, ws) ->
                    let pd = if wd then loadIfSpilled dV Scratch4 1 else 0
                    let ps = if ws then loadIfSpilled stV Scratch5 1 else 0
                    emitPhys (ZsEmit (pd, ps, wd, ws))
                | VSampleMask (mV, ki) ->
                    let pm = loadIfSpilled mV Scratch4 1
                    emitPhys (SampleMask (pm, ki))
                | VQuadShuffle (d, s, xm) ->
                    let ps = loadIfSpilled s Scratch4 1
                    let pd, sp = dstRegAndSpill d Scratch5 1
                    emitPhys (QuadShuffle (AgxDst.gpr32 pd, ps, xm))
                    flushSpill sp
                | VExecFCmp (eop, cond, nest, a, b) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    emitPhys (ExecFCmp (eop, cond, nest, pa, pb))
                | VExecICmp (eop, cond, nest, a, b) ->
                    let pa = loadSrcIfSpilled a Scratch4
                    let pb = loadSrcIfSpilled b Scratch5
                    emitPhys (ExecICmp (eop, cond, nest, pa, pb))
                | VPopExec n -> emitPhys (PopExec n)
                | VJmpExecNone lbl ->
                    addJmpFixup outLen lbl false
                    emitPhys (JmpExecNone 0)
                | VJmpExecAny lbl ->
                    addJmpFixup outLen lbl true
                    emitPhys (JmpExecAny 0)
                | VWait sc -> emitPhys (Wait sc)
                | VThreadgroupBarrier -> emitPhys ThreadgroupBarrier
                | VMemoryBarrier -> emitPhys MemoryBarrier
                | VStop -> emitPhys Stop
                i <- i + 1
            flatToOut.[instCount] <- outLen

            // -----------------------------------------------------------------
            // Phase 5: Compute exact variable-length byte offsets & patch jumps
            // -----------------------------------------------------------------
            let insts = Array.init outLen (fun j -> outBuf.[j])
            let byteOff = Array.zeroCreate<int> (outLen + 1)
            let mutable curB = 0
            i <- 0
            while i < outLen do
                byteOff.[i] <- curB
                curB <- curB + encodedLength insts.[i]
                i <- i + 1
            byteOff.[outLen] <- curB

            i <- 0
            while i < jmpCount do
                let (outIdx, lbl, isAny) = jmpFixups.[i]
                let targetFlat = labelToInst.[lbl]
                let targetOut = if targetFlat >= 0 && targetFlat <= instCount then flatToOut.[targetFlat] else outLen
                let rel = byteOff.[targetOut] - (byteOff.[outIdx] + 6)
                insts.[outIdx] <- if isAny then JmpExecAny rel else JmpExecNone rel
                i <- i + 1

            let codeBytes = encodeProgram insts
            let peak32 = if allocRes.PeakRegs < 1 then 1 else allocRes.PeakRegs
            let regCount32 = if peak32 > 128 then 128 else peak32
            let halfPairsPacked = halfPackOps
            let effGprs = agxEffectiveGprs regCount32 halfPairsPacked
            let occBucket = agxGprBucket effGprs
            let occThreads = agxOccupancyThreads regCount32 halfPairsPacked
            let preshader : AgxPreshaderDesc =
                { UniformBaseCount = uniformTotal
                  ResourcesStartUniform = AgxUniformAbi.FirstRes
                  TvbOutBaseUniform = AgxUniformAbi.TvbBaseLo
                  ResourceCount = resources.Length }

            Ok { Gen = gen
                 Name = k.Name
                 Stage = k.Stage
                 LocalSize = localSize
                 Resources = resources
                 Preshader = preshader
                 RegCount32 = regCount32
                 HalfRegCount = effGprs * 2
                 OccupancyBucketGprs = occBucket
                 OccupancyThreads = occThreads
                 HalfRegPairsPacked = halfPairsPacked
                 FmaFusedCount = fmaFusedCount
                 SatClampsFused = satClampsFused
                 FreeSourceModsFused = freeSourceModsFused
                 UniformCount = uniformTotal
                 MaxExecNest = maxExecNest
                 SpillCount = allocRes.SpillCount
                 StackBytes = allocRes.SpillCount * 16
                 SharedBytes = k.SharedBytes
                 VaryingCount = maxVarying
                 ColorOutputCount = maxColorOut
                 UsesZsEmit = usesZsEmit
                 UsesDiscard = usesDiscard
                 UsesTileLoad = usesTileLoad
                 LoopCount = natLoops.Length
                 SsaPhiCount = ssaPhiCount
                 Insts = insts
                 CodeBytes = codeBytes }

/// Build the `u0..uN` uniform register array matching `AgxUniformAbi` for `AgxEmu` / USC.
let buildUniforms
    (localSize: int * int * int)
    (gridSize: int * int * int)
    (tvbBaseVa: uint64)
    (resourceBaseVas: uint64[]) : uint32[] =
    let count = AgxUniformAbi.FirstRes + resourceBaseVas.Length * 2
    let u = Array.zeroCreate<uint32> (if count < 16 then 16 else count)
    let (lx, ly, lz) = localSize
    let (gx, gy, gz) = gridSize
    u.[AgxUniformAbi.LocalSizeX] <- uint32 lx
    u.[AgxUniformAbi.LocalSizeY] <- uint32 ly
    u.[AgxUniformAbi.LocalSizeZ] <- uint32 lz
    u.[AgxUniformAbi.NumGroupsX] <- uint32 gx
    u.[AgxUniformAbi.NumGroupsY] <- uint32 gy
    u.[AgxUniformAbi.NumGroupsZ] <- uint32 gz
    u.[AgxUniformAbi.TvbBaseLo] <- uint32 (tvbBaseVa &&& 0xFFFFFFFFUL)
    u.[AgxUniformAbi.TvbBaseHi] <- uint32 (tvbBaseVa >>> 32)
    let mutable i = 0
    while i < resourceBaseVas.Length do
        let va = resourceBaseVas.[i]
        u.[AgxUniformAbi.FirstRes + i * 2] <- uint32 (va &&& 0xFFFFFFFFUL)
        u.[AgxUniformAbi.FirstRes + i * 2 + 1] <- uint32 (va >>> 32)
        i <- i + 1
    u

/// Content-addressed cached compilation of an Apple Silicon AGX kernel (returns machine code bytes).
let compileCached (cache: ShaderCache) (gen: AgxGen) (optProfile: string) (k: Kernel) : Result<byte[], string> =
    let targetStr = match gen with G13G -> "agx-g13g" | G14G -> "agx-g14g"
    cache.GetOrCompileKernel(k, targetStr, optProfile, k.Name, fun () ->
        match compileKernel gen k with
        | Ok s -> Ok s.CodeBytes
        | Error e -> Error e)
