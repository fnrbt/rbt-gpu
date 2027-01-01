module Gpu.NvidiaSassBackend

// =============================================================================
// Pure-F# NVIDIA Native SASS Shader Compiler Backend
// =============================================================================
// Pipeline:
//   Gpu.Ir.Kernel
//     -> IR Lowering to Virtual SASS (VRegId, Basic Blocks, BSSY/BSYNC)
//     -> Rbt.Compiler.Core.Cfg + Dominators.compute + Cfg.naturalLoops
//     -> Rbt.Compiler.Core.Liveness.computeLinearRanges (loop-extended)
//     -> Rbt.Compiler.Core.RegAlloc.linearScanContigEx
//          (contiguous aligned 2-reg 64-bit address pairs & 4-reg LDG.E.128 spans!)
//     -> Rbt.Compiler.Core.RegAlloc.verifyNoInterference
//     -> SassScoreboard.schedule + SassScoreboard.verify (0 hazards!)
//     -> SassEncode.encodeProgram (128-bit SM75/SM80/SM86/SM89/SM120 machine code)

open Rbt.Compiler.Core
open Gpu.Ir
#if RBT
open Gpu.NvidiaSass
open Gpu.NvidiaSass.SassTypes
#else
open Gpu.Nvidia
open Gpu.Nvidia.SassTypes
#endif

/// Resource binding entry passed in c[0][0x160 + index * 16].
type SassResource =
    | StorageBuffer of binding: int
    | UniformBuffer of set: int * binding: int

/// Compiled native NVIDIA SASS kernel binary + metadata for QMD / SassEmu.
type CompiledSassKernel = {
    Target: SmArch
    Name: string
    LocalSize: int * int * int
    Resources: SassResource[]
    SharedBytes: int
    RegCount: int
    SpillCount: int
    BarrierCount: int
    LoopCount: int
    Insts: SassInst[]
    Code: SassWord[]
    CodeBytes: byte[]
}

/// Constant bank c[0] parameter layout (matches Turing/Ampere/Ada/Blackwell ABI).
module ConstAbi =
    let [<Literal>] OffNtidX   = 0x00
    let [<Literal>] OffNtidY   = 0x04
    let [<Literal>] OffNtidZ   = 0x08
    let [<Literal>] OffNctaidX = 0x0C
    let [<Literal>] OffNctaidY = 0x10
    let [<Literal>] OffNctaidZ = 0x14
    let [<Literal>] OffParams  = 0x160 // 16 bytes/resource: (baseLo, baseHi, sizeLo, sizeHi)

// -----------------------------------------------------------------------------
// Virtual SASS IR (VRegId + Labels -> lowered to physical GPRs via RegAlloc)
// -----------------------------------------------------------------------------

// Physical scratch GPRs reserved outside RegAlloc budget (R248..R254, RZ=255)
let [<Literal>] private RegBudget = 248
let [<Literal>] private Scratch0  = 248
let [<Literal>] private Scratch1  = 249
let [<Literal>] private Scratch2  = 250
let [<Literal>] private Scratch3  = 251
let [<Literal>] private Scratch4  = 252
let [<Literal>] private Scratch5  = 253
let [<Literal>] private Scratch6  = 254

/// Virtual register operand: either a VRegId (+ component offset) or a fixed physical GPR.
[<Struct>]
type private VOp =
    | VReg of id: int * comp: int
    | PReg of phys: int

[<Struct>]
type private VSrc =
    | VSOp of vop: VOp
    | VSImm of imm: uint32
    | VSCbuf of bank: int * off: int

type private VInstr =
    | VLabel of labelId: int
    | VImad  of dst: VOp * a: VOp * b: VSrc * c: VOp * isSigned: bool * isHi: bool * isWide: bool
    | VIadd3 of dst: VOp * a: VOp * b: VSrc * c: VOp * negA: bool * negB: bool * negC: bool * cOut: int * cIn: int
    | VLop3  of dst: VOp * a: VOp * b: VSrc * c: VOp * lut: byte
    | VShf   of dst: VOp * a: VOp * b: VSrc * c: VOp * dir: ShfDir * ty: ShfType * wrap: bool
    | VIsetp of pd0: int * pd1: int * cmp: CmpOp * isSigned: bool * bop: BoolOp * a: VOp * b: VSrc * pp: int * ppInv: bool
    | VSel   of dst: VOp * a: VOp * b: VSrc * pp: int * ppInv: bool
    | VMov   of dst: VOp * b: VSrc
    | VFfma  of dst: VOp * a: VOp * b: VSrc * c: VOp * negA: bool * negB: bool * negC: bool
    | VFadd  of dst: VOp * a: VOp * b: VSrc * negA: bool * absA: bool * negB: bool * absB: bool
    | VFmul  of dst: VOp * a: VOp * b: VSrc * negA: bool * negB: bool
    | VFmnmx of dst: VOp * a: VOp * b: VSrc * pp: int * ppInv: bool
    | VFsetp of pd0: int * pd1: int * cmp: CmpOp * bop: BoolOp * a: VOp * b: VSrc * pp: int * ppInv: bool
    | VMufu  of dst: VOp * a: VOp * mop: MufuOp
    | VI2f   of dst: VOp * a: VOp * isSigned: bool * rnd: RoundMode
    | VF2i   of dst: VOp * a: VOp * isSigned: bool * rnd: RoundMode
    | VFrnd  of dst: VOp * a: VOp * rnd: RoundMode
    | VLdg   of dst: VOp * addrPair: VOp * immOff: int * width: MemWidth
    | VStg   of addrPair: VOp * src: VOp * immOff: int * width: MemWidth
    | VLds   of dst: VOp * addr: VOp * immOff: int * width: MemWidth
    | VSts   of addr: VOp * src: VOp * immOff: int * width: MemWidth
    | VLdc   of dst: VOp * addr: VOp * bank: int * byteOff: int * width: MemWidth
    | VAtomg of dst: VOp * addrPair: VOp * data: VOp * op: AtomOp * isSigned: bool
    | VAtoms of dst: VOp * addr: VOp * data: VOp * op: AtomOp * isSigned: bool
    | VBra   of guard: PredGuard * targetLabel: int
    | VBssy  of barIdx: int * targetLabel: int
    | VBsync of barIdx: int
    | VBarSync of barId: int
    | VMembar of scope: MemScope
    | VS2r   of dst: VOp * sreg: int
    | VShfl  of dst: VOp * pd: int * mode: ShflMode * a: VOp * b: VOp * clampMask: int
    | VHmma  of dst: VOp * a: VOp * b: VOp * c: VOp * shapeM: int * shapeN: int * shapeK: int * isBf16: bool
    | VExit  of guard: PredGuard

let inline private vr (id: int) (c: int) = VReg (id, c)
let inline private vr0 (id: int) = VReg (id, 0)
let inline private pr (r: int) = PReg r
let private rz = PReg Reg.RZ
let inline private vsReg (v: VOp) = VSOp v
let inline private vsImm (u: uint32) = VSImm u
let inline private vsCbuf (b: int) (o: int) = VSCbuf (b, o)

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
    | F32, CF32 f -> FloatBits.f32ToU32 f
    | I32, CI32 i -> uint32 i
    | U32, CU32 u -> u
    | Bool, CBool b -> if b then 1u else 0u
    | _, CI32 i -> uint32 i
    | _, CU32 u -> u
    | _, CF32 f -> FloatBits.f32ToU32 f
    | _, CBool b -> if b then 1u else 0u
    | _ -> 0u

let rec private containsEscape (instrs: Instr list) : bool =
    match instrs with
    | [] -> false
    | Instr.Break :: _ | Instr.Continue :: _ | Instr.Return :: _ -> true
    | Instr.If (_, t, e) :: rest -> containsEscape t.Instrs || containsEscape e.Instrs || containsEscape rest
    | Instr.Loop _ :: rest -> containsEscape rest // break/continue inside inner loop don't escape outer If
    | _ :: rest -> containsEscape rest

let private toAtomOp (op: AtomicOp) : AtomOp =
    match op with
    | AAdd -> AtomOp.Add | AMin -> AtomOp.Min | AMax -> AtomOp.Max
    | AAnd -> AtomOp.And | AOr  -> AtomOp.Or  | AXor -> AtomOp.Xor
    | AXchg -> AtomOp.Exch

// Collect VRegId defs and uses of a virtual instruction (ignoring PReg / RZ)
let private vInstrDefUse (vi: VInstr) : int[] * int[] =
    let ds = Array.zeroCreate<int> 4
    let us = Array.zeroCreate<int> 8
    let mutable dn = 0
    let mutable un = 0
    let addArr (arr: int[]) (cnt: int) (id: int) : int =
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
    let addSU (s: VSrc) = match s with VSOp v -> addU v | VSImm _ | VSCbuf _ -> ()

    match vi with
    | VLabel _ | VBra _ | VBssy _ | VBsync _ | VBarSync _ | VMembar _ | VExit _ -> ()
    | VImad (d, a, b, c, _, _, _) -> addD d; addU a; addSU b; addU c
    | VIadd3 (d, a, b, c, _, _, _, _, _) -> addD d; addU a; addSU b; addU c
    | VLop3 (d, a, b, c, _) -> addD d; addU a; addSU b; addU c
    | VShf (d, a, b, c, _, _, _) -> addD d; addU a; addSU b; addU c
    | VIsetp (_, _, _, _, _, a, b, _, _) -> addU a; addSU b
    | VSel (d, a, b, _, _) -> addD d; addU a; addSU b
    | VMov (d, b) -> addD d; addSU b
    | VFfma (d, a, b, c, _, _, _) -> addD d; addU a; addSU b; addU c
    | VFadd (d, a, b, _, _, _, _) -> addD d; addU a; addSU b
    | VFmul (d, a, b, _, _) -> addD d; addU a; addSU b
    | VFmnmx (d, a, b, _, _) -> addD d; addU a; addSU b
    | VFsetp (_, _, _, _, a, b, _, _) -> addU a; addSU b
    | VMufu (d, a, _) -> addD d; addU a
    | VI2f (d, a, _, _) | VF2i (d, a, _, _) | VFrnd (d, a, _) -> addD d; addU a
    | VLdg (d, addr, _, _) -> addD d; addU addr
    | VStg (addr, src, _, _) -> addU addr; addU src
    | VLds (d, addr, _, _) -> addD d; addU addr
    | VSts (addr, src, _, _) -> addU addr; addU src
    | VLdc (d, addr, _, _, _) -> addD d; addU addr
    | VAtomg (d, addr, data, _, _) -> addD d; addU addr; addU data
    | VAtoms (d, addr, data, _, _) -> addD d; addU addr; addU data
    | VS2r (d, _) -> addD d
    | VShfl (d, _, _, a, b, _) -> addD d; addU a; addU b
    | VHmma (d, a, b, c, _, _, _, _) -> addD d; addU a; addU b; addU c

    let dOut = Array.init dn (fun i -> ds.[i])
    let uOut = Array.init un (fun i -> us.[i])
    dOut, uOut

/// Compile a Gpu.Ir.Kernel into scheduled, verified 128-bit native NVIDIA SASS.
let compileKernel (arch: SmArch) (rawKernel: Kernel) : Result<CompiledSassKernel, string> =
    match Validate.kernel rawKernel with
    | Error e -> Error ("IR validation failed: " + e)
    | Ok () ->
        let k = Lower.matrixProducts rawKernel
        match k.Stage with
        | Compute (lx, ly, lz) ->
            // Build deterministic sorted resource table
            let bufCount = List.length k.Buffers
            let uniCount = List.length k.Uniforms
            let resources = Array.zeroCreate<SassResource> (bufCount + uniCount)
            let mutable ri = 0
            for b in k.Buffers do
                resources.[ri] <- StorageBuffer b.Binding
                ri <- ri + 1
            for u in k.Uniforms do
                resources.[ri] <- UniformBuffer (u.Set, u.Binding)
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

            // Dynamic growable virtual instruction buffer (pure F# array, zero BCL List)
            let mutable vBuf = Array.zeroCreate<VInstr> 256
            let mutable vLen = 0
            let emit (vi: VInstr) =
                if vLen >= vBuf.Length then
                    let next = Array.zeroCreate<VInstr> (vBuf.Length * 2)
                    let mutable i = 0
                    while i < vLen do
                        next.[i] <- vBuf.[i]
                        i <- i + 1
                    vBuf <- next
                vBuf.[vLen] <- vi
                vLen <- vLen + 1

            // VReg metadata: width & alignment for Rbt.Compiler.Core.RegAlloc.linearScanContigEx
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
                    while i < vregCap do
                        nw.[i] <- vregWidths.[i]
                        na.[i] <- vregAligns.[i]
                        i <- i + 1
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

            // Map Gpu.Ir ValueId -> (vregId, Ty)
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

            let mutable maxBssyDepth = 0

            // Emit 64-bit global address pair (2-reg aligned VReg span!) = base[resIdx] + byteOff
            let emitGlobalAddr64 (resIdx: int) (offOpt: ValueId voption) : int =
                let addrV = allocVReg 2 2
                let paramOff = ConstAbi.OffParams + resIdx * 16
                emit (VLdc (vr0 addrV, rz, 0, paramOff, MemWidth.W64))
                match offOpt with
                | ValueSome offVal ->
                    let offVr = valVReg.[offVal]
                    emit (VIadd3 (vr addrV 0, vr addrV 0, vsReg (vr0 offVr), rz, false, false, false, 0, Reg.PT))
                    emit (VIadd3 (vr addrV 1, vr addrV 1, vsReg rz, rz, false, false, false, Reg.PT, 0))
                | ValueNone -> ()
                addrV

            // Emit exact 32-bit integer div/rem (signed or unsigned) using Scratch0..Scratch5
            // NVIDIA SM75+ has no native integer IDIV; uses restoring bit-loop (exact for all 32-bit ints!)
            let emitIntDivRem (dst: VOp) (aOp: VOp) (bOp: VOp) (isSigned: bool) (isRem: bool) =
                let sNum = pr Scratch0
                let sDen = pr Scratch1
                let sQuo = pr Scratch2
                let sRem = pr Scratch3
                let sBit = pr Scratch4
                let sSign = pr Scratch5
                if isSigned then
                    // sSign = sign(a) ^ sign(b) for div, or sign(a) for rem
                    if isRem then
                        emit (VShf (sSign, aOp, vsImm 31u, rz, ShfDir.Right, ShfType.U32, true))
                    else
                        emit (VLop3 (sSign, aOp, vsReg bOp, rz, 0x3Cuy)) // a ^ b
                        emit (VShf (sSign, sSign, vsImm 31u, rz, ShfDir.Right, ShfType.U32, true))
                    // sNum = abs(a), sDen = abs(b)
                    emit (VIsetp (1, Reg.PT, CmpOp.Lt, true, BoolOp.And, aOp, vsImm 0u, Reg.PT, false))
                    emit (VIadd3 (sBit, rz, vsReg aOp, rz, false, true, false, Reg.PT, Reg.PT))
                    emit (VSel (sNum, sBit, vsReg aOp, 1, false))
                    emit (VIsetp (1, Reg.PT, CmpOp.Lt, true, BoolOp.And, bOp, vsImm 0u, Reg.PT, false))
                    emit (VIadd3 (sBit, rz, vsReg bOp, rz, false, true, false, Reg.PT, Reg.PT))
                    emit (VSel (sDen, sBit, vsReg bOp, 1, false))
                else
                    emit (VMov (sNum, vsReg aOp))
                    emit (VMov (sDen, vsReg bOp))

                emit (VMov (sQuo, vsImm 0u))
                emit (VMov (sRem, vsImm 0u))
                emit (VMov (sBit, vsImm 31u))

                let lDivLoop = freshLabel ()
                let lDivDone = freshLabel ()
                emit (VLabel lDivLoop)
                // sRem = (sRem << 1) | ((sNum >> sBit) & 1)
                emit (VShf (sRem, rz, vsImm 1u, sRem, ShfDir.Left, ShfType.U32, true))
                emit (VShf (pr Scratch6, sNum, vsReg sBit, rz, ShfDir.Right, ShfType.U32, true))
                emit (VLop3 (pr Scratch6, pr Scratch6, vsImm 1u, rz, 0xC0uy)) // a & b
                emit (VLop3 (sRem, sRem, vsReg (pr Scratch6), rz, 0xFCuy))    // a | b
                // if sRem >= sDen: sRem -= sDen; sQuo |= (1 << sBit)
                emit (VIsetp (1, Reg.PT, CmpOp.Ge, false, BoolOp.And, sRem, vsReg sDen, Reg.PT, false))
                emit (VIadd3 (pr Scratch6, sRem, vsReg sDen, rz, false, true, false, Reg.PT, Reg.PT))
                emit (VSel (sRem, pr Scratch6, vsReg sRem, 1, false))
                emit (VMov (pr Scratch6, vsImm 1u))
                emit (VShf (pr Scratch6, rz, vsReg sBit, pr Scratch6, ShfDir.Left, ShfType.U32, true))
                emit (VLop3 (pr Scratch6, sQuo, vsReg (pr Scratch6), rz, 0xFCuy))
                emit (VSel (sQuo, pr Scratch6, vsReg sQuo, 1, false))
                // if sBit == 0 -> done; else sBit -= 1; bra lDivLoop
                emit (VIsetp (1, Reg.PT, CmpOp.Eq, false, BoolOp.And, sBit, vsImm 0u, Reg.PT, false))
                emit (VBra (PredGuard.ofPred 1, lDivDone))
                emit (VIadd3 (sBit, sBit, vsImm 0xFFFFFFFFu, rz, false, false, false, Reg.PT, Reg.PT))
                emit (VBra (PredGuard.always, lDivLoop))
                emit (VLabel lDivDone)

                let rawRes = if isRem then sRem else sQuo
                if isSigned then
                    emit (VIsetp (1, Reg.PT, CmpOp.Ne, false, BoolOp.And, sSign, vsImm 0u, Reg.PT, false))
                    emit (VIadd3 (pr Scratch6, rz, vsReg rawRes, rz, false, true, false, Reg.PT, Reg.PT))
                    emit (VSel (dst, pr Scratch6, vsReg rawRes, 1, false))
                else
                    emit (VMov (dst, vsReg rawRes))

            // Lower a structured block
            let rec lowerBlock (bssyDepth: int) (loopLabels: (int * int) voption) (blk: Block) =
                for ins in blk.Instrs do
                    match ins with
                    | Instr.Const (v, t, c) ->
                        let vid = defineVal v t
                        let s, n = tyShape t
                        match c with
                        | CVec cs ->
                            let mutable j = 0
                            for item in cs do
                                if j < n then
                                    emit (VMov (vr vid j, vsImm (constToU32 s item)))
                                j <- j + 1
                        | _ ->
                            emit (VMov (vr vid 0, vsImm (constToU32 s c)))

                    | Instr.LoadBuiltin (v, t, b) ->
                        let vid = defineVal v t
                        match b with
                        | Builtin.WorkitemIdX -> emit (VS2r (vr0 vid, SReg.TidX))
                        | Builtin.WorkitemIdY -> emit (VS2r (vr0 vid, SReg.TidY))
                        | Builtin.WorkitemIdZ -> emit (VS2r (vr0 vid, SReg.TidZ))
                        | Builtin.WorkgroupIdX -> emit (VS2r (vr0 vid, SReg.CtaIdX))
                        | Builtin.WorkgroupIdY -> emit (VS2r (vr0 vid, SReg.CtaIdY))
                        | Builtin.WorkgroupIdZ -> emit (VS2r (vr0 vid, SReg.CtaIdZ))
                        | Builtin.NumWorkgroupsX -> emit (VLdc (vr0 vid, rz, 0, ConstAbi.OffNctaidX, MemWidth.W32))
                        | Builtin.NumWorkgroupsY -> emit (VLdc (vr0 vid, rz, 0, ConstAbi.OffNctaidY, MemWidth.W32))
                        | Builtin.NumWorkgroupsZ -> emit (VLdc (vr0 vid, rz, 0, ConstAbi.OffNctaidZ, MemWidth.W32))
                        | Builtin.GlobalInvocationIdX ->
                            let tCta = allocVReg 1 1
                            let tTid = allocVReg 1 1
                            emit (VS2r (vr0 tCta, SReg.CtaIdX))
                            emit (VS2r (vr0 tTid, SReg.TidX))
                            emit (VImad (vr0 vid, vr0 tCta, vsCbuf 0 ConstAbi.OffNtidX, vr0 tTid, false, false, false))
                        | Builtin.GlobalInvocationIdY ->
                            let tCta = allocVReg 1 1
                            let tTid = allocVReg 1 1
                            emit (VS2r (vr0 tCta, SReg.CtaIdY))
                            emit (VS2r (vr0 tTid, SReg.TidY))
                            emit (VImad (vr0 vid, vr0 tCta, vsCbuf 0 ConstAbi.OffNtidY, vr0 tTid, false, false, false))
                        | Builtin.GlobalInvocationIdZ ->
                            let tCta = allocVReg 1 1
                            let tTid = allocVReg 1 1
                            emit (VS2r (vr0 tCta, SReg.CtaIdZ))
                            emit (VS2r (vr0 tTid, SReg.TidZ))
                            emit (VImad (vr0 vid, vr0 tCta, vsCbuf 0 ConstAbi.OffNtidZ, vr0 tTid, false, false, false))
                        | Builtin.SubgroupLocalInvocationId ->
                            emit (VS2r (vr0 vid, SReg.LaneId))
                        | Builtin.SubgroupSize ->
                            emit (VMov (vr0 vid, vsImm 32u))
                        | Builtin.SubgroupId ->
                            let tX = allocVReg 1 1
                            let tY = allocVReg 1 1
                            let tZ = allocVReg 1 1
                            emit (VS2r (vr0 tX, SReg.TidX))
                            emit (VS2r (vr0 tY, SReg.TidY))
                            emit (VS2r (vr0 tZ, SReg.TidZ))
                            emit (VImad (vr0 tY, vr0 tY, vsImm (uint32 lx), vr0 tX, false, false, false))
                            emit (VImad (vr0 tZ, vr0 tZ, vsImm (uint32 (lx * ly)), vr0 tY, false, false, false))
                            emit (VShf (vr0 vid, vr0 tZ, vsImm 5u, rz, ShfDir.Right, ShfType.U32, true))
                        | _ -> emit (VMov (vr0 vid, vsImm 0u))

                    | Instr.AllocLocal (v, t) ->
                        let vid = defineVal v t
                        let _, n = tyShape t
                        let mutable j = 0
                        while j < n do
                            emit (VMov (vr vid j, vsImm 0u))
                            j <- j + 1

                    | Instr.LoadLocal (v, t, slot) ->
                        let vid = defineVal v t
                        let slotVr = valVReg.[slot]
                        let _, n = tyShape t
                        let mutable j = 0
                        while j < n do
                            emit (VMov (vr vid j, vsReg (vr slotVr j)))
                            j <- j + 1

                    | Instr.StoreLocal (slot, value) ->
                        let slotVr = valVReg.[slot]
                        let srcVr = valVReg.[value]
                        let _, n = tyShape valTy.[value]
                        let mutable j = 0
                        while j < n do
                            emit (VMov (vr slotVr j, vsReg (vr srcVr j)))
                            j <- j + 1

                    | Instr.Extract (v, t, x, idx) ->
                        let vid = defineVal v t
                        let xVr = valVReg.[x]
                        emit (VMov (vr0 vid, vsReg (vr xVr idx)))

                    | Instr.Insert (v, t, x, idx, y) ->
                        let vid = defineVal v t
                        let xVr = valVReg.[x]
                        let yVr = valVReg.[y]
                        let _, n = tyShape t
                        let mutable j = 0
                        while j < n do
                            let src = if j = idx then vr0 yVr else vr xVr j
                            emit (VMov (vr vid j, vsReg src))
                            j <- j + 1

                    | Instr.Compose (v, t, xs) ->
                        let vid = defineVal v t
                        let mutable dstC = 0
                        for item in xs do
                            let itemVr = valVReg.[item]
                            let _, w = tyShape valTy.[item]
                            let mutable j = 0
                            while j < w do
                                emit (VMov (vr vid dstC, vsReg (vr itemVr j)))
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
                            emit (VIsetp (0, Reg.PT, CmpOp.Ne, false, BoolOp.And, vr cVr cj, vsImm 0u, Reg.PT, false))
                            emit (VSel (vr vid j, vr aVr j, vsReg (vr bVr j), 0, false))
                            j <- j + 1

                    | Instr.Bin (v, t, op, a, b) ->
                        let vid = defineVal v t
                        let aVr = valVReg.[a]
                        let bVr = valVReg.[b]
                        let sa, na = tyShape valTy.[a]
                        let _, nb = tyShape valTy.[b]
                        let n = if na > nb then na else nb
                        if op = BinOp.Dot then
                            // Emit FMUL + FFMA chain!
                            emit (VFmul (vr0 vid, vr aVr 0, vsReg (vr bVr 0), false, false))
                            let mutable j = 1
                            while j < n do
                                emit (VFfma (vr0 vid, vr aVr j, vsReg (vr bVr j), vr0 vid, false, false, false))
                                j <- j + 1
                        else
                            let mutable j = 0
                            while j < n do
                                let aj = if j < na then j else na - 1
                                let bj = if j < nb then j else nb - 1
                                let d = vr vid j
                                let oa = vr aVr aj
                                let ob = vr bVr bj
                                match sa, op with
                                // Float32 binary ops
                                | F32, BinOp.Add -> emit (VFadd (d, oa, vsReg ob, false, false, false, false))
                                | F32, BinOp.Sub -> emit (VFadd (d, oa, vsReg ob, false, false, true, false))
                                | F32, BinOp.Mul -> emit (VFmul (d, oa, vsReg ob, false, false))
                                | F32, BinOp.Div ->
                                    // MUFU.RCP + 1 Newton-Raphson FFMA refinement + FMUL
                                    let tRcp = pr Scratch0
                                    let tErr = pr Scratch1
                                    emit (VMufu (tRcp, ob, MufuOp.Rcp))
                                    emit (VMov (tErr, vsImm (FloatBits.f32ToU32 1.0f)))
                                    emit (VFfma (tErr, ob, vsReg tRcp, tErr, true, false, false))
                                    emit (VFfma (tRcp, tRcp, vsReg tErr, tRcp, false, false, false))
                                    emit (VFmul (d, oa, vsReg tRcp, false, false))
                                | F32, BinOp.Min -> emit (VFmnmx (d, oa, vsReg ob, Reg.PT, true))
                                | F32, BinOp.Max -> emit (VFmnmx (d, oa, vsReg ob, Reg.PT, false))
                                | F32, (BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Le | BinOp.Gt | BinOp.Ge) ->
                                    let cmp =
                                        match op with
                                        | BinOp.Eq -> CmpOp.Eq | BinOp.Ne -> CmpOp.Neu
                                        | BinOp.Lt -> CmpOp.Lt | BinOp.Le -> CmpOp.Le
                                        | BinOp.Gt -> CmpOp.Gt | _ -> CmpOp.Ge
                                    emit (VFsetp (0, Reg.PT, cmp, BoolOp.And, oa, vsReg ob, Reg.PT, false))
                                    emit (VSel (d, pr Scratch0, vsImm 0u, 0, false)) // wait: need 1u on true!
                                    // Overwrite using clean imm 1u into Scratch0 first:
                                    vLen <- vLen - 1
                                    emit (VMov (pr Scratch0, vsImm 1u))
                                    emit (VSel (d, pr Scratch0, vsImm 0u, 0, false))
                                // Integer & Bool binary ops
                                | _, BinOp.Add -> emit (VIadd3 (d, oa, vsReg ob, rz, false, false, false, Reg.PT, Reg.PT))
                                | _, BinOp.Sub -> emit (VIadd3 (d, oa, vsReg ob, rz, false, true, false, Reg.PT, Reg.PT))
                                | _, BinOp.Mul -> emit (VImad (d, oa, vsReg ob, rz, (sa = I32), false, false))
                                | _, BinOp.Div -> emitIntDivRem d oa ob (sa = I32) false
                                | _, BinOp.Rem -> emitIntDivRem d oa ob (sa = I32) true
                                | _, BinOp.And -> emit (VLop3 (d, oa, vsReg ob, rz, 0xC0uy))
                                | _, BinOp.Or  -> emit (VLop3 (d, oa, vsReg ob, rz, 0xFCuy))
                                | _, BinOp.Xor -> emit (VLop3 (d, oa, vsReg ob, rz, 0x3Cuy))
                                | _, BinOp.Shl -> emit (VShf (d, rz, vsReg ob, oa, ShfDir.Left, ShfType.U32, true))
                                | _, BinOp.LShr -> emit (VShf (d, oa, vsReg ob, rz, ShfDir.Right, ShfType.U32, true))
                                | _, BinOp.AShr -> emit (VShf (d, oa, vsReg ob, rz, ShfDir.Right, ShfType.S32, true))
                                | _, BinOp.Min ->
                                    emit (VIsetp (0, Reg.PT, CmpOp.Lt, (sa = I32), BoolOp.And, oa, vsReg ob, Reg.PT, false))
                                    emit (VSel (d, oa, vsReg ob, 0, false))
                                | _, BinOp.Max ->
                                    emit (VIsetp (0, Reg.PT, CmpOp.Gt, (sa = I32), BoolOp.And, oa, vsReg ob, Reg.PT, false))
                                    emit (VSel (d, oa, vsReg ob, 0, false))
                                | _, (BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Le | BinOp.Gt | BinOp.Ge) ->
                                    let cmp =
                                        match op with
                                        | BinOp.Eq -> CmpOp.Eq | BinOp.Ne -> CmpOp.Ne
                                        | BinOp.Lt -> CmpOp.Lt | BinOp.Le -> CmpOp.Le
                                        | BinOp.Gt -> CmpOp.Gt | _ -> CmpOp.Ge
                                    emit (VIsetp (0, Reg.PT, cmp, (sa = I32), BoolOp.And, oa, vsReg ob, Reg.PT, false))
                                    emit (VMov (pr Scratch0, vsImm 1u))
                                    emit (VSel (d, pr Scratch0, vsImm 0u, 0, false))
                                | _ -> emit (VMov (d, vsImm 0u))
                                j <- j + 1

                    | Instr.Un (v, t, op, a) ->
                        let vid = defineVal v t
                        let aVr = valVReg.[a]
                        let sa, n = tyShape valTy.[a]
                        match op with
                        | UnOp.UnpackBfloat2x16 ->
                            emit (VShf (vr vid 0, rz, vsImm 16u, vr0 aVr, ShfDir.Left, ShfType.U32, true))
                            emit (VLop3 (vr vid 1, vr0 aVr, vsImm 0xFFFF0000u, rz, 0xC0uy))
                        | UnOp.UnpackInt8x4 ->
                            for laneByte = 0 to 3 do
                                let shL = uint32 ((3 - laneByte) * 8)
                                emit (VShf (pr Scratch0, rz, vsImm shL, vr0 aVr, ShfDir.Left, ShfType.U32, true))
                                emit (VShf (pr Scratch0, pr Scratch0, vsImm 24u, rz, ShfDir.Right, ShfType.S32, true))
                                emit (VI2f (vr vid laneByte, pr Scratch0, true, RoundMode.Rn))
                        | _ ->
                        let mutable j = 0
                        while j < n do
                            let d = vr vid j
                            let oa = vr aVr j
                            match op, sa with
                            | UnOp.Neg, F32 -> emit (VFadd (d, oa, vsImm 0u, true, false, false, false))
                            | UnOp.Abs, F32 -> emit (VFadd (d, oa, vsImm 0u, false, true, false, false))
                            | UnOp.Neg, _   -> emit (VIadd3 (d, rz, vsReg oa, rz, false, true, false, Reg.PT, Reg.PT))
                            | UnOp.Abs, I32 ->
                                emit (VIsetp (0, Reg.PT, CmpOp.Lt, true, BoolOp.And, oa, vsImm 0u, Reg.PT, false))
                                emit (VIadd3 (pr Scratch0, rz, vsReg oa, rz, false, true, false, Reg.PT, Reg.PT))
                                emit (VSel (d, pr Scratch0, vsReg oa, 0, false))
                            | UnOp.Abs, U32 -> emit (VMov (d, vsReg oa))
                            | UnOp.Not, _   -> emit (VLop3 (d, oa, vsImm 1u, rz, 0x3Cuy)) // oa ^ 1
                            | UnOp.BitNot, _ -> emit (VLop3 (d, oa, vsReg rz, rz, 0x0Fuy)) // ~oa
                            | UnOp.Sqrt, F32 -> emit (VMufu (d, oa, MufuOp.Sqrt))
                            | UnOp.Rsqrt, F32 -> emit (VMufu (d, oa, MufuOp.Rsq))
                            | UnOp.Rcp, F32 -> emit (VMufu (d, oa, MufuOp.Rcp))
                            | UnOp.Sin, F32 -> emit (VMufu (d, oa, MufuOp.Sin))
                            | UnOp.Cos, F32 -> emit (VMufu (d, oa, MufuOp.Cos))
                            | UnOp.Exp2, F32 -> emit (VMufu (d, oa, MufuOp.Ex2))
                            | UnOp.Log2, F32 -> emit (VMufu (d, oa, MufuOp.Lg2))
                            | UnOp.Floor, F32 -> emit (VFrnd (d, oa, RoundMode.Rm))
                            | UnOp.Ceil, F32 -> emit (VFrnd (d, oa, RoundMode.Rp))
                            | UnOp.Trunc, F32 -> emit (VFrnd (d, oa, RoundMode.Rz))
                            | UnOp.Round, F32 -> emit (VFrnd (d, oa, RoundMode.Rn))
                            | UnOp.FToI, _ -> emit (VF2i (d, oa, true, RoundMode.Rz))
                            | UnOp.FToU, _ -> emit (VF2i (d, oa, false, RoundMode.Rz))
                            | UnOp.IToF, _ -> emit (VI2f (d, oa, true, RoundMode.Rn))
                            | UnOp.UToF, _ -> emit (VI2f (d, oa, false, RoundMode.Rn))
                            | (UnOp.BitcastFToI | UnOp.BitcastIToF | UnOp.BitcastFToU | UnOp.BitcastUToF), _ ->
                                emit (VMov (d, vsReg oa))
                            | _ -> emit (VMov (d, vsReg oa))
                            j <- j + 1

                    | Instr.LoadBuffer (v, t, binding, off) ->
                        let vid = defineVal v t
                        let _, n = tyShape t
                        let resIdx = findStorageIdx binding
                        let addrV = emitGlobalAddr64 resIdx (ValueSome off)
                        match n with
                        | 1 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W32))
                        | 2 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W64))
                        | 4 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W128))
                        | _ ->
                            let mutable j = 0
                            while j < n do
                                emit (VLdg (vr vid j, vr0 addrV, j * 4, MemWidth.W32))
                                j <- j + 1

                    | Instr.StoreBuffer (binding, off, value) ->
                        let srcVr = valVReg.[value]
                        let _, n = tyShape valTy.[value]
                        let resIdx = findStorageIdx binding
                        let addrV = emitGlobalAddr64 resIdx (ValueSome off)
                        match n with
                        | 1 -> emit (VStg (vr0 addrV, vr0 srcVr, 0, MemWidth.W32))
                        | 2 -> emit (VStg (vr0 addrV, vr0 srcVr, 0, MemWidth.W64))
                        | 4 -> emit (VStg (vr0 addrV, vr0 srcVr, 0, MemWidth.W128))
                        | _ ->
                            let mutable j = 0
                            while j < n do
                                emit (VStg (vr0 addrV, vr srcVr j, j * 4, MemWidth.W32))
                                j <- j + 1

                    | Instr.LoadUniform (v, t, set, binding) ->
                        let vid = defineVal v t
                        let _, n = tyShape t
                        let resIdx = findUniformIdx set binding
                        let addrV = emitGlobalAddr64 resIdx ValueNone
                        match n with
                        | 1 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W32))
                        | 2 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W64))
                        | 4 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W128))
                        | _ ->
                            let mutable j = 0
                            while j < n do
                                emit (VLdg (vr vid j, vr0 addrV, j * 4, MemWidth.W32))
                                j <- j + 1

                    | Instr.LoadUniformOffset (v, t, set, binding, off) ->
                        let vid = defineVal v t
                        let _, n = tyShape t
                        let resIdx = findUniformIdx set binding
                        let addrV = emitGlobalAddr64 resIdx (ValueSome off)
                        match n with
                        | 1 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W32))
                        | 2 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W64))
                        | 4 -> emit (VLdg (vr0 vid, vr0 addrV, 0, MemWidth.W128))
                        | _ ->
                            let mutable j = 0
                            while j < n do
                                emit (VLdg (vr vid j, vr0 addrV, j * 4, MemWidth.W32))
                                j <- j + 1

                    | Instr.LoadShared (v, t, off) ->
                        let vid = defineVal v t
                        let offVr = valVReg.[off]
                        let _, n = tyShape t
                        match n with
                        | 1 -> emit (VLds (vr0 vid, vr0 offVr, 0, MemWidth.W32))
                        | 2 -> emit (VLds (vr0 vid, vr0 offVr, 0, MemWidth.W64))
                        | 4 -> emit (VLds (vr0 vid, vr0 offVr, 0, MemWidth.W128))
                        | _ ->
                            let mutable j = 0
                            while j < n do
                                emit (VLds (vr vid j, vr0 offVr, j * 4, MemWidth.W32))
                                j <- j + 1

                    | Instr.StoreShared (off, value) ->
                        let offVr = valVReg.[off]
                        let srcVr = valVReg.[value]
                        let _, n = tyShape valTy.[value]
                        match n with
                        | 1 -> emit (VSts (vr0 offVr, vr0 srcVr, 0, MemWidth.W32))
                        | 2 -> emit (VSts (vr0 offVr, vr0 srcVr, 0, MemWidth.W64))
                        | 4 -> emit (VSts (vr0 offVr, vr0 srcVr, 0, MemWidth.W128))
                        | _ ->
                            let mutable j = 0
                            while j < n do
                                emit (VSts (vr0 offVr, vr srcVr j, j * 4, MemWidth.W32))
                                j <- j + 1

                    | Instr.AtomicBuffer (v, t, aop, binding, off, x) ->
                        let vid = defineVal v t
                        let xVr = valVReg.[x]
                        let s, _ = tyShape t
                        let resIdx = findStorageIdx binding
                        let addrV = emitGlobalAddr64 resIdx (ValueSome off)
                        emit (VAtomg (vr0 vid, vr0 addrV, vr0 xVr, toAtomOp aop, s = I32))

                    | Instr.AtomicShared (v, t, aop, off, x) ->
                        let vid = defineVal v t
                        let offVr = valVReg.[off]
                        let xVr = valVReg.[x]
                        let s, _ = tyShape t
                        emit (VAtoms (vr0 vid, vr0 offVr, vr0 xVr, toAtomOp aop, s = I32))

                    | Instr.Barrier ->
                        emit (VMembar MemScope.Cta)
                        emit (VBarSync 0)

                    | Instr.If (cond, thenBlk, elseBlk) ->
                        let condVr = valVReg.[cond]
                        let escapes = containsEscape thenBlk.Instrs || containsEscape elseBlk.Instrs
                        let lElse = freshLabel ()
                        let lJoin = freshLabel ()
                        let useBssy = not escapes && bssyDepth < 16
                        if useBssy then
                            if bssyDepth + 1 > maxBssyDepth then maxBssyDepth <- bssyDepth + 1
                            emit (VBssy (bssyDepth, lJoin))
                        emit (VIsetp (0, Reg.PT, CmpOp.Eq, false, BoolOp.And, vr0 condVr, vsImm 0u, Reg.PT, false))
                        emit (VBra (PredGuard.ofPred 0, lElse))
                        lowerBlock (if useBssy then bssyDepth + 1 else bssyDepth) loopLabels thenBlk
                        emit (VBra (PredGuard.always, lJoin))
                        emit (VLabel lElse)
                        lowerBlock (if useBssy then bssyDepth + 1 else bssyDepth) loopLabels elseBlk
                        emit (VLabel lJoin)
                        if useBssy then
                            emit (VBsync bssyDepth)

                    | Instr.Loop body ->
                        let lHead = freshLabel ()
                        let lAfter = freshLabel ()
                        let useBssy = bssyDepth < 16
                        if useBssy then
                            if bssyDepth + 1 > maxBssyDepth then maxBssyDepth <- bssyDepth + 1
                            emit (VBssy (bssyDepth, lAfter))
                        emit (VLabel lHead)
                        lowerBlock (if useBssy then bssyDepth + 1 else bssyDepth) (ValueSome (lHead, lAfter)) body
                        emit (VBra (PredGuard.always, lHead))
                        emit (VLabel lAfter)
                        if useBssy then
                            emit (VBsync bssyDepth)

                    | Instr.Break ->
                        match loopLabels with
                        | ValueSome (_, lAfter) -> emit (VBra (PredGuard.always, lAfter))
                        | ValueNone -> ()

                    | Instr.Continue ->
                        match loopLabels with
                        | ValueSome (lHead, _) -> emit (VBra (PredGuard.always, lHead))
                        | ValueNone -> ()

                    | Instr.Return ->
                        emit (VExit PredGuard.always)

                    | Instr.SubgroupShuffle (v, t, mode, x, laneArg) ->
                        let vid = defineVal v t
                        let xVr = valVReg.[x]
                        let lVr = valVReg.[laneArg]
                        let _, n = tyShape t
                        let sMode, clampMask =
                            match mode with
                            | ShuffleMode.Idx  -> ShflMode.Idx, 0x1F
                            | ShuffleMode.Xor  -> ShflMode.Bfly, 0x1F
                            | ShuffleMode.Down -> ShflMode.Down, 0x1F
                            | ShuffleMode.Up   -> ShflMode.Up, 0x00
                        let mutable j = 0
                        while j < n do
                            emit (VShfl (vr vid j, Reg.PT, sMode, vr xVr j, vr0 lVr, clampMask))
                            j <- j + 1

                    | Instr.SubgroupBroadcast (v, t, x, laneArg) ->
                        let vid = defineVal v t
                        let xVr = valVReg.[x]
                        let lVr = valVReg.[laneArg]
                        let _, n = tyShape t
                        let mutable j = 0
                        while j < n do
                            emit (VShfl (vr vid j, Reg.PT, ShflMode.Idx, vr xVr j, vr0 lVr, 0x1F))
                            j <- j + 1

                    | Instr.SubgroupAdd (v, t, x) ->
                        let vid = defineVal v t
                        let xVr = valVReg.[x]
                        let st, n = tyShape t
                        let mutable j = 0
                        while j < n do
                            emit (VMov (vr vid j, vsReg (vr xVr j)))
                            for delta in [| 16u; 8u; 4u; 2u; 1u |] do
                                emit (VMov (pr Scratch0, vsImm delta))
                                emit (VShfl (pr Scratch1, Reg.PT, ShflMode.Bfly, vr vid j, pr Scratch0, 0x1F))
                                if st = F32 then
                                    emit (VFadd (vr vid j, vr vid j, vsReg (pr Scratch1), false, false, false, false))
                                else
                                    emit (VIadd3 (vr vid j, vr vid j, vsReg (pr Scratch1), rz, false, false, false, Reg.PT, Reg.PT))
                            j <- j + 1

                    | Instr.SubgroupMax (v, t, x) ->
                        let vid = defineVal v t
                        let xVr = valVReg.[x]
                        let st, n = tyShape t
                        let mutable j = 0
                        while j < n do
                            emit (VMov (vr vid j, vsReg (vr xVr j)))
                            for delta in [| 16u; 8u; 4u; 2u; 1u |] do
                                emit (VMov (pr Scratch0, vsImm delta))
                                emit (VShfl (pr Scratch1, Reg.PT, ShflMode.Bfly, vr vid j, pr Scratch0, 0x1F))
                                if st = F32 then
                                    emit (VFmnmx (vr vid j, vr vid j, vsReg (pr Scratch1), Reg.PT, false))
                                else
                                    emit (VIsetp (0, Reg.PT, CmpOp.Gt, (st = I32), BoolOp.And, vr vid j, vsReg (pr Scratch1), Reg.PT, false))
                                    emit (VSel (vr vid j, vr vid j, vsReg (pr Scratch1), 0, false))
                            j <- j + 1

                    | Instr.MatrixMulAcc (v, t, prec, shape, a, bVal, c) ->
                        let vid = defineVal v t
                        let aVr = valVReg.[a]
                        let bVr = valVReg.[bVal]
                        let cVr = valVReg.[c]
                        if shape.M = 16 && shape.N = 8 && shape.K = 16 then
                            emit (VHmma (vr0 vid, vr0 aVr, vr0 bVr, vr0 cVr, 16, 8, 16, prec = MmaPrecision.Bf16F32))
                        else
                            let _, n = tyShape valTy.[a]
                            emit (VMov (vr0 vid, vsReg (vr0 cVr)))
                            let mutable j = 0
                            while j < n do
                                emit (VFfma (vr0 vid, vr aVr j, vsReg (vr bVr j), vr0 vid, false, false, false))
                                j <- j + 1

                    | _ -> ()

            lowerBlock 0 ValueNone k.Body
            emit (VExit PredGuard.always)

            // -----------------------------------------------------------------
            // Phase 2: Strip VLabel -> flat instruction list + label -> instIdx
            // -----------------------------------------------------------------
            let labelToInst = Array.create (nextLabel + 1) 0
            let mutable instCount = 0
            let mutable idx = 0
            while idx < vLen do
                match vBuf.[idx] with
                | VLabel lid -> labelToInst.[lid] <- instCount
                | _ -> instCount <- instCount + 1
                idx <- idx + 1

            let flatV = Array.zeroCreate<VInstr> instCount
            let mutable fi = 0
            idx <- 0
            while idx < vLen do
                match vBuf.[idx] with
                | VLabel _ -> ()
                | vi ->
                    flatV.[fi] <- vi
                    fi <- fi + 1
                idx <- idx + 1

            // -----------------------------------------------------------------
            // Phase 3: Build Basic Blocks & CfgView -> Rbt.Compiler.Core!
            // -----------------------------------------------------------------
            let isLeader = Array.zeroCreate<byte> (instCount + 1)
            if instCount > 0 then isLeader.[0] <- 1uy
            let mutable i = 0
            while i < instCount do
                match flatV.[i] with
                | VBra (_, lbl) ->
                    let t = labelToInst.[lbl]
                    if t >= 0 && t < instCount then isLeader.[t] <- 1uy
                    if i + 1 < instCount then isLeader.[i + 1] <- 1uy
                | VExit _ ->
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
                | VBra (g, lbl) ->
                    let t = labelToInst.[lbl]
                    if t >= 0 && t < instCount then addSucc instToBlock.[t]
                    let isUncond = g.Pred = Reg.PT && not g.Inv
                    if not isUncond && lastIdx + 1 < instCount then addSucc instToBlock.[lastIdx + 1]
                | VExit g ->
                    let isUncond = g.Pred = Reg.PT && not g.Inv
                    if not isUncond && lastIdx + 1 < instCount then addSucc instToBlock.[lastIdx + 1]
                | _ ->
                    if lastIdx + 1 < instCount then addSucc instToBlock.[lastIdx + 1]
                let sArr = Array.init sc (fun j -> succBuf.[j])
                DenseMap.set succsMap (BlockId.ofIndex b) sArr
                b <- b + 1

            let cfg : CfgView = { Entry = BlockId.ofIndex 0; BlockCount = blockCount; Succs = succsMap }
            let dom = Dominators.compute cfg
            let natLoops = Cfg.naturalLoops cfg dom

            // Compute loop instruction intervals (InstrId * InstrId)[] from natural loops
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

            // Build InstrDefUse[] for Rbt.Compiler.Core.Liveness.computeLinearRanges
            let defUses = Array.zeroCreate<InstrDefUse> instCount
            i <- 0
            while i < instCount do
                let ds, us = vInstrDefUse flatV.[i]
                defUses.[i] <-
                    { Id = InstrId.ofIndex i
                      Defs = Array.init ds.Length (fun j -> VRegId.ofIndex ds.[j])
                      Uses = Array.init us.Length (fun j -> VRegId.ofIndex us.[j]) }
                i <- i + 1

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
            let reserved = DenseBitset.createForPhysRegs 256
            let mutable rr = RegBudget
            while rr < 256 do
                DenseBitset.add reserved (PhysReg.ofIndex rr)
                rr <- rr + 1
            let precolored = DenseMap.createForVRegs nextVReg

            let allocRes =
                RegAlloc.linearScanContigEx
                    nextVReg liveRanges spanWidths spanAligns RegBudget reserved precolored true

            if allocRes.SpillCount > 0 then
                Error "Register allocation spilled (exceeded 248 GPR budget)"
            elif not (RegAlloc.verifyNoInterference true nextVReg liveRanges allocRes.Allocations spanWidths) then
                Error "Internal error: register allocation interference detected"
            else
                // -------------------------------------------------------------
                // Phase 4: Materialize physical SassInst[] with resolved branch offsets
                // -------------------------------------------------------------
                let physOf (op: VOp) : int =
                    match op with
                    | PReg r -> r
                    | VReg (id, comp) ->
                        match DenseMap.tryGet allocRes.Allocations (VRegId.ofIndex id) with
                        | ValueSome (Reg pr) -> PhysReg.index pr + comp
                        | _ -> Reg.RZ

                let physSrc (s: VSrc) : SrcOp =
                    match s with
                    | VSOp op -> Gpr (physOf op)
                    | VSImm u -> Imm32 u
                    | VSCbuf (bank, off) -> Cbuf (bank, off)

                let rawInsts = Array.zeroCreate<SassInst> instCount
                i <- 0
                while i < instCount do
                    let relBytes (lbl: int) = (labelToInst.[lbl] - (i + 1)) * 16
                    rawInsts.[i] <-
                        match flatV.[i] with
                        | VLabel _ -> SassInst.make Nop
                        | VImad (d, a, b, c, s, hi, w) -> SassInst.make (Imad (physOf d, physOf a, physSrc b, physOf c, s, hi, w))
                        | VIadd3 (d, a, b, c, na, nb, nc, co, ci) -> SassInst.make (Iadd3 (physOf d, physOf a, physSrc b, physOf c, na, nb, nc, co, ci))
                        | VLop3 (d, a, b, c, lut) -> SassInst.make (Lop3 (physOf d, physOf a, physSrc b, physOf c, lut))
                        | VShf (d, a, b, c, dir, ty, wr) -> SassInst.make (Shf (physOf d, physOf a, physSrc b, physOf c, dir, ty, wr))
                        | VIsetp (p0, p1, cmp, s, bop, a, b, pp, pi) -> SassInst.make (Isetp (p0, p1, cmp, s, bop, physOf a, physSrc b, pp, pi))
                        | VSel (d, a, b, pp, pi) -> SassInst.make (Sel (physOf d, physOf a, physSrc b, pp, pi))
                        | VMov (d, b) -> SassInst.make (Mov (physOf d, physSrc b))
                        | VFfma (d, a, b, c, na, nb, nc) -> SassInst.make (Ffma (physOf d, physOf a, physSrc b, physOf c, na, nb, nc, false, false))
                        | VFadd (d, a, b, na, aa, nb, ab) -> SassInst.make (Fadd (physOf d, physOf a, physSrc b, na, aa, nb, ab, false, false))
                        | VFmul (d, a, b, na, nb) -> SassInst.make (Fmul (physOf d, physOf a, physSrc b, na, nb, false, false))
                        | VFmnmx (d, a, b, pp, pi) -> SassInst.make (Fmnmx (physOf d, physOf a, physSrc b, pp, pi, false, false, false, false))
                        | VFsetp (p0, p1, cmp, bop, a, b, pp, pi) -> SassInst.make (Fsetp (p0, p1, cmp, bop, physOf a, physSrc b, pp, pi, false, false, false, false))
                        | VMufu (d, a, mop) -> SassInst.make (Mufu (physOf d, physOf a, mop, false, false))
                        | VI2f (d, a, s, rnd) -> SassInst.make (I2f (physOf d, physOf a, s, rnd))
                        | VF2i (d, a, s, rnd) -> SassInst.make (F2i (physOf d, physOf a, s, rnd))
                        | VFrnd (d, a, rnd) -> SassInst.make (Frnd (physOf d, physOf a, rnd))
                        | VLdg (d, addr, off, w) -> SassInst.make (Ldg (physOf d, physOf addr, off, w, true, MemScope.Gpu, 0))
                        | VStg (addr, src, off, w) -> SassInst.make (Stg (physOf addr, physOf src, off, w, true, MemScope.Gpu, 0))
                        | VLds (d, addr, off, w) -> SassInst.make (Lds (physOf d, physOf addr, off, w))
                        | VSts (addr, src, off, w) -> SassInst.make (Sts (physOf addr, physOf src, off, w))
                        | VLdc (d, addr, bank, off, w) -> SassInst.make (Ldc (physOf d, physOf addr, bank, off, w))
                        | VAtomg (d, addr, data, op, s) -> SassInst.make (Atomg (physOf d, physOf addr, physOf data, 0, op, s, MemScope.Gpu))
                        | VAtoms (d, addr, data, op, s) -> SassInst.make (Atoms (physOf d, physOf addr, physOf data, 0, op, s))
                        | VBra (g, lbl) -> SassInst.makeGuarded g (Bra (relBytes lbl))
                        | VBssy (bar, lbl) -> SassInst.make (Bssy (bar, relBytes lbl))
                        | VBsync bar -> SassInst.make (Bsync bar)
                        | VBarSync bar -> SassInst.make (BarSync bar)
                        | VMembar sc -> SassInst.make (Membar sc)
                        | VS2r (d, sr) -> SassInst.make (S2r (physOf d, sr))
                        | VShfl (d, pd, mode, a, b, cm) -> SassInst.make (Shfl (physOf d, pd, mode, physOf a, physOf b, cm))
                        | VHmma (d, a, b, c, m, n, k, bf) -> SassInst.make (Hmma (physOf d, physOf a, physOf b, physOf c, m, n, k, bf))
                        | VExit g -> SassInst.makeGuarded g Exit
                    i <- i + 1

                // -------------------------------------------------------------
                // Phase 5: Software Scoreboard Schedule + Independent Verify + Encode
                // -------------------------------------------------------------
                let scheduled = SassScoreboard.schedule arch rawInsts
                match SassScoreboard.verify arch scheduled with
                | SassScoreboard.HazardFound hs ->
                    Error ("Scoreboard verification failed with " + string hs.Length + " hazards")
                | SassScoreboard.VerifiedOk _ ->
                    let words = SassEncode.encodeProgram arch scheduled
                    let bytes = SassEncode.toBytes words
                    Ok { Target = arch
                         Name = k.Name
                         LocalSize = (lx, ly, lz)
                         Resources = resources
                         SharedBytes = k.SharedBytes
                         RegCount = allocRes.PeakRegs
                         SpillCount = allocRes.SpillCount
                         BarrierCount = maxBssyDepth
                         LoopCount = natLoops.Length
                         Insts = scheduled
                         Code = words
                         CodeBytes = bytes }
        | _ ->
            Error "NvidiaSassBackend currently supports Compute stage kernels"

/// Build c[0] constant bank parameter buffer matching ConstAbi for QMD / SassEmu.
let buildConstBank0
    (localSize: int * int * int)
    (gridSize: int * int * int)
    (resourceAddrsAndSizes: (uint64 * uint64)[]) : byte[] =
    let totalSize = ConstAbi.OffParams + resourceAddrsAndSizes.Length * 16 + 64
    let buf = Array.zeroCreate<byte> totalSize
    let writeU32 off (v: uint32) =
        buf.[off + 0] <- byte (v &&& 0xFFu)
        buf.[off + 1] <- byte ((v >>> 8) &&& 0xFFu)
        buf.[off + 2] <- byte ((v >>> 16) &&& 0xFFu)
        buf.[off + 3] <- byte ((v >>> 24) &&& 0xFFu)
    let (lx, ly, lz) = localSize
    let (gx, gy, gz) = gridSize
    writeU32 ConstAbi.OffNtidX (uint32 lx)
    writeU32 ConstAbi.OffNtidY (uint32 ly)
    writeU32 ConstAbi.OffNtidZ (uint32 lz)
    writeU32 ConstAbi.OffNctaidX (uint32 gx)
    writeU32 ConstAbi.OffNctaidY (uint32 gy)
    writeU32 ConstAbi.OffNctaidZ (uint32 gz)
    let mutable i = 0
    while i < resourceAddrsAndSizes.Length do
        let (addr, sz) = resourceAddrsAndSizes.[i]
        let o = ConstAbi.OffParams + i * 16
        writeU32 (o + 0)  (uint32 (addr &&& 0xFFFFFFFFUL))
        writeU32 (o + 4)  (uint32 (addr >>> 32))
        writeU32 (o + 8)  (uint32 (sz &&& 0xFFFFFFFFUL))
        writeU32 (o + 12) (uint32 (sz >>> 32))
        i <- i + 1
    buf
