#if RBT
module Gpu.NvidiaSass.SassEmu
#else
module Gpu.Nvidia.SassEmu
#endif

// =============================================================================
// Pure-F# 32-Lane SIMT Warp SASS Instruction Interpreter
// =============================================================================
// Executes actual encoded 128-bit SassWord[] (Lo, Hi) binaries via SassDecode.
// Supports:
//  - 32-lane SIMT predicated execution
//  - Volta/Turing/Ampere/Ada/Blackwell BSSY/BSYNC convergence barrier stack
//    with nested divergent branches, loops with break/continue, and early exit
//  - 64-bit global memory (LDG/STG/ATOMG/RED) across mapped buffer regions
//  - Shared memory (LDS/STS/ATOMS) + multi-warp CTA BAR.SYNC
//  - Constant memory banks c[bank][off] (LDC + Cbuf ALU operands)
//  - Special registers S2R (TID.X/Y/Z, CTAID.X/Y/Z, LANEID, lane masks)
//  - Warp shuffles (SHFL.IDX/UP/DOWN/BFLY)
//  - Full Int32/UInt32/Float32/MUFU/I2F/F2I/FRND semantics

#if RBT
open Gpu.NvidiaSass.SassTypes
open Gpu.NvidiaSass.SassDecode
#else
open Gpu.Nvidia.SassTypes
open Gpu.Nvidia.SassDecode
#endif

/// Optional hardware MMU-backed global memory callbacks (used by VirtualNvidiaGpu).
/// Returning `Error faultCode` immediately traps the warp with `EmuTrap(faultCode, pc)`!
type GlobalMemHooks = {
    ReadU32: uint64 -> Result<uint32, int>
    WriteU32: uint64 -> uint32 -> Result<unit, int>
    ReadU8: uint64 -> Result<uint32, int>
    WriteU8: uint64 -> uint32 -> Result<unit, int>
}

type GlobalRegion = {
    BaseAddr: uint64
    Data: byte[]
}

type CtaLaunchConfig = {
    Arch: SmArch
    LocalSize: int * int * int      // (ntid.x, ntid.y, ntid.z)
    GridSize: int * int * int       // (nctaid.x, nctaid.y, nctaid.z)
    SharedBytes: int
    GlobalRegions: GlobalRegion[]
    ConstBanks: byte[][]            // c[0..7]
    MaxStepsPerWarp: int
}

[<Struct>]
type EmuResult =
    | EmuOk of totalInstsExecuted: int64 * totalWarps: int
    | EmuDecodeError of pc: int * err: DecodeError
    | EmuTrap of msgCode: int * pc: int

[<Struct>]
type private BssyState = {
    mutable Active: bool
    mutable TargetPC: int
    mutable PartMask: uint32
    mutable ArrivedMask: uint32
}

[<Struct>]
type private DeferredPath = {
    PC: int
    Mask: uint32
}

type private WarpState = {
    Regs: uint32[]            // flat [lane * 256 + reg]
    Preds: byte[]             // flat [lane * 8 + pred]
    TidX: int[]
    TidY: int[]
    TidZ: int[]
    CtaX: int
    CtaY: int
    CtaZ: int
    mutable ActiveMask: uint32
    mutable ExitedMask: uint32
    mutable PC: int
    mutable AtBarrier: bool
    mutable Done: bool
    mutable Steps: int
    Bssy: BssyState[]         // 16 hardware convergence barriers B0..B15
    Deferred: DeferredPath[]  // deferred divergent path stack
    mutable DefSp: int
}

let inline private f2u (x: float32) : uint32 = FloatBits.f32ToU32 x
let inline private u2f (u: uint32) : float32 = FloatBits.u32ToF32 u

let inline private readU32LE (b: byte[]) (off: int) : uint32 =
    uint32 b.[off]
    ||| (uint32 b.[off + 1] <<< 8)
    ||| (uint32 b.[off + 2] <<< 16)
    ||| (uint32 b.[off + 3] <<< 24)

let inline private writeU32LE (b: byte[]) (off: int) (v: uint32) : unit =
    b.[off]     <- byte (v &&& 0xFFu)
    b.[off + 1] <- byte ((v >>> 8) &&& 0xFFu)
    b.[off + 2] <- byte ((v >>> 16) &&& 0xFFu)
    b.[off + 3] <- byte ((v >>> 24) &&& 0xFFu)

let private readConstU32 (banks: byte[][]) (bank: int) (off: int) : uint32 =
    if bank >= 0 && bank < banks.Length then
        let arr = banks.[bank]
        if off >= 0 && off + 4 <= arr.Length then readU32LE arr off else 0u
    else 0u

let private readGlobalU32 (regions: GlobalRegion[]) (addr: uint64) : uint32 =
    let mutable found = 0u
    let mutable i = 0
    let mutable hit = false
    while not hit && i < regions.Length do
        let r = regions.[i]
        if addr >= r.BaseAddr then
            let off = addr - r.BaseAddr
            if off + 4UL <= uint64 r.Data.Length then
                found <- readU32LE r.Data (int off)
                hit <- true
        i <- i + 1
    found

let private readGlobalU8 (regions: GlobalRegion[]) (addr: uint64) : uint32 =
    let mutable found = 0u
    let mutable i = 0
    let mutable hit = false
    while not hit && i < regions.Length do
        let r = regions.[i]
        if addr >= r.BaseAddr then
            let off = addr - r.BaseAddr
            if off < uint64 r.Data.Length then
                found <- uint32 r.Data.[int off]
                hit <- true
        i <- i + 1
    found

let private writeGlobalU32 (regions: GlobalRegion[]) (addr: uint64) (v: uint32) : unit =
    let mutable i = 0
    let mutable hit = false
    while not hit && i < regions.Length do
        let r = regions.[i]
        if addr >= r.BaseAddr then
            let off = addr - r.BaseAddr
            if off + 4UL <= uint64 r.Data.Length then
                writeU32LE r.Data (int off) v
                hit <- true
        i <- i + 1

let private writeGlobalU8 (regions: GlobalRegion[]) (addr: uint64) (v: uint32) : unit =
    let mutable i = 0
    let mutable hit = false
    while not hit && i < regions.Length do
        let r = regions.[i]
        if addr >= r.BaseAddr then
            let off = addr - r.BaseAddr
            if off < uint64 r.Data.Length then
                r.Data.[int off] <- byte (v &&& 0xFFu)
                hit <- true
        i <- i + 1

let private evalLop3 (a: uint32) (b: uint32) (c: uint32) (lut: byte) : uint32 =
    // NVIDIA LOP3.LUT: Ta=0xF0, Tb=0xCC, Tc=0xAA -> 8-bit truth table indexed by (a_bit<<2 | b_bit<<1 | c_bit)
    let mutable res = 0u
    let l = int lut
    if (l &&& 0x01) <> 0 then res <- res ||| (~~~a &&& ~~~b &&& ~~~c)
    if (l &&& 0x02) <> 0 then res <- res ||| (~~~a &&& ~~~b &&& c)
    if (l &&& 0x04) <> 0 then res <- res ||| (~~~a &&& b &&& ~~~c)
    if (l &&& 0x08) <> 0 then res <- res ||| (~~~a &&& b &&& c)
    if (l &&& 0x10) <> 0 then res <- res ||| (a &&& ~~~b &&& ~~~c)
    if (l &&& 0x20) <> 0 then res <- res ||| (a &&& ~~~b &&& c)
    if (l &&& 0x40) <> 0 then res <- res ||| (a &&& b &&& ~~~c)
    if (l &&& 0x80) <> 0 then res <- res ||| (a &&& b &&& c)
    res

let private evalIntCmp (cmp: CmpOp) (isSigned: bool) (a: uint32) (b: uint32) : bool =
    if isSigned then
        let sa, sb = int32 a, int32 b
        match cmp with
        | CmpOp.Lt -> sa < sb
        | CmpOp.Eq -> sa = sb
        | CmpOp.Le -> sa <= sb
        | CmpOp.Gt -> sa > sb
        | CmpOp.Ne -> sa <> sb
        | CmpOp.Ge -> sa >= sb
        | _ -> false
    else
        match cmp with
        | CmpOp.Lt -> a < b
        | CmpOp.Eq -> a = b
        | CmpOp.Le -> a <= b
        | CmpOp.Gt -> a > b
        | CmpOp.Ne -> a <> b
        | CmpOp.Ge -> a >= b
        | _ -> false

let private evalFloatCmp (cmp: CmpOp) (a: float32) (b: float32) : bool =
    let nan = System.Single.IsNaN a || System.Single.IsNaN b
    match cmp with
    | CmpOp.Lt  -> (not nan) && a < b
    | CmpOp.Eq  -> (not nan) && a = b
    | CmpOp.Le  -> (not nan) && a <= b
    | CmpOp.Gt  -> (not nan) && a > b
    | CmpOp.Ne  -> (not nan) && a <> b
    | CmpOp.Ge  -> (not nan) && a >= b
    | CmpOp.Num -> not nan
    | CmpOp.Nan -> nan
    | CmpOp.Ltu -> nan || a < b
    | CmpOp.Equ -> nan || a = b
    | CmpOp.Leu -> nan || a <= b
    | CmpOp.Gtu -> nan || a > b
    | CmpOp.Neu -> nan || a <> b
    | CmpOp.Geu -> nan || a >= b
    | _ -> false

let private evalBoolOp (bop: BoolOp) (a: bool) (b: bool) : bool =
    match bop with
    | BoolOp.And -> a && b
    | BoolOp.Or  -> a || b
    | BoolOp.Xor -> a <> b
    | _ -> a && b

let private applyFloatMod (v: float32) (isAbs: bool) (isNeg: bool) : float32 =
    let a = if isAbs then (if v < 0.0f then -v else v) else v
    if isNeg then -a else a

let private applySat (v: float32) (sat: bool) : float32 =
    if not sat then v
    elif System.Single.IsNaN v || v < 0.0f then 0.0f
    elif v > 1.0f then 1.0f
    else v

let private applyRoundF32 (v: float32) (rnd: RoundMode) : float32 =
    match rnd with
    | RoundMode.Rn -> float32 (System.Math.Round(float v, System.MidpointRounding.ToEven))
    | RoundMode.Rm -> float32 (System.Math.Floor(float v))
    | RoundMode.Rp -> float32 (System.Math.Ceiling(float v))
    | RoundMode.Rz -> float32 (System.Math.Truncate(float v))
    | _ -> v

let private evalAtom (op: AtomOp) (isSigned: bool) (oldVal: uint32) (operand: uint32) : uint32 =
    match op with
    | AtomOp.Add  -> oldVal + operand
    | AtomOp.And  -> oldVal &&& operand
    | AtomOp.Or   -> oldVal ||| operand
    | AtomOp.Xor  -> oldVal ^^^ operand
    | AtomOp.Exch -> operand
    | AtomOp.Min ->
        if isSigned then
            if int32 oldVal < int32 operand then oldVal else operand
        else
            if oldVal < operand then oldVal else operand
    | AtomOp.Max ->
        if isSigned then
            if int32 oldVal > int32 operand then oldVal else operand
        else
            if oldVal > operand then oldVal else operand
    | _ -> oldVal

let inline private getReg (w: WarpState) (lane: int) (r: int) : uint32 =
    if r >= Reg.RZ || r < 0 then 0u else w.Regs.[lane * 256 + r]

let inline private setReg (w: WarpState) (lane: int) (r: int) (v: uint32) : unit =
    if r >= 0 && r < Reg.RZ then w.Regs.[lane * 256 + r] <- v

let inline private getPred (w: WarpState) (lane: int) (p: int) : bool =
    if p >= Reg.PT || p < 0 then true else w.Preds.[lane * 8 + p] <> 0uy

let inline private setPred (w: WarpState) (lane: int) (p: int) (v: bool) : unit =
    if p >= 0 && p < Reg.PT then w.Preds.[lane * 8 + p] <- (if v then 1uy else 0uy)

let inline private getSrcB (w: WarpState) (banks: byte[][]) (lane: int) (sb: SrcOp) : uint32 =
    match sb with
    | Gpr r -> getReg w lane r
    | Imm32 u -> u
    | Cbuf (bank, off) -> readConstU32 banks bank off

let private resumeDeferredOrFinish (w: WarpState) : unit =
    if w.DefSp > 0 then
        w.DefSp <- w.DefSp - 1
        let d = w.Deferred.[w.DefSp]
        w.PC <- d.PC
        w.ActiveMask <- d.Mask
    else
        // Check if any BSSY barrier has arrived lanes waiting after sibling lanes exited
        let mutable resumed = false
        let mutable b = 15
        while not resumed && b >= 0 do
            if w.Bssy.[b].Active then
                let livePart = w.Bssy.[b].PartMask &&& (~~~w.ExitedMask)
                if livePart <> 0u && (w.Bssy.[b].ArrivedMask &&& livePart) = livePart then
                    w.PC <- w.Bssy.[b].TargetPC
                    w.ActiveMask <- livePart
                    w.Bssy.[b].Active <- false
                    w.Bssy.[b].ArrivedMask <- 0u
                    resumed <- true
            b <- b - 1
        if not resumed then
            w.Done <- true

let private stepWarp (cfg: CtaLaunchConfig) (hooksOpt: GlobalMemHooks voption) (shared: byte[]) (decoded: SassInst[]) (w: WarpState) (faultOut: byref<int>) : int =
    let idx = w.PC / 16
    if idx < 0 || idx >= decoded.Length then
        w.Done <- true
        0
    else
        let inst = decoded.[idx]
        w.Steps <- w.Steps + 1

        // Compute lane guard mask (subset of ActiveMask where guard predicate is true)
        let mutable execMask = 0u
        let mutable lane = 0
        while lane < 32 do
            let bit = 1u <<< lane
            if (w.ActiveMask &&& bit) <> 0u then
                let pv = getPred w lane inst.Guard.Pred
                let pass = if inst.Guard.Inv then not pv else pv
                if pass then execMask <- execMask ||| bit
            lane <- lane + 1

        let nextPC = w.PC + 16
        match inst.Op with
        | Nop | Membar _ ->
            w.PC <- nextPC
            1

        | BarSync _ ->
            w.PC <- nextPC
            w.AtBarrier <- true
            1

        | Exit ->
            w.ExitedMask <- w.ExitedMask ||| execMask
            // Remove exited lanes from any active BSSY participation masks
            let mutable b = 0
            while b < 16 do
                if w.Bssy.[b].Active then
                    w.Bssy.[b].PartMask <- w.Bssy.[b].PartMask &&& (~~~execMask)
                b <- b + 1
            let remaining = w.ActiveMask &&& (~~~execMask)
            if remaining = 0u then
                resumeDeferredOrFinish w
            else
                w.ActiveMask <- remaining
                w.PC <- nextPC
            1

        | Bssy (barIdx, relBytes) ->
            let bi = barIdx &&& 15
            w.Bssy.[bi].Active <- true
            w.Bssy.[bi].TargetPC <- nextPC + relBytes
            w.Bssy.[bi].PartMask <- w.ActiveMask
            w.Bssy.[bi].ArrivedMask <- 0u
            w.PC <- nextPC
            1

        | Bsync barIdx ->
            let bi = barIdx &&& 15
            if w.Bssy.[bi].Active then
                w.Bssy.[bi].ArrivedMask <- w.Bssy.[bi].ArrivedMask ||| w.ActiveMask
                let livePart = w.Bssy.[bi].PartMask &&& (~~~w.ExitedMask)
                if (w.Bssy.[bi].ArrivedMask &&& livePart) = livePart then
                    w.ActiveMask <- livePart
                    w.Bssy.[bi].Active <- false
                    w.Bssy.[bi].ArrivedMask <- 0u
                    w.PC <- nextPC
                else
                    resumeDeferredOrFinish w
            else
                w.PC <- nextPC
            1

        | Bra relBytes ->
            let targetPC = nextPC + relBytes
            let taken = execMask
            let notTaken = w.ActiveMask &&& (~~~execMask)
            if taken = 0u then
                w.PC <- nextPC
            elif notTaken = 0u then
                w.PC <- targetPC
            else
                // Divergent branch: push taken path onto deferred stack, continue fallthrough
                if w.DefSp < w.Deferred.Length then
                    w.Deferred.[w.DefSp] <- { PC = targetPC; Mask = taken }
                    w.DefSp <- w.DefSp + 1
                w.ActiveMask <- notTaken
                w.PC <- nextPC
            1

        | Shfl (rd, pd, mode, ra, rb, clampMask) ->
            // Read source values from all active lanes before writing any destination
            let srcVals = Array.zeroCreate<uint32> 32
            lane <- 0
            while lane < 32 do
                srcVals.[lane] <- getReg w lane ra
                lane <- lane + 1
            let segMask = (clampMask >>> 8) &&& 0x1F
            let clamp = clampMask &&& 0x1F
            lane <- 0
            while lane < 32 do
                if (execMask &&& (1u <<< lane)) <> 0u then
                    let bVal = int (getReg w lane rb) &&& 0x1F
                    let minLane = lane &&& segMask
                    let maxLane = minLane ||| (clamp &&& (~~~segMask))
                    let srcLane, inBounds =
                        match mode with
                        | ShflMode.Idx ->
                            let sl = minLane ||| (bVal &&& (~~~segMask))
                            sl, (sl <= maxLane)
                        | ShflMode.Up ->
                            let sl = lane - bVal
                            sl, (sl >= minLane)
                        | ShflMode.Down ->
                            let sl = lane + bVal
                            sl, (sl <= maxLane)
                        | ShflMode.Bfly ->
                            let sl = lane ^^^ bVal
                            sl, (sl <= maxLane)
                        | _ -> lane, true
                    let picked = if inBounds && srcLane >= 0 && srcLane < 32 then srcLane else lane
                    setReg w lane rd srcVals.[picked]
                    setPred w lane pd inBounds
                lane <- lane + 1
            w.PC <- nextPC
            1

        | Hmma (rd, ra, rb, rc, shapeM, shapeN, shapeK, isBf16) ->
            // Exact 32-lane NVIDIA Tensor Core HMMA.16816.F32 (FP16 or BF16 inputs, FP32 accumulate)
            let decode2 (u: uint32) =
                if isBf16 then
                    FloatBits.bf16ToF32 (uint16 (u &&& 0xFFFFu)), FloatBits.bf16ToF32 (uint16 (u >>> 16))
                else
                    FloatBits.f16ToF32 (uint16 (u &&& 0xFFFFu)), FloatBits.f16ToF32 (uint16 (u >>> 16))
            if shapeM = 16 && shapeN = 8 && shapeK = 16 then
                let matA = Array.zeroCreate<float32> (16 * 16)
                let matB = Array.zeroCreate<float32> (16 * 8)
                lane <- 0
                while lane < 32 do
                    let g = lane / 4
                    let t = lane % 4
                    let a00, a01 = decode2 (getReg w lane ra)
                    let a10, a11 = decode2 (getReg w lane (ra + 1))
                    let a20, a21 = decode2 (getReg w lane (ra + 2))
                    let a30, a31 = decode2 (getReg w lane (ra + 3))
                    matA.[g * 16 + t * 2] <- a00
                    matA.[g * 16 + t * 2 + 1] <- a01
                    matA.[(g + 8) * 16 + t * 2] <- a10
                    matA.[(g + 8) * 16 + t * 2 + 1] <- a11
                    matA.[g * 16 + t * 2 + 8] <- a20
                    matA.[g * 16 + t * 2 + 9] <- a21
                    matA.[(g + 8) * 16 + t * 2 + 8] <- a30
                    matA.[(g + 8) * 16 + t * 2 + 9] <- a31
                    let b00, b01 = decode2 (getReg w lane rb)
                    let b10, b11 = decode2 (getReg w lane (rb + 1))
                    matB.[(t * 2) * 8 + g] <- b00
                    matB.[(t * 2 + 1) * 8 + g] <- b01
                    matB.[(t * 2 + 8) * 8 + g] <- b10
                    matB.[(t * 2 + 9) * 8 + g] <- b11
                    lane <- lane + 1
                lane <- 0
                while lane < 32 do
                    if (execMask &&& (1u <<< lane)) <> 0u then
                        let g = lane / 4
                        let t = lane % 4
                        let dotRC row col =
                            let mutable acc = 0.0f
                            let mutable kk = 0
                            while kk < 16 do
                                acc <- acc + matA.[row * 16 + kk] * matB.[kk * 8 + col]
                                kk <- kk + 1
                            acc
                        let d0 = u2f (getReg w lane rc) + dotRC g (t * 2)
                        let d1 = u2f (getReg w lane (rc + 1)) + dotRC g (t * 2 + 1)
                        let d2 = u2f (getReg w lane (rc + 2)) + dotRC (g + 8) (t * 2)
                        let d3 = u2f (getReg w lane (rc + 3)) + dotRC (g + 8) (t * 2 + 1)
                        setReg w lane rd (f2u d0)
                        setReg w lane (rd + 1) (f2u d1)
                        setReg w lane (rd + 2) (f2u d2)
                        setReg w lane (rd + 3) (f2u d3)
                    lane <- lane + 1
            w.PC <- nextPC
            1

        | _ ->
            // Per-lane data processing / memory instruction
            let mutable fault = -1
            let readG32 (addr: uint64) : uint32 =
                match hooksOpt with
                | ValueNone -> readGlobalU32 cfg.GlobalRegions addr
                | ValueSome h ->
                    match h.ReadU32 addr with
                    | Ok v -> v
                    | Error fc ->
                        if fault < 0 then fault <- fc
                        0u
            let readG8 (addr: uint64) : uint32 =
                match hooksOpt with
                | ValueNone -> readGlobalU8 cfg.GlobalRegions addr
                | ValueSome h ->
                    match h.ReadU8 addr with
                    | Ok v -> v
                    | Error fc ->
                        if fault < 0 then fault <- fc
                        0u
            let writeG32 (addr: uint64) (v: uint32) : unit =
                match hooksOpt with
                | ValueNone -> writeGlobalU32 cfg.GlobalRegions addr v
                | ValueSome h ->
                    match h.WriteU32 addr v with
                    | Ok () -> ()
                    | Error fc -> if fault < 0 then fault <- fc
            let writeG8 (addr: uint64) (v: uint32) : unit =
                match hooksOpt with
                | ValueNone -> writeGlobalU8 cfg.GlobalRegions addr v
                | ValueSome h ->
                    match h.WriteU8 addr v with
                    | Ok () -> ()
                    | Error fc -> if fault < 0 then fault <- fc

            lane <- 0
            while lane < 32 && fault < 0 do
                if (execMask &&& (1u <<< lane)) <> 0u then
                    match inst.Op with
                    | Imad (rd, ra, sb, rc, isSigned, isHi, isWide) ->
                        let a = getReg w lane ra
                        let b = getSrcB w cfg.ConstBanks lane sb
                        let c = getReg w lane rc
                        if isWide then
                            let prod =
                                if isSigned then uint64 (int64 (int32 a) * int64 (int32 b))
                                else uint64 a * uint64 b
                            let c64 = uint64 c ||| (uint64 (getReg w lane (rc + 1)) <<< 32)
                            let sum = prod + c64
                            setReg w lane rd (uint32 (sum &&& 0xFFFFFFFFUL))
                            setReg w lane (rd + 1) (uint32 (sum >>> 32))
                        elif isHi then
                            let prod =
                                if isSigned then uint64 (int64 (int32 a) * int64 (int32 b))
                                else uint64 a * uint64 b
                            setReg w lane rd (uint32 (prod >>> 32) + c)
                        else
                            let prod = uint32 (uint64 a * uint64 b)
                            setReg w lane rd (prod + c)

                    | Iadd3 (rd, ra, sb, rc, negA, negB, negC, carryOut, carryIn) ->
                        let a0 = getReg w lane ra
                        let b0 = getSrcB w cfg.ConstBanks lane sb
                        let c0 = getReg w lane rc
                        // SM75+ IADD3 negation uses two's complement (~x + 1); for 2-op add with RZ, -x works cleanly
                        let a = if negA then (0u - a0) else a0
                        let b = if negB then (0u - b0) else b0
                        let c = if negC then (0u - c0) else c0
                        let cin = if carryIn < Reg.PT && getPred w lane carryIn then 1UL else 0UL
                        let sum64 = uint64 a + uint64 b + uint64 c + cin
                        setReg w lane rd (uint32 (sum64 &&& 0xFFFFFFFFUL))
                        if carryOut < Reg.PT then
                            setPred w lane carryOut ((sum64 >>> 32) <> 0UL)

                    | Lop3 (rd, ra, sb, rc, lut) ->
                        let a = getReg w lane ra
                        let b = getSrcB w cfg.ConstBanks lane sb
                        let c = getReg w lane rc
                        setReg w lane rd (evalLop3 a b c lut)

                    | Shf (rd, ra, sb, rc, dir, ty, wrap) ->
                        let lo32 = getReg w lane ra
                        let hi32 = getReg w lane rc
                        let shRaw = getSrcB w cfg.ConstBanks lane sb
                        let sh = if wrap then int (shRaw &&& 31u) else (if shRaw > 32u then 32 else int shRaw)
                        let res =
                            match dir with
                            | ShfDir.Left ->
                                if sh = 0 then hi32
                                elif sh >= 32 then lo32
                                else (hi32 <<< sh) ||| (lo32 >>> (32 - sh))
                            | ShfDir.Right ->
                                match ty with
                                | ShfType.S32 ->
                                    if sh = 0 then lo32
                                    elif sh >= 32 then uint32 (int32 lo32 >>> 31)
                                    else uint32 (int32 lo32 >>> sh)
                                | ShfType.S64 ->
                                    if sh = 0 then lo32
                                    elif sh >= 32 then uint32 (int32 hi32 >>> 31)
                                    else
                                        let comb = (uint64 hi32 <<< 32) ||| uint64 lo32
                                        uint32 (int64 comb >>> sh)
                                | ShfType.U32 ->
                                    if sh = 0 then lo32
                                    elif sh >= 32 then 0u
                                    else lo32 >>> sh
                                | _ ->
                                    if sh = 0 then lo32
                                    elif sh >= 32 then hi32
                                    else
                                        let comb = (uint64 hi32 <<< 32) ||| uint64 lo32
                                        uint32 (comb >>> sh)
                            | _ -> lo32
                        setReg w lane rd res

                    | Isetp (pd0, pd1, cmp, isSigned, bop, ra, sb, pp, ppInv) ->
                        let a = getReg w lane ra
                        let b = getSrcB w cfg.ConstBanks lane sb
                        let cRes = evalIntCmp cmp isSigned a b
                        let pv = getPred w lane pp
                        let pEff = if ppInv then not pv else pv
                        setPred w lane pd0 (evalBoolOp bop cRes pEff)
                        setPred w lane pd1 (evalBoolOp bop (not cRes) pEff)

                    | Sel (rd, ra, sb, pp, ppInv) ->
                        let pv = getPred w lane pp
                        let selA = if ppInv then not pv else pv
                        let v = if selA then getReg w lane ra else getSrcB w cfg.ConstBanks lane sb
                        setReg w lane rd v

                    | Mov (rd, sb) ->
                        setReg w lane rd (getSrcB w cfg.ConstBanks lane sb)

                    | Ffma (rd, ra, sb, rc, negA, negB, negC, sat, _) ->
                        let a = applyFloatMod (u2f (getReg w lane ra)) false negA
                        let b = applyFloatMod (u2f (getSrcB w cfg.ConstBanks lane sb)) false negB
                        let c = applyFloatMod (u2f (getReg w lane rc)) false negC
                        let r = applySat (float32 (float a * float b + float c)) sat
                        setReg w lane rd (f2u r)

                    | Fadd (rd, ra, sb, negA, absA, negB, absB, sat, _) ->
                        let a = applyFloatMod (u2f (getReg w lane ra)) absA negA
                        let b = applyFloatMod (u2f (getSrcB w cfg.ConstBanks lane sb)) absB negB
                        setReg w lane rd (f2u (applySat (a + b) sat))

                    | Fmul (rd, ra, sb, negA, negB, sat, _) ->
                        let a = applyFloatMod (u2f (getReg w lane ra)) false negA
                        let b = applyFloatMod (u2f (getSrcB w cfg.ConstBanks lane sb)) false negB
                        setReg w lane rd (f2u (applySat (a * b) sat))

                    | Fmnmx (rd, ra, sb, pp, ppInv, absA, absB, negA, negB) ->
                        let a = applyFloatMod (u2f (getReg w lane ra)) absA negA
                        let b = applyFloatMod (u2f (getSrcB w cfg.ConstBanks lane sb)) absB negB
                        let pv = getPred w lane pp
                        let isMax = if ppInv then not pv else pv
                        let res =
                            if System.Single.IsNaN a then b
                            elif System.Single.IsNaN b then a
                            elif isMax then (if a >= b then a else b)
                            else (if a <= b then a else b)
                        setReg w lane rd (f2u res)

                    | Fsetp (pd0, pd1, cmp, bop, ra, sb, pp, ppInv, absA, absB, negA, negB) ->
                        let a = applyFloatMod (u2f (getReg w lane ra)) absA negA
                        let b = applyFloatMod (u2f (getSrcB w cfg.ConstBanks lane sb)) absB negB
                        let cRes = evalFloatCmp cmp a b
                        let pv = getPred w lane pp
                        let pEff = if ppInv then not pv else pv
                        setPred w lane pd0 (evalBoolOp bop cRes pEff)
                        setPred w lane pd1 (evalBoolOp bop (not cRes) pEff)

                    | Mufu (rd, ra, mop, negA, absA) ->
                        let a = applyFloatMod (u2f (getReg w lane ra)) absA negA
                        let r =
                            match mop with
                            | MufuOp.Rcp  -> 1.0f / a
                            | MufuOp.Rsq  -> 1.0f / float32 (System.Math.Sqrt(float a))
                            | MufuOp.Sqrt -> float32 (System.Math.Sqrt(float a))
                            | MufuOp.Sin  -> float32 (System.Math.Sin(float a))
                            | MufuOp.Cos  -> float32 (System.Math.Cos(float a))
                            | MufuOp.Ex2  -> float32 (System.Math.Pow(2.0, float a))
                            | MufuOp.Lg2  -> float32 (System.Math.Log(float a, 2.0))
                            | _ -> a
                        setReg w lane rd (f2u r)

                    | I2f (rd, ra, srcSigned, _) ->
                        let u = getReg w lane ra
                        let f = if srcSigned then float32 (int32 u) else float32 u
                        setReg w lane rd (f2u f)

                    | F2i (rd, ra, dstSigned, rnd) ->
                        let f = applyRoundF32 (u2f (getReg w lane ra)) rnd
                        let u =
                            if dstSigned then
                                if System.Single.IsNaN f then 0u
                                elif f >= 2147483647.0f then uint32 System.Int32.MaxValue
                                elif f <= -2147483648.0f then uint32 System.Int32.MinValue
                                else uint32 (int32 f)
                            else
                                if System.Single.IsNaN f || f <= 0.0f then 0u
                                elif f >= 4294967295.0f then System.UInt32.MaxValue
                                else uint32 f
                        setReg w lane rd u

                    | Frnd (rd, ra, rnd) ->
                        let f = applyRoundF32 (u2f (getReg w lane ra)) rnd
                        setReg w lane rd (f2u f)

                    | Ldg (rd, ra, immOff, width, is64, _, _) ->
                        let baseAddr =
                            if is64 then
                                uint64 (getReg w lane ra) ||| (uint64 (getReg w lane (ra + 1)) <<< 32)
                            else
                                uint64 (getReg w lane ra)
                        let addr = uint64 (int64 baseAddr + int64 immOff)
                        if width = MemWidth.W8 then
                            setReg w lane rd (readG8 addr)
                        else
                            let nRegs = MemWidth.regCount width
                            let mutable k = 0
                            while k < nRegs && fault < 0 do
                                setReg w lane (rd + k) (readG32 (addr + uint64 (k * 4)))
                                k <- k + 1

                    | Stg (ra, rb, immOff, width, is64, _, _) ->
                        let baseAddr =
                            if is64 then
                                uint64 (getReg w lane ra) ||| (uint64 (getReg w lane (ra + 1)) <<< 32)
                            else
                                uint64 (getReg w lane ra)
                        let addr = uint64 (int64 baseAddr + int64 immOff)
                        if width = MemWidth.W8 then
                            writeG8 addr (getReg w lane rb)
                        else
                            let nRegs = MemWidth.regCount width
                            let mutable k = 0
                            while k < nRegs && fault < 0 do
                                writeG32 (addr + uint64 (k * 4)) (getReg w lane (rb + k))
                                k <- k + 1

                    | Lds (rd, ra, immOff, width) ->
                        let off = int (getReg w lane ra) + immOff
                        let nRegs = MemWidth.regCount width
                        let mutable k = 0
                        while k < nRegs do
                            let o = off + k * 4
                            let v = if o >= 0 && o + 4 <= shared.Length then readU32LE shared o else 0u
                            setReg w lane (rd + k) v
                            k <- k + 1

                    | Sts (ra, rb, immOff, width) ->
                        let off = int (getReg w lane ra) + immOff
                        let nRegs = MemWidth.regCount width
                        let mutable k = 0
                        while k < nRegs do
                            let o = off + k * 4
                            if o >= 0 && o + 4 <= shared.Length then
                                writeU32LE shared o (getReg w lane (rb + k))
                            k <- k + 1

                    | Ldc (rd, ra, bank, byteOff, width) ->
                        let dynOff = int (getReg w lane ra) + byteOff
                        let nRegs = MemWidth.regCount width
                        let mutable k = 0
                        while k < nRegs do
                            setReg w lane (rd + k) (readConstU32 cfg.ConstBanks bank (dynOff + k * 4))
                            k <- k + 1

                    | Atomg (rd, ra, rb, immOff, aop, isSigned, _) ->
                        let baseAddr = uint64 (getReg w lane ra) ||| (uint64 (getReg w lane (ra + 1)) <<< 32)
                        let addr = uint64 (int64 baseAddr + int64 immOff)
                        let oldV = readG32 addr
                        if fault < 0 then
                            let newV = evalAtom aop isSigned oldV (getReg w lane rb)
                            writeG32 addr newV
                            setReg w lane rd oldV

                    | Atoms (rd, ra, rb, immOff, aop, isSigned) ->
                        let off = int (getReg w lane ra) + immOff
                        if off >= 0 && off + 4 <= shared.Length then
                            let oldV = readU32LE shared off
                            let newV = evalAtom aop isSigned oldV (getReg w lane rb)
                            writeU32LE shared off newV
                            setReg w lane rd oldV
                        else
                            setReg w lane rd 0u

                    | Red (ra, rb, immOff, aop, isSigned, _) ->
                        let baseAddr = uint64 (getReg w lane ra) ||| (uint64 (getReg w lane (ra + 1)) <<< 32)
                        let addr = uint64 (int64 baseAddr + int64 immOff)
                        let oldV = readG32 addr
                        if fault < 0 then
                            let newV = evalAtom aop isSigned oldV (getReg w lane rb)
                            writeG32 addr newV

                    | S2r (rd, sreg) ->
                        let v =
                            match sreg with
                            | SReg.LaneId -> uint32 lane
                            | SReg.TidX   -> uint32 w.TidX.[lane]
                            | SReg.TidY   -> uint32 w.TidY.[lane]
                            | SReg.TidZ   -> uint32 w.TidZ.[lane]
                            | SReg.CtaIdX -> uint32 w.CtaX
                            | SReg.CtaIdY -> uint32 w.CtaY
                            | SReg.CtaIdZ -> uint32 w.CtaZ
                            | SReg.EqMask -> 1u <<< lane
                            | SReg.LtMask -> (1u <<< lane) - 1u
                            | SReg.LeMask -> if lane = 31 then 0xFFFFFFFFu else (1u <<< (lane + 1)) - 1u
                            | SReg.GtMask -> if lane = 31 then 0u else ~~~((1u <<< (lane + 1)) - 1u)
                            | SReg.GeMask -> ~~~((1u <<< lane) - 1u)
                            | SReg.ClockLo -> uint32 w.Steps
                            | _ -> 0u
                        setReg w lane rd v

                    | _ -> ()
                lane <- lane + 1
            faultOut <- fault
            w.PC <- nextPC
            1

/// Execute an encoded 128-bit SASS program across a full grid of CTAs (multi-warp SIMT!)
/// with optional hardware MMU global memory callbacks.
let runGridWithHooks (cfg: CtaLaunchConfig) (hooksOpt: GlobalMemHooks voption) (program: SassWord[]) : EmuResult =
    match decodeProgram cfg.Arch program with
    | Error (idx, err) -> EmuDecodeError (idx * 16, err)
    | Ok decoded ->
        let (lx, ly, lz) = cfg.LocalSize
        let (gx, gy, gz) = cfg.GridSize
        let totalThreads = lx * ly * lz
        let warpsPerCta = (totalThreads + 31) / 32
        let maxSteps = if cfg.MaxStepsPerWarp <= 0 then 100000 else cfg.MaxStepsPerWarp

        let mutable totalInsts = 0L
        let mutable totalWarps = 0
        let mutable trap : (int * int) voption = ValueNone

        let mutable cz = 0
        while cz < gz && trap.IsNone do
            let mutable cy = 0
            while cy < gy && trap.IsNone do
                let mutable cx = 0
                while cx < gx && trap.IsNone do
                    let shared = Array.zeroCreate<byte> cfg.SharedBytes
                    let warps = Array.zeroCreate<WarpState> warpsPerCta
                    let mutable wi = 0
                    while wi < warpsPerCta do
                        let tidX = Array.zeroCreate<int> 32
                        let tidY = Array.zeroCreate<int> 32
                        let tidZ = Array.zeroCreate<int> 32
                        let mutable mask = 0u
                        let mutable l = 0
                        while l < 32 do
                            let flatTid = wi * 32 + l
                            if flatTid < totalThreads then
                                mask <- mask ||| (1u <<< l)
                                tidX.[l] <- flatTid % lx
                                tidY.[l] <- (flatTid / lx) % ly
                                tidZ.[l] <- flatTid / (lx * ly)
                            l <- l + 1
                        warps.[wi] <-
                            { Regs = Array.zeroCreate<uint32> (32 * 256)
                              Preds = Array.zeroCreate<byte> (32 * 8)
                              TidX = tidX; TidY = tidY; TidZ = tidZ
                              CtaX = cx; CtaY = cy; CtaZ = cz
                              ActiveMask = mask
                              ExitedMask = 0u
                              PC = 0
                              AtBarrier = false
                              Done = (mask = 0u)
                              Steps = 0
                              Bssy = Array.init 16 (fun _ -> { Active = false; TargetPC = 0; PartMask = 0u; ArrivedMask = 0u })
                              Deferred = Array.zeroCreate<DeferredPath> 64
                              DefSp = 0 }
                        totalWarps <- totalWarps + 1
                        wi <- wi + 1

                    // Execute all warps in CTA with BAR.SYNC lockstep synchronization
                    let mutable ctaDone = false
                    while not ctaDone && trap.IsNone do
                        let mutable anyProgressed = false
                        let mutable allDone = true
                        let mutable allBarOrDone = true
                        wi <- 0
                        while wi < warpsPerCta && trap.IsNone do
                            let w = warps.[wi]
                            while not w.Done && not w.AtBarrier && trap.IsNone do
                                if w.Steps >= maxSteps then
                                    trap <- ValueSome (1, w.PC)
                                else
                                    let mutable faultCode = -1
                                    let pcBefore = w.PC
                                    totalInsts <- totalInsts + int64 (stepWarp cfg hooksOpt shared decoded w &faultCode)
                                    if faultCode >= 0 then
                                        trap <- ValueSome (faultCode, pcBefore)
                                    else
                                        anyProgressed <- true
                            if not w.Done then allDone <- false
                            if not w.Done && not w.AtBarrier then allBarOrDone <- false
                            wi <- wi + 1

                        if allDone then
                            ctaDone <- true
                        elif allBarOrDone then
                            // All live warps reached BAR.SYNC: release barrier!
                            wi <- 0
                            while wi < warpsPerCta do
                                warps.[wi].AtBarrier <- false
                                wi <- wi + 1
                        elif not anyProgressed && trap.IsNone then
                            trap <- ValueSome (2, 0)
                    cx <- cx + 1
                cy <- cy + 1
            cz <- cz + 1

        match trap with
        | ValueSome (code, pc) -> EmuTrap (code, pc)
        | ValueNone -> EmuOk (totalInsts, totalWarps)

/// Execute an encoded 128-bit SASS program across a full grid of CTAs (multi-warp SIMT!).
let runGrid (cfg: CtaLaunchConfig) (program: SassWord[]) : EmuResult =
    runGridWithHooks cfg ValueNone program
