#if RBT
module Gpu.NvidiaSass.SassScoreboard
#else
module Gpu.Nvidia.SassScoreboard
#endif

// =============================================================================
// Software Scoreboard & Stall-Cycle Scheduler + Independent CFG Hazard Verifier
// =============================================================================
// Pure freestanding F# (arrays & bitmasks, zero BCL collections).
//
// Models SM75..SM120 execution rules:
//  - Fixed-latency ALU/CMP/CVT pipes: RAW requires elapsed Stall >= pipeline latency
//  - Variable-latency LSU/SFU/S2R/SHFL pipes: allocate 6 hardware barriers B0..B5
//    * WrBar tracks destination readiness (resolves RAW & WAW)
//    * RdBar tracks async source operand consumption (resolves WAR)
//    * WaitMask (6-bit) waits on barriers before issuing the instruction
//  - Control-flow & loop back-edges: verified via independent CFG fixed-point
//    dataflow across fallthrough, taken branches, and back-edges, plus BSSY/BSYNC
//    convergence barrier balance checking.

#if RBT
open Gpu.NvidiaSass.SassTypes
#else
open Gpu.Nvidia.SassTypes
#endif

[<Struct>]
type HazardKind =
    | InvalidStallZero
    | RawFixedGpr
    | RawFixedPred
    | RawBarrierGpr
    | RawBarrierPred
    | WawBarrierGpr
    | WawBarrierPred
    | WarBarrierGpr
    | BssyBsyncMismatch
    | InvalidBranchTarget

[<Struct>]
type HazardReport = {
    InstIndex: int
    Kind: HazardKind
    RegOrBar: int
    Detail: int
}

type ScoreboardVerifyResult =
    | VerifiedOk of checkedInsts: int * maxBarriersUsed: int * totalStalls: int
    | HazardFound of hazards: HazardReport[]

type Footprint = {
    GprReads: int[]
    GprWrites: int[]
    PredReads: int[]
    PredWrites: int[]
    IsVarLat: bool
    HasAsyncSrc: bool
    FixedLat: int
}

let private addUnique (buf: int[]) (len: int) (v: int) (sentinel: int) : int =
    if v >= 0 && v < sentinel then
        let mutable found = false
        let mutable i = 0
        while not found && i < len do
            if buf.[i] = v then found <- true
            i <- i + 1
        if not found && len < buf.Length then
            buf.[len] <- v
            len + 1
        else len
    else len

let private slice (buf: int[]) (len: int) : int[] =
    let out = Array.zeroCreate<int> len
    let mutable i = 0
    while i < len do
        out.[i] <- buf.[i]
        i <- i + 1
    out

/// Compute static register read/write footprint and pipeline timing class.
let footprint (arch: SmArch) (inst: SassInst) : Footprint =
    let info = SmTarget.info arch
    let gr = Array.zeroCreate<int> 12
    let gw = Array.zeroCreate<int> 8
    let pr = Array.zeroCreate<int> 4
    let pw = Array.zeroCreate<int> 4
    let mutable grN = 0
    let mutable gwN = 0
    let mutable prN = 0
    let mutable pwN = 0

    let rGpr r = grN <- addUnique gr grN r Reg.RZ
    let wGpr r = gwN <- addUnique gw gwN r Reg.RZ
    let rPred p = prN <- addUnique pr prN p Reg.PT
    let wPred p = pwN <- addUnique pw pwN p Reg.PT
    let rSrcOp sb =
        match sb with
        | Gpr r -> rGpr r
        | Imm32 _ | Cbuf _ -> ()
    let rGprSpan baseReg count =
        let mutable k = 0
        while k < count do
            rGpr (baseReg + k)
            k <- k + 1
    let wGprSpan baseReg count =
        let mutable k = 0
        while k < count do
            wGpr (baseReg + k)
            k <- k + 1

    // Guard predicate is always read before issue
    rPred inst.Guard.Pred

    let mutable isVarLat = false
    let mutable hasAsyncSrc = false
    let mutable fixedLat = 0

    match inst.Op with
    | Imad (rd, ra, sb, rc, _, _, isWide) ->
        rGpr ra; rSrcOp sb; rGpr rc
        wGprSpan rd (if isWide then 2 else 1)
        fixedLat <- info.AluLatency
    | Iadd3 (rd, ra, sb, rc, _, _, _, carryOut, carryIn) ->
        rGpr ra; rSrcOp sb; rGpr rc
        rPred carryIn
        wGpr rd; wPred carryOut
        fixedLat <- info.AluLatency
    | Lop3 (rd, ra, sb, rc, _) ->
        rGpr ra; rSrcOp sb; rGpr rc
        wGpr rd
        fixedLat <- info.AluLatency
    | Shf (rd, ra, sb, rc, _, _, _) ->
        rGpr ra; rSrcOp sb; rGpr rc
        wGpr rd
        fixedLat <- info.AluLatency
    | Isetp (pd0, pd1, _, _, _, ra, sb, pp, _) ->
        rGpr ra; rSrcOp sb; rPred pp
        wPred pd0; wPred pd1
        fixedLat <- info.CmpLatency
    | Sel (rd, ra, sb, pp, _) ->
        rGpr ra; rSrcOp sb; rPred pp
        wGpr rd
        fixedLat <- info.AluLatency
    | Mov (rd, sb) ->
        rSrcOp sb
        wGpr rd
        fixedLat <- info.AluLatency
    | Shfl (rd, pd, _, ra, rb, _) ->
        rGpr ra; rGpr rb
        wGpr rd; wPred pd
        isVarLat <- true
    | Ffma (rd, ra, sb, rc, _, _, _, _, _) ->
        rGpr ra; rSrcOp sb; rGpr rc
        wGpr rd
        fixedLat <- info.AluLatency
    | Fadd (rd, ra, sb, _, _, _, _, _, _) ->
        rGpr ra; rSrcOp sb
        wGpr rd
        fixedLat <- info.AluLatency
    | Fmul (rd, ra, sb, _, _, _, _) ->
        rGpr ra; rSrcOp sb
        wGpr rd
        fixedLat <- info.AluLatency
    | Fmnmx (rd, ra, sb, pp, _, _, _, _, _) ->
        rGpr ra; rSrcOp sb; rPred pp
        wGpr rd
        fixedLat <- info.AluLatency
    | Fsetp (pd0, pd1, _, _, ra, sb, pp, _, _, _, _, _) ->
        rGpr ra; rSrcOp sb; rPred pp
        wPred pd0; wPred pd1
        fixedLat <- info.CmpLatency
    | Mufu (rd, ra, _, _, _) ->
        rGpr ra
        wGpr rd
        isVarLat <- true
    | I2f (rd, ra, _, _)
    | F2i (rd, ra, _, _)
    | Frnd (rd, ra, _) ->
        rGpr ra
        wGpr rd
        fixedLat <- info.CvtLatency
    | Hmma (rd, ra, rb, rc, _, _, shapeK, _) ->
        let aRegs = if shapeK >= 16 then 4 else 2
        let bRegs = if shapeK >= 16 then 2 else 1
        rGprSpan ra aRegs
        rGprSpan rb bRegs
        rGprSpan rc 4
        wGprSpan rd 4
        isVarLat <- true
        hasAsyncSrc <- true
    | Ldg (rd, ra, _, width, is64, _, _) ->
        rGprSpan ra (if is64 then 2 else 1)
        wGprSpan rd (MemWidth.regCount width)
        isVarLat <- true
        hasAsyncSrc <- true
    | Stg (ra, rb, _, width, is64, _, _) ->
        rGprSpan ra (if is64 then 2 else 1)
        rGprSpan rb (MemWidth.regCount width)
        isVarLat <- true
        hasAsyncSrc <- true
    | Lds (rd, ra, _, width) ->
        rGpr ra
        wGprSpan rd (MemWidth.regCount width)
        isVarLat <- true
        hasAsyncSrc <- true
    | Sts (ra, rb, _, width) ->
        rGpr ra
        rGprSpan rb (MemWidth.regCount width)
        isVarLat <- true
        hasAsyncSrc <- true
    | Ldc (rd, ra, _, _, width) ->
        rGpr ra
        wGprSpan rd (MemWidth.regCount width)
        isVarLat <- true
        hasAsyncSrc <- true
    | Atomg (rd, ra, rb, _, _, _, _) ->
        rGprSpan ra 2
        rGpr rb
        wGpr rd
        isVarLat <- true
        hasAsyncSrc <- true
    | Atoms (rd, ra, rb, _, _, _) ->
        rGpr ra; rGpr rb
        wGpr rd
        isVarLat <- true
        hasAsyncSrc <- true
    | Red (ra, rb, _, _, _, _) ->
        rGprSpan ra 2
        rGpr rb
        isVarLat <- true
        hasAsyncSrc <- true
    | S2r (rd, _) ->
        wGpr rd
        isVarLat <- true
    | Bra _ | Bssy _ | Bsync _ | Exit | BarSync _ | Membar _ | Nop -> ()

    { GprReads = slice gr grN
      GprWrites = slice gw gwN
      PredReads = slice pr prN
      PredWrites = slice pw pwN
      IsVarLat = isVarLat
      HasAsyncSrc = hasAsyncSrc
      FixedLat = fixedLat }

let private isControlOrSync (op: SassOp) : bool =
    match op with
    | Bra _ | Bssy _ | Bsync _ | Exit | BarSync _ | Membar _ -> true
    | _ -> false

let private branchTargetIndex (i: int) (relBytes: int) : int =
    i + 1 + (relBytes / 16)

/// Schedule scoreboard barriers (WrBar/RdBar/WaitMask) and fixed-latency Stall counts
/// without altering instruction indices or branch offsets.
let schedule (arch: SmArch) (insts: SassInst[]) : SassInst[] =
    let n = insts.Length
    let out = Array.zeroCreate<SassInst> n
    if n = 0 then out
    else
        // Identify all branch / convergence targets (join blocks & loop headers)
        let isTarget = Array.zeroCreate<byte> n
        let mutable i = 0
        while i < n do
            match insts.[i].Op with
            | Bra rel ->
                let tgt = branchTargetIndex i rel
                if tgt >= 0 && tgt < n then isTarget.[tgt] <- 1uy
            | Bssy (_, rel) ->
                let tgt = branchTargetIndex i rel
                if tgt >= 0 && tgt < n then isTarget.[tgt] <- 1uy
            | _ -> ()
            i <- i + 1

        let fixGpr = Array.zeroCreate<int> 255
        let fixPred = Array.zeroCreate<int> 7
        let wrBarGpr = Array.zeroCreate<int> 255
        let wrBarPred = Array.zeroCreate<int> 7
        let rdBarGpr = Array.zeroCreate<int> 255
        let mutable activeBars = 0
        let mutable nextBar = 0

        let advanceCycles (cycles: int) =
            let mutable r = 0
            while r < 255 do
                let v = fixGpr.[r] - cycles
                fixGpr.[r] <- if v > 0 then v else 0
                r <- r + 1
            let mutable p = 0
            while p < 7 do
                let v = fixPred.[p] - cycles
                fixPred.[p] <- if v > 0 then v else 0
                p <- p + 1

        let maxAllFix () : int =
            let mutable m = 0
            let mutable r = 0
            while r < 255 do
                if fixGpr.[r] > m then m <- fixGpr.[r]
                r <- r + 1
            let mutable p = 0
            while p < 7 do
                if fixPred.[p] > m then m <- fixPred.[p]
                p <- p + 1
            m

        let clearBarMask (mask: int) =
            if mask <> 0 then
                let inv = ~~~mask
                activeBars <- activeBars &&& inv
                let mutable r = 0
                while r < 255 do
                    wrBarGpr.[r] <- wrBarGpr.[r] &&& inv
                    rdBarGpr.[r] <- rdBarGpr.[r] &&& inv
                    r <- r + 1
                let mutable p = 0
                while p < 7 do
                    wrBarPred.[p] <- wrBarPred.[p] &&& inv
                    p <- p + 1

        i <- 0
        while i < n do
            let cur = insts.[i]
            let fp = footprint arch cur
            let ctrlOp = isControlOrSync cur.Op
            let enteringTarget = isTarget.[i] <> 0uy

            // 1. Compute fixed-latency RAW stall needed BEFORE issuing `cur`
            let mutable needFix = 0
            if enteringTarget then
                // Fallthrough edge entering a branch target must arrive with clean fixed pipe
                needFix <- maxAllFix ()
            else
                let mutable k = 0
                while k < fp.GprReads.Length do
                    let rem = fixGpr.[fp.GprReads.[k]]
                    if rem > needFix then needFix <- rem
                    k <- k + 1
                k <- 0
                while k < fp.PredReads.Length do
                    let rem = fixPred.[fp.PredReads.[k]]
                    if rem > needFix then needFix <- rem
                    k <- k + 1
                if ctrlOp then
                    let m = maxAllFix ()
                    if m > needFix then needFix <- m

            // Absorb needed fixed-latency stall into previous instruction's Stall count
            if needFix > 0 && i > 0 then
                let prev = out.[i - 1]
                let newStall = prev.Ctrl.Stall + needFix
                let clamped = if newStall > 15 then 15 else newStall
                out.[i - 1] <- { prev with Ctrl = { prev.Ctrl with Stall = clamped } }
                advanceCycles needFix

            // 2. Compute variable-latency barrier WaitMask for `cur`
            let mutable waitMask = cur.Ctrl.WaitMask &&& 0x3F
            if ctrlOp || enteringTarget then
                // Drain all in-flight variable-latency barriers before branch/sync or at join target
                waitMask <- waitMask ||| activeBars
            else
                let mutable k = 0
                while k < fp.GprReads.Length do
                    waitMask <- waitMask ||| wrBarGpr.[fp.GprReads.[k]]
                    k <- k + 1
                k <- 0
                while k < fp.PredReads.Length do
                    waitMask <- waitMask ||| wrBarPred.[fp.PredReads.[k]]
                    k <- k + 1
                k <- 0
                while k < fp.GprWrites.Length do
                    let r = fp.GprWrites.[k]
                    waitMask <- waitMask ||| wrBarGpr.[r] ||| rdBarGpr.[r]
                    k <- k + 1
                k <- 0
                while k < fp.PredWrites.Length do
                    waitMask <- waitMask ||| wrBarPred.[fp.PredWrites.[k]]
                    k <- k + 1

            // 3. Allocate WrBar / RdBar if variable-latency
            let mutable wrBar = Reg.NoBar
            let mutable rdBar = Reg.NoBar
            if fp.IsVarLat then
                if fp.GprWrites.Length > 0 || fp.PredWrites.Length > 0 then
                    wrBar <- nextBar
                    nextBar <- (nextBar + 1) % 6
                    if (activeBars &&& (1 <<< wrBar)) <> 0 then
                        waitMask <- waitMask ||| (1 <<< wrBar)
                if fp.HasAsyncSrc && fp.GprReads.Length > 0 then
                    rdBar <- nextBar
                    nextBar <- (nextBar + 1) % 6
                    if (activeBars &&& (1 <<< rdBar)) <> 0 then
                        waitMask <- waitMask ||| (1 <<< rdBar)

            // WaitMask takes effect before `cur` issues
            clearBarMask waitMask

            // Record newly allocated barriers
            if wrBar <> Reg.NoBar then
                let bm = 1 <<< wrBar
                activeBars <- activeBars ||| bm
                let mutable k = 0
                while k < fp.GprWrites.Length do
                    wrBarGpr.[fp.GprWrites.[k]] <- wrBarGpr.[fp.GprWrites.[k]] ||| bm
                    k <- k + 1
                k <- 0
                while k < fp.PredWrites.Length do
                    wrBarPred.[fp.PredWrites.[k]] <- wrBarPred.[fp.PredWrites.[k]] ||| bm
                    k <- k + 1
            if rdBar <> Reg.NoBar then
                let bm = 1 <<< rdBar
                activeBars <- activeBars ||| bm
                let mutable k = 0
                while k < fp.GprReads.Length do
                    rdBarGpr.[fp.GprReads.[k]] <- rdBarGpr.[fp.GprReads.[k]] ||| bm
                    k <- k + 1

            // Record fixed-latency outputs (and clear any stale fixed countdown on overwritten regs)
            if fp.FixedLat > 0 then
                let mutable k = 0
                while k < fp.GprWrites.Length do
                    fixGpr.[fp.GprWrites.[k]] <- fp.FixedLat
                    k <- k + 1
                k <- 0
                while k < fp.PredWrites.Length do
                    fixPred.[fp.PredWrites.[k]] <- fp.FixedLat
                    k <- k + 1

            // Default stall for `cur`: 1 cycle (or drain fixed pipe on last inst before target)
            let mutable stall = if cur.Ctrl.Stall < 1 then 1 else cur.Ctrl.Stall
            let nextIsTarget = (i + 1 < n) && (isTarget.[i + 1] <> 0uy)
            if nextIsTarget then
                let rem = maxAllFix ()
                if rem > stall then stall <- if rem > 15 then 15 else rem

            let yieldHint = (waitMask <> 0) || cur.Ctrl.Yield
            let batchCtrl =
                match arch with
                | Sm120 -> if not fp.IsVarLat && not ctrlOp && waitMask = 0 then 1 else 0
                | _ -> 0

            out.[i] <-
                { cur with
                    Ctrl =
                        { Stall = stall
                          Yield = yieldHint
                          WrBar = wrBar
                          RdBar = rdBar
                          WaitMask = waitMask
                          Reuse = cur.Ctrl.Reuse
                          BatchCtrl = batchCtrl } }

            // Advance cycles by `stall`
            advanceCycles stall

            // Unconditional Bra or Exit does not fall through to i+1
            let isUncondStop =
                (cur.Guard.Pred = Reg.PT && not cur.Guard.Inv) &&
                (match cur.Op with Bra _ | Exit -> true | _ -> false)
            if isUncondStop then
                clearBarMask 0x3F
                advanceCycles 16

            i <- i + 1

        out

// -----------------------------------------------------------------------------
// Independent CFG Dataflow Hazard & Reconvergence Verifier
// -----------------------------------------------------------------------------

/// Independently verify a scheduled (or raw decoded) SASS program for:
///  - Zero RAW fixed-latency hazards
///  - Zero RAW / WAW / WAR variable-latency barrier hazards (across branches & loop back-edges!)
///  - Zero illegal Stall=0 encodings
///  - Valid branch/BSSY targets and balanced BSSY/BSYNC reconvergence barriers
let verify (arch: SmArch) (insts: SassInst[]) : ScoreboardVerifyResult =
    let n = insts.Length
    if n = 0 then VerifiedOk (0, 0, 0)
    else
        let fps = Array.init n (fun i -> footprint arch insts.[i])

        // Per-instruction incoming abstract state (joined over all CFG predecessors)
        let inFixGpr = Array.init n (fun _ -> Array.zeroCreate<int> 255)
        let inFixPred = Array.init n (fun _ -> Array.zeroCreate<int> 7)
        let inWrGpr = Array.init n (fun _ -> Array.zeroCreate<int> 255)
        let inWrPred = Array.init n (fun _ -> Array.zeroCreate<int> 7)
        let inRdGpr = Array.init n (fun _ -> Array.zeroCreate<int> 255)
        let inBssyMask = Array.zeroCreate<int> n
        let reachable = Array.zeroCreate<byte> n
        let inQueue = Array.zeroCreate<byte> n

        let wl = Array.zeroCreate<int> (n * 8 + 16)
        let mutable wlHead = 0
        let mutable wlTail = 0
        let wlCap = wl.Length

        let enqueue (idx: int) =
            if idx >= 0 && idx < n && inQueue.[idx] = 0uy then
                inQueue.[idx] <- 1uy
                wl.[wlTail] <- idx
                wlTail <- (wlTail + 1) % wlCap

        reachable.[0] <- 1uy
        enqueue 0

        // Scratch arrays for transfer function
        let outFixGpr = Array.zeroCreate<int> 255
        let outFixPred = Array.zeroCreate<int> 7
        let outWrGpr = Array.zeroCreate<int> 255
        let outWrPred = Array.zeroCreate<int> 7
        let outRdGpr = Array.zeroCreate<int> 255

        let joinInto (tgt: int) (bssyMask: int) =
            if tgt >= 0 && tgt < n then
                let mutable changed = reachable.[tgt] = 0uy
                if changed then reachable.[tgt] <- 1uy
                let tgFG = inFixGpr.[tgt]
                let tgWG = inWrGpr.[tgt]
                let tgRG = inRdGpr.[tgt]
                let mutable r = 0
                while r < 255 do
                    if outFixGpr.[r] > tgFG.[r] then tgFG.[r] <- outFixGpr.[r]; changed <- true
                    let nw = tgWG.[r] ||| outWrGpr.[r]
                    if nw <> tgWG.[r] then tgWG.[r] <- nw; changed <- true
                    let nr = tgRG.[r] ||| outRdGpr.[r]
                    if nr <> tgRG.[r] then tgRG.[r] <- nr; changed <- true
                    r <- r + 1
                let tgFP = inFixPred.[tgt]
                let tgWP = inWrPred.[tgt]
                let mutable p = 0
                while p < 7 do
                    if outFixPred.[p] > tgFP.[p] then tgFP.[p] <- outFixPred.[p]; changed <- true
                    let nw = tgWP.[p] ||| outWrPred.[p]
                    if nw <> tgWP.[p] then tgWP.[p] <- nw; changed <- true
                    p <- p + 1
                let nb = inBssyMask.[tgt] ||| bssyMask
                if nb <> inBssyMask.[tgt] then inBssyMask.[tgt] <- nb; changed <- true
                if changed then enqueue tgt

        // 1. Fixed-point forward dataflow over CFG
        let mutable iterGuard = 0
        let maxIters = n * 64 + 256
        while wlHead <> wlTail && iterGuard < maxIters do
            let idx = wl.[wlHead]
            wlHead <- (wlHead + 1) % wlCap
            inQueue.[idx] <- 0uy
            iterGuard <- iterGuard + 1

            let inst = insts.[idx]
            let fp = fps.[idx]
            let waitInv = ~~~(inst.Ctrl.WaitMask &&& 0x3F)
            let stall = if inst.Ctrl.Stall < 1 then 1 else inst.Ctrl.Stall

            // Copy incoming & apply WaitMask
            let mutable r = 0
            while r < 255 do
                outFixGpr.[r] <- inFixGpr.[idx].[r]
                outWrGpr.[r] <- inWrGpr.[idx].[r] &&& waitInv
                outRdGpr.[r] <- inRdGpr.[idx].[r] &&& waitInv
                r <- r + 1
            let mutable p = 0
            while p < 7 do
                outFixPred.[p] <- inFixPred.[idx].[p]
                outWrPred.[p] <- inWrPred.[idx].[p] &&& waitInv
                p <- p + 1

            // Apply instruction outputs
            if inst.Ctrl.WrBar >= 0 && inst.Ctrl.WrBar < 6 then
                let bm = 1 <<< inst.Ctrl.WrBar
                let mutable k = 0
                while k < fp.GprWrites.Length do
                    outWrGpr.[fp.GprWrites.[k]] <- outWrGpr.[fp.GprWrites.[k]] ||| bm
                    k <- k + 1
                k <- 0
                while k < fp.PredWrites.Length do
                    outWrPred.[fp.PredWrites.[k]] <- outWrPred.[fp.PredWrites.[k]] ||| bm
                    k <- k + 1
            if inst.Ctrl.RdBar >= 0 && inst.Ctrl.RdBar < 6 then
                let bm = 1 <<< inst.Ctrl.RdBar
                let mutable k = 0
                while k < fp.GprReads.Length do
                    outRdGpr.[fp.GprReads.[k]] <- outRdGpr.[fp.GprReads.[k]] ||| bm
                    k <- k + 1
            if fp.FixedLat > 0 then
                let mutable k = 0
                while k < fp.GprWrites.Length do
                    outFixGpr.[fp.GprWrites.[k]] <- fp.FixedLat
                    k <- k + 1
                k <- 0
                while k < fp.PredWrites.Length do
                    outFixPred.[fp.PredWrites.[k]] <- fp.FixedLat
                    k <- k + 1

            // Advance by stall cycles
            r <- 0
            while r < 255 do
                let v = outFixGpr.[r] - stall
                outFixGpr.[r] <- if v > 0 then v else 0
                r <- r + 1
            p <- 0
            while p < 7 do
                let v = outFixPred.[p] - stall
                outFixPred.[p] <- if v > 0 then v else 0
                p <- p + 1

            // Update BSSY/BSYNC active barrier mask
            let mutable outBssy = inBssyMask.[idx]
            match inst.Op with
            | Bssy (b, _) -> outBssy <- outBssy ||| (1 <<< (b &&& 15))
            | Bsync b -> outBssy <- outBssy &&& ~~~(1 <<< (b &&& 15))
            | _ -> ()

            // Propagate along CFG successors
            let isUncond = inst.Guard.Pred = Reg.PT && not inst.Guard.Inv
            match inst.Op with
            | Bra rel ->
                let tgt = branchTargetIndex idx rel
                if tgt >= 0 && tgt < n then joinInto tgt outBssy
                if not isUncond && idx + 1 < n then joinInto (idx + 1) outBssy
            | Exit ->
                if not isUncond && idx + 1 < n then joinInto (idx + 1) outBssy
            | _ ->
                if idx + 1 < n then joinInto (idx + 1) outBssy

        // 2. Check every reachable instruction against its fixed-point incoming state
        let hazards = Array.zeroCreate<HazardReport> (n * 4 + 16)
        let mutable hCount = 0
        let addHazard idx kind regOrBar detail =
            if hCount < hazards.Length then
                hazards.[hCount] <- { InstIndex = idx; Kind = kind; RegOrBar = regOrBar; Detail = detail }
                hCount <- hCount + 1

        let mutable usedBarMask = 0
        let mutable totalStalls = 0
        let mutable checkedCount = 0

        let mutable i = 0
        while i < n do
            if reachable.[i] <> 0uy then
                checkedCount <- checkedCount + 1
                let inst = insts.[i]
                let fp = fps.[i]
                let wm = inst.Ctrl.WaitMask &&& 0x3F
                let waitInv = ~~~wm
                totalStalls <- totalStalls + inst.Ctrl.Stall
                if inst.Ctrl.WrBar >= 0 && inst.Ctrl.WrBar < 6 then
                    usedBarMask <- usedBarMask ||| (1 <<< inst.Ctrl.WrBar)
                if inst.Ctrl.RdBar >= 0 && inst.Ctrl.RdBar < 6 then
                    usedBarMask <- usedBarMask ||| (1 <<< inst.Ctrl.RdBar)

                if inst.Ctrl.Stall <= 0 then
                    addHazard i InvalidStallZero 0 0

                // Check branch / BSSY target validity
                match inst.Op with
                | Bra rel ->
                    let tgt = branchTargetIndex i rel
                    if rel % 16 <> 0 || tgt < 0 || tgt >= n then
                        addHazard i InvalidBranchTarget tgt rel
                | Bssy (b, rel) ->
                    let tgt = branchTargetIndex i rel
                    if rel % 16 <> 0 || tgt < 0 || tgt >= n then
                        addHazard i InvalidBranchTarget tgt rel
                    if (inBssyMask.[i] &&& (1 <<< (b &&& 15))) <> 0 then
                        addHazard i BssyBsyncMismatch b 1
                | Bsync b ->
                    if (inBssyMask.[i] &&& (1 <<< (b &&& 15))) = 0 then
                        addHazard i BssyBsyncMismatch b 2
                | Exit ->
                    if inst.Guard.Pred = Reg.PT && not inst.Guard.Inv && inBssyMask.[i] <> 0 then
                        addHazard i BssyBsyncMismatch inBssyMask.[i] 3
                | _ -> ()

                // Check GPR reads (fixed RAW + barrier RAW)
                let mutable k = 0
                while k < fp.GprReads.Length do
                    let r = fp.GprReads.[k]
                    let rem = inFixGpr.[i].[r]
                    if rem > 0 then addHazard i RawFixedGpr r rem
                    let pendingWr = inWrGpr.[i].[r] &&& waitInv
                    if pendingWr <> 0 then addHazard i RawBarrierGpr r pendingWr
                    k <- k + 1

                // Check Pred reads (fixed RAW + barrier RAW)
                k <- 0
                while k < fp.PredReads.Length do
                    let p = fp.PredReads.[k]
                    let rem = inFixPred.[i].[p]
                    if rem > 0 then addHazard i RawFixedPred p rem
                    let pendingWr = inWrPred.[i].[p] &&& waitInv
                    if pendingWr <> 0 then addHazard i RawBarrierPred p pendingWr
                    k <- k + 1

                // Check GPR writes (barrier WAW + barrier WAR)
                k <- 0
                while k < fp.GprWrites.Length do
                    let r = fp.GprWrites.[k]
                    let pendingWr = inWrGpr.[i].[r] &&& waitInv
                    if pendingWr <> 0 then addHazard i WawBarrierGpr r pendingWr
                    let pendingRd = inRdGpr.[i].[r] &&& waitInv
                    if pendingRd <> 0 then addHazard i WarBarrierGpr r pendingRd
                    k <- k + 1

                // Check Pred writes (barrier WAW)
                k <- 0
                while k < fp.PredWrites.Length do
                    let p = fp.PredWrites.[k]
                    let pendingWr = inWrPred.[i].[p] &&& waitInv
                    if pendingWr <> 0 then addHazard i WawBarrierPred p pendingWr
                    k <- k + 1

            i <- i + 1

        if hCount = 0 then
            let mutable pop = 0
            let mutable b = 0
            while b < 6 do
                if (usedBarMask &&& (1 <<< b)) <> 0 then pop <- pop + 1
                b <- b + 1
            VerifiedOk (checkedCount, pop, totalStalls)
        else
            let out = Array.zeroCreate<HazardReport> hCount
            let mutable j = 0
            while j < hCount do
                out.[j] <- hazards.[j]
                j <- j + 1
            HazardFound out
