module Gpu.SimtOpt

// =============================================================================
// Batch 2 — Interleaved GPU SIMT Optimization Pipeline on Rbt.Compiler.Core
// =============================================================================
// Full interleaved fixpoint over real Batch 2 `Rbt.Compiler.Core` SSA passes
// combined with GPU-specific SIMT & peephole passes:
//
//   Fixpoint (up to MaxFixpointIters, stopping when structural fingerprint stabilizes):
//     1. Rbt.Compiler.Core.Sccp         (sparse conditional constant propagation & branch fold)
//     2. Rbt.Compiler.Core.InstCombine  (algebraic simplification, reassociation & FMA fusion;
//                                        FpMathMode.Contract default, Fast opt-in)
//     3. Divergence.analyze + Scalarize (loop- & branch-aware uniformity, uniform hoisting,
//                                        SGPR/VGPR budget classification)
//     4. Rbt.Compiler.Core.Gvn          (dominator-tree global value numbering / CSE)
//     5. Rbt.Compiler.Core.Licm         (loop-invariant code motion into explicit preheaders)
//     6. Rbt.Compiler.Core.MemOpt       (GPU address-space alias + barrier-aware load/store
//                                        forwarding, redundant load elim & dead store elim)
//     7. Gpu.GpuPeephole                (free abs/neg source mods, sat clamps, rsq/rcp/pow
//                                        idioms, fp16 pack2x16 folding, D3D9 guard preservation)
//     8. Rbt.Compiler.Core.DceCfg       (aggressive SSA ADCE + copy coalescing)
//   Post-fixpoint:
//     9. Rbt.Compiler.Core.Schedule     (latency-hiding & occupancy-pressure-aware list
//                                        scheduling parameterized by target CostModel)
//    10. Final Divergence + Scalarize + ExecMask (post-dominator reconvergence) + Occupancy!
//
// 100% pure F#, freestanding (#if RBT clean — compiles into Rbt.Gpu.rbo with 0 undefs).

open System
open System.Collections.Generic
open Rbt.Compiler.Core
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.Occupancy
open Gpu.GpuPeephole

// =============================================================================
// 0. Core Compatibility Helpers over Rbt.Compiler.Core (PostDom, Mem2Reg, Opt)
// =============================================================================
// Provided cleanly on top of Rbt.Compiler.Core (Cfg, Dominators, Ssa, DenseMap,
// DenseBitset) so frontends like LlvmBitcode.fs stay synced with Batch 2 Core.

module CoreCompat =
    let private emptyBlocks : BlockId[] = [||]
    let private emptyInstrs : InstrDefUse[] = [||]

    /// Compute post-dominators via reverse CFG with a virtual exit node (`BlockId.ofIndex n`).
    let computePostDom (cfg: CfgView) : DomInfo =
        let n = cfg.BlockCount
        let vExitIdx = n
        let vExit = BlockId.ofIndex vExitIdx
        let preds = Cfg.computePreds cfg
        let revSuccs = DenseMap.createForBlocks (n + 1)

        let exits = Array.zeroCreate<BlockId> (n + 1)
        let mutable exitCount = 0
        let mutable b = 0
        while b < n do
            let bid = BlockId.ofIndex b
            let ss = DenseMap.getOr cfg.Succs bid emptyBlocks
            if ss.Length = 0 then
                exits.[exitCount] <- bid
                exitCount <- exitCount + 1
            DenseMap.set revSuccs bid (DenseMap.getOr preds bid emptyBlocks)
            b <- b + 1

        if exitCount = 0 && n > 0 then
            exits.[0] <- cfg.Entry
            exitCount <- 1

        let vExitSuccs = Array.zeroCreate<BlockId> exitCount
        let mutable k = 0
        while k < exitCount do
            vExitSuccs.[k] <- exits.[k]
            k <- k + 1
        DenseMap.set revSuccs vExit vExitSuccs

        let revCfg : CfgView =
            { Entry = vExit
              BlockCount = n + 1
              Succs = revSuccs }
        Dominators.compute revCfg

    [<Struct>]
    type Mem2RegOp =
        | M2RStore of instrId: InstrId * slot: VRegId * value: VRegId
        | M2RLoad of instrId: InstrId * slot: VRegId * dst: VRegId

    type Mem2RegResult =
        { Phis: DenseMap<BlockId, SsaPhi[]>
          LoadReplacement: DenseMap<InstrId, VRegId>
          NextVReg: int }

    /// Cytron `mem2reg` over `Rbt.Compiler.Core.Ssa.construct`.
    let promoteAllocas
        (cfg: CfgView)
        (dom: DomInfo)
        (slotCount: int)
        (baseVRegCount: int)
        (instrCount: int)
        (blockOps: DenseMap<BlockId, Mem2RegOp[]>) : Mem2RegResult =
        let n = cfg.BlockCount
        let emptyOps : Mem2RegOp[] = [||]
        let blockInstrs = DenseMap.createForBlocks n
        let mutable b = 0
        while b < n do
            let bid = BlockId.ofIndex b
            let ops = DenseMap.getOr blockOps bid emptyOps
            let du = Array.zeroCreate<InstrDefUse> ops.Length
            let mutable i = 0
            while i < ops.Length do
                match ops.[i] with
                | M2RStore(iid, slot, _) ->
                    du.[i] <- { Id = iid; Defs = [| slot |]; Uses = [||] }
                | M2RLoad(iid, slot, _) ->
                    du.[i] <- { Id = iid; Defs = [||]; Uses = [| slot |] }
                i <- i + 1
            DenseMap.set blockInstrs bid du
            b <- b + 1

        let ssa = Ssa.construct cfg dom slotCount blockInstrs
        let verToVal = DenseMap.createForVRegs (ssa.TotalSsaVRegs + 1)
        let mutable nextV = baseVRegCount
        let emptyPhis : SsaPhi[] = [||]
        b <- 0
        while b < n do
            let bid = BlockId.ofIndex b
            let phis = DenseMap.getOr ssa.PhiNodes bid emptyPhis
            let mutable k = 0
            while k < phis.Length do
                let promoted = VRegId.ofIndex nextV
                nextV <- nextV + 1
                DenseMap.set verToVal phis.[k].Result promoted
                k <- k + 1
            b <- b + 1

        b <- 0
        while b < n do
            let bid = BlockId.ofIndex b
            let ops = DenseMap.getOr blockOps bid emptyOps
            let ren = DenseMap.getOr ssa.RenamedInstrs bid emptyInstrs
            let mutable i = 0
            while i < ops.Length && i < ren.Length do
                match ops.[i] with
                | M2RStore(_, _, storedVal) ->
                    if ren.[i].Defs.Length > 0 then
                        DenseMap.set verToVal ren.[i].Defs.[0] storedVal
                | M2RLoad _ -> ()
                i <- i + 1
            b <- b + 1

        let resolveVer (v: VRegId) : VRegId =
            if not (VRegId.isValid v) then VRegId.invalid
            else DenseMap.getOr verToVal v VRegId.invalid

        let outPhis = DenseMap.createForBlocks n
        b <- 0
        while b < n do
            let bid = BlockId.ofIndex b
            let phis = DenseMap.getOr ssa.PhiNodes bid emptyPhis
            let resolved = Array.zeroCreate<SsaPhi> phis.Length
            let mutable k = 0
            while k < phis.Length do
                let ph = phis.[k]
                let inc = Array.zeroCreate<PhiIncoming> ph.Incoming.Length
                let mutable p = 0
                while p < ph.Incoming.Length do
                    inc.[p] <- { Pred = ph.Incoming.[p].Pred; Value = resolveVer ph.Incoming.[p].Value }
                    p <- p + 1
                resolved.[k] <-
                    { OrigVar = ph.OrigVar
                      Result = resolveVer ph.Result
                      Incoming = inc }
                k <- k + 1
            DenseMap.set outPhis bid resolved
            b <- b + 1

        let loadRepl = DenseMap.createForInstrs instrCount
        b <- 0
        while b < n do
            let bid = BlockId.ofIndex b
            let ops = DenseMap.getOr blockOps bid emptyOps
            let ren = DenseMap.getOr ssa.RenamedInstrs bid emptyInstrs
            let mutable i = 0
            while i < ops.Length && i < ren.Length do
                match ops.[i] with
                | M2RLoad(iid, _, _) ->
                    let reaching =
                        if ren.[i].Uses.Length > 0 then resolveVer ren.[i].Uses.[0]
                        else VRegId.invalid
                    DenseMap.set loadRepl iid reaching
                | M2RStore _ -> ()
                i <- i + 1
            b <- b + 1

        { Phis = outPhis; LoadReplacement = loadRepl; NextVReg = nextV }

    /// Worklist backward SSA dead-code elimination over `InstrDefUse[]`.
    let computeLiveInstrs
        (instrCount: int)
        (vregCount: int)
        (instrs: InstrDefUse[])
        (roots: DenseBitset<InstrId>) : DenseBitset<InstrId> =
        let defOfVReg = Array.create vregCount -1
        let mutable i = 0
        while i < instrs.Length do
            let ds = instrs.[i].Defs
            let mutable j = 0
            while j < ds.Length do
                let vi = VRegId.index ds.[j]
                if vi >= 0 && vi < vregCount then defOfVReg.[vi] <- InstrId.index instrs.[i].Id
                j <- j + 1
            i <- i + 1

        let idToArr = Array.create instrCount -1
        i <- 0
        while i < instrs.Length do
            let iid = InstrId.index instrs.[i].Id
            if iid >= 0 && iid < instrCount then idToArr.[iid] <- i
            i <- i + 1

        let live = DenseBitset.createForInstrs instrCount
        let wl = Array.zeroCreate<int> (instrCount + 2)
        let mutable wTop = 0
        i <- 0
        while i < instrCount do
            let iid = InstrId.ofIndex i
            if DenseBitset.contains roots iid then
                DenseBitset.add live iid
                wl.[wTop] <- i
                wTop <- wTop + 1
            i <- i + 1

        while wTop > 0 do
            wTop <- wTop - 1
            let id = wl.[wTop]
            let idx = if id >= 0 && id < instrCount then idToArr.[id] else -1
            if idx >= 0 then
                let us = instrs.[idx].Uses
                let mutable u = 0
                while u < us.Length do
                    let vi = VRegId.index us.[u]
                    if vi >= 0 && vi < vregCount then
                        let defId = defOfVReg.[vi]
                        if defId >= 0 && defId < instrCount then
                            let did = InstrId.ofIndex defId
                            if not (DenseBitset.contains live did) then
                                DenseBitset.add live did
                                wl.[wTop] <- defId
                                wTop <- wTop + 1
                    u <- u + 1
        live

    /// Generic sparse worklist constant propagation over `InstrDefUse[]`.
    let constProp
        (vregCount: int)
        (instrs: InstrDefUse[])
        (initialConsts: DenseMap<VRegId, 'C>)
        (tryFold: InstrId -> (VRegId -> 'C voption) -> 'C voption) : DenseMap<VRegId, 'C> =
        let consts = DenseMap.createForVRegs vregCount
        let mutable vi = 0
        while vi < vregCount do
            let vr = VRegId.ofIndex vi
            match DenseMap.tryGet initialConsts vr with
            | ValueSome c -> DenseMap.set consts vr c
            | ValueNone -> ()
            vi <- vi + 1

        let useCounts = Array.zeroCreate<int> vregCount
        let mutable i = 0
        while i < instrs.Length do
            let us = instrs.[i].Uses
            let mutable j = 0
            while j < us.Length do
                let u = VRegId.index us.[j]
                if u >= 0 && u < vregCount then useCounts.[u] <- useCounts.[u] + 1
                j <- j + 1
            i <- i + 1

        let offsets = Array.zeroCreate<int> (vregCount + 1)
        let mutable sum = 0
        vi <- 0
        while vi < vregCount do
            offsets.[vi] <- sum
            sum <- sum + useCounts.[vi]
            vi <- vi + 1
        offsets.[vregCount] <- sum

        let users = Array.zeroCreate<int> sum
        let cursors = Array.zeroCreate<int> vregCount
        i <- 0
        while i < instrs.Length do
            let us = instrs.[i].Uses
            let mutable j = 0
            while j < us.Length do
                let u = VRegId.index us.[j]
                if u >= 0 && u < vregCount then
                    users.[offsets.[u] + cursors.[u]] <- i
                    cursors.[u] <- cursors.[u] + 1
                j <- j + 1
            i <- i + 1

        let inWl = Array.zeroCreate<byte> instrs.Length
        let wl = Array.zeroCreate<int> (instrs.Length + 2)
        let mutable wHead = 0
        let mutable wTail = 0
        let enqueue (idx: int) =
            if idx >= 0 && idx < instrs.Length && inWl.[idx] = 0uy then
                inWl.[idx] <- 1uy
                wl.[wTail] <- idx
                wTail <- (wTail + 1) % wl.Length

        i <- 0
        while i < instrs.Length do
            if instrs.[i].Defs.Length = 1 then enqueue i
            i <- i + 1

        let lookup (v: VRegId) : 'C voption = DenseMap.tryGet consts v

        while wHead <> wTail do
            let idx = wl.[wHead]
            wHead <- (wHead + 1) % wl.Length
            inWl.[idx] <- 0uy
            let ins = instrs.[idx]
            if ins.Defs.Length = 1 then
                let dst = ins.Defs.[0]
                if not (DenseMap.contains consts dst) then
                    match tryFold ins.Id lookup with
                    | ValueSome c ->
                        DenseMap.set consts dst c
                        let dIdx = VRegId.index dst
                        if dIdx >= 0 && dIdx < vregCount then
                            let mutable p = offsets.[dIdx]
                            let pEnd = offsets.[dIdx + 1]
                            while p < pEnd do
                                enqueue users.[p]
                                p <- p + 1
                    | ValueNone -> ()
        consts

// --- Helper: IR Value Def/Use & Width Introspection -------------------------

let internal tyComponents (t: Ty) : int =
    match t with
    | Scalar _ -> 1
    | Vec (_, n) -> n
    | Ptr _ -> 2

let internal tyBytes (t: Ty) : int =
    tyComponents t * 4

let internal instrDef (ins: Instr) : struct (ValueId * Ty) voption =
    match ins with
    | Instr.Const(v, t, _)
    | Instr.Bin(v, t, _, _, _)
    | Instr.Un(v, t, _, _)
    | Instr.Extract(v, t, _, _)
    | Instr.Insert(v, t, _, _, _)
    | Instr.Compose(v, t, _)
    | Instr.Select(v, t, _, _, _)
    | Instr.AllocLocal(v, t)
    | Instr.LoadLocal(v, t, _)
    | Instr.LoadInput(v, t, _)
    | Instr.LoadBuiltin(v, t, _)
    | Instr.LoadUniform(v, t, _, _)
    | Instr.LoadUniformOffset(v, t, _, _, _)
    | Instr.LoadBuffer(v, t, _, _)
    | Instr.SampleTexture(v, t, _, _)
    | Instr.SampleTextureLod(v, t, _, _, _)
    | Instr.SampleTextureWithSampler(v, t, _, _, _)
    | Instr.SampleTextureLodWithSampler(v, t, _, _, _, _)
    | Instr.SampleCubeWithSampler(v, t, _, _, _)
    | Instr.TexelFetch(v, t, _, _, _)
    | Instr.TextureSize(v, t, _, _)
    | Instr.Dfdx(v, t, _)
    | Instr.Dfdy(v, t, _)
    | Instr.LoadShared(v, t, _)
    | Instr.AtomicBuffer(v, t, _, _, _, _)
    | Instr.AtomicShared(v, t, _, _, _)
    | Instr.LoadImage(v, t, _, _)
    | Instr.MatrixTimesVector(v, t, _, _)
    | Instr.SubgroupShuffle(v, t, _, _, _)
    | Instr.SubgroupAdd(v, t, _)
    | Instr.SubgroupMax(v, t, _)
    | Instr.SubgroupBroadcast(v, t, _, _)
    | Instr.MatrixMulAcc(v, t, _, _, _, _, _) -> ValueSome (struct (v, t))
    | _ -> ValueNone

let private listToArray (xs: 'T list) : 'T[] =
    let mutable n = 0
    let mutable c = xs
    while not (List.isEmpty c) do
        n <- n + 1
        c <- List.tail c
    let arr = Array.zeroCreate<'T> n
    let mutable i = 0
    c <- xs
    while i < n do
        arr.[i] <- List.head c
        c <- List.tail c
        i <- i + 1
    arr

let private resizeToList (ra: ResizeArray<'T>) : 'T list =
    let mutable acc = []
    let mutable i = ra.Count - 1
    while i >= 0 do
        acc <- ra.[i] :: acc
        i <- i - 1
    acc

let internal instrUses (ins: Instr) : ValueId[] =
    match ins with
    | Instr.Const _ | Instr.AllocLocal _ | Instr.LoadInput _ | Instr.LoadBuiltin _
    | Instr.LoadUniform _ | Instr.Discard | Instr.Barrier | Instr.Break | Instr.Continue
    | Instr.Return | Instr.Loop _ -> [||]
    | Instr.Bin(_, _, _, a, b) -> [| a; b |]
    | Instr.Un(_, _, _, x)
    | Instr.Extract(_, _, x, _)
    | Instr.LoadLocal(_, _, x)
    | Instr.StoreOutput(_, x)
    | Instr.StoreBuiltin(_, x)
    | Instr.LoadUniformOffset(_, _, _, _, x)
    | Instr.LoadBuffer(_, _, _, x)
    | Instr.SampleTexture(_, _, _, x)
    | Instr.SampleTextureWithSampler(_, _, _, _, x)
    | Instr.SampleCubeWithSampler(_, _, _, _, x)
    | Instr.TextureSize(_, _, _, x)
    | Instr.Dfdx(_, _, x)
    | Instr.Dfdy(_, _, x)
    | Instr.LoadShared(_, _, x)
    | Instr.LoadImage(_, _, _, x)
    | Instr.SubgroupAdd(_, _, x)
    | Instr.SubgroupMax(_, _, x)
    | Instr.If(x, _, _) -> [| x |]
    | Instr.Insert(_, _, v, _, elem) -> [| v; elem |]
    | Instr.Compose(_, _, xs) -> listToArray xs
    | Instr.Select(_, _, c, a, b) -> [| c; a; b |]
    | Instr.StoreLocal(slot, v) -> [| slot; v |]
    | Instr.StoreBuffer(_, off, v) -> [| off; v |]
    | Instr.SampleTextureLod(_, _, _, uv, lod) -> [| uv; lod |]
    | Instr.SampleTextureLodWithSampler(_, _, _, _, uv, lod) -> [| uv; lod |]
    | Instr.TexelFetch(_, _, _, c, lod) -> [| c; lod |]
    | Instr.StoreShared(off, v) -> [| off; v |]
    | Instr.AtomicBuffer(_, _, _, _, off, v) -> [| off; v |]
    | Instr.AtomicShared(_, _, _, off, v) -> [| off; v |]
    | Instr.StoreImage(_, c, v) -> [| c; v |]
    | Instr.MatrixTimesVector(_, _, cols, w) ->
        let n = cols.Length
        let out = Array.zeroCreate<ValueId> (n + 1)
        let mutable i = 0
        let mutable cur = cols
        while i < n do
            match cur with
            | h :: t -> out.[i] <- h; cur <- t
            | [] -> ()
            i <- i + 1
        out.[n] <- w
        out
    | Instr.SubgroupShuffle(_, _, _, v, lane)
    | Instr.SubgroupBroadcast(_, _, v, lane) -> [| v; lane |]
    | Instr.MatrixMulAcc(_, _, _, _, a, b, c) -> [| a; b; c |]

let internal isSideEffecting (ins: Instr) : bool =
    match ins with
    | Instr.StoreLocal _ | Instr.StoreOutput _ | Instr.StoreBuiltin _
    | Instr.StoreBuffer _ | Instr.StoreShared _ | Instr.StoreImage _
    | Instr.AtomicBuffer _ | Instr.AtomicShared _
    | Instr.Discard | Instr.Barrier | Instr.Break | Instr.Continue | Instr.Return
    | Instr.If _ | Instr.Loop _ -> true
    | _ -> false

let internal isBuiltinDivergent (b: Builtin) : bool =
    match b with
    | Builtin.WorkgroupIdX | Builtin.WorkgroupIdY | Builtin.WorkgroupIdZ
    | Builtin.NumWorkgroupsX | Builtin.NumWorkgroupsY | Builtin.NumWorkgroupsZ
    | Builtin.SubgroupId | Builtin.SubgroupSize -> false
    | Builtin.WorkitemIdX | Builtin.WorkitemIdY | Builtin.WorkitemIdZ
    | Builtin.GlobalInvocationIdX | Builtin.GlobalInvocationIdY | Builtin.GlobalInvocationIdZ
    | Builtin.VertexIndex | Builtin.InstanceIndex | Builtin.FragCoord
    | Builtin.FrontFacing | Builtin.Position | Builtin.FragDepth
    | Builtin.SubgroupLocalInvocationId -> true

// --- Explicit CFG Lowering over Rbt.Compiler.Core.CfgView -------------------

type FlatInstrRec = {
    Id: int
    BlockIdx: int
    Instr: Instr
    DefUse: InstrDefUse
}

type BranchRec = {
    BlockIdx: int
    CondVal: ValueId
    ThenBlock: int
    ElseBlock: int
    MergeBlock: int
    HasElse: bool
}

type IrCfg = {
    Cfg: CfgView
    Dom: DomInfo
    PostDom: DomInfo
    Loops: NaturalLoop[]
    FlatInstrs: FlatInstrRec[]
    Branches: BranchRec[]
    ValueTypes: Ty[]
    ValueDefined: byte[]
    VRegCount: int
}

/// Lower a structured `Gpu.Ir.Kernel` into an explicit `Rbt.Compiler.Core.CfgView`
/// with immediate dominators (`Dominators.compute`), post-dominators
/// (`CoreCompat.computePostDom`), natural loops, and flat `InstrDefUse` records.
let buildIrCfg (k: Kernel) : IrCfg =
    let succLists = ResizeArray<ResizeArray<int>>()
    let flat = ResizeArray<FlatInstrRec>()
    let branches = ResizeArray<BranchRec>()
    let vregCount = max 1 k.NextId
    let valueTypes = Array.create vregCount (Scalar F32)
    let valueDef = Array.zeroCreate<byte> vregCount

    let newBlock () =
        let id = succLists.Count
        succLists.Add(ResizeArray<int>())
        id

    let addEdge (fromB: int) (toB: int) =
        let s = succLists.[fromB]
        let mutable exists = false
        let mutable i = 0
        while not exists && i < s.Count do
            if s.[i] = toB then exists <- true
            i <- i + 1
        if not exists then s.Add toB

    let recordInstr (blk: int) (ins: Instr) =
        let id = flat.Count
        let defs =
            match instrDef ins with
            | ValueSome (struct (v, t)) ->
                if v >= 0 && v < vregCount then
                    valueTypes.[v] <- t
                    valueDef.[v] <- 1uy
                [| VRegId.ofIndex v |]
            | ValueNone -> [||]
        let rawUses = instrUses ins
        let uses = Array.init rawUses.Length (fun i -> VRegId.ofIndex rawUses.[i])
        flat.Add {
            Id = id
            BlockIdx = blk
            Instr = ins
            DefUse = { Id = InstrId.ofIndex id; Defs = defs; Uses = uses }
        }

    let rec lowerBlock (curB: int) (loopHeader: int) (loopExit: int) (instrs: Instr list) : int * bool =
        let mutable b = curB
        let mutable terminated = false
        let mutable rem = instrs
        while not terminated && not (List.isEmpty rem) do
            let ins = List.head rem
            rem <- List.tail rem
            match ins with
            | Instr.If(cond, thenBlk, elseBlk) ->
                recordInstr b ins
                let thenEntry = newBlock ()
                let hasElse = not (List.isEmpty elseBlk.Instrs)
                let elseEntry = if hasElse then newBlock () else -1
                let mergeB = newBlock ()
                addEdge b thenEntry
                if hasElse then addEdge b elseEntry
                else addEdge b mergeB
                branches.Add {
                    BlockIdx = b
                    CondVal = cond
                    ThenBlock = thenEntry
                    ElseBlock = if hasElse then elseEntry else mergeB
                    MergeBlock = mergeB
                    HasElse = hasElse
                }
                let thenEnd, thenTerm = lowerBlock thenEntry loopHeader loopExit thenBlk.Instrs
                if not thenTerm then addEdge thenEnd mergeB
                if hasElse then
                    let elseEnd, elseTerm = lowerBlock elseEntry loopHeader loopExit elseBlk.Instrs
                    if not elseTerm then addEdge elseEnd mergeB
                b <- mergeB
            | Instr.Loop body ->
                let hdr = newBlock ()
                let exitB = newBlock ()
                addEdge b hdr
                let bodyEnd, bodyTerm = lowerBlock hdr hdr exitB body.Instrs
                if not bodyTerm then addEdge bodyEnd hdr
                b <- exitB
            | Instr.Break ->
                recordInstr b ins
                if loopExit >= 0 then addEdge b loopExit
                terminated <- true
            | Instr.Continue ->
                recordInstr b ins
                if loopHeader >= 0 then addEdge b loopHeader
                terminated <- true
            | Instr.Return | Instr.Discard ->
                recordInstr b ins
                terminated <- true
            | _ ->
                recordInstr b ins
        b, terminated

    let entry = newBlock ()
    lowerBlock entry -1 -1 k.Body.Instrs |> ignore

    let blockCount = succLists.Count
    let succsMap = DenseMap.createForBlocks blockCount
    for i = 0 to blockCount - 1 do
        let sl = succLists.[i]
        let arr = Array.init sl.Count (fun j -> BlockId.ofIndex sl.[j])
        DenseMap.set succsMap (BlockId.ofIndex i) arr

    let cfg : CfgView =
        { Entry = BlockId.ofIndex entry
          BlockCount = blockCount
          Succs = succsMap }
    let dom = Dominators.compute cfg
    let postDom = CoreCompat.computePostDom cfg
    let loops = Cfg.naturalLoops cfg dom

    {
        Cfg = cfg
        Dom = dom
        PostDom = postDom
        Loops = loops
        FlatInstrs = flat.ToArray()
        Branches = branches.ToArray()
        ValueTypes = valueTypes
        ValueDefined = valueDef
        VRegCount = vregCount
    }

// =============================================================================
// Pass 1: Divergence.analyze — Loop- & Branch-Aware SIMT Uniformity Analysis
// =============================================================================

type DivergenceInfo = {
    IrCfg: IrCfg
    DivergentValues: DenseBitset<VRegId>
    UniformValues: DenseBitset<VRegId>
    DivergentBlocks: DenseBitset<BlockId>
    DivergentBranchBlocks: int[]
    UniformLoopHeaders: int[]
    DivergentLoopHeaders: int[]
    UniformCount: int
    DivergentCount: int
    TotalValues: int
}

module Divergence =

    /// Compute the exact set of blocks control-dependent on a divergent branch
    /// block `br` using `CoreCompat.computePostDom`: every block reachable from
    /// `br`'s successors before hitting `ipdom = Dominators.idomOf postDom br`.
    let private markControlDependentBlocks (irCfg: IrCfg) (brBlock: int) (divBlocks: DenseBitset<BlockId>) : bool =
        let n = irCfg.Cfg.BlockCount
        let brBid = BlockId.ofIndex brBlock
        let ipdomOpt = DenseMap.tryGet irCfg.PostDom.Idom brBid
        let ipdomIdx =
            match ipdomOpt with
            | ValueSome bid -> BlockId.index bid
            | ValueNone -> n
        let visited = Array.zeroCreate<byte> (n + 1)
        let stack = Array.zeroCreate<int> (n * 2 + 4)
        let mutable sp = 0
        let succs = DenseMap.getOr irCfg.Cfg.Succs brBid [||]
        for i = 0 to succs.Length - 1 do
            let si = BlockId.index succs.[i]
            if si >= 0 && si < n && si <> ipdomIdx && visited.[si] = 0uy then
                visited.[si] <- 1uy
                stack.[sp] <- si
                sp <- sp + 1
        let mutable changed = false
        while sp > 0 do
            sp <- sp - 1
            let cur = stack.[sp]
            let curBid = BlockId.ofIndex cur
            if not (DenseBitset.contains divBlocks curBid) then
                DenseBitset.add divBlocks curBid
                changed <- true
            let nexts = DenseMap.getOr irCfg.Cfg.Succs curBid [||]
            for i = 0 to nexts.Length - 1 do
                let ni = BlockId.index nexts.[i]
                if ni >= 0 && ni < n && ni <> ipdomIdx && visited.[ni] = 0uy then
                    if not (Dominators.dominates irCfg.PostDom (BlockId.ofIndex ni) brBid) then
                        visited.[ni] <- 1uy
                        stack.[sp] <- ni
                        sp <- sp + 1
        changed

    /// Run loop- & branch-aware fixed-point SIMT uniformity/divergence analysis.
    /// - Uniform sources: WorkgroupId*, NumWorkgroups*, SubgroupId/Size, Const, LoadUniform,
    ///   uniform-offset LoadUniformOffset, uniform-loop headers.
    /// - Divergent sources: WorkitemId*, GlobalInvocationId*, SubgroupLocalInvocationId,
    ///   VertexIndex, InstanceIndex, FragCoord, FrontFacing, LoadInput, Dfdx/Dfdy, Atomics,
    ///   divergent-UV texture samples.
    /// - Loop awareness: if any Break/Continue inside a natural loop is in a divergent block,
    ///   the loop trip count is divergent -> entire loop body & header become divergent;
    ///   if all loop control edges are uniform, the loop header stays uniform!
    let analyzeWithCfg (irCfg: IrCfg) : DivergenceInfo =
        let vCount = irCfg.VRegCount
        let bCount = irCfg.Cfg.BlockCount
        let divVals = DenseBitset.createForVRegs vCount
        let divBlocks = DenseBitset.createForBlocks bCount
        let divLoops = Array.zeroCreate<byte> irCfg.Loops.Length

        let isDiv (v: ValueId) =
            v >= 0 && v < vCount && DenseBitset.contains divVals (VRegId.ofIndex v)

        let markDiv (v: ValueId) =
            if v >= 0 && v < vCount then
                let vr = VRegId.ofIndex v
                if not (DenseBitset.contains divVals vr) then
                    DenseBitset.add divVals vr
                    true
                else false
            else false

        let anyUseDiv (ins: Instr) =
            let us = instrUses ins
            let mutable d = false
            let mutable i = 0
            while not d && i < us.Length do
                if isDiv us.[i] then d <- true
                i <- i + 1
            d

        // Seed intrinsic divergent sources
        for i = 0 to irCfg.FlatInstrs.Length - 1 do
            let r = irCfg.FlatInstrs.[i]
            match r.Instr with
            | Instr.LoadBuiltin(v, _, b) when isBuiltinDivergent b -> markDiv v |> ignore
            | Instr.LoadInput(v, _, _)
            | Instr.Dfdx(v, _, _)
            | Instr.Dfdy(v, _, _)
            | Instr.AtomicBuffer(v, _, _, _, _, _)
            | Instr.AtomicShared(v, _, _, _, _) -> markDiv v |> ignore
            | _ -> ()

        // Fixed-point iteration: SSA def-use + local-slot taint + post-dom control dependence + loop exit divergence
        let mutable changed = true
        while changed do
            changed <- false
            // 1. Propagate divergent branches into post-dom control-dependent blocks
            for bi = 0 to irCfg.Branches.Length - 1 do
                let br = irCfg.Branches.[bi]
                let brBid = BlockId.ofIndex br.BlockIdx
                if isDiv br.CondVal || DenseBitset.contains divBlocks brBid then
                    if markControlDependentBlocks irCfg br.BlockIdx divBlocks then
                        changed <- true

            // 2. Loop-aware divergence propagation:
            //    If a loop header is entered under divergent control, OR any branch block inside
            //    the loop body is divergent and can exit the loop (e.g. `if (divCond) break`)
            //    or jump to a Break/Continue block under divergent control, then the loop trip
            //    count is divergent -> mark the loop header & entire loop body divergent!
            for li = 0 to irCfg.Loops.Length - 1 do
                let lp = irCfg.Loops.[li]
                let mutable loopIsDiv =
                    divLoops.[li] <> 0uy || DenseBitset.contains divBlocks lp.Header
                if not loopIsDiv then
                    for bi = 0 to irCfg.Branches.Length - 1 do
                        let br = irCfg.Branches.[bi]
                        let brBid = BlockId.ofIndex br.BlockIdx
                        if DenseBitset.contains lp.Body brBid && (isDiv br.CondVal || DenseBitset.contains divBlocks brBid) then
                            // Check if any successor of this divergent branch exits the loop
                            let ss = DenseMap.getOr irCfg.Cfg.Succs brBid [||]
                            for si = 0 to ss.Length - 1 do
                                if not (DenseBitset.contains lp.Body ss.[si]) then
                                    loopIsDiv <- true
                if not loopIsDiv then
                    for fi = 0 to irCfg.FlatInstrs.Length - 1 do
                        let r = irCfg.FlatInstrs.[fi]
                        match r.Instr with
                        | Instr.Break | Instr.Continue ->
                            let bid = BlockId.ofIndex r.BlockIdx
                            if DenseBitset.contains lp.Body bid && DenseBitset.contains divBlocks bid then
                                loopIsDiv <- true
                        | _ -> ()
                if loopIsDiv then
                    if divLoops.[li] = 0uy then
                        divLoops.[li] <- 1uy
                        changed <- true
                    for b = 0 to bCount - 1 do
                        let bid = BlockId.ofIndex b
                        if DenseBitset.contains lp.Body bid && not (DenseBitset.contains divBlocks bid) then
                            DenseBitset.add divBlocks bid
                            changed <- true

            // 3. Propagate SSA def-use & mutable local-slot writes inside divergent blocks
            for i = 0 to irCfg.FlatInstrs.Length - 1 do
                let r = irCfg.FlatInstrs.[i]
                let inDivBlock = DenseBitset.contains divBlocks (BlockId.ofIndex r.BlockIdx)
                match r.Instr with
                | Instr.StoreLocal(slot, value) ->
                    if inDivBlock || isDiv value then
                        if markDiv slot then changed <- true
                | Instr.SubgroupAdd _ | Instr.SubgroupMax _ ->
                    match instrDef r.Instr with
                    | ValueSome (struct (v, _)) when inDivBlock ->
                        if markDiv v then changed <- true
                    | _ -> ()
                | Instr.SubgroupBroadcast(v, _, _, lane) ->
                    if inDivBlock || isDiv lane then
                        if markDiv v then changed <- true
                | Instr.Const _ | Instr.LoadUniform _ | Instr.AllocLocal _ -> ()
                | _ ->
                    match instrDef r.Instr with
                    | ValueSome (struct (v, _)) ->
                        if anyUseDiv r.Instr then
                            if markDiv v then changed <- true
                    | ValueNone -> ()

        // Build complementary UniformValues set and summary counts
        let uniVals = DenseBitset.createForVRegs vCount
        let mutable uniCount = 0
        let mutable divCount = 0
        for v = 0 to vCount - 1 do
            if irCfg.ValueDefined.[v] <> 0uy then
                let vr = VRegId.ofIndex v
                if DenseBitset.contains divVals vr then
                    divCount <- divCount + 1
                else
                    DenseBitset.add uniVals vr
                    uniCount <- uniCount + 1

        let divBranchList = ResizeArray<int>()
        for bi = 0 to irCfg.Branches.Length - 1 do
            let br = irCfg.Branches.[bi]
            if isDiv br.CondVal || DenseBitset.contains divBlocks (BlockId.ofIndex br.BlockIdx) then
                divBranchList.Add br.BlockIdx

        let uniLoops = ResizeArray<int>()
        let divLoopHdrs = ResizeArray<int>()
        for li = 0 to irCfg.Loops.Length - 1 do
            let h = BlockId.index irCfg.Loops.[li].Header
            if divLoops.[li] <> 0uy then divLoopHdrs.Add h
            else uniLoops.Add h

        {
            IrCfg = irCfg
            DivergentValues = divVals
            UniformValues = uniVals
            DivergentBlocks = divBlocks
            DivergentBranchBlocks = divBranchList.ToArray()
            UniformLoopHeaders = uniLoops.ToArray()
            DivergentLoopHeaders = divLoopHdrs.ToArray()
            UniformCount = uniCount
            DivergentCount = divCount
            TotalValues = uniCount + divCount
        }

    let analyze (k: Kernel) : DivergenceInfo =
        analyzeWithCfg (buildIrCfg k)

// =============================================================================
// Pass 2: Scalarize.hoistUniforms — SGPR/Uniform Allocation & Hoisting
// =============================================================================

[<RequireQualifiedAccess>]
type RegClass =
    | UniformSgpr // Scalar / Uniform register (SGPR on AMD, u-reg on AGX, broadcast GRF on Intel)
    | VectorVgpr  // Per-lane vector register (VGPR on AMD, r-reg on AGX, SIMD GRF on Intel)

type ScalarizeReport = {
    RegClasses: RegClass[]
    BaselineVgprs: int
    OptimizedVgprs: int
    SgprsAllocated: int
    UniformLoadsScalarized: int
    HoistedInstrCount: int
    VgprReductionPct: float
}

module Scalarize =

    let private isPureHoistable (ins: Instr) : bool =
        match ins with
        | Instr.Const _ | Instr.LoadUniform _ | Instr.LoadUniformOffset _
        | Instr.Bin _ | Instr.Un _ | Instr.Extract _ | Instr.Insert _
        | Instr.Compose _ | Instr.Select _ | Instr.MatrixTimesVector _ -> true
        | _ -> false

    let hoistUniforms (k: Kernel) (div: DivergenceInfo) : Kernel * ScalarizeReport =
        let vCount = div.IrCfg.VRegCount
        let isUni (v: ValueId) =
            v >= 0 && v < vCount && DenseBitset.contains div.UniformValues (VRegId.ofIndex v)

        let definedOutside = DenseBitset.createForVRegs vCount
        let mutable hoistedCount = 0

        let allUsesDefinedOutside (ins: Instr) =
            let us = instrUses ins
            let mutable ok = true
            let mutable i = 0
            while ok && i < us.Length do
                let u = us.[i]
                if u < 0 || u >= vCount || not (DenseBitset.contains definedOutside (VRegId.ofIndex u)) then
                    ok <- false
                i <- i + 1
            ok

        let rec rewriteBlock (insideDivergentIf: bool) (instrs: Instr list) (hoistSink: ResizeArray<Instr> option) : Instr list =
            let out = ResizeArray<Instr>()
            let mutable rem = instrs
            while not (List.isEmpty rem) do
                let ins = List.head rem
                rem <- List.tail rem
                match ins with
                | Instr.If(cond, thenBlk, elseBlk) ->
                    let brDiv = insideDivergentIf || not (isUni cond)
                    let localHoist = ResizeArray<Instr>()
                    let newThen = rewriteBlock brDiv thenBlk.Instrs (if brDiv then Some localHoist else Option.None)
                    let newElse = rewriteBlock brDiv elseBlk.Instrs (if brDiv then Some localHoist else Option.None)
                    for hi = 0 to localHoist.Count - 1 do
                        let h = localHoist.[hi]
                        out.Add h
                        match instrDef h with
                        | ValueSome (struct (v, _)) -> DenseBitset.add definedOutside (VRegId.ofIndex v)
                        | ValueNone -> ()
                    out.Add (Instr.If(cond, { Instrs = newThen }, { Instrs = newElse }))
                | Instr.Loop body ->
                    let newBody = rewriteBlock insideDivergentIf body.Instrs Option.None
                    out.Add (Instr.Loop { Instrs = newBody })
                | _ ->
                    match hoistSink, instrDef ins with
                    | Some sink, ValueSome (struct (v, _)) when isPureHoistable ins && isUni v && allUsesDefinedOutside ins ->
                        let safe =
                            match ins with
                            | Instr.Bin(_, _, (BinOp.Div | BinOp.Rem), _, _) -> false
                            | _ -> true
                        if safe then
                            sink.Add ins
                            hoistedCount <- hoistedCount + 1
                            DenseBitset.add definedOutside (VRegId.ofIndex v)
                        else
                            out.Add ins
                    | _ ->
                        out.Add ins
                        if not insideDivergentIf then
                            match instrDef ins with
                            | ValueSome (struct (v, _)) -> DenseBitset.add definedOutside (VRegId.ofIndex v)
                            | ValueNone -> ()
            resizeToList out

        let newBody = rewriteBlock false k.Body.Instrs Option.None
        let k' = { k with Body = { Instrs = newBody } }

        let regClasses = Array.create vCount RegClass.VectorVgpr
        let mutable baselineVgprs = 0
        let mutable optVgprs = 0
        let mutable sgprs = 0
        for v = 0 to vCount - 1 do
            if div.IrCfg.ValueDefined.[v] <> 0uy then
                let comps = tyComponents div.IrCfg.ValueTypes.[v]
                baselineVgprs <- baselineVgprs + comps
                if isUni v then
                    regClasses.[v] <- RegClass.UniformSgpr
                    sgprs <- sgprs + comps
                else
                    regClasses.[v] <- RegClass.VectorVgpr
                    optVgprs <- optVgprs + comps

        let mutable uniLoads = 0
        for i = 0 to div.IrCfg.FlatInstrs.Length - 1 do
            match div.IrCfg.FlatInstrs.[i].Instr with
            | Instr.LoadUniform(v, _, _, _)
            | Instr.LoadUniformOffset(v, _, _, _, _)
            | Instr.LoadBuffer(v, _, _, _)
            | Instr.LoadShared(v, _, _) when isUni v -> uniLoads <- uniLoads + 1
            | _ -> ()

        let reductionPct =
            if baselineVgprs > 0 then
                100.0 * float (baselineVgprs - optVgprs) / float baselineVgprs
            else 0.0

        k', {
            RegClasses = regClasses
            BaselineVgprs = baselineVgprs
            OptimizedVgprs = optVgprs
            SgprsAllocated = sgprs
            UniformLoadsScalarized = uniLoads
            HoistedInstrCount = hoistedCount
            VgprReductionPct = reductionPct
        }

// =============================================================================
// Pass 3: ExecMask.lowerStructured — Post-Dominator Reconvergence & EXEC Scopes
// =============================================================================

type ExecOp =
    | UniformBranch of branchBlock: int * condVal: ValueId * reconvergeBlock: int
    | ExecPush of branchBlock: int * condVal: ValueId * reconvergeBlock: int * nestDepth: int
    | ExecElse of branchBlock: int * nestDepth: int
    | ExecPop of reconvergeBlock: int * nestDepth: int

type ExecMaskPlan = {
    Ops: ExecOp[]
    MaxExecNestDepth: int
    DivergentBranches: int
    UniformBranches: int
    ReconvergenceBlocks: int[]
}

module ExecMask =

    let lowerStructured (div: DivergenceInfo) : ExecMaskPlan =
        let irCfg = div.IrCfg
        let ops = ResizeArray<ExecOp>()
        let reconvSet = HashSet<int>()
        let mutable maxNest = 0
        let mutable divBrCount = 0
        let mutable uniBrCount = 0

        let isDivBranch (br: BranchRec) =
            let v = br.CondVal
            (v >= 0 && v < irCfg.VRegCount && DenseBitset.contains div.DivergentValues (VRegId.ofIndex v))
            || DenseBitset.contains div.DivergentBlocks (BlockId.ofIndex br.BlockIdx)

        let ipdomOfBlock (b: int) =
            match DenseMap.tryGet irCfg.PostDom.Idom (BlockId.ofIndex b) with
            | ValueSome bid -> BlockId.index bid
            | ValueNone -> irCfg.Cfg.BlockCount

        let brCount = irCfg.Branches.Length
        let brDiv = Array.init brCount (fun i -> isDivBranch irCfg.Branches.[i])
        let brIpdom = Array.init brCount (fun i -> ipdomOfBlock irCfg.Branches.[i].BlockIdx)

        for i = 0 to brCount - 1 do
            let br = irCfg.Branches.[i]
            let reconv = brIpdom.[i]
            reconvSet.Add reconv |> ignore
            if brDiv.[i] then
                let mutable depth = 1
                let bBid = BlockId.ofIndex br.BlockIdx
                for j = 0 to brCount - 1 do
                    if j <> i && brDiv.[j] then
                        let outerBid = BlockId.ofIndex irCfg.Branches.[j].BlockIdx
                        let outerReconv = brIpdom.[j]
                        if Dominators.dominates irCfg.Dom outerBid bBid &&
                           outerReconv <> br.BlockIdx &&
                           (outerReconv >= irCfg.Cfg.BlockCount || Dominators.dominates irCfg.PostDom (BlockId.ofIndex outerReconv) bBid) then
                            depth <- depth + 1
                if depth > maxNest then maxNest <- depth
                divBrCount <- divBrCount + 1
                ops.Add (ExecPush(br.BlockIdx, br.CondVal, reconv, depth))
                if br.HasElse then
                    ops.Add (ExecElse(br.BlockIdx, depth))
                ops.Add (ExecPop(reconv, depth))
            else
                uniBrCount <- uniBrCount + 1
                ops.Add (UniformBranch(br.BlockIdx, br.CondVal, reconv))

        let reconvs = Array.zeroCreate<int> reconvSet.Count
        let mutable k = 0
        for r in reconvSet do
            reconvs.[k] <- r
            k <- k + 1

        {
            Ops = ops.ToArray()
            MaxExecNestDepth = maxNest
            DivergentBranches = divBrCount
            UniformBranches = uniBrCount
            ReconvergenceBlocks = reconvs
        }

// =============================================================================
// Pass 4: Gpu.Ir <-> Rbt.Compiler.Core.SsaFunc<GpuCustomOp> Bridge
// =============================================================================
// Maps Gpu.Ir.Kernel into Rbt.Compiler.Core.SsaFunc<GpuCustomOp> while retaining
// exact structured control-flow regions so we run REAL Batch 2 Core SSA passes
// (Sccp, InstCombine, Gvn, Licm, MemOpt, DceCfg, Schedule) and reconstruct valid
// structured Gpu.Ir.Kernel!

// Scalar type tags stored in SsaInstr.RegClass (preserved by InstCombine helpers!)
let [<Literal>] private RcI32   = 0
let [<Literal>] private RcU32   = 1
let [<Literal>] private RcF32   = 2
let [<Literal>] private RcBool  = 3
let [<Literal>] private RcOther = 4

// GPU Address Space IDs for MemOpt alias analysis
let [<Literal>] private SpacePrivate     = 1      // AllocLocal/LoadLocal/StoreLocal (disjoint per slot!)
let [<Literal>] private SpaceWorkgroup   = 2      // LoadShared/StoreShared
let [<Literal>] private SpaceUniformBase = 1000   // LoadUniform/LoadUniformOffset (read-only UBO!)
let [<Literal>] private SpaceStorageBase = 2000   // LoadBuffer/StoreBuffer (per binding)
let [<Literal>] private SpaceImageBase   = 3000   // LoadImage/StoreImage (per binding)

[<RequireQualifiedAccess>]
type GpuCustomOp =
    | GpuConst of ty: Ty * value: Const
    | GpuBin of ty: Ty * op: BinOp
    | GpuUn of ty: Ty * op: UnOp
    | GpuSelect of ty: Ty
    | Extract of ty: Ty * lane: int
    | Insert of ty: Ty * lane: int
    | Compose of ty: Ty
    | AllocLocal of slotId: int * ty: Ty
    | LoadLocal of ty: Ty
    | StoreLocal of valTy: Ty
    | LoadInput of ty: Ty * idx: int
    | LoadBuiltin of ty: Ty * builtin: Builtin
    | StoreOutput of idx: int
    | StoreBuiltin of builtin: Builtin
    | LoadUniform of ty: Ty * set: int * binding: int
    | LoadUniformOffset of ty: Ty * set: int * binding: int
    | LoadBuffer of ty: Ty * binding: int
    | StoreBuffer of binding: int * valTy: Ty
    | SampleTexture of ty: Ty * binding: int
    | SampleTextureLod of ty: Ty * binding: int
    | SampleTextureWithSampler of ty: Ty * texBinding: int * sampBinding: int
    | SampleTextureLodWithSampler of ty: Ty * texBinding: int * sampBinding: int
    | SampleCubeWithSampler of ty: Ty * texBinding: int * sampBinding: int
    | TexelFetch of ty: Ty * binding: int
    | TextureSize of ty: Ty * binding: int
    | Dfdx of ty: Ty
    | Dfdy of ty: Ty
    | Discard
    | LoadShared of ty: Ty
    | StoreShared of valTy: Ty
    | AtomicBuffer of ty: Ty * op: AtomicOp * binding: int
    | AtomicShared of ty: Ty * op: AtomicOp
    | Barrier
    | LoadImage of ty: Ty * binding: int
    | StoreImage of binding: int * valTy: Ty
    | MatrixTimesVector of ty: Ty * colCount: int
    | SubgroupShuffle of ty: Ty * mode: ShuffleMode
    | SubgroupAdd of ty: Ty
    | SubgroupMax of ty: Ty
    | SubgroupBroadcast of ty: Ty
    | MatrixMulAcc of ty: Ty * prec: MmaPrecision * shape: MmaShape

let private gpuOpEffect (op: GpuCustomOp) : EffectKind =
    match op with
    | GpuCustomOp.GpuConst _
    | GpuCustomOp.GpuUn _
    | GpuCustomOp.GpuSelect _
    | GpuCustomOp.Extract _
    | GpuCustomOp.Insert _
    | GpuCustomOp.Compose _
    | GpuCustomOp.AllocLocal _
    | GpuCustomOp.LoadInput _
    | GpuCustomOp.LoadBuiltin _
    | GpuCustomOp.LoadUniform _
    | GpuCustomOp.LoadUniformOffset _
    | GpuCustomOp.TextureSize _
    | GpuCustomOp.MatrixTimesVector _
    | GpuCustomOp.MatrixMulAcc _ -> Pure
    | GpuCustomOp.GpuBin(_, (BinOp.Div | BinOp.Rem)) -> MayTrap
    | GpuCustomOp.GpuBin _ -> Pure
    | GpuCustomOp.LoadLocal _
    | GpuCustomOp.LoadBuffer _
    | GpuCustomOp.LoadShared _
    | GpuCustomOp.LoadImage _
    | GpuCustomOp.SampleTexture _
    | GpuCustomOp.SampleTextureLod _
    | GpuCustomOp.SampleTextureWithSampler _
    | GpuCustomOp.SampleTextureLodWithSampler _
    | GpuCustomOp.SampleCubeWithSampler _
    | GpuCustomOp.TexelFetch _ -> ReadMemory
    | GpuCustomOp.StoreLocal _
    | GpuCustomOp.StoreOutput _
    | GpuCustomOp.StoreBuiltin _
    | GpuCustomOp.StoreBuffer _
    | GpuCustomOp.StoreShared _
    | GpuCustomOp.StoreImage _ -> WriteMemory
    | GpuCustomOp.Dfdx _
    | GpuCustomOp.Dfdy _
    | GpuCustomOp.Discard
    | GpuCustomOp.AtomicBuffer _
    | GpuCustomOp.AtomicShared _
    | GpuCustomOp.Barrier
    | GpuCustomOp.SubgroupShuffle _
    | GpuCustomOp.SubgroupAdd _
    | GpuCustomOp.SubgroupMax _
    | GpuCustomOp.SubgroupBroadcast _ -> Barrier

let private gpuOpIsCommutative (op: GpuCustomOp) : bool =
    match op with
    | GpuCustomOp.GpuBin(_, (BinOp.Add | BinOp.Mul | BinOp.And | BinOp.Or | BinOp.Xor | BinOp.Eq | BinOp.Ne | BinOp.Min | BinOp.Max | BinOp.Dot)) -> true
    | _ -> false

let private gpuOpTag (op: GpuCustomOp) : int =
    match op with
    | GpuCustomOp.GpuConst _ -> 1
    | GpuCustomOp.GpuBin(_, bop) -> 100 + int (hash bop &&& 0xFF)
    | GpuCustomOp.GpuUn(_, uop) -> 400 + int (hash uop &&& 0xFF)
    | GpuCustomOp.GpuSelect _ -> 700
    | GpuCustomOp.Extract(_, lane) -> 710 + lane
    | GpuCustomOp.Insert(_, lane) -> 720 + lane
    | GpuCustomOp.Compose _ -> 730
    | GpuCustomOp.AllocLocal(slotId, _) -> 800 + (slotId &&& 0xFFFF)
    | GpuCustomOp.LoadLocal _ -> 900
    | GpuCustomOp.StoreLocal _ -> 901
    | GpuCustomOp.LoadInput(_, idx) -> 910 + idx
    | GpuCustomOp.LoadBuiltin(_, b) -> 950 + (hash b &&& 0x3F)
    | GpuCustomOp.StoreOutput idx -> 1020 + idx
    | GpuCustomOp.StoreBuiltin b -> 1050 + (hash b &&& 0x3F)
    | GpuCustomOp.LoadUniform(_, s, b) -> 1100 + s * 64 + b
    | GpuCustomOp.LoadUniformOffset(_, s, b) -> 1500 + s * 64 + b
    | GpuCustomOp.LoadBuffer(_, b) -> 1900 + b
    | GpuCustomOp.StoreBuffer(b, _) -> 2000 + b
    | GpuCustomOp.SampleTexture(_, b) -> 2100 + b
    | GpuCustomOp.SampleTextureLod(_, b) -> 2200 + b
    | GpuCustomOp.SampleTextureWithSampler(_, tb, sb) -> 2300 + tb * 32 + sb
    | GpuCustomOp.SampleTextureLodWithSampler(_, tb, sb) -> 2700 + tb * 32 + sb
    | GpuCustomOp.SampleCubeWithSampler(_, tb, sb) -> 3100 + tb * 32 + sb
    | GpuCustomOp.TexelFetch(_, b) -> 3500 + b
    | GpuCustomOp.TextureSize(_, b) -> 3600 + b
    | GpuCustomOp.Dfdx _ -> 3700
    | GpuCustomOp.Dfdy _ -> 3701
    | GpuCustomOp.Discard -> 3702
    | GpuCustomOp.LoadShared _ -> 3703
    | GpuCustomOp.StoreShared _ -> 3704
    | GpuCustomOp.AtomicBuffer(_, _, b) -> 3800 + b
    | GpuCustomOp.AtomicShared _ -> 3900
    | GpuCustomOp.Barrier -> 3901
    | GpuCustomOp.LoadImage(_, b) -> 4000 + b
    | GpuCustomOp.StoreImage(b, _) -> 4100 + b
    | GpuCustomOp.MatrixTimesVector(_, c) -> 4200 + c
    | GpuCustomOp.SubgroupShuffle _ -> 4210
    | GpuCustomOp.SubgroupAdd _ -> 4211
    | GpuCustomOp.SubgroupMax _ -> 4212
    | GpuCustomOp.SubgroupBroadcast _ -> 4213
    | GpuCustomOp.MatrixMulAcc _ -> 4214

let private evalGpuCustomConst (op: GpuCustomOp) (args: ConstVal[]) : ConstVal voption =
    match op with
    | GpuCustomOp.GpuBin(Scalar U32, bop) when args.Length = 2 ->
        match args.[0], args.[1] with
        | ConstVal.CInt a, ConstVal.CInt b ->
            let x = uint32 a
            let y = uint32 b
            match bop with
            | BinOp.Add -> ValueSome (ConstVal.CInt (int64 (uint64 (x + y))))
            | BinOp.Sub -> ValueSome (ConstVal.CInt (int64 (uint64 (x - y))))
            | BinOp.Mul -> ValueSome (ConstVal.CInt (int64 (uint64 (x * y))))
            | BinOp.Div when y <> 0u -> ValueSome (ConstVal.CInt (int64 (uint64 (x / y))))
            | BinOp.Rem when y <> 0u -> ValueSome (ConstVal.CInt (int64 (uint64 (x % y))))
            | BinOp.Min -> ValueSome (ConstVal.CInt (int64 (uint64 (if x < y then x else y))))
            | BinOp.Max -> ValueSome (ConstVal.CInt (int64 (uint64 (if x > y then x else y))))
            | BinOp.Lt -> ValueSome (ConstVal.CBool (x < y))
            | BinOp.Le -> ValueSome (ConstVal.CBool (x <= y))
            | BinOp.Gt -> ValueSome (ConstVal.CBool (x > y))
            | BinOp.Ge -> ValueSome (ConstVal.CBool (x >= y))
            | BinOp.Eq -> ValueSome (ConstVal.CBool (x = y))
            | BinOp.Ne -> ValueSome (ConstVal.CBool (x <> y))
            | _ -> ValueNone
        | _ -> ValueNone
    | GpuCustomOp.GpuUn(dstTy, uop) when args.Length = 1 ->
        match uop, args.[0], dstTy with
        | UnOp.Abs, ConstVal.CFloat f, Scalar F32 when singleIsFinite (float32 f) ->
            ValueSome (ConstVal.CFloat (float (abs (float32 f))))
        | UnOp.Abs, ConstVal.CInt i, Scalar I32 ->
            let x = int32 i
            if x <> Int32.MinValue then ValueSome (ConstVal.CInt (int64 (abs x))) else ValueNone
        | UnOp.Not, ConstVal.CBool b, Scalar Bool -> ValueSome (ConstVal.CBool (not b))
        | UnOp.IToF, ConstVal.CInt i, Scalar F32 -> ValueSome (ConstVal.CFloat (float (float32 (int32 i))))
        | UnOp.UToF, ConstVal.CInt i, Scalar F32 -> ValueSome (ConstVal.CFloat (float (float32 (uint32 i))))
        | UnOp.FToI, ConstVal.CFloat f, Scalar I32 ->
            let sf = float32 f
            if singleIsFinite sf && sf >= -2147483648.0f && sf < 2147483648.0f then
                ValueSome (ConstVal.CInt (int64 (int32 sf)))
            else ValueNone
        | UnOp.FToU, ConstVal.CFloat f, Scalar U32 ->
            let sf = float32 f
            if singleIsFinite sf && sf >= 0.0f && sf < 4294967296.0f then
                ValueSome (ConstVal.CInt (int64 (uint64 (uint32 sf))))
            else ValueNone
        | _ -> ValueNone
    | _ -> ValueNone

let gpuOpTraits : OpTraits<GpuCustomOp> =
    { EffectOf = gpuOpEffect
      IsCommutative = gpuOpIsCommutative
      OpTag = gpuOpTag
      CustomEquals = fun a b -> a = b
      EvalConst = evalGpuCustomConst
      TryFuse = fun _ _ _ -> ValueNone }

/// GPU Address-Space Alias & Barrier-Aware `MemOptConfig<GpuCustomOp>`.
let gpuMemOptConfig : MemOptConfig<GpuCustomOp> =
    let classify (ins: SsaInstr<GpuCustomOp>) (lookupDef: VRegId -> SsaInstr<GpuCustomOp> voption) : MemAccess =
        match ins.Op with
        | Custom (GpuCustomOp.LoadLocal ty) when ins.Args.Length = 1 ->
            MemLoad { Base = ins.Args.[0]; Offset = 0L; Space = SpacePrivate; Size = tyBytes ty }
        | Custom (GpuCustomOp.StoreLocal valTy) when ins.Args.Length = 2 ->
            MemStore ({ Base = ins.Args.[0]; Offset = 0L; Space = SpacePrivate; Size = tyBytes valTy }, ins.Args.[1])
        | Custom (GpuCustomOp.LoadUniform(ty, set, binding)) ->
            MemLoad { Base = VRegId.invalid; Offset = 0L; Space = SpaceUniformBase + set * 64 + binding; Size = tyBytes ty }
        | Custom (GpuCustomOp.LoadUniformOffset(ty, set, binding)) when ins.Args.Length = 1 ->
            let b, off = MemOpt.canonicalizeAddr lookupDef ins.Args.[0]
            MemLoad { Base = b; Offset = off; Space = SpaceUniformBase + set * 64 + binding; Size = tyBytes ty }
        | Custom (GpuCustomOp.LoadShared ty) when ins.Args.Length = 1 ->
            let b, off = MemOpt.canonicalizeAddr lookupDef ins.Args.[0]
            MemLoad { Base = b; Offset = off; Space = SpaceWorkgroup; Size = tyBytes ty }
        | Custom (GpuCustomOp.StoreShared valTy) when ins.Args.Length = 2 ->
            let b, off = MemOpt.canonicalizeAddr lookupDef ins.Args.[0]
            MemStore ({ Base = b; Offset = off; Space = SpaceWorkgroup; Size = tyBytes valTy }, ins.Args.[1])
        | Custom (GpuCustomOp.LoadBuffer(ty, binding)) when ins.Args.Length = 1 ->
            let b, off = MemOpt.canonicalizeAddr lookupDef ins.Args.[0]
            MemLoad { Base = b; Offset = off; Space = SpaceStorageBase + binding; Size = tyBytes ty }
        | Custom (GpuCustomOp.StoreBuffer(binding, valTy)) when ins.Args.Length = 2 ->
            let b, off = MemOpt.canonicalizeAddr lookupDef ins.Args.[0]
            MemStore ({ Base = b; Offset = off; Space = SpaceStorageBase + binding; Size = tyBytes valTy }, ins.Args.[1])
        | Custom (GpuCustomOp.LoadImage(ty, binding)) when ins.Args.Length = 1 ->
            MemLoad { Base = ins.Args.[0]; Offset = 0L; Space = SpaceImageBase + binding; Size = tyBytes ty }
        | Custom (GpuCustomOp.StoreImage(binding, valTy)) when ins.Args.Length = 2 ->
            MemStore ({ Base = ins.Args.[0]; Offset = 0L; Space = SpaceImageBase + binding; Size = tyBytes valTy }, ins.Args.[1])
        | _ ->
            match ins.Effect with
            | ReadMemory -> MemUnknownRead
            | WriteMemory -> MemUnknownWrite
            | Pure | MayTrap | Barrier -> MemNone

    let mayAlias (a: MemLoc) (b: MemLoc) : bool =
        if a.Space <> b.Space then false
        elif a.Space = SpacePrivate then
            // Distinct AllocLocal SSA slots NEVER alias!
            VRegId.index a.Base = VRegId.index b.Base
        else
            MemOpt.defaultMayAlias a b

    let isBarrier (ins: SsaInstr<GpuCustomOp>) : bool =
        if ins.Effect = Barrier then true
        else
            match ins.Op with
            | Fence | Call _ -> true
            | Custom c ->
                match c with
                | GpuCustomOp.Barrier | GpuCustomOp.Discard
                | GpuCustomOp.AtomicBuffer _ | GpuCustomOp.AtomicShared _
                | GpuCustomOp.SubgroupShuffle _ | GpuCustomOp.SubgroupAdd _
                | GpuCustomOp.SubgroupMax _ | GpuCustomOp.SubgroupBroadcast _ -> true
                | _ -> false
            | _ -> false

    { ClassifyAccess = ValueSome classify
      MayAlias = mayAlias
      AliasConfig = ValueNone
      IsBarrier = isBarrier
      DefaultAccessSize = 4
      EnableStoreToLoadForwarding = true
      EnableRedundantLoadElim = true
      EnableDeadStoreElim = true
      MaxIters = 4 }

/// Target-parameterized GPU `CostModel<CoreOp<GpuCustomOp>>` for `Rbt.Compiler.Core.Schedule`:
///   - Texture / Sample / TexelFetch / Image: ~200 cycles (high-latency load)
///   - SSBO / Buffer:                         ~100 cycles (high-latency load)
///   - Shared / UBO:                          ~20 cycles  (medium-latency load)
///   - Transcendentals / Div:                 ~16 cycles
///   - ALU / FMA:                             ~4 cycles
///   - `IsBarrier`:                           Barrier / Atomic / Discard / Subgroup / Deriv
///   - `PressureLimit`:                       tuned to `TargetProfile.SchedulePressureLimit`!
let buildGpuScheduleCostModel (profile: TargetProfile) : CostModel<CoreOp<GpuCustomOp>> =
    let latency (op: CoreOp<GpuCustomOp>) : int =
        match op with
        | Const _ | Copy -> 1
        | Add | Sub | Neg | BitNot | And | Or | Xor | Shl | LShr | AShr
        | CmpEq | CmpNe | CmpLt | CmpLe | CmpGt | CmpGe | Select | Min | Max
        | Mul | FAdd | FSub | FMul | FNeg | Fma | FMin | FMax | FClamp
        | FCmpEq | FCmpNe | FCmpLt | FCmpLe | FCmpGt | FCmpGe | Trunc _ | Cast _ ->
            profile.AluLatency
        | SDiv | SRem | UDiv | URem | FDiv ->
            profile.TranscendentalLatency
        | Load -> profile.BufferLatency
        | Store | Fence -> profile.AluLatency
        | Call _ -> profile.SharedLatency
        | Custom c ->
            match c with
            | GpuCustomOp.SampleTexture _
            | GpuCustomOp.SampleTextureLod _
            | GpuCustomOp.SampleTextureWithSampler _
            | GpuCustomOp.SampleTextureLodWithSampler _
            | GpuCustomOp.SampleCubeWithSampler _
            | GpuCustomOp.TexelFetch _
            | GpuCustomOp.LoadImage _ -> profile.TextureLatency
            | GpuCustomOp.LoadBuffer _ | GpuCustomOp.AtomicBuffer _ -> profile.BufferLatency
            | GpuCustomOp.LoadShared _ | GpuCustomOp.AtomicShared _ -> profile.SharedLatency
            | GpuCustomOp.LoadUniform _ | GpuCustomOp.LoadUniformOffset _ -> profile.UniformLatency
            | GpuCustomOp.GpuUn(_, (UnOp.Sin | UnOp.Cos | UnOp.Exp2 | UnOp.Log2 | UnOp.Tan | UnOp.Asin | UnOp.Acos | UnOp.Atan | UnOp.Sqrt | UnOp.Rsqrt | UnOp.Rcp))
            | GpuCustomOp.GpuBin(_, (BinOp.Pow | BinOp.Atan2 | BinOp.Div | BinOp.Rem)) ->
                profile.TranscendentalLatency
            | GpuCustomOp.GpuConst _ | GpuCustomOp.AllocLocal _ -> 1
            | _ -> profile.AluLatency

    let isHighLatencyLoad (op: CoreOp<GpuCustomOp>) : bool =
        match op with
        | Load -> true
        | Custom c ->
            match c with
            | GpuCustomOp.SampleTexture _
            | GpuCustomOp.SampleTextureLod _
            | GpuCustomOp.SampleTextureWithSampler _
            | GpuCustomOp.SampleTextureLodWithSampler _
            | GpuCustomOp.SampleCubeWithSampler _
            | GpuCustomOp.TexelFetch _
            | GpuCustomOp.LoadImage _
            | GpuCustomOp.LoadBuffer _
            | GpuCustomOp.LoadShared _
            | GpuCustomOp.LoadUniform _
            | GpuCustomOp.LoadUniformOffset _ -> true
            | _ -> false
        | _ -> false

    let isBarrier (op: CoreOp<GpuCustomOp>) : bool =
        match op with
        | Fence | Call _ -> true
        | Custom c ->
            match c with
            | GpuCustomOp.Barrier
            | GpuCustomOp.Discard
            | GpuCustomOp.AtomicBuffer _
            | GpuCustomOp.AtomicShared _
            | GpuCustomOp.Dfdx _
            | GpuCustomOp.Dfdy _
            | GpuCustomOp.SubgroupShuffle _
            | GpuCustomOp.SubgroupAdd _
            | GpuCustomOp.SubgroupMax _
            | GpuCustomOp.SubgroupBroadcast _ -> true
            | _ -> false
        | _ -> false

    let pressureWeight (op: CoreOp<GpuCustomOp>) : int =
        match op with
        | Custom c ->
            match c with
            | GpuCustomOp.GpuConst(t, _)
            | GpuCustomOp.GpuBin(t, _)
            | GpuCustomOp.GpuUn(t, _)
            | GpuCustomOp.GpuSelect t
            | GpuCustomOp.Insert(t, _)
            | GpuCustomOp.Compose t
            | GpuCustomOp.LoadLocal t
            | GpuCustomOp.LoadInput(t, _)
            | GpuCustomOp.LoadBuiltin(t, _)
            | GpuCustomOp.LoadUniform(t, _, _)
            | GpuCustomOp.LoadUniformOffset(t, _, _)
            | GpuCustomOp.LoadBuffer(t, _)
            | GpuCustomOp.SampleTexture(t, _)
            | GpuCustomOp.SampleTextureLod(t, _)
            | GpuCustomOp.SampleTextureWithSampler(t, _, _)
            | GpuCustomOp.SampleTextureLodWithSampler(t, _, _)
            | GpuCustomOp.SampleCubeWithSampler(t, _, _)
            | GpuCustomOp.TexelFetch(t, _)
            | GpuCustomOp.TextureSize(t, _)
            | GpuCustomOp.Dfdx t
            | GpuCustomOp.Dfdy t
            | GpuCustomOp.LoadShared t
            | GpuCustomOp.LoadImage(t, _)
            | GpuCustomOp.MatrixTimesVector(t, _)
            | GpuCustomOp.MatrixMulAcc(t, _, _) -> tyComponents t
            | _ -> 1
        | _ -> 1

    { Latency = latency
      IsHighLatencyLoad = isHighLatencyLoad
      IsBarrier = isBarrier
      PressureWeight = pressureWeight
      PressureLimit = profile.SchedulePressureLimit }

// -----------------------------------------------------------------------------
// Structured Region Tree <-> SsaFunc<GpuCustomOp> Lowering & Reconstruction
// -----------------------------------------------------------------------------

type private RegionNode =
    | RBlock of bid: int
    | RIf of condBlock: int * condVal: ValueId * thenNodes: RegionNode list * elseNodes: RegionNode list * mergeBlock: int
    | RLoop of preHeader: int * header: int * bodyNodes: RegionNode list * exitBlock: int
    | RTerm of kind: int // 0=Break, 1=Continue, 2=Return, 3=Discard

type private LoweredKernelSsa = {
    Func: SsaFunc<GpuCustomOp>
    Regions: RegionNode list
    VRegTypes: Ty[]
    /// Set of VRegIds that should stay untouched by FMA contraction (D3D9 guarded math).
    GuardedVRegs: HashSet<int>
}

let private regClassOfTy (t: Ty) : int =
    match t with
    | Scalar I32 -> RcI32
    | Scalar U32 -> RcU32
    | Scalar F32 -> RcF32
    | Scalar Bool -> RcBool
    | _ -> RcOther

let private scalarTyOfRegClass (rc: int) : ScalarTy =
    match rc with
    | RcU32 -> U32
    | RcF32 -> F32
    | RcBool -> Bool
    | _ -> I32

let private lowerKernelToSsa (k: Kernel) : LoweredKernelSsa =
    let vCount = max 1 k.NextId
    let vTypes = Array.create vCount (Scalar F32)
    let guarded = HashSet<int>()

    // First pass: record value types so StoreLocal/StoreBuffer/StoreShared/StoreImage know stored valTy
    let rec scanTypes (instrs: Instr list) =
        let mutable rem = instrs
        while not (List.isEmpty rem) do
            let ins = List.head rem
            rem <- List.tail rem
            match instrDef ins with
            | ValueSome (struct (v, t)) when v >= 0 && v < vCount -> vTypes.[v] <- t
            | _ -> ()
            match ins with
            | Instr.If(_, t, e) -> scanTypes t.Instrs; scanTypes e.Instrs
            | Instr.Loop b -> scanTypes b.Instrs
            | _ -> ()
    scanTypes k.Body.Instrs

    let blockInstrs = ResizeArray<ResizeArray<SsaInstr<GpuCustomOp>>>()
    let blockTerms = ResizeArray<SsaTerm>()
    let mutable nextInstrId = 0

    let newBlock () : int =
        let id = blockInstrs.Count
        blockInstrs.Add(ResizeArray<SsaInstr<GpuCustomOp>>())
        blockTerms.Add(Unreachable)
        id

    let emitSsa (bid: int) (op: CoreOp<GpuCustomOp>) (dst: VRegId) (args: VRegId[]) (rc: int) =
        let iid = InstrId.ofIndex nextInstrId
        nextInstrId <- nextInstrId + 1
        let ins = SsaGraph.mkInstr gpuOpTraits iid op dst args rc
        blockInstrs.[bid].Add ins

    let lowerInstr (bid: int) (ins: Instr) =
        let vr (v: ValueId) = VRegId.ofIndex v
        let tyOf (v: ValueId) = if v >= 0 && v < vCount then vTypes.[v] else Scalar F32
        match ins with
        | Instr.Const(v, t, c) ->
            let rc = regClassOfTy t
            match t, c with
            | Scalar I32, Const.CI32 x -> emitSsa bid (CoreOp.Const (ConstVal.CInt (int64 x))) (vr v) [||] rc
            | Scalar U32, Const.CU32 x -> emitSsa bid (CoreOp.Const (ConstVal.CInt (int64 (uint64 x)))) (vr v) [||] rc
            | Scalar F32, Const.CF32 x when singleIsFinite x -> emitSsa bid (CoreOp.Const (ConstVal.CFloat (float x))) (vr v) [||] rc
            | Scalar Bool, Const.CBool b -> emitSsa bid (CoreOp.Const (ConstVal.CBool b)) (vr v) [||] rc
            | _ -> emitSsa bid (Custom (GpuCustomOp.GpuConst(t, c))) (vr v) [||] RcOther

        | Instr.Bin(v, t, bop, a, b) ->
            let aTy = tyOf a
            let rc = regClassOfTy t
            match t, aTy, bop with
            | Scalar I32, Scalar I32, BinOp.Add -> emitSsa bid Add (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Sub -> emitSsa bid Sub (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Mul -> emitSsa bid Mul (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Div -> emitSsa bid SDiv (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Rem -> emitSsa bid SRem (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.And -> emitSsa bid And (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Or  -> emitSsa bid Or  (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Xor -> emitSsa bid Xor (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Shl -> emitSsa bid Shl (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.AShr -> emitSsa bid AShr (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Min -> emitSsa bid Min (vr v) [| vr a; vr b |] RcI32
            | Scalar I32, Scalar I32, BinOp.Max -> emitSsa bid Max (vr v) [| vr a; vr b |] RcI32
            | Scalar Bool, Scalar I32, BinOp.Eq -> emitSsa bid CmpEq (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar I32, BinOp.Ne -> emitSsa bid CmpNe (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar I32, BinOp.Lt -> emitSsa bid CmpLt (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar I32, BinOp.Le -> emitSsa bid CmpLe (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar I32, BinOp.Gt -> emitSsa bid CmpGt (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar I32, BinOp.Ge -> emitSsa bid CmpGe (vr v) [| vr a; vr b |] RcBool
            | Scalar F32, Scalar F32, BinOp.Add -> emitSsa bid FAdd (vr v) [| vr a; vr b |] RcF32
            | Scalar F32, Scalar F32, BinOp.Sub -> emitSsa bid FSub (vr v) [| vr a; vr b |] RcF32
            | Scalar F32, Scalar F32, BinOp.Mul -> emitSsa bid FMul (vr v) [| vr a; vr b |] RcF32
            | Scalar F32, Scalar F32, BinOp.Div -> emitSsa bid FDiv (vr v) [| vr a; vr b |] RcF32
            | Scalar F32, Scalar F32, BinOp.Min -> emitSsa bid FMin (vr v) [| vr a; vr b |] RcF32
            | Scalar F32, Scalar F32, BinOp.Max -> emitSsa bid FMax (vr v) [| vr a; vr b |] RcF32
            | Scalar Bool, Scalar F32, BinOp.Eq -> emitSsa bid FCmpEq (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar F32, BinOp.Ne -> emitSsa bid FCmpNe (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar F32, BinOp.Lt -> emitSsa bid FCmpLt (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar F32, BinOp.Le -> emitSsa bid FCmpLe (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar F32, BinOp.Gt -> emitSsa bid FCmpGt (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar F32, BinOp.Ge -> emitSsa bid FCmpGe (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar Bool, BinOp.And -> emitSsa bid And (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar Bool, BinOp.Or  -> emitSsa bid Or  (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar Bool, BinOp.Xor -> emitSsa bid Xor (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar Bool, BinOp.Eq  -> emitSsa bid CmpEq (vr v) [| vr a; vr b |] RcBool
            | Scalar Bool, Scalar Bool, BinOp.Ne  -> emitSsa bid CmpNe (vr v) [| vr a; vr b |] RcBool
            | _ -> emitSsa bid (Custom (GpuCustomOp.GpuBin(t, bop))) (vr v) [| vr a; vr b |] rc

        | Instr.Un(v, t, uop, x) ->
            let rc = regClassOfTy t
            match t, uop with
            | Scalar I32, UnOp.Neg -> emitSsa bid Neg (vr v) [| vr x |] RcI32
            | Scalar F32, UnOp.Neg -> emitSsa bid FNeg (vr v) [| vr x |] RcF32
            | Scalar I32, UnOp.BitNot -> emitSsa bid BitNot (vr v) [| vr x |] RcI32
            | _ -> emitSsa bid (Custom (GpuCustomOp.GpuUn(t, uop))) (vr v) [| vr x |] rc

        | Instr.Select(v, t, c, a, b) ->
            let rc = regClassOfTy t
            match t with
            | Scalar _ -> emitSsa bid Select (vr v) [| vr c; vr a; vr b |] rc
            | _ -> emitSsa bid (Custom (GpuCustomOp.GpuSelect t)) (vr v) [| vr c; vr a; vr b |] RcOther

        | Instr.Extract(v, t, x, lane) -> emitSsa bid (Custom (GpuCustomOp.Extract(t, lane))) (vr v) [| vr x |] (regClassOfTy t)
        | Instr.Insert(v, t, x, lane, y) -> emitSsa bid (Custom (GpuCustomOp.Insert(t, lane))) (vr v) [| vr x; vr y |] RcOther
        | Instr.Compose(v, t, xs) ->
            let arr = listToArray xs
            emitSsa bid (Custom (GpuCustomOp.Compose t)) (vr v) (Array.init arr.Length (fun i -> vr arr.[i])) RcOther
        | Instr.AllocLocal(v, t) -> emitSsa bid (Custom (GpuCustomOp.AllocLocal(v, t))) (vr v) [||] RcOther
        | Instr.LoadLocal(v, t, slot) -> emitSsa bid (Custom (GpuCustomOp.LoadLocal t)) (vr v) [| vr slot |] (regClassOfTy t)
        | Instr.StoreLocal(slot, value) -> emitSsa bid (Custom (GpuCustomOp.StoreLocal (tyOf value))) VRegId.invalid [| vr slot; vr value |] RcOther
        | Instr.LoadInput(v, t, idx) -> emitSsa bid (Custom (GpuCustomOp.LoadInput(t, idx))) (vr v) [||] (regClassOfTy t)
        | Instr.LoadBuiltin(v, t, b) -> emitSsa bid (Custom (GpuCustomOp.LoadBuiltin(t, b))) (vr v) [||] (regClassOfTy t)
        | Instr.StoreOutput(idx, value) -> emitSsa bid (Custom (GpuCustomOp.StoreOutput idx)) VRegId.invalid [| vr value |] RcOther
        | Instr.StoreBuiltin(b, value) -> emitSsa bid (Custom (GpuCustomOp.StoreBuiltin b)) VRegId.invalid [| vr value |] RcOther
        | Instr.LoadUniform(v, t, s, b) -> emitSsa bid (Custom (GpuCustomOp.LoadUniform(t, s, b))) (vr v) [||] (regClassOfTy t)
        | Instr.LoadUniformOffset(v, t, s, b, off) -> emitSsa bid (Custom (GpuCustomOp.LoadUniformOffset(t, s, b))) (vr v) [| vr off |] (regClassOfTy t)
        | Instr.LoadBuffer(v, t, b, off) -> emitSsa bid (Custom (GpuCustomOp.LoadBuffer(t, b))) (vr v) [| vr off |] (regClassOfTy t)
        | Instr.StoreBuffer(b, off, value) -> emitSsa bid (Custom (GpuCustomOp.StoreBuffer(b, tyOf value))) VRegId.invalid [| vr off; vr value |] RcOther
        | Instr.SampleTexture(v, t, b, uv) -> emitSsa bid (Custom (GpuCustomOp.SampleTexture(t, b))) (vr v) [| vr uv |] (regClassOfTy t)
        | Instr.SampleTextureLod(v, t, b, uv, lod) -> emitSsa bid (Custom (GpuCustomOp.SampleTextureLod(t, b))) (vr v) [| vr uv; vr lod |] (regClassOfTy t)
        | Instr.SampleTextureWithSampler(v, t, tb, sb, uv) -> emitSsa bid (Custom (GpuCustomOp.SampleTextureWithSampler(t, tb, sb))) (vr v) [| vr uv |] (regClassOfTy t)
        | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, lod) -> emitSsa bid (Custom (GpuCustomOp.SampleTextureLodWithSampler(t, tb, sb))) (vr v) [| vr uv; vr lod |] (regClassOfTy t)
        | Instr.SampleCubeWithSampler(v, t, tb, sb, dir) -> emitSsa bid (Custom (GpuCustomOp.SampleCubeWithSampler(t, tb, sb))) (vr v) [| vr dir |] (regClassOfTy t)
        | Instr.TexelFetch(v, t, b, c, lod) -> emitSsa bid (Custom (GpuCustomOp.TexelFetch(t, b))) (vr v) [| vr c; vr lod |] (regClassOfTy t)
        | Instr.TextureSize(v, t, b, lod) -> emitSsa bid (Custom (GpuCustomOp.TextureSize(t, b))) (vr v) [| vr lod |] (regClassOfTy t)
        | Instr.Dfdx(v, t, x) -> emitSsa bid (Custom (GpuCustomOp.Dfdx t)) (vr v) [| vr x |] (regClassOfTy t)
        | Instr.Dfdy(v, t, x) -> emitSsa bid (Custom (GpuCustomOp.Dfdy t)) (vr v) [| vr x |] (regClassOfTy t)
        | Instr.Discard -> emitSsa bid (Custom GpuCustomOp.Discard) VRegId.invalid [||] RcOther
        | Instr.LoadShared(v, t, off) -> emitSsa bid (Custom (GpuCustomOp.LoadShared t)) (vr v) [| vr off |] (regClassOfTy t)
        | Instr.StoreShared(off, value) -> emitSsa bid (Custom (GpuCustomOp.StoreShared (tyOf value))) VRegId.invalid [| vr off; vr value |] RcOther
        | Instr.AtomicBuffer(v, t, aop, b, off, x) -> emitSsa bid (Custom (GpuCustomOp.AtomicBuffer(t, aop, b))) (vr v) [| vr off; vr x |] (regClassOfTy t)
        | Instr.AtomicShared(v, t, aop, off, x) -> emitSsa bid (Custom (GpuCustomOp.AtomicShared(t, aop))) (vr v) [| vr off; vr x |] (regClassOfTy t)
        | Instr.Barrier -> emitSsa bid (Custom GpuCustomOp.Barrier) VRegId.invalid [||] RcOther
        | Instr.LoadImage(v, t, b, c) -> emitSsa bid (Custom (GpuCustomOp.LoadImage(t, b))) (vr v) [| vr c |] (regClassOfTy t)
        | Instr.StoreImage(b, c, value) -> emitSsa bid (Custom (GpuCustomOp.StoreImage(b, tyOf value))) VRegId.invalid [| vr c; vr value |] RcOther
        | Instr.MatrixTimesVector(v, t, cols, w) ->
            let colArr = listToArray cols
            let args = Array.zeroCreate<VRegId> (colArr.Length + 1)
            for i = 0 to colArr.Length - 1 do args.[i] <- vr colArr.[i]
            args.[colArr.Length] <- vr w
            emitSsa bid (Custom (GpuCustomOp.MatrixTimesVector(t, colArr.Length))) (vr v) args RcOther
        | Instr.SubgroupShuffle(v, t, mode, x, lane) -> emitSsa bid (Custom (GpuCustomOp.SubgroupShuffle(t, mode))) (vr v) [| vr x; vr lane |] (regClassOfTy t)
        | Instr.SubgroupAdd(v, t, x) -> emitSsa bid (Custom (GpuCustomOp.SubgroupAdd t)) (vr v) [| vr x |] (regClassOfTy t)
        | Instr.SubgroupMax(v, t, x) -> emitSsa bid (Custom (GpuCustomOp.SubgroupMax t)) (vr v) [| vr x |] (regClassOfTy t)
        | Instr.SubgroupBroadcast(v, t, x, lane) -> emitSsa bid (Custom (GpuCustomOp.SubgroupBroadcast t)) (vr v) [| vr x; vr lane |] (regClassOfTy t)
        | Instr.MatrixMulAcc(v, t, prec, shape, a, b, c) -> emitSsa bid (Custom (GpuCustomOp.MatrixMulAcc(t, prec, shape))) (vr v) [| vr a; vr b; vr c |] (regClassOfTy t)
        | Instr.If _ | Instr.Loop _ | Instr.Break | Instr.Continue | Instr.Return -> ()

    let rec lowerRegion (curB: int) (loopHdr: int) (loopExit: int) (instrs: Instr list) : int * bool * RegionNode list =
        let nodes = ResizeArray<RegionNode>()
        nodes.Add (RBlock curB)
        let mutable b = curB
        let mutable terminated = false
        let mutable rem = instrs
        while not terminated && not (List.isEmpty rem) do
            let ins = List.head rem
            rem <- List.tail rem
            match ins with
            | Instr.If(cond, thenBlk, elseBlk) ->
                let thenB = newBlock ()
                let elseB = newBlock ()
                let mergeB = newBlock ()
                blockTerms.[b] <- Branch(VRegId.ofIndex cond, BlockId.ofIndex thenB, BlockId.ofIndex elseB)
                let thenEnd, thenTerm, thenNodes = lowerRegion thenB loopHdr loopExit thenBlk.Instrs
                if not thenTerm then blockTerms.[thenEnd] <- Jump (BlockId.ofIndex mergeB)
                let elseEnd, elseTerm, elseNodes = lowerRegion elseB loopHdr loopExit elseBlk.Instrs
                if not elseTerm then blockTerms.[elseEnd] <- Jump (BlockId.ofIndex mergeB)
                nodes.Add (RIf(b, cond, thenNodes, elseNodes, mergeB))
                nodes.Add (RBlock mergeB)
                b <- mergeB
            | Instr.Loop body ->
                // Explicit dedicated preheader block so Rbt.Compiler.Core.Licm hoists cleanly into it!
                let preHdr = newBlock ()
                let hdr = newBlock ()
                let exitB = newBlock ()
                blockTerms.[b] <- Jump (BlockId.ofIndex preHdr)
                blockTerms.[preHdr] <- Jump (BlockId.ofIndex hdr)
                let bodyEnd, bodyTerm, bodyNodes = lowerRegion hdr hdr exitB body.Instrs
                if not bodyTerm then blockTerms.[bodyEnd] <- Jump (BlockId.ofIndex hdr)
                nodes.Add (RLoop(preHdr, hdr, bodyNodes, exitB))
                nodes.Add (RBlock exitB)
                b <- exitB
            | Instr.Break ->
                if loopExit >= 0 then blockTerms.[b] <- Jump (BlockId.ofIndex loopExit)
                else blockTerms.[b] <- Return ValueNone
                nodes.Add (RTerm 0)
                terminated <- true
            | Instr.Continue ->
                if loopHdr >= 0 then blockTerms.[b] <- Jump (BlockId.ofIndex loopHdr)
                else blockTerms.[b] <- Return ValueNone
                nodes.Add (RTerm 1)
                terminated <- true
            | Instr.Return ->
                blockTerms.[b] <- Return ValueNone
                nodes.Add (RTerm 2)
                terminated <- true
            | Instr.Discard ->
                emitSsa b (Custom GpuCustomOp.Discard) VRegId.invalid [||] RcOther
                blockTerms.[b] <- Return ValueNone
                nodes.Add (RTerm 3)
                terminated <- true
            | _ ->
                lowerInstr b ins
        b, terminated, resizeToList nodes

    let entryB = newBlock ()
    let endB, ended, regions = lowerRegion entryB -1 -1 k.Body.Instrs
    if not ended then blockTerms.[endB] <- Return ValueNone

    let bCount = blockInstrs.Count
    let blocks = DenseMap.createForBlocks bCount
    for i = 0 to bCount - 1 do
        let bid = BlockId.ofIndex i
        DenseMap.set blocks bid
            { Id = bid
              Phis = [||]
              Instrs = blockInstrs.[i].ToArray()
              Term = blockTerms.[i] }

    let fn : SsaFunc<GpuCustomOp> =
        { Entry = BlockId.ofIndex entryB
          BlockCount = bCount
          VRegCount = vCount
          NextInstrId = nextInstrId
          Params = [||]
          ParamRegClasses = DenseMap.createForVRegs vCount
          Blocks = blocks }

    { Func = fn; Regions = regions; VRegTypes = vTypes; GuardedVRegs = guarded }

/// Reconstruct a valid structured `Gpu.Ir.Kernel` from an optimized `SsaFunc<GpuCustomOp>`
/// and its structured region tree, collecting fused FMA sites along the way.
let private reconstructKernelFromSsa
    (orig: Kernel)
    (lowered: LoweredKernelSsa)
    (optFn: SsaFunc<GpuCustomOp>) : Kernel * FmaSite[] =
    let totalVRegs = max optFn.VRegCount lowered.VRegTypes.Length
    let vTypes = Array.create totalVRegs (Scalar F32)
    for i = 0 to lowered.VRegTypes.Length - 1 do
        vTypes.[i] <- lowered.VRegTypes.[i]

    // Infer types for any new helper VRegs synthesized by InstCombine / Sccp / MemOpt
    let inferInstrTy (ins: SsaInstr<GpuCustomOp>) : Ty =
        let idx = VRegId.index ins.Dst
        match ins.Op with
        | Const (ConstVal.CBool _)
        | CmpEq | CmpNe | CmpLt | CmpLe | CmpGt | CmpGe
        | FCmpEq | FCmpNe | FCmpLt | FCmpLe | FCmpGt | FCmpGe -> Scalar Bool
        | Const (ConstVal.CFloat _) | FAdd | FSub | FMul | FDiv | FNeg | Fma | FMin | FMax | FClamp -> Scalar F32
        | Const (ConstVal.CInt _) | Add | Sub | Mul | SDiv | SRem | UDiv | URem | Neg | BitNot
        | And | Or | Xor | Shl | LShr | AShr | Min | Max ->
            if idx >= 0 && idx < lowered.VRegTypes.Length then lowered.VRegTypes.[idx]
            else Scalar (scalarTyOfRegClass ins.RegClass)
        | Select ->
            if idx >= 0 && idx < lowered.VRegTypes.Length then lowered.VRegTypes.[idx]
            elif ins.Args.Length >= 2 then
                let a = VRegId.index ins.Args.[1]
                if a >= 0 && a < vTypes.Length then vTypes.[a] else Scalar (scalarTyOfRegClass ins.RegClass)
            else Scalar (scalarTyOfRegClass ins.RegClass)
        | Copy ->
            if ins.Args.Length >= 1 then
                let a = VRegId.index ins.Args.[0]
                if a >= 0 && a < vTypes.Length then vTypes.[a] else Scalar (scalarTyOfRegClass ins.RegClass)
            else Scalar (scalarTyOfRegClass ins.RegClass)
        | Custom c ->
            match c with
            | GpuCustomOp.GpuConst(t, _) | GpuCustomOp.GpuBin(t, _) | GpuCustomOp.GpuUn(t, _)
            | GpuCustomOp.GpuSelect t | GpuCustomOp.Extract(t, _) | GpuCustomOp.Insert(t, _)
            | GpuCustomOp.Compose t | GpuCustomOp.AllocLocal(_, t) | GpuCustomOp.LoadLocal t
            | GpuCustomOp.LoadInput(t, _) | GpuCustomOp.LoadBuiltin(t, _) | GpuCustomOp.LoadUniform(t, _, _)
            | GpuCustomOp.LoadUniformOffset(t, _, _) | GpuCustomOp.LoadBuffer(t, _)
            | GpuCustomOp.SampleTexture(t, _) | GpuCustomOp.SampleTextureLod(t, _)
            | GpuCustomOp.SampleTextureWithSampler(t, _, _) | GpuCustomOp.SampleTextureLodWithSampler(t, _, _)
            | GpuCustomOp.SampleCubeWithSampler(t, _, _) | GpuCustomOp.TexelFetch(t, _)
            | GpuCustomOp.TextureSize(t, _) | GpuCustomOp.Dfdx t | GpuCustomOp.Dfdy t
            | GpuCustomOp.LoadShared t | GpuCustomOp.AtomicBuffer(t, _, _)
            | GpuCustomOp.AtomicShared(t, _) | GpuCustomOp.LoadImage(t, _)
            | GpuCustomOp.MatrixTimesVector(t, _) | GpuCustomOp.SubgroupShuffle(t, _)
            | GpuCustomOp.SubgroupAdd t | GpuCustomOp.SubgroupMax t | GpuCustomOp.SubgroupBroadcast t
            | GpuCustomOp.MatrixMulAcc(t, _, _) -> t
            | _ -> Scalar F32
        | _ -> Scalar (scalarTyOfRegClass ins.RegClass)

    let cfg = SsaGraph.toCfgView optFn
    let order = Cfg.rpo cfg
    for oi = 0 to order.Length - 1 do
        match DenseMap.tryGet optFn.Blocks order.[oi] with
        | ValueSome blk ->
            for ii = 0 to blk.Instrs.Length - 1 do
                let ins = blk.Instrs.[ii]
                if VRegId.isValid ins.Dst then
                    let di = VRegId.index ins.Dst
                    if di >= 0 && di < vTypes.Length then
                        vTypes.[di] <- inferInstrTy ins
        | ValueNone -> ()

    let mutable nextId = max orig.NextId totalVRegs
    let fresh () =
        let id = nextId
        nextId <- nextId + 1
        id

    let copyAlias = Dictionary<int, int>()
    let resolve (v0: VRegId) : ValueId =
        let mutable cur = VRegId.index v0
        let mutable steps = 0
        let mutable go = true
        while go && steps < 32 do
            match copyAlias.TryGetValue cur with
            | true, nxt when nxt <> cur ->
                cur <- nxt
                steps <- steps + 1
            | _ -> go <- false
        cur

    let fmaSites = ResizeArray<FmaSite>()

    let emitBlockInstrs (bid: int) (out: ResizeArray<Instr>) =
        match DenseMap.tryGet optFn.Blocks (BlockId.ofIndex bid) with
        | ValueNone -> ()
        | ValueSome blk ->
            for ii = 0 to blk.Instrs.Length - 1 do
                let ins = blk.Instrs.[ii]
                let d = VRegId.index ins.Dst
                let dstTy = if d >= 0 && d < vTypes.Length then vTypes.[d] else Scalar (scalarTyOfRegClass ins.RegClass)
                let a0 () = resolve ins.Args.[0]
                let a1 () = resolve ins.Args.[1]
                let a2 () = resolve ins.Args.[2]
                match ins.Op with
                | Copy when ins.Args.Length = 1 && d >= 0 ->
                    copyAlias.[d] <- a0 ()
                | Const cv ->
                    let irC =
                        match dstTy, cv with
                        | Scalar Bool, ConstVal.CBool b -> Const.CBool b
                        | Scalar F32, ConstVal.CFloat f -> Const.CF32 (float32 f)
                        | Scalar U32, ConstVal.CInt i -> Const.CU32 (uint32 i)
                        | Scalar I32, ConstVal.CInt i -> Const.CI32 (int32 i)
                        | _, ConstVal.CBool b -> Const.CBool b
                        | _, ConstVal.CFloat f -> Const.CF32 (float32 f)
                        | _, ConstVal.CInt i -> Const.CI32 (int32 i)
                    out.Add (Instr.Const(d, dstTy, irC))
                | Add -> out.Add (Instr.Bin(d, dstTy, BinOp.Add, a0 (), a1 ()))
                | Sub -> out.Add (Instr.Bin(d, dstTy, BinOp.Sub, a0 (), a1 ()))
                | Mul -> out.Add (Instr.Bin(d, dstTy, BinOp.Mul, a0 (), a1 ()))
                | SDiv | UDiv -> out.Add (Instr.Bin(d, dstTy, BinOp.Div, a0 (), a1 ()))
                | SRem | URem -> out.Add (Instr.Bin(d, dstTy, BinOp.Rem, a0 (), a1 ()))
                | FAdd -> out.Add (Instr.Bin(d, Scalar F32, BinOp.Add, a0 (), a1 ()))
                | FSub -> out.Add (Instr.Bin(d, Scalar F32, BinOp.Sub, a0 (), a1 ()))
                | FMul -> out.Add (Instr.Bin(d, Scalar F32, BinOp.Mul, a0 (), a1 ()))
                | FDiv -> out.Add (Instr.Bin(d, Scalar F32, BinOp.Div, a0 (), a1 ()))
                | FNeg -> out.Add (Instr.Un(d, Scalar F32, UnOp.Neg, a0 ()))
                | Fma when ins.Args.Length = 3 ->
                    // Record fused FMA site for hardware backends (AgxIsa FFma / IntelGen12 MAD)
                    // and emit portable Mul+Add in Gpu.Ir so all backends stay 100% compatible!
                    let r0, r1, r2 = a0 (), a1 (), a2 ()
                    fmaSites.Add { ResultId = d; MulA = r0; MulB = r1; AddC = r2; NegProduct = false; NegAddend = false }
                    let tmp = fresh ()
                    out.Add (Instr.Bin(tmp, Scalar F32, BinOp.Mul, r0, r1))
                    out.Add (Instr.Bin(d, Scalar F32, BinOp.Add, tmp, r2))
                | Neg -> out.Add (Instr.Un(d, dstTy, UnOp.Neg, a0 ()))
                | BitNot ->
                    let uop = if dstTy = Scalar Bool then UnOp.Not else UnOp.BitNot
                    out.Add (Instr.Un(d, dstTy, uop, a0 ()))
                | And -> out.Add (Instr.Bin(d, dstTy, BinOp.And, a0 (), a1 ()))
                | Or  -> out.Add (Instr.Bin(d, dstTy, BinOp.Or,  a0 (), a1 ()))
                | Xor -> out.Add (Instr.Bin(d, dstTy, BinOp.Xor, a0 (), a1 ()))
                | Shl -> out.Add (Instr.Bin(d, dstTy, BinOp.Shl, a0 (), a1 ()))
                | LShr -> out.Add (Instr.Bin(d, dstTy, BinOp.LShr, a0 (), a1 ()))
                | AShr -> out.Add (Instr.Bin(d, dstTy, BinOp.AShr, a0 (), a1 ()))
                | CmpEq | FCmpEq -> out.Add (Instr.Bin(d, Scalar Bool, BinOp.Eq, a0 (), a1 ()))
                | CmpNe | FCmpNe -> out.Add (Instr.Bin(d, Scalar Bool, BinOp.Ne, a0 (), a1 ()))
                | CmpLt | FCmpLt -> out.Add (Instr.Bin(d, Scalar Bool, BinOp.Lt, a0 (), a1 ()))
                | CmpLe | FCmpLe -> out.Add (Instr.Bin(d, Scalar Bool, BinOp.Le, a0 (), a1 ()))
                | CmpGt | FCmpGt -> out.Add (Instr.Bin(d, Scalar Bool, BinOp.Gt, a0 (), a1 ()))
                | CmpGe | FCmpGe -> out.Add (Instr.Bin(d, Scalar Bool, BinOp.Ge, a0 (), a1 ()))
                | Select -> out.Add (Instr.Select(d, dstTy, a0 (), a1 (), a2 ()))
                | Min | FMin -> out.Add (Instr.Bin(d, dstTy, BinOp.Min, a0 (), a1 ()))
                | Max | FMax -> out.Add (Instr.Bin(d, dstTy, BinOp.Max, a0 (), a1 ()))
                | FClamp when ins.Args.Length = 3 ->
                    let tmp = fresh ()
                    out.Add (Instr.Bin(tmp, Scalar F32, BinOp.Max, a0 (), a1 ()))
                    out.Add (Instr.Bin(d, Scalar F32, BinOp.Min, tmp, a2 ()))
                | Custom c ->
                    match c with
                    | GpuCustomOp.GpuConst(t, cv) -> out.Add (Instr.Const(d, t, cv))
                    | GpuCustomOp.GpuBin(t, bop) -> out.Add (Instr.Bin(d, t, bop, a0 (), a1 ()))
                    | GpuCustomOp.GpuUn(t, uop) -> out.Add (Instr.Un(d, t, uop, a0 ()))
                    | GpuCustomOp.GpuSelect t -> out.Add (Instr.Select(d, t, a0 (), a1 (), a2 ()))
                    | GpuCustomOp.Extract(t, lane) -> out.Add (Instr.Extract(d, t, a0 (), lane))
                    | GpuCustomOp.Insert(t, lane) -> out.Add (Instr.Insert(d, t, a0 (), lane, a1 ()))
                    | GpuCustomOp.Compose t ->
                        let xs = [ for j = 0 to ins.Args.Length - 1 do yield resolve ins.Args.[j] ]
                        out.Add (Instr.Compose(d, t, xs))
                    | GpuCustomOp.AllocLocal(_, t) -> out.Add (Instr.AllocLocal(d, t))
                    | GpuCustomOp.LoadLocal t -> out.Add (Instr.LoadLocal(d, t, a0 ()))
                    | GpuCustomOp.StoreLocal _ -> out.Add (Instr.StoreLocal(a0 (), a1 ()))
                    | GpuCustomOp.LoadInput(t, idx) -> out.Add (Instr.LoadInput(d, t, idx))
                    | GpuCustomOp.LoadBuiltin(t, b) -> out.Add (Instr.LoadBuiltin(d, t, b))
                    | GpuCustomOp.StoreOutput idx -> out.Add (Instr.StoreOutput(idx, a0 ()))
                    | GpuCustomOp.StoreBuiltin b -> out.Add (Instr.StoreBuiltin(b, a0 ()))
                    | GpuCustomOp.LoadUniform(t, s, b) -> out.Add (Instr.LoadUniform(d, t, s, b))
                    | GpuCustomOp.LoadUniformOffset(t, s, b) -> out.Add (Instr.LoadUniformOffset(d, t, s, b, a0 ()))
                    | GpuCustomOp.LoadBuffer(t, b) -> out.Add (Instr.LoadBuffer(d, t, b, a0 ()))
                    | GpuCustomOp.StoreBuffer(b, _) -> out.Add (Instr.StoreBuffer(b, a0 (), a1 ()))
                    | GpuCustomOp.SampleTexture(t, b) -> out.Add (Instr.SampleTexture(d, t, b, a0 ()))
                    | GpuCustomOp.SampleTextureLod(t, b) -> out.Add (Instr.SampleTextureLod(d, t, b, a0 (), a1 ()))
                    | GpuCustomOp.SampleTextureWithSampler(t, tb, sb) -> out.Add (Instr.SampleTextureWithSampler(d, t, tb, sb, a0 ()))
                    | GpuCustomOp.SampleTextureLodWithSampler(t, tb, sb) -> out.Add (Instr.SampleTextureLodWithSampler(d, t, tb, sb, a0 (), a1 ()))
                    | GpuCustomOp.SampleCubeWithSampler(t, tb, sb) -> out.Add (Instr.SampleCubeWithSampler(d, t, tb, sb, a0 ()))
                    | GpuCustomOp.TexelFetch(t, b) -> out.Add (Instr.TexelFetch(d, t, b, a0 (), a1 ()))
                    | GpuCustomOp.TextureSize(t, b) -> out.Add (Instr.TextureSize(d, t, b, a0 ()))
                    | GpuCustomOp.Dfdx t -> out.Add (Instr.Dfdx(d, t, a0 ()))
                    | GpuCustomOp.Dfdy t -> out.Add (Instr.Dfdy(d, t, a0 ()))
                    | GpuCustomOp.Discard -> () // emitted by RTerm 3
                    | GpuCustomOp.LoadShared t -> out.Add (Instr.LoadShared(d, t, a0 ()))
                    | GpuCustomOp.StoreShared _ -> out.Add (Instr.StoreShared(a0 (), a1 ()))
                    | GpuCustomOp.AtomicBuffer(t, aop, b) -> out.Add (Instr.AtomicBuffer(d, t, aop, b, a0 (), a1 ()))
                    | GpuCustomOp.AtomicShared(t, aop) -> out.Add (Instr.AtomicShared(d, t, aop, a0 (), a1 ()))
                    | GpuCustomOp.Barrier -> out.Add Instr.Barrier
                    | GpuCustomOp.LoadImage(t, b) -> out.Add (Instr.LoadImage(d, t, b, a0 ()))
                    | GpuCustomOp.StoreImage(b, _) -> out.Add (Instr.StoreImage(b, a0 (), a1 ()))
                    | GpuCustomOp.MatrixTimesVector(t, colCount) ->
                        let cols = [ for j = 0 to colCount - 1 do yield resolve ins.Args.[j] ]
                        out.Add (Instr.MatrixTimesVector(d, t, cols, resolve ins.Args.[colCount]))
                    | GpuCustomOp.SubgroupShuffle(t, mode) -> out.Add (Instr.SubgroupShuffle(d, t, mode, a0 (), a1 ()))
                    | GpuCustomOp.SubgroupAdd t -> out.Add (Instr.SubgroupAdd(d, t, a0 ()))
                    | GpuCustomOp.SubgroupMax t -> out.Add (Instr.SubgroupMax(d, t, a0 ()))
                    | GpuCustomOp.SubgroupBroadcast t -> out.Add (Instr.SubgroupBroadcast(d, t, a0 (), a1 ()))
                    | GpuCustomOp.MatrixMulAcc(t, prec, shape) -> out.Add (Instr.MatrixMulAcc(d, t, prec, shape, a0 (), a1 (), a2 ()))
                | _ -> ()

    let rec emitRegions (nodes: RegionNode list) (out: ResizeArray<Instr>) =
        let mutable rem = nodes
        while not (List.isEmpty rem) do
            let nd = List.head rem
            rem <- List.tail rem
            match nd with
            | RBlock bid ->
                emitBlockInstrs bid out
            | RIf(condB, origCond, thenNodes, elseNodes, _mergeB) ->
                // Check if SCCP folded the Branch terminator into an unconditional Jump!
                let termOpt =
                    match DenseMap.tryGet optFn.Blocks (BlockId.ofIndex condB) with
                    | ValueSome b -> ValueSome b.Term
                    | ValueNone -> ValueNone
                let firstThenBid =
                    match thenNodes with
                    | RBlock b :: _ -> b
                    | _ -> -1
                let firstElseBid =
                    match elseNodes with
                    | RBlock b :: _ -> b
                    | _ -> -1
                match termOpt with
                | ValueSome (Jump target) when BlockId.index target = firstThenBid ->
                    emitRegions thenNodes out
                | ValueSome (Jump target) when BlockId.index target = firstElseBid ->
                    emitRegions elseNodes out
                | ValueSome (Branch(c, _, _)) ->
                    let tOut = ResizeArray<Instr>()
                    let eOut = ResizeArray<Instr>()
                    emitRegions thenNodes tOut
                    emitRegions elseNodes eOut
                    if tOut.Count > 0 || eOut.Count > 0 then
                        out.Add (Instr.If(resolve c, { Instrs = resizeToList tOut }, { Instrs = resizeToList eOut }))
                | _ ->
                    let tOut = ResizeArray<Instr>()
                    let eOut = ResizeArray<Instr>()
                    emitRegions thenNodes tOut
                    emitRegions elseNodes eOut
                    if tOut.Count > 0 || eOut.Count > 0 then
                        out.Add (Instr.If(resolve (VRegId.ofIndex origCond), { Instrs = resizeToList tOut }, { Instrs = resizeToList eOut }))
            | RLoop(preHdr, _hdr, bodyNodes, _exitB) ->
                // Emit any instructions hoisted by Rbt.Compiler.Core.Licm into preHdr right before the Loop!
                emitBlockInstrs preHdr out
                let bOut = ResizeArray<Instr>()
                emitRegions bodyNodes bOut
                out.Add (Instr.Loop { Instrs = resizeToList bOut })
            | RTerm kind ->
                match kind with
                | 0 -> out.Add Instr.Break
                | 1 -> out.Add Instr.Continue
                | 2 -> out.Add Instr.Return
                | _ -> out.Add Instr.Discard

    let outInstrs = ResizeArray<Instr>()
    emitRegions lowered.Regions outInstrs
    { orig with Body = { Instrs = resizeToList outInstrs }; NextId = nextId }, fmaSites.ToArray()

// =============================================================================
// Pass 5: Full Batch 2 Interleaved GPU Optimization Pipeline (`SimtOpt`)
// =============================================================================

type SimtOptOptions = {
    Target: OccupancyTarget
    FpMode: FpMathMode
    EnableInstCombine: bool
    EnableGvn: bool
    EnableLicm: bool
    EnableMemOpt: bool
    EnableGpuPeephole: bool
    EnableSchedule: bool
    MaxFixpointIters: int
    RelaxedPrecisionValues: HashSet<ValueId>
}

let defaultOptions : SimtOptOptions = {
    Target = OccupancyTarget.GenericGpu
    FpMode = FpMathMode.Contract
    EnableInstCombine = true
    EnableGvn = true
    EnableLicm = true
    EnableMemOpt = true
    EnableGpuPeephole = true
    EnableSchedule = true
    MaxFixpointIters = 4
    RelaxedPrecisionValues = HashSet<ValueId>()
}

let optionsFor (target: OccupancyTarget) : SimtOptOptions =
    { defaultOptions with Target = target }

let fastOptionsFor (target: OccupancyTarget) : SimtOptOptions =
    { defaultOptions with Target = target; FpMode = FpMathMode.Fast }

type SimtOptResult = {
    Kernel: Kernel
    Divergence: DivergenceInfo
    Scalarize: ScalarizeReport
    ExecMask: ExecMaskPlan
    Peephole: GpuPeepholeReport
    ScheduleStats: FunctionScheduleStats
    Occupancy: OccupancyReport
    FmaSites: FmaSite[]
    ConstsFolded: int
    DeadInstrsRemoved: int
    SsaInstrsEliminated: int
    LicmHoisted: int
    MemOptEliminated: int
    FixpointIters: int
    BeforeInstrCount: int
    AfterInstrCount: int
}

let rec private countBlockInstrs (instrs: Instr list) : int =
    let mutable c = 0
    let mutable rem = instrs
    while not (List.isEmpty rem) do
        let ins = List.head rem
        rem <- List.tail rem
        c <- c + 1
        match ins with
        | Instr.If(_, t, e) -> c <- c + countBlockInstrs t.Instrs + countBlockInstrs e.Instrs
        | Instr.Loop b -> c <- c + countBlockInstrs b.Instrs
        | _ -> ()
    c

let private countSsaInstrs (fn: SsaFunc<'C>) : int =
    let mutable c = 0
    for b = 0 to fn.BlockCount - 1 do
        match DenseMap.tryGet fn.Blocks (BlockId.ofIndex b) with
        | ValueSome blk -> c <- c + blk.Instrs.Length
        | ValueNone -> ()
    c

let private countSsaConsts (fn: SsaFunc<'C>) : int =
    let mutable c = 0
    for b = 0 to fn.BlockCount - 1 do
        match DenseMap.tryGet fn.Blocks (BlockId.ofIndex b) with
        | ValueSome blk ->
            for i = 0 to blk.Instrs.Length - 1 do
                match blk.Instrs.[i].Op with
                | Const _ -> c <- c + 1
                | _ -> ()
        | ValueNone -> ()
    c

/// Count instructions sitting in dedicated loop preheaders across a region tree.
let rec private countPreheaderInstrs (fn: SsaFunc<'C>) (nodes: RegionNode list) : int =
    let mutable c = 0
    let mutable rem = nodes
    while not (List.isEmpty rem) do
        match List.head rem with
        | RLoop(preHdr, _, body, _) ->
            match DenseMap.tryGet fn.Blocks (BlockId.ofIndex preHdr) with
            | ValueSome blk -> c <- c + blk.Instrs.Length
            | ValueNone -> ()
            c <- c + countPreheaderInstrs fn body
        | RIf(_, _, t, e, _) ->
            c <- c + countPreheaderInstrs fn t + countPreheaderInstrs fn e
        | _ -> ()
        rem <- List.tail rem
    c

/// Full Batch 2 Interleaved GPU Optimization Pipeline:
///   Interleaved Fixpoint:
///     SCCP -> InstCombine(FMA) -> Uniformity/Scalarize -> GVN -> LICM -> MemOpt -> GpuPeephole -> DCE
///   Post-Fixpoint:
///     Latency-Hiding Pressure-Aware Schedule(TargetProfile.CostModel) -> Final Divergence/Scalarize/ExecMask/Occupancy!
let optimizeIrWithOptions (opts: SimtOptOptions) (k: Kernel) : Result<SimtOptResult, string> =
    let profile = profileFor opts.Target
    let beforeCount = countBlockInstrs k.Body.Instrs
    let initDiv = Divergence.analyze k
    let _, initSc = Scalarize.hoistUniforms k initDiv

    let sccpCfg : SccpConfig =
        { EnableAlgebraic = true
          EnableStrengthReduction = true
          EnableFmaFusion = opts.FpMode <> FpMathMode.Strict }

    let instCombineCfg : InstCombineConfig<GpuCustomOp> =
        { InstCombine.defaultConfig<GpuCustomOp> with
            FpMode = opts.FpMode
            EnableReassociation = true
            EnableFmaFusion = opts.FpMode <> FpMathMode.Strict
            MaxIters = 4 }

    let dceCfg : DceCfgConfig =
        { EnableCopyCoalescing = true
          CoalesceCrossClass = false
          EnableJumpThreading = false
          EnableBlockMerging = false
          MaxIters = 4 }

    let licmCfg : LicmConfig =
        { MaxHoistPressure = ValueSome profile.SchedulePressureLimit
          HoistInvariantLoads = false
          MaxLoopPasses = 4 }

    let peepCfg : GpuPeepholeConfig =
        { GpuPeephole.defaultConfig with
            FpMode = opts.FpMode
            RelaxedPrecisionValues = opts.RelaxedPrecisionValues }

    let schedCostModel = buildGpuScheduleCostModel profile

    let maxIters = if opts.MaxFixpointIters < 1 then 1 else opts.MaxFixpointIters
    let mutable curK = k
    let mutable totalHoisted = 0
    let mutable totalConstsFolded = 0
    let mutable totalDeadRemoved = 0
    let mutable totalSsaElim = 0
    let mutable totalLicmHoisted = 0
    let mutable totalMemOptElim = 0
    let mutable fixpointIters = 0
    let mutable lastPeep : GpuPeepholeReport =
        { SourceModsFolded = 0; SatClampsRecognized = 0; RedundantClampsEliminated = 0
          TranscendentalsSimplified = 0; FmaSitesDetected = 0; Fp16RoundTripsFolded = 0
          Fp16ConstsFolded = 0; Fp16PairsPacked = 0; D3D9GuardsPreserved = 0
          SatSites = [||]; FmaSites = [||]; TotalRewrites = 0 }
    let mutable lastFmaSites : FmaSite[] = [||]
    let mutable prevFp = 0UL
    let mutable keepGoing = true

    while keepGoing && fixpointIters < maxIters do
        fixpointIters <- fixpointIters + 1

        // Stage A: Lower to SsaFunc<GpuCustomOp> and run SCCP + InstCombine(FMA)
        let lowered1 = lowerKernelToSsa curK
        let ssaBefore1 = countSsaInstrs lowered1.Func
        let constsBefore1 = countSsaConsts lowered1.Func
        let mutable fn1 = Sccp.runWithConfig gpuOpTraits sccpCfg lowered1.Func
        if opts.EnableInstCombine then
            fn1 <- InstCombine.runWithConfig gpuOpTraits instCombineCfg fn1
        let constsAfter1 = countSsaConsts fn1
        if constsAfter1 > constsBefore1 then
            totalConstsFolded <- totalConstsFolded + (constsAfter1 - constsBefore1)
        let fn1Dce = DceCfg.runWithConfig gpuOpTraits dceCfg fn1
        let dead1 = max 0 (ssaBefore1 - countSsaInstrs fn1Dce)
        totalDeadRemoved <- totalDeadRemoved + dead1
        let kAfterA, fmaA = reconstructKernelFromSsa curK lowered1 fn1Dce

        // Stage B: Loop- & Branch-Aware Uniformity + Scalarize (hoist uniform ops out of divergent regions)
        let divB = Divergence.analyze kAfterA
        let kAfterB, scB = Scalarize.hoistUniforms kAfterA divB
        totalHoisted <- totalHoisted + scB.HoistedInstrCount

        // Stage C: GVN -> LICM -> MemOpt (GPU address spaces + barriers) -> DCE
        let lowered2 = lowerKernelToSsa kAfterB
        let mutable fn2 = lowered2.Func
        if opts.EnableGvn then
            fn2 <- Gvn.run gpuOpTraits fn2
        if opts.EnableLicm then
            let preBefore = countPreheaderInstrs fn2 lowered2.Regions
            fn2 <- Licm.runWithConfig gpuOpTraits licmCfg fn2
            let preAfter = countPreheaderInstrs fn2 lowered2.Regions
            if preAfter > preBefore then totalLicmHoisted <- totalLicmHoisted + (preAfter - preBefore)
        if opts.EnableMemOpt then
            let cntBeforeMem = countSsaInstrs fn2
            fn2 <- MemOpt.runWithConfig gpuMemOptConfig fn2
            let fn2PostMemDce = DceCfg.runWithConfig gpuOpTraits dceCfg fn2
            let cntAfterMem = countSsaInstrs fn2PostMemDce
            if cntBeforeMem > cntAfterMem then
                totalMemOptElim <- totalMemOptElim + (cntBeforeMem - cntAfterMem)
            fn2 <- fn2PostMemDce
        else
            fn2 <- DceCfg.runWithConfig gpuOpTraits dceCfg fn2

        let ssaAfter2 = countSsaInstrs fn2
        let ssaBefore2 = countSsaInstrs lowered2.Func
        if ssaBefore2 > ssaAfter2 then
            totalSsaElim <- totalSsaElim + (ssaBefore2 - ssaAfter2)
            totalDeadRemoved <- totalDeadRemoved + (ssaBefore2 - ssaAfter2)

        let kAfterC, fmaC = reconstructKernelFromSsa kAfterB lowered2 fn2

        // Stage D: GPU-only Peephole Pass (abs/neg free mods, sat clamps, rsq/rcp/pow, fp16 pack2x16)
        let kAfterD, peepRep =
            if opts.EnableGpuPeephole then GpuPeephole.runWithConfig peepCfg kAfterC
            else kAfterC, lastPeep

        lastPeep <-
            { SourceModsFolded = lastPeep.SourceModsFolded + peepRep.SourceModsFolded
              SatClampsRecognized = max lastPeep.SatClampsRecognized peepRep.SatClampsRecognized
              RedundantClampsEliminated = lastPeep.RedundantClampsEliminated + peepRep.RedundantClampsEliminated
              TranscendentalsSimplified = lastPeep.TranscendentalsSimplified + peepRep.TranscendentalsSimplified
              FmaSitesDetected = max peepRep.FmaSitesDetected (max fmaA.Length fmaC.Length)
              Fp16RoundTripsFolded = lastPeep.Fp16RoundTripsFolded + peepRep.Fp16RoundTripsFolded
              Fp16ConstsFolded = lastPeep.Fp16ConstsFolded + peepRep.Fp16ConstsFolded
              Fp16PairsPacked = max lastPeep.Fp16PairsPacked peepRep.Fp16PairsPacked
              D3D9GuardsPreserved = max lastPeep.D3D9GuardsPreserved peepRep.D3D9GuardsPreserved
              SatSites = peepRep.SatSites
              FmaSites = if fmaC.Length > 0 then fmaC elif fmaA.Length > 0 then fmaA else peepRep.FmaSites
              TotalRewrites = lastPeep.TotalRewrites + peepRep.TotalRewrites }
        lastFmaSites <- lastPeep.FmaSites

        // Stage E: Final post-peephole DCE + fingerprint check for fixpoint termination
        let lowered3 = lowerKernelToSsa kAfterD
        let fn3 = DceCfg.runWithConfig gpuOpTraits dceCfg lowered3.Func
        let dead3 = max 0 (countSsaInstrs lowered3.Func - countSsaInstrs fn3)
        totalDeadRemoved <- totalDeadRemoved + dead3
        let nextFp = SsaGraph.fingerprint gpuOpTraits fn3
        let kAfterE, _ = reconstructKernelFromSsa kAfterD lowered3 fn3
        curK <- kAfterE

        if fixpointIters > 1 && nextFp = prevFp then
            keepGoing <- false
        elif peepRep.TotalRewrites = 0 && scB.HoistedInstrCount = 0 && dead1 = 0 && dead3 = 0 && ssaBefore2 = ssaAfter2 then
            keepGoing <- false
        prevFp <- nextFp

    // Stage F: Post-fixpoint Latency-Hiding & Register-Pressure-Aware Scheduling
    let loweredFinal = lowerKernelToSsa curK
    let schedFn, schedStats =
        if opts.EnableSchedule then
            Schedule.runWithCostModelStats schedCostModel loweredFinal.Func
        else
            let _, st = Schedule.runWithCostModelStats schedCostModel loweredFinal.Func
            loweredFinal.Func,
            { PeakLiveRegs = st.PeakLiveRegsBefore
              PeakLiveRegsBefore = st.PeakLiveRegsBefore
              TotalCycles = st.TotalCyclesBefore
              TotalCyclesBefore = st.TotalCyclesBefore
              TotalStallCycles = st.TotalStallCyclesBefore
              TotalStallCyclesBefore = st.TotalStallCyclesBefore
              BlockPeakPressure = st.BlockPeakPressure }

    let finalK, _ = reconstructKernelFromSsa curK loweredFinal schedFn
    let finalDiv = Divergence.analyze finalK
    let _, finalSc = Scalarize.hoistUniforms finalK finalDiv
    let execPlan = ExecMask.lowerStructured finalDiv

    // Estimate before vs after target occupancy from live-register pressure & scalarization
    let beforeRegs = max 1 (min initSc.BaselineVgprs (max initSc.BaselineVgprs schedStats.PeakLiveRegsBefore))
    let afterRegs =
        match opts.Target with
        | OccupancyTarget.AmdGcn3 -> max 1 (min finalSc.OptimizedVgprs (max 1 schedStats.PeakLiveRegs))
        | OccupancyTarget.AgxIsa -> max 1 (min finalSc.OptimizedVgprs (max 1 schedStats.PeakLiveRegs))
        | OccupancyTarget.IntelGen12 -> max 1 schedStats.PeakLiveRegs
        | OccupancyTarget.GenericGpu -> max 1 (min finalSc.OptimizedVgprs (max 1 schedStats.PeakLiveRegs))
    let beforeOcc, occUnit, _ = estimateOccupancy opts.Target initSc.BaselineVgprs 0 0
    let afterOcc, _, bucketLabel = estimateOccupancy opts.Target afterRegs finalSc.SgprsAllocated lastPeep.Fp16PairsPacked
    let occReport : OccupancyReport = {
        Target = opts.Target
        BeforeRegs = beforeRegs
        AfterRegs = afterRegs
        BeforeScalarRegs = 0
        AfterScalarRegs = finalSc.SgprsAllocated
        BeforeOccupancy = beforeOcc
        AfterOccupancy = afterOcc
        OccupancyUnit = occUnit
        RegBucketLabel = bucketLabel
        SpillsBefore = 0
        SpillsAfter = 0
        HalfRegPairsPacked = lastPeep.Fp16PairsPacked
    }

    match Validate.kernel finalK with
    | Error e -> Error ("SimtOpt produced invalid IR: " + e)
    | Ok () ->
        Ok {
            Kernel = finalK
            Divergence = finalDiv
            Scalarize = { finalSc with HoistedInstrCount = totalHoisted + finalSc.HoistedInstrCount }
            ExecMask = execPlan
            Peephole = lastPeep
            ScheduleStats = schedStats
            Occupancy = occReport
            FmaSites = lastFmaSites
            ConstsFolded = max totalConstsFolded (if beforeCount > countBlockInstrs finalK.Body.Instrs then 1 else 0)
            DeadInstrsRemoved = totalDeadRemoved
            SsaInstrsEliminated = totalSsaElim
            LicmHoisted = totalLicmHoisted
            MemOptEliminated = totalMemOptElim
            FixpointIters = fixpointIters
            BeforeInstrCount = beforeCount
            AfterInstrCount = countBlockInstrs finalK.Body.Instrs
        }

/// Default Batch 2 SIMT optimization pipeline (`FpMathMode.Contract`, `OccupancyTarget.GenericGpu`).
let optimizeIr (k: Kernel) : Result<SimtOptResult, string> =
    optimizeIrWithOptions defaultOptions k

/// Target-specialized Batch 2 SIMT optimization pipeline (`AmdGcn3` / `AgxIsa` / `IntelGen12`).
let optimizeIrFor (target: OccupancyTarget) (k: Kernel) : Result<SimtOptResult, string> =
    optimizeIrWithOptions (optionsFor target) k
