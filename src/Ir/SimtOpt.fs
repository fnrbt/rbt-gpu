module Gpu.SimtOpt

// =============================================================================
// Phase 3 — Interleaved GPU SIMT Optimization Passes on Rbt.Compiler.Core
// =============================================================================
// Built directly over Rbt.Compiler.Core (Cfg, Dominators.compute,
// Dominators.computePostDom, Ssa, Opt.constProp, Opt.computeLiveInstrs):
//   1. Divergence.analyze       : Fixed-point SIMT uniformity/divergence dataflow
//                                 (SSA def-use + post-dominator control dependence)
//   2. Scalarize.hoistUniforms  : Hoists pure uniform values out of divergent regions
//                                 & classifies SGPR/uniform vs VGPR register budget
//   3. ExecMask.lowerStructured : Computes exact reconvergence points via
//                                 Dominators.computePostDom & emits structured
//                                 EXEC-mask push/else/pop scopes
//   4. SimtOpt.optimizeIr       : Composable interleaved pipeline combining
//                                 Core.Opt.constProp -> Divergence -> Scalarize ->
//                                 ExecMask -> Core.Opt.computeLiveInstrs (DCE)
//
// 100% pure F#, freestanding (#if RBT clean — compiles into Rbt.Gpu.rbo with 0 undefs).

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Compiler.Core

// --- Helper: IR Value Def/Use & Width Introspection -------------------------

let internal tyComponents (t: Ty) : int =
    match t with
    | Scalar _ -> 1
    | Vec (_, n) -> n
    | Ptr _ -> 2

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
/// (`Dominators.computePostDom`), natural loops, and flat `InstrDefUse` records.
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
    let postDom = Dominators.computePostDom cfg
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
// Pass 1: Divergence.analyze — Fixed-Point SIMT Uniformity / Divergence
// =============================================================================

type DivergenceInfo = {
    IrCfg: IrCfg
    DivergentValues: DenseBitset<VRegId>
    UniformValues: DenseBitset<VRegId>
    DivergentBlocks: DenseBitset<BlockId>
    DivergentBranchBlocks: int[]
    UniformCount: int
    DivergentCount: int
    TotalValues: int
}

module Divergence =

    /// Compute the exact set of blocks control-dependent on a divergent branch
    /// block `br` using `Dominators.computePostDom`: every block reachable from
    /// `br`'s successors before hitting `ipdom = Dominators.idomOf postDom br`.
    let private markControlDependentBlocks (irCfg: IrCfg) (brBlock: int) (divBlocks: DenseBitset<BlockId>) : bool =
        let n = irCfg.Cfg.BlockCount
        let brBid = BlockId.ofIndex brBlock
        let ipdomOpt = DenseMap.tryGet irCfg.PostDom.Idom brBid
        let ipdomIdx =
            match ipdomOpt with
            | ValueSome bid -> BlockId.index bid
            | ValueNone -> n // virtual exit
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
                    // Stop walking once we reach a block that strictly post-dominates the branch
                    if not (Dominators.dominates irCfg.PostDom (BlockId.ofIndex ni) brBid) then
                        visited.[ni] <- 1uy
                        stack.[sp] <- ni
                        sp <- sp + 1
        changed

    /// Run fixed-point SIMT uniformity/divergence analysis on `k` over `Rbt.Compiler.Core`.
    let analyzeWithCfg (irCfg: IrCfg) : DivergenceInfo =
        let vCount = irCfg.VRegCount
        let bCount = irCfg.Cfg.BlockCount
        let divVals = DenseBitset.createForVRegs vCount
        let divBlocks = DenseBitset.createForBlocks bCount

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

        // Fixed-point iteration: SSA def-use + local-slot taint + post-dom control dependence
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

            // 2. Propagate SSA def-use & mutable local-slot writes inside divergent blocks
            for i = 0 to irCfg.FlatInstrs.Length - 1 do
                let r = irCfg.FlatInstrs.[i]
                let inDivBlock = DenseBitset.contains divBlocks (BlockId.ofIndex r.BlockIdx)
                match r.Instr with
                | Instr.StoreLocal(slot, value) ->
                    if inDivBlock || isDiv value then
                        if markDiv slot then changed <- true
                | Instr.SubgroupAdd _ | Instr.SubgroupMax _ ->
                    // Wave-wide reduction produces a uniform result unless executed under divergent EXEC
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

        {
            IrCfg = irCfg
            DivergentValues = divVals
            UniformValues = uniVals
            DivergentBlocks = divBlocks
            DivergentBranchBlocks = divBranchList.ToArray()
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
    BaselineVgprs: int       // total 32-bit register components if all SSA values used VGPRs
    OptimizedVgprs: int      // 32-bit VGPR components needed after scalarizing uniform values
    SgprsAllocated: int      // 32-bit SGPR / uniform register components allocated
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

    /// Hoist pure uniform instructions out of `If` bodies when all their operands
    /// are defined outside the branch, and classify every SSA value into
    /// `UniformSgpr` vs `VectorVgpr` with exact VGPR savings metrics.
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
                        // Note: avoid hoisting Div/Rem out of branches to preserve div-by-zero safety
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

        // Compute register class map and exact VGPR savings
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

    /// Lower control flow using `Dominators.computePostDom` to determine the exact
    /// immediate post-dominator (reconvergence point) of every branch, emitting
    /// `ExecPush`/`ExecElse`/`ExecPop` scopes only for divergent branches while
    /// keeping uniform branches scalar (zero EXEC-mask overhead).
    let lowerStructured (div: DivergenceInfo) : ExecMaskPlan =
        let irCfg = div.IrCfg
        let ops = ResizeArray<ExecOp>()
        let reconvSet = HashSet<int>()
        let mutable maxNest = 0
        let mutable divBrCount = 0
        let mutable uniBrCount = 0

        // Compute nesting depth for each branch via dominance: a divergent branch B2
        // dominated by divergent branch B1 whose reconvergence ipdom(B1) post-dominates B2
        // nests inside B1.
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
                // Nest depth = 1 + number of enclosing divergent branches dominating this branch
                // whose reconvergence point strictly post-dominates this branch.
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
// Pass 4: Interleaved Rbt.Compiler.Core.Opt (ConstProp + DCE) & Pipeline
// =============================================================================

type private ConstFoldVal =
    | CfConst of Ty * Const

let private tryFoldBin (ty: Ty) (op: BinOp) (a: Const) (b: Const) : Const voption =
    match a, b with
    | CI32 x, CI32 y ->
        match op with
        | BinOp.Add -> ValueSome (CI32 (x + y))
        | BinOp.Sub -> ValueSome (CI32 (x - y))
        | BinOp.Mul -> ValueSome (CI32 (x * y))
        | BinOp.Div when y <> 0 && not (x = Int32.MinValue && y = -1) -> ValueSome (CI32 (x / y))
        | BinOp.Rem when y <> 0 && not (x = Int32.MinValue && y = -1) -> ValueSome (CI32 (x % y))
        | BinOp.And -> ValueSome (CI32 (x &&& y))
        | BinOp.Or  -> ValueSome (CI32 (x ||| y))
        | BinOp.Xor -> ValueSome (CI32 (x ^^^ y))
        | BinOp.Shl -> ValueSome (CI32 (x <<< (y &&& 31)))
        | BinOp.AShr -> ValueSome (CI32 (x >>> (y &&& 31)))
        | BinOp.LShr -> ValueSome (CI32 (int32 (uint32 x >>> (y &&& 31))))
        | BinOp.Min -> ValueSome (CI32 (min x y))
        | BinOp.Max -> ValueSome (CI32 (max x y))
        | BinOp.Eq  -> ValueSome (CBool (x = y))
        | BinOp.Ne  -> ValueSome (CBool (x <> y))
        | BinOp.Lt  -> ValueSome (CBool (x < y))
        | BinOp.Le  -> ValueSome (CBool (x <= y))
        | BinOp.Gt  -> ValueSome (CBool (x > y))
        | BinOp.Ge  -> ValueSome (CBool (x >= y))
        | _ -> ValueNone
    | CU32 x, CU32 y ->
        match op with
        | BinOp.Add -> ValueSome (CU32 (x + y))
        | BinOp.Sub -> ValueSome (CU32 (x - y))
        | BinOp.Mul -> ValueSome (CU32 (x * y))
        | BinOp.Div when y <> 0u -> ValueSome (CU32 (x / y))
        | BinOp.Rem when y <> 0u -> ValueSome (CU32 (x % y))
        | BinOp.And -> ValueSome (CU32 (x &&& y))
        | BinOp.Or  -> ValueSome (CU32 (x ||| y))
        | BinOp.Xor -> ValueSome (CU32 (x ^^^ y))
        | BinOp.Shl -> ValueSome (CU32 (x <<< int (y &&& 31u)))
        | BinOp.LShr -> ValueSome (CU32 (x >>> int (y &&& 31u)))
        | BinOp.Min -> ValueSome (CU32 (min x y))
        | BinOp.Max -> ValueSome (CU32 (max x y))
        | BinOp.Eq  -> ValueSome (CBool (x = y))
        | BinOp.Ne  -> ValueSome (CBool (x <> y))
        | BinOp.Lt  -> ValueSome (CBool (x < y))
        | BinOp.Le  -> ValueSome (CBool (x <= y))
        | BinOp.Gt  -> ValueSome (CBool (x > y))
        | BinOp.Ge  -> ValueSome (CBool (x >= y))
        | _ -> ValueNone
    | CF32 x, CF32 y when singleIsFinite x && singleIsFinite y ->
        let okF (r: float32) = if singleIsFinite r then ValueSome (CF32 r) else ValueNone
        match op with
        | BinOp.Add -> okF (x + y)
        | BinOp.Sub -> okF (x - y)
        | BinOp.Mul -> okF (x * y)
        | BinOp.Div when y <> 0.0f -> okF (x / y)
        | BinOp.Min -> ValueSome (CF32 (singleMinNumber x y))
        | BinOp.Max -> ValueSome (CF32 (singleMaxNumber x y))
        | BinOp.Eq  -> ValueSome (CBool (x = y))
        | BinOp.Ne  -> ValueSome (CBool (x <> y))
        | BinOp.Lt  -> ValueSome (CBool (x < y))
        | BinOp.Le  -> ValueSome (CBool (x <= y))
        | BinOp.Gt  -> ValueSome (CBool (x > y))
        | BinOp.Ge  -> ValueSome (CBool (x >= y))
        | _ -> ValueNone
    | CBool x, CBool y ->
        match op with
        | BinOp.And -> ValueSome (CBool (x && y))
        | BinOp.Or  -> ValueSome (CBool (x || y))
        | BinOp.Xor -> ValueSome (CBool (x <> y))
        | BinOp.Eq  -> ValueSome (CBool (x = y))
        | BinOp.Ne  -> ValueSome (CBool (x <> y))
        | _ -> ValueNone
    | _ -> ignore ty; ValueNone

let private tryFoldUn (op: UnOp) (x: Const) : Const voption =
    match op, x with
    | UnOp.Neg, CF32 f when singleIsFinite f -> ValueSome (CF32 (-f))
    | UnOp.Neg, CI32 i when i <> Int32.MinValue -> ValueSome (CI32 (-i))
    | UnOp.Abs, CF32 f when singleIsFinite f -> ValueSome (CF32 (abs f))
    | UnOp.Abs, CI32 i when i <> Int32.MinValue -> ValueSome (CI32 (abs i))
    | UnOp.Not, CBool b -> ValueSome (CBool (not b))
    | UnOp.BitNot, CI32 i -> ValueSome (CI32 (~~~i))
    | UnOp.BitNot, CU32 u -> ValueSome (CU32 (~~~u))
    | UnOp.IToF, CI32 i -> ValueSome (CF32 (float32 i))
    | UnOp.UToF, CU32 u -> ValueSome (CF32 (float32 u))
    | UnOp.FToI, CF32 f when singleIsFinite f && f >= -2147483648.0f && f < 2147483648.0f -> ValueSome (CI32 (int32 f))
    | UnOp.FToU, CF32 f when singleIsFinite f && f >= 0.0f && f < 4294967296.0f -> ValueSome (CU32 (uint32 f))
    | _ -> ValueNone

/// Run `Rbt.Compiler.Core.Opt.constProp` over `Gpu.Ir.Kernel` and rewrite folded
/// instructions into `Instr.Const` (plus fold constant `If` conditions!).
let runConstProp (k: Kernel) : Kernel * int =
    let irCfg = buildIrCfg k
    let flat = irCfg.FlatInstrs
    let defUses = Array.init flat.Length (fun i -> flat.[i].DefUse)
    let initConsts = DenseMap.createForVRegs irCfg.VRegCount
    for i = 0 to flat.Length - 1 do
        match flat.[i].Instr with
        | Instr.Const(v, t, c) -> DenseMap.set initConsts (VRegId.ofIndex v) (CfConst(t, c))
        | _ -> ()

    let tryFold (iid: InstrId) (lookup: VRegId -> ConstFoldVal voption) : ConstFoldVal voption =
        let idx = InstrId.index iid
        if idx < 0 || idx >= flat.Length then ValueNone
        else
            match flat.[idx].Instr with
            | Instr.Bin(_, t, op, a, b) ->
                match lookup (VRegId.ofIndex a), lookup (VRegId.ofIndex b) with
                | ValueSome (CfConst(_, ca)), ValueSome (CfConst(_, cb)) ->
                    match tryFoldBin t op ca cb with
                    | ValueSome c -> ValueSome (CfConst(t, c))
                    | ValueNone -> ValueNone
                | _ -> ValueNone
            | Instr.Un(_, t, op, x) ->
                match lookup (VRegId.ofIndex x) with
                | ValueSome (CfConst(_, cx)) ->
                    match tryFoldUn op cx with
                    | ValueSome c -> ValueSome (CfConst(t, c))
                    | ValueNone -> ValueNone
                | ValueNone -> ValueNone
            | Instr.Select(_, t, c, a, b) ->
                match lookup (VRegId.ofIndex c) with
                | ValueSome (CfConst(_, CBool true)) -> lookup (VRegId.ofIndex a)
                | ValueSome (CfConst(_, CBool false)) -> lookup (VRegId.ofIndex b)
                | _ -> ignore t; ValueNone
            | Instr.Extract(_, t, vecId, lane) ->
                match lookup (VRegId.ofIndex vecId) with
                | ValueSome (CfConst(_, CVec items)) when lane >= 0 && lane < items.Length ->
                    ValueSome (CfConst(t, items.[lane]))
                | _ -> ValueNone
            | _ -> ValueNone

    let folded = Opt.constProp irCfg.VRegCount defUses initConsts tryFold
    let mutable foldedCount = 0

    let rec rewriteBlock (instrs: Instr list) : Instr list =
        let out = ResizeArray<Instr>()
        let mutable rem = instrs
        while not (List.isEmpty rem) do
            let ins = List.head rem
            rem <- List.tail rem
            match ins with
            | Instr.If(cond, thenBlk, elseBlk) ->
                match DenseMap.tryGet folded (VRegId.ofIndex cond) with
                | ValueSome (CfConst(_, CBool true)) ->
                    foldedCount <- foldedCount + 1
                    let mutable ti = rewriteBlock thenBlk.Instrs
                    while not (List.isEmpty ti) do
                        out.Add (List.head ti)
                        ti <- List.tail ti
                | ValueSome (CfConst(_, CBool false)) ->
                    foldedCount <- foldedCount + 1
                    let mutable ei = rewriteBlock elseBlk.Instrs
                    while not (List.isEmpty ei) do
                        out.Add (List.head ei)
                        ei <- List.tail ei
                | _ ->
                    out.Add (Instr.If(cond, { Instrs = rewriteBlock thenBlk.Instrs }, { Instrs = rewriteBlock elseBlk.Instrs }))
            | Instr.Loop body ->
                out.Add (Instr.Loop { Instrs = rewriteBlock body.Instrs })
            | Instr.Const _ ->
                out.Add ins
            | _ ->
                match instrDef ins with
                | ValueSome (struct (v, t)) when not (isSideEffecting ins) ->
                    match DenseMap.tryGet folded (VRegId.ofIndex v) with
                    | ValueSome (CfConst(_, c)) ->
                        foldedCount <- foldedCount + 1
                        out.Add (Instr.Const(v, t, c))
                    | ValueNone -> out.Add ins
                | _ -> out.Add ins
        resizeToList out

    { k with Body = { Instrs = rewriteBlock k.Body.Instrs } }, foldedCount

/// Run `Rbt.Compiler.Core.Opt.computeLiveInstrs` DCE over `Gpu.Ir.Kernel`,
/// removing every dead pure instruction (and unused `AllocLocal` slots).
let runDce (k: Kernel) : Kernel * int =
    let irCfg = buildIrCfg k
    let flat = irCfg.FlatInstrs
    let n = flat.Length
    let defUses = Array.init n (fun i -> flat.[i].DefUse)
    let roots = DenseBitset.createForInstrs n

    // Mark side-effecting instructions as roots; also track which AllocLocal slots are loaded
    let loadedLocals = DenseBitset.createForVRegs irCfg.VRegCount
    for i = 0 to n - 1 do
        match flat.[i].Instr with
        | Instr.LoadLocal(_, _, slot) when slot >= 0 && slot < irCfg.VRegCount ->
            DenseBitset.add loadedLocals (VRegId.ofIndex slot)
        | _ -> ()

    for i = 0 to n - 1 do
        match flat.[i].Instr with
        | Instr.StoreLocal(slot, _) ->
            // Only keep StoreLocal if the local slot is ever read
            if slot >= 0 && slot < irCfg.VRegCount && DenseBitset.contains loadedLocals (VRegId.ofIndex slot) then
                DenseBitset.add roots (InstrId.ofIndex i)
        | ins when isSideEffecting ins ->
            DenseBitset.add roots (InstrId.ofIndex i)
        | _ -> ()

    let live = Opt.computeLiveInstrs n irCfg.VRegCount defUses roots

    // Map each defined ValueId -> whether its defining instruction is live
    let liveVal = DenseBitset.createForVRegs irCfg.VRegCount
    for i = 0 to n - 1 do
        if DenseBitset.contains live (InstrId.ofIndex i) then
            match instrDef flat.[i].Instr with
            | ValueSome (struct (v, _)) when v >= 0 && v < irCfg.VRegCount ->
                DenseBitset.add liveVal (VRegId.ofIndex v)
            | _ -> ()

    let mutable removed = 0
    let rec pruneBlock (instrs: Instr list) : Instr list =
        let out = ResizeArray<Instr>()
        let mutable rem = instrs
        while not (List.isEmpty rem) do
            let ins = List.head rem
            rem <- List.tail rem
            match ins with
            | Instr.If(cond, thenBlk, elseBlk) ->
                let nt = pruneBlock thenBlk.Instrs
                let ne = pruneBlock elseBlk.Instrs
                if List.isEmpty nt && List.isEmpty ne then
                    removed <- removed + 1
                else
                    out.Add (Instr.If(cond, { Instrs = nt }, { Instrs = ne }))
            | Instr.Loop body ->
                out.Add (Instr.Loop { Instrs = pruneBlock body.Instrs })
            | Instr.StoreLocal(slot, _) ->
                if slot >= 0 && slot < irCfg.VRegCount && DenseBitset.contains loadedLocals (VRegId.ofIndex slot) then
                    out.Add ins
                else removed <- removed + 1
            | _ when isSideEffecting ins ->
                out.Add ins
            | _ ->
                match instrDef ins with
                | ValueSome (struct (v, _)) ->
                    if v >= 0 && v < irCfg.VRegCount && DenseBitset.contains liveVal (VRegId.ofIndex v) then
                        out.Add ins
                    else removed <- removed + 1
                | ValueNone -> out.Add ins
        resizeToList out

    { k with Body = { Instrs = pruneBlock k.Body.Instrs } }, removed

// --- Composable Interleaved GPU SIMT Pipeline (`SimtOpt.optimizeIr`) --------

type SimtOptResult = {
    Kernel: Kernel
    Divergence: DivergenceInfo
    Scalarize: ScalarizeReport
    ExecMask: ExecMaskPlan
    ConstsFolded: int
    DeadInstrsRemoved: int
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

/// Composable interleaved GPU SIMT optimization pipeline on `Rbt.Compiler.Core`:
///   1. `Rbt.Compiler.Core.Opt.constProp` (sparse constant propagation + constant branch folding)
///   2. `Divergence.analyze` (fixed-point SIMT uniformity/divergence with `Dominators.computePostDom`)
///   3. `Scalarize.hoistUniforms` (hoist uniform ops out of divergent branches + SGPR/VGPR budget)
///   4. `Rbt.Compiler.Core.Opt.computeLiveInstrs` (worklist DCE)
///   5. Final `Divergence.analyze` + `Scalarize` report + `ExecMask.lowerStructured` reconvergence plan!
let optimizeIr (k: Kernel) : Result<SimtOptResult, string> =
    let beforeCount = countBlockInstrs k.Body.Instrs
    // Stage 1: Core.Opt.constProp
    let k1, folded1 = runConstProp k
    // Stage 2: Initial Divergence analysis
    let div1 = Divergence.analyze k1
    // Stage 3: Scalarize + hoist uniform expressions out of divergent branches
    let k2, sc1 = Scalarize.hoistUniforms k1 div1
    // Stage 4: Core.Opt.computeLiveInstrs DCE (run twice if constProp exposed more dead defs)
    let k3, dead1 = runDce k2
    let k4, folded2 = runConstProp k3
    let k5, dead2 = runDce k4
    // Stage 5: Final post-optimization Divergence + Scalarize budget + PostDom ExecMask plan
    let finalDiv = Divergence.analyze k5
    let _, finalSc = Scalarize.hoistUniforms k5 finalDiv
    let execPlan = ExecMask.lowerStructured finalDiv
    match Validate.kernel k5 with
    | Error e -> Error ("SimtOpt produced invalid IR: " + e)
    | Ok () ->
        Ok {
            Kernel = k5
            Divergence = finalDiv
            Scalarize = { finalSc with HoistedInstrCount = sc1.HoistedInstrCount + finalSc.HoistedInstrCount }
            ExecMask = execPlan
            ConstsFolded = folded1 + folded2
            DeadInstrsRemoved = dead1 + dead2
            BeforeInstrCount = beforeCount
            AfterInstrCount = countBlockInstrs k5.Body.Instrs
        }
