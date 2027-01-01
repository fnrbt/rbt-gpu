module Gpu.GpuPeephole

// =============================================================================
// Batch 2 — GPU-Only Peephole Optimization Pass (`GpuPeephole`)
// =============================================================================
// Target-aware GPU-specific algebraic & hardware-modifier optimizations:
//   1. Free source modifiers:
//        abs(abs(x)) -> abs(x), abs(neg(x)) -> abs(x), neg(neg(x)) -> x,
//        mul(x, -1.0) -> neg(x), mul(neg(x), neg(y)) -> mul(x, y),
//        add(x, neg(y)) -> sub(x, y), sub(x, neg(y)) -> add(x, y).
//   2. Free destination `sat` clamping:
//        min(max(x, 0.0), 1.0) / max(min(x, 1.0), 0.0) / D3D9 guarded sat
//        recognized & annotated; redundant clamps (sat(sat(x)), min(sat,1),
//        max(sat,0)) eliminated while preserving D3D9 NaN->0 semantics.
//   3. `mad`/`fma` & GPU reciprocal/transcendental idioms:
//        1.0 / sqrt(x) -> rsqrt(x), pow(x, 2.0) -> mul(x, x),
//        pow(x, 0.5) -> sqrt(x), pow(x, -0.5) -> rsqrt(x),
//        pow(2.0, x) -> exp2(x), 1.0 / x -> rcp(x) (Fast),
//        strictly preserving D3D9 guarded rcp/rsq/log2/pow zero-checks!
//   4. `fp16` / half-precision vector packing (`pack2x16` / mediump pairs):
//        exact pure-F# IEEE-754 binary16 constant fold, round-trip folding
//        (`pack2x16(unpack2x16(u)) -> u`, `unpack2x16(pack2x16(v)) -> v`),
//        and mediump pair packing telemetry for AGX half-register occupancy.
//
// 100% pure F#, freestanding (#if RBT clean, compiles into Rbt.Gpu.rbo with 0 undefs).

open System
open System.Collections.Generic
open Rbt.Compiler.Core
open Gpu.Ir
open Gpu.RbtCompat

// -----------------------------------------------------------------------------
// Pure-F# IEEE-754 binary32 <-> binary16 (FP16) Conversion (#if RBT clean)
// -----------------------------------------------------------------------------

module HalfFloat =
    let f32ToF16Bits (x: float32) : uint16 =
        let bits = singleToUInt32Bits x
        let sign = uint16 ((bits >>> 16) &&& 0x8000u)
        let exp = int ((bits >>> 23) &&& 0xFFu)
        let mant = bits &&& 0x7FFFFFu
        if exp = 0xFF then
            if mant = 0u then sign ||| 0x7C00us
            else sign ||| 0x7E00us ||| uint16 (mant >>> 13)
        else
            let hExp = exp - 127 + 15
            if hExp >= 31 then
                sign ||| 0x7C00us
            elif hExp <= 0 then
                if hExp < -10 then sign
                else
                    let m = (0x800000u ||| mant) >>> (14 - hExp)
                    sign ||| uint16 m
            else
                // Round-to-nearest-even
                let roundBit = (mant >>> 12) &&& 1u
                let sticky = if (mant &&& 0xFFFu) <> 0u then 1u else 0u
                let q = mant >>> 13
                let rounded =
                    if roundBit = 1u && (sticky = 1u || (q &&& 1u) = 1u) then q + 1u
                    else q
                if rounded >= 0x400u then
                    let nextExp = hExp + 1
                    if nextExp >= 31 then sign ||| 0x7C00us
                    else sign ||| uint16 (nextExp <<< 10)
                else
                    sign ||| uint16 (hExp <<< 10) ||| uint16 rounded

    let f16BitsToF32 (h: uint16) : float32 =
        let sign = uint32 (h &&& 0x8000us) <<< 16
        let exp = int ((h >>> 10) &&& 0x1Fus)
        let mant = uint32 (h &&& 0x3FFus)
        let bits =
            if exp = 0 then
                if mant = 0u then sign
                else
                    let mutable m = mant
                    let mutable e = 127 - 14
                    while (m &&& 0x400u) = 0u do
                        m <- m <<< 1
                        e <- e - 1
                    sign ||| (uint32 e <<< 23) ||| ((m &&& 0x3FFu) <<< 13)
            elif exp = 31 then
                if mant = 0u then sign ||| 0x7F800000u
                else sign ||| 0x7FC00000u ||| (mant <<< 13)
            else
                sign ||| (uint32 (exp - 15 + 127) <<< 23) ||| (mant <<< 13)
        int32BitsToSingle (int32 bits)

    let packHalf2x16 (a: float32) (b: float32) : uint32 =
        uint32 (f32ToF16Bits a) ||| (uint32 (f32ToF16Bits b) <<< 16)

    let unpackHalf2x16 (u: uint32) : float32 * float32 =
        let lo = uint16 (u &&& 0xFFFFu)
        let hi = uint16 ((u >>> 16) &&& 0xFFFFu)
        f16BitsToF32 lo, f16BitsToF32 hi

// -----------------------------------------------------------------------------
// Peephole Configuration & Telemetry
// -----------------------------------------------------------------------------

[<Struct>]
type FmaSite = {
    ResultId: ValueId
    MulA: ValueId
    MulB: ValueId
    AddC: ValueId
    NegProduct: bool
    NegAddend: bool
}

[<Struct>]
type SatSite = {
    ClampResultId: ValueId
    InnerValueId: ValueId
    IsD3D9Guarded: bool
}

type GpuPeepholeConfig = {
    FpMode: FpMathMode
    EnableFreeSourceMods: bool
    EnableSatRecognition: bool
    EnableTranscendentalIdioms: bool
    EnableFp16Packing: bool
    /// Optional set of SSA value IDs tagged as mediump / relaxed-precision (fp16-eligible).
    RelaxedPrecisionValues: HashSet<ValueId>
}

let defaultConfig : GpuPeepholeConfig = {
    FpMode = FpMathMode.Contract
    EnableFreeSourceMods = true
    EnableSatRecognition = true
    EnableTranscendentalIdioms = true
    EnableFp16Packing = true
    RelaxedPrecisionValues = HashSet<ValueId>()
}

let fastConfig : GpuPeepholeConfig = {
    defaultConfig with
        FpMode = FpMathMode.Fast
}

let strictConfig : GpuPeepholeConfig = {
    defaultConfig with
        FpMode = FpMathMode.Strict
}

type GpuPeepholeReport = {
    SourceModsFolded: int
    SatClampsRecognized: int
    RedundantClampsEliminated: int
    TranscendentalsSimplified: int
    FmaSitesDetected: int
    Fp16RoundTripsFolded: int
    Fp16ConstsFolded: int
    Fp16PairsPacked: int
    D3D9GuardsPreserved: int
    SatSites: SatSite[]
    FmaSites: FmaSite[]
    TotalRewrites: int
}

// -----------------------------------------------------------------------------
// Pattern Helpers
// -----------------------------------------------------------------------------

let private isF32Const (f32Consts: Dictionary<ValueId, float32>) (v: ValueId) (expected: float32) : bool =
    match f32Consts.TryGetValue v with
    | true, f ->
        singleIsFinite f && f = expected && (expected <> 0.0f || (singleToUInt32Bits f &&& 0x80000000u) = 0u)
    | false, _ -> false

let private isF32Zero (f32Consts: Dictionary<ValueId, float32>) (v: ValueId) : bool =
    match f32Consts.TryGetValue v with
    | true, f -> f = 0.0f
    | false, _ -> false

let private isF32AnyConst (f32Consts: Dictionary<ValueId, float32>) (v: ValueId) : float32 voption =
    match f32Consts.TryGetValue v with
    | true, f when singleIsFinite f -> ValueSome f
    | _ -> ValueNone

let private isD3D9Sentinel (f32Consts: Dictionary<ValueId, float32>) (v: ValueId) : bool =
    match f32Consts.TryGetValue v with
    | true, f -> f = Single.MaxValue || f = Single.MinValue
    | false, _ -> false

/// Run the GPU-specific peephole optimization pass on `Gpu.Ir.Kernel`.
/// Strictly preserves D3D9 guarded math (`rcp`/`rsq`/`log2`/`pow` zero guards)
/// and strict IEEE-754 semantics when `cfg.FpMode = FpMathMode.Strict`.
let runWithConfig (cfg: GpuPeepholeConfig) (k: Kernel) : Kernel * GpuPeepholeReport =
    let allowContract = cfg.FpMode = FpMathMode.Contract || cfg.FpMode = FpMathMode.Fast
    let allowFast = cfg.FpMode = FpMathMode.Fast

    let f32Consts = Dictionary<ValueId, float32>()
    let u32Consts = Dictionary<ValueId, uint32>()
    let defs = Dictionary<ValueId, Instr>()
    let aliases = Dictionary<ValueId, ValueId>()
    let satValues = HashSet<ValueId>()
    let satSites = ResizeArray<SatSite>()
    let fmaSites = ResizeArray<FmaSite>()
    let guardedMathIds = HashSet<ValueId>()
    let fp16PairCandidates = HashSet<ValueId>()

    let mutable srcModsFolded = 0
    let mutable satRecognized = 0
    let mutable redundantClamps = 0
    let mutable transSimplified = 0
    let mutable fp16RoundTrips = 0
    let mutable fp16Consts = 0
    let mutable d3d9GuardsPreserved = 0

    // Pre-pass: collect definitions, scalar constants, and identify D3D9 guarded math patterns
    // so we NEVER break `Select(Eq(x, 0.0f), +/-FLT_MAX, Rcp/Rsqrt/Log2(x))` or `Select(Eq(y, 0.0f), 1.0f, pow)`.
    let rec collectDefs (instrs: Instr list) =
        let mutable rem = instrs
        while not (List.isEmpty rem) do
            let ins = List.head rem
            rem <- List.tail rem
            match ins with
            | Instr.Const(v, _, Const.CF32 f) ->
                f32Consts.[v] <- f
                defs.[v] <- ins
            | Instr.Const(v, _, Const.CU32 u) ->
                u32Consts.[v] <- u
                defs.[v] <- ins
            | Instr.Const(v, _, _)
            | Instr.Bin(v, _, _, _, _)
            | Instr.Un(v, _, _, _)
            | Instr.Extract(v, _, _, _)
            | Instr.Insert(v, _, _, _, _)
            | Instr.Compose(v, _, _)
            | Instr.Select(v, _, _, _, _)
            | Instr.AllocLocal(v, _)
            | Instr.LoadLocal(v, _, _)
            | Instr.LoadInput(v, _, _)
            | Instr.LoadBuiltin(v, _, _)
            | Instr.LoadUniform(v, _, _, _)
            | Instr.LoadUniformOffset(v, _, _, _, _)
            | Instr.LoadBuffer(v, _, _, _)
            | Instr.SampleTexture(v, _, _, _)
            | Instr.SampleTextureLod(v, _, _, _, _)
            | Instr.SampleTextureWithSampler(v, _, _, _, _)
            | Instr.SampleTextureLodWithSampler(v, _, _, _, _, _)
            | Instr.SampleCubeWithSampler(v, _, _, _, _)
            | Instr.TexelFetch(v, _, _, _, _)
            | Instr.TextureSize(v, _, _, _)
            | Instr.Dfdx(v, _, _)
            | Instr.Dfdy(v, _, _)
            | Instr.LoadShared(v, _, _)
            | Instr.AtomicBuffer(v, _, _, _, _, _)
            | Instr.AtomicShared(v, _, _, _, _)
            | Instr.LoadImage(v, _, _, _)
            | Instr.MatrixTimesVector(v, _, _, _)
            | Instr.SubgroupShuffle(v, _, _, _, _)
            | Instr.SubgroupAdd(v, _, _)
            | Instr.SubgroupMax(v, _, _)
            | Instr.SubgroupBroadcast(v, _, _, _)
            | Instr.MatrixMulAcc(v, _, _, _, _, _, _) ->
                defs.[v] <- ins
            | Instr.If(_, t, e) ->
                collectDefs t.Instrs
                collectDefs e.Instrs
            | Instr.Loop b ->
                collectDefs b.Instrs
            | _ -> ()

    collectDefs k.Body.Instrs

    // Detect D3D9 guarded rcp/rsq/log2/pow & guarded saturate patterns
    let rec markD3D9Guards (instrs: Instr list) =
        let mutable rem = instrs
        while not (List.isEmpty rem) do
            let ins = List.head rem
            rem <- List.tail rem
            match ins with
            | Instr.Select(v, Scalar F32, cond, tVal, fVal) ->
                match defs.TryGetValue cond with
                | true, Instr.Bin(_, Scalar Bool, BinOp.Eq, a, b) when isF32Zero f32Consts a || isF32Zero f32Consts b ->
                    if isD3D9Sentinel f32Consts tVal || isF32Const f32Consts tVal 1.0f then
                        guardedMathIds.Add v |> ignore
                        guardedMathIds.Add fVal |> ignore
                        d3d9GuardsPreserved <- d3d9GuardsPreserved + 1
                | true, Instr.Bin(_, Scalar Bool, BinOp.Ge, x, z) when isF32Zero f32Consts z && isF32Zero f32Consts fVal ->
                    // D3D9 NaN-safe saturate: Select(Ge(x, 0.0), Min(x, 1.0), 0.0)
                    match defs.TryGetValue tVal with
                    | true, Instr.Bin(_, Scalar F32, BinOp.Min, mx, my)
                        when (mx = x && isF32Const f32Consts my 1.0f) || (my = x && isF32Const f32Consts mx 1.0f) ->
                        guardedMathIds.Add v |> ignore
                        guardedMathIds.Add tVal |> ignore
                        if cfg.EnableSatRecognition then
                            satValues.Add v |> ignore
                            satSites.Add { ClampResultId = v; InnerValueId = x; IsD3D9Guarded = true }
                            satRecognized <- satRecognized + 1
                    | _ -> ()
                | _ -> ()
            | Instr.Un(v, Scalar F32, (UnOp.Rcp | UnOp.Rsqrt | UnOp.Log2), arg) ->
                // Crysis v5 D3D9 epsilon-guarded safeRecip / rsqrt / log2 / nrm:
                //   Rcp/Rsqrt/Log2(Select(Ge(ax, eps), ..., ...)) where 0 < eps <= 1e-4f
                match defs.TryGetValue arg with
                | true, Instr.Select(_, Scalar F32, cond, _, _) ->
                    match defs.TryGetValue cond with
                    | true, Instr.Bin(_, Scalar Bool, BinOp.Ge, _, epsVal) ->
                        match isF32AnyConst f32Consts epsVal with
                        | ValueSome eps when eps > 0.0f && eps <= 1e-4f ->
                            guardedMathIds.Add v |> ignore
                            guardedMathIds.Add arg |> ignore
                            d3d9GuardsPreserved <- d3d9GuardsPreserved + 1
                        | _ -> ()
                    | _ -> ()
                | _ -> ()
            | Instr.If(_, t, e) ->
                markD3D9Guards t.Instrs
                markD3D9Guards e.Instrs
            | Instr.Loop b ->
                markD3D9Guards b.Instrs
            | _ -> ()

    markD3D9Guards k.Body.Instrs

    let resolve (v0: ValueId) : ValueId =
        let mutable cur = v0
        let mutable steps = 0
        let mutable go = true
        while go && steps < 32 do
            match aliases.TryGetValue cur with
            | true, nxt when nxt <> cur ->
                cur <- nxt
                steps <- steps + 1
            | _ -> go <- false
        cur

    let lookupDef (v: ValueId) : Instr voption =
        let rv = resolve v
        match defs.TryGetValue rv with
        | true, ins -> ValueSome ins
        | false, _ -> ValueNone

    let tryF32Const (v: ValueId) : float32 voption =
        isF32AnyConst f32Consts (resolve v)

    let tryU32Const (v: ValueId) : uint32 voption =
        match u32Consts.TryGetValue (resolve v) with
        | true, u -> ValueSome u
        | false, _ -> ValueNone

    let isSatVal (v: ValueId) : bool =
        satValues.Contains (resolve v)

    let isRelaxed (v: ValueId) : bool =
        let rv = resolve v
        cfg.RelaxedPrecisionValues.Contains rv || fp16PairCandidates.Contains rv

    let rec rewriteBlock (instrs: Instr list) : Instr list =
        let out = ResizeArray<Instr>()
        let emit (ins: Instr) =
            out.Add ins
            match ins with
            | Instr.Const(v, _, Const.CF32 f) -> f32Consts.[v] <- f; defs.[v] <- ins
            | Instr.Const(v, _, Const.CU32 u) -> u32Consts.[v] <- u; defs.[v] <- ins
            | Instr.Bin(v, _, _, _, _)
            | Instr.Un(v, _, _, _)
            | Instr.Extract(v, _, _, _)
            | Instr.Insert(v, _, _, _, _)
            | Instr.Compose(v, _, _)
            | Instr.Select(v, _, _, _, _) -> defs.[v] <- ins
            | _ -> ()

        let mutable rem = instrs
        while not (List.isEmpty rem) do
            let rawIns = List.head rem
            rem <- List.tail rem
            let ins =
                match rawIns with
                | Instr.If _ | Instr.Loop _ -> rawIns
                | _ -> Optimize.mapInstr resolve rawIns

            match ins with
            | Instr.If(c, t, e) ->
                let c' = resolve c
                let t' = { Instrs = rewriteBlock t.Instrs }
                let e' = { Instrs = rewriteBlock e.Instrs }
                out.Add (Instr.If(c', t', e'))
            | Instr.Loop body ->
                let b' = { Instrs = rewriteBlock body.Instrs }
                out.Add (Instr.Loop b')

            // --- 1. Unary GPU peepholes (abs/neg free modifiers + fp16 pack/unpack) ---
            | Instr.Un(v, t, op, x) ->
                let rx = resolve x
                let mutable handled = false
                if cfg.EnableFreeSourceMods && not (guardedMathIds.Contains v) then
                    match op, lookupDef rx with
                    | UnOp.Abs, ValueSome (Instr.Un(_, _, UnOp.Abs, _)) ->
                        // abs(abs(x)) -> abs(x)
                        aliases.[v] <- rx
                        srcModsFolded <- srcModsFolded + 1
                        handled <- true
                    | UnOp.Abs, ValueSome (Instr.Un(_, _, UnOp.Neg, inner)) ->
                        // abs(neg(x)) -> abs(x)
                        emit (Instr.Un(v, t, UnOp.Abs, resolve inner))
                        srcModsFolded <- srcModsFolded + 1
                        handled <- true
                    | UnOp.Neg, ValueSome (Instr.Un(_, _, UnOp.Neg, inner)) ->
                        // neg(neg(x)) -> x
                        aliases.[v] <- resolve inner
                        srcModsFolded <- srcModsFolded + 1
                        handled <- true
                    | UnOp.Rcp, ValueSome (Instr.Un(_, _, UnOp.Rcp, inner)) when allowFast && not (guardedMathIds.Contains rx) ->
                        // rcp(rcp(x)) -> x (Fast)
                        aliases.[v] <- resolve inner
                        transSimplified <- transSimplified + 1
                        handled <- true
                    | _ -> ()

                if not handled && cfg.EnableFp16Packing then
                    match op with
                    | UnOp.PackHalf2x16 ->
                        fp16PairCandidates.Add v |> ignore
                        match lookupDef rx with
                        | ValueSome (Instr.Un(_, _, UnOp.UnpackHalf2x16, origU)) ->
                            // pack2x16(unpack2x16(u)) -> u (exact!)
                            aliases.[v] <- resolve origU
                            fp16RoundTrips <- fp16RoundTrips + 1
                            handled <- true
                        | ValueSome (Instr.Compose(_, _, [ a; b ])) ->
                            fp16PairCandidates.Add (resolve a) |> ignore
                            fp16PairCandidates.Add (resolve b) |> ignore
                            match tryF32Const a, tryF32Const b with
                            | ValueSome fa, ValueSome fb ->
                                let packed = HalfFloat.packHalf2x16 fa fb
                                emit (Instr.Const(v, Scalar U32, Const.CU32 packed))
                                fp16Consts <- fp16Consts + 1
                                handled <- true
                            | _ -> ()
                        | _ -> ()
                    | UnOp.UnpackHalf2x16 ->
                        fp16PairCandidates.Add v |> ignore
                        match lookupDef rx with
                        | ValueSome (Instr.Un(_, _, UnOp.PackHalf2x16, origVec)) when allowFast || isRelaxed origVec ->
                            // unpack2x16(pack2x16(v)) -> v (Fast / mediump)
                            aliases.[v] <- resolve origVec
                            fp16RoundTrips <- fp16RoundTrips + 1
                            handled <- true
                        | _ ->
                            match tryU32Const rx with
                            | ValueSome u ->
                                let f0, f1 = HalfFloat.unpackHalf2x16 u
                                emit (Instr.Const(v, Vec(F32, 2), Const.CVec [ Const.CF32 f0; Const.CF32 f1 ]))
                                fp16Consts <- fp16Consts + 1
                                handled <- true
                            | ValueNone -> ()
                    | _ -> ()

                if not handled then
                    emit ins

            // --- 2. Binary GPU peepholes (source mods, sat clamps, rsq/rcp/pow, FMA) ---
            | Instr.Bin(v, t, op, a, b) when (t = Scalar F32 || (match t with Vec(F32, _) -> true | _ -> false)) ->
                let ra = resolve a
                let rb = resolve b
                let isScalarF32 = (t = Scalar F32)
                let isGuarded = guardedMathIds.Contains v
                let mutable handled = false

                // 2a. Free source modifiers on Mul / Add / Sub
                if cfg.EnableFreeSourceMods && not isGuarded then
                    match op with
                    | BinOp.Mul when isScalarF32 ->
                        if isF32Const f32Consts rb -1.0f then
                            // mul(x, -1.0) -> neg(x)
                            emit (Instr.Un(v, t, UnOp.Neg, ra))
                            srcModsFolded <- srcModsFolded + 1
                            handled <- true
                        elif isF32Const f32Consts ra -1.0f then
                            // mul(-1.0, x) -> neg(x)
                            emit (Instr.Un(v, t, UnOp.Neg, rb))
                            srcModsFolded <- srcModsFolded + 1
                            handled <- true
                        else
                            match lookupDef ra, lookupDef rb with
                            | ValueSome (Instr.Un(_, _, UnOp.Neg, ia)), ValueSome (Instr.Un(_, _, UnOp.Neg, ib)) when allowContract ->
                                // mul(neg(a), neg(b)) -> mul(a, b)
                                emit (Instr.Bin(v, t, BinOp.Mul, resolve ia, resolve ib))
                                srcModsFolded <- srcModsFolded + 1
                                handled <- true
                            | ValueSome (Instr.Un(_, _, UnOp.Rsqrt, ia)), ValueSome (Instr.Un(_, _, UnOp.Rsqrt, ib))
                                when allowFast && resolve ia = resolve ib && not (guardedMathIds.Contains ra) ->
                                // rsqrt(x) * rsqrt(x) -> rcp(x)
                                emit (Instr.Un(v, t, UnOp.Rcp, resolve ia))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            | _ -> ()
                    | BinOp.Add when allowContract ->
                        match lookupDef rb with
                        | ValueSome (Instr.Un(_, _, UnOp.Neg, ib)) ->
                            // add(a, neg(b)) -> sub(a, b)
                            emit (Instr.Bin(v, t, BinOp.Sub, ra, resolve ib))
                            srcModsFolded <- srcModsFolded + 1
                            handled <- true
                        | _ ->
                            match lookupDef ra with
                            | ValueSome (Instr.Un(_, _, UnOp.Neg, ia)) ->
                                // add(neg(a), b) -> sub(b, a)
                                emit (Instr.Bin(v, t, BinOp.Sub, rb, resolve ia))
                                srcModsFolded <- srcModsFolded + 1
                                handled <- true
                            | _ -> ()
                    | BinOp.Sub when allowContract ->
                        match lookupDef rb with
                        | ValueSome (Instr.Un(_, _, UnOp.Neg, ib)) ->
                            // sub(a, neg(b)) -> add(a, b)
                            emit (Instr.Bin(v, t, BinOp.Add, ra, resolve ib))
                            srcModsFolded <- srcModsFolded + 1
                            handled <- true
                        | _ -> ()
                    | _ -> ()

                // 2b. Free destination `sat` clamping recognition & redundant clamp elimination
                if not handled && cfg.EnableSatRecognition && isScalarF32 && not isGuarded then
                    match op with
                    | BinOp.Min ->
                        let tryMinOne (x: ValueId) (oneCand: ValueId) =
                            if isF32Const f32Consts oneCand 1.0f then
                                if isSatVal x then
                                    // min(sat(y), 1.0) -> sat(y)
                                    aliases.[v] <- x
                                    redundantClamps <- redundantClamps + 1
                                    true
                                else
                                    match lookupDef x with
                                    | ValueSome (Instr.Bin(_, Scalar F32, BinOp.Max, ma, mb))
                                        when isF32Zero f32Consts ma || isF32Zero f32Consts mb ->
                                        let inner = if isF32Zero f32Consts ma then resolve mb else resolve ma
                                        if isSatVal inner then
                                            // min(max(sat(y), 0.0), 1.0) -> sat(y)
                                            aliases.[v] <- inner
                                            redundantClamps <- redundantClamps + 1
                                            true
                                        else
                                            // Recognized canonical sat(inner) = min(max(inner, 0.0), 1.0)!
                                            emit (Instr.Bin(v, t, BinOp.Min, ra, rb))
                                            satValues.Add v |> ignore
                                            satSites.Add { ClampResultId = v; InnerValueId = inner; IsD3D9Guarded = false }
                                            satRecognized <- satRecognized + 1
                                            true
                                    | _ -> false
                            else false
                        if tryMinOne ra rb || tryMinOne rb ra then
                            handled <- true
                    | BinOp.Max ->
                        let tryMaxZero (x: ValueId) (zeroCand: ValueId) =
                            if isF32Zero f32Consts zeroCand then
                                if isSatVal x then
                                    // max(sat(y), 0.0) -> sat(y)
                                    aliases.[v] <- x
                                    redundantClamps <- redundantClamps + 1
                                    true
                                else
                                    match lookupDef x with
                                    | ValueSome (Instr.Bin(_, Scalar F32, BinOp.Min, ma, mb))
                                        when isF32Const f32Consts ma 1.0f || isF32Const f32Consts mb 1.0f ->
                                        let inner = if isF32Const f32Consts ma 1.0f then resolve mb else resolve ma
                                        if isSatVal inner then
                                            // max(min(sat(y), 1.0), 0.0) -> sat(y)
                                            aliases.[v] <- inner
                                            redundantClamps <- redundantClamps + 1
                                            true
                                        else
                                            // Recognized canonical sat(inner) = max(min(inner, 1.0), 0.0)!
                                            emit (Instr.Bin(v, t, BinOp.Max, ra, rb))
                                            satValues.Add v |> ignore
                                            satSites.Add { ClampResultId = v; InnerValueId = inner; IsD3D9Guarded = false }
                                            satRecognized <- satRecognized + 1
                                            true
                                    | _ -> false
                            else false
                        if tryMaxZero ra rb || tryMaxZero rb ra then
                            handled <- true
                    | _ -> ()

                // 2c. GPU Reciprocal & Transcendental idioms (Contract / Fast; D3D9 guard safe!)
                if not handled && cfg.EnableTranscendentalIdioms && isScalarF32 && not isGuarded then
                    match op with
                    | BinOp.Div ->
                        if isF32Const f32Consts ra 1.0f then
                            match lookupDef rb with
                            | ValueSome (Instr.Un(_, Scalar F32, UnOp.Sqrt, inner)) when allowContract ->
                                // 1.0 / sqrt(x) -> rsqrt(x)
                                emit (Instr.Un(v, t, UnOp.Rsqrt, resolve inner))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            | ValueSome (Instr.Un(_, Scalar F32, UnOp.Rsqrt, inner)) when allowFast && not (guardedMathIds.Contains rb) ->
                                // 1.0 / rsqrt(x) -> sqrt(x)
                                emit (Instr.Un(v, t, UnOp.Sqrt, resolve inner))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            | _ when allowFast && not (guardedMathIds.Contains rb) ->
                                // 1.0 / x -> rcp(x)
                                emit (Instr.Un(v, t, UnOp.Rcp, rb))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            | _ -> ()
                        else
                            match lookupDef rb with
                            | ValueSome (Instr.Un(_, Scalar F32, UnOp.Rcp, inner)) when allowFast && not (guardedMathIds.Contains rb) ->
                                // x / rcp(y) -> mul(x, y)
                                emit (Instr.Bin(v, t, BinOp.Mul, ra, resolve inner))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            | _ -> ()
                    | BinOp.Pow ->
                        match tryF32Const rb with
                        | ValueSome expVal when allowContract ->
                            if expVal = 2.0f then
                                // pow(x, 2.0) -> mul(x, x)
                                emit (Instr.Bin(v, t, BinOp.Mul, ra, ra))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            elif expVal = 0.5f then
                                // pow(x, 0.5) -> sqrt(x)
                                emit (Instr.Un(v, t, UnOp.Sqrt, ra))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            elif expVal = -0.5f then
                                // pow(x, -0.5) -> rsqrt(x)
                                emit (Instr.Un(v, t, UnOp.Rsqrt, ra))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            elif expVal = 1.0f then
                                // pow(x, 1.0) -> x
                                aliases.[v] <- ra
                                transSimplified <- transSimplified + 1
                                handled <- true
                            elif expVal = -1.0f && allowFast then
                                // pow(x, -1.0) -> rcp(x)
                                emit (Instr.Un(v, t, UnOp.Rcp, ra))
                                transSimplified <- transSimplified + 1
                                handled <- true
                            elif expVal = 0.0f && allowFast then
                                // pow(x, 0.0) -> 1.0
                                emit (Instr.Const(v, t, Const.CF32 1.0f))
                                transSimplified <- transSimplified + 1
                                handled <- true
                        | _ -> ()
                        if not handled && allowContract && isF32Const f32Consts ra 2.0f then
                            // pow(2.0, x) -> exp2(x)
                            emit (Instr.Un(v, t, UnOp.Exp2, rb))
                            transSimplified <- transSimplified + 1
                            handled <- true
                    | _ -> ()

                // 2d. FMA / MAD site detection on emitted Add / Sub
                if not handled then
                    emit ins
                    if allowContract && not isGuarded then
                        match op with
                        | BinOp.Add ->
                            match lookupDef ra with
                            | ValueSome (Instr.Bin(_, _, BinOp.Mul, ma, mb)) ->
                                fmaSites.Add { ResultId = v; MulA = resolve ma; MulB = resolve mb; AddC = rb; NegProduct = false; NegAddend = false }
                            | _ ->
                                match lookupDef rb with
                                | ValueSome (Instr.Bin(_, _, BinOp.Mul, ma, mb)) ->
                                    fmaSites.Add { ResultId = v; MulA = resolve ma; MulB = resolve mb; AddC = ra; NegProduct = false; NegAddend = false }
                                | _ -> ()
                        | BinOp.Sub ->
                            match lookupDef ra with
                            | ValueSome (Instr.Bin(_, _, BinOp.Mul, ma, mb)) ->
                                fmaSites.Add { ResultId = v; MulA = resolve ma; MulB = resolve mb; AddC = rb; NegProduct = false; NegAddend = true }
                            | _ ->
                                match lookupDef rb with
                                | ValueSome (Instr.Bin(_, _, BinOp.Mul, ma, mb)) ->
                                    fmaSites.Add { ResultId = v; MulA = resolve ma; MulB = resolve mb; AddC = ra; NegProduct = true; NegAddend = false }
                                | _ -> ()
                        | _ -> ()

            | _ ->
                emit ins

        // Convert ResizeArray to list
        let mutable acc = []
        let mutable idx = out.Count - 1
        while idx >= 0 do
            acc <- out.[idx] :: acc
            idx <- idx - 1
        acc

    let newBody = rewriteBlock k.Body.Instrs
    let k' = { k with Body = { Instrs = newBody } }

    // Count packed fp16/mediump pairs (explicit RelaxedPrecision pairs + pack2x16 ops)
    let mutable totalRelaxed = cfg.RelaxedPrecisionValues.Count
    for v in fp16PairCandidates do
        if not (cfg.RelaxedPrecisionValues.Contains v) then
            totalRelaxed <- totalRelaxed + 1
    let fp16PairsPacked = totalRelaxed / 2

    let totalRewrites =
        srcModsFolded + redundantClamps + transSimplified + fp16RoundTrips + fp16Consts

    k', {
        SourceModsFolded = srcModsFolded
        SatClampsRecognized = satRecognized
        RedundantClampsEliminated = redundantClamps
        TranscendentalsSimplified = transSimplified
        FmaSitesDetected = fmaSites.Count
        Fp16RoundTripsFolded = fp16RoundTrips
        Fp16ConstsFolded = fp16Consts
        Fp16PairsPacked = fp16PairsPacked
        D3D9GuardsPreserved = d3d9GuardsPreserved
        SatSites = satSites.ToArray()
        FmaSites = fmaSites.ToArray()
        TotalRewrites = totalRewrites
    }

/// Run GPU peephole optimizations with default (`FpMathMode.Contract`) settings.
let run (k: Kernel) : Kernel * GpuPeepholeReport =
    runWithConfig defaultConfig k
