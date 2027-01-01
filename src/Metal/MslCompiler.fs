module Rbt.Gpu.Metal.MslCompiler

// Pure-F# Gpu.Ir -> Metal Shading Language (MSL 2.4 / 3.0) compiler.
//
// Uses Rbt.Compiler.Core (Cfg, Dominators, NaturalLoop, DenseMap, DenseBitset)
// to build and analyze the shader CFG, eliminate unreachable code, compute
// dominance & cross-block value lifetimes, and emit clean structured MSL (or
// fall back to a general switch-loop state-machine structurizer for arbitrary
// / irreducible CFGs).
//
// Resource binding contract shared with MetalBackend:
//   - Set 0 UBO / SSBO binding b       -> [[buffer(b)]]           (0..11, or 0..19 if no set>0)
//   - Set s>0 UBO / SSBO binding b     -> [[buffer(12+(s-1)*4+b)]]
//   - Push constants (optional)        -> [[buffer(19)]]
//   - Vertex buffer stream slot i      -> [[buffer(20+i)]]        (20..30)
//   - Texture binding b                -> [[texture(b)]]          (2D / 2DArray / 3D / Cube / Storage2D)
//   - Sampler binding b                -> [[sampler(b)]]          (separate or combined with texture b)
//   - Vertex attributes                -> [[attribute(loc)]] inside [[stage_in]]
//   - Stage varyings                   -> [[user(locN)]] (with [[flat]] for integer types)
//   - Fragment color outputs           -> [[color(idx)]]
//   - Coordinate convention            -> Metal NDC Z in [0, 1]; vertex clip-Y is negated
//                                         when FlipClipY = true (default) to match Vulkan/Software.

open System
open System.Collections.Generic
open System.Globalization
open System.Text
open Rbt.Compiler.Core
open Gpu.Ir

// --- Shared binding slot layout constants -----------------------------------

let [<Literal>] VertexBufferBase = 20
let [<Literal>] PushConstantBufferSlot = 19
let [<Literal>] EntryPointName = "rbt_main"

let inline uniformBufferSlot (set: int) (binding: int) : int =
    if set = 0 then binding
    else 12 + (set - 1) * 4 + binding

let inline storageBufferSlot (binding: int) : int = binding
let inline textureSlot (set: int) (binding: int) : int = if set = 0 then binding else set * 8 + binding
let inline samplerSlot (set: int) (binding: int) : int = if set = 0 then binding else set * 8 + binding

// --- CFG representation & Rbt.Compiler.Core analysis ------------------------

type Terminator =
    | Jump of BlockId
    | CondJump of cond: ValueId * thenTarget: BlockId * elseTarget: BlockId
    | Ret
    | Kill

type MslBasicBlock = {
    Id: BlockId
    Instrs: Instr list
    Term: Terminator
}

type CfgStructure =
    | StructuredReducible
    | IrreducibleFallback

type MslCfg = {
    Entry: BlockId
    Blocks: MslBasicBlock[]
    View: CfgView
    Dom: DomInfo
    Loops: NaturalLoop[]
    IsDag: bool
    ReachableCount: int
    Structure: CfgStructure
}

type TextureKind =
    | Tex2D
    | Tex2DArray
    | TexCube
    | TexStorage2D

type BufferAccessKind =
    | BufPlain
    | BufAtomicU32
    | BufAtomicI32

type MslCompileOptions = {
    /// Negate clip-space Y in vertex Position output so Vulkan/Software NDC (-1=top, +1=bottom)
    /// matches Metal NDC (+1=top, -1=bottom) identically with identical window-space winding.
    FlipClipY: bool
    /// Force the general CFG switch-loop fallback structurizer (used to test irreducible fallback).
    ForceSwitchLoop: bool
    /// Emit `[[point_size]] = 1.0f` on vertex output struct for PointList compatibility.
    EmitPointSize: bool
}

let defaultOptions : MslCompileOptions = {
    FlipClipY = true
    ForceSwitchLoop = false
    EmitPointSize = true
}

type MslBindingMaps = {
    /// Maps (set, binding) -> compact Metal [[buffer(n)]] index (0..19)
    Buffers: Dictionary<struct (int * int), int>
    /// Maps (set, binding) -> compact Metal [[texture(n)]] index (0..127)
    Textures: Dictionary<struct (int * int), int>
    /// Maps (set, binding) -> compact Metal [[sampler(n)]] index (0..15)
    Samplers: Dictionary<struct (int * int), int>
}

type MslCompiledShader = {
    Source: string
    EntryName: string
    Stage: Stage
    CubePairs: (struct (uint32 * uint32))[]
    FlatTextures: uint32[]
    UsedBufferSlots: int[]
    UsedTextureSlots: (int * TextureKind)[]
    UsedSamplerSlots: int[]
    BindingMaps: MslBindingMaps
    Cfg: MslCfg
}

// --- Build CFG from Gpu.Ir.Block and analyze via Rbt.Compiler.Core ----------

/// Lower structured Gpu.Ir.Block into explicit basic blocks and run
/// Rbt.Compiler.Core Cfg + Dominators + NaturalLoops analysis.
let analyzeCfg (k: Kernel) : MslCfg =
    let instrsByBlock = ResizeArray<ResizeArray<Instr>>()
    let termsByBlock = ResizeArray<Terminator>()

    let newBlock () =
        let idx = instrsByBlock.Count
        instrsByBlock.Add(ResizeArray<Instr>())
        termsByBlock.Add(Ret)
        BlockId.ofIndex idx

    let entry = newBlock ()
    let mutable cur = entry
    let mutable terminated = false

    let emitInstr (ins: Instr) =
        if not terminated then
            instrsByBlock.[BlockId.index cur].Add(ins)

    let setTerm (t: Terminator) =
        if not terminated then
            termsByBlock.[BlockId.index cur] <- t
            terminated <- true

    let rec lowerBlock (loopStack: (BlockId * BlockId) list) (blk: Block) =
        for ins in blk.Instrs do
            if not terminated then
                match ins with
                | Instr.If(cond, thenBlk, elseBlk) ->
                    let thenId = newBlock ()
                    let elseId = newBlock ()
                    let mergeId = newBlock ()
                    setTerm (CondJump(cond, thenId, elseId))

                    cur <- thenId
                    terminated <- false
                    lowerBlock loopStack thenBlk
                    if not terminated then setTerm (Jump mergeId)

                    cur <- elseId
                    terminated <- false
                    lowerBlock loopStack elseBlk
                    if not terminated then setTerm (Jump mergeId)

                    cur <- mergeId
                    terminated <- false
                | Instr.Loop body ->
                    let headerId = newBlock ()
                    let bodyId = newBlock ()
                    let mergeId = newBlock ()
                    setTerm (Jump headerId)

                    cur <- headerId
                    terminated <- false
                    setTerm (Jump bodyId)

                    cur <- bodyId
                    terminated <- false
                    lowerBlock ((mergeId, headerId) :: loopStack) body
                    if not terminated then setTerm (Jump headerId)

                    cur <- mergeId
                    terminated <- false
                | Instr.Break ->
                    match loopStack with
                    | (mergeId, _) :: _ -> setTerm (Jump mergeId)
                    | [] -> setTerm Ret
                | Instr.Continue ->
                    match loopStack with
                    | (_, headerId) :: _ -> setTerm (Jump headerId)
                    | [] -> setTerm Ret
                | Instr.Return ->
                    setTerm Ret
                | Instr.Discard ->
                    setTerm Kill
                | _ ->
                    emitInstr ins

    lowerBlock [] k.Body
    if not terminated then setTerm Ret

    let blockCount = instrsByBlock.Count
    let succs = DenseMap.createForBlocks blockCount
    let blocks = Array.init blockCount (fun i ->
        let bid = BlockId.ofIndex i
        let term = termsByBlock.[i]
        let sArr =
            match term with
            | Jump t -> [| t |]
            | CondJump(_, t, f) -> if BlockId.index t = BlockId.index f then [| t |] else [| t; f |]
            | Ret | Kill -> [||]
        DenseMap.set succs bid sArr
        { Id = bid; Instrs = List.ofSeq instrsByBlock.[i]; Term = term })

    let view : CfgView = { Entry = entry; BlockCount = blockCount; Succs = succs }
    let dom = Dominators.computeChk view
    let loops = Cfg.naturalLoops view dom
    let isDag = Cfg.isDag view

    // Check reducibility: any back-edge in DFS (edge u -> v where v has lower RPO rank
    // or is an ancestor) must have v dominating u.
    let mutable reducible = true
    for u in dom.RpoOrder do
        let uRank = DenseMap.getOr dom.RpoRank u -1
        for v in DenseMap.getOr succs u [||] do
            let vRank = DenseMap.getOr dom.RpoRank v -1
            if vRank >= 0 && vRank <= uRank && not (Dominators.dominates dom v u) then
                reducible <- false

    {
        Entry = entry
        Blocks = blocks
        View = view
        Dom = dom
        Loops = loops
        IsDag = isDag
        ReachableCount = dom.RpoOrder.Length
        Structure = if reducible then StructuredReducible else IrreducibleFallback
    }

// --- MSL type & constant formatting helpers ---------------------------------

let private scalarMsl = function
    | F32 -> "float"
    | I32 -> "int"
    | U32 -> "uint"
    | Bool -> "bool"

let private tyMsl = function
    | Scalar s -> scalarMsl s
    | Vec (s, n) -> sprintf "%s%d" (scalarMsl s) n
    | Ptr _ -> failwith "MslCompiler: Ptr type is not directly representable in MSL"

let private tyKind = function
    | Scalar s | Vec (s, _) -> s
    | Ptr _ -> failwith "MslCompiler: unexpected Ptr"

let private tyWidth = function
    | Scalar _ -> 1
    | Vec (_, n) -> n
    | Ptr _ -> 1

let private isIntLike = function
    | Scalar I32 | Scalar U32 | Vec(I32, _) | Vec(U32, _) -> true
    | _ -> false

let private formatFloat32Msl (f: float32) : string =
    if Single.IsNaN f then
        sprintf "as_type<float>(0x%08xu)" (BitConverter.SingleToUInt32Bits f)
    elif Single.IsPositiveInfinity f then "INFINITY"
    elif Single.IsNegativeInfinity f then "(-INFINITY)"
    else
        let bits = BitConverter.SingleToUInt32Bits f
        if bits = 0x80000000u then "(-0.0f)"
        else
            let s = f.ToString("R", CultureInfo.InvariantCulture)
            if s.Contains(".") || s.Contains("E") || s.Contains("e") then s + "f"
            else s + ".0f"

let rec private formatConstMsl (t: Ty) (c: Const) : string =
    match t, c with
    | Scalar F32, CF32 f -> formatFloat32Msl f
    | Scalar F32, CI32 i -> formatFloat32Msl (float32 i)
    | Scalar I32, CI32 i ->
        if i = Int32.MinValue then "(-2147483647 - 1)"
        else sprintf "%d" i
    | Scalar I32, CU32 u ->
        let i = int32 u
        if i = Int32.MinValue then "(-2147483647 - 1)" else sprintf "%d" i
    | Scalar U32, CU32 u -> sprintf "%uu" u
    | Scalar U32, CI32 i -> sprintf "%uu" (uint32 i)
    | Scalar Bool, CBool b -> if b then "true" else "false"
    | Vec (s, _), CVec cs ->
        let elems = cs |> List.map (formatConstMsl (Scalar s)) |> String.concat ", "
        sprintf "%s(%s)" (tyMsl t) elems
    | _ -> failwithf "MslCompiler: constant %s incompatible with type %s" (Print.constVal c) (Print.ty t)

let private zeroInitMsl (t: Ty) : string =
    match t with
    | Scalar F32 -> "0.0f"
    | Scalar I32 -> "0"
    | Scalar U32 -> "0u"
    | Scalar Bool -> "false"
    | Vec (F32, n) -> sprintf "float%d(0.0f)" n
    | Vec (I32, n) -> sprintf "int%d(0)" n
    | Vec (U32, n) -> sprintf "uint%d(0u)" n
    | Vec (Bool, n) -> sprintf "bool%d(false)" n
    | Ptr _ -> "0"

let private compName = function
    | 0 -> "x" | 1 -> "y" | 2 -> "z" | 3 -> "w"
    | i -> failwithf "MslCompiler: invalid vector component index %d" i

// --- Shader resource & metadata scanner -------------------------------------

type private ScanInfo = {
    UsedBuiltins: HashSet<Builtin>
    TexKinds: Dictionary<int, TextureKind>
    UsedSamplers: HashSet<int>
    BufKinds: Dictionary<int, BufferAccessKind>
    SharedKind: BufferAccessKind
    UsesPosStore: bool
    UsesFragDepthStore: bool
    Locals: (ValueId * Ty) list
    ValTypes: Dictionary<ValueId, Ty>
    CubePairs: (struct (uint32 * uint32))[]
    FlatTextures: uint32[]
}

let private scanKernel (k: Kernel) : ScanInfo =
    let usedBuiltins = HashSet<Builtin>()
    let texKinds = Dictionary<int, TextureKind>()
    let usedSamplers = HashSet<int>()
    let bufKinds = Dictionary<int, BufferAccessKind>()
    let valTypes = Dictionary<ValueId, Ty>()
    let locals = ResizeArray<ValueId * Ty>()
    let mutable sharedKind = BufPlain
    let mutable usesPosStore = false
    let mutable usesFragDepthStore = false

    for t in k.Textures do
        texKinds.[t.Binding] <- Tex2D
    for bf in k.Buffers do
        bufKinds.[bf.Binding] <- BufPlain

    let upgradeBuf (b: int) (t: Ty) =
        let cur = match bufKinds.TryGetValue b with true, k -> k | _ -> BufPlain
        let next =
            match t, cur with
            | Scalar I32, _ -> BufAtomicI32
            | _, BufAtomicI32 -> BufAtomicI32
            | _ -> BufAtomicU32
        bufKinds.[b] <- next

    let upgradeShared (t: Ty) =
        match t, sharedKind with
        | Scalar I32, _ -> sharedKind <- BufAtomicI32
        | _, BufAtomicI32 -> ()
        | _ -> sharedKind <- BufAtomicU32

    let isVec3 (vid: ValueId) =
        match valTypes.TryGetValue vid with true, Vec(_, 3) -> true | _ -> false

    let rec walk (blk: Block) =
        for ins in blk.Instrs do
            match ins with
            | Instr.Const(v, t, _) | Instr.Bin(v, t, _, _, _) | Instr.Un(v, t, _, _)
            | Instr.Extract(v, t, _, _) | Instr.Insert(v, t, _, _, _) | Instr.Compose(v, t, _)
            | Instr.Select(v, t, _, _, _) | Instr.LoadLocal(v, t, _) | Instr.LoadInput(v, t, _)
            | Instr.LoadUniform(v, t, _, _) | Instr.LoadUniformOffset(v, t, _, _, _)
            | Instr.LoadBuffer(v, t, _, _) | Instr.LoadShared(v, t, _)
            | Instr.Dfdx(v, t, _) | Instr.Dfdy(v, t, _) | Instr.MatrixTimesVector(v, t, _, _)
            | Instr.SubgroupShuffle(v, t, _, _, _) | Instr.SubgroupAdd(v, t, _)
            | Instr.SubgroupMax(v, t, _) | Instr.SubgroupBroadcast(v, t, _, _)
            | Instr.MatrixMulAcc(v, t, _, _, _, _, _) ->
                valTypes.[v] <- t
            | Instr.AllocLocal(v, t) ->
                valTypes.[v] <- t
                locals.Add(v, t)
            | Instr.LoadBuiltin(v, t, btn) ->
                valTypes.[v] <- t
                usedBuiltins.Add btn |> ignore
            | Instr.StoreBuiltin(Builtin.Position, _) -> usesPosStore <- true
            | Instr.StoreBuiltin(Builtin.FragDepth, _) -> usesFragDepthStore <- true
            | Instr.AtomicBuffer(v, t, _, b, _, _) ->
                valTypes.[v] <- t
                upgradeBuf b t
            | Instr.AtomicShared(v, t, _, _, _) ->
                valTypes.[v] <- t
                upgradeShared t
            | Instr.SampleTexture(v, t, b, uv) | Instr.SampleTextureLod(v, t, b, uv, _) ->
                valTypes.[v] <- t
                usedSamplers.Add b |> ignore
                if isVec3 uv then texKinds.[b] <- Tex2DArray
            | Instr.SampleTextureWithSampler(v, t, tb, sb, uv)
            | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, _) ->
                valTypes.[v] <- t
                usedSamplers.Add sb |> ignore
                if isVec3 uv then texKinds.[tb] <- Tex2DArray
            | Instr.SampleCubeWithSampler(v, t, tb, sb, _) ->
                valTypes.[v] <- t
                texKinds.[tb] <- TexCube
                usedSamplers.Add sb |> ignore
            | Instr.TexelFetch(v, t, b, c, _) ->
                valTypes.[v] <- t
                if isVec3 c then texKinds.[b] <- Tex2DArray
            | Instr.TextureSize(v, t, b, _) ->
                valTypes.[v] <- t
                match t with Vec(_, 3) -> texKinds.[b] <- Tex2DArray | _ -> ()
            | Instr.LoadImage(v, t, b, _) ->
                valTypes.[v] <- t
                texKinds.[b] <- TexStorage2D
            | Instr.StoreImage(b, _, _) ->
                texKinds.[b] <- TexStorage2D
            | Instr.If(_, t, e) -> walk t; walk e
            | Instr.Loop body -> walk body
            | _ -> ()
    walk k.Body

    let cubes = TextureOps.cubeSamples k
    let cubePairs = cubes |> Set.toArray |> Array.map (fun (tb, sb) -> struct (uint32 tb, uint32 sb))
    let flatTextures =
        k.Textures
        |> List.filter (fun t -> not (cubes |> Set.exists (fun (tb, _) -> tb = t.Binding)))
        |> List.map (fun t -> uint32 t.Binding)
        |> Array.ofList

    {
        UsedBuiltins = usedBuiltins
        TexKinds = texKinds
        UsedSamplers = usedSamplers
        BufKinds = bufKinds
        SharedKind = sharedKind
        UsesPosStore = usesPosStore
        UsesFragDepthStore = usesFragDepthStore
        Locals = List.ofSeq locals
        ValTypes = valTypes
        CubePairs = cubePairs
        FlatTextures = flatTextures
    }

// --- Instruction expression/statement emitter -------------------------------

let private emitSingleInstr
    (sb: StringBuilder)
    (indent: string)
    (k: Kernel)
    (scan: ScanInfo)
    (opts: MslCompileOptions)
    (hoistedValues: HashSet<ValueId>)
    (retStmt: string)
    (ins: Instr) =

    let vName (v: ValueId) = sprintf "v%d" v
    let getT (v: ValueId) = scan.ValTypes.[v]
    let line (s: string) = sb.Append(indent).Append(s).Append('\n') |> ignore

    let defLine (v: ValueId) (t: Ty) (expr: string) =
        if hoistedValues.Contains v then
            line (sprintf "%s = %s;" (vName v) expr)
        else
            line (sprintf "const %s %s = %s;" (tyMsl t) (vName v) expr)

    let splatTo (targetTy: Ty) (vid: ValueId) : string =
        let srcTy = getT vid
        if tyWidth srcTy = tyWidth targetTy then vName vid
        else sprintf "%s(%s)" (tyMsl targetTy) (vName vid)

    let wordFromVal (vid: ValueId) : string =
        match getT vid with
        | Scalar U32 -> vName vid
        | Scalar I32 -> sprintf "as_type<uint>(%s)" (vName vid)
        | Scalar F32 -> sprintf "as_type<uint>(%s)" (vName vid)
        | Scalar Bool -> sprintf "(%s ? 1u : 0u)" (vName vid)
        | other -> failwithf "MslCompiler: expected scalar for word conversion, got %s" (Print.ty other)

    let valFromWord (s: ScalarTy) (wordExpr: string) : string =
        match s with
        | U32 -> wordExpr
        | I32 -> sprintf "as_type<int>(%s)" wordExpr
        | F32 -> sprintf "as_type<float>(%s)" wordExpr
        | Bool -> sprintf "(%s != 0u)" wordExpr

    let readWordArray (arrExpr: string) (kind: BufferAccessKind) (idxExpr: string) : string =
        match kind with
        | BufPlain -> sprintf "%s[%s]" arrExpr idxExpr
        | BufAtomicU32 -> sprintf "atomic_load_explicit(&%s[%s], memory_order_relaxed)" arrExpr idxExpr
        | BufAtomicI32 -> sprintf "as_type<uint>(atomic_load_explicit(&%s[%s], memory_order_relaxed))" arrExpr idxExpr

    let writeWordArray (arrExpr: string) (kind: BufferAccessKind) (idxExpr: string) (wordExpr: string) =
        match kind with
        | BufPlain -> line (sprintf "%s[%s] = %s;" arrExpr idxExpr wordExpr)
        | BufAtomicU32 -> line (sprintf "atomic_store_explicit(&%s[%s], %s, memory_order_relaxed);" arrExpr idxExpr wordExpr)
        | BufAtomicI32 -> line (sprintf "atomic_store_explicit(&%s[%s], as_type<int>(%s), memory_order_relaxed);" arrExpr idxExpr wordExpr)

    let emitWordLoad (v: ValueId) (t: Ty) (arrExpr: string) (kind: BufferAccessKind) (baseWordExpr: string) =
        match t with
        | Scalar s ->
            defLine v t (valFromWord s (readWordArray arrExpr kind baseWordExpr))
        | Vec (s, n) ->
            let comps =
                [ for i in 0 .. n - 1 ->
                    let idx = if i = 0 then baseWordExpr else sprintf "(%s + %uu)" baseWordExpr (uint32 i)
                    valFromWord s (readWordArray arrExpr kind idx) ]
                |> String.concat ", "
            defLine v t (sprintf "%s(%s)" (tyMsl t) comps)
        | Ptr _ -> failwith "MslCompiler: cannot load Ptr"

    let emitWordStore (arrExpr: string) (kind: BufferAccessKind) (baseWordExpr: string) (valId: ValueId) =
        let vt = getT valId
        match vt with
        | Scalar _ ->
            writeWordArray arrExpr kind baseWordExpr (wordFromVal valId)
        | Vec (s, n) ->
            for i in 0 .. n - 1 do
                let idx = if i = 0 then baseWordExpr else sprintf "(%s + %uu)" baseWordExpr (uint32 i)
                let cExpr = sprintf "%s.%s" (vName valId) (compName i)
                let wExpr =
                    match s with
                    | U32 -> cExpr
                    | I32 | F32 -> sprintf "as_type<uint>(%s)" cExpr
                    | Bool -> sprintf "(%s ? 1u : 0u)" cExpr
                writeWordArray arrExpr kind idx wExpr
        | Ptr _ -> failwith "MslCompiler: cannot store Ptr"

    let emitAtomicOp (v: ValueId) (t: Ty) (op: AtomicOp) (arrExpr: string) (kind: BufferAccessKind) (idxExpr: string) (valId: ValueId) =
        let fn =
            match op with
            | AAdd  -> "atomic_fetch_add_explicit"
            | AMin  -> "atomic_fetch_min_explicit"
            | AMax  -> "atomic_fetch_max_explicit"
            | AAnd  -> "atomic_fetch_and_explicit"
            | AOr   -> "atomic_fetch_or_explicit"
            | AXor  -> "atomic_fetch_xor_explicit"
            | AXchg -> "atomic_exchange_explicit"
        match kind, t with
        | BufAtomicI32, Scalar I32 ->
            defLine v t (sprintf "%s(&%s[%s], %s, memory_order_relaxed)" fn arrExpr idxExpr (vName valId))
        | BufAtomicI32, Scalar U32 ->
            defLine v t (sprintf "as_type<uint>(%s(&%s[%s], as_type<int>(%s), memory_order_relaxed))" fn arrExpr idxExpr (vName valId))
        | BufAtomicU32, Scalar U32 ->
            defLine v t (sprintf "%s(&%s[%s], %s, memory_order_relaxed)" fn arrExpr idxExpr (vName valId))
        | BufAtomicU32, Scalar I32 ->
            defLine v t (sprintf "as_type<int>(%s(&%s[%s], as_type<uint>(%s), memory_order_relaxed))" fn arrExpr idxExpr (vName valId))
        | _ -> failwithf "MslCompiler: unsupported atomic type %s" (Print.ty t)

    match ins with
    | Instr.Const(v, t, c) ->
        defLine v t (formatConstMsl t c)

    | Instr.Bin(v, t, op, x, y) ->
        let xt = getT x
        let yt = getT y
        let xs, ys = vName x, vName y
        let opScalar = tyKind xt
        let argTy =
            let w = max (tyWidth xt) (tyWidth yt)
            if w = 1 then Scalar opScalar else Vec(opScalar, w)
        let sx = splatTo argTy x
        let sy = splatTo argTy y
        let uCast (targetTy: Ty) (e: string) =
            let uTy = if tyWidth targetTy = 1 then Scalar U32 else Vec(U32, tyWidth targetTy)
            sprintf "%s(%s)" (tyMsl uTy) e
        let expr =
            match op with
            | BinOp.Add ->
                match opScalar with
                | I32 -> sprintf "%s(%s + %s)" (tyMsl t) (uCast argTy sx) (uCast argTy sy)
                | _ -> sprintf "(%s + %s)" xs ys
            | BinOp.Sub ->
                match opScalar with
                | I32 -> sprintf "%s(%s - %s)" (tyMsl t) (uCast argTy sx) (uCast argTy sy)
                | _ -> sprintf "(%s - %s)" xs ys
            | BinOp.Mul ->
                match opScalar with
                | I32 -> sprintf "%s(%s * %s)" (tyMsl t) (uCast argTy sx) (uCast argTy sy)
                | _ -> sprintf "(%s * %s)" xs ys
            | BinOp.Div -> sprintf "(%s / %s)" xs ys
            | BinOp.Rem ->
                match opScalar with
                | F32 -> sprintf "fmod(%s, %s)" sx sy
                | _ -> sprintf "(%s %% %s)" xs ys
            | BinOp.And ->
                match opScalar with
                | Bool -> sprintf "(%s && %s)" sx sy
                | _ -> sprintf "(%s & %s)" xs ys
            | BinOp.Or ->
                match opScalar with
                | Bool -> sprintf "(%s || %s)" sx sy
                | _ -> sprintf "(%s | %s)" xs ys
            | BinOp.Xor ->
                match opScalar with
                | Bool -> sprintf "(%s != %s)" sx sy
                | _ -> sprintf "(%s ^ %s)" xs ys
            | BinOp.Shl ->
                match opScalar with
                | I32 -> sprintf "%s(%s << (%s & 31u))" (tyMsl t) (uCast argTy sx) (uCast argTy sy)
                | U32 -> sprintf "(%s << (%s & 31u))" xs ys
                | _ -> sprintf "(%s << %s)" xs ys
            | BinOp.LShr ->
                match opScalar with
                | U32 -> sprintf "(%s >> (%s & 31u))" xs ys
                | I32 -> sprintf "%s(%s >> (%s & 31u))" (tyMsl t) (uCast argTy sx) (uCast argTy sy)
                | _ -> failwith "MslCompiler: LShr on non-int"
            | BinOp.AShr ->
                match opScalar with
                | I32 -> sprintf "(%s >> (%s & 31))" xs ys
                | U32 ->
                    let iTy = if tyWidth argTy = 1 then Scalar I32 else Vec(I32, tyWidth argTy)
                    sprintf "%s(%s(%s) >> (%s(%s) & 31))" (tyMsl t) (tyMsl iTy) sx (tyMsl iTy) sy
                | _ -> failwith "MslCompiler: AShr on non-int"
            | BinOp.Eq -> sprintf "(%s == %s)" xs ys
            | BinOp.Ne -> sprintf "(%s != %s)" xs ys
            | BinOp.Lt -> sprintf "(%s < %s)" xs ys
            | BinOp.Le -> sprintf "(%s <= %s)" xs ys
            | BinOp.Gt -> sprintf "(%s > %s)" xs ys
            | BinOp.Ge -> sprintf "(%s >= %s)" xs ys
            | BinOp.Min ->
                match opScalar with
                | F32 -> sprintf "fmin(%s, %s)" sx sy
                | _ -> sprintf "min(%s, %s)" sx sy
            | BinOp.Max ->
                match opScalar with
                | F32 -> sprintf "fmax(%s, %s)" sx sy
                | _ -> sprintf "max(%s, %s)" sx sy
            | BinOp.Dot ->
                if tyWidth xt = 1 then sprintf "(%s * %s)" xs ys
                else sprintf "dot(%s, %s)" xs ys
            | BinOp.Pow -> sprintf "pow(%s, %s)" sx sy
            | BinOp.Atan2 ->
                if tyWidth argTy = 1 then
                    sprintf "((%s == 0.0f && %s == 0.0f) ? (signbit(%s) ? copysign(3.14159265f, %s) : %s) : atan2(%s, %s))" sx sy sy sx sx sx sy
                else
                    let z = zeroInitMsl argTy
                    let pi = sprintf "%s(3.14159265f)" (tyMsl argTy)
                    sprintf "select(atan2(%s, %s), select(%s, copysign(%s, %s), signbit(%s)), (%s == %s) && (%s == %s))" sx sy sx pi sx sy sx z sy z
            | BinOp.Step -> sprintf "step(%s, %s)" sx sy
            | BinOp.Cross -> sprintf "cross(%s, %s)" xs ys
            | BinOp.Reflect ->
                if tyWidth xt = 1 then sprintf "(%s - 2.0f * (%s * %s) * %s)" xs xs ys ys
                else sprintf "reflect(%s, %s)" xs ys
            | BinOp.Distance ->
                if tyWidth xt = 1 then sprintf "fabs(%s - %s)" xs ys
                else sprintf "distance(%s, %s)" xs ys
        defLine v t expr

    | Instr.Un(v, t, op, x) ->
        let xt = getT x
        let xs = vName x
        let opScalar = tyKind xt
        let expr =
            match op with
            | UnOp.Neg ->
                match opScalar with
                | U32 -> sprintf "(%s - %s)" (zeroInitMsl t) xs
                | I32 ->
                    let uTy = if tyWidth t = 1 then Scalar U32 else Vec(U32, tyWidth t)
                    sprintf "%s(%s - %s(%s))" (tyMsl t) (zeroInitMsl uTy) (tyMsl uTy) xs
                | _ -> sprintf "(-%s)" xs
            | UnOp.Not ->
                match opScalar with
                | Bool -> sprintf "(!%s)" xs
                | _ -> sprintf "(~%s)" xs
            | UnOp.BitNot -> sprintf "(~%s)" xs
            | UnOp.Abs ->
                match opScalar with
                | F32 -> sprintf "fabs(%s)" xs
                | I32 ->
                    let uTy = if tyWidth t = 1 then Scalar U32 else Vec(U32, tyWidth t)
                    let ux = sprintf "%s(%s)" (tyMsl uTy) xs
                    let negUx = sprintf "(%s - %s)" (zeroInitMsl uTy) ux
                    if tyWidth t = 1 then
                        sprintf "int((%s < 0) ? %s : %s)" xs negUx ux
                    else
                        sprintf "%s(select(%s, %s, %s < %s))" (tyMsl t) ux negUx xs (zeroInitMsl t)
                | U32 -> xs
                | Bool -> xs
            | UnOp.Sqrt -> sprintf "precise::sqrt(%s)" xs
            | UnOp.Rsqrt -> sprintf "precise::rsqrt(%s)" xs
            | UnOp.Rcp -> sprintf "(1.0f / %s)" xs
            | UnOp.Floor -> sprintf "floor(%s)" xs
            | UnOp.Ceil -> sprintf "ceil(%s)" xs
            | UnOp.Trunc -> sprintf "trunc(%s)" xs
            | UnOp.Round -> sprintf "rint(%s)" xs
            | UnOp.Fract -> sprintf "(%s - floor(%s))" xs xs
            | UnOp.Sign ->
                match opScalar with
                | F32 ->
                    if tyWidth t = 1 then sprintf "(isnan(%s) ? %s : sign(%s))" xs xs xs
                    else sprintf "select(sign(%s), %s, isnan(%s))" xs xs xs
                | I32 ->
                    let z = zeroInitMsl t
                    let p1 = if tyWidth t = 1 then "1" else sprintf "%s(1)" (tyMsl t)
                    let m1 = if tyWidth t = 1 then "(-1)" else sprintf "%s(-1)" (tyMsl t)
                    sprintf "select(select(%s, %s, %s > %s), %s, %s < %s)" z p1 xs z m1 xs z
                | U32 ->
                    let p1 = if tyWidth t = 1 then "1u" else sprintf "%s(1u)" (tyMsl t)
                    sprintf "min(%s, %s)" xs p1
                | Bool -> xs
            | UnOp.Sin -> sprintf "precise::sin(%s)" xs
            | UnOp.Cos -> sprintf "precise::cos(%s)" xs
            | UnOp.Tan -> sprintf "precise::tan(%s)" xs
            | UnOp.Asin -> sprintf "precise::asin(%s)" xs
            | UnOp.Acos -> sprintf "precise::acos(%s)" xs
            | UnOp.Atan -> sprintf "precise::atan(%s)" xs
            | UnOp.Exp2 -> sprintf "precise::exp2(%s)" xs
            | UnOp.Log2 -> sprintf "precise::log2(%s)" xs
            | UnOp.Length ->
                if tyWidth xt = 1 then sprintf "fabs(%s)" xs
                else sprintf "length(%s)" xs
            | UnOp.Normalize ->
                if tyWidth xt = 1 then sprintf "sign(%s)" xs
                else sprintf "normalize(%s)" xs
            | UnOp.FToI | UnOp.FToU | UnOp.IToF | UnOp.UToF ->
                sprintf "%s(%s)" (tyMsl t) xs
            | UnOp.BitcastFToI | UnOp.BitcastIToF | UnOp.BitcastFToU | UnOp.BitcastUToF ->
                sprintf "as_type<%s>(%s)" (tyMsl t) xs
            | UnOp.UnpackHalf2x16 ->
                sprintf "float2(as_type<half2>(uint(%s)))" xs
            | UnOp.PackHalf2x16 ->
                sprintf "as_type<uint>(half2(%s))" xs
            | UnOp.UnpackBfloat2x16 ->
                sprintf "float2(as_type<float>((uint(%s) & 0xFFFFu) << 16u), as_type<float>(uint(%s) & 0xFFFF0000u))" xs xs
            | UnOp.UnpackInt8x4 ->
                sprintf "float4(as_type<char4>(uint(%s)))" xs
        defLine v t expr

    | Instr.Extract(v, t, x, idx) ->
        defLine v t (sprintf "%s.%s" (vName x) (compName idx))

    | Instr.Insert(v, t, x, idx, y) ->
        if hoistedValues.Contains v then
            line (sprintf "%s = %s; %s.%s = %s;" (vName v) (vName x) (vName v) (compName idx) (vName y))
        else
            line (sprintf "%s %s = %s; %s.%s = %s;" (tyMsl t) (vName v) (vName x) (vName v) (compName idx) (vName y))

    | Instr.Compose(v, t, xs) ->
        let args = xs |> List.map vName |> String.concat ", "
        defLine v t (sprintf "%s(%s)" (tyMsl t) args)

    | Instr.MatrixTimesVector(v, t, cols, w) ->
        let rows = tyWidth t
        let colCount = List.length cols
        let cArgs = cols |> List.map vName |> String.concat ", "
        defLine v t (sprintf "(float%dx%d(%s) * %s)" colCount rows cArgs (vName w))

    | Instr.Select(v, t, c, a, b) ->
        let ct = getT c
        // Note: MSL select(falseVal, trueVal, cond) has REVERSED argument order vs ternary!
        if tyWidth ct = 1 then
            defLine v t (sprintf "(%s ? %s : %s)" (vName c) (vName a) (vName b))
        else
            defLine v t (sprintf "select(%s, %s, %s)" (vName b) (vName a) (vName c))

    | Instr.AllocLocal _ ->
        // Already zero-initialized at function entry.
        ()

    | Instr.LoadLocal(v, t, slot) ->
        defLine v t (sprintf "loc_%d" slot)

    | Instr.StoreLocal(slot, x) ->
        line (sprintf "loc_%d = %s;" slot (vName x))

    | Instr.LoadInput(v, t, idx) ->
        defLine v t (sprintf "rbt_in.in_%d" idx)

    | Instr.StoreOutput(idx, x) ->
        line (sprintf "rbt_out.out_%d = %s;" idx (vName x))

    | Instr.LoadBuiltin(v, t, btn) ->
        let castUint (uExpr: string) =
            match t with
            | Scalar I32 -> sprintf "int(%s)" uExpr
            | Scalar U32 -> uExpr
            | _ -> uExpr
        let expr =
            match btn with
            | Builtin.WorkitemIdX -> castUint "rbt_lid.x"
            | Builtin.WorkitemIdY -> castUint "rbt_lid.y"
            | Builtin.WorkitemIdZ -> castUint "rbt_lid.z"
            | Builtin.WorkgroupIdX -> castUint "rbt_gid.x"
            | Builtin.WorkgroupIdY -> castUint "rbt_gid.y"
            | Builtin.WorkgroupIdZ -> castUint "rbt_gid.z"
            | Builtin.GlobalInvocationIdX -> castUint "rbt_tid.x"
            | Builtin.GlobalInvocationIdY -> castUint "rbt_tid.y"
            | Builtin.GlobalInvocationIdZ -> castUint "rbt_tid.z"
            | Builtin.NumWorkgroupsX -> castUint "rbt_ng.x"
            | Builtin.NumWorkgroupsY -> castUint "rbt_ng.y"
            | Builtin.NumWorkgroupsZ -> castUint "rbt_ng.z"
            | Builtin.VertexIndex -> castUint "rbt_vid"
            | Builtin.InstanceIndex -> castUint "rbt_iid"
            | Builtin.FragCoord -> "rbt_frag_coord"
            | Builtin.FrontFacing -> "rbt_front_facing"
            | Builtin.SubgroupId -> castUint "rbt_sg_id"
            | Builtin.SubgroupLocalInvocationId -> castUint "rbt_sg_lane"
            | Builtin.SubgroupSize -> castUint "rbt_sg_size"
            | Builtin.Position | Builtin.FragDepth ->
                failwithf "MslCompiler: builtin %s is write-only" (Print.builtin btn)
        defLine v t expr

    | Instr.StoreBuiltin(Builtin.Position, x) ->
        if opts.FlipClipY then
            line (sprintf "rbt_out.rbt_position = float4(%s.x, -%s.y, %s.z, %s.w);" (vName x) (vName x) (vName x) (vName x))
        else
            line (sprintf "rbt_out.rbt_position = %s;" (vName x))

    | Instr.StoreBuiltin(Builtin.FragDepth, x) ->
        line (sprintf "rbt_out.rbt_frag_depth = %s;" (vName x))

    | Instr.StoreBuiltin(btn, _) ->
        failwithf "MslCompiler: cannot store builtin %s" (Print.builtin btn)

    | Instr.LoadUniform(v, t, set, binding) ->
        emitWordLoad v t (sprintf "ubo_%d_%d" set binding) BufPlain "0u"

    | Instr.LoadUniformOffset(v, t, set, binding, off) ->
        let baseW = sprintf "(uint(%s) >> 2u)" (vName off)
        emitWordLoad v t (sprintf "ubo_%d_%d" set binding) BufPlain baseW

    | Instr.LoadBuffer(v, t, binding, off) ->
        let baseW = sprintf "(uint(%s) >> 2u)" (vName off)
        emitWordLoad v t (sprintf "buf_%d" binding) scan.BufKinds.[binding] baseW

    | Instr.StoreBuffer(binding, off, x) ->
        let baseW = sprintf "(uint(%s) >> 2u)" (vName off)
        emitWordStore (sprintf "buf_%d" binding) scan.BufKinds.[binding] baseW x

    | Instr.LoadShared(v, t, off) ->
        let baseW = sprintf "(uint(%s) >> 2u)" (vName off)
        emitWordLoad v t "rbt_shared" scan.SharedKind baseW

    | Instr.StoreShared(off, x) ->
        let baseW = sprintf "(uint(%s) >> 2u)" (vName off)
        emitWordStore "rbt_shared" scan.SharedKind baseW x

    | Instr.AtomicBuffer(v, t, op, binding, off, x) ->
        let baseW = sprintf "(uint(%s) >> 2u)" (vName off)
        emitAtomicOp v t op (sprintf "buf_%d" binding) scan.BufKinds.[binding] baseW x

    | Instr.AtomicShared(v, t, op, off, x) ->
        let baseW = sprintf "(uint(%s) >> 2u)" (vName off)
        emitAtomicOp v t op "rbt_shared" scan.SharedKind baseW x

    | Instr.Barrier ->
        line "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"

    | Instr.SampleTexture(v, t, b, uv) ->
        let kind = scan.TexKinds.[b]
        let expr =
            match kind, k.Stage with
            | Tex2DArray, Fragment ->
                sprintf "tex_%d.sample(smp_%d, %s.xy, uint(max(0, int(rint(%s.z)))))" b b (vName uv) (vName uv)
            | Tex2DArray, _ ->
                sprintf "tex_%d.sample(smp_%d, %s.xy, uint(max(0, int(rint(%s.z)))), level(0.0f))" b b (vName uv) (vName uv)
            | _, Fragment ->
                sprintf "tex_%d.sample(smp_%d, %s)" b b (vName uv)
            | _, _ ->
                sprintf "tex_%d.sample(smp_%d, %s, level(0.0f))" b b (vName uv)
        defLine v t expr

    | Instr.SampleTextureLod(v, t, b, uv, lod) ->
        let kind = scan.TexKinds.[b]
        let expr =
            match kind with
            | Tex2DArray ->
                sprintf "tex_%d.sample(smp_%d, %s.xy, uint(max(0, int(rint(%s.z)))), level(%s))" b b (vName uv) (vName uv) (vName lod)
            | _ ->
                sprintf "tex_%d.sample(smp_%d, %s, level(%s))" b b (vName uv) (vName lod)
        defLine v t expr

    | Instr.SampleTextureWithSampler(v, t, tb, sb, uv) ->
        let kind = scan.TexKinds.[tb]
        let expr =
            match kind, k.Stage with
            | Tex2DArray, Fragment ->
                sprintf "tex_%d.sample(smp_%d, %s.xy, uint(max(0, int(rint(%s.z)))))" tb sb (vName uv) (vName uv)
            | Tex2DArray, _ ->
                sprintf "tex_%d.sample(smp_%d, %s.xy, uint(max(0, int(rint(%s.z)))), level(0.0f))" tb sb (vName uv) (vName uv)
            | _, Fragment ->
                sprintf "tex_%d.sample(smp_%d, %s)" tb sb (vName uv)
            | _, _ ->
                sprintf "tex_%d.sample(smp_%d, %s, level(0.0f))" tb sb (vName uv)
        defLine v t expr

    | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, lod) ->
        let kind = scan.TexKinds.[tb]
        let expr =
            match kind with
            | Tex2DArray ->
                sprintf "tex_%d.sample(smp_%d, %s.xy, uint(max(0, int(rint(%s.z)))), level(%s))" tb sb (vName uv) (vName uv) (vName lod)
            | _ ->
                sprintf "tex_%d.sample(smp_%d, %s, level(%s))" tb sb (vName uv) (vName lod)
        defLine v t expr

    | Instr.SampleCubeWithSampler(v, t, tb, sb, dir) ->
        defLine v t (sprintf "tex_%d.sample(smp_%d, %s)" tb sb (vName dir))

    | Instr.TexelFetch(v, t, b, coord, lod) ->
        let kind = scan.TexKinds.[b]
        let expr =
            match kind with
            | Tex2DArray ->
                sprintf "tex_%d.read(uint2(%s.xy), uint(%s.z), uint(%s))" b (vName coord) (vName coord) (vName lod)
            | _ ->
                sprintf "tex_%d.read(uint2(%s.xy), uint(%s))" b (vName coord) (vName lod)
        defLine v t expr

    | Instr.TextureSize(v, t, b, lod) ->
        let kind = scan.TexKinds.[b]
        let sc = scalarMsl (tyKind t)
        let expr =
            match kind, tyWidth t with
            | Tex2DArray, 3 ->
                sprintf "%s(%s(tex_%d.get_width(uint(%s))), %s(tex_%d.get_height(uint(%s))), %s(tex_%d.get_array_size()))"
                    (tyMsl t) sc b (vName lod) sc b (vName lod) sc b
            | _ ->
                sprintf "%s(%s(tex_%d.get_width(uint(%s))), %s(tex_%d.get_height(uint(%s))))"
                    (tyMsl t) sc b (vName lod) sc b (vName lod)
        defLine v t expr

    | Instr.LoadImage(v, t, b, coord) ->
        defLine v t (sprintf "tex_%d.read(uint2(%s.xy))" b (vName coord))

    | Instr.StoreImage(b, coord, value) ->
        line (sprintf "tex_%d.write(%s, uint2(%s.xy));" b (vName value) (vName coord))

    | Instr.Dfdx(v, t, x) ->
        defLine v t (sprintf "dfdx(%s)" (vName x))

    | Instr.Dfdy(v, t, x) ->
        defLine v t (sprintf "dfdy(%s)" (vName x))

    | Instr.SubgroupShuffle(v, t, mode, x, lane) ->
        let fn =
            match mode with
            | ShuffleMode.Idx  -> "simd_shuffle"
            | ShuffleMode.Xor  -> "simd_shuffle_xor"
            | ShuffleMode.Down -> "simd_shuffle_down"
            | ShuffleMode.Up   -> "simd_shuffle_up"
        defLine v t (sprintf "%s(%s, ushort(%s))" fn (vName x) (vName lane))

    | Instr.SubgroupAdd(v, t, x) ->
        defLine v t (sprintf "simd_sum(%s)" (vName x))

    | Instr.SubgroupMax(v, t, x) ->
        defLine v t (sprintf "simd_max(%s)" (vName x))

    | Instr.SubgroupBroadcast(v, t, x, lane) ->
        defLine v t (sprintf "simd_broadcast(%s, ushort(%s))" (vName x) (vName lane))

    | Instr.MatrixMulAcc(v, t, prec, _shape, a, b, c) ->
        let aw = tyWidth (getT a)
        let an, bn, cn = vName a, vName b, vName c
        let elem (nm: string) (i: int) = if aw = 1 then nm else sprintf "%s.%s" nm (compName i)
        let terms =
            [ for i in 0 .. aw - 1 ->
                let ai, bi = elem an i, elem bn i
                match prec with
                | MmaPrecision.F32 ->
                    sprintf "(%s * %s)" ai bi
                | MmaPrecision.F16F32 ->
                    sprintf "dot(float2(as_type<half2>(uint(%s))), float2(as_type<half2>(uint(%s))))" ai bi
                | MmaPrecision.Bf16F32 ->
                    sprintf "dot(float2(as_type<float>((uint(%s) & 0xFFFFu) << 16u), as_type<float>(uint(%s) & 0xFFFF0000u)), float2(as_type<float>((uint(%s) & 0xFFFFu) << 16u), as_type<float>(uint(%s) & 0xFFFF0000u)))" ai ai bi bi
                | MmaPrecision.Int8I32 ->
                    sprintf "(int(as_type<char4>(uint(%s)).x)*int(as_type<char4>(uint(%s)).x) + int(as_type<char4>(uint(%s)).y)*int(as_type<char4>(uint(%s)).y) + int(as_type<char4>(uint(%s)).z)*int(as_type<char4>(uint(%s)).z) + int(as_type<char4>(uint(%s)).w)*int(as_type<char4>(uint(%s)).w))" ai bi ai bi ai bi ai bi ]
        let sumExpr = String.concat " + " (cn :: terms)
        defLine v t (sprintf "(%s)" sumExpr)

    | Instr.Discard ->
        line (sprintf "discard_fragment(); %s" retStmt)

    | Instr.Return ->
        line retStmt

    | Instr.If _ | Instr.Loop _ | Instr.Break | Instr.Continue ->
        failwith "MslCompiler: control-flow instruction should be handled by block emitter"

// --- Cross-block SSA value hoisting analysis using Rbt.Compiler.Core.Dom ----

let private computeHoistedValues (cfg: MslCfg) (forceAll: bool) (scan: ScanInfo) : HashSet<ValueId> =
    let hoisted = HashSet<ValueId>()
    if forceAll then
        for kv in scan.ValTypes do
            if not (scan.Locals |> List.exists (fun (lv, _) -> lv = kv.Key)) then
                hoisted.Add kv.Key |> ignore
        hoisted
    else
        // Map each ValueId to its defining basic block.
        let defBlock = Dictionary<ValueId, BlockId>()
        let defIdOf = function
            | Instr.Const(v, _, _) | Instr.Bin(v, _, _, _, _) | Instr.Un(v, _, _, _)
            | Instr.Extract(v, _, _, _) | Instr.Insert(v, _, _, _, _) | Instr.Compose(v, _, _)
            | Instr.Select(v, _, _, _, _) | Instr.LoadLocal(v, _, _) | Instr.LoadInput(v, _, _)
            | Instr.LoadBuiltin(v, _, _) | Instr.LoadUniform(v, _, _, _)
            | Instr.LoadUniformOffset(v, _, _, _, _) | Instr.LoadBuffer(v, _, _, _)
            | Instr.SampleTexture(v, _, _, _) | Instr.SampleTextureLod(v, _, _, _, _)
            | Instr.SampleTextureWithSampler(v, _, _, _, _) | Instr.SampleTextureLodWithSampler(v, _, _, _, _, _)
            | Instr.SampleCubeWithSampler(v, _, _, _, _) | Instr.TexelFetch(v, _, _, _, _)
            | Instr.TextureSize(v, _, _, _) | Instr.Dfdx(v, _, _) | Instr.Dfdy(v, _, _)
            | Instr.LoadShared(v, _, _) | Instr.AtomicBuffer(v, _, _, _, _, _)
            | Instr.AtomicShared(v, _, _, _, _) | Instr.LoadImage(v, _, _, _)
            | Instr.MatrixTimesVector(v, _, _, _)
            | Instr.SubgroupShuffle(v, _, _, _, _) | Instr.SubgroupAdd(v, _, _)
            | Instr.SubgroupMax(v, _, _) | Instr.SubgroupBroadcast(v, _, _, _)
            | Instr.MatrixMulAcc(v, _, _, _, _, _, _) -> Some v
            | _ -> None
        for bid in cfg.Dom.RpoOrder do
            let blk = cfg.Blocks.[BlockId.index bid]
            for ins in blk.Instrs do
                match defIdOf ins with
                | Some v -> defBlock.[v] <- bid
                | None -> ()
        // If a value is used in a block NOT dominated by its defining block (e.g. non-strict IR)
        // or in a different block when switching to CFG emission, hoist its declaration to function top.
        let checkUse (useBlk: BlockId) (v: ValueId) =
            match defBlock.TryGetValue v with
            | true, dBlk ->
                if BlockId.index dBlk <> BlockId.index useBlk then
                    if not (Dominators.dominates cfg.Dom dBlk useBlk) then
                        hoisted.Add v |> ignore
            | _ -> ()
        for bid in cfg.Dom.RpoOrder do
            let blk = cfg.Blocks.[BlockId.index bid]
            for ins in blk.Instrs do
                Optimize.mapInstr (fun u -> checkUse bid u; u) ins |> ignore
            match blk.Term with
            | CondJump(c, _, _) -> checkUse bid c
            | _ -> ()
        hoisted

// --- Header, structs, entry-point signature, and body emission --------------

let private emitWithCfg (opts: MslCompileOptions) (k: Kernel) (cfg: MslCfg) : Result<MslCompiledShader, string> =
    try
        let scan = scanKernel k
        let useSwitchLoop = opts.ForceSwitchLoop || cfg.Structure = IrreducibleFallback
        let hoisted = computeHoistedValues cfg useSwitchLoop scan

        let sb = StringBuilder(2048)
        let ln (s: string) = sb.Append(s).Append('\n') |> ignore

        ln "#include <metal_stdlib>"
        ln "using namespace metal;"
        ln ""

        // --- Stage input / output structs ---
        let hasStageIn =
            match k.Stage with
            | Stage.Vertex | Stage.Fragment -> not k.Inputs.IsEmpty
            | Compute _ -> false

        if hasStageIn then
            match k.Stage with
            | Stage.Vertex ->
                ln "struct RbtVertIn {"
                for d in k.Inputs do
                    ln (sprintf "    %s in_%d [[attribute(%d)]];" (tyMsl d.Ty) d.Index d.Index)
                ln "};"
                ln ""
            | Stage.Fragment ->
                ln "struct RbtFragIn {"
                for d in k.Inputs do
                    let flatAttr = if isIntLike d.Ty then " [[flat]]" else ""
                    ln (sprintf "    %s in_%d [[user(loc%d)]]%s;" (tyMsl d.Ty) d.Index d.Index flatAttr)
                ln "};"
                ln ""
            | Compute _ -> ()

        let hasFragOut =
            k.Stage = Stage.Fragment && (not k.Outputs.IsEmpty || scan.UsesFragDepthStore)

        let retTyStr, retStmt =
            match k.Stage with
            | Stage.Vertex ->
                ln "struct RbtVertOut {"
                ln "    float4 rbt_position [[position]];"
                if opts.EmitPointSize then
                    ln "    float rbt_point_size [[point_size]];"
                for d in k.Outputs do
                    let flatAttr = if isIntLike d.Ty then " [[flat]]" else ""
                    ln (sprintf "    %s out_%d [[user(loc%d)]]%s;" (tyMsl d.Ty) d.Index d.Index flatAttr)
                ln "};"
                ln ""
                "RbtVertOut", "return rbt_out;"
            | Stage.Fragment ->
                if hasFragOut then
                    ln "struct RbtFragOut {"
                    for d in k.Outputs do
                        ln (sprintf "    %s out_%d [[color(%d)]];" (tyMsl d.Ty) d.Index d.Index)
                    if scan.UsesFragDepthStore then
                        ln "    float rbt_frag_depth [[depth(any)]];"
                    ln "};"
                    ln ""
                    "RbtFragOut", "return rbt_out;"
                else
                    "void", "return;"
            | Compute _ ->
                "void", "return;"

        // --- Function signature & resource parameters ---
        let parms = ResizeArray<string>()
        let usedBufSlots = ResizeArray<int>()
        let usedTexSlots = ResizeArray<int * TextureKind>()
        let usedSmpSlots = ResizeArray<int>()

        if hasStageIn then
            match k.Stage with
            | Stage.Vertex -> parms.Add("RbtVertIn rbt_in [[stage_in]]")
            | Stage.Fragment -> parms.Add("RbtFragIn rbt_in [[stage_in]]")
            | Compute _ -> ()

        // Builtin parameters
        match k.Stage with
        | Stage.Vertex ->
            if scan.UsedBuiltins.Contains Builtin.VertexIndex then
                parms.Add("uint rbt_vid [[vertex_id]]")
            if scan.UsedBuiltins.Contains Builtin.InstanceIndex then
                parms.Add("uint rbt_iid [[instance_id]]")
        | Stage.Fragment ->
            if scan.UsedBuiltins.Contains Builtin.FragCoord then
                parms.Add("float4 rbt_frag_coord [[position]]")
            if scan.UsedBuiltins.Contains Builtin.FrontFacing then
                parms.Add("bool rbt_front_facing [[front_facing]]")
        | Compute _ ->
            if scan.UsedBuiltins.Contains Builtin.WorkitemIdX
               || scan.UsedBuiltins.Contains Builtin.WorkitemIdY
               || scan.UsedBuiltins.Contains Builtin.WorkitemIdZ then
                parms.Add("uint3 rbt_lid [[thread_position_in_threadgroup]]")
            if scan.UsedBuiltins.Contains Builtin.WorkgroupIdX
               || scan.UsedBuiltins.Contains Builtin.WorkgroupIdY
               || scan.UsedBuiltins.Contains Builtin.WorkgroupIdZ then
                parms.Add("uint3 rbt_gid [[threadgroup_position_in_grid]]")
            if scan.UsedBuiltins.Contains Builtin.GlobalInvocationIdX
               || scan.UsedBuiltins.Contains Builtin.GlobalInvocationIdY
               || scan.UsedBuiltins.Contains Builtin.GlobalInvocationIdZ then
                parms.Add("uint3 rbt_tid [[thread_position_in_grid]]")
            if scan.UsedBuiltins.Contains Builtin.NumWorkgroupsX
               || scan.UsedBuiltins.Contains Builtin.NumWorkgroupsY
               || scan.UsedBuiltins.Contains Builtin.NumWorkgroupsZ then
                parms.Add("uint3 rbt_ng [[threadgroups_per_grid]]")
            if scan.UsedBuiltins.Contains Builtin.SubgroupId then
                parms.Add("uint rbt_sg_id [[simdgroup_index_in_threadgroup]]")
            if scan.UsedBuiltins.Contains Builtin.SubgroupLocalInvocationId then
                parms.Add("uint rbt_sg_lane [[thread_index_in_simdgroup]]")
            if scan.UsedBuiltins.Contains Builtin.SubgroupSize then
                parms.Add("uint rbt_sg_size [[threads_per_simdgroup]]")

        // --- Compact deterministic Metal slot assignment (handles arbitrary sparse bindings like D3D9 136/152/153) ---
        let bufMap = Dictionary<struct (int * int), int>()
        let texMap = Dictionary<struct (int * int), int>()
        let smpMap = Dictionary<struct (int * int), int>()
        let mutable nextBufSlot = 0
        let mutable nextTexSlot = 0
        let mutable nextSmpSlot = 0

        // Uniform buffers (deduplicated & sorted by (Set, Binding))
        let uniqueUbos =
            k.Uniforms
            |> List.map (fun u -> u.Set, u.Binding)
            |> List.distinct
            |> List.sort
        for (uSet, uBind) in uniqueUbos do
            let slot = nextBufSlot
            nextBufSlot <- nextBufSlot + 1
            bufMap.[struct (uSet, uBind)] <- slot
            usedBufSlots.Add slot
            parms.Add(sprintf "device const uint* ubo_%d_%d [[buffer(%d)]]" uSet uBind slot)

        // Storage buffers (deduplicated & sorted by Binding)
        let uniqueBufs =
            k.Buffers
            |> List.map (fun bf -> bf.Binding)
            |> List.distinct
            |> List.sort
        for bfBind in uniqueBufs do
            let slot = nextBufSlot
            nextBufSlot <- nextBufSlot + 1
            bufMap.[struct (0, bfBind)] <- slot
            usedBufSlots.Add slot
            let ptrTy =
                match scan.BufKinds.[bfBind] with
                | BufPlain -> "device uint*"
                | BufAtomicU32 -> "device atomic_uint*"
                | BufAtomicI32 -> "device atomic_int*"
            parms.Add(sprintf "%s buf_%d [[buffer(%d)]]" ptrTy bfBind slot)

        // Textures (deduplicated & sorted by Binding)
        let uniqueTexs =
            k.Textures
            |> List.map (fun tex -> tex.Binding)
            |> List.distinct
            |> List.sort
        for tBind in uniqueTexs do
            let kind = scan.TexKinds.[tBind]
            let slot = nextTexSlot
            nextTexSlot <- nextTexSlot + 1
            texMap.[struct (0, tBind)] <- slot
            usedTexSlots.Add(slot, kind)
            let texTy =
                match kind with
                | Tex2D -> "texture2d<float>"
                | Tex2DArray -> "texture2d_array<float>"
                | TexCube -> "texturecube<float>"
                | TexStorage2D -> "texture2d<float, access::read_write>"
            parms.Add(sprintf "%s tex_%d [[texture(%d)]]" texTy tBind slot)

        // Samplers (sorted for deterministic compact Metal sampler slots 0..15)
        let sortedSamplers = scan.UsedSamplers |> Seq.sort |> Seq.toArray
        for sbIdx in sortedSamplers do
            let slot = nextSmpSlot
            nextSmpSlot <- nextSmpSlot + 1
            smpMap.[struct (0, sbIdx)] <- slot
            usedSmpSlots.Add slot
            parms.Add(sprintf "sampler smp_%d [[sampler(%d)]]" sbIdx slot)

        let stageAttr =
            match k.Stage with
            | Stage.Vertex -> "vertex"
            | Stage.Fragment -> "fragment"
            | Compute _ -> "kernel"

        ln (sprintf "%s %s %s(" stageAttr retTyStr EntryPointName)
        for i in 0 .. parms.Count - 1 do
            let comma = if i < parms.Count - 1 then "," else ""
            ln (sprintf "    %s%s" parms.[i] comma)
        ln ") {"

        // Initialize output struct
        match k.Stage with
        | Stage.Vertex ->
            ln "    RbtVertOut rbt_out = {};"
            if opts.EmitPointSize then
                ln "    rbt_out.rbt_point_size = 1.0f;"
        | Stage.Fragment when hasFragOut ->
            ln "    RbtFragOut rbt_out = {};"
        | _ -> ()

        // Threadgroup shared memory
        if k.SharedBytes > 0 then
            let words = max 1 ((k.SharedBytes + 3) / 4)
            match scan.SharedKind with
            | BufPlain -> ln (sprintf "    threadgroup uint rbt_shared[%d];" words)
            | BufAtomicU32 -> ln (sprintf "    threadgroup atomic_uint rbt_shared[%d];" words)
            | BufAtomicI32 -> ln (sprintf "    threadgroup atomic_int rbt_shared[%d];" words)

        // Function-scope mutable locals (zero-initialized matching Software)
        for (vid, lty) in scan.Locals do
            ln (sprintf "    %s loc_%d = %s;" (tyMsl lty) vid (zeroInitMsl lty))

        // Hoisted cross-block SSA values (if any)
        let sortedHoisted = hoisted |> Seq.sort |> Seq.toArray
        for vid in sortedHoisted do
            let t = scan.ValTypes.[vid]
            ln (sprintf "    %s v%d = %s;" (tyMsl t) vid (zeroInitMsl t))

        // --- Body emission ---
        if useSwitchLoop then
            // General CFG switch-loop state-machine structurizer (works for ANY CFG, including irreducible!)
            ln (sprintf "    uint rbt_pc = %uu;" (uint32 (BlockId.index cfg.Entry)))
            ln "    while (true) {"
            ln "        switch (rbt_pc) {"
            for bid in cfg.Dom.RpoOrder do
                let bi = BlockId.index bid
                let blk = cfg.Blocks.[bi]
                ln (sprintf "            case %uu: {" (uint32 bi))
                for ins in blk.Instrs do
                    emitSingleInstr sb "                " k scan opts hoisted retStmt ins
                match blk.Term with
                | Jump tgt ->
                    ln (sprintf "                rbt_pc = %uu; break;" (uint32 (BlockId.index tgt)))
                | CondJump(c, tTgt, fTgt) ->
                    ln (sprintf "                rbt_pc = v%d ? %uu : %uu; break;" c (uint32 (BlockId.index tTgt)) (uint32 (BlockId.index fTgt)))
                | Ret ->
                    ln (sprintf "                %s" retStmt)
                | Kill ->
                    ln (sprintf "                discard_fragment(); %s" retStmt)
                ln "            }"
            ln (sprintf "            default: %s" retStmt)
            ln "        }"
            ln "    }"
        else
            // Clean structured MSL emission (with dead-code elimination after terminators)
            let rec emitStructured (depth: int) (blk: Block) : bool =
                let ind = String.replicate (depth * 4) " "
                let mutable term = false
                for ins in blk.Instrs do
                    if not term then
                        match ins with
                        | Instr.If(cond, thenBlk, elseBlk) ->
                            ln (sprintf "%sif (v%d) {" ind cond)
                            let tTerm = emitStructured (depth + 1) thenBlk
                            if not elseBlk.Instrs.IsEmpty then
                                ln (sprintf "%s} else {" ind)
                                let eTerm = emitStructured (depth + 1) elseBlk
                                ln (sprintf "%s}" ind)
                                if tTerm && eTerm then term <- true
                            else
                                ln (sprintf "%s}" ind)
                        | Instr.Loop body ->
                            ln (sprintf "%swhile (true) {" ind)
                            emitStructured (depth + 1) body |> ignore
                            ln (sprintf "%s}" ind)
                        | Instr.Break ->
                            ln (sprintf "%sbreak;" ind)
                            term <- true
                        | Instr.Continue ->
                            ln (sprintf "%scontinue;" ind)
                            term <- true
                        | Instr.Return ->
                            ln (sprintf "%s%s" ind retStmt)
                            term <- true
                        | Instr.Discard ->
                            ln (sprintf "%sdiscard_fragment(); %s" ind retStmt)
                            term <- true
                        | _ ->
                            emitSingleInstr sb ind k scan opts hoisted retStmt ins
                term

            let ended = emitStructured 1 k.Body
            if not ended then
                ln (sprintf "    %s" retStmt)

        ln "}"

        Ok {
            Source = sb.ToString()
            EntryName = EntryPointName
            Stage = k.Stage
            CubePairs = scan.CubePairs
            FlatTextures = scan.FlatTextures
            UsedBufferSlots = usedBufSlots.ToArray()
            UsedTextureSlots = usedTexSlots.ToArray()
            UsedSamplerSlots = usedSmpSlots.ToArray()
            BindingMaps = { Buffers = bufMap; Textures = texMap; Samplers = smpMap }
            Cfg = cfg
        }
    with ex ->
        Error (sprintf "MslCompiler.emit: %s" ex.Message)

/// Compile a Gpu.Ir.Kernel to MSL 2.4/3.0 using Rbt.Compiler.Core CFG/Dominator analysis.
let compileWithOptions (opts: MslCompileOptions) (k: Kernel) : Result<MslCompiledShader, string> =
    match Validate.kernel k with
    | Error e -> Error (sprintf "ir validation: %s" e)
    | Ok () ->
        let cfg = analyzeCfg k
        emitWithCfg opts k cfg

/// Compile a Gpu.Ir.Kernel to MSL 2.4/3.0 with default options (Vulkan/Software Y-flip enabled).
let compile (k: Kernel) : Result<MslCompiledShader, string> =
    compileWithOptions defaultOptions k

/// Emit MSL directly from a pre-built MslCfg (supports arbitrary/irreducible CFGs via switch-loop fallback).
let compileFromCfg (opts: MslCompileOptions) (k: Kernel) (cfg: MslCfg) : Result<MslCompiledShader, string> =
    match Validate.kernel k with
    | Error e -> Error (sprintf "ir validation: %s" e)
    | Ok () -> emitWithCfg opts k cfg
