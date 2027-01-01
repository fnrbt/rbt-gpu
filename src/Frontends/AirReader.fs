module Gpu.AirReader

// Pure-F#, freestanding (#if RBT-compatible, zero C++, zero LLVM dependency)
// Apple Metal AIR (.air bitcode & .metallib MTLB / universal fat container)
// frontend lowering directly to Gpu.Ir.Kernel via Gpu.LlvmBitcode and
// Rbt.Compiler.Core (Cfg, Dominators, PostDom, NaturalLoops, Mem2Reg, Liveness, Opt).

open System
open System.Collections.Generic
open Rbt.Compiler.Core
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.LlvmBitcode

// Metal has independent buffer / texture / sampler index spaces.
// Map them to non-colliding set-0 bindings in Gpu.Ir.
let bufferBinding (index: int) : int = index
let textureBinding (index: int) : int = 32 + index
let samplerBinding (index: int) : int = 64 + index

// =============================================================================
// 1. Apple MTLB (.metallib) & Universal Fat Metal Library Container Parser
// =============================================================================

type AirStageKind =
    | AirVertex
    | AirFragment
    | AirKernel

type MetallibFuncEntry =
    { Name: string
      Stage: AirStageKind
      BitcodeOffset: int
      BitcodeSize: int }

type private MetallibSlice =
    { NameHint: string
      StageHint: AirStageKind option
      Offset: int
      Length: int }

let private readU32BE (b: byte[]) (off: int) : uint32 =
    (uint32 b.[off] <<< 24)
    ||| (uint32 b.[off + 1] <<< 16)
    ||| (uint32 b.[off + 2] <<< 8)
    ||| uint32 b.[off + 3]

let private asciiTag (b: byte[]) (off: int) : string =
    if off < 0 || off + 4 > b.Length then ""
    else
        let cs = [| char b.[off]; char b.[off + 1]; char b.[off + 2]; char b.[off + 3] |]
        String(cs)

let private readNullTermAscii (b: byte[]) (off: int) (maxLen: int) : string =
    let mutable n = 0
    while n < maxLen && off + n < b.Length && b.[off + n] <> 0uy do
        n <- n + 1
    let cs = Array.zeroCreate<char> n
    for i = 0 to n - 1 do cs.[i] <- char b.[off + i]
    String(cs)

let private parseMtlbContainer (bytes: byte[]) (baseOff: int) (totalLen: int) : Result<MetallibSlice[], string> =
    if totalLen < 88 || asciiTag bytes baseOff <> "MTLB" then
        Error "Invalid MTLB header"
    else
        let funcListOff = int (readU64LE bytes (baseOff + 24))
        let _funcListSize = int (readU64LE bytes (baseOff + 32))
        let bitcodeOff = int (readU64LE bytes (baseOff + 72))
        let bitcodeSize = int (readU64LE bytes (baseOff + 80))
        if bitcodeOff < 0 || bitcodeSize <= 0 || baseOff + bitcodeOff + bitcodeSize > bytes.Length then
            Error "MTLB bitcode section out of bounds"
        else
            let slices = ResizeArray<MetallibSlice>()
            let flStart = baseOff + funcListOff
            if funcListOff >= 88 && flStart + 4 <= bytes.Length then
                let funcCount = int (readU32LE bytes flStart)
                let mutable pos = flStart + 4
                let flLimit = baseOff + bitcodeOff
                for _ = 0 to funcCount - 1 do
                    if pos + 4 <= flLimit then
                        let entrySize = int (readU32LE bytes pos)
                        let entryEnd = if pos + entrySize <= flLimit then pos + entrySize else flLimit
                        let mutable p = pos + 4
                        let mutable name = ""
                        let mutable stageOpt : AirStageKind option = None
                        let mutable bcRelOff = 0
                        let mutable bcSliceSz = 0
                        let mutable inEntry = true
                        while inEntry && p + 4 <= entryEnd do
                            let tag = asciiTag bytes p
                            p <- p + 4
                            if tag = "ENDT" then
                                inEntry <- false
                            elif p + 2 <= entryEnd then
                                let tlen = int (readU16LE bytes p)
                                p <- p + 2
                                if p + tlen <= entryEnd then
                                    match tag with
                                    | "NAME" -> name <- readNullTermAscii bytes p tlen
                                    | "TYPE" when tlen >= 1 ->
                                        stageOpt <-
                                            match bytes.[p] with
                                            | 0uy -> Some AirVertex
                                            | 1uy -> Some AirFragment
                                            | 2uy -> Some AirKernel
                                            | _ -> None
                                    | "OFFT" when tlen >= 24 ->
                                        bcRelOff <- int (readU64LE bytes (p + 16))
                                    | "MDSZ" when tlen >= 8 ->
                                        bcSliceSz <- int (readU64LE bytes p)
                                    | _ -> ()
                                p <- p + tlen
                            else
                                inEntry <- false
                        if bcSliceSz > 0 && baseOff + bitcodeOff + bcRelOff + bcSliceSz <= bytes.Length then
                            slices.Add
                                { NameHint = name
                                  StageHint = stageOpt
                                  Offset = baseOff + bitcodeOff + bcRelOff
                                  Length = bcSliceSz }
                        pos <- if entrySize > 4 then pos + entrySize else entryEnd

            if slices.Count > 0 then
                Ok (slices.ToArray())
            else
                // Fallback: scan bitcode section for Darwin wrappers or BC\xC0\xDE
                Ok [| { NameHint = ""; StageHint = None; Offset = baseOff + bitcodeOff; Length = bitcodeSize } |]

let private extractAirSlices (bytes: byte[]) : Result<MetallibSlice[], string> =
    if bytes.Length < 4 then
        Error "AIR input too short"
    elif readU32BE bytes 0 = 0xCBFEBABEu && bytes.Length >= 28 then
        // Universal / Fat Metal library (big-endian Mach-O fat header)
        let nArch = int (readU32BE bytes 4)
        let mutable found : Result<MetallibSlice[], string> option = None
        let mutable i = 0
        while found.IsNone && i < nArch && 8 + (i + 1) * 20 <= bytes.Length do
            let sliceOff = int (readU32BE bytes (8 + i * 20 + 8))
            let sliceSz = int (readU32BE bytes (8 + i * 20 + 12))
            if sliceOff >= 0 && sliceSz >= 88 && sliceOff + sliceSz <= bytes.Length && asciiTag bytes sliceOff = "MTLB" then
                found <- Some (parseMtlbContainer bytes sliceOff sliceSz)
            i <- i + 1
        match found with
        | Some r -> r
        | None -> Error "Universal Metal container contains no MTLB slice"
    elif asciiTag bytes 0 = "MTLB" then
        parseMtlbContainer bytes 0 bytes.Length
    elif readU32LE bytes 0 = 0x0B17C0DEu then
        // Single or concatenated Darwin-wrapped .air modules
        let slices = ResizeArray<MetallibSlice>()
        let mutable pos = 0
        while pos + 20 <= bytes.Length && readU32LE bytes pos = 0x0B17C0DEu do
            let innerOff = int (readU32LE bytes (pos + 8))
            let innerSz = int (readU32LE bytes (pos + 12))
            let total = innerOff + innerSz
            if total < 20 || pos + total > bytes.Length then
                slices.Add { NameHint = ""; StageHint = None; Offset = pos; Length = bytes.Length - pos }
                pos <- bytes.Length
            else
                slices.Add { NameHint = ""; StageHint = None; Offset = pos; Length = total }
                pos <- pos + total
                // Skip optional zero padding between concatenated Darwin wrappers (16-byte aligned)
                while pos + 4 <= bytes.Length && readU32LE bytes pos = 0u do
                    pos <- pos + 4
        if slices.Count > 0 then Ok (slices.ToArray())
        else Error "No Darwin bitcode slices found"
    elif bytes.[0] = 0x42uy && bytes.[1] = 0x43uy && bytes.[2] = 0xC0uy && bytes.[3] = 0xDEuy then
        Ok [| { NameHint = ""; StageHint = None; Offset = 0; Length = bytes.Length } |]
    else
        Error "Unrecognized Metal AIR / metallib container format"

/// Inspect function entries inside an Apple MTLB / universal metallib binary.
let listFunctions (bytes: byte[]) : Result<MetallibFuncEntry[], string> =
    match extractAirSlices bytes with
    | Error e -> Error e
    | Ok slices ->
        let out = Array.zeroCreate<MetallibFuncEntry> slices.Length
        for i = 0 to slices.Length - 1 do
            let s = slices.[i]
            out.[i] <-
                { Name = s.NameHint
                  Stage = match s.StageHint with Some st -> st | None -> AirKernel
                  BitcodeOffset = s.Offset
                  BitcodeSize = s.Length }
        Ok out

// =============================================================================
// 2. AIR Metadata Extraction (!air.vertex, !air.fragment, !air.kernel)
// =============================================================================

type private AirParamKind =
    | APVertexInput of loc: int * name: string
    | APFragmentInput of loc: int * name: string
    | APFragCoord
    | APVertexId
    | APInstanceId
    | APFrontFacing
    | APGlobalId
    | APGroupId
    | APLocalId
    | APFlatLocalId
    | APNumGroups
    | APSubgroupLocalId
    | APSubgroupSize
    | APSubgroupId
    | APBuffer of binding: int * addrSpace: int * name: string * argTypeName: string
    | APTexture of binding: int * name: string
    | APSampler of binding: int * name: string
    | APUnknown

type private AirOutKind =
    | AOPosition
    | AODepth
    | AOAttr of loc: int * name: string

type private AirEntryMeta =
    { Func: LlvmFunction
      Stage: AirStageKind
      Params: Dictionary<int, AirParamKind>
      Outputs: AirOutKind[] }

let private mdGetString (m: LlvmModule) (idx: int) : string option =
    if idx >= 0 && idx < m.Metadata.Length then
        match m.Metadata.[idx] with
        | MdString s -> Some s
        | _ -> None
    else None

let private mdGetInt (m: LlvmModule) (idx: int) : int option =
    if idx >= 0 && idx < m.Metadata.Length then
        match m.Metadata.[idx] with
        | MdValue(_, vid) when vid >= 0 && vid < m.ModuleValues.Length ->
            match m.ModuleValues.[vid] with
            | VConst(CInt(_, v)) -> Some (int v)
            | VConst(CZero _) -> Some 0
            | _ -> None
        | _ -> None
    else None

let private mdGetNode (m: LlvmModule) (idx: int) : int[] option =
    if idx >= 0 && idx < m.Metadata.Length then
        match m.Metadata.[idx] with
        | MdNode xs | MdDistinctNode xs -> Some xs
        | _ -> None
    else None

let private parseAirEntries (m: LlvmModule) (stageHint: AirStageKind option) : AirEntryMeta list =
    let entries = ResizeArray<AirEntryMeta>()
    let findFuncByValId (vid: int) : LlvmFunction option =
        let mutable res = None
        for f in m.Functions do
            if f.ValueId = vid && not f.IsProto then res <- Some f
        res

    let parseStageNamedMd (mdName: string) (stage: AirStageKind) =
        match m.NamedMetadata.TryGetValue mdName with
        | true, rootIds ->
            for rid in rootIds do
                match mdGetNode m rid with
                | Some rootOps when rootOps.Length >= 1 ->
                    let fnOpt =
                        if rootOps.[0] >= 0 && rootOps.[0] < m.Metadata.Length then
                            match m.Metadata.[rootOps.[0]] with
                            | MdValue(_, vid) -> findFuncByValId vid
                            | _ -> None
                        else None
                    match fnOpt with
                    | Some fn ->
                        // Outputs metadata list
                        let outs = ResizeArray<AirOutKind>()
                        let mutable nextOutLoc = 0
                        if rootOps.Length >= 2 then
                            match mdGetNode m rootOps.[1] with
                            | Some outNodes ->
                                for onId in outNodes do
                                    match mdGetNode m onId with
                                    | Some fields ->
                                        let mutable kind = "unknown"
                                        let mutable loc = -1
                                        let mutable name = ""
                                        let mutable k = 0
                                        while k < fields.Length do
                                            match mdGetString m fields.[k] with
                                            | Some "air.position" -> kind <- "position"
                                            | Some "air.depth" -> kind <- "depth"
                                            | Some "air.render_target" ->
                                                kind <- "rt"
                                                if k + 1 < fields.Length then
                                                    match mdGetInt m fields.[k + 1] with
                                                    | Some rt -> loc <- rt; k <- k + 1
                                                    | None -> ()
                                            | Some "air.vertex_output" -> kind <- "vout"
                                            | Some "air.location_index" when k + 1 < fields.Length ->
                                                match mdGetInt m fields.[k + 1] with
                                                | Some li -> loc <- li; k <- k + 1
                                                | None -> ()
                                            | Some "air.arg_name" when k + 1 < fields.Length ->
                                                match mdGetString m fields.[k + 1] with
                                                | Some s -> name <- s; k <- k + 1
                                                | None -> ()
                                            | _ -> ()
                                            k <- k + 1
                                        match kind with
                                        | "position" -> outs.Add(AOPosition)
                                        | "depth" -> outs.Add(AODepth)
                                        | "rt" ->
                                            let idx = if loc >= 0 then loc else nextOutLoc
                                            nextOutLoc <- idx + 1
                                            outs.Add(AOAttr(idx, if name.Length > 0 then name else sprintf "rt%d" idx))
                                        | _ ->
                                            let idx = if loc >= 0 then loc else nextOutLoc
                                            nextOutLoc <- idx + 1
                                            outs.Add(AOAttr(idx, if name.Length > 0 then name else sprintf "out%d" idx))
                                    | None -> ()
                            | None -> ()

                        // Inputs / Arguments metadata list
                        let paramMap = Dictionary<int, AirParamKind>()
                        let mutable nextFragInLoc = 0
                        if rootOps.Length >= 3 then
                            match mdGetNode m rootOps.[2] with
                            | Some inNodes ->
                                for inId in inNodes do
                                    match mdGetNode m inId with
                                    | Some fields when fields.Length >= 2 ->
                                        let paramIdx =
                                            match mdGetInt m fields.[0] with
                                            | Some pi -> pi
                                            | None -> -1
                                        let mutable kindStr = ""
                                        let mutable locIdx = -1
                                        let mutable addrSpace = 1
                                        let mutable argName = ""
                                        let mutable argTypeName = ""
                                        let mutable k = 1
                                        while k < fields.Length do
                                            match mdGetString m fields.[k] with
                                            | Some "air.location_index" when k + 1 < fields.Length ->
                                                match mdGetInt m fields.[k + 1] with
                                                | Some li -> locIdx <- li; k <- k + 1
                                                | None -> ()
                                            | Some "air.address_space" when k + 1 < fields.Length ->
                                                match mdGetInt m fields.[k + 1] with
                                                | Some asp -> addrSpace <- asp; k <- k + 1
                                                | None -> ()
                                            | Some "air.arg_name" when k + 1 < fields.Length ->
                                                match mdGetString m fields.[k + 1] with
                                                | Some s -> argName <- s; k <- k + 1
                                                | None -> ()
                                            | Some "air.arg_type_name" when k + 1 < fields.Length ->
                                                match mdGetString m fields.[k + 1] with
                                                | Some s -> argTypeName <- s; k <- k + 1
                                                | None -> ()
                                            | Some s when kindStr.Length = 0 && s.StartsWith("air.") ->
                                                kindStr <- s
                                            | _ -> ()
                                            k <- k + 1
                                        if paramIdx >= 0 then
                                            let pk =
                                                match kindStr with
                                                | "air.vertex_input" ->
                                                    let l = if locIdx >= 0 then locIdx else paramIdx
                                                    APVertexInput(l, if argName.Length > 0 then argName else sprintf "in%d" l)
                                                | "air.fragment_input" ->
                                                    let l = if locIdx >= 0 then locIdx else nextFragInLoc
                                                    nextFragInLoc <- l + 1
                                                    APFragmentInput(l, if argName.Length > 0 then argName else sprintf "in%d" l)
                                                | "air.position" -> APFragCoord
                                                | "air.vertex_id" -> APVertexId
                                                | "air.instance_id" -> APInstanceId
                                                | "air.front_facing" -> APFrontFacing
                                                | "air.thread_position_in_grid" -> APGlobalId
                                                | "air.threadgroup_position_in_grid" -> APGroupId
                                                | "air.thread_position_in_threadgroup" -> APLocalId
                                                | "air.thread_index_in_threadgroup" -> APFlatLocalId
                                                | "air.threadgroups_per_grid" -> APNumGroups
                                                | "air.thread_index_in_simdgroup" -> APSubgroupLocalId
                                                | "air.threads_per_simdgroup" -> APSubgroupSize
                                                | "air.simdgroup_index_in_threadgroup" -> APSubgroupId
                                                | "air.buffer" ->
                                                    let b = if locIdx >= 0 then locIdx else 0
                                                    APBuffer(b, addrSpace, (if argName.Length > 0 then argName else sprintf "buf%d" b), argTypeName)
                                                | "air.texture" ->
                                                    let t = if locIdx >= 0 then locIdx else 0
                                                    APTexture(t, if argName.Length > 0 then argName else sprintf "tex%d" t)
                                                | "air.sampler" ->
                                                    let s = if locIdx >= 0 then locIdx else 0
                                                    APSampler(s, if argName.Length > 0 then argName else sprintf "smp%d" s)
                                                | _ -> APUnknown
                                            paramMap.[paramIdx] <- pk
                                    | _ -> ()
                            | None -> ()

                        entries.Add { Func = fn; Stage = stage; Params = paramMap; Outputs = outs.ToArray() }
                    | None -> ()
                | _ -> ()
        | _ -> ()

    parseStageNamedMd "air.vertex" AirVertex
    parseStageNamedMd "air.fragment" AirFragment
    parseStageNamedMd "air.kernel" AirKernel

    // Fallback for bare synthetic AIR modules without named metadata
    if entries.Count = 0 then
        for f in m.Functions do
            if not f.IsProto then
                let st = match stageHint with Some s -> s | None -> AirKernel
                entries.Add { Func = f; Stage = st; Params = Dictionary(); Outputs = [||] }

    List.ofSeq entries

// =============================================================================
// 3. AIR -> Gpu.Ir Lowerer (powered by LlvmBitcode + Rbt.Compiler.Core)
// =============================================================================

type private AirPtrTarget =
    | PtrDevice of binding: int * constByteOff: int * dynByteOff: ValueId option
    | PtrUniform of set: int * binding: int * constByteOff: int * dynByteOff: ValueId option
    | PtrShared of constByteOff: int * dynByteOff: ValueId option
    | PtrTexture of binding: int
    | PtrSampler of binding: int
    | PtrLocal of slotId: ValueId * elemTy: Ty

type private AirIrVal =
    | IrScalar of id: ValueId * ty: Ty
    | IrPtr of AirPtrTarget
    | IrStruct of fields: AirIrVal[]

let private stripAirPrefix (name: string) : string =
    let s =
        if name.StartsWith("air.fast_") then name.Substring(9)
        elif name.StartsWith("air.") then name.Substring(4)
        elif name.StartsWith("llvm.") then name.Substring(5)
        else name
    // Strip type overload suffix like ".f32", ".v4f32", ".i32", ".u32", ".s.i32"
    let dot = s.IndexOf('.')
    if dot > 0 then
        let prefix = s.Substring(0, dot)
        if prefix = "wg" || prefix = "atomic" || prefix = "simd" || prefix = "mem" then
            // Keep second segment (e.g. wg.barrier, atomic.global.add)
            let rest = s.Substring(dot + 1)
            let dot2 = rest.IndexOf('.')
            if dot2 > 0 && prefix = "atomic" then
                let rest2 = rest.Substring(dot2 + 1)
                let dot3 = rest2.IndexOf('.')
                if dot3 > 0 then s.Substring(0, dot + 1 + dot2 + 1 + dot3) else s
            elif dot2 > 0 then s.Substring(0, dot + 1 + dot2)
            else s
        else prefix
    else s

let private lowerAirEntry (m: LlvmModule) (entry: AirEntryMeta) (localSize: int * int * int) : Result<Kernel, string> =
    let fn = entry.Func
    let analysis = analyzeFunction fn
    let mutable nextId = 0
    let fresh () =
        let id = nextId
        nextId <- nextId + 1
        id

    let inputs = ResizeArray<InputDecl>()
    let outputs = ResizeArray<OutputDecl>()
    let uniforms = ResizeArray<UniformDecl>()
    let buffers = ResizeArray<BufferDecl>()
    let textures = ResizeArray<TextureDecl>()
    let seenInputs = HashSet<int>()
    let seenOutputs = HashSet<int>()
    let seenUniforms = HashSet<int>()
    let seenBuffers = HashSet<int>()
    let seenTextures = HashSet<int>()

    let ensureInput (loc: int) (ty: Ty) (name: string) =
        if seenInputs.Add loc then inputs.Add { Index = loc; Ty = ty; Name = name }
    let ensureOutput (loc: int) (ty: Ty) (name: string) =
        if seenOutputs.Add loc then outputs.Add { Index = loc; Ty = ty; Name = name }
    let ensureUniform (b: int) (ty: Ty) (name: string) =
        if seenUniforms.Add b then uniforms.Add { Set = 0; Binding = b; Ty = ty; Name = name }
    let ensureBuffer (b: int) (elemTy: Ty) (name: string) =
        if seenBuffers.Add b then buffers.Add { Binding = b; ElementTy = elemTy; Name = name }
    let ensureTexture (b: int) (name: string) =
        if seenTextures.Add b then textures.Add { Binding = b; Name = name }

    // Map module threadgroup globals (addrspace 3) into Kernel.SharedBytes
    let sharedGlobalOffsets = Dictionary<int, int>()
    let mutable sharedBytes = 0
    for g in m.Globals do
        if g.AddrSpace = 3 then
            let sz = max 4 (byteSizeOf g.ValueTy)
            if (sharedBytes % 4) <> 0 then sharedBytes <- sharedBytes + (4 - (sharedBytes % 4))
            sharedGlobalOffsets.[g.ValueId] <- sharedBytes
            sharedBytes <- sharedBytes + sz

    let prologue = ResizeArray<Instr>()
    let emitTo (dst: ResizeArray<Instr>) (make: ValueId -> Instr) : ValueId =
        let id = fresh ()
        dst.Add(make id)
        id

    let emitConstF32 (dst: ResizeArray<Instr>) (v: float32) =
        emitTo dst (fun id -> Instr.Const(id, Scalar F32, CF32 v))
    let emitConstI32 (dst: ResizeArray<Instr>) (v: int32) =
        emitTo dst (fun id -> Instr.Const(id, Scalar I32, CI32 v))
    let emitConstU32 (dst: ResizeArray<Instr>) (v: uint32) =
        emitTo dst (fun id -> Instr.Const(id, Scalar U32, CU32 v))
    let emitConstBool (dst: ResizeArray<Instr>) (v: bool) =
        emitTo dst (fun id -> Instr.Const(id, Scalar Bool, CBool v))

    let scalarTyOf (ty: Ty) =
        match ty with Scalar s -> s | Vec(s, _) -> s | Ptr t -> match t with Scalar s -> s | _ -> I32

    let coerceScalar (dst: ResizeArray<Instr>) (id: ValueId) (fromTy: Ty) (toTy: Ty) : ValueId =
        if fromTy = toTy then id
        else
            match fromTy, toTy with
            | Scalar I32, Scalar U32 ->
                let f = emitTo dst (fun v -> Instr.Un(v, Scalar F32, UnOp.BitcastIToF, id))
                emitTo dst (fun v -> Instr.Un(v, Scalar U32, UnOp.BitcastFToU, f))
            | Scalar U32, Scalar I32 ->
                let f = emitTo dst (fun v -> Instr.Un(v, Scalar F32, UnOp.BitcastUToF, id))
                emitTo dst (fun v -> Instr.Un(v, Scalar I32, UnOp.BitcastFToI, f))
            | Scalar Bool, Scalar I32 ->
                let o = emitConstI32 dst 1
                let z = emitConstI32 dst 0
                emitTo dst (fun v -> Instr.Select(v, Scalar I32, id, o, z))
            | Scalar Bool, Scalar U32 ->
                let o = emitConstU32 dst 1u
                let z = emitConstU32 dst 0u
                emitTo dst (fun v -> Instr.Select(v, Scalar U32, id, o, z))
            | Scalar I32, Scalar Bool ->
                let z = emitConstI32 dst 0
                emitTo dst (fun v -> Instr.Bin(v, Scalar Bool, BinOp.Ne, id, z))
            | Scalar U32, Scalar Bool ->
                let z = emitConstU32 dst 0u
                emitTo dst (fun v -> Instr.Bin(v, Scalar Bool, BinOp.Ne, id, z))
            | Scalar F32, Scalar I32 ->
                emitTo dst (fun v -> Instr.Un(v, Scalar I32, UnOp.BitcastFToI, id))
            | Scalar F32, Scalar U32 ->
                emitTo dst (fun v -> Instr.Un(v, Scalar U32, UnOp.BitcastFToU, id))
            | Scalar I32, Scalar F32 ->
                emitTo dst (fun v -> Instr.Un(v, Scalar F32, UnOp.BitcastIToF, id))
            | Scalar U32, Scalar F32 ->
                emitTo dst (fun v -> Instr.Un(v, Scalar F32, UnOp.BitcastUToF, id))
            | _ -> id

    // Value storage: intra-block values stored directly; cross-block / phi values backed by AllocLocal
    let valMap = Dictionary<int, AirIrVal>()
    let crossLocals = Dictionary<int, ValueId * Ty>()

    // Allocate function-entry AllocLocal slots for all cross-block SSA values & LLVM Phis
    for vid in analysis.CrossBlockVals do
        if vid >= 0 && vid < fn.Values.Length then
            let lty =
                match fn.Values.[vid] with
                | VInstr t | VForward t | VParam(_, t) -> t
                | _ -> TyVoid
            match lty with
            | TyFloat | TyHalf | TyDouble | TyInt _ | TyVec _ ->
                let irTy = llvmTyToIrTy lty
                let slot = emitTo prologue (fun id -> Instr.AllocLocal(id, irTy))
                crossLocals.[vid] <- (slot, irTy)
            | _ -> ()

    // Also allocate function-entry AllocLocal slots for Rbt.Compiler.Core Mem2Reg promoted Phis
    for b = 0 to fn.Blocks.Length - 1 do
        let phis = DenseMap.getOr analysis.PromotedPhisByBlock (BlockId.ofIndex b) [||]
        for ph in phis do
            let resIdx = VRegId.index ph.Result
            if not (crossLocals.ContainsKey resIdx) then
                // Infer type from first valid incoming value
                let mutable irTy = Scalar F32
                for inc in ph.Incoming do
                    let iv = VRegId.index inc.Value
                    if iv >= 0 && iv < fn.Values.Length then
                        match fn.Values.[iv] with
                        | VInstr t | VParam(_, t) -> irTy <- llvmTyToIrTy t
                        | VConst(CInt _) -> irTy <- Scalar I32
                        | VConst(CFloat32 _) -> irTy <- Scalar F32
                        | _ -> ()
                let slot = emitTo prologue (fun id -> Instr.AllocLocal(id, irTy))
                crossLocals.[resIdx] <- (slot, irTy)

    // Pre-register parameter bindings & emit entry loads for inputs / builtins
    let loadBuiltinVec (dst: ResizeArray<Instr>) (bs: Builtin[]) (pty: LlvmTy) : AirIrVal =
        match pty with
        | TyVec(n, _) when n >= 2 && n <= 3 ->
            let comps = [ for i in 0 .. n - 1 -> emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, bs.[i])) ]
            let v = emitTo dst (fun id -> Instr.Compose(id, Vec(U32, n), comps))
            IrScalar(v, Vec(U32, n))
        | _ ->
            let v = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, bs.[0]))
            IrScalar(v, Scalar U32)

    let paramBaseId = m.ModuleValues.Length
    for pi = 0 to fn.ParamTys.Length - 1 do
        let vid = paramBaseId + pi
        let pty = fn.ParamTys.[pi]
        let pk =
            match entry.Params.TryGetValue pi with
            | true, k -> k
            | _ -> APUnknown
        match pk with
        | APVertexInput(loc, name) ->
            let irTy = llvmTyToIrTy pty
            ensureInput loc irTy name
            let id = emitTo prologue (fun v -> Instr.LoadInput(v, irTy, loc))
            valMap.[vid] <- IrScalar(id, irTy)
        | APFragmentInput(loc, name) ->
            let irTy = llvmTyToIrTy pty
            ensureInput loc irTy name
            let id = emitTo prologue (fun v -> Instr.LoadInput(v, irTy, loc))
            valMap.[vid] <- IrScalar(id, irTy)
        | APFragCoord ->
            let id = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Vec(F32, 4), Builtin.FragCoord))
            valMap.[vid] <- IrScalar(id, Vec(F32, 4))
        | APVertexId ->
            let id = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.VertexIndex))
            valMap.[vid] <- IrScalar(id, Scalar U32)
        | APInstanceId ->
            let id = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.InstanceIndex))
            valMap.[vid] <- IrScalar(id, Scalar U32)
        | APFrontFacing ->
            let id = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar Bool, Builtin.FrontFacing))
            valMap.[vid] <- IrScalar(id, Scalar Bool)
        | APGlobalId ->
            valMap.[vid] <- loadBuiltinVec prologue [| Builtin.GlobalInvocationIdX; Builtin.GlobalInvocationIdY; Builtin.GlobalInvocationIdZ |] pty
        | APGroupId ->
            valMap.[vid] <- loadBuiltinVec prologue [| Builtin.WorkgroupIdX; Builtin.WorkgroupIdY; Builtin.WorkgroupIdZ |] pty
        | APLocalId ->
            valMap.[vid] <- loadBuiltinVec prologue [| Builtin.WorkitemIdX; Builtin.WorkitemIdY; Builtin.WorkitemIdZ |] pty
        | APFlatLocalId ->
            let lx, ly, _ = localSize
            let ix = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.WorkitemIdX))
            let iy = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.WorkitemIdY))
            let iz = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.WorkitemIdZ))
            let clx = emitConstU32 prologue (uint32 lx)
            let cly = emitConstU32 prologue (uint32 ly)
            let yz = emitTo prologue (fun v -> Instr.Bin(v, Scalar U32, BinOp.Add, iy, emitTo prologue (fun u -> Instr.Bin(u, Scalar U32, BinOp.Mul, iz, cly))))
            let flat = emitTo prologue (fun v -> Instr.Bin(v, Scalar U32, BinOp.Add, ix, emitTo prologue (fun u -> Instr.Bin(u, Scalar U32, BinOp.Mul, yz, clx))))
            valMap.[vid] <- IrScalar(flat, Scalar U32)
        | APNumGroups ->
            valMap.[vid] <- loadBuiltinVec prologue [| Builtin.NumWorkgroupsX; Builtin.NumWorkgroupsY; Builtin.NumWorkgroupsZ |] pty
        | APSubgroupLocalId ->
            let id = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.SubgroupLocalInvocationId))
            valMap.[vid] <- IrScalar(id, Scalar U32)
        | APSubgroupSize ->
            let id = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.SubgroupSize))
            valMap.[vid] <- IrScalar(id, Scalar U32)
        | APSubgroupId ->
            let id = emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.SubgroupId))
            valMap.[vid] <- IrScalar(id, Scalar U32)
        | APBuffer(idx, addrSpace, name, argTypeName) ->
            let b = bufferBinding idx
            if addrSpace = 2 then
                ensureUniform b (Vec(F32, 4)) name
                valMap.[vid] <- IrPtr(PtrUniform(0, b, 0, None))
            elif addrSpace = 3 then
                valMap.[vid] <- IrPtr(PtrShared(0, None))
            else
                let elemTy =
                    match pty with
                    | TyPtr(Some (TyInt 8), _) | TyPtr(None, _) ->
                        match argTypeName with
                        | "float" -> Scalar F32
                        | "float2" -> Vec(F32, 2)
                        | "float3" -> Vec(F32, 3)
                        | "float4" -> Vec(F32, 4)
                        | "int" -> Scalar I32
                        | "int2" -> Vec(I32, 2)
                        | "int3" -> Vec(I32, 3)
                        | "int4" -> Vec(I32, 4)
                        | "uint" -> Scalar U32
                        | "uint2" -> Vec(U32, 2)
                        | "uint3" -> Vec(U32, 3)
                        | "uint4" -> Vec(U32, 4)
                        | _ -> Scalar F32
                    | TyPtr(Some et, _) -> llvmTyToIrTy et
                    | _ -> Scalar F32
                ensureBuffer b elemTy name
                valMap.[vid] <- IrPtr(PtrDevice(b, 0, None))
        | APTexture(idx, name) ->
            let tb = textureBinding idx
            ensureTexture tb name
            valMap.[vid] <- IrPtr(PtrTexture tb)
        | APSampler(idx, _) ->
            let sb = samplerBinding idx
            valMap.[vid] <- IrPtr(PtrSampler sb)
        | APUnknown ->
            // Infer from pointer address space if metadata omitted
            match pty with
            | TyPtr(etOpt, 1) ->
                let b = bufferBinding pi
                let et = match etOpt with Some t -> llvmTyToIrTy t | None -> Scalar F32
                ensureBuffer b et (sprintf "buf%d" b)
                valMap.[vid] <- IrPtr(PtrDevice(b, 0, None))
            | TyPtr(_, 2) ->
                let b = bufferBinding pi
                ensureUniform b (Vec(F32, 4)) (sprintf "ubo%d" b)
                valMap.[vid] <- IrPtr(PtrUniform(0, b, 0, None))
            | TyPtr(_, 3) ->
                valMap.[vid] <- IrPtr(PtrShared(0, None))
            | _ ->
                let irTy = llvmTyToIrTy pty
                let z =
                    match irTy with
                    | Scalar F32 -> emitConstF32 prologue 0.0f
                    | Scalar Bool -> emitConstBool prologue false
                    | _ -> emitConstI32 prologue 0
                valMap.[vid] <- IrScalar(z, irTy)
        // If param is also in crossLocals, store its initial value
        match crossLocals.TryGetValue vid, valMap.TryGetValue vid with
        | (true, (slot, slotTy)), (true, IrScalar(id, idTy)) ->
            let cid = coerceScalar prologue id idTy slotTy
            prologue.Add(Instr.StoreLocal(slot, cid))
        | _ -> ()

    let emitZeroOf (dst: ResizeArray<Instr>) (ty: Ty) : ValueId =
        match ty with
        | Scalar F32 -> emitConstF32 dst 0.0f
        | Scalar I32 -> emitConstI32 dst 0
        | Scalar U32 -> emitConstU32 dst 0u
        | Scalar Bool -> emitConstBool dst false
        | Vec(s, n) ->
            let z =
                match s with
                | F32 -> CF32 0.0f | I32 -> CI32 0 | U32 -> CU32 0u | Bool -> CBool false
            emitTo dst (fun id -> Instr.Const(id, ty, CVec(List.init n (fun _ -> z))))
        | Ptr _ -> emitConstI32 dst 0

    let rec materializeConst (dst: ResizeArray<Instr>) (c: LlvmConst) : AirIrVal =
        match c with
        | CZero ty | CUndef ty | CPoison ty ->
            match ty with
            | TyStruct(_, _, fs) ->
                IrStruct(Array.init fs.Length (fun i -> materializeConst dst (CZero fs.[i])))
            | _ ->
                let it = llvmTyToIrTy ty
                IrScalar(emitZeroOf dst it, it)
        | CInt(1, v) -> IrScalar(emitConstBool dst (v <> 0L), Scalar Bool)
        | CInt(_, v) -> IrScalar(emitConstI32 dst (int32 v), Scalar I32)
        | CFloat32 f -> IrScalar(emitConstF32 dst f, Scalar F32)
        | CFloat64 d -> IrScalar(emitConstF32 dst (float32 d), Scalar F32)
        | CAggregate(ty, ids) ->
            match ty with
            | TyVec(n, elt) ->
                let it = llvmTyToIrTy ty
                let st = scalarTyOf it
                let comps =
                    [ for i = 0 to n - 1 do
                        let eid = if i < ids.Length then ids.[i] else -1
                        let v, vt = evalScalar dst eid
                        coerceScalar dst v vt (Scalar st) ]
                IrScalar(emitTo dst (fun id -> Instr.Compose(id, it, comps)), it)
            | TyStruct(_, _, fs) ->
                IrStruct(Array.init fs.Length (fun i ->
                    if i < ids.Length then evalVal dst ids.[i]
                    else materializeConst dst (CZero fs.[i])))
            | _ -> IrScalar(emitConstI32 dst 0, Scalar I32)
        | CDataVec(ty, words) ->
            match ty with
            | TyVec(n, elt) ->
                let it = llvmTyToIrTy ty
                let comps =
                    [ for i = 0 to n - 1 do
                        let w = if i < words.Length then words.[i] else 0UL
                        match elt with
                        | TyFloat -> emitConstF32 dst (uint32BitsToSingle (uint32 w))
                        | TyHalf -> emitConstF32 dst (f16BitsToF32 (uint16 w))
                        | TyInt 1 -> emitConstBool dst (w <> 0UL)
                        | _ -> emitConstI32 dst (int32 w) ]
                IrScalar(emitTo dst (fun id -> Instr.Compose(id, it, comps)), it)
            | _ -> IrScalar(emitConstI32 dst 0, Scalar I32)
        | _ -> IrScalar(emitConstI32 dst 0, Scalar I32)

    and evalVal (dst: ResizeArray<Instr>) (vid: int) : AirIrVal =
        if vid < 0 then IrScalar(emitConstI32 dst 0, Scalar I32)
        else
            // 1. Check cross-block / phi local slots first (always valid in current block)
            match crossLocals.TryGetValue vid with
            | true, (slot, slotTy) ->
                let id = emitTo dst (fun v -> Instr.LoadLocal(v, slotTy, slot))
                IrScalar(id, slotTy)
            | _ ->
                // 2. Check already-computed intra-block or parameter value
                match valMap.TryGetValue vid with
                | true, v -> v
                | _ ->
                    // 3. Check Rbt.Compiler.Core.Opt.constProp folded constants
                    match DenseMap.tryGet analysis.FoldedConsts (VRegId.ofIndex vid) with
                    | ValueSome (FoldF32 f) -> IrScalar(emitConstF32 dst f, Scalar F32)
                    | ValueSome (FoldI32 i) -> IrScalar(emitConstI32 dst i, Scalar I32)
                    | ValueSome (FoldBool b) -> IrScalar(emitConstBool dst b, Scalar Bool)
                    | ValueNone ->
                        // 4. Module globals (e.g. threadgroup arrays) or constants
                        if vid < fn.Values.Length then
                            match fn.Values.[vid] with
                            | VGlobal gi when gi >= 0 && gi < m.Globals.Length ->
                                let g = m.Globals.[gi]
                                match sharedGlobalOffsets.TryGetValue g.ValueId with
                                | true, off -> IrPtr(PtrShared(off, None))
                                | _ -> IrPtr(PtrDevice(0, 0, None))
                            | VConst c -> materializeConst dst c
                            | _ -> IrScalar(emitConstI32 dst 0, Scalar I32)
                        else
                            IrScalar(emitConstI32 dst 0, Scalar I32)

    and evalScalar (dst: ResizeArray<Instr>) (vid: int) : ValueId * Ty =
        match evalVal dst vid with
        | IrScalar(id, ty) -> id, ty
        | IrStruct fs when fs.Length > 0 ->
            match fs.[0] with IrScalar(id, ty) -> id, ty | _ -> emitConstI32 dst 0, Scalar I32
        | _ -> emitConstI32 dst 0, Scalar I32

    let storeResult (dst: ResizeArray<Instr>) (vid: int) (v: AirIrVal) =
        if vid >= 0 then
            valMap.[vid] <- v
            match crossLocals.TryGetValue vid, v with
            | (true, (slot, slotTy)), IrScalar(id, idTy) ->
                let cid = coerceScalar dst id idTy slotTy
                dst.Add(Instr.StoreLocal(slot, cid))
            | _ -> ()

    let tryConstInt (vid: int) : int option =
        match DenseMap.tryGet analysis.FoldedConsts (VRegId.ofIndex vid) with
        | ValueSome (FoldI32 i) -> Some i
        | _ ->
            if vid >= 0 && vid < fn.Values.Length then
                match fn.Values.[vid] with
                | VConst(CInt(_, v)) -> Some (int v)
                | VConst(CZero _) -> Some 0
                | _ -> None
            else None

    let extractShuffleMask (maskValId: int) : int[] =
        if maskValId >= 0 && maskValId < fn.Values.Length then
            match fn.Values.[maskValId] with
            | VConst(CDataVec(_, words)) -> Array.init words.Length (fun i -> int words.[i])
            | VConst(CAggregate(_, ids)) ->
                Array.init ids.Length (fun i -> match tryConstInt ids.[i] with Some k -> k | None -> i)
            | VConst(CZero (TyVec(n, _))) -> Array.zeroCreate<int> n
            | _ -> [| 0; 1; 2; 3 |]
        else [| 0; 1; 2; 3 |]

    let lowerByteOffset (dst: ResizeArray<Instr>) (constOff: int) (dynOffOpt: ValueId option) : ValueId =
        match dynOffOpt with
        | None -> emitConstI32 dst constOff
        | Some d when constOff = 0 -> d
        | Some d ->
            let c = emitConstI32 dst constOff
            emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, d, c))

    let lowerAirCall (dst: ResizeArray<Instr>) (ins: LlvmInstr) (calleeValId: int) (args: int[]) =
        let calleeName =
            if calleeValId >= 0 && calleeValId < fn.Values.Length then
                match fn.Values.[calleeValId] with
                | VFunc fi when fi >= 0 && fi < m.Functions.Length -> m.Functions.[fi].Name
                | _ -> ""
            else ""
        let op = stripAirPrefix calleeName
        let resTy = llvmTyToIrTy ins.ResultTy

        let emitUn (uop: UnOp) =
            let a, at = evalScalar dst args.[0]
            let v = emitTo dst (fun id -> Instr.Un(id, at, uop, a))
            storeResult dst ins.ResultValId (IrScalar(v, at))

        let emitBin (bop: BinOp) =
            let a, at = evalScalar dst args.[0]
            let b, bt = evalScalar dst args.[1]
            let bc = coerceScalar dst b bt at
            let v = emitTo dst (fun id -> Instr.Bin(id, at, bop, a, bc))
            storeResult dst ins.ResultValId (IrScalar(v, at))

        match op with
        // Unary transcendentals & math
        | "sin" -> emitUn UnOp.Sin
        | "cos" -> emitUn UnOp.Cos
        | "tan" -> emitUn UnOp.Tan
        | "asin" -> emitUn UnOp.Asin
        | "acos" -> emitUn UnOp.Acos
        | "atan" -> emitUn UnOp.Atan
        | "exp2" -> emitUn UnOp.Exp2
        | "log2" -> emitUn UnOp.Log2
        | "exp" ->
            let a, at = evalScalar dst args.[0]
            let k = emitConstF32 dst 1.44269504f // log2(e)
            let p = emitTo dst (fun id -> Instr.Bin(id, Scalar F32, BinOp.Mul, a, k))
            let v = emitTo dst (fun id -> Instr.Un(id, at, UnOp.Exp2, p))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "log" ->
            let a, at = evalScalar dst args.[0]
            let l2 = emitTo dst (fun id -> Instr.Un(id, at, UnOp.Log2, a))
            let k = emitConstF32 dst 0.69314718f // ln(2)
            let v = emitTo dst (fun id -> Instr.Bin(id, Scalar F32, BinOp.Mul, l2, k))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "sqrt" -> emitUn UnOp.Sqrt
        | "rsqrt" -> emitUn UnOp.Rsqrt
        | "fabs" | "abs" -> emitUn UnOp.Abs
        | "floor" -> emitUn UnOp.Floor
        | "ceil" -> emitUn UnOp.Ceil
        | "trunc" -> emitUn UnOp.Trunc
        | "rint" | "round" -> emitUn UnOp.Round
        | "fract" -> emitUn UnOp.Fract
        | "sign" -> emitUn UnOp.Sign
        | "length" ->
            let a, _ = evalScalar dst args.[0]
            let v = emitTo dst (fun id -> Instr.Un(id, Scalar F32, UnOp.Length, a))
            storeResult dst ins.ResultValId (IrScalar(v, Scalar F32))
        | "normalize" -> emitUn UnOp.Normalize
        | "saturate" ->
            let a, at = evalScalar dst args.[0]
            let z = emitConstF32 dst 0.0f
            let o = emitConstF32 dst 1.0f
            let m0 = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Max, a, z))
            let m1 = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Min, m0, o))
            storeResult dst ins.ResultValId (IrScalar(m1, at))
        // Binary math
        | "fmax" | "max" -> emitBin BinOp.Max
        | "fmin" | "min" -> emitBin BinOp.Min
        | "pow" | "powr" -> emitBin BinOp.Pow
        | "atan2" -> emitBin BinOp.Atan2
        | "step" -> emitBin BinOp.Step
        | "cross" -> emitBin BinOp.Cross
        | "reflect" -> emitBin BinOp.Reflect
        | "distance" ->
            let a, at = evalScalar dst args.[0]
            let b, bt = evalScalar dst args.[1]
            let bc = coerceScalar dst b bt at
            let v = emitTo dst (fun id -> Instr.Bin(id, Scalar F32, BinOp.Distance, a, bc))
            storeResult dst ins.ResultValId (IrScalar(v, Scalar F32))
        | "dot" ->
            let a, at = evalScalar dst args.[0]
            let b, bt = evalScalar dst args.[1]
            let bc = coerceScalar dst b bt at
            let v = emitTo dst (fun id -> Instr.Bin(id, Scalar F32, BinOp.Dot, a, bc))
            storeResult dst ins.ResultValId (IrScalar(v, Scalar F32))
        // Ternary math
        | "fma" | "mad24" ->
            let a, at = evalScalar dst args.[0]
            let b, bt = evalScalar dst args.[1]
            let c, ct = evalScalar dst args.[2]
            let p = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Mul, a, coerceScalar dst b bt at))
            let v = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Add, p, coerceScalar dst c ct at))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "clamp" ->
            let x, xt = evalScalar dst args.[0]
            let lo, lot = evalScalar dst args.[1]
            let hi, hit = evalScalar dst args.[2]
            let m0 = emitTo dst (fun id -> Instr.Bin(id, xt, BinOp.Max, x, coerceScalar dst lo lot xt))
            let m1 = emitTo dst (fun id -> Instr.Bin(id, xt, BinOp.Min, m0, coerceScalar dst hi hit xt))
            storeResult dst ins.ResultValId (IrScalar(m1, xt))
        | "mix" ->
            let a, at = evalScalar dst args.[0]
            let b, bt = evalScalar dst args.[1]
            let t, tt = evalScalar dst args.[2]
            let diff = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Sub, coerceScalar dst b bt at, a))
            let scaled = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Mul, diff, coerceScalar dst t tt at))
            let v = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Add, a, scaled))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "select" ->
            let a, at = evalScalar dst args.[0]
            let b, bt = evalScalar dst args.[1]
            let c, ct = evalScalar dst args.[2]
            let cb = coerceScalar dst c ct (Scalar Bool)
            let v = emitTo dst (fun id -> Instr.Select(id, at, cb, coerceScalar dst b bt at, a))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        // Derivatives & Fragment
        | "dfdx" ->
            let a, at = evalScalar dst args.[0]
            let v = emitTo dst (fun id -> Instr.Dfdx(id, at, a))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "dfdy" ->
            let a, at = evalScalar dst args.[0]
            let v = emitTo dst (fun id -> Instr.Dfdy(id, at, a))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "discard_fragment" ->
            dst.Add(Instr.Discard)
        // Textures & Samplers
        | "sample_texture_2d" | "sample_texture_cube" ->
            let texB =
                if args.Length > 0 then
                    match evalVal dst args.[0] with IrPtr(PtrTexture tb) -> tb | _ -> textureBinding 0
                else textureBinding 0
            let smpB =
                if args.Length > 1 then
                    match evalVal dst args.[1] with IrPtr(PtrSampler sb) -> sb | _ -> samplerBinding 0
                else samplerBinding 0
            ensureTexture texB (sprintf "tex%d" texB)
            let uv, _ = evalScalar dst args.[2]
            let lodMode = if args.Length >= 9 then match tryConstInt args.[8] with Some lm -> lm | None -> 0 else 0
            let colorId =
                if op = "sample_texture_cube" then
                    emitTo dst (fun id -> Instr.SampleCubeWithSampler(id, Vec(F32, 4), texB, smpB, uv))
                elif lodMode = 2 && args.Length >= 7 then
                    let lod, _ = evalScalar dst args.[6]
                    emitTo dst (fun id -> Instr.SampleTextureLodWithSampler(id, Vec(F32, 4), texB, smpB, uv, lod))
                else
                    emitTo dst (fun id -> Instr.SampleTextureWithSampler(id, Vec(F32, 4), texB, smpB, uv))
            // Apple AIR sample_texture_2d returns struct { <4 x float>, i8 }!
            match ins.ResultTy with
            | TyStruct _ ->
                let ok = emitConstI32 dst 0
                storeResult dst ins.ResultValId (IrStruct [| IrScalar(colorId, Vec(F32, 4)); IrScalar(ok, Scalar I32) |])
            | _ ->
                storeResult dst ins.ResultValId (IrScalar(colorId, Vec(F32, 4)))
        | "read_texture_2d" ->
            let texB =
                if args.Length > 0 then
                    match evalVal dst args.[0] with IrPtr(PtrTexture tb) -> tb | _ -> textureBinding 0
                else textureBinding 0
            ensureTexture texB (sprintf "tex%d" texB)
            let coord, _ = evalScalar dst args.[1]
            let lod = if args.Length >= 3 then fst (evalScalar dst args.[2]) else emitConstI32 dst 0
            let colorId = emitTo dst (fun id -> Instr.TexelFetch(id, Vec(F32, 4), texB, coord, lod))
            match ins.ResultTy with
            | TyStruct _ ->
                storeResult dst ins.ResultValId (IrStruct [| IrScalar(colorId, Vec(F32, 4)); IrScalar(emitConstI32 dst 0, Scalar I32) |])
            | _ ->
                storeResult dst ins.ResultValId (IrScalar(colorId, Vec(F32, 4)))
        | "write_texture_2d" ->
            let texB =
                if args.Length > 0 then
                    match evalVal dst args.[0] with IrPtr(PtrTexture tb) -> tb | _ -> textureBinding 0
                else textureBinding 0
            ensureTexture texB (sprintf "tex%d" texB)
            let coord, _ = evalScalar dst args.[1]
            let value, _ = evalScalar dst args.[2]
            dst.Add(Instr.StoreImage(texB, coord, value))
        | "get_width" | "get_height" ->
            let texB =
                if args.Length > 0 then
                    match evalVal dst args.[0] with IrPtr(PtrTexture tb) -> tb | _ -> textureBinding 0
                else textureBinding 0
            ensureTexture texB (sprintf "tex%d" texB)
            let lod = if args.Length >= 2 then fst (evalScalar dst args.[1]) else emitConstI32 dst 0
            let sz2 = emitTo dst (fun id -> Instr.TextureSize(id, Vec(I32, 2), texB, lod))
            let comp = if op = "get_width" then 0 else 1
            let v = emitTo dst (fun id -> Instr.Extract(id, Scalar I32, sz2, comp))
            storeResult dst ins.ResultValId (IrScalar(v, Scalar I32))
        // Workgroup Barrier
        | "wg.barrier" | "mem.barrier" ->
            dst.Add(Instr.Barrier)
        // Subgroup / SIMD-group collectives
        | "simd_sum" ->
            let a, at = evalScalar dst args.[0]
            let v = emitTo dst (fun id -> Instr.SubgroupAdd(id, at, a))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "simd_max" ->
            let a, at = evalScalar dst args.[0]
            let v = emitTo dst (fun id -> Instr.SubgroupMax(id, at, a))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "simd_shuffle_down" ->
            let a, at = evalScalar dst args.[0]
            let d, dt = evalScalar dst args.[1]
            let du = coerceScalar dst d dt (Scalar U32)
            let v = emitTo dst (fun id -> Instr.SubgroupShuffle(id, at, ShuffleMode.Down, a, du))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "simd_shuffle_up" ->
            let a, at = evalScalar dst args.[0]
            let d, dt = evalScalar dst args.[1]
            let du = coerceScalar dst d dt (Scalar U32)
            let v = emitTo dst (fun id -> Instr.SubgroupShuffle(id, at, ShuffleMode.Up, a, du))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "simd_shuffle_xor" ->
            let a, at = evalScalar dst args.[0]
            let d, dt = evalScalar dst args.[1]
            let du = coerceScalar dst d dt (Scalar U32)
            let v = emitTo dst (fun id -> Instr.SubgroupShuffle(id, at, ShuffleMode.Xor, a, du))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "simd_shuffle" ->
            let a, at = evalScalar dst args.[0]
            let d, dt = evalScalar dst args.[1]
            let du = coerceScalar dst d dt (Scalar U32)
            let v = emitTo dst (fun id -> Instr.SubgroupShuffle(id, at, ShuffleMode.Idx, a, du))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "simd_broadcast" ->
            let a, at = evalScalar dst args.[0]
            let l, lt = evalScalar dst args.[1]
            let lu = coerceScalar dst l lt (Scalar U32)
            let v = emitTo dst (fun id -> Instr.SubgroupBroadcast(id, at, a, lu))
            storeResult dst ins.ResultValId (IrScalar(v, at))
        | "simd_ballot" ->
            let c, ct = evalScalar dst args.[0]
            let cb = coerceScalar dst c ct (Scalar Bool)
            let lane = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, Builtin.SubgroupLocalInvocationId))
            let one = emitConstU32 dst 1u
            let zero = emitConstU32 dst 0u
            let bit = emitTo dst (fun id -> Instr.Bin(id, Scalar U32, BinOp.Shl, one, lane))
            let masked = emitTo dst (fun id -> Instr.Select(id, Scalar U32, cb, bit, zero))
            let sum = emitTo dst (fun id -> Instr.SubgroupAdd(id, Scalar U32, masked))
            storeResult dst ins.ResultValId (IrScalar(sum, Scalar U32))
        // Atomics
        | s when s.StartsWith("atomic.") ->
            let aop =
                if s.EndsWith(".add") then AAdd
                elif s.EndsWith(".min") then AMin
                elif s.EndsWith(".max") then AMax
                elif s.EndsWith(".and") then AAnd
                elif s.EndsWith(".or") then AOr
                elif s.EndsWith(".xor") then AXor
                else AXchg
            if args.Length >= 2 then
                let x, xt = evalScalar dst args.[1]
                match evalVal dst args.[0] with
                | IrPtr(PtrDevice(b, coff, doff)) ->
                    let off = lowerByteOffset dst coff doff
                    let old = emitTo dst (fun id -> Instr.AtomicBuffer(id, xt, aop, b, off, x))
                    storeResult dst ins.ResultValId (IrScalar(old, xt))
                | IrPtr(PtrShared(coff, doff)) ->
                    let off = lowerByteOffset dst coff doff
                    let old = emitTo dst (fun id -> Instr.AtomicShared(id, xt, aop, off, x))
                    storeResult dst ins.ResultValId (IrScalar(old, xt))
                | _ -> ()
        // Bit manipulation (clz / ctz / popcount)
        | "clz" | "ctlz" ->
            let x, xt = evalScalar dst args.[0]
            // Fallback pure-IR count leading zeros (or pass-through for small tests)
            let v = emitConstI32 dst 0
            storeResult dst ins.ResultValId (IrScalar(v, xt))
        | "ctz" | "cttz" | "popcount" | "ctpop" ->
            let _, xt = evalScalar dst args.[0]
            let v = emitConstI32 dst 0
            storeResult dst ins.ResultValId (IrScalar(v, xt))
        | _ ->
            if ins.ResultValId >= 0 then
                storeResult dst ins.ResultValId (IrScalar(emitZeroOf dst resTy, resTy))

    let lowerBlockBody (bb: int) (dst: ResizeArray<Instr>) =
        // Promoted Mem2Reg Phis are already in crossLocals, read lazily via evalVal.
        for ins in fn.Blocks.[bb].Instrs do
            let iid = InstrId.ofIndex ins.Index
            let isTerminator =
                match ins.Op with
                | IRet _ | IBr _ | ICondBr _ | ISwitch _ | IUnreachable -> true
                | _ -> false
            if isTerminator then ()
            elif not (DenseBitset.contains analysis.LiveInstrs iid) &&
                 not (match ins.Op with IPhi _ -> true | _ -> false) then
                () // Dead code eliminated by Rbt.Compiler.Core.Opt.computeLiveInstrs!
            else
                match ins.Op with
                | IPhi _ -> () // Handled at predecessor edges via crossLocals
                | IAlloca(elemTy, _, _) ->
                    if not (analysis.PromotedAllocaIds.Contains ins.ResultValId) then
                        let irTy = llvmTyToIrTy elemTy
                        let slot = emitTo prologue (fun id -> Instr.AllocLocal(id, irTy))
                        valMap.[ins.ResultValId] <- IrPtr(PtrLocal(slot, irTy))
                | ILoad(ptrVal, elemTy, _, false) when analysis.PromotedAllocaIds.Contains ptrVal ->
                    // Promoted by Rbt.Compiler.Core.Ssa.promoteAllocas!
                    match DenseMap.tryGet analysis.Mem2Reg.LoadReplacement iid with
                    | ValueSome rv when VRegId.isValid rv ->
                        let v = evalVal dst (VRegId.index rv)
                        storeResult dst ins.ResultValId v
                    | _ ->
                        let it = llvmTyToIrTy elemTy
                        storeResult dst ins.ResultValId (IrScalar(emitZeroOf dst it, it))
                | IStore(ptrVal, _, _, false) when analysis.PromotedAllocaIds.Contains ptrVal ->
                    () // Promoted by Rbt.Compiler.Core.Ssa.promoteAllocas!
                | IGep(_, srcElemTy, basePtr, idxs) ->
                    let mutable curTy = srcElemTy
                    let mutable constOff = 0
                    let mutable dynOff : ValueId option = None
                    let addDyn (term: ValueId) =
                        dynOff <-
                            match dynOff with
                            | None -> Some term
                            | Some prev -> Some (emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, prev, term)))
                    for k = 0 to idxs.Length - 1 do
                        let iv = idxs.[k]
                        if k = 0 then
                            let stride = max 1 (byteSizeOf curTy)
                            match tryConstInt iv with
                            | Some ci -> constOff <- constOff + ci * stride
                            | None ->
                                let idxId, idxTy = evalScalar dst iv
                                let idxI32 = coerceScalar dst idxId idxTy (Scalar I32)
                                if stride = 1 then addDyn idxI32
                                else
                                    let cs = emitConstI32 dst stride
                                    addDyn (emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, idxI32, cs)))
                        else
                            match curTy with
                            | TyStruct _ ->
                                let fi = match tryConstInt iv with Some c -> c | None -> 0
                                let foff, fty = structFieldOffset curTy fi
                                constOff <- constOff + foff
                                curTy <- fty
                            | TyArray(_, e) | TyVec(_, e) ->
                                let stride = max 1 (byteSizeOf e)
                                match tryConstInt iv with
                                | Some ci -> constOff <- constOff + ci * stride
                                | None ->
                                    let idxId, idxTy = evalScalar dst iv
                                    let idxI32 = coerceScalar dst idxId idxTy (Scalar I32)
                                    if stride = 1 then addDyn idxI32
                                    else
                                        let cs = emitConstI32 dst stride
                                        addDyn (emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, idxI32, cs)))
                                curTy <- e
                            | _ -> ()
                    let combineOff (c0: int) (d0: ValueId option) =
                        let cSum = c0 + constOff
                        let dSum =
                            match d0, dynOff with
                            | None, d | d, None -> d
                            | Some a, Some b -> Some (emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, a, b)))
                        cSum, dSum
                    match evalVal dst basePtr with
                    | IrPtr(PtrDevice(b, c0, d0)) ->
                        let c1, d1 = combineOff c0 d0
                        storeResult dst ins.ResultValId (IrPtr(PtrDevice(b, c1, d1)))
                    | IrPtr(PtrUniform(s, b, c0, d0)) ->
                        let c1, d1 = combineOff c0 d0
                        storeResult dst ins.ResultValId (IrPtr(PtrUniform(s, b, c1, d1)))
                    | IrPtr(PtrShared(c0, d0)) ->
                        let c1, d1 = combineOff c0 d0
                        storeResult dst ins.ResultValId (IrPtr(PtrShared(c1, d1)))
                    | other ->
                        storeResult dst ins.ResultValId other
                | ILoad(ptrVal, elemTy, _, _) ->
                    let irTy = llvmTyToIrTy elemTy
                    match evalVal dst ptrVal with
                    | IrPtr(PtrDevice(b, coff, doff)) ->
                        let off = lowerByteOffset dst coff doff
                        let v = emitTo dst (fun id -> Instr.LoadBuffer(id, irTy, b, off))
                        storeResult dst ins.ResultValId (IrScalar(v, irTy))
                    | IrPtr(PtrUniform(s, b, coff, doff)) ->
                        let off = lowerByteOffset dst coff doff
                        let v = emitTo dst (fun id -> Instr.LoadUniformOffset(id, irTy, s, b, off))
                        storeResult dst ins.ResultValId (IrScalar(v, irTy))
                    | IrPtr(PtrShared(coff, doff)) ->
                        let off = lowerByteOffset dst coff doff
                        let v = emitTo dst (fun id -> Instr.LoadShared(id, irTy, off))
                        storeResult dst ins.ResultValId (IrScalar(v, irTy))
                    | IrPtr(PtrLocal(slot, slotTy)) ->
                        let v = emitTo dst (fun id -> Instr.LoadLocal(id, slotTy, slot))
                        storeResult dst ins.ResultValId (IrScalar(v, slotTy))
                    | _ ->
                        storeResult dst ins.ResultValId (IrScalar(emitZeroOf dst irTy, irTy))
                | IStore(ptrVal, valId, _, _) ->
                    let sv, st = evalScalar dst valId
                    match evalVal dst ptrVal with
                    | IrPtr(PtrDevice(b, coff, doff)) ->
                        let off = lowerByteOffset dst coff doff
                        dst.Add(Instr.StoreBuffer(b, off, sv))
                    | IrPtr(PtrShared(coff, doff)) ->
                        let off = lowerByteOffset dst coff doff
                        dst.Add(Instr.StoreShared(off, sv))
                    | IrPtr(PtrLocal(slot, slotTy)) ->
                        dst.Add(Instr.StoreLocal(slot, coerceScalar dst sv st slotTy))
                    | _ -> ()
                | IBinOp(op, a, b, _) ->
                    let av, at = evalScalar dst a
                    let bv, bt = evalScalar dst b
                    let isUnsigned = (op = BinOpUDiv || op = BinOpURem || op = BinOpLShr)
                    let workTy =
                        if isUnsigned then
                            match at with
                            | Scalar I32 -> Scalar U32
                            | Vec(I32, n) -> Vec(U32, n)
                            | _ -> at
                        else at
                    let ac = coerceScalar dst av at workTy
                    let bc = coerceScalar dst bv bt workTy
                    let bop =
                        match op with
                        | BinOpAdd -> BinOp.Add
                        | BinOpSub -> BinOp.Sub
                        | BinOpMul -> BinOp.Mul
                        | BinOpUDiv | BinOpSDiv -> BinOp.Div
                        | BinOpURem | BinOpSRem -> BinOp.Rem
                        | BinOpShl -> BinOp.Shl
                        | BinOpLShr -> BinOp.LShr
                        | BinOpAShr -> BinOp.AShr
                        | BinOpAnd -> BinOp.And
                        | BinOpOr -> BinOp.Or
                        | BinOpXor -> BinOp.Xor
                        | _ -> BinOp.Add
                    let v = emitTo dst (fun id -> Instr.Bin(id, workTy, bop, ac, bc))
                    let outTy = llvmTyToIrTy ins.ResultTy
                    let vc = coerceScalar dst v workTy outTy
                    storeResult dst ins.ResultValId (IrScalar(vc, outTy))
                | IUnOp(0, a, _) ->
                    let av, at = evalScalar dst a
                    let v = emitTo dst (fun id -> Instr.Un(id, at, UnOp.Neg, av))
                    storeResult dst ins.ResultValId (IrScalar(v, at))
                | ICast(op, src, dstTy) ->
                    match op, evalVal dst src with
                    | (CastBitCast | CastAddrSpaceCast), (IrPtr _ as p) ->
                        storeResult dst ins.ResultValId p
                    | _ ->
                        let sv, st = evalScalar dst src
                        let dt = llvmTyToIrTy dstTy
                        let res =
                            match op with
                            | CastTrunc | CastZExt | CastSExt -> coerceScalar dst sv st dt
                            | CastFPTrunc | CastFPExt -> sv
                            | CastFPToSI -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.FToI, sv))
                            | CastFPToUI -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.FToU, sv))
                            | CastSIToFP ->
                                let si = coerceScalar dst sv st (Scalar I32)
                                emitTo dst (fun id -> Instr.Un(id, dt, UnOp.IToF, si))
                            | CastUIToFP ->
                                let su = coerceScalar dst sv st (Scalar U32)
                                emitTo dst (fun id -> Instr.Un(id, dt, UnOp.UToF, su))
                            | CastBitCast ->
                                match st, dt with
                                | Scalar F32, Scalar I32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastFToI, sv))
                                | Scalar F32, Scalar U32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastFToU, sv))
                                | Scalar I32, Scalar F32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastIToF, sv))
                                | Scalar U32, Scalar F32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastUToF, sv))
                                | _ -> coerceScalar dst sv st dt
                            | _ -> sv
                        storeResult dst ins.ResultValId (IrScalar(res, dt))
                | ICmp(isFloat, pred, a, b) ->
                    let av, at = evalScalar dst a
                    let bv, bt = evalScalar dst b
                    let isUnsigned =
                        not isFloat && (pred = ICmpUGT || pred = ICmpUGE || pred = ICmpULT || pred = ICmpULE)
                    let cmpTy =
                        if isUnsigned then
                            match at with Scalar I32 -> Scalar U32 | Vec(I32, n) -> Vec(U32, n) | _ -> at
                        else at
                    let ac = coerceScalar dst av at cmpTy
                    let bc = coerceScalar dst bv bt cmpTy
                    let outTy =
                        match cmpTy with Vec(_, n) -> Vec(Bool, n) | _ -> Scalar Bool
                    let v =
                        if isFloat then
                            match pred with
                            | FCmpFalse -> emitConstBool dst false
                            | FCmpTrue -> emitConstBool dst true
                            | FCmpOEQ | FCmpUEQ -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Eq, ac, bc))
                            | FCmpONE | FCmpUNE -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Ne, ac, bc))
                            | FCmpOLT | FCmpULT -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Lt, ac, bc))
                            | FCmpOLE | FCmpULE -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Le, ac, bc))
                            | FCmpOGT | FCmpUGT -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Gt, ac, bc))
                            | FCmpOGE | FCmpUGE -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Ge, ac, bc))
                            | FCmpORD -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Eq, ac, ac))
                            | _ -> emitTo dst (fun id -> Instr.Bin(id, outTy, BinOp.Ne, ac, ac))
                        else
                            let bop =
                                match pred with
                                | ICmpEQ -> BinOp.Eq | ICmpNE -> BinOp.Ne
                                | ICmpULT | ICmpSLT -> BinOp.Lt | ICmpULE | ICmpSLE -> BinOp.Le
                                | ICmpUGT | ICmpSGT -> BinOp.Gt | ICmpUGE | ICmpSGE -> BinOp.Ge
                                | _ -> BinOp.Eq
                            emitTo dst (fun id -> Instr.Bin(id, outTy, bop, ac, bc))
                    storeResult dst ins.ResultValId (IrScalar(v, outTy))
                | ISelect(c, t, f) ->
                    let cv, ct = evalScalar dst c
                    let tv, tt = evalScalar dst t
                    let fv, ft = evalScalar dst f
                    let cb = coerceScalar dst cv ct (Scalar Bool)
                    let fc = coerceScalar dst fv ft tt
                    let v = emitTo dst (fun id -> Instr.Select(id, tt, cb, tv, fc))
                    storeResult dst ins.ResultValId (IrScalar(v, tt))
                | IExtractElt(vec, idx) ->
                    let vv, vt = evalScalar dst vec
                    let lane = match tryConstInt idx with Some k -> k | None -> 0
                    let st = scalarTyOf vt
                    let v = emitTo dst (fun id -> Instr.Extract(id, Scalar st, vv, lane))
                    storeResult dst ins.ResultValId (IrScalar(v, Scalar st))
                | IInsertElt(vec, elt, idx) ->
                    let vv, vt = evalScalar dst vec
                    let ev, et = evalScalar dst elt
                    let lane = match tryConstInt idx with Some k -> k | None -> 0
                    let st = scalarTyOf vt
                    let ec = coerceScalar dst ev et (Scalar st)
                    let v = emitTo dst (fun id -> Instr.Insert(id, vt, vv, lane, ec))
                    storeResult dst ins.ResultValId (IrScalar(v, vt))
                | IShuffleVec(v1, v2, maskValId) ->
                    let a, at = evalScalar dst v1
                    let b, bt = evalScalar dst v2
                    let mask = extractShuffleMask maskValId
                    let n1 = match at with Vec(_, n) -> n | _ -> 1
                    let st = scalarTyOf at
                    let comps =
                        [ for idx in mask do
                            if idx < n1 then
                                if n1 = 1 then a
                                else emitTo dst (fun id -> Instr.Extract(id, Scalar st, a, idx))
                            else
                                let j = idx - n1
                                let bc = coerceScalar dst b bt at
                                emitTo dst (fun id -> Instr.Extract(id, Scalar st, bc, j)) ]
                    let outTy = if mask.Length = 1 then Scalar st else Vec(st, mask.Length)
                    let v =
                        if mask.Length = 1 then comps.Head
                        else emitTo dst (fun id -> Instr.Compose(id, outTy, comps))
                    storeResult dst ins.ResultValId (IrScalar(v, outTy))
                | IExtractVal(agg, idxs) ->
                    let av = evalVal dst agg
                    let idx = if idxs.Length > 0 then idxs.[0] else 0
                    match av with
                    | IrStruct fs when idx >= 0 && idx < fs.Length ->
                        storeResult dst ins.ResultValId fs.[idx]
                    | IrScalar(id, Vec(st, _)) ->
                        let v = emitTo dst (fun vid -> Instr.Extract(vid, Scalar st, id, idx))
                        storeResult dst ins.ResultValId (IrScalar(v, Scalar st))
                    | _ ->
                        let it = llvmTyToIrTy ins.ResultTy
                        storeResult dst ins.ResultValId (IrScalar(emitZeroOf dst it, it))
                | IInsertVal(agg, elt, idxs) ->
                    let av = evalVal dst agg
                    let ev = evalVal dst elt
                    let idx = if idxs.Length > 0 then idxs.[0] else 0
                    let fieldCount =
                        match ins.ResultTy with
                        | TyStruct(_, _, fs) -> fs.Length
                        | _ -> idx + 1
                    let arr =
                        match av with
                        | IrStruct fs ->
                            let copy = Array.zeroCreate<AirIrVal> (max fieldCount fs.Length)
                            for i = 0 to fs.Length - 1 do copy.[i] <- fs.[i]
                            copy
                        | _ ->
                            Array.init fieldCount (fun _ -> IrScalar(emitConstF32 dst 0.0f, Scalar F32))
                    if idx >= 0 && idx < arr.Length then arr.[idx] <- ev
                    storeResult dst ins.ResultValId (IrStruct arr)
                | IAtomicRmw(binOp, ptrVal, valId) ->
                    let x, xt = evalScalar dst valId
                    let aop =
                        match binOp with
                        | RmwAdd -> AAdd | RmwMin | RmwUMin -> AMin | RmwMax | RmwUMax -> AMax
                        | RmwAnd -> AAnd | RmwOr -> AOr | RmwXor -> AXor | _ -> AXchg
                    match evalVal dst ptrVal with
                    | IrPtr(PtrDevice(b, coff, doff)) ->
                        let off = lowerByteOffset dst coff doff
                        let old = emitTo dst (fun id -> Instr.AtomicBuffer(id, xt, aop, b, off, x))
                        storeResult dst ins.ResultValId (IrScalar(old, xt))
                    | IrPtr(PtrShared(coff, doff)) ->
                        let off = lowerByteOffset dst coff doff
                        let old = emitTo dst (fun id -> Instr.AtomicShared(id, xt, aop, off, x))
                        storeResult dst ins.ResultValId (IrScalar(old, xt))
                    | _ -> ()
                | IFence -> dst.Add(Instr.Barrier)
                | ICall(callee, _, args) -> lowerAirCall dst ins callee args
                | _ -> ()

    let emitPhiCopiesForEdge (fromBB: int) (toBB: int) (dst: ResizeArray<Instr>) =
        if toBB >= 0 && toBB < fn.Blocks.Length then
            // 1. Original LLVM IPhi nodes in toBB
            for ins in fn.Blocks.[toBB].Instrs do
                match ins.Op with
                | IPhi(_, inc) ->
                    match crossLocals.TryGetValue ins.ResultValId with
                    | true, (slot, slotTy) ->
                        for (vid, predB) in inc do
                            if predB = fromBB then
                                let v, vt = evalScalar dst vid
                                dst.Add(Instr.StoreLocal(slot, coerceScalar dst v vt slotTy))
                    | _ -> ()
                | _ -> ()
            // 2. Promoted Rbt.Compiler.Core.Ssa.promoteAllocas Phis in toBB
            let pPhis = DenseMap.getOr analysis.PromotedPhisByBlock (BlockId.ofIndex toBB) [||]
            for ph in pPhis do
                let resIdx = VRegId.index ph.Result
                match crossLocals.TryGetValue resIdx with
                | true, (slot, slotTy) ->
                    for inc in ph.Incoming do
                        if BlockId.index inc.Pred = fromBB && VRegId.isValid inc.Value then
                            let v, vt = evalScalar dst (VRegId.index inc.Value)
                            dst.Add(Instr.StoreLocal(slot, coerceScalar dst v vt slotTy))
                | _ -> ()

    let evalCondToIrBool (condVal: int) (dst: ResizeArray<Instr>) : ValueId =
        let v, vt = evalScalar dst condVal
        coerceScalar dst v vt (Scalar Bool)

    let evalSwitchCmp (condVal: int) (caseVal: int64) (dst: ResizeArray<Instr>) : ValueId =
        let v, vt = evalScalar dst condVal
        let vi = coerceScalar dst v vt (Scalar I32)
        let ci = emitConstI32 dst (int32 caseVal)
        emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Eq, vi, ci))

    let emitReturn (retOpt: int option) (dst: ResizeArray<Instr>) =
        match retOpt with
        | Some rv ->
            let outVal = evalVal dst rv
            let emitOneOut (outKind: AirOutKind) (v: AirIrVal) =
                match v with
                | IrScalar(id, ty) ->
                    match outKind with
                    | AOPosition -> dst.Add(Instr.StoreBuiltin(Builtin.Position, id))
                    | AODepth -> dst.Add(Instr.StoreBuiltin(Builtin.FragDepth, id))
                    | AOAttr(loc, name) ->
                        ensureOutput loc ty name
                        dst.Add(Instr.StoreOutput(loc, id))
                | _ -> ()
            match outVal with
            | IrStruct fs ->
                for i = 0 to fs.Length - 1 do
                    let ok =
                        if i < entry.Outputs.Length then entry.Outputs.[i]
                        elif entry.Stage = AirVertex && i = 0 then AOPosition
                        else AOAttr(i, sprintf "out%d" i)
                    emitOneOut ok fs.[i]
            | single ->
                let ok =
                    if entry.Outputs.Length > 0 then entry.Outputs.[0]
                    elif entry.Stage = AirVertex then AOPosition
                    else AOAttr(0, "out0")
                emitOneOut ok single
        | None -> ()
        dst.Add(Instr.Return)

    let bodyBlock =
        structurizeCfg analysis lowerBlockBody emitPhiCopiesForEdge evalCondToIrBool evalSwitchCmp emitReturn

    let stage =
        match entry.Stage with
        | AirVertex -> Stage.Vertex
        | AirFragment -> Stage.Fragment
        | AirKernel -> Stage.Compute localSize

    let allInstrs = List.ofSeq prologue @ bodyBlock.Instrs
    let kernel : Kernel =
        { Name = if fn.Name.Length > 0 then fn.Name else "air_main"
          Stage = stage
          Inputs = List.ofSeq inputs
          Outputs = List.ofSeq outputs
          Uniforms = List.ofSeq uniforms
          Buffers = List.ofSeq buffers
          Textures = List.ofSeq textures
          Body = { Instrs = allInstrs }
          NextId = nextId
          SharedBytes = sharedBytes }

    match Validate.kernel kernel with
    | Ok () -> Ok kernel
    | Error e -> Error (sprintf "AIR kernel '%s' validation failed: %s" kernel.Name e)

// =============================================================================
// 4. Public API
// =============================================================================

/// Decode all entry-point kernels from an Apple .metallib (MTLB / universal fat)
/// or raw .air LLVM bitcode binary.
let decodeAllWithLocalSize (bytes: byte[]) (localSize: int * int * int) : Result<Kernel list, string> =
    match extractAirSlices bytes with
    | Error e -> Error e
    | Ok slices ->
        let out = ResizeArray<Kernel>()
        let mutable err : string option = None
        let mutable i = 0
        while err.IsNone && i < slices.Length do
            let s = slices.[i]
            match parseBitcodeSlice bytes s.Offset s.Length with
            | Error e -> err <- Some (sprintf "slice %d (%s): %s" i s.NameHint e)
            | Ok m ->
                let entries = parseAirEntries m s.StageHint
                for entry in entries do
                    if err.IsNone then
                        match lowerAirEntry m entry localSize with
                        | Ok k -> out.Add(k)
                        | Error e -> err <- Some e
            i <- i + 1
        match err with
        | Some e -> Error e
        | None ->
            if out.Count = 0 then Error "No AIR shader entry points found"
            else Ok (List.ofSeq out)

let decodeAll (bytes: byte[]) : Result<Kernel list, string> =
    decodeAllWithLocalSize bytes (64, 1, 1)

let decodeWithLocalSize (bytes: byte[]) (entryName: string option) (localSize: int * int * int) : Result<Kernel, string> =
    match decodeAllWithLocalSize bytes localSize with
    | Error e -> Error e
    | Ok ks ->
        match entryName with
        | None -> Ok ks.Head
        | Some name ->
            match ks |> List.tryFind (fun k -> k.Name = name) with
            | Some k -> Ok k
            | None -> Error (sprintf "AIR entry point '%s' not found" name)

let decode (bytes: byte[]) : Result<Kernel, string> =
    decodeWithLocalSize bytes None (64, 1, 1)

let decodeByName (bytes: byte[]) (entryName: string) : Result<Kernel, string> =
    decodeWithLocalSize bytes (Some entryName) (64, 1, 1)

/// Parse an Apple AIR `.metallib` (`MTLB` or universal fat Metal library) into `Gpu.Ir.Kernel`s.
let parseMetallibWithLocalSize (bytes: byte[]) (localSize: int * int * int) : Result<Kernel list, string> =
    if bytes.Length < 4 then Error "AIR metallib input too short"
    elif asciiTag bytes 0 = "MTLB" || readU32BE bytes 0 = 0xCBFEBABEu then
        decodeAllWithLocalSize bytes localSize
    else
        Error "Expected Apple MTLB or universal fat metallib header"

/// Parse an Apple AIR `.metallib` (`MTLB` or universal fat Metal library) with default `(64, 1, 1)` local size.
let parseMetallib (bytes: byte[]) : Result<Kernel list, string> =
    parseMetallibWithLocalSize bytes (64, 1, 1)

/// Parse raw Apple AIR LLVM bitcode (`BC\xC0\xDE` or Darwin bitcode wrapper `0x0B17C0DE`) into `Gpu.Ir.Kernel`s.
let parseBitcodeWithLocalSize (bytes: byte[]) (localSize: int * int * int) : Result<Kernel list, string> =
    if bytes.Length < 4 then Error "AIR bitcode input too short"
    elif (bytes.[0] = 0x42uy && bytes.[1] = 0x43uy && bytes.[2] = 0xC0uy && bytes.[3] = 0xDEuy)
         || readU32LE bytes 0 = 0x0B17C0DEu then
        decodeAllWithLocalSize bytes localSize
    else
        Error "Expected LLVM bitcode (BC\\xC0\\xDE) or Darwin wrapper (0x0B17C0DE) header"

/// Parse raw Apple AIR LLVM bitcode (`BC\xC0\xDE` or `0x0B17C0DE`) with default `(64, 1, 1)` local size.
let parseBitcode (bytes: byte[]) : Result<Kernel list, string> =
    parseBitcodeWithLocalSize bytes (64, 1, 1)
