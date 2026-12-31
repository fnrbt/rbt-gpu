module Gpu.DxilReader

// Pure-F#, freestanding (#if RBT-compatible, zero C++, zero LLVM dependency)
// D3D12 DXIL (Shader Model 6.x) frontend lowering DXBC/DXIL containers and
// embedded LLVM 3.7 bitcode directly to Gpu.Ir.Kernel via Gpu.LlvmBitcode
// and Rbt.Compiler.Core (Cfg, Dominators, PostDom, NaturalLoops, Mem2Reg,
// Liveness, Opt).

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.LlvmBitcode
open Rbt.Compiler.Core

// Match Gpu.DxbcReader's set-0 binding namespace for seamless D3D11/D3D12 interop.
let uavBinding (index: int) : int = index
let resourceBinding (index: int) : int = 8 + index
let samplerBinding (index: int) : int = 136 + index
let constantBinding (index: int) : int = 152 + index

// =============================================================================
// 1. DXBC Container + 24-byte DxilProgramHeader + ISGN/OSGN Signature Parser
// =============================================================================

type DxilStage =
    | DxilPixel
    | DxilVertex
    | DxilCompute

type DxilSigElement =
    { SigId: int
      Name: string
      SemanticIndex: int
      SystemValue: int       // 0=None, 1=Position, 6=VertexID, 8=InstanceID, 9=IsFrontFace, 64=Target, 65=Depth
      ComponentTy: ScalarTy
      Register: int
      Mask: int
      Cols: int }

type DxilResourceClass =
    | ResSrv = 0
    | ResUav = 1
    | ResCbv = 2
    | ResSampler = 3

type DxilResourceShape =
    | ShapeUnknown = 0
    | ShapeTex1D = 1
    | ShapeTex2D = 2
    | ShapeTex2DMS = 3
    | ShapeTex3D = 4
    | ShapeTexCube = 5
    | ShapeTypedBuf = 10
    | ShapeRawBuf = 11
    | ShapeStructuredBuf = 12
    | ShapeCBuffer = 13
    | ShapeSampler = 14

type DxilResourceDecl =
    { Class: DxilResourceClass
      RangeId: int
      Name: string
      Space: int
      LowerBound: int
      RangeSize: int
      Shape: DxilResourceShape
      StrideOrSize: int }

type DxilContainerInfo =
    { Stage: DxilStage
      Major: int
      Minor: int
      BitcodeOffset: int
      BitcodeSize: int
      Inputs: DxilSigElement[]
      Outputs: DxilSigElement[] }

let private fourCC (b: byte[]) (off: int) : string =
    if off < 0 || off + 4 > b.Length then ""
    else String([| char b.[off]; char b.[off + 1]; char b.[off + 2]; char b.[off + 3] |])

let private readNullStr (b: byte[]) (off: int) : string =
    if off < 0 || off >= b.Length then ""
    else
        let mutable n = 0
        while off + n < b.Length && b.[off + n] <> 0uy do n <- n + 1
        let cs = Array.zeroCreate<char> n
        for i = 0 to n - 1 do cs.[i] <- char b.[off + i]
        String(cs)

let private popMaskCols (mask: int) : int =
    let mutable c = 0
    for i = 0 to 3 do
        if (mask &&& (1 <<< i)) <> 0 then c <- c + 1
    max 1 c

let private parseSigChunk (bytes: byte[]) (chunkOff: int) (chunkLen: int) (isV1: bool) : DxilSigElement[] =
    if chunkLen < 8 || chunkOff + chunkLen > bytes.Length then [||]
    else
        let count = int (readU32LE bytes chunkOff)
        let stride = if isV1 then 32 else 24
        let out = ResizeArray<DxilSigElement>()
        let tableStart = chunkOff + 8
        for i = 0 to count - 1 do
            let eOff = tableStart + i * stride
            if eOff + stride <= chunkOff + chunkLen then
                let baseOff = if isV1 then eOff + 4 else eOff // ISG1/OSG1 has leading Stream uint32
                let nameRel = int (readU32LE bytes baseOff)
                let semIdx = int (readU32LE bytes (baseOff + 4))
                let sysVal = int (readU32LE bytes (baseOff + 8))
                let compTyRaw = int (readU32LE bytes (baseOff + 12))
                let reg = int (readU32LE bytes (baseOff + 16))
                let mask = int bytes.[baseOff + 20]
                let compTy =
                    match compTyRaw with
                    | 1 -> U32
                    | 2 -> I32
                    | _ -> F32
                let name = readNullStr bytes (chunkOff + nameRel)
                out.Add
                    { SigId = i
                      Name = name
                      SemanticIndex = semIdx
                      SystemValue = sysVal
                      ComponentTy = compTy
                      Register = reg
                      Mask = mask
                      Cols = popMaskCols mask }
        out.ToArray()

let private parseDxbcContainer (bytes: byte[]) : Result<DxilContainerInfo, string> =
    if bytes.Length < 4 then
        Error "DXIL input too short"
    elif bytes.[0] = 0x42uy && bytes.[1] = 0x43uy && bytes.[2] = 0xC0uy && bytes.[3] = 0xDEuy then
        // Raw LLVM 3.7 DXIL bitcode without DXBC wrapper
        Ok
            { Stage = DxilCompute
              Major = 6
              Minor = 0
              BitcodeOffset = 0
              BitcodeSize = bytes.Length
              Inputs = [||]
              Outputs = [||] }
    elif bytes.Length < 32 || fourCC bytes 0 <> "DXBC" then
        Error "Expected DXBC container or raw DXIL LLVM bitcode"
    else
        let chunkCount = int (readU32LE bytes 28)
        if chunkCount <= 0 || 32 + chunkCount * 4 > bytes.Length then
            Error "Invalid DXBC chunk table"
        else
            let mutable dxilOff = -1
            let mutable dxilLen = 0
            let mutable ins : DxilSigElement[] = [||]
            let mutable outs : DxilSigElement[] = [||]
            for i = 0 to chunkCount - 1 do
                let cOff = int (readU32LE bytes (32 + i * 4))
                if cOff >= 0 && cOff + 8 <= bytes.Length then
                    let tag = fourCC bytes cOff
                    let cLen = int (readU32LE bytes (cOff + 4))
                    let dataOff = cOff + 8
                    if dataOff + cLen <= bytes.Length then
                        match tag with
                        | "DXIL" | "ILDB" when dxilOff < 0 ->
                            dxilOff <- dataOff
                            dxilLen <- cLen
                        | "ISGN" -> ins <- parseSigChunk bytes dataOff cLen false
                        | "ISG1" -> ins <- parseSigChunk bytes dataOff cLen true
                        | "OSGN" -> outs <- parseSigChunk bytes dataOff cLen false
                        | "OSG1" -> outs <- parseSigChunk bytes dataOff cLen true
                        | _ -> ()
            if dxilOff < 0 || dxilLen < 24 then
                Error "DXBC container missing DXIL/ILDB program chunk"
            else
                // 24-byte DxilProgramHeader:
                //   +0  uint32 ProgramVersion ((ProgramType << 16) | (Major << 4) | Minor)
                //   +4  uint32 SizeInUint32
                //   +8  uint32 DxilMagic ("DXIL")
                //   +12 uint32 DxilVersion
                //   +16 uint32 BitcodeOffset (relative to +8!)
                //   +20 uint32 BitcodeSize
                let progVer = readU32LE bytes dxilOff
                let progType = int ((progVer >>> 16) &&& 0xFFFFu)
                let major = int ((progVer >>> 4) &&& 0xFu)
                let minor = int (progVer &&& 0xFu)
                let magic = fourCC bytes (dxilOff + 8)
                let bcRel = int (readU32LE bytes (dxilOff + 16))
                let bcSz = int (readU32LE bytes (dxilOff + 20))
                let bcStart = dxilOff + 8 + bcRel
                if magic <> "DXIL" then
                    Error (sprintf "Invalid DxilProgramHeader magic '%s'" magic)
                elif bcStart < dxilOff || bcSz < 4 || bcStart + bcSz > bytes.Length then
                    Error "DXIL bitcode range out of bounds"
                else
                    let stage =
                        match progType with
                        | 0 -> DxilPixel
                        | 1 -> DxilVertex
                        | 5 -> DxilCompute
                        | _ -> DxilCompute
                    Ok
                        { Stage = stage
                          Major = major
                          Minor = minor
                          BitcodeOffset = bcStart
                          BitcodeSize = bcSz
                          Inputs = ins
                          Outputs = outs }

// =============================================================================
// 2. DXIL Named Metadata Parser (!dx.shaderModel, !dx.entryPoints, !dx.resources)
// =============================================================================

let private mdStr (m: LlvmModule) (idx: int) : string option =
    if idx >= 0 && idx < m.Metadata.Length then
        match m.Metadata.[idx] with MdString s -> Some s | _ -> None
    else None

let private mdInt (m: LlvmModule) (idx: int) : int option =
    if idx >= 0 && idx < m.Metadata.Length then
        match m.Metadata.[idx] with
        | MdValue(_, vid) when vid >= 0 && vid < m.ModuleValues.Length ->
            match m.ModuleValues.[vid] with
            | VConst(CInt(_, v)) -> Some (int v)
            | VConst(CZero _) -> Some 0
            | _ -> None
        | _ -> None
    else None

let private mdNode (m: LlvmModule) (idx: int) : int[] option =
    if idx >= 0 && idx < m.Metadata.Length then
        match m.Metadata.[idx] with MdNode xs | MdDistinctNode xs -> Some xs | _ -> None
    else None

type private DxilParsedMeta =
    { EntryFunc: LlvmFunction
      EntryName: string
      Stage: DxilStage
      NumThreads: int * int * int
      Inputs: DxilSigElement[]
      Outputs: DxilSigElement[]
      Resources: DxilResourceDecl[] }

let private parseSigFromMd (m: LlvmModule) (listMdIdx: int) : DxilSigElement[] =
    let out = ResizeArray<DxilSigElement>()
    match mdNode m listMdIdx with
    | Some elemIds ->
        for eid in elemIds do
            match mdNode m eid with
            | Some fs when fs.Length >= 9 ->
                let sigId = match mdInt m fs.[0] with Some x -> x | None -> out.Count
                let name = match mdStr m fs.[1] with Some s -> s | None -> sprintf "ATTR%d" sigId
                let compTy =
                    match mdInt m fs.[2] with
                    | Some 4 -> I32
                    | Some 5 -> U32
                    | Some 1 -> Bool
                    | _ -> F32
                let sysVal =
                    match mdInt m fs.[3] with
                    | Some 3 -> 1   // DXIL SemanticKind::Position -> SV_Position
                    | Some 1 -> 6   // VertexID
                    | Some 2 -> 8   // InstanceID
                    | Some 13 -> 9  // IsFrontFace
                    | Some 16 -> 64 // Target
                    | Some 17 -> 65 // Depth
                    | _ -> 0
                let semIdx =
                    match mdNode m fs.[4] with
                    | Some arr when arr.Length > 0 -> match mdInt m arr.[0] with Some x -> x | None -> 0
                    | _ -> 0
                let cols = match mdInt m fs.[7] with Some c when c >= 1 && c <= 4 -> c | _ -> 4
                let startRow = match mdInt m fs.[8] with Some r -> r | None -> sigId
                let mask = (1 <<< cols) - 1
                out.Add
                    { SigId = sigId
                      Name = name
                      SemanticIndex = semIdx
                      SystemValue = sysVal
                      ComponentTy = compTy
                      Register = if startRow >= 0 then startRow else sigId
                      Mask = mask
                      Cols = cols }
            | _ -> ()
    | None -> ()
    out.ToArray()

let private parseResourcesFromMd (m: LlvmModule) (resNodeIdx: int) : DxilResourceDecl[] =
    let out = ResizeArray<DxilResourceDecl>()
    let parseList (cls: DxilResourceClass) (listIdx: int) =
        match mdNode m listIdx with
        | Some items ->
            for itemId in items do
                match mdNode m itemId with
                | Some fs when fs.Length >= 6 ->
                    let rangeId = match mdInt m fs.[0] with Some x -> x | None -> 0
                    let name = match mdStr m fs.[2] with Some s -> s | None -> sprintf "res%d" rangeId
                    let space = match mdInt m fs.[3] with Some x -> x | None -> 0
                    let lower = match mdInt m fs.[4] with Some x -> x | None -> 0
                    let size = match mdInt m fs.[5] with Some x -> x | None -> 1
                    let shape, strideOrSize =
                        match cls with
                        | DxilResourceClass.ResCbv ->
                            let sz = if fs.Length > 6 then match mdInt m fs.[6] with Some x -> x | None -> 64 else 64
                            DxilResourceShape.ShapeCBuffer, sz
                        | DxilResourceClass.ResSampler ->
                            DxilResourceShape.ShapeSampler, 0
                        | _ ->
                            let sh =
                                if fs.Length > 6 then
                                    match mdInt m fs.[6] with
                                    | Some 1 -> DxilResourceShape.ShapeTex1D
                                    | Some 2 -> DxilResourceShape.ShapeTex2D
                                    | Some 3 -> DxilResourceShape.ShapeTex2DMS
                                    | Some 4 -> DxilResourceShape.ShapeTex3D
                                    | Some 5 -> DxilResourceShape.ShapeTexCube
                                    | Some 10 -> DxilResourceShape.ShapeTypedBuf
                                    | Some 11 -> DxilResourceShape.ShapeRawBuf
                                    | Some 12 -> DxilResourceShape.ShapeStructuredBuf
                                    | _ -> DxilResourceShape.ShapeRawBuf
                                else DxilResourceShape.ShapeRawBuf
                            sh, 4
                    out.Add
                        { Class = cls
                          RangeId = rangeId
                          Name = name
                          Space = space
                          LowerBound = lower
                          RangeSize = size
                          Shape = shape
                          StrideOrSize = strideOrSize }
                | _ -> ()
        | None -> ()

    match mdNode m resNodeIdx with
    | Some lists ->
        if lists.Length > 0 && lists.[0] >= 0 then parseList DxilResourceClass.ResSrv lists.[0]
        if lists.Length > 1 && lists.[1] >= 0 then parseList DxilResourceClass.ResUav lists.[1]
        if lists.Length > 2 && lists.[2] >= 0 then parseList DxilResourceClass.ResCbv lists.[2]
        if lists.Length > 3 && lists.[3] >= 0 then parseList DxilResourceClass.ResSampler lists.[3]
    | None -> ()
    out.ToArray()

let private parseDxilMeta (cinfo: DxilContainerInfo) (m: LlvmModule) : Result<DxilParsedMeta, string> =
    let mutable stage = cinfo.Stage
    match m.NamedMetadata.TryGetValue "dx.shaderModel" with
    | true, ids when ids.Length > 0 ->
        match mdNode m ids.[0] with
        | Some ops when ops.Length > 0 ->
            match mdStr m ops.[0] with
            | Some "vs" -> stage <- DxilVertex
            | Some "ps" -> stage <- DxilPixel
            | Some "cs" -> stage <- DxilCompute
            | _ -> ()
        | _ -> ()
    | _ -> ()

    let mutable entryFuncOpt : LlvmFunction option = None
    let mutable entryName = "main"
    let mutable numThreads = (64, 1, 1)
    let mutable ins = cinfo.Inputs
    let mutable outs = cinfo.Outputs
    let mutable resources : DxilResourceDecl[] = [||]

    match m.NamedMetadata.TryGetValue "dx.resources" with
    | true, ids when ids.Length > 0 ->
        resources <- parseResourcesFromMd m ids.[0]
    | _ -> ()

    match m.NamedMetadata.TryGetValue "dx.entryPoints" with
    | true, epIds when epIds.Length > 0 ->
        match mdNode m epIds.[0] with
        | Some ops ->
            if ops.Length > 0 && ops.[0] >= 0 && ops.[0] < m.Metadata.Length then
                match m.Metadata.[ops.[0]] with
                | MdValue(_, vid) ->
                    for f in m.Functions do
                        if f.ValueId = vid && not f.IsProto then entryFuncOpt <- Some f
                | _ -> ()
            if ops.Length > 1 then
                match mdStr m ops.[1] with
                | Some s when s.Length > 0 -> entryName <- s
                | _ -> ()
            if ops.Length > 2 && ops.[2] >= 0 then
                match mdNode m ops.[2] with
                | Some sigs ->
                    if ins.Length = 0 && sigs.Length > 0 && sigs.[0] >= 0 then
                        ins <- parseSigFromMd m sigs.[0]
                    if outs.Length = 0 && sigs.Length > 1 && sigs.[1] >= 0 then
                        outs <- parseSigFromMd m sigs.[1]
                | None -> ()
            if resources.Length = 0 && ops.Length > 3 && ops.[3] >= 0 then
                resources <- parseResourcesFromMd m ops.[3]
            if ops.Length > 4 && ops.[4] >= 0 then
                match mdNode m ops.[4] with
                | Some props ->
                    let mutable i = 0
                    while i + 1 < props.Length do
                        match mdInt m props.[i] with
                        | Some 4 -> // DXIL ShaderProperty::NumThreads
                            match mdNode m props.[i + 1] with
                            | Some t when t.Length >= 3 ->
                                let tx = match mdInt m t.[0] with Some x when x > 0 -> x | _ -> 1
                                let ty = match mdInt m t.[1] with Some x when x > 0 -> x | _ -> 1
                                let tz = match mdInt m t.[2] with Some x when x > 0 -> x | _ -> 1
                                numThreads <- (tx, ty, tz)
                            | _ -> ()
                        | _ -> ()
                        i <- i + 2
                | None -> ()
        | None -> ()
    | _ -> ()

    let entryFunc =
        match entryFuncOpt with
        | Some f -> Some f
        | None ->
            m.Functions |> Array.tryFind (fun f -> not f.IsProto)

    match entryFunc with
    | None -> Error "DXIL module has no entry-point function definition"
    | Some fn ->
        Ok
            { EntryFunc = fn
              EntryName = if entryName.Length > 0 then entryName else fn.Name
              Stage = stage
              NumThreads = numThreads
              Inputs = ins
              Outputs = outs
              Resources = resources }

// =============================================================================
// 3. DXIL -> Gpu.Ir Lowerer (powered by LlvmBitcode + Rbt.Compiler.Core)
// =============================================================================

type private DxilHandle =
    { Class: DxilResourceClass
      RangeId: int
      RegIndex: int
      Shape: DxilResourceShape
      Binding: int }

type private DxilIrVal =
    | DIrScalar of id: ValueId * ty: Ty
    | DIrHandle of DxilHandle
    | DIrSharedPtr of constByteOff: int * dynByteOff: ValueId option
    | DIrLocalPtr of slotId: ValueId * elemTy: Ty
    | DIrStruct of fields: DxilIrVal[]

let private lowerDxil (meta: DxilParsedMeta) (m: LlvmModule) : Result<Kernel, string> =
    let fn = meta.EntryFunc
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

    // Map groupshared globals (addrspace 3) into Kernel.SharedBytes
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

    let emitZeroOf (dst: ResizeArray<Instr>) (ty: Ty) : ValueId =
        match ty with
        | Scalar F32 -> emitConstF32 dst 0.0f
        | Scalar I32 -> emitConstI32 dst 0
        | Scalar U32 -> emitConstU32 dst 0u
        | Scalar Bool -> emitConstBool dst false
        | Vec(s, n) ->
            let z = match s with F32 -> CF32 0.0f | I32 -> CI32 0 | U32 -> CU32 0u | Bool -> CBool false
            emitTo dst (fun id -> Instr.Const(id, ty, CVec(List.init n (fun _ -> z))))
        | Ptr _ -> emitConstI32 dst 0

    // Pre-allocate input value IDs & output component local slots for graphics stages
    let sigInputVal = Dictionary<int, ValueId * Ty>()
    for s in meta.Inputs do
        let ty = if s.Cols = 1 then Scalar s.ComponentTy else Vec(s.ComponentTy, s.Cols)
        let id =
            match s.SystemValue with
            | 1 when meta.Stage = DxilPixel ->
                emitTo prologue (fun v -> Instr.LoadBuiltin(v, Vec(F32, 4), Builtin.FragCoord))
            | 6 when meta.Stage = DxilVertex ->
                emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.VertexIndex))
            | 8 when meta.Stage = DxilVertex ->
                emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar U32, Builtin.InstanceIndex))
            | 9 when meta.Stage = DxilPixel ->
                emitTo prologue (fun v -> Instr.LoadBuiltin(v, Scalar Bool, Builtin.FrontFacing))
            | _ ->
                let nm = if s.SemanticIndex = 0 then s.Name else sprintf "%s%d" s.Name s.SemanticIndex
                ensureInput s.Register ty nm
                emitTo prologue (fun v -> Instr.LoadInput(v, ty, s.Register))
        let actualTy =
            match s.SystemValue with
            | 1 when meta.Stage = DxilPixel -> Vec(F32, 4)
            | 6 | 8 when meta.Stage = DxilVertex -> Scalar U32
            | 9 when meta.Stage = DxilPixel -> Scalar Bool
            | _ -> ty
        sigInputVal.[s.SigId] <- (id, actualTy)

    // Output slots: each (sigId, col) writes to an AllocLocal so StoreOutput composes cleanly at Return
    let sigOutSlots = Dictionary<struct (int * int), ValueId * ScalarTy>()
    for s in meta.Outputs do
        let ty = if s.Cols = 1 then Scalar s.ComponentTy else Vec(s.ComponentTy, s.Cols)
        if s.SystemValue = 0 || s.SystemValue = 64 then
            let nm = if s.SemanticIndex = 0 then s.Name else sprintf "%s%d" s.Name s.SemanticIndex
            ensureOutput s.Register ty nm
        for c = 0 to s.Cols - 1 do
            let slot = emitTo prologue (fun v -> Instr.AllocLocal(v, Scalar s.ComponentTy))
            let z = emitZeroOf prologue (Scalar s.ComponentTy)
            prologue.Add(Instr.StoreLocal(slot, z))
            sigOutSlots.[struct (s.SigId, c)] <- (slot, s.ComponentTy)

    // Resource lookup by (Class, RangeId)
    let findResource (cls: DxilResourceClass) (rangeId: int) (regIdx: int) : DxilHandle =
        let found =
            meta.Resources
            |> Array.tryFind (fun r -> r.Class = cls && r.RangeId = rangeId)
        let reg, shape, name =
            match found with
            | Some r -> (if regIdx >= r.LowerBound then regIdx else r.LowerBound), r.Shape, r.Name
            | None ->
                let defShape =
                    match cls with
                    | DxilResourceClass.ResCbv -> DxilResourceShape.ShapeCBuffer
                    | DxilResourceClass.ResSampler -> DxilResourceShape.ShapeSampler
                    | DxilResourceClass.ResUav -> DxilResourceShape.ShapeRawBuf
                    | _ -> DxilResourceShape.ShapeTex2D
                regIdx, defShape, sprintf "r%d" regIdx
        let binding =
            match cls with
            | DxilResourceClass.ResUav ->
                let b = uavBinding reg
                match shape with
                | DxilResourceShape.ShapeTex2D | DxilResourceShape.ShapeTex1D | DxilResourceShape.ShapeTex3D ->
                    ensureTexture b name
                | _ ->
                    ensureBuffer b (Scalar F32) name
                b
            | DxilResourceClass.ResSrv ->
                let b = resourceBinding reg
                match shape with
                | DxilResourceShape.ShapeRawBuf | DxilResourceShape.ShapeStructuredBuf | DxilResourceShape.ShapeTypedBuf ->
                    ensureBuffer b (Scalar F32) name
                | _ ->
                    ensureTexture b name
                b
            | DxilResourceClass.ResSampler -> samplerBinding reg
            | DxilResourceClass.ResCbv ->
                let b = constantBinding reg
                ensureUniform b (Vec(F32, 4)) name
                b
            | _ -> uavBinding reg
        { Class = cls; RangeId = rangeId; RegIndex = reg; Shape = shape; Binding = binding }

    let valMap = Dictionary<int, DxilIrVal>()
    let crossLocals = Dictionary<int, ValueId * Ty>()

    // Allocate function-entry AllocLocal slots for cross-block SSA values & LLVM Phis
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

    // Allocate function-entry AllocLocal slots for Rbt.Compiler.Core Mem2Reg promoted Phis
    for b = 0 to fn.Blocks.Length - 1 do
        let phis = DenseMap.getOr analysis.PromotedPhisByBlock (BlockId.ofIndex b) [||]
        for ph in phis do
            let resIdx = VRegId.index ph.Result
            if not (crossLocals.ContainsKey resIdx) then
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

    let rec evalVal (dst: ResizeArray<Instr>) (vid: int) : DxilIrVal =
        if vid < 0 then DIrScalar(emitConstI32 dst 0, Scalar I32)
        else
            match crossLocals.TryGetValue vid with
            | true, (slot, slotTy) ->
                DIrScalar(emitTo dst (fun v -> Instr.LoadLocal(v, slotTy, slot)), slotTy)
            | _ ->
                match valMap.TryGetValue vid with
                | true, v -> v
                | _ ->
                    match DenseMap.tryGet analysis.FoldedConsts (VRegId.ofIndex vid) with
                    | ValueSome (FoldF32 f) -> DIrScalar(emitConstF32 dst f, Scalar F32)
                    | ValueSome (FoldI32 i) -> DIrScalar(emitConstI32 dst i, Scalar I32)
                    | ValueSome (FoldBool b) -> DIrScalar(emitConstBool dst b, Scalar Bool)
                    | ValueNone ->
                        if vid < fn.Values.Length then
                            match fn.Values.[vid] with
                            | VGlobal gi when gi >= 0 && gi < m.Globals.Length ->
                                let g = m.Globals.[gi]
                                match sharedGlobalOffsets.TryGetValue g.ValueId with
                                | true, off -> DIrSharedPtr(off, None)
                                | _ -> DIrScalar(emitConstI32 dst 0, Scalar I32)
                            | VConst c ->
                                match c with
                                | CInt(1, v) -> DIrScalar(emitConstBool dst (v <> 0L), Scalar Bool)
                                | CInt(_, v) -> DIrScalar(emitConstI32 dst (int32 v), Scalar I32)
                                | CFloat32 f -> DIrScalar(emitConstF32 dst f, Scalar F32)
                                | CFloat64 d -> DIrScalar(emitConstF32 dst (float32 d), Scalar F32)
                                | CZero ty | CUndef ty | CPoison ty ->
                                    let it = llvmTyToIrTy ty
                                    DIrScalar(emitZeroOf dst it, it)
                                | _ -> DIrScalar(emitConstI32 dst 0, Scalar I32)
                            | _ -> DIrScalar(emitConstI32 dst 0, Scalar I32)
                        else DIrScalar(emitConstI32 dst 0, Scalar I32)

    and evalScalar (dst: ResizeArray<Instr>) (vid: int) : ValueId * Ty =
        match evalVal dst vid with
        | DIrScalar(id, ty) -> id, ty
        | DIrStruct fs when fs.Length > 0 ->
            match fs.[0] with DIrScalar(id, ty) -> id, ty | _ -> emitConstI32 dst 0, Scalar I32
        | _ -> emitConstI32 dst 0, Scalar I32

    let storeResult (dst: ResizeArray<Instr>) (vid: int) (v: DxilIrVal) =
        if vid >= 0 then
            valMap.[vid] <- v
            match crossLocals.TryGetValue vid, v with
            | (true, (slot, slotTy)), DIrScalar(id, idTy) ->
                dst.Add(Instr.StoreLocal(slot, coerceScalar dst id idTy slotTy))
            | _ -> ()

    let lowerByteOffset (dst: ResizeArray<Instr>) (constOff: int) (dynOffOpt: ValueId option) : ValueId =
        match dynOffOpt with
        | None -> emitConstI32 dst constOff
        | Some d when constOff = 0 -> d
        | Some d ->
            let c = emitConstI32 dst constOff
            emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, d, c))

    let evalHandle (dst: ResizeArray<Instr>) (vid: int) (defClass: DxilResourceClass) : DxilHandle =
        match evalVal dst vid with
        | DIrHandle h -> h
        | _ -> findResource defClass 0 0

    let lowerDxOp (dst: ResizeArray<Instr>) (ins: LlvmInstr) (args: int[]) =
        let opCode = if args.Length > 0 then match tryConstInt args.[0] with Some x -> x | None -> -1 else -1
        let resTy = llvmTyToIrTy ins.ResultTy

        let emitUn (uop: UnOp) =
            let a, at = evalScalar dst args.[1]
            let v = emitTo dst (fun id -> Instr.Un(id, at, uop, a))
            storeResult dst ins.ResultValId (DIrScalar(v, at))

        let emitBin (bop: BinOp) (forceTy: Ty option) =
            let a, at = evalScalar dst args.[1]
            let b, bt = evalScalar dst args.[2]
            let wt = match forceTy with Some t -> t | None -> at
            let ac = coerceScalar dst a at wt
            let bc = coerceScalar dst b bt wt
            let v = emitTo dst (fun id -> Instr.Bin(id, wt, bop, ac, bc))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v wt resTy, resTy))

        let unpackVec4Struct (vec4Id: ValueId) : DxilIrVal =
            let c0 = emitTo dst (fun id -> Instr.Extract(id, Scalar F32, vec4Id, 0))
            let c1 = emitTo dst (fun id -> Instr.Extract(id, Scalar F32, vec4Id, 1))
            let c2 = emitTo dst (fun id -> Instr.Extract(id, Scalar F32, vec4Id, 2))
            let c3 = emitTo dst (fun id -> Instr.Extract(id, Scalar F32, vec4Id, 3))
            DIrStruct [| DIrScalar(c0, Scalar F32); DIrScalar(c1, Scalar F32); DIrScalar(c2, Scalar F32); DIrScalar(c3, Scalar F32); DIrScalar(emitConstI32 dst 0, Scalar I32) |]

        match opCode with
        // --- Inputs & Outputs ---
        | 4 -> // dx.op.loadInput(op, sigId, rowIdx, colIdx, gsVertexAxis)
            let sigId = if args.Length > 1 then match tryConstInt args.[1] with Some x -> x | None -> 0 else 0
            let col = if args.Length > 3 then match tryConstInt args.[3] with Some x -> x | None -> 0 else 0
            match sigInputVal.TryGetValue sigId with
            | true, (inId, inTy) ->
                let v, vt =
                    match inTy with
                    | Vec(st, _) ->
                        let e = emitTo dst (fun id -> Instr.Extract(id, Scalar st, inId, col))
                        e, Scalar st
                    | Scalar _ -> inId, inTy
                    | _ -> inId, resTy
                storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v vt resTy, resTy))
            | _ ->
                storeResult dst ins.ResultValId (DIrScalar(emitZeroOf dst resTy, resTy))
        | 5 -> // dx.op.storeOutput(op, sigId, rowIdx, colIdx, value)
            let sigId = if args.Length > 1 then match tryConstInt args.[1] with Some x -> x | None -> 0 else 0
            let col = if args.Length > 3 then match tryConstInt args.[3] with Some x -> x | None -> 0 else 0
            let v, vt = evalScalar dst args.[4]
            match sigOutSlots.TryGetValue(struct (sigId, col)) with
            | true, (slot, st) ->
                dst.Add(Instr.StoreLocal(slot, coerceScalar dst v vt (Scalar st)))
            | _ -> ()
        // --- Compute Thread / Group Built-ins ---
        | 93 -> // ThreadId(op, component)
            let comp = if args.Length > 1 then match tryConstInt args.[1] with Some c -> c | None -> 0 else 0
            let btn = match comp with 1 -> Builtin.GlobalInvocationIdY | 2 -> Builtin.GlobalInvocationIdZ | _ -> Builtin.GlobalInvocationIdX
            let v = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, btn))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v (Scalar U32) resTy, resTy))
        | 94 -> // GroupId(op, component)
            let comp = if args.Length > 1 then match tryConstInt args.[1] with Some c -> c | None -> 0 else 0
            let btn = match comp with 1 -> Builtin.WorkgroupIdY | 2 -> Builtin.WorkgroupIdZ | _ -> Builtin.WorkgroupIdX
            let v = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, btn))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v (Scalar U32) resTy, resTy))
        | 95 -> // ThreadIdInGroup(op, component)
            let comp = if args.Length > 1 then match tryConstInt args.[1] with Some c -> c | None -> 0 else 0
            let btn = match comp with 1 -> Builtin.WorkitemIdY | 2 -> Builtin.WorkitemIdZ | _ -> Builtin.WorkitemIdX
            let v = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, btn))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v (Scalar U32) resTy, resTy))
        | 96 -> // FlattenedThreadIdInGroup(op)
            let lx, ly, _ = meta.NumThreads
            let ix = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, Builtin.WorkitemIdX))
            let iy = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, Builtin.WorkitemIdY))
            let iz = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, Builtin.WorkitemIdZ))
            let clx = emitConstU32 dst (uint32 lx)
            let cly = emitConstU32 dst (uint32 ly)
            let t0 = emitTo dst (fun id -> Instr.Bin(id, Scalar U32, BinOp.Mul, iz, cly))
            let t1 = emitTo dst (fun id -> Instr.Bin(id, Scalar U32, BinOp.Add, iy, t0))
            let t2 = emitTo dst (fun id -> Instr.Bin(id, Scalar U32, BinOp.Mul, t1, clx))
            let flat = emitTo dst (fun id -> Instr.Bin(id, Scalar U32, BinOp.Add, ix, t2))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst flat (Scalar U32) resTy, resTy))
        // --- Resource Handles ---
        | 57 -> // createHandle(op, resClass, rangeId, index, nonUniform)
            let clsRaw = if args.Length > 1 then match tryConstInt args.[1] with Some x -> x | None -> 0 else 0
            let rangeId = if args.Length > 2 then match tryConstInt args.[2] with Some x -> x | None -> 0 else 0
            let regIdx = if args.Length > 3 then match tryConstInt args.[3] with Some x -> x | None -> 0 else 0
            let cls =
                match clsRaw with
                | 0 -> DxilResourceClass.ResSrv
                | 1 -> DxilResourceClass.ResUav
                | 2 -> DxilResourceClass.ResCbv
                | _ -> DxilResourceClass.ResSampler
            storeResult dst ins.ResultValId (DIrHandle(findResource cls rangeId regIdx))
        | 217 -> // createHandleFromBinding(op, resBind, index, nonUniform) (SM 6.6)
            let regIdx = if args.Length > 2 then match tryConstInt args.[2] with Some x -> x | None -> 0 else 0
            storeResult dst ins.ResultValId (DIrHandle(findResource DxilResourceClass.ResUav 0 regIdx))
        | 216 -> // annotateHandle(op, handle, props) (SM 6.6)
            if args.Length > 1 then
                storeResult dst ins.ResultValId (evalVal dst args.[1])
        // --- CBuffer Loads ---
        | 58 -> // cbufferLoad(op, handle, byteOffset)
            let h = evalHandle dst args.[1] DxilResourceClass.ResCbv
            let off, offTy = evalScalar dst args.[2]
            let offI = coerceScalar dst off offTy (Scalar I32)
            let v = emitTo dst (fun id -> Instr.LoadUniformOffset(id, resTy, 0, h.Binding, offI))
            storeResult dst ins.ResultValId (DIrScalar(v, resTy))
        | 59 -> // cbufferLoadLegacy(op, handle, regIndex) -> struct { f0, f1, f2, f3 } (16 bytes per reg)
            let h = evalHandle dst args.[1] DxilResourceClass.ResCbv
            let reg, regTy = evalScalar dst args.[2]
            let regI = coerceScalar dst reg regTy (Scalar I32)
            let c16 = emitConstI32 dst 16
            let baseOff = emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, regI, c16))
            let elemTy =
                match ins.ResultTy with
                | TyStruct(_, _, fs) when fs.Length > 0 -> llvmTyToIrTy fs.[0]
                | _ -> Scalar F32
            let fields =
                Array.init 4 (fun i ->
                    let off =
                        if i = 0 then baseOff
                        else
                            let ci = emitConstI32 dst (i * 4)
                            emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, baseOff, ci))
                    let lv = emitTo dst (fun id -> Instr.LoadUniformOffset(id, elemTy, 0, h.Binding, off))
                    DIrScalar(lv, elemTy))
            storeResult dst ins.ResultValId (DIrStruct fields)
        // --- Buffer Loads & Stores ---
        | 68 | 139 -> // bufferLoad (68) / rawBufferLoad (139): (op, handle, idx, elemOff, ...)
            let h = evalHandle dst args.[1] DxilResourceClass.ResUav
            let idx, idxTy = evalScalar dst args.[2]
            let idxI = coerceScalar dst idx idxTy (Scalar I32)
            let baseByteOff =
                if opCode = 139 || h.Shape = DxilResourceShape.ShapeRawBuf then
                    // RawBuffer: idx is already byte offset; if structured, idx * stride + elemOff
                    if args.Length > 3 then
                        match tryConstInt args.[3] with
                        | Some 0 -> idxI
                        | _ ->
                            let eo, eot = evalScalar dst args.[3]
                            let eoI = coerceScalar dst eo eot (Scalar I32)
                            emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, idxI, eoI))
                    else idxI
                else
                    let c4 = emitConstI32 dst 4
                    emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, idxI, c4))
            let elemTy =
                match ins.ResultTy with
                | TyStruct(_, _, fs) when fs.Length > 0 -> llvmTyToIrTy fs.[0]
                | _ -> Scalar F32
            let mask =
                if opCode = 139 && args.Length > 4 then
                    match tryConstInt args.[4] with Some m -> m | None -> 1
                else 1
            let fields =
                Array.init 5 (fun i ->
                    if i < 4 && (mask &&& (1 <<< i)) <> 0 then
                        let off =
                            if i = 0 then baseByteOff
                            else
                                let ci = emitConstI32 dst (i * 4)
                                emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, baseByteOff, ci))
                        let lv = emitTo dst (fun id -> Instr.LoadBuffer(id, elemTy, h.Binding, off))
                        DIrScalar(lv, elemTy)
                    else
                        DIrScalar(emitZeroOf dst elemTy, elemTy))
            storeResult dst ins.ResultValId (DIrStruct fields)
        | 69 | 140 -> // bufferStore (69) / rawBufferStore (140): (op, handle, idx, elemOff, v0, v1, v2, v3, mask, ...)
            let h = evalHandle dst args.[1] DxilResourceClass.ResUav
            let idx, idxTy = evalScalar dst args.[2]
            let idxI = coerceScalar dst idx idxTy (Scalar I32)
            let baseByteOff =
                if opCode = 140 || h.Shape = DxilResourceShape.ShapeRawBuf then
                    if args.Length > 3 then
                        match tryConstInt args.[3] with
                        | Some 0 -> idxI
                        | _ ->
                            let eo, eot = evalScalar dst args.[3]
                            let eoI = coerceScalar dst eo eot (Scalar I32)
                            emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, idxI, eoI))
                    else idxI
                else
                    let c4 = emitConstI32 dst 4
                    emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, idxI, c4))
            let mask = if args.Length > 8 then match tryConstInt args.[8] with Some m -> m | None -> 1 else 1
            for i = 0 to 3 do
                if (mask &&& (1 <<< i)) <> 0 && 4 + i < args.Length then
                    let v, _ = evalScalar dst args.[4 + i]
                    let off =
                        if i = 0 then baseByteOff
                        else
                            let ci = emitConstI32 dst (i * 4)
                            emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, baseByteOff, ci))
                    dst.Add(Instr.StoreBuffer(h.Binding, off, v))
        // --- Texture Sampling, Load, Store, Dimensions ---
        | 60 | 61 | 62 | 63 | 64 | 65 ->
            // sample(op, texH, smpH, u, v, w, a, off0, off1, off2, clamp/lod/bias)
            let th = evalHandle dst args.[1] DxilResourceClass.ResSrv
            let sh = evalHandle dst args.[2] DxilResourceClass.ResSampler
            let u, ut = evalScalar dst args.[3]
            let v, vt = evalScalar dst args.[4]
            let uf = coerceScalar dst u ut (Scalar F32)
            let vf = coerceScalar dst v vt (Scalar F32)
            let sampledId =
                if th.Shape = DxilResourceShape.ShapeTexCube && args.Length > 5 then
                    let w, wt = evalScalar dst args.[5]
                    let wf = coerceScalar dst w wt (Scalar F32)
                    let dir = emitTo dst (fun id -> Instr.Compose(id, Vec(F32, 3), [ uf; vf; wf ]))
                    emitTo dst (fun id -> Instr.SampleCubeWithSampler(id, Vec(F32, 4), th.Binding, sh.Binding, dir))
                else
                    let uv = emitTo dst (fun id -> Instr.Compose(id, Vec(F32, 2), [ uf; vf ]))
                    if opCode = 62 && args.Length > 10 then
                        let lod, lt = evalScalar dst args.[10]
                        let lodF = coerceScalar dst lod lt (Scalar F32)
                        emitTo dst (fun id -> Instr.SampleTextureLodWithSampler(id, Vec(F32, 4), th.Binding, sh.Binding, uv, lodF))
                    elif opCode = 65 then
                        let z = emitConstF32 dst 0.0f
                        emitTo dst (fun id -> Instr.SampleTextureLodWithSampler(id, Vec(F32, 4), th.Binding, sh.Binding, uv, z))
                    else
                        emitTo dst (fun id -> Instr.SampleTextureWithSampler(id, Vec(F32, 4), th.Binding, sh.Binding, uv))
            storeResult dst ins.ResultValId (unpackVec4Struct sampledId)
        | 66 -> // textureLoad(op, handle, mipLevel, coord0, coord1, ...)
            let th = evalHandle dst args.[1] DxilResourceClass.ResSrv
            let lod, lt = evalScalar dst args.[2]
            let cx, cxt = evalScalar dst args.[3]
            let cy, cyt = evalScalar dst args.[4]
            let coord = emitTo dst (fun id -> Instr.Compose(id, Vec(I32, 2), [ coerceScalar dst cx cxt (Scalar I32); coerceScalar dst cy cyt (Scalar I32) ]))
            let fetched = emitTo dst (fun id -> Instr.TexelFetch(id, Vec(F32, 4), th.Binding, coord, coerceScalar dst lod lt (Scalar I32)))
            storeResult dst ins.ResultValId (unpackVec4Struct fetched)
        | 67 -> // textureStore(op, handle, coord0, coord1, coord2, v0, v1, v2, v3, mask)
            let th = evalHandle dst args.[1] DxilResourceClass.ResUav
            let cx, cxt = evalScalar dst args.[2]
            let cy, cyt = evalScalar dst args.[3]
            let coord = emitTo dst (fun id -> Instr.Compose(id, Vec(I32, 2), [ coerceScalar dst cx cxt (Scalar I32); coerceScalar dst cy cyt (Scalar I32) ]))
            let comps =
                [ for i in 0 .. 3 ->
                    let vv, vt = evalScalar dst args.[5 + i]
                    coerceScalar dst vv vt (Scalar F32) ]
            let v4 = emitTo dst (fun id -> Instr.Compose(id, Vec(F32, 4), comps))
            dst.Add(Instr.StoreImage(th.Binding, coord, v4))
        | 72 -> // getDimensions(op, handle, mipLevel)
            let th = evalHandle dst args.[1] DxilResourceClass.ResSrv
            let lod = if args.Length > 2 then coerceScalar dst (fst (evalScalar dst args.[2])) (snd (evalScalar dst args.[2])) (Scalar I32) else emitConstI32 dst 0
            let sz2 = emitTo dst (fun id -> Instr.TextureSize(id, Vec(I32, 2), th.Binding, lod))
            let w = emitTo dst (fun id -> Instr.Extract(id, Scalar I32, sz2, 0))
            let h = emitTo dst (fun id -> Instr.Extract(id, Scalar I32, sz2, 1))
            let one = emitConstI32 dst 1
            storeResult dst ins.ResultValId (DIrStruct [| DIrScalar(w, Scalar I32); DIrScalar(h, Scalar I32); DIrScalar(one, Scalar I32); DIrScalar(one, Scalar I32) |])
        // --- Derivatives & Discard ---
        | 83 | 85 -> // derivCoarseX / derivFineX
            let a, at = evalScalar dst args.[1]
            let v = emitTo dst (fun id -> Instr.Dfdx(id, at, a))
            storeResult dst ins.ResultValId (DIrScalar(v, at))
        | 84 | 86 -> // derivCoarseY / derivFineY
            let a, at = evalScalar dst args.[1]
            let v = emitTo dst (fun id -> Instr.Dfdy(id, at, a))
            storeResult dst ins.ResultValId (DIrScalar(v, at))
        | 82 -> // discard(op, cond)
            let c, ct = evalScalar dst args.[1]
            let cb = coerceScalar dst c ct (Scalar Bool)
            dst.Add(Instr.If(cb, { Instrs = [ Instr.Discard ] }, { Instrs = [] }))
        // --- Unary Math ---
        | 6 -> emitUn UnOp.Abs
        | 7 -> // Saturate
            let a, at = evalScalar dst args.[1]
            let z = emitConstF32 dst 0.0f
            let o = emitConstF32 dst 1.0f
            let m0 = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Max, a, z))
            let m1 = emitTo dst (fun id -> Instr.Bin(id, at, BinOp.Min, m0, o))
            storeResult dst ins.ResultValId (DIrScalar(m1, at))
        | 8 -> // IsNaN
            let a, _ = evalScalar dst args.[1]
            let v = emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, a, a))
            storeResult dst ins.ResultValId (DIrScalar(v, Scalar Bool))
        | 9 -> // IsInf
            let a, at = evalScalar dst args.[1]
            let ab = emitTo dst (fun id -> Instr.Un(id, at, UnOp.Abs, a))
            let inf = emitConstF32 dst Single.PositiveInfinity
            let v = emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Eq, ab, inf))
            storeResult dst ins.ResultValId (DIrScalar(v, Scalar Bool))
        | 10 -> // IsFinite
            let a, at = evalScalar dst args.[1]
            let ab = emitTo dst (fun id -> Instr.Un(id, at, UnOp.Abs, a))
            let inf = emitConstF32 dst Single.PositiveInfinity
            let v = emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Lt, ab, inf))
            storeResult dst ins.ResultValId (DIrScalar(v, Scalar Bool))
        | 12 -> emitUn UnOp.Cos
        | 13 -> emitUn UnOp.Sin
        | 14 -> emitUn UnOp.Tan
        | 15 -> emitUn UnOp.Acos
        | 16 -> emitUn UnOp.Asin
        | 17 -> emitUn UnOp.Atan
        | 21 -> emitUn UnOp.Exp2
        | 22 -> emitUn UnOp.Fract
        | 23 -> emitUn UnOp.Log2
        | 24 -> emitUn UnOp.Sqrt
        | 25 -> emitUn UnOp.Rsqrt
        | 26 -> emitUn UnOp.Round
        | 27 -> emitUn UnOp.Floor
        | 28 -> emitUn UnOp.Ceil
        | 29 -> emitUn UnOp.Trunc
        | 30 | 31 | 32 | 33 | 34 -> // Bfrev, Countbits, FirstbitLo/Hi/SHi
            let v = emitConstI32 dst 0
            storeResult dst ins.ResultValId (DIrScalar(v, resTy))
        // --- Binary Math ---
        | 35 -> emitBin BinOp.Max (Some (Scalar F32))
        | 36 -> emitBin BinOp.Min (Some (Scalar F32))
        | 37 -> emitBin BinOp.Max (Some (Scalar I32))
        | 38 -> emitBin BinOp.Min (Some (Scalar I32))
        | 39 -> emitBin BinOp.Max (Some (Scalar U32))
        | 40 -> emitBin BinOp.Min (Some (Scalar U32))
        // --- Tertiary Math (FMad / Fma / IMad / UMad) ---
        | 46 | 47 | 48 | 49 ->
            let wt = if opCode = 46 || opCode = 47 then Scalar F32 elif opCode = 48 then Scalar I32 else Scalar U32
            let a, at = evalScalar dst args.[1]
            let b, bt = evalScalar dst args.[2]
            let c, ct = evalScalar dst args.[3]
            let p = emitTo dst (fun id -> Instr.Bin(id, wt, BinOp.Mul, coerceScalar dst a at wt, coerceScalar dst b bt wt))
            let s = emitTo dst (fun id -> Instr.Bin(id, wt, BinOp.Add, p, coerceScalar dst c ct wt))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst s wt resTy, resTy))
        // --- Dot2 / Dot3 / Dot4 ---
        | 54 | 55 | 56 ->
            let n = if opCode = 54 then 2 elif opCode = 55 then 3 else 4
            let aComps = [ for i in 0 .. n - 1 -> coerceScalar dst (fst (evalScalar dst args.[1 + i])) (snd (evalScalar dst args.[1 + i])) (Scalar F32) ]
            let bComps = [ for i in 0 .. n - 1 -> coerceScalar dst (fst (evalScalar dst args.[1 + n + i])) (snd (evalScalar dst args.[1 + n + i])) (Scalar F32) ]
            let va = emitTo dst (fun id -> Instr.Compose(id, Vec(F32, n), aComps))
            let vb = emitTo dst (fun id -> Instr.Compose(id, Vec(F32, n), bComps))
            let d = emitTo dst (fun id -> Instr.Bin(id, Scalar F32, BinOp.Dot, va, vb))
            storeResult dst ins.ResultValId (DIrScalar(d, Scalar F32))
        | 163 | 164 -> // dot4AddI8Packed / dot4AddU8Packed(op, acc, a, b)
            let acc, at = evalScalar dst args.[1]
            let pa, pat = evalScalar dst args.[2]
            let pb, pbt = evalScalar dst args.[3]
            let ua = emitTo dst (fun id -> Instr.Un(id, Vec(F32, 4), UnOp.UnpackInt8x4, coerceScalar dst pa pat (Scalar U32)))
            let ub = emitTo dst (fun id -> Instr.Un(id, Vec(F32, 4), UnOp.UnpackInt8x4, coerceScalar dst pb pbt (Scalar U32)))
            let df = emitTo dst (fun id -> Instr.Bin(id, Scalar F32, BinOp.Dot, ua, ub))
            let di = emitTo dst (fun id -> Instr.Un(id, Scalar I32, UnOp.FToI, df))
            let sum = emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, coerceScalar dst acc at (Scalar I32), di))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst sum (Scalar I32) resTy, resTy))
        // --- Sync & Atomics ---
        | 80 -> // barrier(op, mode)
            dst.Add(Instr.Barrier)
        | 78 -> // atomicBinOp(op, handle, atomicOp, coord0, coord1, coord2, value)
            let h = evalHandle dst args.[1] DxilResourceClass.ResUav
            let aopRaw = if args.Length > 2 then match tryConstInt args.[2] with Some x -> x | None -> 0 else 0
            let aop =
                match aopRaw with
                | 0 -> AAdd | 1 -> AAnd | 2 -> AOr | 3 -> AXor
                | 4 | 6 -> AMin | 5 | 7 -> AMax | _ -> AXchg
            let c0, c0t = evalScalar dst args.[3]
            let off =
                if h.Shape = DxilResourceShape.ShapeRawBuf then coerceScalar dst c0 c0t (Scalar I32)
                else
                    let c4 = emitConstI32 dst 4
                    emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, coerceScalar dst c0 c0t (Scalar I32), c4))
            let x, xt = evalScalar dst args.[6]
            let old = emitTo dst (fun id -> Instr.AtomicBuffer(id, xt, aop, h.Binding, off, x))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst old xt resTy, resTy))
        | 79 -> // atomicCompareExchange(op, handle, coord0, coord1, coord2, cmpVal, newVal)
            let h = evalHandle dst args.[1] DxilResourceClass.ResUav
            let c0, c0t = evalScalar dst args.[2]
            let off = coerceScalar dst c0 c0t (Scalar I32)
            let nv, nvt = evalScalar dst args.[6]
            let old = emitTo dst (fun id -> Instr.AtomicBuffer(id, nvt, AXchg, h.Binding, off, nv))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst old nvt resTy, resTy))
        // --- Wave / Subgroup Operations ---
        | 112 -> // waveGetLaneIndex
            let v = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, Builtin.SubgroupLocalInvocationId))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v (Scalar U32) resTy, resTy))
        | 113 -> // waveGetLaneCount
            let v = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, Builtin.SubgroupSize))
            storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v (Scalar U32) resTy, resTy))
        | 116 -> // waveActiveBallot(op, cond) -> struct { u32, u32, u32, u32 }
            let c, ct = evalScalar dst args.[1]
            let cb = coerceScalar dst c ct (Scalar Bool)
            let lane = emitTo dst (fun id -> Instr.LoadBuiltin(id, Scalar U32, Builtin.SubgroupLocalInvocationId))
            let bit = emitTo dst (fun id -> Instr.Bin(id, Scalar U32, BinOp.Shl, emitConstU32 dst 1u, lane))
            let masked = emitTo dst (fun id -> Instr.Select(id, Scalar U32, cb, bit, emitConstU32 dst 0u))
            let sum = emitTo dst (fun id -> Instr.SubgroupAdd(id, Scalar U32, masked))
            let z = emitConstU32 dst 0u
            storeResult dst ins.ResultValId (DIrStruct [| DIrScalar(sum, Scalar U32); DIrScalar(z, Scalar U32); DIrScalar(z, Scalar U32); DIrScalar(z, Scalar U32) |])
        | 117 -> // waveReadLaneAt(op, val, lane)
            let x, xt = evalScalar dst args.[1]
            let l, lt = evalScalar dst args.[2]
            let v = emitTo dst (fun id -> Instr.SubgroupShuffle(id, xt, ShuffleMode.Idx, x, coerceScalar dst l lt (Scalar U32)))
            storeResult dst ins.ResultValId (DIrScalar(v, xt))
        | 118 -> // waveReadLaneFirst(op, val)
            let x, xt = evalScalar dst args.[1]
            let z = emitConstU32 dst 0u
            let v = emitTo dst (fun id -> Instr.SubgroupBroadcast(id, xt, x, z))
            storeResult dst ins.ResultValId (DIrScalar(v, xt))
        | 119 -> // waveActiveOp(op, val, opKind [0=Sum, 3=Max], sop)
            let x, xt = evalScalar dst args.[1]
            let opKind = if args.Length > 2 then match tryConstInt args.[2] with Some k -> k | None -> 0 else 0
            let v =
                if opKind = 3 then emitTo dst (fun id -> Instr.SubgroupMax(id, xt, x))
                else emitTo dst (fun id -> Instr.SubgroupAdd(id, xt, x))
            storeResult dst ins.ResultValId (DIrScalar(v, xt))
        | _ ->
            if ins.ResultValId >= 0 then
                storeResult dst ins.ResultValId (DIrScalar(emitZeroOf dst resTy, resTy))

    let lowerBlockBody (bb: int) (dst: ResizeArray<Instr>) =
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
                | IPhi _ -> ()
                | IAlloca(elemTy, _, _) ->
                    if not (analysis.PromotedAllocaIds.Contains ins.ResultValId) then
                        let it = llvmTyToIrTy elemTy
                        let slot = emitTo prologue (fun id -> Instr.AllocLocal(id, it))
                        valMap.[ins.ResultValId] <- DIrLocalPtr(slot, it)
                | ILoad(ptrVal, elemTy, _, false) when analysis.PromotedAllocaIds.Contains ptrVal ->
                    // Promoted by Rbt.Compiler.Core.Ssa.promoteAllocas!
                    match DenseMap.tryGet analysis.Mem2Reg.LoadReplacement iid with
                    | ValueSome rv when VRegId.isValid rv ->
                        storeResult dst ins.ResultValId (evalVal dst (VRegId.index rv))
                    | _ ->
                        let it = llvmTyToIrTy elemTy
                        storeResult dst ins.ResultValId (DIrScalar(emitZeroOf dst it, it))
                | IStore(ptrVal, _, _, false) when analysis.PromotedAllocaIds.Contains ptrVal -> ()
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
                                let idxI = coerceScalar dst idxId idxTy (Scalar I32)
                                if stride = 1 then addDyn idxI
                                else addDyn (emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, idxI, emitConstI32 dst stride)))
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
                                    let idxI = coerceScalar dst idxId idxTy (Scalar I32)
                                    if stride = 1 then addDyn idxI
                                    else addDyn (emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Mul, idxI, emitConstI32 dst stride)))
                                curTy <- e
                            | _ -> ()
                    match evalVal dst basePtr with
                    | DIrSharedPtr(c0, d0) ->
                        let dSum =
                            match d0, dynOff with
                            | None, d | d, None -> d
                            | Some a, Some b -> Some (emitTo dst (fun id -> Instr.Bin(id, Scalar I32, BinOp.Add, a, b)))
                        storeResult dst ins.ResultValId (DIrSharedPtr(c0 + constOff, dSum))
                    | other -> storeResult dst ins.ResultValId other
                | ILoad(ptrVal, elemTy, _, _) ->
                    let irTy = llvmTyToIrTy elemTy
                    match evalVal dst ptrVal with
                    | DIrSharedPtr(coff, doff) ->
                        let off = lowerByteOffset dst coff doff
                        let v = emitTo dst (fun id -> Instr.LoadShared(id, irTy, off))
                        storeResult dst ins.ResultValId (DIrScalar(v, irTy))
                    | DIrLocalPtr(slot, st) ->
                        let v = emitTo dst (fun id -> Instr.LoadLocal(id, st, slot))
                        storeResult dst ins.ResultValId (DIrScalar(v, st))
                    | _ ->
                        storeResult dst ins.ResultValId (DIrScalar(emitZeroOf dst irTy, irTy))
                | IStore(ptrVal, valId, _, _) ->
                    let sv, st = evalScalar dst valId
                    match evalVal dst ptrVal with
                    | DIrSharedPtr(coff, doff) ->
                        let off = lowerByteOffset dst coff doff
                        dst.Add(Instr.StoreShared(off, sv))
                    | DIrLocalPtr(slot, slotTy) ->
                        dst.Add(Instr.StoreLocal(slot, coerceScalar dst sv st slotTy))
                    | _ -> ()
                | IBinOp(op, a, b, _) ->
                    let av, at = evalScalar dst a
                    let bv, bt = evalScalar dst b
                    let isUnsigned = (op = BinOpUDiv || op = BinOpURem || op = BinOpLShr)
                    let workTy = if isUnsigned && at = Scalar I32 then Scalar U32 else at
                    let ac = coerceScalar dst av at workTy
                    let bc = coerceScalar dst bv bt workTy
                    let bop =
                        match op with
                        | BinOpAdd -> BinOp.Add | BinOpSub -> BinOp.Sub | BinOpMul -> BinOp.Mul
                        | BinOpUDiv | BinOpSDiv -> BinOp.Div | BinOpURem | BinOpSRem -> BinOp.Rem
                        | BinOpShl -> BinOp.Shl | BinOpLShr -> BinOp.LShr | BinOpAShr -> BinOp.AShr
                        | BinOpAnd -> BinOp.And | BinOpOr -> BinOp.Or | BinOpXor -> BinOp.Xor
                        | _ -> BinOp.Add
                    let v = emitTo dst (fun id -> Instr.Bin(id, workTy, bop, ac, bc))
                    let outTy = llvmTyToIrTy ins.ResultTy
                    storeResult dst ins.ResultValId (DIrScalar(coerceScalar dst v workTy outTy, outTy))
                | IUnOp(0, a, _) ->
                    let av, at = evalScalar dst a
                    let v = emitTo dst (fun id -> Instr.Un(id, at, UnOp.Neg, av))
                    storeResult dst ins.ResultValId (DIrScalar(v, at))
                | ICast(op, src, dstTy) ->
                    let sv, st = evalScalar dst src
                    let dt = llvmTyToIrTy dstTy
                    let res =
                        match op with
                        | CastTrunc | CastZExt | CastSExt -> coerceScalar dst sv st dt
                        | CastFPTrunc | CastFPExt -> sv
                        | CastFPToSI -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.FToI, sv))
                        | CastFPToUI -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.FToU, sv))
                        | CastSIToFP -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.IToF, coerceScalar dst sv st (Scalar I32)))
                        | CastUIToFP -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.UToF, coerceScalar dst sv st (Scalar U32)))
                        | CastBitCast ->
                            match st, dt with
                            | Scalar F32, Scalar I32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastFToI, sv))
                            | Scalar F32, Scalar U32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastFToU, sv))
                            | Scalar I32, Scalar F32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastIToF, sv))
                            | Scalar U32, Scalar F32 -> emitTo dst (fun id -> Instr.Un(id, dt, UnOp.BitcastUToF, sv))
                            | _ -> coerceScalar dst sv st dt
                        | _ -> sv
                    storeResult dst ins.ResultValId (DIrScalar(res, dt))
                | ICmp(isFloat, pred, a, b) ->
                    let av, at = evalScalar dst a
                    let bv, bt = evalScalar dst b
                    let isUnsigned = not isFloat && (pred = ICmpUGT || pred = ICmpUGE || pred = ICmpULT || pred = ICmpULE)
                    let cmpTy = if isUnsigned && at = Scalar I32 then Scalar U32 else at
                    let ac = coerceScalar dst av at cmpTy
                    let bc = coerceScalar dst bv bt cmpTy
                    let v =
                        if isFloat then
                            match pred with
                            | FCmpFalse -> emitConstBool dst false
                            | FCmpTrue -> emitConstBool dst true
                            | FCmpOEQ | FCmpUEQ -> emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Eq, ac, bc))
                            | FCmpONE | FCmpUNE -> emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, ac, bc))
                            | FCmpOLT | FCmpULT -> emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Lt, ac, bc))
                            | FCmpOLE | FCmpULE -> emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Le, ac, bc))
                            | FCmpOGT | FCmpUGT -> emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Gt, ac, bc))
                            | FCmpOGE | FCmpUGE -> emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ge, ac, bc))
                            | _ -> emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Eq, ac, ac))
                        else
                            let bop =
                                match pred with
                                | ICmpEQ -> BinOp.Eq | ICmpNE -> BinOp.Ne
                                | ICmpULT | ICmpSLT -> BinOp.Lt | ICmpULE | ICmpSLE -> BinOp.Le
                                | ICmpUGT | ICmpSGT -> BinOp.Gt | ICmpUGE | ICmpSGE -> BinOp.Ge
                                | _ -> BinOp.Eq
                            emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, bop, ac, bc))
                    storeResult dst ins.ResultValId (DIrScalar(v, Scalar Bool))
                | ISelect(c, t, f) ->
                    let cv, ct = evalScalar dst c
                    let tv, tt = evalScalar dst t
                    let fv, ft = evalScalar dst f
                    let cb = coerceScalar dst cv ct (Scalar Bool)
                    let v = emitTo dst (fun id -> Instr.Select(id, tt, cb, tv, coerceScalar dst fv ft tt))
                    storeResult dst ins.ResultValId (DIrScalar(v, tt))
                | IExtractVal(agg, idxs) ->
                    let idx = if idxs.Length > 0 then idxs.[0] else 0
                    match evalVal dst agg with
                    | DIrStruct fs when idx >= 0 && idx < fs.Length ->
                        storeResult dst ins.ResultValId fs.[idx]
                    | DIrScalar(id, Vec(st, _)) ->
                        let v = emitTo dst (fun vid -> Instr.Extract(vid, Scalar st, id, idx))
                        storeResult dst ins.ResultValId (DIrScalar(v, Scalar st))
                    | _ ->
                        let it = llvmTyToIrTy ins.ResultTy
                        storeResult dst ins.ResultValId (DIrScalar(emitZeroOf dst it, it))
                | IAtomicRmw(binOp, ptrVal, valId) ->
                    let x, xt = evalScalar dst valId
                    let aop =
                        match binOp with
                        | RmwAdd -> AAdd | RmwMin | RmwUMin -> AMin | RmwMax | RmwUMax -> AMax
                        | RmwAnd -> AAnd | RmwOr -> AOr | RmwXor -> AXor | _ -> AXchg
                    match evalVal dst ptrVal with
                    | DIrSharedPtr(coff, doff) ->
                        let off = lowerByteOffset dst coff doff
                        let old = emitTo dst (fun id -> Instr.AtomicShared(id, xt, aop, off, x))
                        storeResult dst ins.ResultValId (DIrScalar(old, xt))
                    | _ -> ()
                | IFence -> dst.Add(Instr.Barrier)
                | ICall(callee, _, args) ->
                    let cname =
                        if callee >= 0 && callee < fn.Values.Length then
                            match fn.Values.[callee] with
                            | VFunc fi when fi >= 0 && fi < m.Functions.Length -> m.Functions.[fi].Name
                            | _ -> ""
                        else ""
                    if cname.StartsWith("dx.op.") then
                        lowerDxOp dst ins args
                    elif ins.ResultValId >= 0 then
                        let it = llvmTyToIrTy ins.ResultTy
                        storeResult dst ins.ResultValId (DIrScalar(emitZeroOf dst it, it))
                | _ -> ()

    let emitPhiCopiesForEdge (fromBB: int) (toBB: int) (dst: ResizeArray<Instr>) =
        if toBB >= 0 && toBB < fn.Blocks.Length then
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
        emitTo dst (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Eq, vi, emitConstI32 dst (int32 caseVal)))

    let emitReturn (_retOpt: int option) (dst: ResizeArray<Instr>) =
        // Flush all graphics output slots into StoreBuiltin / StoreOutput
        for s in meta.Outputs do
            let comps =
                [ for c in 0 .. s.Cols - 1 ->
                    match sigOutSlots.TryGetValue(struct (s.SigId, c)) with
                    | true, (slot, st) -> emitTo dst (fun id -> Instr.LoadLocal(id, Scalar st, slot))
                    | _ -> emitZeroOf dst (Scalar s.ComponentTy) ]
            let outVal =
                if comps.Length = 1 then comps.Head
                else emitTo dst (fun id -> Instr.Compose(id, Vec(s.ComponentTy, comps.Length), comps))
            match s.SystemValue with
            | 1 when meta.Stage = DxilVertex -> dst.Add(Instr.StoreBuiltin(Builtin.Position, outVal))
            | 65 when meta.Stage = DxilPixel -> dst.Add(Instr.StoreBuiltin(Builtin.FragDepth, outVal))
            | 0 | 64 -> dst.Add(Instr.StoreOutput(s.Register, outVal))
            | _ -> ()
        dst.Add(Instr.Return)

    let bodyBlock =
        structurizeCfg analysis lowerBlockBody emitPhiCopiesForEdge evalCondToIrBool evalSwitchCmp emitReturn

    let stage =
        match meta.Stage with
        | DxilVertex -> Stage.Vertex
        | DxilPixel -> Stage.Fragment
        | DxilCompute -> Stage.Compute meta.NumThreads

    let kernel : Kernel =
        { Name = meta.EntryName
          Stage = stage
          Inputs = List.ofSeq inputs
          Outputs = List.ofSeq outputs
          Uniforms = List.ofSeq uniforms
          Buffers = List.ofSeq buffers
          Textures = List.ofSeq textures
          Body = { Instrs = List.ofSeq prologue @ bodyBlock.Instrs }
          NextId = nextId
          SharedBytes = sharedBytes }

    match Validate.kernel kernel with
    | Ok () -> Ok kernel
    | Error e -> Error (sprintf "DXIL kernel '%s' validation failed: %s" kernel.Name e)

// =============================================================================
// 4. Public API
// =============================================================================

/// Decode a D3D12 DXIL (SM 6.x) DXBC container or raw DXIL LLVM 3.7 bitcode
/// directly into a validated Gpu.Ir.Kernel.
let decode (bytes: byte[]) : Result<Kernel, string> =
    match parseDxbcContainer bytes with
    | Error e -> Error e
    | Ok cinfo ->
        match parseBitcodeSlice bytes cinfo.BitcodeOffset cinfo.BitcodeSize with
        | Error e -> Error e
        | Ok m ->
            match parseDxilMeta cinfo m with
            | Error e -> Error e
            | Ok meta -> lowerDxil meta m

/// Inspect the DXIL container header (shader stage, SM 6.x version, signatures).
let inspectContainer (bytes: byte[]) : Result<DxilContainerInfo, string> =
    parseDxbcContainer bytes
