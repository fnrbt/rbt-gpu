module Gpu.AirWriter

// =============================================================================
// Freestanding Pure-F# LLVM Bitcode (BC\xC0\xDE) + Apple Metal AIR `.metallib`
// (`MTLB`) Backend Emitter
// =============================================================================
// Lowers `Gpu.Ir.Kernel` (after `Gpu.SimtOpt.optimizeIr`) into valid LLVM
// bitcode modules with Apple Metal AIR metadata (`!air.vertex`, `!air.fragment`,
// `!air.kernel`), wrapped in Darwin `0x0B17C0DE` headers and packaged into
// standard Apple `MTLB` `.metallib` containers.
//
// 100% pure F#, freestanding (#if RBT clean — zero C++, zero LLVM dependency,
// compiles into Rbt.Gpu.rbo with 0 app/libc undefs). Round-trips cleanly
// through `Gpu.AirReader.parseMetallib` / `parseBitcode`!

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.SimtOpt

// =============================================================================
// 1. LLVM Bitstream Constants (Matching LLVM Bitcode Format & LlvmBitcode.fs)
// =============================================================================

[<Literal>]
let private ModuleBlockId = 8
[<Literal>]
let private ConstantsBlockId = 11
[<Literal>]
let private FunctionBlockId = 12
[<Literal>]
let private ValueSymtabBlockId = 14
[<Literal>]
let private MetadataBlockId = 15
[<Literal>]
let private TypeBlockNewId = 17

// Binary opcodes (FUNC_CODE_INST_BINOP = 2)
[<Literal>]
let private BinOpAdd  = 0
[<Literal>]
let private BinOpSub  = 1
[<Literal>]
let private BinOpMul  = 2
[<Literal>]
let private BinOpUDiv = 3
[<Literal>]
let private BinOpSDiv = 4
[<Literal>]
let private BinOpURem = 5
[<Literal>]
let private BinOpSRem = 6
[<Literal>]
let private BinOpShl  = 7
[<Literal>]
let private BinOpLShr = 8
[<Literal>]
let private BinOpAShr = 9
[<Literal>]
let private BinOpAnd  = 10
[<Literal>]
let private BinOpOr   = 11
[<Literal>]
let private BinOpXor  = 12

// Cast opcodes (FUNC_CODE_INST_CAST = 3)
[<Literal>]
let private CastTrunc   = 0
[<Literal>]
let private CastZExt    = 1
[<Literal>]
let private CastSExt    = 2
[<Literal>]
let private CastFPToUI  = 3
[<Literal>]
let private CastFPToSI  = 4
[<Literal>]
let private CastUIToFP  = 5
[<Literal>]
let private CastSIToFP  = 6
[<Literal>]
let private CastBitCast = 11

// ICmp predicates
[<Literal>]
let private ICmpEQ  = 32
[<Literal>]
let private ICmpNE  = 33
[<Literal>]
let private ICmpUGT = 34
[<Literal>]
let private ICmpUGE = 35
[<Literal>]
let private ICmpULT = 36
[<Literal>]
let private ICmpULE = 37
[<Literal>]
let private ICmpSGT = 38
[<Literal>]
let private ICmpSGE = 39
[<Literal>]
let private ICmpSLT = 40
[<Literal>]
let private ICmpSLE = 41

// FCmp predicates
[<Literal>]
let private FCmpOEQ = 1
[<Literal>]
let private FCmpOGT = 2
[<Literal>]
let private FCmpOGE = 3
[<Literal>]
let private FCmpOLT = 4
[<Literal>]
let private FCmpOLE = 5
[<Literal>]
let private FCmpONE = 6

// AtomicRMW opcodes
[<Literal>]
let private RmwXchg = 0
[<Literal>]
let private RmwAdd  = 1
[<Literal>]
let private RmwAnd  = 3
[<Literal>]
let private RmwOr   = 5
[<Literal>]
let private RmwXor  = 6
[<Literal>]
let private RmwMax  = 7
[<Literal>]
let private RmwMin  = 8
[<Literal>]
let private RmwUMax = 9
[<Literal>]
let private RmwUMin = 10

[<Literal>]
let MAGIC_APPLE_METALLIB = 0x424C544Du // "MTLB"
[<Literal>]
let MAGIC_LLVM_WRAPPER   = 0x0B17C0DEu // Darwin bitcode wrapper

// =============================================================================
// 2. Low-Level LSB-First LLVM Bitstream Writer
// =============================================================================

let private encodeSignRotated (v: int64) : uint64 =
    if v >= 0L then uint64 v <<< 1
    elif v = Int64.MinValue then 1UL
    else (uint64 (-v) <<< 1) ||| 1UL

let private asciiToOps (s: string) : uint64[] =
    Array.init s.Length (fun i -> uint64 (int s.[i] &&& 0xFF))

type private BitstreamWriter() =
    let bytes = ResizeArray<byte>()
    let mutable curByte = 0uy
    let mutable bitInByte = 0
    let mutable abbrevWidth = 2
    let blockStack = Stack<int * int>() // (prevAbbrevWidth, sizeWordByteOffset)

    do
        // LLVM bitcode magic: 'B' 'C' 0xC0 0xDE
        bytes.Add 0x42uy
        bytes.Add 0x43uy
        bytes.Add 0xC0uy
        bytes.Add 0xDEuy

    member _.WriteBits(value: uint64, width: int) =
        let mutable v = value
        let mutable rem = width
        while rem > 0 do
            let avail = 8 - bitInByte
            let take = if rem < avail then rem else avail
            let mask = (1UL <<< take) - 1UL
            curByte <- curByte ||| byte ((v &&& mask) <<< bitInByte)
            v <- v >>> take
            bitInByte <- bitInByte + take
            rem <- rem - take
            if bitInByte = 8 then
                bytes.Add curByte
                curByte <- 0uy
                bitInByte <- 0

    member this.WriteVbr(value: uint64, width: int) =
        let chunkBits = width - 1
        let mask = (1UL <<< chunkBits) - 1UL
        let contBit = 1UL <<< chunkBits
        let mutable v = value
        let mutable keepGoing = true
        while keepGoing do
            let piece = v &&& mask
            v <- v >>> chunkBits
            if v = 0UL then
                this.WriteBits(piece, width)
                keepGoing <- false
            else
                this.WriteBits(piece ||| contBit, width)

    member this.Align32() =
        if bitInByte <> 0 then
            bytes.Add curByte
            curByte <- 0uy
            bitInByte <- 0
        // Relative to after the 4-byte magic (which is already 4-byte aligned)
        while (bytes.Count &&& 3) <> 0 do
            bytes.Add 0uy

    member this.EnterSubblock(blockId: int, subAbbrevWidth: int) =
        this.WriteBits(1UL, abbrevWidth) // ENTER_SUBBLOCK
        this.WriteVbr(uint64 blockId, 8)
        this.WriteVbr(uint64 subAbbrevWidth, 4)
        this.Align32()
        let patchOff = bytes.Count
        // Reserve 32-bit subblock word count
        bytes.Add 0uy; bytes.Add 0uy; bytes.Add 0uy; bytes.Add 0uy
        blockStack.Push(abbrevWidth, patchOff)
        abbrevWidth <- subAbbrevWidth

    member this.EndSubblock() =
        this.WriteBits(0UL, abbrevWidth) // END_BLOCK
        this.Align32()
        let prevAw, patchOff = blockStack.Pop()
        let bodyBytes = bytes.Count - (patchOff + 4)
        let wordCount = uint32 (bodyBytes / 4)
        bytes.[patchOff]     <- byte (wordCount &&& 0xFFu)
        bytes.[patchOff + 1] <- byte ((wordCount >>> 8) &&& 0xFFu)
        bytes.[patchOff + 2] <- byte ((wordCount >>> 16) &&& 0xFFu)
        bytes.[patchOff + 3] <- byte ((wordCount >>> 24) &&& 0xFFu)
        abbrevWidth <- prevAw

    member this.WriteRecord(code: int, ops: uint64[]) =
        this.WriteBits(3UL, abbrevWidth) // UNABBREV_RECORD
        this.WriteVbr(uint64 code, 6)
        this.WriteVbr(uint64 ops.Length, 6)
        for i = 0 to ops.Length - 1 do
            this.WriteVbr(ops.[i], 6)

    member this.ToArray() : byte[] =
        this.Align32()
        bytes.ToArray()

// =============================================================================
// 3. Internal LLVM IR Model for Clean Two-Pass Bitcode Serialization
// =============================================================================

type private WTy =
    | WVoid
    | WFloat
    | WInt of int
    | WVec of int * WTy
    | WArray of int * WTy
    | WPtr of WTy * int
    | WStruct of isPacked: bool * WTy[]
    | WOpaque of string
    | WFunc of WTy * WTy[]

let rec private wTyKey (t: WTy) : string =
    match t with
    | WVoid -> "v"
    | WFloat -> "f"
    | WInt b -> "i" + string b
    | WVec (n, e) -> "V" + string n + "_" + wTyKey e
    | WArray (n, e) -> "A" + string n + "_" + wTyKey e
    | WPtr (e, asp) -> "P" + string asp + "_" + wTyKey e
    | WStruct (packed, fs) ->
        let mutable s = if packed then "SP(" else "S("
        for i = 0 to fs.Length - 1 do
            if i > 0 then s <- s + ","
            s <- s + wTyKey fs.[i]
        s + ")"
    | WOpaque nm -> "O(" + nm + ")"
    | WFunc (r, ps) ->
        let mutable s = "F(" + wTyKey r + ":"
        for i = 0 to ps.Length - 1 do
            if i > 0 then s <- s + ","
            s <- s + wTyKey ps.[i]
        s + ")"

let private wTyByteSize (t: WTy) : int * int =
    match t with
    | WFloat -> 4, 4
    | WInt b when b <= 8 -> 1, 1
    | WInt b when b <= 16 -> 2, 2
    | WInt b when b <= 32 -> 4, 4
    | WInt _ -> 8, 8
    | WVec (2, _) -> 8, 8
    | WVec (3, _) -> 16, 16
    | WVec (4, _) -> 16, 16
    | WVec (n, _) -> n * 4, 4
    | _ -> 4, 4

let private wTyAlignCode (t: WTy) : int =
    let _, a = wTyByteSize t
    match a with
    | 1 -> 1 | 2 -> 2 | 4 -> 3 | 8 -> 4 | 16 -> 5 | _ -> 3

let private irTyAirName (ty: Ty) : string =
    match ty with
    | Scalar F32 -> "float"
    | Scalar I32 -> "int"
    | Scalar U32 -> "uint"
    | Scalar Bool -> "bool"
    | Vec (F32, n) -> "float" + string n
    | Vec (I32, n) -> "int" + string n
    | Vec (U32, n) -> "uint" + string n
    | Vec (Bool, n) -> "bool" + string n
    | Ptr _ -> "uint"

let private irTyMtlDataType (ty: Ty) : byte =
    match ty with
    | Scalar F32 -> 3uy
    | Vec (F32, 2) -> 4uy
    | Vec (F32, 3) -> 5uy
    | Vec (F32, 4) -> 6uy
    | Scalar I32 -> 29uy
    | Vec (I32, 2) -> 30uy
    | Vec (I32, 3) -> 31uy
    | Vec (I32, 4) -> 32uy
    | Scalar U32 -> 33uy
    | Vec (U32, 2) -> 34uy
    | Vec (U32, 3) -> 35uy
    | Vec (U32, 4) -> 36uy
    | Scalar Bool -> 53uy
    | _ -> 3uy

let private irScalarToWTy (s: ScalarTy) : WTy =
    match s with
    | F32 -> WFloat
    | I32 | U32 -> WInt 32
    | Bool -> WInt 1

let rec private irTyToWTy (ty: Ty) : WTy =
    match ty with
    | Scalar s -> irScalarToWTy s
    | Vec (s, n) -> WVec(n, irScalarToWTy s)
    | Ptr inner -> WPtr(irTyToWTy inner, 0)

let private irTyScalar (ty: Ty) : ScalarTy =
    match ty with
    | Scalar s -> s
    | Vec (s, _) -> s
    | Ptr (Scalar s) -> s
    | _ -> I32

type private WConst =
    | WCZero of WTy
    | WCInt of bits: int * value: int64
    | WCFloat of bits: uint32
    | WCAggregate of WTy * int[]

type private WInstr =
    | WBinOp of resId: int * op: int * lhs: int * rhs: int
    | WUnOp of resId: int * op: int * src: int
    | WCast of resId: int * op: int * src: int * dstTy: int
    | WCmp of resId: int * pred: int * lhs: int * rhs: int
    | WSelect of resId: int * cond: int * tVal: int * fVal: int
    | WExtractElt of resId: int * vec: int * idxVal: int
    | WInsertElt of resId: int * vec: int * elt: int * idxVal: int
    | WExtractVal of resId: int * agg: int * idx: int
    | WInsertVal of resId: int * agg: int * elt: int * idx: int
    | WAlloca of resId: int * elemTyIdx: int * sizeTyIdx: int * sizeValId: int
    | WLoad of resId: int * ptrVal: int * resTyIdx: int * align: int
    | WStore of ptrVal: int * valId: int * align: int
    | WGep of resId: int * srcElemTyIdx: int * basePtr: int * idxVal: int
    | WGep2 of resId: int * srcElemTyIdx: int * basePtr: int * idx0: int * idx1: int
    | WAtomicRmw of resId: int * binOp: int * ptrVal: int * valId: int
    | WFence
    | WCall of resId: int * fnTyIdx: int * calleeValId: int * args: int[]
    | WRet of valOpt: int option
    | WBr of targetBB: int
    | WCondBr of condVal: int * trueBB: int * falseBB: int

type private WMd =
    | WMdString of string
    | WMdValue of tyIdx: int * valId: int
    | WMdNode of int[] // 0-based indices into metadata table (-1 = null)

type private WFuncProto =
    { Name: string
      RetTy: WTy
      ParamTys: WTy[]
      mutable FuncTyIdx: int
      mutable ValId: int }

type private WOutSlot =
    | OutPosition of allocaId: int * ty: WTy
    | OutDepth of allocaId: int * ty: WTy
    | OutAttr of loc: int * name: string * allocaId: int * ty: WTy * airTypeName: string

type private WParamMeta =
    | PMVertexIn of loc: int * name: string * airTypeName: string
    | PMFragIn of loc: int * name: string * airTypeName: string
    | PMBuiltin of airTag: string * airTypeName: string * argName: string
    | PMBuffer of loc: int * addrSpace: int * name: string * elemSize: int * elemAlign: int * airTypeName: string
    | PMTexture of loc: int * name: string
    | PMSampler of loc: int * name: string

// =============================================================================
// 4. Kernel Scanning Helpers (Builtins, Textures/Samplers, Return Outputs)
// =============================================================================

let private scanKernelUsage (k: Kernel) =
    let usedBuiltins = HashSet<Builtin>()
    let usedSamplers = HashSet<int>()
    let mutable writesPosition = false
    let mutable writesDepth = false
    let rec walk (b: Block) =
        let mutable cur = b.Instrs
        while not (List.isEmpty cur) do
            match List.head cur with
            | Instr.LoadBuiltin(_, _, btn) -> usedBuiltins.Add btn |> ignore
            | Instr.StoreBuiltin(Builtin.Position, _) -> writesPosition <- true
            | Instr.StoreBuiltin(Builtin.FragDepth, _) -> writesDepth <- true
            | Instr.SampleTexture(_, _, _, _)
            | Instr.SampleTextureLod(_, _, _, _, _) -> usedSamplers.Add 0 |> ignore
            | Instr.SampleTextureWithSampler(_, _, _, sb, _)
            | Instr.SampleTextureLodWithSampler(_, _, _, sb, _, _)
            | Instr.SampleCubeWithSampler(_, _, _, sb, _) -> usedSamplers.Add sb |> ignore
            | Instr.If(_, t, e) -> walk t; walk e
            | Instr.Loop body -> walk body
            | _ -> ()
            cur <- List.tail cur
    walk k.Body
    usedBuiltins, usedSamplers, writesPosition, writesDepth

let private sortInputsByIndex (xs: InputDecl list) : InputDecl[] =
    let ra = ResizeArray<InputDecl>()
    let mutable cur = xs
    while not (List.isEmpty cur) do ra.Add(List.head cur); cur <- List.tail cur
    let arr = ra.ToArray()
    for i = 1 to arr.Length - 1 do
        let key = arr.[i]
        let mutable j = i - 1
        while j >= 0 && arr.[j].Index > key.Index do
            arr.[j + 1] <- arr.[j]
            j <- j - 1
        arr.[j + 1] <- key
    arr

let private sortOutputsByIndex (xs: OutputDecl list) : OutputDecl[] =
    let ra = ResizeArray<OutputDecl>()
    let mutable cur = xs
    while not (List.isEmpty cur) do ra.Add(List.head cur); cur <- List.tail cur
    let arr = ra.ToArray()
    for i = 1 to arr.Length - 1 do
        let key = arr.[i]
        let mutable j = i - 1
        while j >= 0 && arr.[j].Index > key.Index do
            arr.[j + 1] <- arr.[j]
            j <- j - 1
        arr.[j + 1] <- key
    arr

let private listToArr (xs: 'T list) : 'T[] =
    let ra = ResizeArray<'T>()
    let mutable cur = xs
    while not (List.isEmpty cur) do ra.Add(List.head cur); cur <- List.tail cur
    ra.ToArray()

// =============================================================================
// 5. Core Gpu.Ir.Kernel -> LLVM Bitcode (BC\xC0\xDE) Compiler
// =============================================================================

let private emitKernelBitcodeCore (kernel: Kernel) : Result<byte[], string> =
    // Type table with recursive deduplication
    let types = ResizeArray<WTy>()
    let typeMap = Dictionary<string, int>()
    let rec internTy (t: WTy) : int =
        let key = wTyKey t
        match typeMap.TryGetValue key with
        | true, idx -> idx
        | _ ->
            // Intern children first so every type index only refers to earlier indices
            match t with
            | WVec (_, e) | WArray (_, e) | WPtr (e, _) -> internTy e |> ignore
            | WStruct (_, fs) -> for f in fs do internTy f |> ignore
            | WFunc (r, ps) ->
                internTy r |> ignore
                for p in ps do internTy p |> ignore
            | _ -> ()
            let idx = types.Count
            types.Add t
            typeMap.[key] <- idx
            idx

    let voidTyIdx = internTy WVoid
    let f32TyIdx  = internTy WFloat
    let i1TyIdx   = internTy (WInt 1)
    let i8TyIdx   = internTy (WInt 8)
    let i32TyIdx  = internTy (WInt 32)
    let vec3I32Ty = WVec(3, WInt 32)
    let vec4F32Ty = WVec(4, WFloat)
    let vec2I32Ty = WVec(2, WInt 32)
    let texOpaqueTy = WOpaque "struct._texture_2d_t"
    let smpOpaqueTy = WOpaque "struct._sampler_t"
    let texPtrTy = WPtr(texOpaqueTy, 1)
    let smpPtrTy = WPtr(smpOpaqueTy, 2)
    let texRetStructTy = WStruct(false, [| vec4F32Ty; WInt 8 |])
    let _ = internTy vec3I32Ty
    let _ = internTy vec4F32Ty
    let _ = internTy vec2I32Ty
    let _ = internTy texRetStructTy

    let usedBuiltins, usedSamplers, writesPosition, writesDepth = scanKernelUsage kernel
    let sortedInputs = sortInputsByIndex kernel.Inputs
    let sortedOutputs = sortOutputsByIndex kernel.Outputs
    let uniformsArr = listToArr kernel.Uniforms
    let buffersArr = listToArr kernel.Buffers
    let texturesArr = listToArr kernel.Textures

    // Determine output layout & entry return type
    let outKinds = ResizeArray<int * string * WTy * string>() // (-1=pos, -2=depth, >=0=attr loc)
    if kernel.Stage = Stage.Vertex && writesPosition then
        outKinds.Add(-1, "position", vec4F32Ty, "float4")
    for o in sortedOutputs do
        outKinds.Add(o.Index, o.Name, irTyToWTy o.Ty, irTyAirName o.Ty)
    if kernel.Stage = Stage.Fragment && writesDepth then
        outKinds.Add(-2, "depth", WFloat, "float")

    let entryRetTy =
        if outKinds.Count = 0 then WVoid
        elif outKinds.Count = 1 then
            let _, _, t, _ = outKinds.[0]
            t
        else
            WStruct(kernel.Stage = Stage.Vertex, Array.init outKinds.Count (fun i -> let _, _, t, _ = outKinds.[i] in t))
    let _ = internTy entryRetTy

    // Build entry function parameters & AIR parameter metadata
    let paramTys = ResizeArray<WTy>()
    let paramMetas = ResizeArray<WParamMeta>()
    let inputParamIdx = Dictionary<int, int>()
    let uniformParamIdx = Dictionary<int, int>()
    let bufferParamIdx = Dictionary<int, int>()
    let textureParamIdx = Dictionary<int, int>()
    let samplerParamIdx = Dictionary<int, int>()

    let mutable globalIdParam = -1
    let mutable groupIdParam = -1
    let mutable localIdParam = -1
    let mutable numGroupsParam = -1
    let mutable vertexIdParam = -1
    let mutable instanceIdParam = -1
    let mutable fragCoordParam = -1
    let mutable frontFacingParam = -1
    let mutable sgLocalIdParam = -1
    let mutable sgSizeParam = -1
    let mutable sgIdParam = -1

    let addParam (ty: WTy) (meta: WParamMeta) : int =
        let idx = paramTys.Count
        internTy ty |> ignore
        paramTys.Add ty
        paramMetas.Add meta
        idx

    // 1. Stage inputs
    for inp in sortedInputs do
        let an = irTyAirName inp.Ty
        let meta =
            match kernel.Stage with
            | Stage.Vertex -> PMVertexIn(inp.Index, inp.Name, an)
            | _ -> PMFragIn(inp.Index, inp.Name, an)
        inputParamIdx.[inp.Index] <- addParam (irTyToWTy inp.Ty) meta

    // 2. Builtin inputs
    let hasAny (bs: Builtin[]) =
        let mutable f = false
        for b in bs do if usedBuiltins.Contains b then f <- true
        f
    if hasAny [| Builtin.GlobalInvocationIdX; Builtin.GlobalInvocationIdY; Builtin.GlobalInvocationIdZ |] then
        globalIdParam <- addParam vec3I32Ty (PMBuiltin("air.thread_position_in_grid", "uint3", "gid"))
    if hasAny [| Builtin.WorkgroupIdX; Builtin.WorkgroupIdY; Builtin.WorkgroupIdZ |] then
        groupIdParam <- addParam vec3I32Ty (PMBuiltin("air.threadgroup_position_in_grid", "uint3", "tgid"))
    if hasAny [| Builtin.WorkitemIdX; Builtin.WorkitemIdY; Builtin.WorkitemIdZ |] then
        localIdParam <- addParam vec3I32Ty (PMBuiltin("air.thread_position_in_threadgroup", "uint3", "tid"))
    if hasAny [| Builtin.NumWorkgroupsX; Builtin.NumWorkgroupsY; Builtin.NumWorkgroupsZ |] then
        numGroupsParam <- addParam vec3I32Ty (PMBuiltin("air.threadgroups_per_grid", "uint3", "ntg"))
    if usedBuiltins.Contains Builtin.VertexIndex then
        vertexIdParam <- addParam (WInt 32) (PMBuiltin("air.vertex_id", "uint", "vid"))
    if usedBuiltins.Contains Builtin.InstanceIndex then
        instanceIdParam <- addParam (WInt 32) (PMBuiltin("air.instance_id", "uint", "iid"))
    if usedBuiltins.Contains Builtin.FragCoord then
        fragCoordParam <- addParam vec4F32Ty (PMBuiltin("air.position", "float4", "position"))
    if usedBuiltins.Contains Builtin.FrontFacing then
        frontFacingParam <- addParam (WInt 1) (PMBuiltin("air.front_facing", "bool", "front_facing"))
    if usedBuiltins.Contains Builtin.SubgroupLocalInvocationId then
        sgLocalIdParam <- addParam (WInt 32) (PMBuiltin("air.thread_index_in_simdgroup", "uint", "sglid"))
    if usedBuiltins.Contains Builtin.SubgroupSize then
        sgSizeParam <- addParam (WInt 32) (PMBuiltin("air.threads_per_simdgroup", "uint", "sgsize"))
    if usedBuiltins.Contains Builtin.SubgroupId then
        sgIdParam <- addParam (WInt 32) (PMBuiltin("air.simdgroup_index_in_threadgroup", "uint", "sgid"))

    let mapAirBufSlot (b: int) : int =
        if b >= 152 && b < 166 then 16 + (b - 152)
        elif b >= 30 then b % 30
        else b

    let mapAirSamplerSlot (s: int) : int =
        if s >= 136 && s < 152 then s - 136
        elif s >= 64 then (s - 64) &&& 15
        else s &&& 15

    // 3. Uniform buffers (addrspace 2 — typed i8 addrspace(2)* for byte-offset GEP + bitcast soundness)
    for u in uniformsArr do
        let wt = irTyToWTy u.Ty
        let sz, al = wTyByteSize wt
        let pty = WPtr(WInt 8, 2)
        uniformParamIdx.[u.Binding] <- addParam pty (PMBuffer(mapAirBufSlot u.Binding, 2, u.Name, sz, al, irTyAirName u.Ty))

    // 4. Storage buffers (addrspace 1 — typed i8 addrspace(1)* for byte-offset GEP + bitcast soundness)
    for b in buffersArr do
        let wt = irTyToWTy b.ElementTy
        let sz, al = wTyByteSize wt
        let pty = WPtr(WInt 8, 1)
        bufferParamIdx.[b.Binding] <- addParam pty (PMBuffer(mapAirBufSlot b.Binding, 1, b.Name, sz, al, irTyAirName b.ElementTy))

    // 5. Textures & Samplers
    for t in texturesArr do
        let airLoc = if t.Binding >= 32 then t.Binding - 32 else t.Binding
        textureParamIdx.[t.Binding] <- addParam texPtrTy (PMTexture(airLoc, t.Name))
    for sb in usedSamplers do
        let airLoc = mapAirSamplerSlot sb
        samplerParamIdx.[sb] <- addParam smpPtrTy (PMSampler(airLoc, "smp" + string airLoc))

    // Intrinsic prototype table (populated on demand during lowering; assigned module value IDs before emitting)
    let intrinsicProtos = ResizeArray<WFuncProto>()
    let intrinsicMap = Dictionary<string, int>() // name -> index in intrinsicProtos

    let getIntrinsic (name: string) (retTy: WTy) (argTys: WTy[]) : int =
        match intrinsicMap.TryGetValue name with
        | true, idx -> idx
        | _ ->
            let idx = intrinsicProtos.Count
            let fnTyIdx = internTy (WFunc(retTy, argTys))
            intrinsicProtos.Add { Name = name; RetTy = retTy; ParamTys = argTys; FuncTyIdx = fnTyIdx; ValId = -1 }
            intrinsicMap.[name] <- idx
            idx

    let entryFnTy = WFunc(entryRetTy, paramTys.ToArray())
    let entryFnTyIdx = internTy entryFnTy

    // Shared memory global (if kernel.SharedBytes > 0)
    let hasSharedGlobal = kernel.SharedBytes > 0
    let sharedGlobalArrTy = if hasSharedGlobal then WArray(kernel.SharedBytes, WInt 8) else WVoid
    let sharedGlobalTyIdx = if hasSharedGlobal then internTy sharedGlobalArrTy else -1

    // Module-level constants table (emitted in MODULE_BLOCK -> CONSTANTS_BLOCK)
    // We also put function constants here so every constant has a fixed, stable value ID!
    // Wait: in MODULE_BLOCK, module values come in order:
    //   [globals...] [functions (entry + intrinsics)...] [module constants...]
    // And in FUNCTION_BLOCK, values continue from modValues.Count:
    //   [params...] [function constants...] [instructions...]
    // Putting function constants inside FUNCTION_BLOCK's CONSTANTS_BLOCK keeps intrinsic
    // prototypes clean and lets us add intrinsics dynamically during lowering!

    // Lower kernel instructions into Basic Blocks first using placeholder symbolic IDs:
    //   -200000 - i => intrinsic prototype i (resolved to module value ID)
    //   -100000     => shared global (resolved to module value ID 0)
    //   -10000 - i  => entry parameter i (resolved to modValues.Count + i)
    //   -1000 - i   => function constant i (resolved to modValues.Count + paramCount + i)
    //   >= 0        => instruction result index i (resolved to modValues.Count + paramCount + fnConstCount + i)

    let fnConsts = ResizeArray<WTy * WConst>()
    let fnConstMap = Dictionary<string, int>()
    let internFnConst (ty: WTy) (c: WConst) (key: string) : int =
        match fnConstMap.TryGetValue key with
        | true, idx -> -1000 - idx
        | _ ->
            internTy ty |> ignore
            let idx = fnConsts.Count
            fnConsts.Add(ty, c)
            fnConstMap.[key] <- idx
            -1000 - idx

    let constI1 (b: bool) =
        internFnConst (WInt 1) (WCInt(1, if b then 1L else 0L)) (if b then "i1_1" else "i1_0")
    let constI32 (v: int32) =
        internFnConst (WInt 32) (WCInt(32, int64 v)) ("i32_" + string v)
    let constF32 (v: float32) =
        let bits = singleToUInt32Bits v
        internFnConst WFloat (WCFloat bits) ("f32_" + string bits)
    let constZero (ty: WTy) =
        internFnConst ty (WCZero ty) ("zero_" + wTyKey ty)

    let sharedGlobalSym = -100000
    let paramSym (pi: int) = -10000 - pi
    let intrinsicSym (ii: int) = -200000 - ii

    let blocks = ResizeArray<ResizeArray<WInstr>>()
    let newBlock () : int =
        let id = blocks.Count
        blocks.Add(ResizeArray<WInstr>())
        id

    let mutable curBB = newBlock ()
    let mutable nextInstrRes = 0
    let allocRes () =
        let id = nextInstrRes
        nextInstrRes <- nextInstrRes + 1
        id

    let emit (ins: WInstr) = blocks.[curBB].Add ins

    let isTerminated (bb: int) =
        let b = blocks.[bb]
        if b.Count = 0 then false
        else
            match b.[b.Count - 1] with
            | WRet _ | WBr _ | WCondBr _ -> true
            | _ -> false

    // Map Gpu.Ir ValueId -> (symId, Ty)
    let irValMap = Dictionary<ValueId, int * Ty>()
    let localSlotMap = Dictionary<ValueId, int * Ty>() // AllocLocal id -> (alloca symId, elemTy)

    // Allocate output allocas at entry block for graphics stages
    let outSlots = ResizeArray<WOutSlot>()
    let outAttrAlloca = Dictionary<int, int * WTy>()
    let mutable posAlloca : (int * WTy) option = Option.None
    let mutable depthAlloca : (int * WTy) option = Option.None
    let constOneI32 = constI32 1
    for i = 0 to outKinds.Count - 1 do
        let kind, name, wty, an = outKinds.[i]
        let aid = allocRes ()
        emit (WAlloca(aid, internTy wty, i32TyIdx, constOneI32))
        if kind = -1 then
            posAlloca <- Some (aid, wty)
            outSlots.Add(OutPosition(aid, wty))
        elif kind = -2 then
            depthAlloca <- Some (aid, wty)
            outSlots.Add(OutDepth(aid, wty))
        else
            outAttrAlloca.[kind] <- (aid, wty)
            outSlots.Add(OutAttr(kind, name, aid, wty, an))

    let getIrVal (vid: ValueId) : int * Ty =
        match irValMap.TryGetValue vid with
        | true, pair -> pair
        | _ -> constI32 0, Scalar I32

    let rec emitConst (ty: Ty) (c: Const) : int =
        match c with
        | CF32 f -> constF32 f
        | CI32 i -> constI32 i
        | CU32 u -> constI32 (int32 u)
        | CBool b -> constI1 b
        | CVec cs ->
            let wty = irTyToWTy ty
            let mutable acc = constZero wty
            let mutable i = 0
            let mutable cur = cs
            let elemTy = Scalar (irTyScalar ty)
            while not (List.isEmpty cur) do
                let elt = emitConst elemTy (List.head cur)
                let r = allocRes ()
                emit (WInsertElt(r, acc, elt, constI32 i))
                acc <- r
                i <- i + 1
                cur <- List.tail cur
            acc

    let tySuffix (t: Ty) : string =
        match t with
        | Scalar F32 -> "f32"
        | Scalar I32 -> "s.i32"
        | Scalar U32 -> "u.i32"
        | Scalar Bool -> "i1"
        | Vec (F32, n) -> "v" + string n + "f32"
        | Vec (I32, n) -> "v" + string n + "i32"
        | Vec (U32, n) -> "v" + string n + "u32"
        | Vec (Bool, n) -> "v" + string n + "i1"
        | Ptr _ -> "i32"

    let emitAirIntrinsicCall (name: string) (retTy: WTy) (argTys: WTy[]) (argIds: int[]) : int =
        let protoIdx = getIntrinsic name retTy argTys
        let fnTyIdx = intrinsicProtos.[protoIdx].FuncTyIdx
        let resId = match retTy with WVoid -> -1 | _ -> allocRes ()
        emit (WCall(resId, fnTyIdx, intrinsicSym protoIdx, argIds))
        resId

    let emitReturnInstr () =
        if outSlots.Count = 0 then
            emit (WRet Option.None)
        elif outSlots.Count = 1 then
            let aid, wty =
                match outSlots.[0] with
                | OutPosition (a, t) | OutDepth (a, t) | OutAttr (_, _, a, t, _) -> a, t
            let lv = allocRes ()
            emit (WLoad(lv, aid, internTy wty, wTyAlignCode wty))
            emit (WRet (Some lv))
        else
            let mutable acc = constZero entryRetTy
            for i = 0 to outSlots.Count - 1 do
                let aid, wty =
                    match outSlots.[i] with
                    | OutPosition (a, t) | OutDepth (a, t) | OutAttr (_, _, a, t, _) -> a, t
                let lv = allocRes ()
                emit (WLoad(lv, aid, internTy wty, wTyAlignCode wty))
                let insV = allocRes ()
                emit (WInsertVal(insV, acc, lv, i))
                acc <- insV
            emit (WRet (Some acc))

    let loopStack = Stack<int * int>() // (headerBB, exitBB)

    let rec lowerBlock (blk: Block) =
        let mutable cur = blk.Instrs
        while not (List.isEmpty cur) do
            if isTerminated curBB then
                // Dead code after terminator in this block — skip cleanly
                cur <- []
            else
                let ins = List.head cur
                cur <- List.tail cur
                match ins with
                | Instr.Const(vid, ty, c) ->
                    let sym = emitConst ty c
                    irValMap.[vid] <- (sym, ty)
                | Instr.Bin(vid, ty, op, aId, bId) ->
                    let a, aTy = getIrVal aId
                    let b, _ = getIrVal bId
                    let aScalar = irTyScalar aTy
                    let isFloat = (aScalar = F32)
                    let isUnsigned = (aScalar = U32)
                    let r =
                        match op with
                        | BinOp.Add -> let id = allocRes () in emit (WBinOp(id, BinOpAdd, a, b)); id
                        | BinOp.Sub -> let id = allocRes () in emit (WBinOp(id, BinOpSub, a, b)); id
                        | BinOp.Mul -> let id = allocRes () in emit (WBinOp(id, BinOpMul, a, b)); id
                        | BinOp.Div ->
                            let opc = if isUnsigned then BinOpUDiv else BinOpSDiv
                            let id = allocRes () in emit (WBinOp(id, opc, a, b)); id
                        | BinOp.Rem ->
                            let opc = if isUnsigned then BinOpURem else BinOpSRem
                            let id = allocRes () in emit (WBinOp(id, opc, a, b)); id
                        | BinOp.And -> let id = allocRes () in emit (WBinOp(id, BinOpAnd, a, b)); id
                        | BinOp.Or  -> let id = allocRes () in emit (WBinOp(id, BinOpOr, a, b)); id
                        | BinOp.Xor -> let id = allocRes () in emit (WBinOp(id, BinOpXor, a, b)); id
                        | BinOp.Shl -> let id = allocRes () in emit (WBinOp(id, BinOpShl, a, b)); id
                        | BinOp.LShr -> let id = allocRes () in emit (WBinOp(id, BinOpLShr, a, b)); id
                        | BinOp.AShr -> let id = allocRes () in emit (WBinOp(id, BinOpAShr, a, b)); id
                        | BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Le | BinOp.Gt | BinOp.Ge ->
                            let pred =
                                if isFloat then
                                    match op with
                                    | BinOp.Eq -> FCmpOEQ | BinOp.Ne -> FCmpONE
                                    | BinOp.Lt -> FCmpOLT | BinOp.Le -> FCmpOLE
                                    | BinOp.Gt -> FCmpOGT | _ -> FCmpOGE
                                elif isUnsigned then
                                    match op with
                                    | BinOp.Eq -> ICmpEQ | BinOp.Ne -> ICmpNE
                                    | BinOp.Lt -> ICmpULT | BinOp.Le -> ICmpULE
                                    | BinOp.Gt -> ICmpUGT | _ -> ICmpUGE
                                else
                                    match op with
                                    | BinOp.Eq -> ICmpEQ | BinOp.Ne -> ICmpNE
                                    | BinOp.Lt -> ICmpSLT | BinOp.Le -> ICmpSLE
                                    | BinOp.Gt -> ICmpSGT | _ -> ICmpSGE
                            let id = allocRes () in emit (WCmp(id, pred, a, b)); id
                        | BinOp.Min ->
                            let wt = irTyToWTy aTy
                            let fnName = if isFloat then "air.fmin." + tySuffix aTy else "air.min." + tySuffix aTy
                            emitAirIntrinsicCall fnName wt [| wt; wt |] [| a; b |]
                        | BinOp.Max ->
                            let wt = irTyToWTy aTy
                            let fnName = if isFloat then "air.fmax." + tySuffix aTy else "air.max." + tySuffix aTy
                            emitAirIntrinsicCall fnName wt [| wt; wt |] [| a; b |]
                        | BinOp.Dot ->
                            let wt = irTyToWTy aTy
                            emitAirIntrinsicCall ("air.dot." + tySuffix aTy) WFloat [| wt; wt |] [| a; b |]
                        | BinOp.Pow ->
                            let wt = irTyToWTy aTy
                            emitAirIntrinsicCall ("air.pow." + tySuffix aTy) wt [| wt; wt |] [| a; b |]
                        | BinOp.Atan2 ->
                            let wt = irTyToWTy aTy
                            emitAirIntrinsicCall ("air.atan2." + tySuffix aTy) wt [| wt; wt |] [| a; b |]
                        | BinOp.Step ->
                            let wt = irTyToWTy aTy
                            emitAirIntrinsicCall ("air.step." + tySuffix aTy) wt [| wt; wt |] [| a; b |]
                        | BinOp.Cross ->
                            let wt = irTyToWTy aTy
                            emitAirIntrinsicCall ("air.cross." + tySuffix aTy) wt [| wt; wt |] [| a; b |]
                        | BinOp.Reflect ->
                            let wt = irTyToWTy aTy
                            emitAirIntrinsicCall ("air.reflect." + tySuffix aTy) wt [| wt; wt |] [| a; b |]
                        | BinOp.Distance ->
                            let wt = irTyToWTy aTy
                            emitAirIntrinsicCall ("air.distance." + tySuffix aTy) WFloat [| wt; wt |] [| a; b |]
                    irValMap.[vid] <- (r, ty)
                | Instr.Un(vid, ty, op, xId) ->
                    let x, xTy = getIrVal xId
                    let wt = irTyToWTy xTy
                    let dstWt = irTyToWTy ty
                    let dstTyIdx = internTy dstWt
                    let r =
                        match op with
                        | UnOp.Neg ->
                            if irTyScalar xTy = F32 then
                                let id = allocRes () in emit (WUnOp(id, 0, x)); id
                            else
                                let id = allocRes () in emit (WBinOp(id, BinOpSub, constZero wt, x)); id
                        | UnOp.Not ->
                            let id = allocRes () in emit (WBinOp(id, BinOpXor, x, constI1 true)); id
                        | UnOp.BitNot ->
                            let id = allocRes () in emit (WBinOp(id, BinOpXor, x, constI32 -1)); id
                        | UnOp.Rcp ->
                            let id = allocRes () in emit (WBinOp(id, BinOpSDiv, constF32 1.0f, x)); id
                        | UnOp.FToI -> let id = allocRes () in emit (WCast(id, CastFPToSI, x, dstTyIdx)); id
                        | UnOp.FToU -> let id = allocRes () in emit (WCast(id, CastFPToUI, x, dstTyIdx)); id
                        | UnOp.IToF -> let id = allocRes () in emit (WCast(id, CastSIToFP, x, dstTyIdx)); id
                        | UnOp.UToF -> let id = allocRes () in emit (WCast(id, CastUIToFP, x, dstTyIdx)); id
                        | UnOp.BitcastFToI | UnOp.BitcastIToF | UnOp.BitcastFToU | UnOp.BitcastUToF ->
                            let id = allocRes () in emit (WCast(id, CastBitCast, x, dstTyIdx)); id
                        | UnOp.Abs ->
                            let nm = if irTyScalar xTy = F32 then "air.fabs." + tySuffix xTy else "air.abs." + tySuffix xTy
                            emitAirIntrinsicCall nm wt [| wt |] [| x |]
                        | UnOp.Sqrt -> emitAirIntrinsicCall ("air.sqrt." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Rsqrt -> emitAirIntrinsicCall ("air.rsqrt." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Floor -> emitAirIntrinsicCall ("air.floor." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Ceil -> emitAirIntrinsicCall ("air.ceil." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Trunc -> emitAirIntrinsicCall ("air.trunc." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Sin -> emitAirIntrinsicCall ("air.sin." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Cos -> emitAirIntrinsicCall ("air.cos." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Exp2 -> emitAirIntrinsicCall ("air.exp2." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Log2 -> emitAirIntrinsicCall ("air.log2." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Tan -> emitAirIntrinsicCall ("air.tan." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Asin -> emitAirIntrinsicCall ("air.asin." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Acos -> emitAirIntrinsicCall ("air.acos." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Atan -> emitAirIntrinsicCall ("air.atan." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Fract -> emitAirIntrinsicCall ("air.fract." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Sign -> emitAirIntrinsicCall ("air.sign." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Round -> emitAirIntrinsicCall ("air.round." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.Length -> emitAirIntrinsicCall ("air.length." + tySuffix xTy) WFloat [| wt |] [| x |]
                        | UnOp.Normalize -> emitAirIntrinsicCall ("air.normalize." + tySuffix xTy) wt [| wt |] [| x |]
                        | UnOp.UnpackHalf2x16 | UnOp.PackHalf2x16 | UnOp.UnpackBfloat2x16 | UnOp.UnpackInt8x4 ->
                            constZero dstWt
                    irValMap.[vid] <- (r, ty)
                | Instr.Extract(vid, ty, vecId, lane) ->
                    let v, _ = getIrVal vecId
                    let id = allocRes ()
                    emit (WExtractElt(id, v, constI32 lane))
                    irValMap.[vid] <- (id, ty)
                | Instr.Insert(vid, ty, vecId, lane, eltId) ->
                    let v, _ = getIrVal vecId
                    let e, _ = getIrVal eltId
                    let id = allocRes ()
                    emit (WInsertElt(id, v, e, constI32 lane))
                    irValMap.[vid] <- (id, ty)
                | Instr.Compose(vid, ty, elems) ->
                    let wty = irTyToWTy ty
                    let mutable acc = constZero wty
                    let mutable i = 0
                    let mutable ec = elems
                    while not (List.isEmpty ec) do
                        let e, _ = getIrVal (List.head ec)
                        let id = allocRes ()
                        emit (WInsertElt(id, acc, e, constI32 i))
                        acc <- id
                        i <- i + 1
                        ec <- List.tail ec
                    irValMap.[vid] <- (acc, ty)
                | Instr.Select(vid, ty, cId, tId, fId) ->
                    let c, _ = getIrVal cId
                    let t, _ = getIrVal tId
                    let f, _ = getIrVal fId
                    let id = allocRes ()
                    emit (WSelect(id, c, t, f))
                    irValMap.[vid] <- (id, ty)
                | Instr.AllocLocal(vid, ty) ->
                    let wty = irTyToWTy ty
                    let id = allocRes ()
                    emit (WAlloca(id, internTy wty, i32TyIdx, constOneI32))
                    localSlotMap.[vid] <- (id, ty)
                    irValMap.[vid] <- (id, Ptr ty)
                | Instr.LoadLocal(vid, ty, slotId) ->
                    let ptr, _ =
                        match localSlotMap.TryGetValue slotId with
                        | true, p -> p
                        | _ -> getIrVal slotId
                    let id = allocRes ()
                    emit (WLoad(id, ptr, internTy (irTyToWTy ty), 0))
                    irValMap.[vid] <- (id, ty)
                | Instr.StoreLocal(slotId, valId) ->
                    let ptr, _ =
                        match localSlotMap.TryGetValue slotId with
                        | true, p -> p
                        | _ -> getIrVal slotId
                    let v, _ = getIrVal valId
                    emit (WStore(ptr, v, 0))
                | Instr.LoadInput(vid, ty, idx) ->
                    match inputParamIdx.TryGetValue idx with
                    | true, pi -> irValMap.[vid] <- (paramSym pi, ty)
                    | _ -> irValMap.[vid] <- (constZero (irTyToWTy ty), ty)
                | Instr.LoadBuiltin(vid, ty, btn) ->
                    let extractVec3 (pIdx: int) (lane: int) =
                        let id = allocRes ()
                        emit (WExtractElt(id, paramSym pIdx, constI32 lane))
                        id
                    let sym =
                        match btn with
                        | Builtin.GlobalInvocationIdX -> extractVec3 globalIdParam 0
                        | Builtin.GlobalInvocationIdY -> extractVec3 globalIdParam 1
                        | Builtin.GlobalInvocationIdZ -> extractVec3 globalIdParam 2
                        | Builtin.WorkgroupIdX -> extractVec3 groupIdParam 0
                        | Builtin.WorkgroupIdY -> extractVec3 groupIdParam 1
                        | Builtin.WorkgroupIdZ -> extractVec3 groupIdParam 2
                        | Builtin.WorkitemIdX -> extractVec3 localIdParam 0
                        | Builtin.WorkitemIdY -> extractVec3 localIdParam 1
                        | Builtin.WorkitemIdZ -> extractVec3 localIdParam 2
                        | Builtin.NumWorkgroupsX -> extractVec3 numGroupsParam 0
                        | Builtin.NumWorkgroupsY -> extractVec3 numGroupsParam 1
                        | Builtin.NumWorkgroupsZ -> extractVec3 numGroupsParam 2
                        | Builtin.VertexIndex -> paramSym vertexIdParam
                        | Builtin.InstanceIndex -> paramSym instanceIdParam
                        | Builtin.FragCoord -> paramSym fragCoordParam
                        | Builtin.FrontFacing -> paramSym frontFacingParam
                        | Builtin.SubgroupLocalInvocationId -> paramSym sgLocalIdParam
                        | Builtin.SubgroupSize -> paramSym sgSizeParam
                        | Builtin.SubgroupId -> paramSym sgIdParam
                        | Builtin.Position | Builtin.FragDepth -> constZero (irTyToWTy ty)
                    irValMap.[vid] <- (sym, ty)
                | Instr.StoreOutput(loc, valId) ->
                    let v, _ = getIrVal valId
                    match outAttrAlloca.TryGetValue loc with
                    | true, (aid, _) -> emit (WStore(aid, v, 0))
                    | _ -> ()
                | Instr.StoreBuiltin(btn, valId) ->
                    let v, _ = getIrVal valId
                    match btn, posAlloca, depthAlloca with
                    | Builtin.Position, Some (aid, _), _ -> emit (WStore(aid, v, 0))
                    | Builtin.FragDepth, _, Some (aid, _) -> emit (WStore(aid, v, 0))
                    | _ -> ()
                | Instr.LoadUniform(vid, ty, _set, binding) ->
                    match uniformParamIdx.TryGetValue binding with
                    | true, pi ->
                        let wt = irTyToWTy ty
                        let ptrTyIdx = internTy (WPtr(wt, 2))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, paramSym pi, ptrTyIdx))
                        let id = allocRes ()
                        emit (WLoad(id, bc, internTy wt, wTyAlignCode wt))
                        irValMap.[vid] <- (id, ty)
                    | _ -> irValMap.[vid] <- (constZero (irTyToWTy ty), ty)
                | Instr.LoadUniformOffset(vid, ty, _set, binding, offId) ->
                    match uniformParamIdx.TryGetValue binding with
                    | true, pi ->
                        let wt = irTyToWTy ty
                        let off, _ = getIrVal offId
                        let gep = allocRes ()
                        emit (WGep(gep, i8TyIdx, paramSym pi, off))
                        let ptrTyIdx = internTy (WPtr(wt, 2))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, gep, ptrTyIdx))
                        let id = allocRes ()
                        emit (WLoad(id, bc, internTy wt, wTyAlignCode wt))
                        irValMap.[vid] <- (id, ty)
                    | _ -> irValMap.[vid] <- (constZero (irTyToWTy ty), ty)
                | Instr.LoadBuffer(vid, ty, binding, offId) ->
                    match bufferParamIdx.TryGetValue binding with
                    | true, pi ->
                        let wt = irTyToWTy ty
                        let off, _ = getIrVal offId
                        let gep = allocRes ()
                        emit (WGep(gep, i8TyIdx, paramSym pi, off))
                        let ptrTyIdx = internTy (WPtr(wt, 1))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, gep, ptrTyIdx))
                        let id = allocRes ()
                        emit (WLoad(id, bc, internTy wt, wTyAlignCode wt))
                        irValMap.[vid] <- (id, ty)
                    | _ -> irValMap.[vid] <- (constZero (irTyToWTy ty), ty)
                | Instr.StoreBuffer(binding, offId, valId) ->
                    match bufferParamIdx.TryGetValue binding with
                    | true, pi ->
                        let off, _ = getIrVal offId
                        let v, vTy = getIrVal valId
                        let wt = irTyToWTy vTy
                        let gep = allocRes ()
                        emit (WGep(gep, i8TyIdx, paramSym pi, off))
                        let ptrTyIdx = internTy (WPtr(wt, 1))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, gep, ptrTyIdx))
                        emit (WStore(bc, v, wTyAlignCode wt))
                    | _ -> ()
                | Instr.LoadShared(vid, ty, offId) ->
                    if hasSharedGlobal then
                        let wt = irTyToWTy ty
                        let off, _ = getIrVal offId
                        let gep = allocRes ()
                        emit (WGep2(gep, sharedGlobalTyIdx, sharedGlobalSym, constI32 0, off))
                        let ptrTyIdx = internTy (WPtr(wt, 3))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, gep, ptrTyIdx))
                        let id = allocRes ()
                        emit (WLoad(id, bc, internTy wt, wTyAlignCode wt))
                        irValMap.[vid] <- (id, ty)
                    else
                        irValMap.[vid] <- (constZero (irTyToWTy ty), ty)
                | Instr.StoreShared(offId, valId) ->
                    if hasSharedGlobal then
                        let off, _ = getIrVal offId
                        let v, vTy = getIrVal valId
                        let wt = irTyToWTy vTy
                        let gep = allocRes ()
                        emit (WGep2(gep, sharedGlobalTyIdx, sharedGlobalSym, constI32 0, off))
                        let ptrTyIdx = internTy (WPtr(wt, 3))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, gep, ptrTyIdx))
                        emit (WStore(bc, v, wTyAlignCode wt))
                | Instr.AtomicBuffer(vid, ty, aop, binding, offId, valId) ->
                    match bufferParamIdx.TryGetValue binding with
                    | true, pi ->
                        let wt = irTyToWTy ty
                        let off, _ = getIrVal offId
                        let v, _ = getIrVal valId
                        let gep = allocRes ()
                        emit (WGep(gep, i8TyIdx, paramSym pi, off))
                        let ptrTyIdx = internTy (WPtr(wt, 1))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, gep, ptrTyIdx))
                        let isU = (irTyScalar ty = U32)
                        let rmw =
                            match aop with
                            | AAdd -> RmwAdd
                            | AMin -> if isU then RmwUMin else RmwMin
                            | AMax -> if isU then RmwUMax else RmwMax
                            | AAnd -> RmwAnd | AOr -> RmwOr | AXor -> RmwXor | AXchg -> RmwXchg
                        let id = allocRes ()
                        emit (WAtomicRmw(id, rmw, bc, v))
                        irValMap.[vid] <- (id, ty)
                    | _ -> irValMap.[vid] <- (constZero (irTyToWTy ty), ty)
                | Instr.AtomicShared(vid, ty, aop, offId, valId) ->
                    if hasSharedGlobal then
                        let wt = irTyToWTy ty
                        let off, _ = getIrVal offId
                        let v, _ = getIrVal valId
                        let gep = allocRes ()
                        emit (WGep2(gep, sharedGlobalTyIdx, sharedGlobalSym, constI32 0, off))
                        let ptrTyIdx = internTy (WPtr(wt, 3))
                        let bc = allocRes ()
                        emit (WCast(bc, CastBitCast, gep, ptrTyIdx))
                        let isU = (irTyScalar ty = U32)
                        let rmw =
                            match aop with
                            | AAdd -> RmwAdd
                            | AMin -> if isU then RmwUMin else RmwMin
                            | AMax -> if isU then RmwUMax else RmwMax
                            | AAnd -> RmwAnd | AOr -> RmwOr | AXor -> RmwXor | AXchg -> RmwXchg
                        let id = allocRes ()
                        emit (WAtomicRmw(id, rmw, bc, v))
                        irValMap.[vid] <- (id, ty)
                    else irValMap.[vid] <- (constZero (irTyToWTy ty), ty)
                | Instr.Barrier ->
                    emitAirIntrinsicCall "air.wg.barrier" WVoid [| WInt 32; WInt 32; WInt 32 |] [| constI32 2; constI32 1; constI32 0 |] |> ignore
                | Instr.Dfdx(vid, ty, xId) ->
                    let x, xTy = getIrVal xId
                    let wt = irTyToWTy xTy
                    let r = emitAirIntrinsicCall ("air.dfdx." + tySuffix xTy) wt [| wt |] [| x |]
                    irValMap.[vid] <- (r, ty)
                | Instr.Dfdy(vid, ty, xId) ->
                    let x, xTy = getIrVal xId
                    let wt = irTyToWTy xTy
                    let r = emitAirIntrinsicCall ("air.dfdy." + tySuffix xTy) wt [| wt |] [| x |]
                    irValMap.[vid] <- (r, ty)
                | Instr.Discard ->
                    emitAirIntrinsicCall "air.discard_fragment" WVoid [||] [||] |> ignore
                | Instr.SampleTexture(vid, ty, tb, uvId)
                | Instr.SampleTextureWithSampler(vid, ty, tb, _, uvId) ->
                    let uv, uvTy = getIrVal uvId
                    let sb =
                        match ins with
                        | Instr.SampleTextureWithSampler(_, _, _, s, _) -> s
                        | _ -> 0
                    let tPtr = match textureParamIdx.TryGetValue tb with true, pi -> paramSym pi | _ -> constZero texPtrTy
                    let sPtr = match samplerParamIdx.TryGetValue sb with true, pi -> paramSym pi | _ -> constZero smpPtrTy
                    let z = constI32 0
                    let zeroOff2 = constZero vec2I32Ty
                    let stRes =
                        emitAirIntrinsicCall "air.sample_texture_2d.v4f32" texRetStructTy
                            [| texPtrTy; smpPtrTy; irTyToWTy uvTy; WInt 1; vec2I32Ty; WInt 1; WFloat; WFloat; WInt 32 |]
                            [| tPtr; sPtr; uv; constI1 true; zeroOff2; constI1 false; constF32 0.0f; constF32 0.0f; z |]
                    let col = allocRes ()
                    emit (WExtractVal(col, stRes, 0))
                    irValMap.[vid] <- (col, ty)
                | Instr.SampleTextureLod(vid, ty, tb, uvId, lodId)
                | Instr.SampleTextureLodWithSampler(vid, ty, tb, _, uvId, lodId) ->
                    let uv, uvTy = getIrVal uvId
                    let lod, _ = getIrVal lodId
                    let sb =
                        match ins with
                        | Instr.SampleTextureLodWithSampler(_, _, _, s, _, _) -> s
                        | _ -> 0
                    let tPtr = match textureParamIdx.TryGetValue tb with true, pi -> paramSym pi | _ -> constZero texPtrTy
                    let sPtr = match samplerParamIdx.TryGetValue sb with true, pi -> paramSym pi | _ -> constZero smpPtrTy
                    let zeroOff2 = constZero vec2I32Ty
                    let stRes =
                        emitAirIntrinsicCall "air.sample_texture_2d.v4f32" texRetStructTy
                            [| texPtrTy; smpPtrTy; irTyToWTy uvTy; WInt 1; vec2I32Ty; WInt 1; WFloat; WFloat; WInt 32 |]
                            [| tPtr; sPtr; uv; constI1 true; zeroOff2; constI1 false; lod; constF32 0.0f; constI32 2 |]
                    let col = allocRes ()
                    emit (WExtractVal(col, stRes, 0))
                    irValMap.[vid] <- (col, ty)
                | Instr.SampleCubeWithSampler(vid, ty, tb, sb, dirId) ->
                    let dir, dirTy = getIrVal dirId
                    let tPtr = match textureParamIdx.TryGetValue tb with true, pi -> paramSym pi | _ -> constZero texPtrTy
                    let sPtr = match samplerParamIdx.TryGetValue sb with true, pi -> paramSym pi | _ -> constZero smpPtrTy
                    let stRes = emitAirIntrinsicCall "air.sample_texture_cube.v4f32" texRetStructTy [| texPtrTy; smpPtrTy; irTyToWTy dirTy |] [| tPtr; sPtr; dir |]
                    let col = allocRes ()
                    emit (WExtractVal(col, stRes, 0))
                    irValMap.[vid] <- (col, ty)
                | Instr.TexelFetch(vid, ty, tb, coordId, lodId) ->
                    let c, cTy = getIrVal coordId
                    let lod, _ = getIrVal lodId
                    let tPtr = match textureParamIdx.TryGetValue tb with true, pi -> paramSym pi | _ -> constZero texPtrTy
                    let stRes = emitAirIntrinsicCall "air.read_texture_2d.v4f32" texRetStructTy [| texPtrTy; irTyToWTy cTy; WInt 32 |] [| tPtr; c; lod |]
                    let col = allocRes ()
                    emit (WExtractVal(col, stRes, 0))
                    irValMap.[vid] <- (col, ty)
                | Instr.TextureSize(vid, ty, tb, lodId) ->
                    let lod, _ = getIrVal lodId
                    let tPtr = match textureParamIdx.TryGetValue tb with true, pi -> paramSym pi | _ -> constZero texPtrTy
                    let w = emitAirIntrinsicCall "air.get_width.i32" (WInt 32) [| texPtrTy; WInt 32 |] [| tPtr; lod |]
                    let h = emitAirIntrinsicCall "air.get_height.i32" (WInt 32) [| texPtrTy; WInt 32 |] [| tPtr; lod |]
                    let v0 = allocRes ()
                    emit (WInsertElt(v0, constZero vec2I32Ty, w, constI32 0))
                    let v1 = allocRes ()
                    emit (WInsertElt(v1, v0, h, constI32 1))
                    irValMap.[vid] <- (v1, ty)
                | Instr.LoadImage(vid, ty, tb, coordId) ->
                    let c, cTy = getIrVal coordId
                    let tPtr = match textureParamIdx.TryGetValue tb with true, pi -> paramSym pi | _ -> constZero texPtrTy
                    let stRes = emitAirIntrinsicCall "air.read_texture_2d.v4f32" texRetStructTy [| texPtrTy; irTyToWTy cTy; WInt 32 |] [| tPtr; c; constI32 0 |]
                    let col = allocRes ()
                    emit (WExtractVal(col, stRes, 0))
                    irValMap.[vid] <- (col, ty)
                | Instr.StoreImage(tb, coordId, valId) ->
                    let c, cTy = getIrVal coordId
                    let v, vTy = getIrVal valId
                    let tPtr = match textureParamIdx.TryGetValue tb with true, pi -> paramSym pi | _ -> constZero texPtrTy
                    emitAirIntrinsicCall "air.write_texture_2d" WVoid [| texPtrTy; irTyToWTy cTy; irTyToWTy vTy |] [| tPtr; c; v |] |> ignore
                | Instr.SubgroupAdd(vid, ty, xId) ->
                    let x, xTy = getIrVal xId
                    let wt = irTyToWTy xTy
                    let r = emitAirIntrinsicCall ("air.simd_sum." + tySuffix xTy) wt [| wt |] [| x |]
                    irValMap.[vid] <- (r, ty)
                | Instr.SubgroupMax(vid, ty, xId) ->
                    let x, xTy = getIrVal xId
                    let wt = irTyToWTy xTy
                    let r = emitAirIntrinsicCall ("air.simd_max." + tySuffix xTy) wt [| wt |] [| x |]
                    irValMap.[vid] <- (r, ty)
                | Instr.SubgroupShuffle(vid, ty, mode, xId, laneId) ->
                    let x, xTy = getIrVal xId
                    let l, _ = getIrVal laneId
                    let wt = irTyToWTy xTy
                    let nm =
                        match mode with
                        | ShuffleMode.Down -> "air.simd_shuffle_down." + tySuffix xTy
                        | ShuffleMode.Up -> "air.simd_shuffle_up." + tySuffix xTy
                        | ShuffleMode.Xor -> "air.simd_shuffle_xor." + tySuffix xTy
                        | ShuffleMode.Idx -> "air.simd_shuffle." + tySuffix xTy
                    let r = emitAirIntrinsicCall nm wt [| wt; WInt 32 |] [| x; l |]
                    irValMap.[vid] <- (r, ty)
                | Instr.SubgroupBroadcast(vid, ty, xId, laneId) ->
                    let x, xTy = getIrVal xId
                    let l, _ = getIrVal laneId
                    let wt = irTyToWTy xTy
                    let r = emitAirIntrinsicCall ("air.simd_broadcast." + tySuffix xTy) wt [| wt; WInt 32 |] [| x; l |]
                    irValMap.[vid] <- (r, ty)
                | Instr.MatrixTimesVector(vid, ty, cols, wId) ->
                    let wv, _ = getIrVal wId
                    let colArr = listToArr cols
                    let wt = irTyToWTy ty
                    let nRows = match ty with Vec (_, r) -> r | _ -> 4
                    let mutable acc = constZero wt
                    for c = 0 to colArr.Length - 1 do
                        let cv, _ = getIrVal colArr.[c]
                        let wc = allocRes ()
                        emit (WExtractElt(wc, wv, constI32 c))
                        // Splat wc to Vec(F32, nRows)
                        let mutable splat = constZero wt
                        for r = 0 to nRows - 1 do
                            let s = allocRes ()
                            emit (WInsertElt(s, splat, wc, constI32 r))
                            splat <- s
                        let prod = allocRes ()
                        emit (WBinOp(prod, BinOpMul, cv, splat))
                        if c = 0 then acc <- prod
                        else
                            let sum = allocRes ()
                            emit (WBinOp(sum, BinOpAdd, acc, prod))
                            acc <- sum
                    irValMap.[vid] <- (acc, ty)
                | Instr.MatrixMulAcc(vid, ty, _, _, aId, bId, cId) ->
                    let a, _ = getIrVal aId
                    let b, _ = getIrVal bId
                    let c, _ = getIrVal cId
                    let p = allocRes ()
                    emit (WBinOp(p, BinOpMul, a, b))
                    let s = allocRes ()
                    emit (WBinOp(s, BinOpAdd, p, c))
                    irValMap.[vid] <- (s, ty)
                | Instr.If(condId, thenBlk, elseBlk) ->
                    let c, _ = getIrVal condId
                    let thenBB = newBlock ()
                    let hasElse = not (List.isEmpty elseBlk.Instrs)
                    let elseBB = if hasElse then newBlock () else -1
                    let mergeBB = newBlock ()
                    emit (WCondBr(c, thenBB, if hasElse then elseBB else mergeBB))
                    curBB <- thenBB
                    lowerBlock thenBlk
                    if not (isTerminated curBB) then emit (WBr mergeBB)
                    if hasElse then
                        curBB <- elseBB
                        lowerBlock elseBlk
                        if not (isTerminated curBB) then emit (WBr mergeBB)
                    curBB <- mergeBB
                | Instr.Loop bodyBlk ->
                    let headerBB = newBlock ()
                    let exitBB = newBlock ()
                    emit (WBr headerBB)
                    loopStack.Push(headerBB, exitBB)
                    curBB <- headerBB
                    lowerBlock bodyBlk
                    if not (isTerminated curBB) then emit (WBr headerBB)
                    loopStack.Pop() |> ignore
                    curBB <- exitBB
                | Instr.Break ->
                    if loopStack.Count > 0 then
                        let _, exitBB = loopStack.Peek()
                        emit (WBr exitBB)
                | Instr.Continue ->
                    if loopStack.Count > 0 then
                        let headerBB, _ = loopStack.Peek()
                        emit (WBr headerBB)
                | Instr.Return ->
                    emitReturnInstr ()

    lowerBlock kernel.Body
    if not (isTerminated curBB) then
        emitReturnInstr ()

    // =========================================================================
    // Assign Concrete Value IDs (Matching LlvmBitcode.parseBitcodeSlice Exact Order!)
    // =========================================================================
    // Module value table order:
    //   1. Shared global (if any): valId = 0
    //   2. Entry function: valId = (if hasSharedGlobal then 1 else 0)
    //   3. Intrinsic prototypes: valId = entryFnValId + 1 + i
    //   4. Module-level constants (used by AIR metadata): valId = modConstBase + i
    let mutable nextModVal = 0
    let sharedGlobalValId =
        if hasSharedGlobal then let id = nextModVal in nextModVal <- nextModVal + 1; id
        else -1
    let entryFnValId = let id = nextModVal in nextModVal <- nextModVal + 1; id
    for i = 0 to intrinsicProtos.Count - 1 do
        intrinsicProtos.[i].ValId <- nextModVal
        nextModVal <- nextModVal + 1

    // Module-level integer constants needed for AIR metadata (0..maxMdInt)
    let modIntConsts = ResizeArray<int32>()
    let modIntConstValId = Dictionary<int32, int>()
    let internModInt (v: int32) : int =
        match modIntConstValId.TryGetValue v with
        | true, vid -> vid
        | _ ->
            let vid = nextModVal
            nextModVal <- nextModVal + 1
            modIntConsts.Add v
            modIntConstValId.[v] <- vid
            vid

    // Build AIR metadata table (`METADATA_BLOCK = 15`)
    let mds = ResizeArray<WMd>()
    let mdStrMap = Dictionary<string, int>()
    let addMdStr (s: string) : int =
        match mdStrMap.TryGetValue s with
        | true, idx -> idx
        | _ ->
            let idx = mds.Count
            mds.Add(WMdString s)
            mdStrMap.[s] <- idx
            idx
    let addMdInt (v: int32) : int =
        let vid = internModInt v
        let idx = mds.Count
        mds.Add(WMdValue(i32TyIdx, vid))
        idx
    let addMdNode (refs: int[]) : int =
        let idx = mds.Count
        mds.Add(WMdNode refs)
        idx

    let entryFnPtrTyIdx = internTy (WPtr(entryFnTy, 0))
    let fnMdIdx =
        let idx = mds.Count
        mds.Add(WMdValue(entryFnPtrTyIdx, entryFnValId))
        idx

    // Standard Apple AIR 2.9 module metadata nodes
    let mf0 = addMdNode [| addMdInt 1; addMdStr "wchar_size"; addMdInt 4 |]
    let mf1 = addMdNode [| addMdInt 7; addMdStr "frame-pointer"; addMdInt 2 |]
    let mf2 = addMdNode [| addMdInt 7; addMdStr "air.max_device_buffers"; addMdInt 31 |]
    let mf3 = addMdNode [| addMdInt 7; addMdStr "air.max_constant_buffers"; addMdInt 31 |]
    let mf4 = addMdNode [| addMdInt 7; addMdStr "air.max_threadgroup_buffers"; addMdInt 31 |]
    let mf5 = addMdNode [| addMdInt 7; addMdStr "air.max_textures"; addMdInt 128 |]
    let mf6 = addMdNode [| addMdInt 7; addMdStr "air.max_read_write_textures"; addMdInt 8 |]
    let mf7 = addMdNode [| addMdInt 7; addMdStr "air.max_samplers"; addMdInt 16 |]
    let identMd = addMdNode [| addMdStr "Apple metal version 32023.922 (metalfe-32023.922.4)" |]
    let airVerMd = addMdNode [| addMdInt 2; addMdInt 9; addMdInt 0 |]
    let langVerMd = addMdNode [| addMdStr "Metal"; addMdInt 4; addMdInt 0; addMdInt 0 |]
    let opt0Md = addMdNode [| addMdStr "air.compile.denorms_disable" |]
    let opt1Md = addMdNode [| addMdStr "air.compile.fast_math_enable" |]
    let opt2Md = addMdNode [| addMdStr "air.compile.framebuffer_fetch_enable" |]

    // Outputs metadata list
    let outMdIds = ResizeArray<int>()
    for i = 0 to outSlots.Count - 1 do
        match outSlots.[i] with
        | OutPosition _ ->
            outMdIds.Add(addMdNode [| addMdStr "air.position"; addMdStr "air.arg_type_name"; addMdStr "float4"; addMdStr "air.arg_name"; addMdStr "position" |])
        | OutDepth _ ->
            outMdIds.Add(addMdNode [| addMdStr "air.depth"; addMdStr "air.arg_type_name"; addMdStr "float"; addMdStr "air.arg_name"; addMdStr "depth" |])
        | OutAttr (loc, name, _, _, an) ->
            let fields = ResizeArray<int>()
            match kernel.Stage with
            | Stage.Fragment ->
                fields.Add(addMdStr "air.render_target")
                fields.Add(addMdInt loc)
                fields.Add(addMdInt 0)
                fields.Add(addMdStr "air.arg_type_name")
                fields.Add(addMdStr an)
            | _ ->
                fields.Add(addMdStr "air.vertex_output")
                fields.Add(addMdStr ("user(loc" + string loc + ")"))
                fields.Add(addMdStr "air.arg_type_name")
                fields.Add(addMdStr an)
                fields.Add(addMdStr "air.arg_name")
                fields.Add(addMdStr name)
            outMdIds.Add(addMdNode (fields.ToArray()))
    let outsListMd = addMdNode (outMdIds.ToArray())

    // Parameters metadata list
    let inMdIds = ResizeArray<int>()
    for pi = 0 to paramMetas.Count - 1 do
        let fields = ResizeArray<int>()
        fields.Add(addMdInt pi)
        match paramMetas.[pi] with
        | PMVertexIn (loc, name, an) ->
            fields.Add(addMdStr "air.vertex_input")
            fields.Add(addMdStr "air.location_index"); fields.Add(addMdInt loc); fields.Add(addMdInt 1)
            fields.Add(addMdStr "air.arg_type_name"); fields.Add(addMdStr an)
            fields.Add(addMdStr "air.arg_name"); fields.Add(addMdStr name)
        | PMFragIn (loc, name, an) ->
            fields.Add(addMdStr "air.fragment_input")
            fields.Add(addMdStr ("user(loc" + string loc + ")"))
            fields.Add(addMdStr "air.center")
            fields.Add(addMdStr "air.perspective")
            fields.Add(addMdStr "air.arg_type_name"); fields.Add(addMdStr an)
            fields.Add(addMdStr "air.arg_name"); fields.Add(addMdStr name)
        | PMBuiltin (tag, an, argName) ->
            fields.Add(addMdStr tag)
            if tag = "air.position" then
                fields.Add(addMdStr "air.center")
                fields.Add(addMdStr "air.no_perspective")
            fields.Add(addMdStr "air.arg_type_name"); fields.Add(addMdStr an)
            fields.Add(addMdStr "air.arg_name"); fields.Add(addMdStr argName)
        | PMBuffer (loc, asp, name, elemSz, elemAl, an) ->
            fields.Add(addMdStr "air.buffer")
            fields.Add(addMdStr "air.location_index"); fields.Add(addMdInt loc); fields.Add(addMdInt 1)
            fields.Add(addMdStr (if asp = 2 then "air.read" else "air.read_write"))
            fields.Add(addMdStr "air.address_space"); fields.Add(addMdInt asp)
            fields.Add(addMdStr "air.arg_type_size"); fields.Add(addMdInt elemSz)
            fields.Add(addMdStr "air.arg_type_align_size"); fields.Add(addMdInt elemAl)
            fields.Add(addMdStr "air.arg_type_name"); fields.Add(addMdStr an)
            fields.Add(addMdStr "air.arg_name"); fields.Add(addMdStr name)
        | PMTexture (loc, name) ->
            fields.Add(addMdStr "air.texture")
            fields.Add(addMdStr "air.location_index"); fields.Add(addMdInt loc); fields.Add(addMdInt 1)
            fields.Add(addMdStr "air.sample")
            fields.Add(addMdStr "air.arg_type_name"); fields.Add(addMdStr "texture2d<float, sample>")
            fields.Add(addMdStr "air.arg_name"); fields.Add(addMdStr name)
        | PMSampler (loc, name) ->
            fields.Add(addMdStr "air.sampler")
            fields.Add(addMdStr "air.location_index"); fields.Add(addMdInt loc); fields.Add(addMdInt 1)
            fields.Add(addMdStr "air.arg_type_name"); fields.Add(addMdStr "sampler")
            fields.Add(addMdStr "air.arg_name"); fields.Add(addMdStr name)
        inMdIds.Add(addMdNode (fields.ToArray()))
    let insListMd = addMdNode (inMdIds.ToArray())
    let entryRootMd = addMdNode [| fnMdIdx; outsListMd; insListMd |]
    let stageMdName =
        match kernel.Stage with
        | Stage.Vertex -> "air.vertex"
        | Stage.Fragment -> "air.fragment"
        | Stage.Compute _ -> "air.kernel"

    // Module-level undef initializer for threadgroup shared memory global (if present)
    let sharedGlobalInitValId =
        if hasSharedGlobal then
            let id = nextModVal
            nextModVal <- nextModVal + 1
            id
        else -1

    // Now we know exact `modValCount = nextModVal`!
    // Function value table order:
    //   [0 .. modValCount-1]              : module values
    //   [modValCount .. +paramCount-1]    : entry function params
    //   [fnConstBase .. +fnConstCount-1]  : function constants
    //   [instrBase .. +nextInstrRes-1]    : instruction results in exact emission order!
    let modValCount = nextModVal
    let paramBase = modValCount
    let fnConstBase = paramBase + paramTys.Count
    let instrBase = fnConstBase + fnConsts.Count

    // Assign exact concrete ValueIds for instruction results in exact emission order
    // (remember: instructions are emitted block-by-block in blocks[0..N-1] order!)
    let instrResToValId = Array.create nextInstrRes -1
    let mutable curFnValId = instrBase
    for bb = 0 to blocks.Count - 1 do
        let b = blocks.[bb]
        for ii = 0 to b.Count - 1 do
            let resId =
                match b.[ii] with
                | WBinOp (r, _, _, _) | WUnOp (r, _, _) | WCast (r, _, _, _)
                | WCmp (r, _, _, _) | WSelect (r, _, _, _) | WExtractElt (r, _, _)
                | WInsertElt (r, _, _, _) | WExtractVal (r, _, _) | WInsertVal (r, _, _, _)
                | WAlloca (r, _, _, _) | WLoad (r, _, _, _) | WGep (r, _, _, _) | WGep2 (r, _, _, _, _)
                | WAtomicRmw (r, _, _, _) | WCall (r, _, _, _) -> r
                | WStore _ | WFence | WRet _ | WBr _ | WCondBr _ -> -1
            if resId >= 0 then
                instrResToValId.[resId] <- curFnValId
                curFnValId <- curFnValId + 1

    let resolveSym (sym: int) : int =
        if sym = sharedGlobalSym then sharedGlobalValId
        elif sym <= -200000 then intrinsicProtos.[-200000 - sym].ValId
        elif sym <= -10000 then paramBase + (-10000 - sym)
        elif sym <= -1000 then fnConstBase + (-1000 - sym)
        else instrResToValId.[sym]

    // =========================================================================
    // Serialize LLVM Bitstream
    // =========================================================================
    let bw = BitstreamWriter()
    bw.EnterSubblock(ModuleBlockId, 3)

    // MODULE_CODE_VERSION = 1 (relative IDs, VALUE_SYMTAB names)
    bw.WriteRecord(1, [| 1UL |])
    // MODULE_CODE_TRIPLE = 2 ("air64_v29-apple-macosx27.2.0")
    bw.WriteRecord(2, asciiToOps "air64_v29-apple-macosx27.2.0")
    // MODULE_CODE_DATALAYOUT = 3
    bw.WriteRecord(3, asciiToOps "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32")

    // TYPE_BLOCK_ID = 17
    bw.EnterSubblock(TypeBlockNewId, 4)
    bw.WriteRecord(1, [| uint64 types.Count |]) // TYPE_CODE_NUMENTRY
    for i = 0 to types.Count - 1 do
        match types.[i] with
        | WVoid -> bw.WriteRecord(2, [||])
        | WFloat -> bw.WriteRecord(3, [||])
        | WInt bits -> bw.WriteRecord(7, [| uint64 bits |])
        | WPtr (et, asp) -> bw.WriteRecord(8, [| uint64 (internTy et); uint64 asp |])
        | WArray (n, et) -> bw.WriteRecord(11, [| uint64 n; uint64 (internTy et) |])
        | WVec (n, et) -> bw.WriteRecord(12, [| uint64 n; uint64 (internTy et) |])
        | WStruct (packed, fs) ->
            let ops = Array.zeroCreate<uint64> (1 + fs.Length)
            ops.[0] <- if packed then 1UL else 0UL
            for j = 0 to fs.Length - 1 do ops.[1 + j] <- uint64 (internTy fs.[j])
            bw.WriteRecord(18, ops)
        | WOpaque nm ->
            bw.WriteRecord(19, asciiToOps nm) // TYPE_CODE_STRUCT_NAME
            bw.WriteRecord(6, [| 0UL |])      // TYPE_CODE_OPAQUE (takes 1 operand: 0)
        | WFunc (rt, ps) ->
            let ops = Array.zeroCreate<uint64> (2 + ps.Length)
            ops.[0] <- 0UL // not vararg
            ops.[1] <- uint64 (internTy rt)
            for j = 0 to ps.Length - 1 do ops.[2 + j] <- uint64 (internTy ps.[j])
            bw.WriteRecord(21, ops)
    bw.EndSubblock()

    // MODULE_CODE_GLOBALVAR = 7 (threadgroup shared memory, if any)
    if hasSharedGlobal then
        // flags = explicitType(2) | (addrSpace 3 <<< 2) = 14
        // [elemTy, flags, initId (1-based), linkage=3(Internal), alignment=5(16B), section=0]
        let flags = 2UL ||| (3UL <<< 2)
        bw.WriteRecord(7, [| uint64 sharedGlobalTyIdx; flags; uint64 (sharedGlobalInitValId + 1); 3UL; 5UL; 0UL |])

    // MODULE_CODE_FUNCTION = 8 (entry function first, then intrinsic prototypes)
    // Format for version 1: [typeIdx, cc, isProto, linkage, paramAttr, align, section, vis]
    bw.WriteRecord(8, [| uint64 entryFnTyIdx; 0UL; 0UL; 0UL; 0UL; 0UL; 0UL; 0UL |])
    for i = 0 to intrinsicProtos.Count - 1 do
        bw.WriteRecord(8, [| uint64 intrinsicProtos.[i].FuncTyIdx; 0UL; 1UL; 0UL; 0UL; 0UL; 0UL; 0UL |])

    // Module-level CONSTANTS_BLOCK = 11 (for AIR metadata integers & optional shared-mem undef init)
    if modIntConsts.Count > 0 || hasSharedGlobal then
        bw.EnterSubblock(ConstantsBlockId, 4)
        if modIntConsts.Count > 0 then
            bw.WriteRecord(1, [| uint64 i32TyIdx |]) // CST_CODE_SETTYPE
            for i = 0 to modIntConsts.Count - 1 do
                bw.WriteRecord(4, [| encodeSignRotated (int64 modIntConsts.[i]) |]) // CST_CODE_INTEGER
        if hasSharedGlobal then
            bw.WriteRecord(1, [| uint64 sharedGlobalTyIdx |]) // CST_CODE_SETTYPE
            bw.WriteRecord(3, [||])                           // CST_CODE_UNDEF
        bw.EndSubblock()

    // METADATA_BLOCK = 15
    bw.EnterSubblock(MetadataBlockId, 4)
    for i = 0 to mds.Count - 1 do
        match mds.[i] with
        | WMdString s -> bw.WriteRecord(1, asciiToOps s) // METADATA_STRING_OLD
        | WMdValue (tIdx, vid) -> bw.WriteRecord(2, [| uint64 tIdx; uint64 vid |]) // METADATA_VALUE
        | WMdNode refs ->
            let ops = Array.init refs.Length (fun k -> if refs.[k] < 0 then 0UL else uint64 (refs.[k] + 1))
            bw.WriteRecord(3, ops) // METADATA_NODE (1-based)
    let writeNamedMd (name: string) (ids: int[]) =
        bw.WriteRecord(4, asciiToOps name)
        bw.WriteRecord(10, Array.init ids.Length (fun k -> uint64 ids.[k]))
    writeNamedMd "llvm.module.flags" [| mf0; mf1; mf2; mf3; mf4; mf5; mf6; mf7 |]
    writeNamedMd "llvm.ident" [| identMd |]
    writeNamedMd "air.version" [| airVerMd |]
    writeNamedMd "air.language_version" [| langVerMd |]
    writeNamedMd "air.compile_options" [| opt0Md; opt1Md; opt2Md |]
    writeNamedMd stageMdName [| entryRootMd |]
    bw.EndSubblock()

    // VALUE_SYMTAB_BLOCK = 14 (function & global names for version 1)
    bw.EnterSubblock(ValueSymtabBlockId, 4)
    let writeSymEntry (vid: int) (name: string) =
        let ops = Array.zeroCreate<uint64> (1 + name.Length)
        ops.[0] <- uint64 vid
        for i = 0 to name.Length - 1 do ops.[1 + i] <- uint64 (int name.[i] &&& 0xFF)
        bw.WriteRecord(1, ops)
    if hasSharedGlobal then writeSymEntry sharedGlobalValId "rbt_tg_shared"
    let entryName = if String.IsNullOrEmpty kernel.Name then "air_main" else kernel.Name
    writeSymEntry entryFnValId entryName
    for i = 0 to intrinsicProtos.Count - 1 do
        writeSymEntry intrinsicProtos.[i].ValId intrinsicProtos.[i].Name
    bw.EndSubblock()

    // FUNCTION_BLOCK = 12 (for entry function)
    bw.EnterSubblock(FunctionBlockId, 4)
    bw.WriteRecord(1, [| uint64 blocks.Count |]) // FUNC_CODE_DECLAREBLOCKS

    // Function-local CONSTANTS_BLOCK = 11
    if fnConsts.Count > 0 then
        bw.EnterSubblock(ConstantsBlockId, 4)
        let mutable lastTyIdx = -1
        for i = 0 to fnConsts.Count - 1 do
            let ty, c = fnConsts.[i]
            let tIdx = internTy ty
            if tIdx <> lastTyIdx then
                bw.WriteRecord(1, [| uint64 tIdx |]) // CST_CODE_SETTYPE
                lastTyIdx <- tIdx
            match c with
            | WCZero _ -> bw.WriteRecord(2, [||]) // CST_CODE_NULL
            | WCInt (_, v) -> bw.WriteRecord(4, [| encodeSignRotated v |]) // CST_CODE_INTEGER
            | WCFloat bits -> bw.WriteRecord(6, [| uint64 bits |]) // CST_CODE_FLOAT
            | WCAggregate (_, ids) ->
                bw.WriteRecord(7, Array.init ids.Length (fun k -> uint64 (resolveSym ids.[k])))
        bw.EndSubblock()

    // Emit instructions block-by-block using LLVM v1 relative value IDs
    let mutable nextValId = instrBase
    let rel (sym: int) : uint64 =
        let vid = resolveSym sym
        let delta = nextValId - vid
        uint64 (uint32 delta)

    for bb = 0 to blocks.Count - 1 do
        let b = blocks.[bb]
        for ii = 0 to b.Count - 1 do
            match b.[ii] with
            | WBinOp (_, op, lhs, rhs) ->
                bw.WriteRecord(2, [| rel lhs; rel rhs; uint64 op |])
                nextValId <- nextValId + 1
            | WUnOp (_, op, src) ->
                bw.WriteRecord(55, [| rel src; uint64 op |])
                nextValId <- nextValId + 1
            | WCast (_, op, src, dstTy) ->
                bw.WriteRecord(3, [| rel src; uint64 dstTy; uint64 op |])
                nextValId <- nextValId + 1
            | WCmp (_, pred, lhs, rhs) ->
                bw.WriteRecord(28, [| rel lhs; rel rhs; uint64 pred |])
                nextValId <- nextValId + 1
            | WSelect (_, cond, tVal, fVal) ->
                bw.WriteRecord(5, [| rel tVal; rel fVal; rel cond |])
                nextValId <- nextValId + 1
            | WExtractElt (_, vec, idxVal) ->
                bw.WriteRecord(6, [| rel vec; rel idxVal |])
                nextValId <- nextValId + 1
            | WInsertElt (_, vec, elt, idxVal) ->
                bw.WriteRecord(7, [| rel vec; rel elt; rel idxVal |])
                nextValId <- nextValId + 1
            | WExtractVal (_, agg, idx) ->
                bw.WriteRecord(26, [| rel agg; uint64 idx |])
                nextValId <- nextValId + 1
            | WInsertVal (_, agg, elt, idx) ->
                bw.WriteRecord(27, [| rel agg; rel elt; uint64 idx |])
                nextValId <- nextValId + 1
            | WAlloca (_, elemTyIdx, sizeTyIdx, sizeValId) ->
                // LLVM BitcodeReader parseAlloca: bit 6 (64) = explicitType, bits 0..4 = log2(align)+1 (5 = align 16)
                bw.WriteRecord(19, [| uint64 elemTyIdx; uint64 sizeTyIdx; uint64 (resolveSym sizeValId); 69UL |])
                nextValId <- nextValId + 1
            | WLoad (_, ptrVal, resTyIdx, align) ->
                // FUNC_CODE_INST_LOAD = 20: [ptr, explicitResTy, align, isVol]
                bw.WriteRecord(20, [| rel ptrVal; uint64 resTyIdx; uint64 align; 0UL |])
                nextValId <- nextValId + 1
            | WStore (ptrVal, valId, align) ->
                // FUNC_CODE_INST_STORE = 44: [ptr, val, align, isVol]
                bw.WriteRecord(44, [| rel ptrVal; rel valId; uint64 align; 0UL |])
            | WGep (_, srcElemTyIdx, basePtr, idxVal) ->
                // FUNC_CODE_INST_GEP = 43: [inbounds=1, srcElemTy, basePtr, idx0]
                bw.WriteRecord(43, [| 1UL; uint64 srcElemTyIdx; rel basePtr; rel idxVal |])
                nextValId <- nextValId + 1
            | WGep2 (_, srcElemTyIdx, basePtr, idx0, idx1) ->
                // FUNC_CODE_INST_GEP = 43: [inbounds=1, srcElemTy, basePtr, idx0, idx1]
                bw.WriteRecord(43, [| 1UL; uint64 srcElemTyIdx; rel basePtr; rel idx0; rel idx1 |])
                nextValId <- nextValId + 1
            | WAtomicRmw (_, binOp, ptrVal, valId) ->
                // FUNC_CODE_INST_ATOMICRMW = 52: [ptr, val, binOp, isVol, ordering, syncScope]
                bw.WriteRecord(52, [| rel ptrVal; rel valId; uint64 binOp; 0UL; 5UL; 1UL |])
                nextValId <- nextValId + 1
            | WFence ->
                bw.WriteRecord(36, [| 5UL; 1UL |])
            | WCall (resId, fnTyIdx, calleeValId, args) ->
                // FUNC_CODE_INST_CALL = 34: [paramAttr=0, ccInfo=(1<<<15) explicitFnTy, fnTyIdx, callee, args...]
                let ops = Array.zeroCreate<uint64> (4 + args.Length)
                ops.[0] <- 0UL
                ops.[1] <- 1UL <<< 15 // explicit function type bit
                ops.[2] <- uint64 fnTyIdx
                ops.[3] <- rel calleeValId
                for a = 0 to args.Length - 1 do
                    ops.[4 + a] <- rel args.[a]
                bw.WriteRecord(34, ops)
                if resId >= 0 then nextValId <- nextValId + 1
            | WRet Option.None ->
                bw.WriteRecord(10, [||])
            | WRet (Some rv) ->
                bw.WriteRecord(10, [| rel rv |])
            | WBr targetBB ->
                bw.WriteRecord(11, [| uint64 targetBB |])
            | WCondBr (condVal, trueBB, falseBB) ->
                bw.WriteRecord(11, [| uint64 trueBB; uint64 falseBB; rel condVal |])

    bw.EndSubblock() // FUNCTION_BLOCK
    bw.EndSubblock() // MODULE_BLOCK
    Ok (bw.ToArray())

// =============================================================================
// 6. Darwin Bitcode Wrapper (0x0B17C0DE) & Apple MTLB (.metallib) Packaging
// =============================================================================

let private writeAscii (bw: ByteWriter) (s: string) =
    for i = 0 to s.Length - 1 do
        bw.Write(byte (int s.[i] &&& 0xFF))

let private stageByte (s: Stage) : byte =
    match s with
    | Stage.Vertex -> 0uy
    | Stage.Fragment -> 1uy
    | Stage.Compute _ -> 2uy

// Pure-F# freestanding SHA-256 (for Apple MTLB `HASH` & `UUID` tags, #if RBT clean)
let private sha256K : uint32[] =
    [| 0x428a2f98u; 0x71374491u; 0xb5c0fbcfu; 0xe9b5dba5u; 0x3956c25bu; 0x59f111f1u; 0x923f82a4u; 0xab1c5ed5u
       0xd807aa98u; 0x12835b01u; 0x243185beu; 0x550c7dc3u; 0x72be5d74u; 0x80deb1feu; 0x9bdc06a7u; 0xc19bf174u
       0xe49b69c1u; 0xefbe4786u; 0x0fc19dc6u; 0x240ca1ccu; 0x2de92c6fu; 0x4a7484aau; 0x5cb0a9dcu; 0x76f988dau
       0x983e5152u; 0xa831c66du; 0xb00327c8u; 0xbf597fc7u; 0xc6e00bf3u; 0xd5a79147u; 0x06ca6351u; 0x14292967u
       0x27b70a85u; 0x2e1b2138u; 0x4d2c6dfcu; 0x53380d13u; 0x650a7354u; 0x766a0abbu; 0x81c2c92eu; 0x92722c85u
       0xa2bfe8a1u; 0xa81a664bu; 0xc24b8b70u; 0xc76c51a3u; 0xd192e819u; 0xd6990624u; 0xf40e3585u; 0x106aa070u
       0x19a4c116u; 0x1e376c08u; 0x2748774cu; 0x34b0bcb5u; 0x391c0cb3u; 0x4ed8aa4au; 0x5b9cca4fu; 0x682e6ff3u
       0x748f82eeu; 0x78a5636fu; 0x84c87814u; 0x8cc70208u; 0x90befffau; 0xa4506cebu; 0xbef9a3f7u; 0xc67178f2u |]

let private rotr32 (x: uint32) (n: int) : uint32 = (x >>> n) ||| (x <<< (32 - n))

let private computeSha256 (data: byte[]) : byte[] =
    let bitLen = uint64 data.Length * 8UL
    let padLen = ((data.Length + 9 + 63) / 64) * 64
    let msg = Array.zeroCreate<byte> padLen
    for i = 0 to data.Length - 1 do msg.[i] <- data.[i]
    msg.[data.Length] <- 0x80uy
    for i = 0 to 7 do msg.[padLen - 1 - i] <- byte ((bitLen >>> (i * 8)) &&& 0xFFUL)
    let mutable h0 = 0x6a09e667u
    let mutable h1 = 0xbb67ae85u
    let mutable h2 = 0x3c6ef372u
    let mutable h3 = 0xa54ff53au
    let mutable h4 = 0x510e527fu
    let mutable h5 = 0x9b05688cu
    let mutable h6 = 0x1f83d9abu
    let mutable h7 = 0x5be0cd19u
    let w = Array.zeroCreate<uint32> 64
    let mutable off = 0
    while off < padLen do
        for i = 0 to 15 do
            let b = off + i * 4
            w.[i] <- (uint32 msg.[b] <<< 24) ||| (uint32 msg.[b+1] <<< 16) ||| (uint32 msg.[b+2] <<< 8) ||| uint32 msg.[b+3]
        for i = 16 to 63 do
            let s0 = rotr32 w.[i-15] 7 ^^^ rotr32 w.[i-15] 18 ^^^ (w.[i-15] >>> 3)
            let s1 = rotr32 w.[i-2] 17 ^^^ rotr32 w.[i-2] 19 ^^^ (w.[i-2] >>> 10)
            w.[i] <- w.[i-16] + s0 + w.[i-7] + s1
        let mutable a = h0 in let mutable b = h1 in let mutable c = h2 in let mutable d = h3
        let mutable e = h4 in let mutable f = h5 in let mutable g = h6 in let mutable h = h7
        for i = 0 to 63 do
            let S1 = rotr32 e 6 ^^^ rotr32 e 11 ^^^ rotr32 e 25
            let ch = (e &&& f) ^^^ ((~~~e) &&& g)
            let t1 = h + S1 + ch + sha256K.[i] + w.[i]
            let S0 = rotr32 a 2 ^^^ rotr32 a 13 ^^^ rotr32 a 22
            let maj = (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)
            let t2 = S0 + maj
            h <- g; g <- f; f <- e; e <- d + t1
            d <- c; c <- b; b <- a; a <- t1 + t2
        h0 <- h0 + a; h1 <- h1 + b; h2 <- h2 + c; h3 <- h3 + d
        h4 <- h4 + e; h5 <- h5 + f; h6 <- h6 + g; h7 <- h7 + h
        off <- off + 64
    let digest = Array.zeroCreate<byte> 32
    let hs = [| h0; h1; h2; h3; h4; h5; h6; h7 |]
    for i = 0 to 7 do
        let v = hs.[i]
        digest.[i*4]     <- byte (v >>> 24)
        digest.[i*4 + 1] <- byte ((v >>> 16) &&& 0xFFu)
        digest.[i*4 + 2] <- byte ((v >>> 8) &&& 0xFFu)
        digest.[i*4 + 3] <- byte (v &&& 0xFFu)
    digest

/// Wrap raw LLVM bitcode (`BC\xC0\xDE`) in a standard 20-byte Darwin/Metal bitcode wrapper (`0x0B17C0DE`),
/// 16-byte aligned to match Apple's `metallib` slice layout.
let wrapDarwinBitcode (rawBitcode: byte[]) : byte[] =
    let totalAligned = ((20 + rawBitcode.Length) + 15) &&& ~~~15
    let out = Array.zeroCreate<byte> totalAligned
    writeU32LE out 0 MAGIC_LLVM_WRAPPER
    writeU32LE out 4 0u                  // version
    writeU32LE out 8 20u                 // bitcode offset
    writeU32LE out 12 (uint32 rawBitcode.Length)
    writeU32LE out 16 0xFFFFFFFFu        // CPU_TYPE_ANY (-1, exact Apple AIR metallib wrapper)
    for i = 0 to rawBitcode.Length - 1 do
        out.[20 + i] <- rawBitcode.[i]
    out

/// Emit raw LLVM bitcode (`BC\xC0\xDE`) for a `Gpu.Ir.Kernel` without re-running SimtOpt.
let emitBitcodeRaw (kernel: Kernel) : Result<byte[], string> =
    match Validate.kernel kernel with
    | Error e -> Error ("AirWriter: invalid input kernel: " + e)
    | Ok () -> emitKernelBitcodeCore kernel

/// Optimize `kernel` via `SimtOpt.optimizeIr` and emit raw Apple AIR LLVM bitcode (`BC\xC0\xDE`).
let emitBitcode (kernel: Kernel) : Result<byte[], string> =
    match SimtOpt.optimizeIr kernel with
    | Error e -> Error ("AirWriter SimtOpt: " + e)
    | Ok res -> emitBitcodeRaw res.Kernel

let private buildPublicMetaEntry (k: Kernel) : byte[] =
    let body = ByteWriter()
    if k.Stage = Stage.Vertex && not (List.isEmpty k.Inputs) then
        let inps = sortInputsByIndex k.Inputs
        // VATT tag: [count:u16] followed by for each attr: [null-term name][index:u8][flags=0x80:u8]
        let vatt = ByteWriter()
        vatt.Write(uint16 inps.Length)
        for inp in inps do
            writeAscii vatt inp.Name
            vatt.Write 0uy
            vatt.Write(byte (inp.Index &&& 0xFF))
            vatt.Write 0x80uy
        let vattBytes = vatt.ToArray()
        writeAscii body "VATT"
        body.Write(uint16 vattBytes.Length)
        body.Write vattBytes
        // VATY tag: [count:u16] followed by [MTLDataType:u8] per attr
        let vaty = ByteWriter()
        vaty.Write(uint16 inps.Length)
        for inp in inps do
            vaty.Write(irTyMtlDataType inp.Ty)
        let vatyBytes = vaty.ToArray()
        writeAscii body "VATY"
        body.Write(uint16 vatyBytes.Length)
        body.Write vatyBytes
    writeAscii body "ENDT"
    let eb = body.ToArray()
    let out = Array.zeroCreate<byte> (4 + eb.Length)
    writeU32LE out 0 (uint32 (4 + eb.Length))
    for i = 0 to eb.Length - 1 do out.[4 + i] <- eb.[i]
    out

/// Emit a complete Apple `MTLB` `.metallib` container from one or more `Gpu.Ir.Kernel`s
/// (automatically optimizing each kernel through `SimtOpt.optimizeIr`).
let emitMetallibWithOptions (runSimtOpt: bool) (kernels: Kernel list) : Result<byte[], string> =
    let kArr = listToArr kernels
    if kArr.Length = 0 then Error "AirWriter.emitMetallib: empty kernel list"
    else
        let slices = Array.zeroCreate<string * Stage * Kernel * byte[]> kArr.Length
        let mutable err : string option = Option.None
        let mutable i = 0
        while Option.isNone err && i < kArr.Length do
            let k = kArr.[i]
            let bcRes = if runSimtOpt then emitBitcode k else emitBitcodeRaw k
            match bcRes with
            | Error e -> err <- Some e
            | Ok bc ->
                let name = if String.IsNullOrEmpty k.Name then "air_main_" + string i else k.Name
                slices.[i] <- (name, k.Stage, k, wrapDarwinBitcode bc)
            i <- i + 1
        match err with
        | Some e -> Error e
        | Option.None ->
            // Build public metadata, private metadata, and bitcode sections with exact relative offsets
            let pubMetaSec = ByteWriter()
            let privMetaSec = ByteWriter()
            let bcSection = ByteWriter()
            let pubRelOffs = Array.zeroCreate<uint64> slices.Length
            let privRelOffs = Array.zeroCreate<uint64> slices.Length
            let bcRelOffs = Array.zeroCreate<uint64> slices.Length
            let sliceSizes = Array.zeroCreate<uint64> slices.Length
            let sliceHashes = Array.zeroCreate<byte[]> slices.Length
            let emptyPrivEntry = [| 8uy; 0uy; 0uy; 0uy; byte 'E'; byte 'N'; byte 'D'; byte 'T' |]
            for idx = 0 to slices.Length - 1 do
                let _, _, k, wrapped = slices.[idx]
                pubRelOffs.[idx] <- uint64 pubMetaSec.Position
                pubMetaSec.Write(buildPublicMetaEntry k)
                privRelOffs.[idx] <- uint64 privMetaSec.Position
                privMetaSec.Write emptyPrivEntry
                bcRelOffs.[idx] <- uint64 bcSection.Position
                sliceSizes.[idx] <- uint64 wrapped.Length
                sliceHashes.[idx] <- computeSha256 wrapped
                bcSection.Write wrapped
            let pubBytes = pubMetaSec.ToArray()
            let privBytes = privMetaSec.ToArray()
            let bcBytes = bcSection.ToArray()

            // Build function list section (exact Apple MTLB v2.9 tag format)
            let funcList = ByteWriter()
            funcList.Write(uint32 slices.Length)
            for idx = 0 to slices.Length - 1 do
                let name, stage, _, _ = slices.[idx]
                let entryBody = ByteWriter()
                // NAME tag (null-terminated ASCII)
                writeAscii entryBody "NAME"
                entryBody.Write(uint16 (name.Length + 1))
                writeAscii entryBody name
                entryBody.Write 0uy
                // TYPE tag (0=Vertex, 1=Fragment, 2=Kernel)
                writeAscii entryBody "TYPE"
                entryBody.Write 1us
                entryBody.Write(stageByte stage)
                // HASH tag (32-byte SHA-256 of Darwin-wrapped bitcode slice)
                writeAscii entryBody "HASH"
                entryBody.Write 32us
                entryBody.Write sliceHashes.[idx]
                // OFFT tag (24 bytes: pubMetaOff, privMetaOff, bitcodeRelOff)
                writeAscii entryBody "OFFT"
                entryBody.Write 24us
                entryBody.Write(getBytesU64 pubRelOffs.[idx])
                entryBody.Write(getBytesU64 privRelOffs.[idx])
                entryBody.Write(getBytesU64 bcRelOffs.[idx])
                // VERS tag (8 bytes: airMajor=2, airMinor=9, langMajor=4, langMinor=0)
                writeAscii entryBody "VERS"
                entryBody.Write 8us
                entryBody.Write 2us
                entryBody.Write 9us
                entryBody.Write 4us
                entryBody.Write 0us
                // MDSZ tag (8 bytes: bitcode slice size)
                writeAscii entryBody "MDSZ"
                entryBody.Write 8us
                entryBody.Write(getBytesU64 sliceSizes.[idx])
                // ENDT tag
                writeAscii entryBody "ENDT"
                let eb = entryBody.ToArray()
                funcList.Write(uint32 (4 + eb.Length))
                funcList.Write eb
            let flBytes = funcList.ToArray()

            // Extended header tags (UUID + ENDT) between funcList and pubMeta
            let extHdr = ByteWriter()
            let fullHash = computeSha256 bcBytes
            writeAscii extHdr "UUID"
            extHdr.Write 16us
            for k = 0 to 15 do extHdr.Write fullHash.[k]
            writeAscii extHdr "ENDT"
            let extBytes = extHdr.ToArray()

            // Assemble 88-byte Apple MTLB v2.9 header + funcList + extHdr + pubMeta + privMeta + bitcode
            let funcListOff = 88UL
            let funcListSize = uint64 (flBytes.Length - 4) // Apple MTLB excludes the 4-byte funcCount
            let pubMetaOff = funcListOff + uint64 flBytes.Length + uint64 extBytes.Length
            let privMetaOff = pubMetaOff + uint64 pubBytes.Length
            let bitcodeOff = privMetaOff + uint64 privBytes.Length
            let totalSize = bitcodeOff + uint64 bcBytes.Length

            let hdr = Array.zeroCreate<byte> 88
            writeU32LE hdr 0 MAGIC_APPLE_METALLIB
            writeU16LE hdr 4 0x8001us  // macOS 64-bit platform
            writeU16LE hdr 6 2us       // MTLB format version major = 2
            writeU16LE hdr 8 9us       // MTLB format version minor = 9 (AIR 2.9)
            writeU16LE hdr 10 0x8100us // fileType=executable, targetOS=macOS
            writeU16LE hdr 12 27us     // macOS 27
            writeU16LE hdr 14 2us      // macOS .2
            writeU64LE hdr 16 totalSize
            writeU64LE hdr 24 funcListOff
            writeU64LE hdr 32 funcListSize
            writeU64LE hdr 40 pubMetaOff
            writeU64LE hdr 48 (uint64 pubBytes.Length)
            writeU64LE hdr 56 privMetaOff
            writeU64LE hdr 64 (uint64 privBytes.Length)
            writeU64LE hdr 72 bitcodeOff
            writeU64LE hdr 80 (uint64 bcBytes.Length)

            let out = Array.zeroCreate<byte> (int totalSize)
            let mutable pos = 0
            let copySeg (seg: byte[]) =
                for k = 0 to seg.Length - 1 do out.[pos + k] <- seg.[k]
                pos <- pos + seg.Length
            copySeg hdr
            copySeg flBytes
            copySeg extBytes
            copySeg pubBytes
            copySeg privBytes
            copySeg bcBytes
            Ok out

/// Emit a complete Apple `MTLB` `.metallib` container from one or more `Gpu.Ir.Kernel`s
/// (optimized through `SimtOpt.optimizeIr`).
let emitMetallib (kernels: Kernel list) : Result<byte[], string> =
    emitMetallibWithOptions true kernels

/// Emit a complete Apple `MTLB` `.metallib` container for a single `Gpu.Ir.Kernel`.
let emitSingleMetallib (kernel: Kernel) : Result<byte[], string> =
    emitMetallibWithOptions true [ kernel ]

/// Content-addressed cached emission of an Apple `MTLB` `.metallib` container.
let emitSingleMetallibCached (cache: Gpu.ShaderCache.ShaderCache) (optProfile: string) (kernel: Kernel) : Result<byte[], string> =
    cache.GetOrCompileKernel(kernel, "air-mtlb", optProfile, kernel.Name, fun () ->
        emitSingleMetallib kernel)

/// Content-addressed cached emission of raw Apple AIR LLVM bitcode (`BC\xC0\xDE`).
let emitBitcodeCached (cache: Gpu.ShaderCache.ShaderCache) (optProfile: string) (kernel: Kernel) : Result<byte[], string> =
    cache.GetOrCompileKernel(kernel, "air-bc", optProfile, kernel.Name, fun () ->
        emitBitcode kernel)
