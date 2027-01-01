module Gpu.LlvmBitcode

// Pure-F#, freestanding (#if RBT-compatible, zero C++, zero LLVM dependency)
// shared LLVM Bitstream + SSA IR Decoder & Rbt.Compiler.Core Analysis Engine.
//
// Supports dual-era LLVM bitcode:
//   - LLVM 3.7 (DXIL Shader Model 6.x): typed pointers, v1 relative IDs,
//     old/modern metadata, VALUE_SYMTAB names.
//   - LLVM 14..18 (Apple Metal AIR 2.x): typed & opaque pointers, v2 STRTAB_BLOCK,
//     Darwin bitcode wrapper (0x0B17C0DE), METADATA_STRINGS (35), forward refs,
//     fast-math flags, modern CALL/LOAD/STORE/GEP encodings.
//
// Uses Rbt.Compiler.Core directly for CFG analysis, Lengauer-Tarjan dominators,
// post-dominators, natural loops, Cytron alloca->SSA promotion (mem2reg),
// sparse constant propagation, and SSA dead-code elimination.

open System
open System.Collections.Generic
open Rbt.Compiler.Core
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.SimtOpt

// =============================================================================
// 1. Constants: Block IDs, Record Codes, Opcodes
// =============================================================================

[<Literal>]
let private BlockInfoId = 0
[<Literal>]
let private ModuleBlockId = 8
[<Literal>]
let private ParamAttrBlockId = 9
[<Literal>]
let private ParamAttrGroupBlockId = 10
[<Literal>]
let private ConstantsBlockId = 11
[<Literal>]
let private FunctionBlockId = 12
[<Literal>]
let private IdentificationBlockId = 13
[<Literal>]
let private ValueSymtabBlockId = 14
[<Literal>]
let private MetadataBlockId = 15
[<Literal>]
let private MetadataAttachmentBlockId = 16
[<Literal>]
let private TypeBlockNewId = 17
[<Literal>]
let private MetadataKindBlockId = 22
[<Literal>]
let private StrtabBlockId = 23
[<Literal>]
let private SymtabBlockId = 25

// LLVM binary opcodes (FUNC_CODE_INST_BINOP)
[<Literal>]
let BinOpAdd  = 0
[<Literal>]
let BinOpSub  = 1
[<Literal>]
let BinOpMul  = 2
[<Literal>]
let BinOpUDiv = 3
[<Literal>]
let BinOpSDiv = 4
[<Literal>]
let BinOpURem = 5
[<Literal>]
let BinOpSRem = 6
[<Literal>]
let BinOpShl  = 7
[<Literal>]
let BinOpLShr = 8
[<Literal>]
let BinOpAShr = 9
[<Literal>]
let BinOpAnd  = 10
[<Literal>]
let BinOpOr   = 11
[<Literal>]
let BinOpXor  = 12

// LLVM cast opcodes (FUNC_CODE_INST_CAST)
[<Literal>]
let CastTrunc         = 0
[<Literal>]
let CastZExt          = 1
[<Literal>]
let CastSExt          = 2
[<Literal>]
let CastFPToUI        = 3
[<Literal>]
let CastFPToSI        = 4
[<Literal>]
let CastUIToFP        = 5
[<Literal>]
let CastSIToFP        = 6
[<Literal>]
let CastFPTrunc       = 7
[<Literal>]
let CastFPExt         = 8
[<Literal>]
let CastPtrToInt      = 9
[<Literal>]
let CastIntToPtr      = 10
[<Literal>]
let CastBitCast       = 11
[<Literal>]
let CastAddrSpaceCast = 12

// LLVM ICmp predicates (32..41)
[<Literal>]
let ICmpEQ  = 32
[<Literal>]
let ICmpNE  = 33
[<Literal>]
let ICmpUGT = 34
[<Literal>]
let ICmpUGE = 35
[<Literal>]
let ICmpULT = 36
[<Literal>]
let ICmpULE = 37
[<Literal>]
let ICmpSGT = 38
[<Literal>]
let ICmpSGE = 39
[<Literal>]
let ICmpSLT = 40
[<Literal>]
let ICmpSLE = 41

// LLVM FCmp predicates (0..15)
[<Literal>]
let FCmpFalse = 0
[<Literal>]
let FCmpOEQ   = 1
[<Literal>]
let FCmpOGT   = 2
[<Literal>]
let FCmpOGE   = 3
[<Literal>]
let FCmpOLT   = 4
[<Literal>]
let FCmpOLE   = 5
[<Literal>]
let FCmpONE   = 6
[<Literal>]
let FCmpORD   = 7
[<Literal>]
let FCmpUNO   = 8
[<Literal>]
let FCmpUEQ   = 9
[<Literal>]
let FCmpUGT   = 10
[<Literal>]
let FCmpUGE   = 11
[<Literal>]
let FCmpULT   = 12
[<Literal>]
let FCmpULE   = 13
[<Literal>]
let FCmpUNE   = 14
[<Literal>]
let FCmpTrue  = 15

// LLVM AtomicRMW binops
[<Literal>]
let RmwXchg = 0
[<Literal>]
let RmwAdd  = 1
[<Literal>]
let RmwSub  = 2
[<Literal>]
let RmwAnd  = 3
[<Literal>]
let RmwNand = 4
[<Literal>]
let RmwOr   = 5
[<Literal>]
let RmwXor  = 6
[<Literal>]
let RmwMax  = 7
[<Literal>]
let RmwMin  = 8
[<Literal>]
let RmwUMax = 9
[<Literal>]
let RmwUMin = 10

// =============================================================================
// 2. Bitstream Low-Level Reader
// =============================================================================

let private char6Table = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._"

type private BitCursor(data: byte[], startByte: int, endByte: int) =
    let baseBit = startByte * 8
    let mutable bitPos = startByte * 8
    let mutable endBit = endByte * 8

    member _.BitPos with get() = bitPos and set v = bitPos <- v
    member _.EndBit with get() = endBit and set v = endBit <- v
    member _.AtEnd = bitPos >= endBit
    member _.Data = data

    member _.ReadBits(n: int) : uint64 =
        if n <= 0 then 0UL
        else
            let mutable v = 0UL
            let mutable shift = 0
            let mutable rem = n
            while rem > 0 do
                let byteIdx = bitPos >>> 3
                let bitOff = bitPos &&& 7
                let avail = 8 - bitOff
                let take = if rem < avail then rem else avail
                let b = if byteIdx >= 0 && byteIdx < data.Length then uint64 data.[byteIdx] else 0UL
                let mask = (1UL <<< take) - 1UL
                v <- v ||| (((b >>> bitOff) &&& mask) <<< shift)
                bitPos <- bitPos + take
                shift <- shift + take
                rem <- rem - take
            v

    member this.ReadVbr(width: int) : uint64 =
        if width <= 1 then 0UL
        else
            let mutable v = 0UL
            let mutable shift = 0
            let contBit = 1UL <<< (width - 1)
            let mask = contBit - 1UL
            let mutable more = true
            let mutable iters = 0
            while more && iters < 16 do
                let piece = this.ReadBits(width)
                v <- v ||| ((piece &&& mask) <<< shift)
                if (piece &&& contBit) = 0UL then
                    more <- false
                else
                    shift <- shift + (width - 1)
                iters <- iters + 1
            v

    member _.Align32() =
        let r = (bitPos - baseBit) &&& 31
        if r <> 0 then bitPos <- bitPos + (32 - r)

    member this.ReadBlob() : byte[] =
        let len = int (this.ReadVbr(6))
        this.Align32()
        let byteOff = bitPos >>> 3
        let actual =
            if byteOff < 0 || byteOff >= data.Length then 0
            elif byteOff + len > data.Length then data.Length - byteOff
            else len
        let out = Array.zeroCreate<byte> actual
        for i = 0 to actual - 1 do
            out.[i] <- data.[byteOff + i]
        bitPos <- bitPos + len * 8
        this.Align32()
        out

let private decodeSignRotated (v: uint64) : int64 =
    if (v &&& 1UL) = 0UL then
        int64 (v >>> 1)
    elif v = 1UL then
        System.Int64.MinValue
    else
        -(int64 (v >>> 1))

type private AbbrevOp =
    | AbLit of uint64
    | AbFixed of int
    | AbVbr of int
    | AbArray
    | AbChar6
    | AbBlob

type private BsEvent =
    | BsRecord of code: int * ops: uint64[] * blob: byte[] option
    | BsSubBlock of blockId: int * events: BsEvent[]

let private parseBitstream (bytes: byte[]) (sliceStart: int) (sliceLen: int) : Result<BsEvent[], string> =
    if sliceStart < 0 || sliceLen < 4 || sliceStart + sliceLen > bytes.Length then
        Error "LLVM bitcode slice out of bounds"
    else
        let mutable bcStart = sliceStart
        let mutable bcEnd = sliceStart + sliceLen
        // Check optional 20-byte Darwin / Metal bitcode wrapper (0x0B17C0DE LE = DE C0 17 0B)
        if bcEnd - bcStart >= 20 && readU32LE bytes bcStart = 0x0B17C0DEu then
            let innerOff = int (readU32LE bytes (bcStart + 8))
            let innerSize = int (readU32LE bytes (bcStart + 12))
            if innerOff < 20 || innerSize < 4 || bcStart + innerOff + innerSize > bcEnd then
                bcStart <- bcStart + innerOff
            else
                bcStart <- bcStart + innerOff
                bcEnd <- bcStart + innerSize

        if bcEnd - bcStart < 4 ||
           bytes.[bcStart] <> 0x42uy || bytes.[bcStart + 1] <> 0x43uy ||
           bytes.[bcStart + 2] <> 0xC0uy || bytes.[bcStart + 3] <> 0xDEuy then
            Error "Invalid LLVM bitcode magic (expected BC\\xC0\\xDE)"
        else
            let cur = BitCursor(bytes, bcStart + 4, bcEnd)
            let blockInfoAbbrevs = Dictionary<int, ResizeArray<AbbrevOp[]>>()

            let getBlockInfoAbbrevs (bid: int) =
                match blockInfoAbbrevs.TryGetValue bid with
                | true, xs -> xs
                | _ ->
                    let xs = ResizeArray<AbbrevOp[]>()
                    blockInfoAbbrevs.[bid] <- xs
                    xs

            let readScalarOp (op: AbbrevOp) : uint64 =
                match op with
                | AbLit v -> v
                | AbFixed w -> cur.ReadBits(w)
                | AbVbr w -> cur.ReadVbr(w)
                | AbChar6 ->
                    let idx = int (cur.ReadBits(6))
                    uint64 (int char6Table.[idx &&& 63])
                | AbArray | AbBlob -> 0UL

            let rec readBlock (blockId: int) (abbrevWidth: int) (depth: int) : BsEvent[] =
                if depth > 64 then [||]
                else
                    let abbrevs = ResizeArray<AbbrevOp[]>()
                    match blockInfoAbbrevs.TryGetValue blockId with
                    | true, biList ->
                        for i = 0 to biList.Count - 1 do abbrevs.Add(biList.[i])
                    | _ -> ()
                    let events = ResizeArray<BsEvent>()
                    let mutable curBiBlockId = -1
                    let mutable doneBlock = false
                    while not doneBlock && not cur.AtEnd do
                        let entryId = int (cur.ReadBits(abbrevWidth))
                        match entryId with
                        | 0 -> // END_BLOCK
                            cur.Align32()
                            doneBlock <- true
                        | 1 -> // ENTER_SUBBLOCK
                            let subBid = int (cur.ReadVbr(8))
                            let subAw = int (cur.ReadVbr(4))
                            cur.Align32()
                            let subWords = int (cur.ReadBits(32))
                            let subEnd = cur.BitPos + subWords * 32
                            let savedEnd = cur.EndBit
                            let clampedEnd = if subEnd < savedEnd then subEnd else savedEnd
                            cur.EndBit <- clampedEnd
                            let subEvents = readBlock subBid subAw (depth + 1)
                            cur.BitPos <- clampedEnd
                            cur.EndBit <- savedEnd
                            events.Add(BsSubBlock(subBid, subEvents))
                        | 2 -> // DEFINE_ABBREV
                            let numOps = int (cur.ReadVbr(5))
                            let ops = Array.zeroCreate<AbbrevOp> numOps
                            for i = 0 to numOps - 1 do
                                let isLit = cur.ReadBits(1)
                                if isLit <> 0UL then
                                    ops.[i] <- AbLit(cur.ReadVbr(8))
                                else
                                    let enc = int (cur.ReadBits(3))
                                    match enc with
                                    | 1 -> ops.[i] <- AbFixed(int (cur.ReadVbr(5)))
                                    | 2 -> ops.[i] <- AbVbr(int (cur.ReadVbr(5)))
                                    | 3 -> ops.[i] <- AbArray
                                    | 4 -> ops.[i] <- AbChar6
                                    | 5 -> ops.[i] <- AbBlob
                                    | _ -> ops.[i] <- AbLit 0UL
                            if blockId = BlockInfoId && curBiBlockId >= 0 then
                                (getBlockInfoAbbrevs curBiBlockId).Add(ops)
                            else
                                abbrevs.Add(ops)
                        | 3 -> // UNABBREV_RECORD
                            let code = int (cur.ReadVbr(6))
                            let numOps = int (cur.ReadVbr(6))
                            let ops = Array.zeroCreate<uint64> numOps
                            for i = 0 to numOps - 1 do ops.[i] <- cur.ReadVbr(6)
                            if blockId = BlockInfoId && code = 1 && ops.Length > 0 then
                                curBiBlockId <- int ops.[0]
                            events.Add(BsRecord(code, ops, None))
                        | _ ->
                            let abIdx = entryId - 4
                            if abIdx >= 0 && abIdx < abbrevs.Count then
                                let ab = abbrevs.[abIdx]
                                let vals = ResizeArray<uint64>()
                                let mutable blobOpt : byte[] option = None
                                let mutable i = 0
                                while i < ab.Length do
                                    match ab.[i] with
                                    | AbArray ->
                                        let cnt = int (cur.ReadVbr(6))
                                        if i + 1 < ab.Length then
                                            let eltOp = ab.[i + 1]
                                            i <- i + 1
                                            for _ = 0 to cnt - 1 do
                                                vals.Add(readScalarOp eltOp)
                                    | AbBlob ->
                                        blobOpt <- Some (cur.ReadBlob())
                                    | op ->
                                        vals.Add(readScalarOp op)
                                    i <- i + 1
                                if vals.Count > 0 then
                                    let code = int vals.[0]
                                    let ops = Array.init (vals.Count - 1) (fun k -> vals.[k + 1])
                                    if blockId = BlockInfoId && code = 1 && ops.Length > 0 then
                                        curBiBlockId <- int ops.[0]
                                    events.Add(BsRecord(code, ops, blobOpt))
                            else
                                doneBlock <- true
                    events.ToArray()

            Ok (readBlock -1 2 0)

// =============================================================================
// 3. Decoded LLVM IR Types, Constants, Metadata, Instructions, Module
// =============================================================================

type LlvmTy =
    | TyVoid
    | TyHalf
    | TyBFloat
    | TyFloat
    | TyDouble
    | TyInt of bits: int
    | TyLabel
    | TyMetadata
    | TyToken
    | TyOpaque
    | TyPtr of pointee: LlvmTy option * addrSpace: int
    | TyVec of count: int * elem: LlvmTy
    | TyArray of count: int * elem: LlvmTy
    | TyStruct of name: string * isPacked: bool * fields: LlvmTy[]
    | TyFunc of ret: LlvmTy * paramTys: LlvmTy[] * isVarArg: bool

let rec byteSizeOf (ty: LlvmTy) : int =
    match ty with
    | TyVoid | TyLabel | TyMetadata | TyToken | TyOpaque | TyFunc _ -> 0
    | TyHalf | TyBFloat -> 2
    | TyFloat -> 4
    | TyDouble -> 8
    | TyInt bits ->
        if bits <= 8 then 1
        elif bits <= 16 then 2
        elif bits <= 32 then 4
        else 8
    | TyPtr _ -> 8
    | TyVec (n, e) ->
        let esz = byteSizeOf e
        if n = 3 then esz * 4 else esz * n
    | TyArray (n, e) -> n * byteSizeOf e
    | TyStruct (_, isPacked, fields) ->
        let mutable off = 0
        for i = 0 to fields.Length - 1 do
            let fsz = byteSizeOf fields.[i]
            let fa = if isPacked then 1 else alignOf fields.[i]
            if fa > 1 && (off % fa) <> 0 then off <- off + (fa - (off % fa))
            off <- off + fsz
        let sa = if isPacked then 1 else alignOf ty
        if sa > 1 && (off % sa) <> 0 then off <- off + (sa - (off % sa))
        off

and alignOf (ty: LlvmTy) : int =
    match ty with
    | TyHalf | TyBFloat -> 2
    | TyFloat -> 4
    | TyDouble -> 8
    | TyInt bits ->
        if bits <= 8 then 1
        elif bits <= 16 then 2
        elif bits <= 32 then 4
        else 8
    | TyPtr _ -> 8
    | TyVec (n, e) ->
        let esz = byteSizeOf e
        if n = 3 then esz * 4 else esz * n
    | TyArray (_, e) -> alignOf e
    | TyStruct (_, isPacked, fields) ->
        if isPacked then 1
        else
            let mutable m = 1
            for i = 0 to fields.Length - 1 do
                let a = alignOf fields.[i]
                if a > m then m <- a
            m
    | _ -> 1

let structFieldOffset (ty: LlvmTy) (fieldIdx: int) : int * LlvmTy =
    match ty with
    | TyStruct (_, isPacked, fields) ->
        let mutable off = 0
        let limit = if fieldIdx < fields.Length then fieldIdx else fields.Length - 1
        for i = 0 to limit do
            let fa = if isPacked then 1 else alignOf fields.[i]
            if fa > 1 && (off % fa) <> 0 then off <- off + (fa - (off % fa))
            if i < limit then off <- off + byteSizeOf fields.[i]
        if fieldIdx >= 0 && fieldIdx < fields.Length then off, fields.[fieldIdx]
        else off, TyVoid
    | TyArray (_, elem) -> fieldIdx * byteSizeOf elem, elem
    | TyVec (_, elem) -> fieldIdx * byteSizeOf elem, elem
    | _ -> 0, ty

type LlvmConst =
    | CZero of LlvmTy
    | CUndef of LlvmTy
    | CPoison of LlvmTy
    | CInt of bits: int * value: int64
    | CFloat32 of float32
    | CFloat64 of float
    | CAggregate of LlvmTy * int[]
    | CDataVec of LlvmTy * uint64[]
    | CString of string
    | CExprBinOp of op: int * lhs: int * rhs: int
    | CExprCast of op: int * src: int * dstTy: LlvmTy
    | CExprGep of elemTy: LlvmTy * baseVal: int * indices: int[]

type LlvmMd =
    | MdNull
    | MdString of string
    | MdValue of ty: LlvmTy * valId: int
    | MdNode of int[]            // 0-based resolved MD indices (-1 = null)
    | MdDistinctNode of int[]    // 0-based resolved MD indices (-1 = null)

type LlvmGlobal =
    { ValueId: int
      mutable Name: string
      ValueTy: LlvmTy
      AddrSpace: int
      IsConst: bool
      InitValId: int }

type LlvmInstrOp =
    | IBinOp of op: int * lhs: int * rhs: int * flags: int
    | IUnOp of op: int * src: int * flags: int
    | ICast of op: int * src: int * dstTy: LlvmTy
    | ICmp of isFloat: bool * pred: int * lhs: int * rhs: int
    | ISelect of cond: int * trueVal: int * falseVal: int
    | IExtractElt of vec: int * idx: int
    | IInsertElt of vec: int * elt: int * idx: int
    | IShuffleVec of v1: int * v2: int * maskValId: int
    | IExtractVal of agg: int * indices: int[]
    | IInsertVal of agg: int * elt: int * indices: int[]
    | IAlloca of elemTy: LlvmTy * countVal: int option * align: int
    | ILoad of ptrVal: int * elemTy: LlvmTy * align: int * isVolatile: bool
    | IStore of ptrVal: int * valId: int * align: int * isVolatile: bool
    | IGep of inbounds: bool * sourceElemTy: LlvmTy * basePtr: int * indices: int[]
    | IAtomicRmw of binOp: int * ptrVal: int * valId: int
    | ICmpXchg of ptrVal: int * cmpVal: int * newVal: int
    | IFence
    | ICall of calleeValId: int * fnTy: LlvmTy option * args: int[]
    | IPhi of ty: LlvmTy * incoming: (int * int)[]
    | IRet of valOpt: int option
    | IBr of targetBB: int
    | ICondBr of condVal: int * trueBB: int * falseBB: int
    | ISwitch of condVal: int * defaultBB: int * cases: (int64 * int)[]
    | IUnreachable

type LlvmInstr =
    { Index: int
      ResultValId: int        // -1 for void / terminator instructions
      ResultTy: LlvmTy
      Op: LlvmInstrOp }

type LlvmBasicBlock =
    { Index: int
      Instrs: LlvmInstr[] }

type LlvmValueDef =
    | VGlobal of int
    | VFunc of int
    | VConst of LlvmConst
    | VParam of paramIdx: int * ty: LlvmTy
    | VInstr of ty: LlvmTy
    | VForward of ty: LlvmTy

type LlvmFunction =
    { ValueId: int
      mutable Name: string
      RetTy: LlvmTy
      ParamTys: LlvmTy[]
      IsProto: bool
      mutable Blocks: LlvmBasicBlock[]
      mutable Values: LlvmValueDef[]
      mutable ValueNames: Dictionary<int, string>
      mutable TotalInstrs: int }

type LlvmModule =
    { Version: int
      Triple: string
      DataLayout: string
      Ident: string
      Types: LlvmTy[]
      Globals: LlvmGlobal[]
      Functions: LlvmFunction[]
      ModuleValues: LlvmValueDef[]
      Metadata: LlvmMd[]
      NamedMetadata: Dictionary<string, int[]> }

// =============================================================================
// 4. Bitstream -> LlvmModule Decoder
// =============================================================================

let private opsToAscii (ops: uint64[]) (startIdx: int) : string =
    let len = ops.Length - startIdx
    if len <= 0 then ""
    else
        let chars = Array.zeroCreate<char> len
        for i = 0 to len - 1 do
            chars.[i] <- char (int (ops.[startIdx + i] &&& 0xFFUL))
        String(chars)

let private bytesToAscii (bs: byte[]) (off: int) (len: int) : string =
    if off < 0 || len <= 0 || off >= bs.Length then ""
    else
        let n = if off + len > bs.Length then bs.Length - off else len
        let chars = Array.zeroCreate<char> n
        for i = 0 to n - 1 do chars.[i] <- char bs.[off + i]
        String(chars)

let private unwrapPtrPointee (ty: LlvmTy) : LlvmTy =
    match ty with
    | TyPtr (Some p, _) -> p
    | _ -> ty

let private valueDefTy (v: LlvmValueDef) (globals: LlvmGlobal[]) (funcs: LlvmFunction[]) : LlvmTy =
    match v with
    | VGlobal gi ->
        if gi >= 0 && gi < globals.Length then
            TyPtr(Some globals.[gi].ValueTy, globals.[gi].AddrSpace)
        else TyPtr(None, 0)
    | VFunc fi ->
        if fi >= 0 && fi < funcs.Length then
            TyPtr(Some (TyFunc(funcs.[fi].RetTy, funcs.[fi].ParamTys, false)), 0)
        else TyPtr(None, 0)
    | VConst c ->
        match c with
        | CZero t | CUndef t | CPoison t | CAggregate(t, _) | CDataVec(t, _) -> t
        | CInt(b, _) -> TyInt b
        | CFloat32 _ -> TyFloat
        | CFloat64 _ -> TyDouble
        | CString s -> TyArray(s.Length, TyInt 8)
        | CExprCast(_, _, dt) -> dt
        | CExprGep(et, _, _) -> TyPtr(Some et, 0)
        | CExprBinOp _ -> TyInt 32
    | VParam(_, t) | VInstr t | VForward t -> t

let private parseConstantsBlock
    (events: BsEvent[])
    (types: LlvmTy[])
    (values: ResizeArray<LlvmValueDef>) =
    let getTy (idx: int) = if idx >= 0 && idx < types.Length then types.[idx] else TyVoid
    let mutable curTy = TyVoid
    for ev in events do
        match ev with
        | BsRecord(code, ops, _) ->
            match code with
            | 1 -> // CST_CODE_SETTYPE
                if ops.Length > 0 then curTy <- getTy (int ops.[0])
            | 2 -> // CST_CODE_NULL
                values.Add(VConst(CZero curTy))
            | 3 -> // CST_CODE_UNDEF
                values.Add(VConst(CUndef curTy))
            | 4 -> // CST_CODE_INTEGER
                let v = if ops.Length > 0 then decodeSignRotated ops.[0] else 0L
                let bits = match curTy with TyInt b -> b | _ -> 32
                values.Add(VConst(CInt(bits, v)))
            | 5 -> // CST_CODE_WIDE_INTEGER
                let v = if ops.Length > 0 then decodeSignRotated ops.[0] else 0L
                let bits = match curTy with TyInt b -> b | _ -> 64
                values.Add(VConst(CInt(bits, v)))
            | 6 -> // CST_CODE_FLOAT
                let raw = if ops.Length > 0 then ops.[0] else 0UL
                match curTy with
                | TyHalf -> values.Add(VConst(CFloat32(f16BitsToF32 (uint16 raw))))
                | TyBFloat -> values.Add(VConst(CFloat32(bf16BitsToF32 (uint16 raw))))
                | TyFloat -> values.Add(VConst(CFloat32(uint32BitsToSingle (uint32 raw))))
                | TyDouble -> values.Add(VConst(CFloat64(uint64BitsToDouble raw)))
                | _ -> values.Add(VConst(CFloat32(uint32BitsToSingle (uint32 raw))))
            | 7 -> // CST_CODE_AGGREGATE
                let ids = Array.init ops.Length (fun i -> int ops.[i])
                values.Add(VConst(CAggregate(curTy, ids)))
            | 8 -> // CST_CODE_STRING
                values.Add(VConst(CString(opsToAscii ops 0)))
            | 9 -> // CST_CODE_CSTRING
                values.Add(VConst(CString(opsToAscii ops 0 + "\000")))
            | 10 -> // CST_CODE_CE_BINOP
                let op = if ops.Length > 0 then int ops.[0] else 0
                let a = if ops.Length > 1 then int ops.[1] else 0
                let b = if ops.Length > 2 then int ops.[2] else 0
                values.Add(VConst(CExprBinOp(op, a, b)))
            | 11 -> // CST_CODE_CE_CAST
                let op = if ops.Length > 0 then int ops.[0] else 0
                let src = if ops.Length > 2 then int ops.[2] else 0
                values.Add(VConst(CExprCast(op, src, curTy)))
            | 12 | 20 | 21 -> // CST_CODE_CE_GEP / INBOUNDS_GEP / GEP_WITH_INRANGE
                // Ops vary between LLVM 3.7 (no explicit elemTy) and modern (explicit elemTy)
                let mutable pos = 0
                let mutable elemTy = curTy
                if code = 21 && ops.Length > 0 then pos <- pos + 1 // inrange index
                if ops.Length - pos >= 3 && (ops.Length - pos) % 2 = 1 then
                    elemTy <- getTy (int ops.[pos])
                    pos <- pos + 1
                let baseVal = if pos + 1 < ops.Length then int ops.[pos + 1] else 0
                pos <- pos + 2
                let idxList = ResizeArray<int>()
                while pos + 1 < ops.Length do
                    idxList.Add(int ops.[pos + 1])
                    pos <- pos + 2
                values.Add(VConst(CExprGep(elemTy, baseVal, idxList.ToArray())))
            | 22 -> // CST_CODE_DATA
                values.Add(VConst(CDataVec(curTy, ops)))
            | 25 -> // CST_CODE_POISON
                values.Add(VConst(CPoison curTy))
            | _ ->
                values.Add(VConst(CUndef curTy))
        | BsSubBlock _ -> ()

let private parseMetadataBlock
    (events: BsEvent[])
    (types: LlvmTy[])
    (mds: ResizeArray<LlvmMd>)
    (namedMds: Dictionary<string, int[]>) =
    let getTy (idx: int) = if idx >= 0 && idx < types.Length then types.[idx] else TyVoid
    let mutable pendingName = ""
    for ev in events do
        match ev with
        | BsRecord(code, ops, blobOpt) ->
            match code with
            | 1 -> // METADATA_STRING_OLD
                mds.Add(MdString(opsToAscii ops 0))
            | 2 -> // METADATA_VALUE
                let ty = if ops.Length > 0 then getTy (int ops.[0]) else TyVoid
                let vid = if ops.Length > 1 then int ops.[1] else 0
                mds.Add(MdValue(ty, vid))
            | 3 -> // METADATA_NODE (1-based MD refs: 0 = null, k = k-1)
                let refs = Array.init ops.Length (fun i -> int ops.[i] - 1)
                mds.Add(MdNode refs)
            | 4 -> // METADATA_NAME (does not allocate MD slot)
                pendingName <- opsToAscii ops 0
            | 6 -> // METADATA_OLD_NODE (pairs of ty, val)
                let cnt = ops.Length / 2
                let refs = Array.zeroCreate<int> cnt
                for i = 0 to cnt - 1 do refs.[i] <- int ops.[i * 2 + 1]
                mds.Add(MdNode refs)
            | 9 -> // METADATA_DISTINCT_NODE
                let refs = Array.init ops.Length (fun i -> int ops.[i] - 1)
                mds.Add(MdDistinctNode refs)
            | 10 -> // METADATA_NAMED_NODE (0-based MD refs!)
                let refs = Array.init ops.Length (fun i -> int ops.[i])
                namedMds.[pendingName] <- refs
                pendingName <- ""
            | 35 -> // METADATA_STRINGS (modern packed string table: [count, offsetToStrings, blob])
                if ops.Length >= 2 then
                    let count = int ops.[0]
                    let strOff = int ops.[1]
                    match blobOpt with
                    | Some blob ->
                        let bc = BitCursor(blob, 0, if strOff <= blob.Length then strOff else blob.Length)
                        let mutable sPos = strOff
                        for _ = 0 to count - 1 do
                            let slen = int (bc.ReadVbr(6))
                            let s = bytesToAscii blob sPos slen
                            sPos <- sPos + slen
                            mds.Add(MdString s)
                    | None -> ()
            | 7 | 11 | 38 | 39 | 40 ->
                // METADATA_ATTACHMENT, GLOBAL_DECL_ATTACHMENT, INDEX_OFFSET, INDEX, STRINGS_END
                // Do not allocate metadata table slots!
                ()
            | _ ->
                // Debug metadata (DILocation, DISubprogram, etc.) consumes a metadata table slot
                mds.Add(MdNull)
        | BsSubBlock _ -> ()

let private parseTypeBlock (events: BsEvent[]) : LlvmTy[] =
    let raw = ResizeArray<LlvmTy>()
    // Two-pass resolution is avoided by using a mutable array for named structs if recursive;
    // GPU shader structs are acyclic, so direct lookup with placeholder handles forward struct refs.
    let getTy (idx: int) = if idx >= 0 && idx < raw.Count then raw.[idx] else TyOpaque
    let mutable pendingStructName = ""
    for ev in events do
        match ev with
        | BsRecord(code, ops, _) ->
            match code with
            | 1 -> () // TYPE_CODE_NUMENTRY
            | 2 -> raw.Add(TyVoid)
            | 3 -> raw.Add(TyFloat)
            | 4 -> raw.Add(TyDouble)
            | 5 -> raw.Add(TyLabel)
            | 6 -> raw.Add(TyOpaque)
            | 7 -> raw.Add(TyInt(if ops.Length > 0 then int ops.[0] else 32))
            | 8 -> // TYPE_CODE_POINTER
                let pt = if ops.Length > 0 then Some (getTy (int ops.[0])) else None
                let asp = if ops.Length > 1 then int ops.[1] else 0
                raw.Add(TyPtr(pt, asp))
            | 9 -> // TYPE_CODE_FUNCTION_OLD: [vararg, ignored, ret, params...]
                let isVar = ops.Length > 0 && ops.[0] <> 0UL
                let ret = if ops.Length > 2 then getTy (int ops.[2]) else TyVoid
                let pCnt = if ops.Length > 3 then ops.Length - 3 else 0
                let ps = Array.init pCnt (fun i -> getTy (int ops.[3 + i]))
                raw.Add(TyFunc(ret, ps, isVar))
            | 10 -> raw.Add(TyHalf)
            | 11 -> // TYPE_CODE_ARRAY
                let n = if ops.Length > 0 then int ops.[0] else 0
                let elt = if ops.Length > 1 then getTy (int ops.[1]) else TyVoid
                raw.Add(TyArray(n, elt))
            | 12 -> // TYPE_CODE_VECTOR
                let n = if ops.Length > 0 then int ops.[0] else 1
                let elt = if ops.Length > 1 then getTy (int ops.[1]) else TyVoid
                raw.Add(TyVec(n, elt))
            | 16 -> raw.Add(TyMetadata)
            | 18 -> // TYPE_CODE_STRUCT_ANON
                let packed = ops.Length > 0 && ops.[0] <> 0UL
                let fCnt = if ops.Length > 1 then ops.Length - 1 else 0
                let fs = Array.init fCnt (fun i -> getTy (int ops.[1 + i]))
                raw.Add(TyStruct("", packed, fs))
            | 19 -> // TYPE_CODE_STRUCT_NAME (does not allocate type slot)
                pendingStructName <- opsToAscii ops 0
            | 20 -> // TYPE_CODE_STRUCT_NAMED
                let packed = ops.Length > 0 && ops.[0] <> 0UL
                let fCnt = if ops.Length > 1 then ops.Length - 1 else 0
                let fs = Array.init fCnt (fun i -> getTy (int ops.[1 + i]))
                raw.Add(TyStruct(pendingStructName, packed, fs))
                pendingStructName <- ""
            | 21 -> // TYPE_CODE_FUNCTION: [vararg, ret, params...]
                let isVar = ops.Length > 0 && ops.[0] <> 0UL
                let ret = if ops.Length > 1 then getTy (int ops.[1]) else TyVoid
                let pCnt = if ops.Length > 2 then ops.Length - 2 else 0
                let ps = Array.init pCnt (fun i -> getTy (int ops.[2 + i]))
                raw.Add(TyFunc(ret, ps, isVar))
            | 22 -> raw.Add(TyToken)
            | 23 -> raw.Add(TyBFloat)
            | 25 -> // TYPE_CODE_OPAQUE_POINTER (LLVM 15+)
                let asp = if ops.Length > 0 then int ops.[0] else 0
                raw.Add(TyPtr(None, asp))
            | _ -> raw.Add(TyOpaque)
        | BsSubBlock _ -> ()
    raw.ToArray()

let private parseFunctionBlock
    (fn: LlvmFunction)
    (events: BsEvent[])
    (version: int)
    (types: LlvmTy[])
    (globals: LlvmGlobal[])
    (funcs: LlvmFunction[])
    (modValues: ResizeArray<LlvmValueDef>) =
    let getTy (idx: int) = if idx >= 0 && idx < types.Length then types.[idx] else TyVoid
    let values = ResizeArray<LlvmValueDef>(modValues.Count + fn.ParamTys.Length + 64)
    for i = 0 to modValues.Count - 1 do values.Add(modValues.[i])
    for i = 0 to fn.ParamTys.Length - 1 do values.Add(VParam(i, fn.ParamTys.[i]))

    let useRelativeIds = version >= 1
    let mutable nextValueId = values.Count

    let ensureValueSlot (id: int) (ty: LlvmTy) =
        while values.Count <= id do
            values.Add(VForward TyVoid)
        match values.[id] with
        | VForward TyVoid -> values.[id] <- VForward ty
        | _ -> ()

    let getValTy (id: int) : LlvmTy =
        if id >= 0 && id < values.Count then valueDefTy values.[id] globals funcs
        else TyVoid

    let mutable p = 0

    // Decode a value ID operand (relative when version >= 1; if relative delta <= 0,
    // it is a forward reference and the next operand is its explicit type index).
    let readValAndTy (ops: uint64[]) : int * LlvmTy =
        if p >= ops.Length then 0, TyVoid
        else
            let raw = ops.[p]
            p <- p + 1
            if useRelativeIds then
                let rel = int32 (uint32 raw)
                let id = nextValueId - rel
                if rel <= 0 then
                    let ty =
                        if p < ops.Length then
                            let t = getTy (int ops.[p])
                            p <- p + 1
                            t
                        else TyVoid
                    ensureValueSlot id ty
                    id, ty
                else
                    id, getValTy id
            else
                let id = int raw
                if id >= nextValueId then
                    let ty =
                        if p < ops.Length then
                            let t = getTy (int ops.[p])
                            p <- p + 1
                            t
                        else TyVoid
                    ensureValueSlot id ty
                    id, ty
                else
                    id, getValTy id

    let readValWithKnownTy (ops: uint64[]) (expectedTy: LlvmTy) : int =
        if p >= ops.Length then 0
        else
            let raw = ops.[p]
            p <- p + 1
            if useRelativeIds then
                let rel = int32 (uint32 raw)
                let id = nextValueId - rel
                if rel <= 0 then ensureValueSlot id expectedTy
                id
            else
                let id = int raw
                if id >= nextValueId then ensureValueSlot id expectedTy
                id

    let assignInstrValue (ty: LlvmTy) : int =
        let id = nextValueId
        nextValueId <- nextValueId + 1
        while values.Count <= id do values.Add(VForward TyVoid)
        values.[id] <- VInstr ty
        id

    let mutable numBlocks = 1
    let bbList = ResizeArray<ResizeArray<LlvmInstr>>()
    let ensureBlocks (n: int) =
        let count = if n < 1 then 1 else n
        while bbList.Count < count do bbList.Add(ResizeArray<LlvmInstr>())
    ensureBlocks 1

    let mutable curBB = 0
    let mutable totalInstrs = 0

    let emitInstr (resId: int) (resTy: LlvmTy) (op: LlvmInstrOp) (isTerminator: bool) =
        ensureBlocks (curBB + 1)
        let ins = { Index = totalInstrs; ResultValId = resId; ResultTy = resTy; Op = op }
        totalInstrs <- totalInstrs + 1
        bbList.[curBB].Add(ins)
        if isTerminator then curBB <- curBB + 1

    for ev in events do
        match ev with
        | BsSubBlock(subBid, subEvents) ->
            match subBid with
            | ConstantsBlockId ->
                let before = values.Count
                parseConstantsBlock subEvents types values
                let added = values.Count - before
                nextValueId <- nextValueId + added
            | ValueSymtabBlockId ->
                for sev in subEvents do
                    match sev with
                    | BsRecord(1, sops, _) when sops.Length >= 2 ->
                        fn.ValueNames.[int sops.[0]] <- opsToAscii sops 1
                    | _ -> ()
            | _ -> ()
        | BsRecord(code, ops, _) ->
            match code with
            | 1 -> // FUNC_CODE_DECLAREBLOCKS
                if ops.Length > 0 then
                    numBlocks <- int ops.[0]
                    ensureBlocks numBlocks
            | 2 -> // FUNC_CODE_INST_BINOP: [lhs, (lhsTy?), rhs, opcode, (flags?)]
                p <- 0
                let lhs, lty = readValAndTy ops
                let rhs = readValWithKnownTy ops lty
                let binOp = if p < ops.Length then int ops.[p] else 0
                p <- p + 1
                let flags = if p < ops.Length then int ops.[p] else 0
                let resId = assignInstrValue lty
                emitInstr resId lty (IBinOp(binOp, lhs, rhs, flags)) false
            | 3 -> // FUNC_CODE_INST_CAST: [val, (srcTy?), dstTy, castOp]
                p <- 0
                let src, _ = readValAndTy ops
                let dstTy = if p < ops.Length then getTy (int ops.[p]) else TyVoid
                p <- p + 1
                let castOp = if p < ops.Length then int ops.[p] else 0
                let resId = assignInstrValue dstTy
                emitInstr resId dstTy (ICast(castOp, src, dstTy)) false
            | 4 | 30 -> // FUNC_CODE_INST_GEP_OLD / INBOUNDS_GEP_OLD (LLVM 3.7)
                p <- 0
                let basePtr, baseTy = readValAndTy ops
                let elemTy = unwrapPtrPointee baseTy
                let idxs = ResizeArray<int>()
                while p < ops.Length do
                    let iv, _ = readValAndTy ops
                    idxs.Add(iv)
                let mutable curT = elemTy
                for k = 1 to idxs.Count - 1 do
                    match curT with
                    | TyArray(_, e) | TyVec(_, e) -> curT <- e
                    | TyStruct(_, _, fs) ->
                        let fi =
                            match values.[idxs.[k]] with
                            | VConst(CInt(_, v)) -> int v
                            | _ -> 0
                        curT <- if fi >= 0 && fi < fs.Length then fs.[fi] else TyOpaque
                    | _ -> ()
                let asp = match baseTy with TyPtr(_, a) -> a | _ -> 0
                let resTy = TyPtr(Some curT, asp)
                let resId = assignInstrValue resTy
                let isInb = (code = 30)
                emitInstr resId resTy (IGep(isInb, elemTy, basePtr, idxs.ToArray())) false
            | 43 -> // FUNC_CODE_INST_GEP (LLVM 3.8+): [inbounds, srcElemTy, basePtr, idx0, ...]
                if ops.Length >= 3 then
                    let inbounds = ops.[0] <> 0UL
                    let elemTy = getTy (int ops.[1])
                    p <- 2
                    let basePtr, baseTy = readValAndTy ops
                    let idxs = ResizeArray<int>()
                    while p < ops.Length do
                        let iv, _ = readValAndTy ops
                        idxs.Add(iv)
                    let mutable curT = elemTy
                    for k = 1 to idxs.Count - 1 do
                        match curT with
                        | TyArray(_, e) | TyVec(_, e) -> curT <- e
                        | TyStruct(_, _, fs) ->
                            let fi =
                                if idxs.[k] >= 0 && idxs.[k] < values.Count then
                                    match values.[idxs.[k]] with
                                    | VConst(CInt(_, v)) -> int v
                                    | _ -> 0
                                else 0
                            curT <- if fi >= 0 && fi < fs.Length then fs.[fi] else TyOpaque
                        | _ -> ()
                    let asp = match baseTy with TyPtr(_, a) -> a | _ -> 0
                    let resTy = TyPtr(Some curT, asp)
                    let resId = assignInstrValue resTy
                    emitInstr resId resTy (IGep(inbounds, elemTy, basePtr, idxs.ToArray())) false
            | 5 | 29 -> // FUNC_CODE_INST_SELECT / VSELECT: [tVal, (ty?), fVal, cond]
                p <- 0
                let tv, ty = readValAndTy ops
                let fv = readValWithKnownTy ops ty
                let cond, _ = readValAndTy ops
                let resId = assignInstrValue ty
                emitInstr resId ty (ISelect(cond, tv, fv)) false
            | 6 -> // FUNC_CODE_INST_EXTRACTELT: [vec, idx]
                p <- 0
                let vec, vty = readValAndTy ops
                let idx, _ = readValAndTy ops
                let ety = match vty with TyVec(_, e) -> e | _ -> vty
                let resId = assignInstrValue ety
                emitInstr resId ety (IExtractElt(vec, idx)) false
            | 7 -> // FUNC_CODE_INST_INSERTELT: [vec, elt, idx]
                p <- 0
                let vec, vty = readValAndTy ops
                let ety = match vty with TyVec(_, e) -> e | _ -> vty
                let elt = readValWithKnownTy ops ety
                let idx, _ = readValAndTy ops
                let resId = assignInstrValue vty
                emitInstr resId vty (IInsertElt(vec, elt, idx)) false
            | 8 -> // FUNC_CODE_INST_SHUFFLEVEC: [v1, v2, mask]
                p <- 0
                let v1, vty = readValAndTy ops
                let v2 = readValWithKnownTy ops vty
                let maskVal, maskTy = readValAndTy ops
                let ety = match vty with TyVec(_, e) -> e | _ -> vty
                let outN = match maskTy with TyVec(n, _) -> n | _ -> 4
                let resTy = TyVec(outN, ety)
                let resId = assignInstrValue resTy
                emitInstr resId resTy (IShuffleVec(v1, v2, maskVal)) false
            | 9 | 28 -> // FUNC_CODE_INST_CMP / CMP2: [lhs, rhs, pred, (fmf?)]
                p <- 0
                let lhs, lty = readValAndTy ops
                let rhs = readValWithKnownTy ops lty
                let pred = if p < ops.Length then int ops.[p] else 0
                let isFloat =
                    match lty with
                    | TyFloat | TyDouble | TyHalf | TyBFloat -> true
                    | TyVec(_, (TyFloat | TyDouble | TyHalf | TyBFloat)) -> true
                    | _ -> false
                let resTy =
                    match lty with
                    | TyVec(n, _) -> TyVec(n, TyInt 1)
                    | _ -> TyInt 1
                let resId = assignInstrValue resTy
                emitInstr resId resTy (ICmp(isFloat, pred, lhs, rhs)) false
            | 10 -> // FUNC_CODE_INST_RET
                if ops.Length = 0 then
                    emitInstr -1 TyVoid (IRet None) true
                else
                    p <- 0
                    let rv, _ = readValAndTy ops
                    emitInstr -1 TyVoid (IRet (Some rv)) true
            | 11 -> // FUNC_CODE_INST_BR
                if ops.Length = 1 then
                    emitInstr -1 TyVoid (IBr (int ops.[0])) true
                elif ops.Length >= 3 then
                    let tBB = int ops.[0]
                    let fBB = int ops.[1]
                    p <- 2
                    let cond = readValWithKnownTy ops (TyInt 1)
                    emitInstr -1 TyVoid (ICondBr(cond, tBB, fBB)) true
            | 12 -> // FUNC_CODE_INST_SWITCH
                if ops.Length >= 3 then
                    let condTy = getTy (int ops.[0])
                    p <- 1
                    let condVal = readValWithKnownTy ops condTy
                    let defaultBB = int ops.[p]
                    p <- p + 1
                    let cases = ResizeArray<int64 * int>()
                    // Standard (unbundled) switch: pairs of (constValId, targetBB)
                    while p + 1 < ops.Length do
                        let cValId = int ops.[p]
                        let tgtBB = int ops.[p + 1]
                        p <- p + 2
                        let cv =
                            if cValId >= 0 && cValId < values.Count then
                                match values.[cValId] with
                                | VConst(CInt(_, v)) -> v
                                | _ -> int64 cValId
                            else int64 cValId
                        cases.Add(cv, tgtBB)
                    emitInstr -1 TyVoid (ISwitch(condVal, defaultBB, cases.ToArray())) true
            | 15 -> // FUNC_CODE_INST_UNREACHABLE
                emitInstr -1 TyVoid IUnreachable true
            | 16 -> // FUNC_CODE_INST_PHI: [ty, (val_signed_rel, bb)...]
                if ops.Length >= 1 then
                    let ty = getTy (int ops.[0])
                    let pairCnt = (ops.Length - 1) / 2
                    let inc = Array.zeroCreate<int * int> pairCnt
                    for k = 0 to pairCnt - 1 do
                        let rawVal = ops.[1 + k * 2]
                        let bb = int ops.[2 + k * 2]
                        let vid =
                            if useRelativeIds then
                                let delta = int (decodeSignRotated rawVal)
                                nextValueId - delta
                            else
                                int rawVal
                        if vid >= nextValueId then ensureValueSlot vid ty
                        inc.[k] <- (vid, bb)
                    let resId = assignInstrValue ty
                    emitInstr resId ty (IPhi(ty, inc)) false
            | 19 -> // FUNC_CODE_INST_ALLOCA: [ty, sizeTy, sizeVal, alignFlags]
                if ops.Length >= 4 then
                    let rawTy = getTy (int ops.[0])
                    let alignFlags = ops.[3]
                    // LLVM Bitcode uses bit 6 (64) for explicitType (bit 5 is inalloca); accept either for compat
                    let explicitType = (alignFlags &&& ((1UL <<< 5) ||| (1UL <<< 6))) <> 0UL
                    let elemTy = if explicitType then rawTy else unwrapPtrPointee rawTy
                    let resTy = TyPtr(Some elemTy, 0)
                    let align = int (alignFlags &&& 0x1FUL)
                    let resId = assignInstrValue resTy
                    emitInstr resId resTy (IAlloca(elemTy, None, align)) false
            | 20 -> // FUNC_CODE_INST_LOAD: [ptr, (ptrTy?), (explicitResTy?), align, isVol]
                p <- 0
                let ptrVal, ptrTy = readValAndTy ops
                let resTy =
                    if ops.Length - p >= 3 then
                        let t = getTy (int ops.[p])
                        p <- p + 1
                        t
                    else
                        unwrapPtrPointee ptrTy
                let align = if p < ops.Length then int ops.[p] else 0
                p <- p + 1
                let isVol = p < ops.Length && ops.[p] <> 0UL
                let resId = assignInstrValue resTy
                emitInstr resId resTy (ILoad(ptrVal, resTy, align, isVol)) false
            | 24 | 44 -> // FUNC_CODE_INST_STORE_OLD (24) / STORE (44)
                p <- 0
                let ptrVal, ptrTy = readValAndTy ops
                let valId =
                    if code = 44 then
                        let v, _ = readValAndTy ops
                        v
                    else
                        readValWithKnownTy ops (unwrapPtrPointee ptrTy)
                let align = if p < ops.Length then int ops.[p] else 0
                p <- p + 1
                let isVol = p < ops.Length && ops.[p] <> 0UL
                emitInstr -1 TyVoid (IStore(ptrVal, valId, align, isVol)) false
            | 26 -> // FUNC_CODE_INST_EXTRACTVAL: [agg, idx0, ...]
                p <- 0
                let agg, aggTy = readValAndTy ops
                let idxs = Array.init (ops.Length - p) (fun k -> int ops.[p + k])
                let mutable curT = aggTy
                for idx in idxs do
                    match curT with
                    | TyStruct(_, _, fs) -> curT <- if idx >= 0 && idx < fs.Length then fs.[idx] else TyOpaque
                    | TyArray(_, e) | TyVec(_, e) -> curT <- e
                    | _ -> ()
                let resId = assignInstrValue curT
                emitInstr resId curT (IExtractVal(agg, idxs)) false
            | 27 -> // FUNC_CODE_INST_INSERTVAL: [agg, elt, idx0, ...]
                p <- 0
                let agg, aggTy = readValAndTy ops
                let elt, _ = readValAndTy ops
                let idxs = Array.init (ops.Length - p) (fun k -> int ops.[p + k])
                let resId = assignInstrValue aggTy
                emitInstr resId aggTy (IInsertVal(agg, elt, idxs)) false
            | 34 -> // FUNC_CODE_INST_CALL
                if ops.Length >= 3 then
                    p <- 1 // skip paramAttr
                    let ccInfo = ops.[p]
                    p <- p + 1
                    // Bit 17 = hasFastMathFlags (precedes explicit fnTy!)
                    if (ccInfo &&& (1UL <<< 17)) <> 0UL && p < ops.Length then
                        p <- p + 1
                    let explicitFnTy =
                        if (ccInfo &&& (1UL <<< 15)) <> 0UL && p < ops.Length then
                            let t = getTy (int ops.[p])
                            p <- p + 1
                            Some t
                        else None
                    let calleeVal, calleeTy = readValAndTy ops
                    let resolvedFnTy =
                        match explicitFnTy with
                        | Some (TyFunc _ as ft) -> Some ft
                        | _ ->
                            match unwrapPtrPointee calleeTy with
                            | TyFunc _ as ft -> Some ft
                            | _ -> None
                    let paramTys =
                        match resolvedFnTy with
                        | Some (TyFunc(_, pts, _)) -> pts
                        | _ -> [||]
                    let args = ResizeArray<int>()
                    let mutable ai = 0
                    while p < ops.Length do
                        if ai < paramTys.Length then
                            match paramTys.[ai] with
                            | TyMetadata ->
                                // Metadata arg in intrinsic call (e.g. llvm.dbg.*)
                                args.Add(int ops.[p])
                                p <- p + 1
                            | pt ->
                                args.Add(readValWithKnownTy ops pt)
                        else
                            let av, _ = readValAndTy ops
                            args.Add(av)
                        ai <- ai + 1
                    let retTy =
                        match resolvedFnTy with
                        | Some (TyFunc(rt, _, _)) -> rt
                        | _ -> TyVoid
                    let resId =
                        match retTy with
                        | TyVoid -> -1
                        | _ -> assignInstrValue retTy
                    emitInstr resId retTy (ICall(calleeVal, resolvedFnTy, args.ToArray())) false
            | 36 -> // FUNC_CODE_INST_FENCE
                emitInstr -1 TyVoid IFence false
            | 38 | 52 -> // FUNC_CODE_INST_ATOMICRMW_OLD (38) / ATOMICRMW (52)
                p <- 0
                let ptrVal, ptrTy = readValAndTy ops
                let valId, valTy =
                    if code = 52 then readValAndTy ops
                    else
                        let et = unwrapPtrPointee ptrTy
                        readValWithKnownTy ops et, et
                let binOp = if p < ops.Length then int ops.[p] else RmwAdd
                let resId = assignInstrValue valTy
                emitInstr resId valTy (IAtomicRmw(binOp, ptrVal, valId)) false
            | 37 | 46 -> // FUNC_CODE_INST_CMPXCHG_OLD (37) / CMPXCHG (46)
                p <- 0
                let ptrVal, ptrTy = readValAndTy ops
                let cmpVal, valTy =
                    if code = 46 then readValAndTy ops
                    else
                        let et = unwrapPtrPointee ptrTy
                        readValWithKnownTy ops et, et
                let newVal = readValWithKnownTy ops valTy
                let resTy = TyStruct("", false, [| valTy; TyInt 1 |])
                let resId = assignInstrValue resTy
                emitInstr resId resTy (ICmpXchg(ptrVal, cmpVal, newVal)) false
            | 55 -> // FUNC_CODE_INST_UNOP: [val, opcode, (fmf?)]
                p <- 0
                let src, sty = readValAndTy ops
                let uop = if p < ops.Length then int ops.[p] else 0
                p <- p + 1
                let flags = if p < ops.Length then int ops.[p] else 0
                let resId = assignInstrValue sty
                emitInstr resId sty (IUnOp(uop, src, flags)) false
            | _ -> ()

    // Trim trailing empty placeholder blocks beyond declared count
    let finalCount =
        if bbList.Count > numBlocks && bbList.[bbList.Count - 1].Count = 0 then numBlocks
        else bbList.Count
    fn.Blocks <- Array.init finalCount (fun i -> { Index = i; Instrs = bbList.[i].ToArray() })
    fn.Values <- values.ToArray()
    fn.TotalInstrs <- totalInstrs

let parseBitcodeSlice (bytes: byte[]) (offset: int) (length: int) : Result<LlvmModule, string> =
    match parseBitstream bytes offset length with
    | Error e -> Error e
    | Ok topEvents ->
        let mutable strtab : byte[] = [||]
        let mutable ident = ""
        let mutable modEvents : BsEvent[] option = None

        for ev in topEvents do
            match ev with
            | BsSubBlock(IdentificationBlockId, sev) ->
                for e in sev do
                    match e with
                    | BsRecord(1, ops, _) -> ident <- opsToAscii ops 0
                    | _ -> ()
            | BsSubBlock(StrtabBlockId, sev) ->
                for e in sev do
                    match e with
                    | BsRecord(_, _, Some blob) -> strtab <- blob
                    | _ -> ()
            | BsSubBlock(ModuleBlockId, sev) ->
                modEvents <- Some sev
            | _ -> ()

        match modEvents with
        | None -> Error "LLVM bitcode missing MODULE_BLOCK"
        | Some events ->
            let mutable version = 0
            let mutable triple = ""
            let mutable dataLayout = ""
            let mutable types : LlvmTy[] = [||]
            let globals = ResizeArray<LlvmGlobal>()
            let funcs = ResizeArray<LlvmFunction>()
            let modValues = ResizeArray<LlvmValueDef>()
            let mds = ResizeArray<LlvmMd>()
            let namedMds = Dictionary<string, int[]>()
            let funcBodies = ResizeArray<BsEvent[]>()
            let valueSymtab = Dictionary<int, string>()

            let getTy (idx: int) = if idx >= 0 && idx < types.Length then types.[idx] else TyVoid

            // Pass 1 over MODULE_BLOCK: parse version, types, globals, function declarations,
            // constants, metadata, symbol table, and collect FUNCTION_BLOCKs in order.
            for ev in events do
                match ev with
                | BsRecord(code, ops, _) ->
                    match code with
                    | 1 when ops.Length > 0 -> version <- int ops.[0]
                    | 2 -> triple <- opsToAscii ops 0
                    | 3 -> dataLayout <- opsToAscii ops 0
                    | 7 -> // MODULE_CODE_GLOBALVAR
                        let mutable p = 0
                        let name =
                            if version >= 2 && ops.Length >= 2 then
                                let s = bytesToAscii strtab (int ops.[0]) (int ops.[1])
                                p <- 2
                                s
                            else ""
                        let rawTy = if p < ops.Length then getTy (int ops.[p]) else TyVoid
                        p <- p + 1
                        let flags = if p < ops.Length then ops.[p] else 0UL
                        p <- p + 1
                        let initId = if p < ops.Length then int ops.[p] - 1 else -1
                        let isConst = (flags &&& 1UL) <> 0UL
                        let explicitType = (flags &&& 2UL) <> 0UL
                        let addrSpace = int (flags >>> 2)
                        let valTy = if explicitType then rawTy else unwrapPtrPointee rawTy
                        let vid = modValues.Count
                        let gi = globals.Count
                        globals.Add
                            { ValueId = vid
                              Name = name
                              ValueTy = valTy
                              AddrSpace = addrSpace
                              IsConst = isConst
                              InitValId = initId }
                        modValues.Add(VGlobal gi)
                    | 8 -> // MODULE_CODE_FUNCTION
                        let mutable p = 0
                        let name =
                            if version >= 2 && ops.Length >= 2 then
                                let s = bytesToAscii strtab (int ops.[0]) (int ops.[1])
                                p <- 2
                                s
                            else ""
                        let rawTy = if p < ops.Length then getTy (int ops.[p]) else TyVoid
                        p <- p + 1
                        let _cc = if p < ops.Length then int ops.[p] else 0
                        p <- p + 1
                        let isProto = p < ops.Length && ops.[p] <> 0UL
                        let retTy, paramTys =
                            match unwrapPtrPointee rawTy with
                            | TyFunc(rt, pts, _) -> rt, pts
                            | _ -> TyVoid, [||]
                        let vid = modValues.Count
                        let fi = funcs.Count
                        funcs.Add
                            { ValueId = vid
                              Name = name
                              RetTy = retTy
                              ParamTys = paramTys
                              IsProto = isProto
                              Blocks = [||]
                              Values = [||]
                              ValueNames = Dictionary<int, string>()
                              TotalInstrs = 0 }
                        modValues.Add(VFunc fi)
                    | _ -> ()
                | BsSubBlock(subBid, subEvents) ->
                    match subBid with
                    | TypeBlockNewId ->
                        types <- parseTypeBlock subEvents
                    | ConstantsBlockId ->
                        parseConstantsBlock subEvents types modValues
                    | MetadataBlockId ->
                        parseMetadataBlock subEvents types mds namedMds
                    | ValueSymtabBlockId ->
                        for sev in subEvents do
                            match sev with
                            | BsRecord(1, sops, _) when sops.Length >= 2 ->
                                valueSymtab.[int sops.[0]] <- opsToAscii sops 1
                            | BsRecord(3, sops, _) when sops.Length >= 3 ->
                                valueSymtab.[int sops.[0]] <- opsToAscii sops 2
                            | _ -> ()
                    | FunctionBlockId ->
                        funcBodies.Add(subEvents)
                    | _ -> ()

            // Apply VALUE_SYMTAB names (LLVM 3.7 / DXIL)
            for i = 0 to globals.Count - 1 do
                if globals.[i].Name.Length = 0 then
                    match valueSymtab.TryGetValue globals.[i].ValueId with
                    | true, n -> globals.[i].Name <- n
                    | _ -> ()
            for i = 0 to funcs.Count - 1 do
                if funcs.[i].Name.Length = 0 then
                    match valueSymtab.TryGetValue funcs.[i].ValueId with
                    | true, n -> funcs.[i].Name <- n
                    | _ -> ()

            // Decode each non-prototype function body in declaration order
            let globalsArr = globals.ToArray()
            let funcsArr = funcs.ToArray()
            let mutable bodyIdx = 0
            for i = 0 to funcsArr.Length - 1 do
                if not funcsArr.[i].IsProto && bodyIdx < funcBodies.Count then
                    parseFunctionBlock funcsArr.[i] funcBodies.[bodyIdx] version types globalsArr funcsArr modValues
                    bodyIdx <- bodyIdx + 1

            Ok
                { Version = version
                  Triple = triple
                  DataLayout = dataLayout
                  Ident = ident
                  Types = types
                  Globals = globalsArr
                  Functions = funcsArr
                  ModuleValues = modValues.ToArray()
                  Metadata = mds.ToArray()
                  NamedMetadata = namedMds }

let parseBitcode (bytes: byte[]) : Result<LlvmModule, string> =
    parseBitcodeSlice bytes 0 bytes.Length

// =============================================================================
// 5. Rbt.Compiler.Core Analysis & Optimization Pipeline (CFG, Dom, PostDom,
//    NaturalLoops, Mem2Reg, Sparse ConstProp, SSA DCE)
// =============================================================================

[<Struct>]
type FoldedVal =
    | FoldI32 of i32: int32
    | FoldF32 of f32: float32
    | FoldBool of b: bool

type AnalyzedFunction =
    { Func: LlvmFunction
      Cfg: CfgView
      Dom: DomInfo
      PostDom: DomInfo
      Loops: NaturalLoop[]
      LoopHeaderMap: Dictionary<int, NaturalLoop>
      PromotedAllocaIds: HashSet<int>
      Mem2Reg: CoreCompat.Mem2RegResult
      FoldedConsts: DenseMap<VRegId, FoldedVal>
      LiveInstrs: DenseBitset<InstrId>
      PromotedPhisByBlock: DenseMap<BlockId, SsaPhi[]>
      CrossBlockVals: HashSet<int> }

let private blockSuccessors (bb: LlvmBasicBlock) (blockCount: int) : BlockId[] =
    if bb.Instrs.Length = 0 then [||]
    else
        let last = bb.Instrs.[bb.Instrs.Length - 1]
        let addUnique (lst: ResizeArray<BlockId>) (t: int) =
            if t >= 0 && t < blockCount then
                let mutable found = false
                for i = 0 to lst.Count - 1 do
                    if BlockId.index lst.[i] = t then found <- true
                if not found then lst.Add(BlockId.ofIndex t)
        let ss = ResizeArray<BlockId>()
        match last.Op with
        | IBr t -> addUnique ss t
        | ICondBr(_, t, f) ->
            addUnique ss t
            addUnique ss f
        | ISwitch(_, defB, cases) ->
            addUnique ss defB
            for _, cb in cases do addUnique ss cb
        | _ -> ()
        ss.ToArray()

let private instrUses (op: LlvmInstrOp) : int[] =
    match op with
    | IBinOp(_, a, b, _) | ICmp(_, _, a, b) | IExtractElt(a, b) | IAtomicRmw(_, a, b) -> [| a; b |]
    | IUnOp(_, a, _) | ICast(_, a, _) | IExtractVal(a, _) | ILoad(a, _, _, _) -> [| a |]
    | ISelect(c, t, f) | IInsertElt(c, t, f) | IShuffleVec(c, t, f) | ICmpXchg(c, t, f) -> [| c; t; f |]
    | IInsertVal(a, e, _) | IStore(a, e, _, _) -> [| a; e |]
    | IAlloca(_, Some cnt, _) -> [| cnt |]
    | IAlloca(_, None, _) | IFence | IBr _ | IUnreachable | IRet None -> [||]
    | IRet (Some v) | ICondBr(v, _, _) | ISwitch(v, _, _) -> [| v |]
    | IGep(_, _, bp, idxs) ->
        let arr = Array.zeroCreate<int> (1 + idxs.Length)
        arr.[0] <- bp
        for i = 0 to idxs.Length - 1 do arr.[1 + i] <- idxs.[i]
        arr
    | ICall(callee, _, args) ->
        let arr = Array.zeroCreate<int> (1 + args.Length)
        arr.[0] <- callee
        for i = 0 to args.Length - 1 do arr.[1 + i] <- args.[i]
        arr
    | IPhi(_, inc) -> Array.init inc.Length (fun i -> fst inc.[i])

let private isSideEffecting (op: LlvmInstrOp) : bool =
    match op with
    | IStore _ | ICall _ | IAtomicRmw _ | ICmpXchg _ | IFence
    | IRet _ | IBr _ | ICondBr _ | ISwitch _ | IUnreachable -> true
    | _ -> false

/// Run the full Rbt.Compiler.Core pass pipeline on a decoded LLVM function:
///   1. CfgView construction
///   2. Dominators.compute (Lengauer-Tarjan + Cytron dominance frontiers)
///   3. Dominators.computePostDom (post-dominators for structured merge points)
///   4. Cfg.naturalLoops (loop headers & body bitsets)
///   5. Ssa.promoteAllocas (Cytron mem2reg on non-escaping scalar allocas)
///   6. Opt.constProp (sparse constant propagation)
///   7. Opt.computeLiveInstrs (SSA dead-code elimination)
let analyzeFunction (fn: LlvmFunction) : AnalyzedFunction =
    let n = fn.Blocks.Length
    let succsMap = DenseMap.createForBlocks n
    for b = 0 to n - 1 do
        DenseMap.set succsMap (BlockId.ofIndex b) (blockSuccessors fn.Blocks.[b] n)

    let cfg : CfgView =
        { Entry = if n > 0 then BlockId.ofIndex 0 else BlockId.invalid
          BlockCount = n
          Succs = succsMap }

    let dom = Dominators.compute cfg
    let postDom = CoreCompat.computePostDom cfg
    let loops = Cfg.naturalLoops cfg dom

    let loopHeaderMap = Dictionary<int, NaturalLoop>()
    for lp in loops do
        loopHeaderMap.[BlockId.index lp.Header] <- lp

    // Identify promotable scalar allocas (only directly loaded/stored, never escapes)
    let allocaSlotMap = Dictionary<int, int>() // allocaValId -> slotIndex
    let candidateAllocas = HashSet<int>()
    for b = 0 to n - 1 do
        for ins in fn.Blocks.[b].Instrs do
            match ins.Op with
            | IAlloca(elemTy, None, _) ->
                match elemTy with
                | TyFloat | TyHalf | TyInt 1 | TyInt 8 | TyInt 16 | TyInt 32 | TyVec(_, (TyFloat | TyInt 32)) ->
                    if ins.ResultValId >= 0 then
                        candidateAllocas.Add(ins.ResultValId) |> ignore
                | _ -> ()
            | _ -> ()

    let escaped = HashSet<int>()
    if candidateAllocas.Count > 0 then
        for b = 0 to n - 1 do
            for ins in fn.Blocks.[b].Instrs do
                match ins.Op with
                | ILoad(ptrVal, _, _, isVol) ->
                    if isVol && candidateAllocas.Contains ptrVal then escaped.Add ptrVal |> ignore
                | IStore(ptrVal, valId, _, isVol) ->
                    if isVol && candidateAllocas.Contains ptrVal then escaped.Add ptrVal |> ignore
                    if candidateAllocas.Contains valId then escaped.Add valId |> ignore
                | op ->
                    for u in instrUses op do
                        if candidateAllocas.Contains u then escaped.Add u |> ignore

    let promotedAllocas = HashSet<int>()
    let mutable slotCount = 0
    for vid in candidateAllocas do
        if not (escaped.Contains vid) then
            promotedAllocas.Add vid |> ignore
            allocaSlotMap.[vid] <- slotCount
            slotCount <- slotCount + 1

    let totalInstrs = fn.TotalInstrs
    let baseVRegCount = fn.Values.Length

    // Build per-block Mem2RegOps and invoke CoreCompat.promoteAllocas (over Rbt.Compiler.Core.Ssa)
    let m2rOps = DenseMap.createForBlocks n
    for b = 0 to n - 1 do
        let ops = ResizeArray<CoreCompat.Mem2RegOp>()
        for ins in fn.Blocks.[b].Instrs do
            match ins.Op with
            | IStore(ptrVal, valId, _, false) when promotedAllocas.Contains ptrVal ->
                let slot = VRegId.ofIndex allocaSlotMap.[ptrVal]
                ops.Add(CoreCompat.M2RStore(InstrId.ofIndex ins.Index, slot, VRegId.ofIndex valId))
            | ILoad(ptrVal, _, _, false) when promotedAllocas.Contains ptrVal ->
                let slot = VRegId.ofIndex allocaSlotMap.[ptrVal]
                ops.Add(CoreCompat.M2RLoad(InstrId.ofIndex ins.Index, slot, VRegId.ofIndex ins.ResultValId))
            | _ -> ()
        DenseMap.set m2rOps (BlockId.ofIndex b) (ops.ToArray())

    let mem2reg : CoreCompat.Mem2RegResult =
        if slotCount > 0 then
            CoreCompat.promoteAllocas cfg dom slotCount baseVRegCount totalInstrs m2rOps
        else
            { Phis = DenseMap.createForBlocks n
              LoadReplacement = DenseMap.createForInstrs totalInstrs
              NextVReg = baseVRegCount }

    let vregCount = mem2reg.NextVReg
    let instrById = Array.zeroCreate<LlvmInstr> totalInstrs
    let defUses = Array.zeroCreate<InstrDefUse> totalInstrs
    let roots = DenseBitset.createForInstrs totalInstrs

    let mutable k = 0
    for b = 0 to n - 1 do
        for ins in fn.Blocks.[b].Instrs do
            instrById.[ins.Index] <- ins
            let isPromotedAlloca = ins.ResultValId >= 0 && promotedAllocas.Contains ins.ResultValId
            let isPromotedStore =
                match ins.Op with
                | IStore(ptrVal, _, _, false) -> promotedAllocas.Contains ptrVal
                | _ -> false
            let isPromotedLoad =
                match ins.Op with
                | ILoad(ptrVal, _, _, false) -> promotedAllocas.Contains ptrVal
                | _ -> false
            let defs =
                if ins.ResultValId >= 0 && not isPromotedAlloca then [| VRegId.ofIndex ins.ResultValId |]
                else [||]
            let uses =
                if isPromotedLoad then
                    match DenseMap.tryGet mem2reg.LoadReplacement (InstrId.ofIndex ins.Index) with
                    | ValueSome rv when VRegId.isValid rv -> [| rv |]
                    | _ -> [||]
                elif isPromotedAlloca then [||]
                else
                    instrUses ins.Op |> Array.map VRegId.ofIndex
            defUses.[k] <- { Id = InstrId.ofIndex ins.Index; Defs = defs; Uses = uses }
            if not isPromotedStore && isSideEffecting ins.Op then
                DenseBitset.add roots (InstrId.ofIndex ins.Index)
            k <- k + 1

    // Seed initial constants for Rbt.Compiler.Core.Opt.constProp
    let initConsts = DenseMap.createForVRegs vregCount
    for i = 0 to fn.Values.Length - 1 do
        match fn.Values.[i] with
        | VConst(CInt(1, v)) -> DenseMap.set initConsts (VRegId.ofIndex i) (FoldBool (v <> 0L))
        | VConst(CInt(_, v)) -> DenseMap.set initConsts (VRegId.ofIndex i) (FoldI32 (int32 v))
        | VConst(CFloat32 f) -> DenseMap.set initConsts (VRegId.ofIndex i) (FoldF32 f)
        | VConst(CZero TyFloat) | VConst(CZero TyHalf) -> DenseMap.set initConsts (VRegId.ofIndex i) (FoldF32 0.0f)
        | VConst(CZero (TyInt 1)) -> DenseMap.set initConsts (VRegId.ofIndex i) (FoldBool false)
        | VConst(CZero (TyInt _)) -> DenseMap.set initConsts (VRegId.ofIndex i) (FoldI32 0)
        | _ -> ()

    let tryFold (iid: InstrId) (lookup: VRegId -> FoldedVal voption) : FoldedVal voption =
        let idx = InstrId.index iid
        if idx < 0 || idx >= totalInstrs then ValueNone
        else
            let ins = instrById.[idx]
            match ins.Op with
            | IBinOp(op, a, b, _) ->
                match lookup (VRegId.ofIndex a), lookup (VRegId.ofIndex b) with
                | ValueSome (FoldI32 x), ValueSome (FoldI32 y) ->
                    match op with
                    | BinOpAdd -> ValueSome (FoldI32 (x + y))
                    | BinOpSub -> ValueSome (FoldI32 (x - y))
                    | BinOpMul -> ValueSome (FoldI32 (x * y))
                    | BinOpSDiv when y <> 0 -> ValueSome (FoldI32 (x / y))
                    | BinOpUDiv when y <> 0 -> ValueSome (FoldI32 (int32 (uint32 x / uint32 y)))
                    | BinOpAnd -> ValueSome (FoldI32 (x &&& y))
                    | BinOpOr -> ValueSome (FoldI32 (x ||| y))
                    | BinOpXor -> ValueSome (FoldI32 (x ^^^ y))
                    | BinOpShl -> ValueSome (FoldI32 (x <<< (y &&& 31)))
                    | BinOpLShr -> ValueSome (FoldI32 (int32 (uint32 x >>> (y &&& 31))))
                    | BinOpAShr -> ValueSome (FoldI32 (x >>> (y &&& 31)))
                    | _ -> ValueNone
                | ValueSome (FoldF32 x), ValueSome (FoldF32 y) ->
                    match op with
                    | BinOpAdd -> ValueSome (FoldF32 (x + y))
                    | BinOpSub -> ValueSome (FoldF32 (x - y))
                    | BinOpMul -> ValueSome (FoldF32 (x * y))
                    | BinOpSDiv | BinOpUDiv when y <> 0.0f -> ValueSome (FoldF32 (x / y))
                    | _ -> ValueNone
                | _ -> ValueNone
            | IUnOp(0, a, _) ->
                match lookup (VRegId.ofIndex a) with
                | ValueSome (FoldF32 x) -> ValueSome (FoldF32 (-x))
                | _ -> ValueNone
            | ICast(op, src, dstTy) ->
                match op, lookup (VRegId.ofIndex src), dstTy with
                | CastZExt, ValueSome (FoldI32 x), TyInt _ -> ValueSome (FoldI32 x)
                | CastSExt, ValueSome (FoldI32 x), TyInt _ -> ValueSome (FoldI32 x)
                | CastTrunc, ValueSome (FoldI32 x), TyInt 1 -> ValueSome (FoldBool ((x &&& 1) <> 0))
                | CastTrunc, ValueSome (FoldI32 x), TyInt _ -> ValueSome (FoldI32 x)
                | CastSIToFP, ValueSome (FoldI32 x), TyFloat -> ValueSome (FoldF32 (float32 x))
                | CastUIToFP, ValueSome (FoldI32 x), TyFloat -> ValueSome (FoldF32 (float32 (uint32 x)))
                | CastFPToSI, ValueSome (FoldF32 x), TyInt _ -> ValueSome (FoldI32 (int32 x))
                | CastFPToUI, ValueSome (FoldF32 x), TyInt _ -> ValueSome (FoldI32 (int32 (uint32 x)))
                | CastBitCast, ValueSome (FoldF32 x), TyInt 32 -> ValueSome (FoldI32 (singleToInt32Bits x))
                | CastBitCast, ValueSome (FoldI32 x), TyFloat -> ValueSome (FoldF32 (int32BitsToSingle x))
                | _ -> ValueNone
            | ICmp(false, pred, a, b) ->
                match lookup (VRegId.ofIndex a), lookup (VRegId.ofIndex b) with
                | ValueSome (FoldI32 x), ValueSome (FoldI32 y) ->
                    let r =
                        match pred with
                        | ICmpEQ -> x = y | ICmpNE -> x <> y
                        | ICmpSLT -> x < y | ICmpSLE -> x <= y | ICmpSGT -> x > y | ICmpSGE -> x >= y
                        | ICmpULT -> uint32 x < uint32 y | ICmpULE -> uint32 x <= uint32 y
                        | ICmpUGT -> uint32 x > uint32 y | ICmpUGE -> uint32 x >= uint32 y
                        | _ -> false
                    ValueSome (FoldBool r)
                | _ -> ValueNone
            | ILoad(ptrVal, _, _, false) when promotedAllocas.Contains ptrVal ->
                match DenseMap.tryGet mem2reg.LoadReplacement iid with
                | ValueSome rv when VRegId.isValid rv -> lookup rv
                | _ -> ValueNone
            | _ -> ValueNone

    let foldedConsts = CoreCompat.constProp vregCount defUses initConsts tryFold

    // Mark any instruction referenced by promoted SsaPhis as a root too so DCE retains phi inputs
    for b = 0 to n - 1 do
        let phis = DenseMap.getOr mem2reg.Phis (BlockId.ofIndex b) [||]
        for ph in phis do
            for inc in ph.Incoming do
                if VRegId.isValid inc.Value then
                    let vi = VRegId.index inc.Value
                    for di = 0 to defUses.Length - 1 do
                        let ds = defUses.[di].Defs
                        if ds.Length = 1 && VRegId.index ds.[0] = vi then
                            DenseBitset.add roots defUses.[di].Id

    let liveInstrs = CoreCompat.computeLiveInstrs totalInstrs vregCount defUses roots

    // Run Rbt.Compiler.Core.Liveness.computeBlockLiveness to identify cross-block SSA values
    // (any SSA value live-out of its defining block gets a function-entry AllocLocal so all
    // structured backends — SpirV, AgxIsa, Msl, Intel, Amd — observe strict block scoping).
    let blkUse = DenseMap.createForBlocks n
    let blkDef = DenseMap.createForBlocks n
    for b = 0 to n - 1 do
        let bid = BlockId.ofIndex b
        let uSet = DenseBitset.createForVRegs vregCount
        let dSet = DenseBitset.createForVRegs vregCount
        for ins in fn.Blocks.[b].Instrs do
            match ins.Op with
            | IPhi _ -> ()
            | _ ->
                let uses = instrUses ins.Op
                for u in uses do
                    if u >= 0 && u < vregCount then
                        let uv = VRegId.ofIndex u
                        if not (DenseBitset.contains dSet uv) then DenseBitset.add uSet uv
            if ins.ResultValId >= 0 && ins.ResultValId < vregCount then
                DenseBitset.add dSet (VRegId.ofIndex ins.ResultValId)
        DenseMap.set blkUse bid uSet
        DenseMap.set blkDef bid dSet
    // Phi incoming uses belong to their predecessor blocks' live-out
    for b = 0 to n - 1 do
        for ins in fn.Blocks.[b].Instrs do
            match ins.Op with
            | IPhi(_, inc) ->
                for (vid, predB) in inc do
                    if predB >= 0 && predB < n && vid >= 0 && vid < vregCount then
                        let pBid = BlockId.ofIndex predB
                        let pDef = DenseMap.getOr blkDef pBid (DenseBitset.createForVRegs vregCount)
                        let pUse = DenseMap.getOr blkUse pBid (DenseBitset.createForVRegs vregCount)
                        let vv = VRegId.ofIndex vid
                        if not (DenseBitset.contains pDef vv) then DenseBitset.add pUse vv
            | _ -> ()

    let blockLive = Liveness.computeBlockLiveness cfg { VRegCount = vregCount; Use = blkUse; Def = blkDef }
    let crossBlockVals = HashSet<int>()
    let emptyV = DenseBitset.createForVRegs vregCount
    for b = 0 to n - 1 do
        let bid = BlockId.ofIndex b
        let lOut = DenseMap.getOr blockLive.LiveOut bid emptyV
        for ins in fn.Blocks.[b].Instrs do
            if ins.ResultValId >= 0 && ins.ResultValId < vregCount then
                if DenseBitset.contains lOut (VRegId.ofIndex ins.ResultValId) then
                    crossBlockVals.Add(ins.ResultValId) |> ignore
            match ins.Op with
            | IPhi(_, inc) ->
                if ins.ResultValId >= 0 then crossBlockVals.Add(ins.ResultValId) |> ignore
                for (vid, _) in inc do
                    if vid >= 0 then crossBlockVals.Add(vid) |> ignore
            | _ -> ()

    { Func = fn
      Cfg = cfg
      Dom = dom
      PostDom = postDom
      Loops = loops
      LoopHeaderMap = loopHeaderMap
      PromotedAllocaIds = promotedAllocas
      Mem2Reg = mem2reg
      FoldedConsts = foldedConsts
      LiveInstrs = liveInstrs
      PromotedPhisByBlock = mem2reg.Phis
      CrossBlockVals = crossBlockVals }

// =============================================================================
// 6. Shared Structured CFG Lowering Helper (using Rbt.Compiler.Core Dom/PostDom/Loops)
// =============================================================================

/// Convert an LLVM type to the closest Gpu.Ir.Ty representation.
let llvmTyToIrTy (ty: LlvmTy) : Ty =
    match ty with
    | TyFloat | TyHalf | TyBFloat | TyDouble -> Scalar F32
    | TyInt 1 -> Scalar Bool
    | TyInt _ -> Scalar I32
    | TyVec(n, (TyFloat | TyHalf | TyBFloat | TyDouble)) when n >= 2 && n <= 4 -> Vec(F32, n)
    | TyVec(n, TyInt 1) when n >= 2 && n <= 4 -> Vec(Bool, n)
    | TyVec(n, TyInt _) when n >= 2 && n <= 4 -> Vec(I32, n)
    | _ -> Scalar I32

/// Generic structured CFG lowerer powered by Rbt.Compiler.Core's Dominators,
/// PostDominators (`computePostDom`), and NaturalLoops (`Cfg.naturalLoops`).
///
/// Frontends (`DxilReader`, `AirReader`) supply callbacks to lower individual
/// basic-block instructions and resolve condition/phi SSA values; this engine
/// handles loops (`Instr.Loop` + `Break`/`Continue`), selections (`Instr.If`),
/// switches (cascaded `Instr.If`), and phi-edge local transfers cleanly!
let structurizeCfg
    (analysis: AnalyzedFunction)
    (emitBlockBody: int -> ResizeArray<Instr> -> unit)
    (emitPhiCopiesForEdge: int -> int -> ResizeArray<Instr> -> unit)
    (evalCondToIrBool: int -> ResizeArray<Instr> -> ValueId)
    (evalSwitchCmp: int -> int64 -> ResizeArray<Instr> -> ValueId)
    (emitReturn: int option -> ResizeArray<Instr> -> unit) : Block =
    let fn = analysis.Func
    let n = fn.Blocks.Length
    let vExit = n

    let ipdomOf (b: int) : int =
        match DenseMap.tryGet analysis.PostDom.Idom (BlockId.ofIndex b) with
        | ValueSome p ->
            let pi = BlockId.index p
            if pi >= 0 && pi < n then pi else -1
        | ValueNone -> -1

    let findLoopExit (lp: NaturalLoop) : int =
        // First successor of any block inside lp.Body that lies outside lp.Body
        let mutable exitBB = -1
        let order = analysis.Dom.RpoOrder
        let mutable i = 0
        while exitBB < 0 && i < order.Length do
            let bi = BlockId.index order.[i]
            if DenseBitset.contains lp.Body (BlockId.ofIndex bi) then
                let ss = DenseMap.getOr analysis.Cfg.Succs (BlockId.ofIndex bi) [||]
                for s in ss do
                    let si = BlockId.index s
                    if exitBB < 0 && si >= 0 && si < n && not (DenseBitset.contains lp.Body s) then
                        exitBB <- si
            i <- i + 1
        exitBB

    let rec lowerRegion
        (bb: int)
        (stopBB: int)
        (loopHeader: int)
        (loopExit: int)
        (out: ResizeArray<Instr>)
        (depth: int) =
        if bb < 0 || bb >= n || bb = stopBB || depth > 64 then ()
        else
            match analysis.LoopHeaderMap.TryGetValue bb with
            | true, lp when bb <> loopHeader ->
                let exitBB = findLoopExit lp
                let loopBody = ResizeArray<Instr>()
                lowerRegion bb exitBB bb exitBB loopBody (depth + 1)
                out.Add(Instr.Loop { Instrs = List.ofSeq loopBody })
                if exitBB >= 0 && exitBB <> stopBB then
                    lowerRegion exitBB stopBB loopHeader loopExit out (depth + 1)
            | _ ->
                emitBlockBody bb out
                let instrs = fn.Blocks.[bb].Instrs
                if instrs.Length = 0 then ()
                else
                    let term = instrs.[instrs.Length - 1].Op
                    let emitEdgeJump (target: int) (dst: ResizeArray<Instr>) =
                        emitPhiCopiesForEdge bb target dst
                        if target = loopHeader && loopHeader >= 0 then
                            dst.Add(Instr.Continue)
                        elif target = loopExit && loopExit >= 0 then
                            dst.Add(Instr.Break)
                        elif target <> stopBB && target >= 0 && target < n then
                            lowerRegion target stopBB loopHeader loopExit dst (depth + 1)

                    match term with
                    | IRet vOpt ->
                        emitReturn vOpt out
                    | IUnreachable ->
                        out.Add(Instr.Return)
                    | IBr target ->
                        emitEdgeJump target out
                    | ICondBr(condVal, tBB, fBB) ->
                        let condIr = evalCondToIrBool condVal out
                        let rawMerge = ipdomOf bb
                        let mergeBB =
                            if rawMerge >= 0 && rawMerge <> vExit && rawMerge <> bb then
                                // Do not merge outside current loop if we're inside a loop
                                if loopHeader >= 0 then
                                    match analysis.LoopHeaderMap.TryGetValue loopHeader with
                                    | true, lp when not (DenseBitset.contains lp.Body (BlockId.ofIndex rawMerge)) ->
                                        loopExit
                                    | _ -> rawMerge
                                else rawMerge
                            else stopBB
                        let thenOut = ResizeArray<Instr>()
                        let elseOut = ResizeArray<Instr>()
                        let emitBranch (tgt: int) (brOut: ResizeArray<Instr>) =
                            emitPhiCopiesForEdge bb tgt brOut
                            if tgt = loopHeader && loopHeader >= 0 then
                                brOut.Add(Instr.Continue)
                            elif tgt = loopExit && loopExit >= 0 then
                                brOut.Add(Instr.Break)
                            elif tgt <> mergeBB && tgt <> stopBB then
                                lowerRegion tgt mergeBB loopHeader loopExit brOut (depth + 1)
                        emitBranch tBB thenOut
                        emitBranch fBB elseOut
                        out.Add(Instr.If(condIr, { Instrs = List.ofSeq thenOut }, { Instrs = List.ofSeq elseOut }))
                        if mergeBB >= 0 && mergeBB <> stopBB && mergeBB <> loopExit && mergeBB <> loopHeader then
                            lowerRegion mergeBB stopBB loopHeader loopExit out (depth + 1)
                    | ISwitch(condVal, defaultBB, cases) ->
                        let rawMerge = ipdomOf bb
                        let mergeBB =
                            if rawMerge >= 0 && rawMerge <> vExit && rawMerge <> bb then rawMerge
                            else stopBB
                        let emitBranch (tgt: int) (brOut: ResizeArray<Instr>) =
                            emitPhiCopiesForEdge bb tgt brOut
                            if tgt = loopHeader && loopHeader >= 0 then brOut.Add(Instr.Continue)
                            elif tgt = loopExit && loopExit >= 0 then brOut.Add(Instr.Break)
                            elif tgt <> mergeBB && tgt <> stopBB then
                                lowerRegion tgt mergeBB loopHeader loopExit brOut (depth + 1)
                        let rec emitCases (ci: int) (dst: ResizeArray<Instr>) =
                            if ci >= cases.Length then
                                emitBranch defaultBB dst
                            else
                                let cval, cbb = cases.[ci]
                                let cmpIr = evalSwitchCmp condVal cval dst
                                let tOut = ResizeArray<Instr>()
                                let eOut = ResizeArray<Instr>()
                                emitBranch cbb tOut
                                emitCases (ci + 1) eOut
                                dst.Add(Instr.If(cmpIr, { Instrs = List.ofSeq tOut }, { Instrs = List.ofSeq eOut }))
                        emitCases 0 out
                        if mergeBB >= 0 && mergeBB <> stopBB && mergeBB <> loopExit && mergeBB <> loopHeader then
                            lowerRegion mergeBB stopBB loopHeader loopExit out (depth + 1)
                    | _ -> ()

    let body = ResizeArray<Instr>()
    if n > 0 then
        lowerRegion 0 -1 -1 -1 body 0
    { Instrs = List.ofSeq body }
