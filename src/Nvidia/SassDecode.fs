#if RBT
module Gpu.NvidiaSass.SassDecode
#else
module Gpu.Nvidia.SassDecode
#endif

// =============================================================================
// Independent 128-bit NVIDIA SASS Binary Decoder (SM75 / SM80 / SM86 / SM89 / SM120)
// =============================================================================
// Decodes raw (Lo, Hi) 128-bit instruction words into SassInst with strict
// target validation (SM75 vs SM80+ opcodes, valid enum ranges).

#if RBT
open Gpu.NvidiaSass.SassTypes
open Gpu.NvidiaSass.SassEncode
#else
open Gpu.Nvidia.SassTypes
open Gpu.Nvidia.SassEncode
#endif

[<Struct>]
type DecodeError =
    | UnknownOpcode of op12: uint32
    | TargetMismatchOpcode of op12: uint32
    | InvalidEnumField of fieldCode: int * rawVal: int

let inline private getBits (w: uint64) (shift: int) (mask: uint64) : int =
    int ((w >>> shift) &&& mask)

let inline private getBit (w: uint64) (shift: int) : bool =
    ((w >>> shift) &&& 1UL) <> 0UL

let inline private signExt24 (raw24: int) : int =
    if (raw24 &&& 0x800000) <> 0 then raw24 ||| ~~~0xFFFFFF else raw24

let inline private decodeGuard (lo: uint64) : PredGuard =
    { Pred = getBits lo 12 0x7UL; Inv = getBit lo 15 }

let inline private decodeCtrl (arch: SmArch) (hi: uint64) : CtrlWord =
    let batch =
        match arch with
        | Sm120 -> getBits hi 62 0x3UL
        | _ -> 0
    { Stall = getBits hi 41 0xFUL
      Yield = getBit hi 45
      WrBar = getBits hi 46 0x7UL
      RdBar = getBits hi 49 0x7UL
      WaitMask = getBits hi 52 0x3FUL
      Reuse = getBits hi 58 0xFUL
      BatchCtrl = batch }

let inline private decodeSrcB (form: uint32) (hiStyle: bool) (lo: uint64) : SrcOp voption =
    if form = Opcode.FormReg then
        ValueSome (Gpr (getBits lo 32 0xFFUL))
    elif (hiStyle && form = Opcode.FormImmHi) || (not hiStyle && form = Opcode.FormImm) then
        ValueSome (Imm32 (uint32 (lo >>> 32)))
    elif (hiStyle && form = Opcode.FormCbufHi) || (not hiStyle && form = Opcode.FormCbuf) then
        let bank = getBits lo 54 0x1FUL
        let off = getBits lo 38 0xFFFFUL
        ValueSome (Cbuf (bank, off))
    else
        ValueNone

let inline private decodeCmp (v: int) : CmpOp voption =
    if v >= 1 && v <= 14 then ValueSome (enum<CmpOp> v) else ValueNone

let inline private decodeBoolOp (v: int) : BoolOp voption =
    if v >= 0 && v <= 2 then ValueSome (enum<BoolOp> v) else ValueNone

let inline private decodeMufu (v: int) : MufuOp voption =
    if v >= 0 && v <= 8 then ValueSome (enum<MufuOp> v) else ValueNone

let inline private decodeRound (v: int) : RoundMode =
    enum<RoundMode> (v &&& 3)

let inline private decodeMemWidth (v: int) : MemWidth =
    enum<MemWidth> (v &&& 3)

let inline private decodeMemScope (v: int) : MemScope voption =
    if v >= 0 && v <= 2 then ValueSome (enum<MemScope> v) else ValueNone

let inline private decodeAtomOp (v: int) : AtomOp voption =
    if v >= 0 && v <= 6 then ValueSome (enum<AtomOp> v) else ValueNone

let inline private decodeShflMode (v: int) : ShflMode =
    enum<ShflMode> (v &&& 3)

let inline private decodeShfType (v: int) : ShfType =
    enum<ShfType> (v &&& 3)

let inline private isAmperePlus (arch: SmArch) : bool =
    match arch with
    | Sm75 -> false
    | Sm80 | Sm86 | Sm89 | Sm120 -> true

/// Decode a single 128-bit SassWord for target `arch`.
let decode (arch: SmArch) (w: SassWord) : Result<SassInst, DecodeError> =
    let lo = w.Lo
    let hi = w.Hi
    let op12 = uint32 (lo &&& 0xFFFUL)
    let form = op12 &&& 0xE00u
    let baseOp = op12 &&& 0x1FFu
    let guard = decodeGuard lo
    let ctrl = decodeCtrl arch hi
    let rd = getBits lo 16 0xFFUL
    let ra = getBits lo 24 0xFFUL
    let rc = getBits hi 0 0xFFUL
    let mk op = Ok { Op = op; Guard = guard; Ctrl = ctrl }

    // First match exact 12-bit fixed opcodes
    match op12 with
    | Opcode.Nop -> mk Nop
    | Opcode.Exit -> mk Exit
    | Opcode.Bra ->
        let rel = int32 (uint32 (lo >>> 32))
        mk (Bra rel)
    | Opcode.Bssy ->
        let barIdx = getBits lo 16 0xFUL
        let rel = int32 (uint32 (lo >>> 32))
        mk (Bssy (barIdx, rel))
    | Opcode.Bsync ->
        let barIdx = getBits lo 16 0xFUL
        mk (Bsync barIdx)
    | Opcode.BarSync ->
        let barId = getBits lo 24 0xFUL
        mk (BarSync barId)
    | Opcode.Membar ->
        match decodeMemScope (getBits lo 24 0x3UL) with
        | ValueSome sc -> mk (Membar sc)
        | ValueNone -> Error (InvalidEnumField (1, getBits lo 24 0x3UL))
    | Opcode.S2r ->
        let sreg = getBits lo 32 0xFFUL
        mk (S2r (rd, sreg))
    | Opcode.Mufu ->
        let rawM = getBits lo 32 0xFUL
        match decodeMufu rawM with
        | ValueSome mop -> mk (Mufu (rd, ra, mop, getBit hi 8, getBit hi 9))
        | ValueNone -> Error (InvalidEnumField (2, rawM))
    | Opcode.I2f ->
        mk (I2f (rd, ra, getBit hi 8, decodeRound (getBits hi 19 0x3UL)))
    | Opcode.F2i ->
        mk (F2i (rd, ra, getBit hi 8, decodeRound (getBits hi 19 0x3UL)))
    | Opcode.Frnd ->
        mk (Frnd (rd, ra, decodeRound (getBits hi 19 0x3UL)))
    | Opcode.Shfl ->
        let rb = getBits lo 32 0xFFUL
        let mode = decodeShflMode (getBits lo 40 0x3UL)
        let clampMask = getBits lo 42 0x1FFFUL
        let pd = getBits hi 32 0x7UL
        mk (Shfl (rd, pd, mode, ra, rb, clampMask))
    | Opcode.Hmma ->
        let rb = getBits lo 32 0xFFUL
        let shapeCode = getBits hi 8 0x7UL
        let isBf16 = getBit hi 12
        let m, n, k =
            match shapeCode with
            | 2 -> 16, 8, 16
            | 1 -> 16, 8, 8
            | _ -> 8, 8, 4
        mk (Hmma (rd, ra, rb, rc, m, n, k, isBf16))
    | Opcode.LdgSm75 ->
        if isAmperePlus arch then Error (TargetMismatchOpcode op12)
        else
            let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
            let width = decodeMemWidth (getBits hi 23 0x3UL)
            let is64 = getBit hi 14
            match decodeMemScope (getBits hi 25 0x3UL) with
            | ValueSome sc -> mk (Ldg (rd, ra, immOff, width, is64, sc, 0))
            | ValueNone -> Error (InvalidEnumField (3, getBits hi 25 0x3UL))
    | Opcode.LdgSm80 ->
        if not (isAmperePlus arch) then Error (TargetMismatchOpcode op12)
        else
            let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
            let width = decodeMemWidth (getBits hi 23 0x3UL)
            let is64 = getBit hi 14
            let ch = getBits hi 28 0x3UL
            match decodeMemScope (getBits hi 25 0x3UL) with
            | ValueSome sc -> mk (Ldg (rd, ra, immOff, width, is64, sc, ch))
            | ValueNone -> Error (InvalidEnumField (3, getBits hi 25 0x3UL))
    | Opcode.StgSm75 ->
        if isAmperePlus arch then Error (TargetMismatchOpcode op12)
        else
            let rb = getBits lo 32 0xFFUL
            let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
            let width = decodeMemWidth (getBits hi 23 0x3UL)
            let is64 = getBit hi 14
            match decodeMemScope (getBits hi 25 0x3UL) with
            | ValueSome sc -> mk (Stg (ra, rb, immOff, width, is64, sc, 0))
            | ValueNone -> Error (InvalidEnumField (4, getBits hi 25 0x3UL))
    | Opcode.StgSm80 ->
        if not (isAmperePlus arch) then Error (TargetMismatchOpcode op12)
        else
            let rb = getBits lo 32 0xFFUL
            let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
            let width = decodeMemWidth (getBits hi 23 0x3UL)
            let is64 = getBit hi 14
            let ch = getBits hi 28 0x3UL
            match decodeMemScope (getBits hi 25 0x3UL) with
            | ValueSome sc -> mk (Stg (ra, rb, immOff, width, is64, sc, ch))
            | ValueNone -> Error (InvalidEnumField (4, getBits hi 25 0x3UL))
    | Opcode.Lds ->
        let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
        let width = decodeMemWidth (getBits hi 23 0x3UL)
        mk (Lds (rd, ra, immOff, width))
    | Opcode.Sts ->
        let rb = getBits lo 32 0xFFUL
        let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
        let width = decodeMemWidth (getBits hi 23 0x3UL)
        mk (Sts (ra, rb, immOff, width))
    | Opcode.Ldc ->
        let bank = getBits lo 54 0x1FUL
        let off = getBits lo 38 0xFFFFUL
        let width = decodeMemWidth (getBits hi 23 0x3UL)
        mk (Ldc (rd, ra, bank, off, width))
    | Opcode.Atomg ->
        let rb = getBits lo 32 0xFFUL
        let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
        let isSigned = getBit hi 8
        match decodeAtomOp (getBits hi 19 0xFUL), decodeMemScope (getBits hi 25 0x3UL) with
        | ValueSome aop, ValueSome sc -> mk (Atomg (rd, ra, rb, immOff, aop, isSigned, sc))
        | ValueNone, _ -> Error (InvalidEnumField (5, getBits hi 19 0xFUL))
        | _, ValueNone -> Error (InvalidEnumField (6, getBits hi 25 0x3UL))
    | Opcode.Atoms ->
        let rb = getBits lo 32 0xFFUL
        let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
        let isSigned = getBit hi 8
        match decodeAtomOp (getBits hi 19 0xFUL) with
        | ValueSome aop -> mk (Atoms (rd, ra, rb, immOff, aop, isSigned))
        | ValueNone -> Error (InvalidEnumField (5, getBits hi 19 0xFUL))
    | Opcode.Red ->
        let rb = getBits lo 32 0xFFUL
        let immOff = signExt24 (getBits lo 40 0xFFFFFFUL)
        let isSigned = getBit hi 8
        match decodeAtomOp (getBits hi 19 0xFUL), decodeMemScope (getBits hi 25 0x3UL) with
        | ValueSome aop, ValueSome sc -> mk (Red (ra, rb, immOff, aop, isSigned, sc))
        | ValueNone, _ -> Error (InvalidEnumField (5, getBits hi 19 0xFUL))
        | _, ValueNone -> Error (InvalidEnumField (6, getBits hi 25 0x3UL))
    | _ ->
        // Multi-form ALU opcodes (keyed by baseOp + src form)
        match baseOp with
        | Opcode.BaseImad ->
            match decodeSrcB form true lo with
            | ValueSome sb -> mk (Imad (rd, ra, sb, rc, getBit hi 8, getBit hi 9, getBit hi 10))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseIadd3 ->
            match decodeSrcB form true lo with
            | ValueSome sb ->
                let carryOut = getBits hi 32 0x7UL
                let carryIn = getBits hi 35 0x7UL
                mk (Iadd3 (rd, ra, sb, rc, getBit hi 8, getBit hi 10, getBit hi 12, carryOut, carryIn))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseLop3 ->
            match decodeSrcB form true lo with
            | ValueSome sb ->
                let lut = byte (getBits hi 8 0xFFUL)
                mk (Lop3 (rd, ra, sb, rc, lut))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseShf ->
            match decodeSrcB form false lo with
            | ValueSome sb ->
                let dir = if getBit hi 8 then ShfDir.Right else ShfDir.Left
                let wrap = getBit hi 9
                let ty = decodeShfType (getBits hi 28 0x3UL)
                mk (Shf (rd, ra, sb, rc, dir, ty, wrap))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseIsetp ->
            match decodeSrcB form false lo, decodeCmp (getBits hi 19 0xFUL), decodeBoolOp (getBits hi 23 0x3UL) with
            | ValueSome sb, ValueSome cmp, ValueSome bop ->
                let pd0 = rd &&& 7
                let pd1 = (rd >>> 3) &&& 7
                let pp = getBits hi 16 0x7UL
                let ppInv = getBit hi 15
                mk (Isetp (pd0, pd1, cmp, getBit hi 8, bop, ra, sb, pp, ppInv))
            | ValueNone, _, _ -> Error (UnknownOpcode op12)
            | _, ValueNone, _ -> Error (InvalidEnumField (7, getBits hi 19 0xFUL))
            | _, _, ValueNone -> Error (InvalidEnumField (8, getBits hi 23 0x3UL))
        | Opcode.BaseSel ->
            match decodeSrcB form false lo with
            | ValueSome sb ->
                let pp = getBits hi 16 0x7UL
                let ppInv = getBit hi 15
                mk (Sel (rd, ra, sb, pp, ppInv))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseMov ->
            match decodeSrcB form true lo with
            | ValueSome sb -> mk (Mov (rd, sb))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseFfma ->
            match decodeSrcB form false lo with
            | ValueSome sb ->
                mk (Ffma (rd, ra, sb, rc, getBit hi 8, getBit hi 10, getBit hi 12, getBit hi 13, getBit hi 14))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseFadd ->
            match decodeSrcB form false lo with
            | ValueSome sb ->
                mk (Fadd (rd, ra, sb, getBit hi 8, getBit hi 9, getBit hi 10, getBit hi 11, getBit hi 13, getBit hi 14))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseFmul ->
            match decodeSrcB form false lo with
            | ValueSome sb ->
                mk (Fmul (rd, ra, sb, getBit hi 8, getBit hi 10, getBit hi 13, getBit hi 14))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseFmnmx ->
            match decodeSrcB form false lo with
            | ValueSome sb ->
                let pp = getBits hi 16 0x7UL
                let ppInv = getBit hi 15
                mk (Fmnmx (rd, ra, sb, pp, ppInv, getBit hi 9, getBit hi 11, getBit hi 8, getBit hi 10))
            | ValueNone -> Error (UnknownOpcode op12)
        | Opcode.BaseFsetp ->
            match decodeSrcB form false lo, decodeCmp (getBits hi 19 0xFUL), decodeBoolOp (getBits hi 23 0x3UL) with
            | ValueSome sb, ValueSome cmp, ValueSome bop ->
                let pd0 = rd &&& 7
                let pd1 = (rd >>> 3) &&& 7
                let pp = getBits hi 16 0x7UL
                let ppInv = getBit hi 15
                mk (Fsetp (pd0, pd1, cmp, bop, ra, sb, pp, ppInv, getBit hi 9, getBit hi 11, getBit hi 8, getBit hi 10))
            | ValueNone, _, _ -> Error (UnknownOpcode op12)
            | _, ValueNone, _ -> Error (InvalidEnumField (7, getBits hi 19 0xFUL))
            | _, _, ValueNone -> Error (InvalidEnumField (8, getBits hi 23 0x3UL))
        | _ ->
            Error (UnknownOpcode op12)

/// Decode a full SassWord[] program.
let decodeProgram (arch: SmArch) (words: SassWord[]) : Result<SassInst[], int * DecodeError> =
    let out = Array.zeroCreate<SassInst> words.Length
    let mutable i = 0
    let mutable err : (int * DecodeError) voption = ValueNone
    while i < words.Length && err.IsNone do
        match decode arch words.[i] with
        | Ok inst -> out.[i] <- inst
        | Error e -> err <- ValueSome (i, e)
        i <- i + 1
    match err with
    | ValueSome e -> Error e
    | ValueNone -> Ok out
