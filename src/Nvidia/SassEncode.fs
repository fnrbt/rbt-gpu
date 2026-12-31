#if RBT
module Gpu.NvidiaSass.SassEncode
#else
module Gpu.Nvidia.SassEncode
#endif

// =============================================================================
// Exact 128-bit NVIDIA SASS Binary Encoder (SM75 / SM80 / SM86 / SM89 / SM120)
// =============================================================================
// Bit layout (128 bits = Lo[63:0] | Hi[63:0], where Hi[i] = bit 64+i):
//   Lo[11:0]   : 12-bit hardware opcode (base[8:0] + srcForm[11:9])
//   Lo[14:12]  : guard predicate register (0..6 = P0..P6, 7 = PT)
//   Lo[15]     : guard predicate invert (1 = !P)
//   Lo[23:16]  : Rd (8-bit GPR, or Pd0/Pd1 for ISETP/FSETP, or B_sync for BSSY/BSYNC)
//   Lo[31:24]  : Ra (8-bit GPR)
//   Lo[63:32]  : Sb (Reg / Imm32 / Cbuf[bank][off] / MemImm24+Rb / BranchRel32)
//   Hi[7:0]    : Rc (8-bit GPR)
//   Hi[40:8]   : Opcode-specific modifiers & flags
//   Hi[44:41]  : Ctrl.Stall (4 bits, 0..15)
//   Hi[45]     : Ctrl.Yield (1 bit)
//   Hi[48:46]  : Ctrl.WrBar (3 bits, 0..5, 7=none)
//   Hi[51:49]  : Ctrl.RdBar (3 bits, 0..5, 7=none)
//   Hi[57:52]  : Ctrl.WaitMask (6 bits, B0..B5)
//   Hi[61:58]  : Ctrl.Reuse (4 bits)
//   Hi[63:62]  : Ctrl.BatchCtrl (2 bits, SM120+)

#if RBT
open Gpu.NvidiaSass.SassTypes
#else
open Gpu.Nvidia.SassTypes
#endif

// Authentic SM75..SM120 12-bit opcodes (base + form bits)
module Opcode =
    // Form tags in bits [11:9] for ALU ops
    let [<Literal>] FormReg  = 0x200u
    let [<Literal>] FormImm  = 0x400u
    let [<Literal>] FormCbuf = 0x600u
    // Alternate Imm/Cbuf form used by IMAD/IADD3/LOP3/MOV on SM75+
    let [<Literal>] FormImmHi  = 0x800u
    let [<Literal>] FormCbufHi = 0xA00u

    // Base ALU opcodes (bits [8:0])
    let [<Literal>] BaseMov   = 0x002u
    let [<Literal>] BaseSel   = 0x007u
    let [<Literal>] BaseFmnmx = 0x009u
    let [<Literal>] BaseFsetp = 0x00Bu
    let [<Literal>] BaseIsetp = 0x00Cu
    let [<Literal>] BaseIadd3 = 0x010u
    let [<Literal>] BaseLop3  = 0x012u
    let [<Literal>] BaseShf   = 0x019u
    let [<Literal>] BaseFmul  = 0x020u
    let [<Literal>] BaseFadd  = 0x021u
    let [<Literal>] BaseFfma  = 0x023u
    let [<Literal>] BaseImad  = 0x024u

    // Fixed 12-bit opcodes
    let [<Literal>] F2i       = 0x305u
    let [<Literal>] I2f       = 0x306u
    let [<Literal>] Frnd      = 0x307u
    let [<Literal>] Mufu      = 0x308u
    let [<Literal>] Shfl      = 0x389u
    let [<Literal>] Hmma      = 0x723u // SM80/SM86/SM89/SM120 Tensor Core HMMA.16816.F32

    // Memory & Constant
    let [<Literal>] LdgSm75   = 0x381u
    let [<Literal>] LdgSm80   = 0x981u
    let [<Literal>] StgSm75   = 0x386u
    let [<Literal>] StgSm80   = 0x986u
    let [<Literal>] Lds       = 0x984u
    let [<Literal>] Sts       = 0x388u
    let [<Literal>] Ldc       = 0xB82u
    let [<Literal>] Atomg     = 0x3A8u
    let [<Literal>] Atoms     = 0x38Cu
    let [<Literal>] Red       = 0x98Eu

    // Control Flow & Sync
    let [<Literal>] Nop       = 0x918u
    let [<Literal>] S2r       = 0x919u
    let [<Literal>] Bsync     = 0x941u
    let [<Literal>] Bssy      = 0x945u
    let [<Literal>] Bra       = 0x947u
    let [<Literal>] Exit      = 0x94Du
    let [<Literal>] Membar    = 0x992u
    let [<Literal>] BarSync   = 0xB1Du

let inline private isAmperePlus (arch: SmArch) : bool =
    match arch with
    | Sm75 -> false
    | Sm80 | Sm86 | Sm89 | Sm120 -> true

let inline private bit (b: bool) (shift: int) : uint64 =
    if b then (1UL <<< shift) else 0UL

let inline private field (v: int) (mask: uint64) (shift: int) : uint64 =
    (uint64 v &&& mask) <<< shift

let inline private encodeGuard (g: PredGuard) : uint64 =
    field (g.Pred &&& 7) 0x7UL 12 ||| bit g.Inv 15

let inline private encodeCtrl (arch: SmArch) (c: CtrlWord) : uint64 =
    let batch =
        match arch with
        | Sm120 -> c.BatchCtrl &&& 3
        | _ -> 0
    field (c.Stall &&& 0xF) 0xFUL 41
    ||| bit c.Yield 45
    ||| field (c.WrBar &&& 0x7) 0x7UL 46
    ||| field (c.RdBar &&& 0x7) 0x7UL 49
    ||| field (c.WaitMask &&& 0x3F) 0x3FUL 52
    ||| field (c.Reuse &&& 0xF) 0xFUL 58
    ||| field batch 0x3UL 62

let inline private encodeSrcB (sb: SrcOp) : uint64 =
    match sb with
    | Gpr r -> uint64 (r &&& 0xFF) <<< 32
    | Imm32 u -> uint64 u <<< 32
    | Cbuf (bank, off) ->
        let b = uint64 (bank &&& 0x1F) <<< 54
        let o = uint64 (off &&& 0xFFFF) <<< 38
        b ||| o

let inline private formOf (hiStyle: bool) (sb: SrcOp) : uint32 =
    match sb with
    | Gpr _    -> Opcode.FormReg
    | Imm32 _  -> if hiStyle then Opcode.FormImmHi else Opcode.FormImm
    | Cbuf _   -> if hiStyle then Opcode.FormCbufHi else Opcode.FormCbuf

let inline private encodeMemImm24 (rb: int) (immOff: int) : uint64 =
    let rField = uint64 (rb &&& 0xFF) <<< 32
    let imm24 = uint64 (uint32 immOff &&& 0xFFFFFFu) <<< 40
    rField ||| imm24

/// Encode a single SassInst into a 128-bit SassWord (Lo, Hi) for target `arch`.
let encode (arch: SmArch) (inst: SassInst) : SassWord =
    let guardBits = encodeGuard inst.Guard
    let ctrlBits = encodeCtrl arch inst.Ctrl
    let mutable lo = guardBits
    let mutable hi = ctrlBits

    match inst.Op with
    | Imad (rd, ra, sb, rc, isSigned, isHi, isWide) ->
        let op = Opcode.BaseImad ||| formOf true sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi ||| field rc 0xFFUL 0 ||| bit isSigned 8 ||| bit isHi 9 ||| bit isWide 10

    | Iadd3 (rd, ra, sb, rc, negA, negB, negC, carryOutPred, carryInPred) ->
        let op = Opcode.BaseIadd3 ||| formOf true sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi
            ||| field rc 0xFFUL 0
            ||| bit negA 8 ||| bit negB 10 ||| bit negC 12
            ||| field (carryOutPred &&& 7) 0x7UL 32
            ||| field (carryInPred &&& 7) 0x7UL 35

    | Lop3 (rd, ra, sb, rc, lut) ->
        let op = Opcode.BaseLop3 ||| formOf true sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi ||| field rc 0xFFUL 0 ||| field (int lut) 0xFFUL 8

    | Shf (rd, ra, sb, rc, dir, ty, wrap) ->
        let op = Opcode.BaseShf ||| formOf false sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi
            ||| field rc 0xFFUL 0
            ||| bit (dir = ShfDir.Right) 8
            ||| bit wrap 9
            ||| field (int ty) 0x3UL 28

    | Isetp (pd0, pd1, cmp, isSigned, boolOp, ra, sb, pp, ppInv) ->
        let op = Opcode.BaseIsetp ||| formOf false sb
        let pdField = (pd0 &&& 7) ||| ((pd1 &&& 7) <<< 3)
        lo <- lo ||| uint64 op ||| field pdField 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi
            ||| bit isSigned 8
            ||| bit ppInv 15
            ||| field (pp &&& 7) 0x7UL 16
            ||| field (int cmp) 0xFUL 19
            ||| field (int boolOp) 0x3UL 23

    | Sel (rd, ra, sb, pp, ppInv) ->
        let op = Opcode.BaseSel ||| formOf false sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi ||| bit ppInv 15 ||| field (pp &&& 7) 0x7UL 16

    | Mov (rd, sb) ->
        let op = Opcode.BaseMov ||| formOf true sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field Reg.RZ 0xFFUL 24 ||| encodeSrcB sb

    | Shfl (rd, pd, mode, ra, rb, clampMask) ->
        lo <- lo
            ||| uint64 Opcode.Shfl
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| field rb 0xFFUL 32
            ||| field (int mode) 0x3UL 40
            ||| field clampMask 0x1FFFUL 42
        hi <- hi ||| field (pd &&& 7) 0x7UL 32

    | Ffma (rd, ra, sb, rc, negA, negB, negC, sat, ftz) ->
        let op = Opcode.BaseFfma ||| formOf false sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi
            ||| field rc 0xFFUL 0
            ||| bit negA 8 ||| bit negB 10 ||| bit negC 12 ||| bit sat 13 ||| bit ftz 14

    | Fadd (rd, ra, sb, negA, absA, negB, absB, sat, ftz) ->
        let op = Opcode.BaseFadd ||| formOf false sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi
            ||| bit negA 8 ||| bit absA 9 ||| bit negB 10 ||| bit absB 11
            ||| bit sat 13 ||| bit ftz 14

    | Fmul (rd, ra, sb, negA, negB, sat, ftz) ->
        let op = Opcode.BaseFmul ||| formOf false sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi ||| bit negA 8 ||| bit negB 10 ||| bit sat 13 ||| bit ftz 14

    | Fmnmx (rd, ra, sb, pp, ppInv, absA, absB, negA, negB) ->
        let op = Opcode.BaseFmnmx ||| formOf false sb
        lo <- lo ||| uint64 op ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi
            ||| bit negA 8 ||| bit absA 9 ||| bit negB 10 ||| bit absB 11
            ||| bit ppInv 15 ||| field (pp &&& 7) 0x7UL 16

    | Fsetp (pd0, pd1, cmp, boolOp, ra, sb, pp, ppInv, absA, absB, negA, negB) ->
        let op = Opcode.BaseFsetp ||| formOf false sb
        let pdField = (pd0 &&& 7) ||| ((pd1 &&& 7) <<< 3)
        lo <- lo ||| uint64 op ||| field pdField 0xFFUL 16 ||| field ra 0xFFUL 24 ||| encodeSrcB sb
        hi <- hi
            ||| bit negA 8 ||| bit absA 9 ||| bit negB 10 ||| bit absB 11
            ||| bit ppInv 15
            ||| field (pp &&& 7) 0x7UL 16
            ||| field (int cmp) 0xFUL 19
            ||| field (int boolOp) 0x3UL 23

    | Mufu (rd, ra, mufuOp, negA, absA) ->
        lo <- lo
            ||| uint64 Opcode.Mufu
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| field (int mufuOp) 0xFUL 32
        hi <- hi ||| bit negA 8 ||| bit absA 9

    | I2f (rd, ra, srcSigned, rnd) ->
        lo <- lo ||| uint64 Opcode.I2f ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24
        hi <- hi ||| bit srcSigned 8 ||| field (int rnd) 0x3UL 19

    | F2i (rd, ra, dstSigned, rnd) ->
        lo <- lo ||| uint64 Opcode.F2i ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24
        hi <- hi ||| bit dstSigned 8 ||| field (int rnd) 0x3UL 19

    | Frnd (rd, ra, rnd) ->
        lo <- lo ||| uint64 Opcode.Frnd ||| field rd 0xFFUL 16 ||| field ra 0xFFUL 24
        hi <- hi ||| field (int rnd) 0x3UL 19

    | Hmma (rd, ra, rb, rc, shapeM, shapeN, shapeK, isBf16) ->
        let shapeCode =
            if shapeM = 16 && shapeN = 8 && shapeK = 16 then 2
            elif shapeM = 16 && shapeN = 8 && shapeK = 8 then 1
            else 0
        lo <- lo
            ||| uint64 Opcode.Hmma
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| field rb 0xFFUL 32
        hi <- hi
            ||| field rc 0xFFUL 0
            ||| field shapeCode 0x7UL 8
            ||| bit isBf16 12

    | Ldg (rd, ra, immOff, width, is64Addr, scope, cacheHint) ->
        let op = if isAmperePlus arch then Opcode.LdgSm80 else Opcode.LdgSm75
        let ch = if isAmperePlus arch then cacheHint &&& 3 else 0
        lo <- lo
            ||| uint64 op
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeMemImm24 0 immOff
        hi <- hi
            ||| bit is64Addr 14
            ||| field (int width) 0x3UL 23
            ||| field (int scope) 0x3UL 25
            ||| field ch 0x3UL 28

    | Stg (ra, rb, immOff, width, is64Addr, scope, cacheHint) ->
        let op = if isAmperePlus arch then Opcode.StgSm80 else Opcode.StgSm75
        let ch = if isAmperePlus arch then cacheHint &&& 3 else 0
        lo <- lo
            ||| uint64 op
            ||| field Reg.RZ 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeMemImm24 rb immOff
        hi <- hi
            ||| bit is64Addr 14
            ||| field (int width) 0x3UL 23
            ||| field (int scope) 0x3UL 25
            ||| field ch 0x3UL 28

    | Lds (rd, ra, immOff, width) ->
        lo <- lo
            ||| uint64 Opcode.Lds
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeMemImm24 0 immOff
        hi <- hi ||| field (int width) 0x3UL 23

    | Sts (ra, rb, immOff, width) ->
        lo <- lo
            ||| uint64 Opcode.Sts
            ||| field Reg.RZ 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeMemImm24 rb immOff
        hi <- hi ||| field (int width) 0x3UL 23

    | Ldc (rd, ra, bank, byteOff, width) ->
        lo <- lo
            ||| uint64 Opcode.Ldc
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeSrcB (Cbuf (bank, byteOff))
        hi <- hi ||| field (int width) 0x3UL 23

    | Atomg (rd, ra, rb, immOff, op, isSigned, scope) ->
        lo <- lo
            ||| uint64 Opcode.Atomg
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeMemImm24 rb immOff
        hi <- hi
            ||| bit isSigned 8
            ||| field (int op) 0xFUL 19
            ||| field (int scope) 0x3UL 25

    | Atoms (rd, ra, rb, immOff, op, isSigned) ->
        lo <- lo
            ||| uint64 Opcode.Atoms
            ||| field rd 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeMemImm24 rb immOff
        hi <- hi ||| bit isSigned 8 ||| field (int op) 0xFUL 19

    | Red (ra, rb, immOff, op, isSigned, scope) ->
        lo <- lo
            ||| uint64 Opcode.Red
            ||| field Reg.RZ 0xFFUL 16
            ||| field ra 0xFFUL 24
            ||| encodeMemImm24 rb immOff
        hi <- hi
            ||| bit isSigned 8
            ||| field (int op) 0xFUL 19
            ||| field (int scope) 0x3UL 25

    | Bra relBytes ->
        lo <- lo ||| uint64 Opcode.Bra ||| (uint64 (uint32 relBytes) <<< 32)

    | Bssy (barIdx, relBytes) ->
        lo <- lo ||| uint64 Opcode.Bssy ||| field (barIdx &&& 0xF) 0xFUL 16 ||| (uint64 (uint32 relBytes) <<< 32)

    | Bsync barIdx ->
        lo <- lo ||| uint64 Opcode.Bsync ||| field (barIdx &&& 0xF) 0xFUL 16

    | Exit ->
        lo <- lo ||| uint64 Opcode.Exit

    | BarSync barId ->
        lo <- lo ||| uint64 Opcode.BarSync ||| field (barId &&& 0xF) 0xFUL 24

    | Membar scope ->
        lo <- lo ||| uint64 Opcode.Membar ||| field (int scope) 0x3UL 24

    | Nop ->
        lo <- lo ||| uint64 Opcode.Nop

    | S2r (rd, sreg) ->
        lo <- lo ||| uint64 Opcode.S2r ||| field rd 0xFFUL 16 ||| field (sreg &&& 0xFF) 0xFFUL 32

    { Lo = lo; Hi = hi }

/// Encode a full SASS instruction sequence into 128-bit SassWord[].
let encodeProgram (arch: SmArch) (insts: SassInst[]) : SassWord[] =
    let out = Array.zeroCreate<SassWord> insts.Length
    let mutable i = 0
    while i < insts.Length do
        out.[i] <- encode arch insts.[i]
        i <- i + 1
    out

/// Serialize 128-bit SassWord[] into little-endian raw machine code bytes (16 bytes/inst).
let toBytes (words: SassWord[]) : byte[] =
    let out = Array.zeroCreate<byte> (words.Length * 16)
    let mutable i = 0
    while i < words.Length do
        let b = i * 16
        let lo = words.[i].Lo
        let hi = words.[i].Hi
        out.[b + 0]  <- byte (lo &&& 0xFFUL)
        out.[b + 1]  <- byte ((lo >>> 8) &&& 0xFFUL)
        out.[b + 2]  <- byte ((lo >>> 16) &&& 0xFFUL)
        out.[b + 3]  <- byte ((lo >>> 24) &&& 0xFFUL)
        out.[b + 4]  <- byte ((lo >>> 32) &&& 0xFFUL)
        out.[b + 5]  <- byte ((lo >>> 40) &&& 0xFFUL)
        out.[b + 6]  <- byte ((lo >>> 48) &&& 0xFFUL)
        out.[b + 7]  <- byte ((lo >>> 56) &&& 0xFFUL)
        out.[b + 8]  <- byte (hi &&& 0xFFUL)
        out.[b + 9]  <- byte ((hi >>> 8) &&& 0xFFUL)
        out.[b + 10] <- byte ((hi >>> 16) &&& 0xFFUL)
        out.[b + 11] <- byte ((hi >>> 24) &&& 0xFFUL)
        out.[b + 12] <- byte ((hi >>> 32) &&& 0xFFUL)
        out.[b + 13] <- byte ((hi >>> 40) &&& 0xFFUL)
        out.[b + 14] <- byte ((hi >>> 48) &&& 0xFFUL)
        out.[b + 15] <- byte ((hi >>> 56) &&& 0xFFUL)
        i <- i + 1
    out

/// Deserialize little-endian raw machine code bytes into SassWord[].
let ofBytes (bytes: byte[]) : SassWord[] =
    let n = bytes.Length / 16
    let out = Array.zeroCreate<SassWord> n
    let mutable i = 0
    while i < n do
        let b = i * 16
        let lo =
            uint64 bytes.[b + 0]
            ||| (uint64 bytes.[b + 1] <<< 8)
            ||| (uint64 bytes.[b + 2] <<< 16)
            ||| (uint64 bytes.[b + 3] <<< 24)
            ||| (uint64 bytes.[b + 4] <<< 32)
            ||| (uint64 bytes.[b + 5] <<< 40)
            ||| (uint64 bytes.[b + 6] <<< 48)
            ||| (uint64 bytes.[b + 7] <<< 56)
        let hi =
            uint64 bytes.[b + 8]
            ||| (uint64 bytes.[b + 9] <<< 8)
            ||| (uint64 bytes.[b + 10] <<< 16)
            ||| (uint64 bytes.[b + 11] <<< 24)
            ||| (uint64 bytes.[b + 12] <<< 32)
            ||| (uint64 bytes.[b + 13] <<< 40)
            ||| (uint64 bytes.[b + 14] <<< 48)
            ||| (uint64 bytes.[b + 15] <<< 56)
        out.[i] <- { Lo = lo; Hi = hi }
        i <- i + 1
    out
