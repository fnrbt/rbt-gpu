#if RBT
module Gpu.NvidiaSass.SassTypes
#else
module Gpu.Nvidia.SassTypes
#endif

// =============================================================================
// Pure-F# NVIDIA SASS Instruction Model (Turing SM75 -> Ampere SM80/86 ->
// Ada SM89 -> Blackwell SM120, 128-bit Fixed-Width Encoding)
// =============================================================================
// Freestanding-compatible: zero BCL collections, zero reflection, zero printf.
// Compiles cleanly on both `.NET 10` and `rbtc --kernel` (0 undefined symbols).

/// Supported NVIDIA GSP-capable SM architectures.
[<Struct>]
type SmArch =
    | Sm75  // Turing    (TU10x)
    | Sm80  // Ampere    (GA100)
    | Sm86  // Ampere    (GA10x)
    | Sm89  // Ada       (AD10x)
    | Sm120 // Blackwell (GB20x / RTX 5090)

/// Architecture capability & hardware class descriptor.
type SmTargetInfo = {
    Arch: SmArch
    SmVersion: int
    MaxGprs: int          // 255 (R0..R254, RZ = 255)
    MaxUniformRegs: int   // 63  (UR0..UR62, URZ = 63)
    MaxPredicates: int    // 7   (P0..P6, PT = 7)
    MaxBarriers: int      // 6   (B0..B5)
    WarpSize: int         // 32 lanes
    MaxSharedBytes: int
    ComputeClass: uint32
    ThreeDClass: uint32
    DmaCopyClass: uint32
    QmdMajor: int
    QmdMinor: int
    AluLatency: int       // Fixed-latency ALU pipeline depth (cycles)
    CmpLatency: int       // Predicate-producing compare latency
    CvtLatency: int       // Conversion latency
    BraLatency: int       // Branch / reconvergence latency
}

module SmTarget =
    let info (arch: SmArch) : SmTargetInfo =
        match arch with
        | Sm75 ->
            { Arch = Sm75; SmVersion = 75
              MaxGprs = 255; MaxUniformRegs = 63; MaxPredicates = 7; MaxBarriers = 6
              WarpSize = 32; MaxSharedBytes = 65536
              ComputeClass = 0xC5C0u; ThreeDClass = 0xC597u; DmaCopyClass = 0xC5B5u
              QmdMajor = 2; QmdMinor = 2
              AluLatency = 4; CmpLatency = 4; CvtLatency = 4; BraLatency = 4 }
        | Sm80 ->
            { Arch = Sm80; SmVersion = 80
              MaxGprs = 255; MaxUniformRegs = 63; MaxPredicates = 7; MaxBarriers = 6
              WarpSize = 32; MaxSharedBytes = 102400
              ComputeClass = 0xC6C0u; ThreeDClass = 0xC697u; DmaCopyClass = 0xC6B5u
              QmdMajor = 3; QmdMinor = 0
              AluLatency = 4; CmpLatency = 4; CvtLatency = 4; BraLatency = 4 }
        | Sm86 ->
            { Arch = Sm86; SmVersion = 86
              MaxGprs = 255; MaxUniformRegs = 63; MaxPredicates = 7; MaxBarriers = 6
              WarpSize = 32; MaxSharedBytes = 102400
              ComputeClass = 0xC7C0u; ThreeDClass = 0xC797u; DmaCopyClass = 0xC7B5u
              QmdMajor = 3; QmdMinor = 0
              AluLatency = 4; CmpLatency = 4; CvtLatency = 4; BraLatency = 4 }
        | Sm89 ->
            { Arch = Sm89; SmVersion = 89
              MaxGprs = 255; MaxUniformRegs = 63; MaxPredicates = 7; MaxBarriers = 6
              WarpSize = 32; MaxSharedBytes = 102400
              ComputeClass = 0xC9C0u; ThreeDClass = 0xC997u; DmaCopyClass = 0xC7B5u
              QmdMajor = 3; QmdMinor = 0
              AluLatency = 4; CmpLatency = 4; CvtLatency = 4; BraLatency = 4 }
        | Sm120 ->
            { Arch = Sm120; SmVersion = 120
              MaxGprs = 255; MaxUniformRegs = 63; MaxPredicates = 7; MaxBarriers = 6
              WarpSize = 32; MaxSharedBytes = 102400
              ComputeClass = 0xCBC0u; ThreeDClass = 0xCB97u; DmaCopyClass = 0xCAB5u
              QmdMajor = 4; QmdMinor = 0
              AluLatency = 4; CmpLatency = 4; CvtLatency = 4; BraLatency = 4 }

// -----------------------------------------------------------------------------
// Register Constants
// -----------------------------------------------------------------------------

module Reg =
    let [<Literal>] RZ  = 255   // Zero GPR (reads 0, writes discarded)
    let [<Literal>] URZ = 63    // Zero Uniform Reg
    let [<Literal>] PT  = 7     // Always-true predicate
    let [<Literal>] NoBar = 7   // No scoreboard barrier assigned (wrBar/rdBar)

// -----------------------------------------------------------------------------
// Special Registers (S2R) — exact NVIDIA SM75+ SR encodings
// -----------------------------------------------------------------------------

module SReg =
    let [<Literal>] LaneId   = 0x00
    let [<Literal>] EqMask   = 0x04
    let [<Literal>] LtMask   = 0x05
    let [<Literal>] LeMask   = 0x06
    let [<Literal>] GtMask   = 0x07
    let [<Literal>] GeMask   = 0x08
    let [<Literal>] TidX     = 0x21
    let [<Literal>] TidY     = 0x22
    let [<Literal>] TidZ     = 0x23
    let [<Literal>] CtaIdX   = 0x25
    let [<Literal>] CtaIdY   = 0x26
    let [<Literal>] CtaIdZ   = 0x27
    let [<Literal>] ClockLo  = 0x50
    let [<Literal>] ClockHi  = 0x51

// -----------------------------------------------------------------------------
// Predicate Guard & Explicit 23-bit Control Word (SM75+ bits [127:105])
// -----------------------------------------------------------------------------

[<Struct>]
type PredGuard = {
    Pred: int   // 0..6 = P0..P6, 7 = PT
    Inv: bool   // true = !P
}

module PredGuard =
    let always = { Pred = Reg.PT; Inv = false }
    let ofPred p = { Pred = p &&& 7; Inv = false }
    let ofPredInv p = { Pred = p &&& 7; Inv = true }

/// Explicit 23-bit hardware scoreboard & stall control word at Hi[63:41] (bits 127:105).
[<Struct>]
type CtrlWord = {
    Stall: int      // 0..15 cycles (hardware requires 1..15)
    Yield: bool     // warp switch yield hint
    WrBar: int      // 0..5 = B0..B5 write barrier, 7 = none
    RdBar: int      // 0..5 = B0..B5 read barrier, 7 = none
    WaitMask: int   // 6-bit mask (bit i waits on barrier Bi)
    Reuse: int      // 4-bit operand reuse cache hint (Ra/Rb/Rc/Rd)
    BatchCtrl: int  // 2-bit SM120 batch/dual-issue hint (0..3)
}

module CtrlWord =
    let defaultCtrl =
        { Stall = 1; Yield = false; WrBar = Reg.NoBar; RdBar = Reg.NoBar
          WaitMask = 0; Reuse = 0; BatchCtrl = 0 }

    let withStall s (c: CtrlWord) = { c with Stall = if s < 1 then 1 elif s > 15 then 15 else s }

// -----------------------------------------------------------------------------
// Operand & Instruction Modifiers
// -----------------------------------------------------------------------------

[<Struct>]
type SrcOp =
    | Gpr of reg: int
    | Imm32 of imm: uint32
    | Cbuf of bank: int * byteOff: int

type CmpOp =
    | Lt  = 1
    | Eq  = 2
    | Le  = 3
    | Gt  = 4
    | Ne  = 5
    | Ge  = 6
    | Num = 7
    | Nan = 8
    | Ltu = 9
    | Equ = 10
    | Leu = 11
    | Gtu = 12
    | Neu = 13
    | Geu = 14

type BoolOp =
    | And = 0
    | Or  = 1
    | Xor = 2

type MufuOp =
    | Cos    = 0
    | Sin    = 1
    | Ex2    = 2
    | Lg2    = 3
    | Rcp    = 4
    | Rsq    = 5
    | Rcp64H = 6
    | Rsq64H = 7
    | Sqrt   = 8

type RoundMode =
    | Rn = 0  // Round to nearest even
    | Rm = 1  // Floor (-inf)
    | Rp = 2  // Ceil (+inf)
    | Rz = 3  // Trunc (toward 0)

type MemWidth =
    | W32  = 0  // .32  (4 bytes, 1 GPR)
    | W64  = 1  // .64  (8 bytes, 2 GPRs)
    | W128 = 2  // .128 (16 bytes, 4 GPRs)
    | W8   = 3  // .U8  (1 byte, 1 GPR)

module MemWidth =
    let regCount (w: MemWidth) : int =
        match w with
        | MemWidth.W64  -> 2
        | MemWidth.W128 -> 4
        | _ -> 1

    let byteSize (w: MemWidth) : int =
        match w with
        | MemWidth.W8   -> 1
        | MemWidth.W32  -> 4
        | MemWidth.W64  -> 8
        | MemWidth.W128 -> 16
        | _ -> 4

type MemScope =
    | Cta = 0
    | Gpu = 1
    | Sys = 2

type AtomOp =
    | Add  = 0
    | Min  = 1
    | Max  = 2
    | And  = 3
    | Or   = 4
    | Xor  = 5
    | Exch = 6

type ShflMode =
    | Idx  = 0
    | Up   = 1
    | Down = 2
    | Bfly = 3

type ShfDir =
    | Left  = 0
    | Right = 1

type ShfType =
    | U32 = 0
    | S32 = 1
    | U64 = 2
    | S64 = 3

// -----------------------------------------------------------------------------
// SASS Operations (Core Compute + Graphics ISA)
// -----------------------------------------------------------------------------

type SassOp =
    // Integer & Logic
    | Imad  of rd: int * ra: int * sb: SrcOp * rc: int * isSigned: bool * isHi: bool * isWide: bool
    | Iadd3 of rd: int * ra: int * sb: SrcOp * rc: int * negA: bool * negB: bool * negC: bool * carryOutPred: int * carryInPred: int
    | Lop3  of rd: int * ra: int * sb: SrcOp * rc: int * lut: byte
    | Shf   of rd: int * ra: int * sb: SrcOp * rc: int * dir: ShfDir * ty: ShfType * wrap: bool
    | Isetp of pd0: int * pd1: int * cmp: CmpOp * isSigned: bool * boolOp: BoolOp * ra: int * sb: SrcOp * pp: int * ppInv: bool
    | Sel   of rd: int * ra: int * sb: SrcOp * pp: int * ppInv: bool
    | Mov   of rd: int * sb: SrcOp
    | Shfl  of rd: int * pd: int * mode: ShflMode * ra: int * rb: int * clampMask: int
    // Float32
    | Ffma  of rd: int * ra: int * sb: SrcOp * rc: int * negA: bool * negB: bool * negC: bool * sat: bool * ftz: bool
    | Fadd  of rd: int * ra: int * sb: SrcOp * negA: bool * absA: bool * negB: bool * absB: bool * sat: bool * ftz: bool
    | Fmul  of rd: int * ra: int * sb: SrcOp * negA: bool * negB: bool * sat: bool * ftz: bool
    | Fmnmx of rd: int * ra: int * sb: SrcOp * pp: int * ppInv: bool * absA: bool * absB: bool * negA: bool * negB: bool
    | Fsetp of pd0: int * pd1: int * cmp: CmpOp * boolOp: BoolOp * ra: int * sb: SrcOp * pp: int * ppInv: bool * absA: bool * absB: bool * negA: bool * negB: bool
    | Mufu  of rd: int * ra: int * mufuOp: MufuOp * negA: bool * absA: bool
    | I2f   of rd: int * ra: int * srcSigned: bool * rnd: RoundMode
    | F2i   of rd: int * ra: int * dstSigned: bool * rnd: RoundMode
    | Frnd  of rd: int * ra: int * rnd: RoundMode
    // Tensor Core Matrix Multiply-Accumulate (HMMA.16816.F32 / BF16, SM75..SM120)
    | Hmma  of rd: int * ra: int * rb: int * rc: int * shapeM: int * shapeN: int * shapeK: int * isBf16: bool
    // Memory & Constant
    | Ldg   of rd: int * ra: int * immOff: int * width: MemWidth * is64Addr: bool * scope: MemScope * cacheHint: int
    | Stg   of ra: int * rb: int * immOff: int * width: MemWidth * is64Addr: bool * scope: MemScope * cacheHint: int
    | Lds   of rd: int * ra: int * immOff: int * width: MemWidth
    | Sts   of ra: int * rb: int * immOff: int * width: MemWidth
    | Ldc   of rd: int * ra: int * bank: int * byteOff: int * width: MemWidth
    | Atomg of rd: int * ra: int * rb: int * immOff: int * op: AtomOp * isSigned: bool * scope: MemScope
    | Atoms of rd: int * ra: int * rb: int * immOff: int * op: AtomOp * isSigned: bool
    | Red   of ra: int * rb: int * immOff: int * op: AtomOp * isSigned: bool * scope: MemScope
    // Control Flow & Sync
    | Bra   of relBytes: int
    | Bssy  of barIdx: int * relBytes: int
    | Bsync of barIdx: int
    | Exit
    | BarSync of barId: int
    | Membar  of scope: MemScope
    | Nop
    // Special Registers
    | S2r   of rd: int * sreg: int

/// Complete 128-bit SASS instruction (operation + guard predicate + explicit control word).
type SassInst = {
    Op: SassOp
    Guard: PredGuard
    Ctrl: CtrlWord
}

/// Encoded 128-bit SASS instruction word.
[<Struct>]
type SassWord = {
    Lo: uint64
    Hi: uint64
}

module SassInst =
    let make (op: SassOp) : SassInst =
        { Op = op; Guard = PredGuard.always; Ctrl = CtrlWord.defaultCtrl }

    let makeGuarded (guard: PredGuard) (op: SassOp) : SassInst =
        { Op = op; Guard = guard; Ctrl = CtrlWord.defaultCtrl }

// -----------------------------------------------------------------------------
// Freestanding IEEE-754 Float32 <-> UInt32 Bit Conversion
// -----------------------------------------------------------------------------
// Zero System.BitConverter.SingleToInt32Bits dependency under `rbtc --kernel`.

module FloatBits =
    let f32ToU32 (x: float32) : uint32 =
#if RBT
        let dBits = uint64 (System.BitConverter.DoubleToInt64Bits(float x))
        let sign = uint32 ((dBits >>> 63) &&& 1UL) <<< 31
        let exp = int ((dBits >>> 52) &&& 0x7FFUL)
        let frac = dBits &&& 0xFFFFFFFFFFFFFUL
        if exp = 0x7FF then
            if frac = 0UL then sign ||| 0x7F800000u
            else sign ||| 0x7FC00000u ||| uint32 (frac >>> 29)
        else
            let e32 = exp - 1023 + 127
            if e32 >= 255 then
                sign ||| 0x7F800000u
            elif e32 <= 0 then
                if e32 < -24 then sign
                else
                    let mant = (1UL <<< 52) ||| frac
                    let shift = 29 + (1 - e32)
                    let q = mant >>> shift
                    let rem = mant &&& ((1UL <<< shift) - 1UL)
                    let half = 1UL <<< (shift - 1)
                    let rounded = if rem > half || (rem = half && (q &&& 1UL) <> 0UL) then q + 1UL else q
                    sign ||| uint32 rounded
            else
                let q = frac >>> 29
                let rem = frac &&& ((1UL <<< 29) - 1UL)
                let half = 1UL <<< 28
                let rounded = if rem > half || (rem = half && (q &&& 1UL) <> 0UL) then q + 1UL else q
                if rounded >= 0x800000UL then
                    if e32 + 1 >= 255 then sign ||| 0x7F800000u
                    else sign ||| (uint32 (e32 + 1) <<< 23)
                else
                    sign ||| (uint32 e32 <<< 23) ||| uint32 rounded
#else
        System.BitConverter.SingleToUInt32Bits x
#endif

    let u32ToF32 (u: uint32) : float32 =
#if RBT
        let sign = uint64 (u >>> 31) <<< 63
        let exp = int ((u >>> 23) &&& 0xFFu)
        let frac = u &&& 0x7FFFFFu
        let dBits =
            if exp = 0 then
                if frac = 0u then sign
                else
                    let mutable f = frac
                    let mutable e = 1023 - 126
                    while (f &&& 0x800000u) = 0u do
                        f <- f <<< 1
                        e <- e - 1
                    sign ||| (uint64 e <<< 52) ||| (uint64 (f &&& 0x7FFFFFu) <<< 29)
            elif exp = 0xFF then
                sign ||| (0x7FFUL <<< 52) ||| (uint64 frac <<< 29)
            else
                sign ||| (uint64 (exp - 127 + 1023) <<< 52) ||| (uint64 frac <<< 29)
        float32 (System.BitConverter.Int64BitsToDouble(int64 dBits))
#else
        System.BitConverter.UInt32BitsToSingle u
#endif

    /// Exact IEEE-754 binary16 (FP16) bits -> float32 (freestanding).
    let f16ToF32 (h: uint16) : float32 =
        let sign = uint32 (h >>> 15) <<< 31
        let exp = int ((h >>> 10) &&& 0x1Fus)
        let frac = uint32 (h &&& 0x3FFus)
        let u =
            if exp = 0 then
                if frac = 0u then sign
                else
                    let mutable f = frac
                    let mutable e = 127 - 14
                    while (f &&& 0x400u) = 0u do
                        f <- f <<< 1
                        e <- e - 1
                    sign ||| (uint32 e <<< 23) ||| ((f &&& 0x3FFu) <<< 13)
            elif exp = 31 then
                if frac = 0u then sign ||| 0x7F800000u
                else sign ||| 0x7FC00000u ||| (frac <<< 13)
            else
                sign ||| (uint32 (exp - 15 + 127) <<< 23) ||| (frac <<< 13)
        u32ToF32 u

    /// Exact bfloat16 (BF16) bits -> float32 (freestanding).
    let bf16ToF32 (b: uint16) : float32 =
        u32ToF32 (uint32 b <<< 16)
