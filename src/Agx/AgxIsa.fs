module Gpu.Agx.AgxIsa

// =============================================================================
// Apple Silicon AGX (G13G M1 / G14G M2) Variable-Length Hardware ISA
// =============================================================================
// Grounded in Mesa Asahi `src/asahi/compiler/agx_opcodes.py` & `agx_pack.c`.
//
// Authentic Apple AGX ISA characteristics:
//   - Little-endian variable-length instructions in 16-bit (2-byte) parcels:
//       * 16-bit ( 2 bytes): stop (0x0088), trap (0x0008), wait (0x0038),
//                            threadgroup_barrier (0x0068), memory_barrier (0x0078)
//       * 32-bit ( 4 bytes): mov_imm16 (0x62), get_sr (0x72), pop_exec (0x52),
//                            short fadd/fmul (0x2A/0x26/0x1A/0x16, L=0)
//       * 48-bit ( 6 bytes): mov_imm32 (0xE2, L=1), jmp_exec_none (0x00),
//                            jmp_exec_any (0x20), long fadd/fmul (L=1),
//                            fmov/floor/ceil/trunc/rint/frcp/frsq/flog2/fexp2/
//                            fsin_pt_1/fsin_pt_2 (0x0A/0x06), short iadd (0x0E),
//                            bitop (0x7E), convert (0x3E), zs_emit (0x41),
//                            sample_mask (0x7C), short ld_var (0x21), quad_shuffle (0x6D)
//       * 64-bit ( 8 bytes): short ffma (0x3A/0x36), short imad (0x1E),
//                            long iadd (0x8E), fcmpsel (0x02), icmpsel (0x12),
//                            fmin (0x1C), fmax (0x3C), bfi (0x6E), extr/lsl/lsr (0x2E),
//                            asr (0x4E), short device_load (0x05) / device_store (0x45),
//                            stack_load (0x25) / stack_store (0x65),
//                            local_load (0x29) / local_store (0x69), atomic (0x15),
//                            ld_tile (0x49) / st_tile (0x09), long ld_var (0xA1),
//                            if_fcmp/else_fcmp/while_fcmp (0x42),
//                            if_icmp/else_icmp/while_icmp (0x22)
//       * 80-bit (10 bytes): long device_load (0x85) / device_store (0xC5),
//                            short texture_sample (0x31), long imad (0x9E)
//       * 96-bit (12 bytes): long texture_sample (0xB1: 2D/LOD/Grad/Cube/Fetch),
//                            long ffma (0xBA/0xB6: wide regs/uniforms/mods)
//   - Byte 0 bits [6:0] carry the primary Asahi opcode; bit [7] is the Length (L)
//     bit selecting compact vs extended parcel width where applicable.
//   - Register file:
//       * 128 x 32-bit GPRs (r0..r127), aliasable as 256 x 16-bit half-regs (r0l..r127h)
//       * 256 x 32-bit Uniform registers (u0..u255)
//   - Structured SIMT Execution-Mask Nesting:
//       * Per-lane integer nest depth counter (0 = active, >0 = inactive depth)
//       * Manipulated by if_*/else_*/while_*/pop_exec + jmp_exec_none/jmp_exec_any
//
// 100% pure F#, freestanding-compatible (zero BCL reflection/streams/printf):
// compiles cleanly on both .NET 10 and `rbtc` with 0 undefined symbols.

open Gpu.RbtCompat

/// Apple Silicon AGX GPU architecture generation.
[<Struct>]
type AgxGen =
    | G13G // Apple M1 (Apple7 / G13G)
    | G14G // Apple M2 (Apple8 / G14G)

/// Hardware capability table for AGX generations.
type AgxArchInfo = {
    Gen: AgxGen
    MaxGpr32: int        // 128 (r0..r127)
    MaxHalfReg: int      // 256 (r0l..r127h)
    MaxUniformReg: int   // 256 (u0..u255)
    SimdWidth: int       // 32 lanes per SIMDgroup
    MaxSharedBytes: int  // 32768 (32 KB threadgroup memory)
    ScoreboardSlots: int // 8 async scoreboard slots (0..7)
    TileWidthMax: int    // 32 pixels
    TileHeightMax: int   // 32 pixels
    PageSizeBytes: int   // 16384 (16 KB UAT granule)
    VaBits: int          // 40-bit GPU VA
}

module AgxArch =
    let info (gen: AgxGen) : AgxArchInfo =
        match gen with
        | G13G ->
            { Gen = G13G; MaxGpr32 = 128; MaxHalfReg = 256; MaxUniformReg = 256
              SimdWidth = 32; MaxSharedBytes = 32768; ScoreboardSlots = 8
              TileWidthMax = 32; TileHeightMax = 32; PageSizeBytes = 16384; VaBits = 40 }
        | G14G ->
            { Gen = G14G; MaxGpr32 = 128; MaxHalfReg = 256; MaxUniformReg = 256
              SimdWidth = 32; MaxSharedBytes = 32768; ScoreboardSlots = 8
              TileWidthMax = 32; TileHeightMax = 32; PageSizeBytes = 16384; VaBits = 40 }

// -----------------------------------------------------------------------------
// Authentic Mesa Asahi AGX Primary Opcode Bytes (byte 0)
// -----------------------------------------------------------------------------

module AgxOpcode =
    // 16-bit (2 bytes) control & barrier opcodes
    let [<Literal>] Trap               = 0x08uy
    let [<Literal>] Wait               = 0x38uy
    let [<Literal>] ThreadgroupBarrier = 0x68uy
    let [<Literal>] MemoryBarrier      = 0x78uy
    let [<Literal>] Stop               = 0x88uy

    // Structured SIMT control flow
    let [<Literal>] JmpExecNone        = 0x00uy
    let [<Literal>] JmpExecAny         = 0x20uy
    let [<Literal>] IfICmp             = 0x22uy
    let [<Literal>] IfFCmp             = 0x42uy
    let [<Literal>] PopExec            = 0x52uy

    // Float32 / Float16 ALU (bit 7 = Length bit L)
    let [<Literal>] FUnary16           = 0x06uy
    let [<Literal>] FUnary32           = 0x0Auy
    let [<Literal>] FMul16             = 0x16uy
    let [<Literal>] FMul32             = 0x1Auy
    let [<Literal>] FAdd16             = 0x26uy
    let [<Literal>] FAdd32             = 0x2Auy
    let [<Literal>] FFma16             = 0x36uy
    let [<Literal>] FFma32             = 0x3Auy
    let [<Literal>] FCmpSel            = 0x02uy
    let [<Literal>] FMin               = 0x1Cuy
    let [<Literal>] FMax               = 0x3Cuy

    // Integer, Bitwise & Conversion ALU
    let [<Literal>] IAdd               = 0x0Euy
    let [<Literal>] IMad               = 0x1Euy
    let [<Literal>] ICmpSel            = 0x12uy
    let [<Literal>] Extr               = 0x2Euy // extr / lsl / lsr
    let [<Literal>] Convert            = 0x3Euy
    let [<Literal>] Asr                = 0x4Euy
    let [<Literal>] MovImm             = 0x62uy
    let [<Literal>] Bfi                = 0x6Euy
    let [<Literal>] BitOp              = 0x7Euy

    // Memory, Texture, TBDR Tile & System Registers
    let [<Literal>] DeviceLoad         = 0x05uy
    let [<Literal>] StTile             = 0x09uy
    let [<Literal>] Atomic             = 0x15uy
    let [<Literal>] LdVar              = 0x21uy
    let [<Literal>] StackLoad          = 0x25uy
    let [<Literal>] LocalLoad          = 0x29uy
    let [<Literal>] TextureSample      = 0x31uy
    let [<Literal>] ZsEmit             = 0x41uy
    let [<Literal>] DeviceStore        = 0x45uy
    let [<Literal>] LdTile             = 0x49uy
    let [<Literal>] StackStore         = 0x65uy
    let [<Literal>] LocalStore         = 0x69uy
    let [<Literal>] QuadShuffle        = 0x6Duy
    let [<Literal>] GetSr              = 0x72uy
    let [<Literal>] SampleMask         = 0x7Cuy

    let [<Literal>] LengthBit          = 0x80uy

// -----------------------------------------------------------------------------
// Register, Operand & Modifier Types
// -----------------------------------------------------------------------------

/// Register / operand bit width (AGX supports native 16-bit half and 32-bit full).
type AgxSize =
    | S16 = 0
    | S32 = 1

/// Operand source class (AGX GPR r0..r127 / r0l..r127h, Uniform u0..u255, or 8-bit Imm).
type AgxSrcKind =
    | Gpr     = 0
    | Uniform = 1
    | Imm8    = 2

/// Source operand with optional float abs/neg or int sign-extend modifiers.
[<Struct>]
type AgxSrc = {
    Kind: AgxSrcKind
    Index: int     // GPR: 0..127 (S32) or 0..255 (S16 half-reg); Uniform: 0..255; Imm8: 0..255
    Size: AgxSize
    Abs: bool
    Neg: bool
}

module AgxSrc =
    let gpr32 (r: int) : AgxSrc =
        { Kind = AgxSrcKind.Gpr; Index = r &&& 0x7F; Size = AgxSize.S32; Abs = false; Neg = false }

    let gpr16 (h: int) : AgxSrc =
        { Kind = AgxSrcKind.Gpr; Index = h &&& 0xFF; Size = AgxSize.S16; Abs = false; Neg = false }

    let uniform32 (u: int) : AgxSrc =
        { Kind = AgxSrcKind.Uniform; Index = u &&& 0xFF; Size = AgxSize.S32; Abs = false; Neg = false }

    let uniform16 (u: int) : AgxSrc =
        { Kind = AgxSrcKind.Uniform; Index = u &&& 0xFF; Size = AgxSize.S16; Abs = false; Neg = false }

    let imm8 (v: int) : AgxSrc =
        { Kind = AgxSrcKind.Imm8; Index = v &&& 0xFF; Size = AgxSize.S32; Abs = false; Neg = false }

    let neg (s: AgxSrc) : AgxSrc = { s with Neg = not s.Neg }
    let abs (s: AgxSrc) : AgxSrc = { s with Abs = true }

/// Destination register (always in the GPR file).
[<Struct>]
type AgxDst = {
    Index: int     // 0..127 for S32, 0..255 for S16 half-reg
    Size: AgxSize
}

module AgxDst =
    let gpr32 (r: int) : AgxDst = { Index = r &&& 0x7F; Size = AgxSize.S32 }
    let gpr16 (h: int) : AgxDst = { Index = h &&& 0xFF; Size = AgxSize.S16 }

/// Float unary sub-operations encoded under opcode 0x0A (f32) / 0x06 (f16).
type AgxFUnaryOp =
    | FMov     = 0
    | Floor    = 1
    | Ceil     = 2
    | Trunc    = 3
    | Rint     = 4
    | FRcp     = 5
    | FRsq     = 6
    | FLog2    = 7
    | FExp2    = 8
    | FSinPt1  = 9
    | FSinPt2  = 10

/// Floating-point compare condition (matches Mesa Asahi `enum agx_fcond`).
type AgxFCond =
    | Eq  = 0
    | Lt  = 1
    | Gt  = 2
    | Ne  = 3
    | Ge  = 5
    | Le  = 6
    | Gtn = 4
    | Ltn = 7

/// Integer compare condition (matches Mesa Asahi `enum agx_icond`).
type AgxICond =
    | UEq = 0
    | ULt = 1
    | UGt = 2
    | UNe = 3
    | SLt = 4
    | SGt = 5
    | SGe = 6
    | SLe = 7
    | UGe = 8
    | ULe = 9

/// 4-bit truth table for AGX `bitop` (matches Mesa Asahi `agx_bitop`).
module AgxTruthTable =
    let [<Literal>] And = 0x8uy // a & b
    let [<Literal>] Or  = 0xEuy // a | b
    let [<Literal>] Xor = 0x6uy // a ^ b
    let [<Literal>] Not = 0x3uy // ~a (ignoring b)
    let [<Literal>] Nor = 0x1uy // ~(a | b)
    let [<Literal>] Nand = 0x7uy // ~(a & b)

/// Shift/extract sub-op under opcode 0x2E (extr / lsl / lsr).
type AgxShiftSubOp =
    | Extr = 0
    | Lsl  = 1
    | Lsr  = 2

/// Conversion modes for AGX `convert` (0x3E).
type AgxConvertOp =
    | F2I      = 0
    | I2F      = 1
    | F2U      = 2
    | U2F      = 3
    | F16ToF32 = 4
    | F32ToF16 = 5

/// Memory format widths for device_load / device_store / stack_load / stack_store.
type AgxMemFormat =
    | I8  = 0
    | I16 = 1
    | I32 = 2

/// Atomic operation codes (opcode 0x15).
type AgxAtomicOp =
    | Add  = 0
    | Min  = 1
    | Max  = 2
    | And  = 3
    | Or   = 4
    | Xor  = 5
    | Xchg = 6

/// Texture sampling mode (opcode 0x31 / 0xB1).
type AgxTexMode =
    | Sample2D     = 0
    | SampleLod    = 1
    | SampleGrad   = 2
    | TexelFetch   = 3
    | TextureSize  = 4
    | SampleCube   = 5

/// Texture dimensionality.
type AgxTexDim =
    | Dim2D      = 0
    | Dim2DArray = 1
    | DimCube    = 2
    | Dim3D      = 3

/// Structured execution-mask sub-operation (if / else / while).
type AgxExecOp =
    | If    = 0
    | Else  = 1
    | While = 2

/// Varying interpolation mode for `ld_var` (opcode 0x21).
type AgxInterpMode =
    | Smooth = 0
    | Flat   = 1
    | Linear = 2

/// Tile pixel format for `ld_tile` (0x49) / `st_tile` (0x09).
type AgxTileFormat =
    | RGBA8Unorm  = 0
    | BGRA8Unorm  = 1
    | RGBA16Float = 2
    | RGBA32Float = 3
    | R32Float    = 4

/// Special register indices matching Mesa Asahi `enum agx_sr`.
module AgxSr =
    let [<Literal>] ThreadgroupPosX        = 0
    let [<Literal>] ThreadgroupPosY        = 1
    let [<Literal>] ThreadgroupPosZ        = 2
    let [<Literal>] ThreadPosInGridX       = 3
    let [<Literal>] ThreadPosInGroupX      = 4
    let [<Literal>] ThreadPosInGroupY      = 5
    let [<Literal>] ThreadPosInGroupZ      = 6
    let [<Literal>] ThreadIndexInGroup     = 8
    let [<Literal>] ThreadIndexInSubgroup  = 9
    let [<Literal>] ActiveThreadInQuad     = 10
    let [<Literal>] ThreadsPerGroupX       = 12
    let [<Literal>] ThreadsPerGroupY       = 13
    let [<Literal>] ThreadsPerGroupZ       = 14
    let [<Literal>] ThreadgroupsPerGridX   = 16
    let [<Literal>] ThreadgroupsPerGridY   = 17
    let [<Literal>] ThreadgroupsPerGridZ   = 18
    let [<Literal>] VertexId               = 48
    let [<Literal>] InstanceId             = 49
    let [<Literal>] SampleId               = 56
    let [<Literal>] FrontFacing            = 58
    let [<Literal>] TileCoordX             = 60
    let [<Literal>] TileCoordY             = 61
    let [<Literal>] FragCoordX             = 62
    let [<Literal>] FragCoordY             = 63
    let [<Literal>] FragCoordZ             = 64
    let [<Literal>] FragCoordW             = 65

// -----------------------------------------------------------------------------
// AGX Instruction Discriminated Union
// -----------------------------------------------------------------------------

type AgxInst =
    // --- Float32 / Float16 ALU ---
    | FAdd       of dst: AgxDst * a: AgxSrc * b: AgxSrc * sat: bool
    | FMul       of dst: AgxDst * a: AgxSrc * b: AgxSrc * sat: bool
    | FFma       of dst: AgxDst * a: AgxSrc * b: AgxSrc * c: AgxSrc * sat: bool
    | FUnary     of op: AgxFUnaryOp * dst: AgxDst * src: AgxSrc * sat: bool
    | FCmpSel    of cond: AgxFCond * dst: AgxDst * a: AgxSrc * b: AgxSrc * tVal: AgxSrc * fVal: AgxSrc
    | FMin       of dst: AgxDst * a: AgxSrc * b: AgxSrc
    | FMax       of dst: AgxDst * a: AgxSrc * b: AgxSrc

    // --- Int32 / Bitwise / Conversion ALU ---
    | IAdd       of dst: AgxDst * a: AgxSrc * b: AgxSrc * shift: int * isSub: bool
    | IMad       of dst: AgxDst * a: AgxSrc * b: AgxSrc * c: AgxSrc * isSigned: bool
    | BitOp      of truthTable: byte * dst: AgxDst * a: AgxSrc * b: AgxSrc
    | Bfi        of dst: AgxDst * ins: AgxSrc * baseVal: AgxSrc * offset: int * width: int
    | Extr       of sub: AgxShiftSubOp * dst: AgxDst * a: AgxSrc * b: AgxSrc * shift: int
    | Asr        of dst: AgxDst * a: AgxSrc * shift: AgxSrc
    | ICmpSel    of cond: AgxICond * dst: AgxDst * a: AgxSrc * b: AgxSrc * tVal: AgxSrc * fVal: AgxSrc
    | MovImm     of dst: AgxDst * imm: uint32
    | Convert    of op: AgxConvertOp * dst: AgxDst * src: AgxSrc

    // --- Memory, Stack, Local/Shared & Atomics ---
    | DeviceLoad  of dst: AgxDst * baseReg: int * idx: AgxSrc * shift: int * mask: int * fmt: AgxMemFormat * score: int * signedIdx: bool
    | DeviceStore of src: AgxDst * baseReg: int * idx: AgxSrc * shift: int * mask: int * fmt: AgxMemFormat * score: int * signedIdx: bool
    | StackLoad   of dst: AgxDst * offsetBytes: int * mask: int * score: int
    | StackStore  of src: AgxDst * offsetBytes: int * mask: int * score: int
    | LocalLoad   of dst: AgxDst * addrReg: int * mask: int * score: int
    | LocalStore  of src: AgxDst * addrReg: int * mask: int * score: int
    | Atomic      of op: AgxAtomicOp * dst: AgxDst * baseReg: int * idxReg: int * dataReg: int * isSigned: bool * isLocal: bool * score: int

    // --- Texture, Varying Interpolation & TBDR Tile / Depth / Discard ---
    | TextureSample of mode: AgxTexMode * dim: AgxTexDim * dst: AgxDst * texIdx: int * sampIdx: int * coordReg: int * lodOrGradReg: int * mask: int * score: int
    | GetSr       of dst: AgxDst * sr: int
    | LdVar       of dst: AgxDst * slot: int * components: int * mode: AgxInterpMode * perspective: bool
    | LdTile      of dst: AgxDst * rtIndex: int * mask: int * fmt: AgxTileFormat
    | StTile      of src: AgxDst * rtIndex: int * mask: int * fmt: AgxTileFormat
    | ZsEmit      of depthReg: int * stencilReg: int * writeDepth: bool * writeStencil: bool
    | SampleMask  of maskReg: int * killInactive: bool
    | QuadShuffle of dst: AgxDst * srcReg: int * xorMask: int

    // --- Structured SIMT Execution-Mask & Control Flow ---
    | ExecFCmp    of execOp: AgxExecOp * cond: AgxFCond * nest: int * a: AgxSrc * b: AgxSrc
    | ExecICmp    of execOp: AgxExecOp * cond: AgxICond * nest: int * a: AgxSrc * b: AgxSrc
    | PopExec     of nest: int
    | JmpExecNone of relBytes: int32
    | JmpExecAny  of relBytes: int32
    | Wait        of slot: int
    | ThreadgroupBarrier
    | MemoryBarrier
    | Trap
    | Stop

[<Struct>]
type DecodeError =
    | TruncatedStream of offset: int * needed: int * avail: int
    | UnknownOpcode of offset: int * opByte: byte

// -----------------------------------------------------------------------------
// Compact Src/Dst Packing Helpers (11-bit / 12-bit operand descriptors)
// -----------------------------------------------------------------------------

// Full source encoding (12 bits):
//   [7:0]   = index (0..255)
//   [9:8]   = kind (0=Gpr, 1=Uniform, 2=Imm8)
//   [10]    = abs
//   [11]    = neg
let inline private packSrc12 (s: AgxSrc) : uint64 =
    uint64 (s.Index &&& 0xFF)
    ||| (uint64 (int s.Kind &&& 0x3) <<< 8)
    ||| (if s.Abs then 1UL <<< 10 else 0UL)
    ||| (if s.Neg then 1UL <<< 11 else 0UL)

let inline private unpackSrc12 (bits: uint64) (sz: AgxSize) : AgxSrc =
    let idx = int (bits &&& 0xFFUL)
    let k = int ((bits >>> 8) &&& 0x3UL)
    let kind =
        match k with
        | 1 -> AgxSrcKind.Uniform
        | 2 -> AgxSrcKind.Imm8
        | _ -> AgxSrcKind.Gpr
    { Kind = kind
      Index = if kind = AgxSrcKind.Gpr && sz = AgxSize.S32 then idx &&& 0x7F else idx
      Size = sz
      Abs = ((bits >>> 10) &&& 1UL) <> 0UL
      Neg = ((bits >>> 11) &&& 1UL) <> 0UL }

// Compact 8-bit GPR-only source (for short 32-bit/64-bit forms):
//   [5:0] = reg 0..63, [6] = abs, [7] = neg
let inline private canPackShortSrc (s: AgxSrc) (expectedSize: AgxSize) : bool =
    s.Kind = AgxSrcKind.Gpr && s.Size = expectedSize && s.Index >= 0 && s.Index < 64

let inline private packShortSrc8 (s: AgxSrc) : uint64 =
    uint64 (s.Index &&& 0x3F)
    ||| (if s.Abs then 0x40UL else 0UL)
    ||| (if s.Neg then 0x80UL else 0UL)

let inline private unpackShortSrc8 (b: uint64) (sz: AgxSize) : AgxSrc =
    { Kind = AgxSrcKind.Gpr
      Index = int (b &&& 0x3FUL)
      Size = sz
      Abs = (b &&& 0x40UL) <> 0UL
      Neg = (b &&& 0x80UL) <> 0UL }

// -----------------------------------------------------------------------------
// Instruction Byte Length Predictor (exact 2 / 4 / 6 / 8 / 10 / 12 bytes!)
// -----------------------------------------------------------------------------

/// Exact encoded byte length of an AGX instruction (always 2, 4, 6, 8, 10, or 12 bytes).
let encodedLength (inst: AgxInst) : int =
    match inst with
    // 16-bit (2 bytes)
    | Stop | Trap | Wait _ | ThreadgroupBarrier | MemoryBarrier -> 2

    // 32-bit (4 bytes) or 48-bit (6 bytes)
    | GetSr _ | PopExec _ -> 4
    | MovImm (_, imm) -> if imm <= 0xFFFFu then 4 else 6
    | FAdd (d, a, b, sat) | FMul (d, a, b, sat) ->
        if not sat && d.Index < 64 && canPackShortSrc a d.Size && canPackShortSrc b d.Size then 4
        else 6

    // 48-bit (6 bytes)
    | FUnary _ | BitOp _ | Convert _ | ZsEmit _ | SampleMask _ | QuadShuffle _
    | JmpExecNone _ | JmpExecAny _ -> 6

    // 48-bit (6B) short or 64-bit (8B) long
    | IAdd (_, a, b, shift, _) ->
        if shift = 0 && a.Kind = AgxSrcKind.Gpr && b.Kind = AgxSrcKind.Gpr && a.Index < 64 && b.Index < 64 && not a.Neg && not b.Neg then 6
        else 8
    | LdVar (_, slot, _, _, persp) ->
        if slot < 16 && not persp then 6 else 8

    // 64-bit (8 bytes)
    | FCmpSel _ | ICmpSel _ | FMin _ | FMax _
    | Bfi _ | Extr _ | Asr _
    | StackLoad _ | StackStore _ | LocalLoad _ | LocalStore _ | Atomic _
    | LdTile _ | StTile _ | ExecFCmp _ | ExecICmp _ -> 8

    // 64-bit (8B) short or 80-bit (10B) long
    | IMad (d, a, b, c, _) ->
        if d.Index < 64 && canPackShortSrc a d.Size && canPackShortSrc b d.Size && canPackShortSrc c d.Size then 8
        else 10
    | DeviceLoad (d, baseReg, idx, shift, _, _, _, signedIdx)
    | DeviceStore (d, baseReg, idx, shift, _, _, _, signedIdx) ->
        if d.Index < 64 && baseReg < 64 && idx.Kind = AgxSrcKind.Gpr && idx.Index < 64 && shift = 0 && not signedIdx then 8
        else 10

    // 64-bit (8B) short or 96-bit (12B) long
    | FFma (d, a, b, c, sat) ->
        if not sat && d.Index < 64 && canPackShortSrc a d.Size && canPackShortSrc b d.Size && canPackShortSrc c d.Size then 8
        else 12

    // 80-bit (10B) short or 96-bit (12B) long
    | TextureSample (mode, dim, _, _, _, _, _, _, _) ->
        if (mode = AgxTexMode.Sample2D || mode = AgxTexMode.TexelFetch || mode = AgxTexMode.TextureSize)
           && dim = AgxTexDim.Dim2D then 10
        else 12

// -----------------------------------------------------------------------------
// Variable-Length Little-Endian Parcel Writer / Reader
// -----------------------------------------------------------------------------

let inline private putParcels (buf: byte[]) (off: int) (nBytes: int) (lo64: uint64) (hi32: uint32) =
    let mutable k = 0
    while k < nBytes && k < 8 do
        buf.[off + k] <- byte ((lo64 >>> (k * 8)) &&& 0xFFUL)
        k <- k + 1
    while k < nBytes do
        buf.[off + k] <- byte ((hi32 >>> ((k - 8) * 8)) &&& 0xFFu)
        k <- k + 1

let inline private getLo64 (buf: byte[]) (off: int) (nBytes: int) : uint64 =
    let mutable v = 0UL
    let lim = if nBytes < 8 then nBytes else 8
    let mutable k = 0
    while k < lim do
        v <- v ||| (uint64 buf.[off + k] <<< (k * 8))
        k <- k + 1
    v

let inline private getHi32 (buf: byte[]) (off: int) (nBytes: int) : uint32 =
    let mutable v = 0u
    let mutable k = 8
    while k < nBytes do
        v <- v ||| (uint32 buf.[off + k] <<< ((k - 8) * 8))
        k <- k + 1
    v

// -----------------------------------------------------------------------------
// Binary Encoder (Exact Variable-Length AGX Parcels)
// -----------------------------------------------------------------------------

/// Encode a single AGX instruction into `buf` at `off`, returning bytes written (2..12).
let encodeInto (inst: AgxInst) (buf: byte[]) (off: int) : int =
    let len = encodedLength inst
    match inst with
    // --- 16-bit (2 bytes) ---
    | Stop ->
        putParcels buf off 2 (uint64 AgxOpcode.Stop) 0u
    | Trap ->
        putParcels buf off 2 (uint64 AgxOpcode.Trap) 0u
    | Wait slot ->
        let w = uint64 AgxOpcode.Wait ||| (uint64 (slot &&& 0x7) <<< 8)
        putParcels buf off 2 w 0u
    | ThreadgroupBarrier ->
        putParcels buf off 2 (uint64 AgxOpcode.ThreadgroupBarrier) 0u
    | MemoryBarrier ->
        putParcels buf off 2 (uint64 AgxOpcode.MemoryBarrier) 0u

    // --- 32-bit (4B) / 48-bit (6B) ---
    | GetSr (d, sr) ->
        let w =
            uint64 AgxOpcode.GetSr
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (uint64 (int d.Size &&& 1) <<< 16)
            ||| (uint64 (sr &&& 0xFF) <<< 24)
        putParcels buf off 4 w 0u

    | PopExec nest ->
        let w =
            uint64 AgxOpcode.PopExec
            ||| (uint64 (nest &&& 0x3F) <<< 8)
        putParcels buf off 4 w 0u

    | MovImm (d, imm) ->
        if len = 4 then
            let w =
                uint64 AgxOpcode.MovImm
                ||| (uint64 (d.Index &&& 0x7F) <<< 8)
                ||| (uint64 (int d.Size &&& 1) <<< 15)
                ||| (uint64 (imm &&& 0xFFFFu) <<< 16)
            putParcels buf off 4 w 0u
        else
            let w =
                uint64 (AgxOpcode.MovImm ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0x7F) <<< 8)
                ||| (uint64 (int d.Size &&& 1) <<< 15)
                ||| (uint64 imm <<< 16)
            putParcels buf off 6 w 0u

    | FAdd (d, a, b, sat) ->
        let baseOp = if d.Size = AgxSize.S32 then AgxOpcode.FAdd32 else AgxOpcode.FAdd16
        if len = 4 then
            let w =
                uint64 baseOp
                ||| (uint64 (d.Index &&& 0x3F) <<< 8)
                ||| (packShortSrc8 a <<< 16)
                ||| (packShortSrc8 b <<< 24)
            putParcels buf off 4 w 0u
        else
            let w =
                uint64 (baseOp ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0xFF) <<< 8)
                ||| (packSrc12 a <<< 16)
                ||| (packSrc12 b <<< 28)
                ||| (if sat then 1UL <<< 40 else 0UL)
            putParcels buf off 6 w 0u

    | FMul (d, a, b, sat) ->
        let baseOp = if d.Size = AgxSize.S32 then AgxOpcode.FMul32 else AgxOpcode.FMul16
        if len = 4 then
            let w =
                uint64 baseOp
                ||| (uint64 (d.Index &&& 0x3F) <<< 8)
                ||| (packShortSrc8 a <<< 16)
                ||| (packShortSrc8 b <<< 24)
            putParcels buf off 4 w 0u
        else
            let w =
                uint64 (baseOp ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0xFF) <<< 8)
                ||| (packSrc12 a <<< 16)
                ||| (packSrc12 b <<< 28)
                ||| (if sat then 1UL <<< 40 else 0UL)
            putParcels buf off 6 w 0u

    | FUnary (op, d, src, sat) ->
        let baseOp = if d.Size = AgxSize.S32 then AgxOpcode.FUnary32 else AgxOpcode.FUnary16
        let w =
            uint64 baseOp
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 src <<< 16)
            ||| (uint64 (int op &&& 0x1F) <<< 28)
            ||| (if sat then 1UL <<< 33 else 0UL)
        putParcels buf off 6 w 0u

    | BitOp (lut, d, a, b) ->
        let w =
            uint64 AgxOpcode.BitOp
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 a <<< 16)
            ||| (packSrc12 b <<< 28)
            ||| (uint64 (lut &&& 0xFuy) <<< 40)
            ||| (uint64 (int d.Size &&& 1) <<< 44)
        putParcels buf off 6 w 0u

    | Convert (op, d, src) ->
        let w =
            uint64 AgxOpcode.Convert
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 src <<< 16)
            ||| (uint64 (int op &&& 0xF) <<< 28)
            ||| (uint64 (int d.Size &&& 1) <<< 32)
            ||| (uint64 (int src.Size &&& 1) <<< 33)
        putParcels buf off 6 w 0u

    | ZsEmit (depthReg, stencilReg, writeDepth, writeStencil) ->
        let w =
            uint64 AgxOpcode.ZsEmit
            ||| (uint64 (depthReg &&& 0x7F) <<< 8)
            ||| (uint64 (stencilReg &&& 0x7F) <<< 16)
            ||| (if writeDepth then 1UL <<< 24 else 0UL)
            ||| (if writeStencil then 1UL <<< 25 else 0UL)
        putParcels buf off 6 w 0u

    | SampleMask (maskReg, killInactive) ->
        let w =
            uint64 AgxOpcode.SampleMask
            ||| (uint64 (maskReg &&& 0x7F) <<< 8)
            ||| (if killInactive then 1UL <<< 16 else 0UL)
        putParcels buf off 6 w 0u

    | QuadShuffle (d, srcReg, xorMask) ->
        let w =
            uint64 AgxOpcode.QuadShuffle
            ||| (uint64 (d.Index &&& 0x7F) <<< 8)
            ||| (uint64 (srcReg &&& 0x7F) <<< 16)
            ||| (uint64 (xorMask &&& 0x3) <<< 24)
        putParcels buf off 6 w 0u

    | JmpExecNone relBytes ->
        let w = uint64 AgxOpcode.JmpExecNone ||| (uint64 (uint32 relBytes) <<< 16)
        putParcels buf off 6 w 0u

    | JmpExecAny relBytes ->
        let w = uint64 AgxOpcode.JmpExecAny ||| (uint64 (uint32 relBytes) <<< 16)
        putParcels buf off 6 w 0u

    | IAdd (d, a, b, shift, isSub) ->
        if len = 6 then
            let w =
                uint64 AgxOpcode.IAdd
                ||| (uint64 (d.Index &&& 0xFF) <<< 8)
                ||| (uint64 (a.Index &&& 0x3F) <<< 16)
                ||| (uint64 (b.Index &&& 0x3F) <<< 24)
                ||| (if isSub then 1UL <<< 32 else 0UL)
                ||| (uint64 (int d.Size &&& 1) <<< 33)
            putParcels buf off 6 w 0u
        else
            let w =
                uint64 (AgxOpcode.IAdd ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0xFF) <<< 8)
                ||| (packSrc12 a <<< 16)
                ||| (packSrc12 b <<< 28)
                ||| (uint64 (shift &&& 0x3) <<< 40)
                ||| (if isSub then 1UL <<< 42 else 0UL)
                ||| (uint64 (int d.Size &&& 1) <<< 43)
            putParcels buf off 8 w 0u

    | LdVar (d, slot, components, mode, persp) ->
        if len = 6 then
            let w =
                uint64 AgxOpcode.LdVar
                ||| (uint64 (d.Index &&& 0x7F) <<< 8)
                ||| (uint64 (slot &&& 0xF) <<< 16)
                ||| (uint64 ((components - 1) &&& 0x3) <<< 20)
                ||| (uint64 (int mode &&& 0x3) <<< 24)
            putParcels buf off 6 w 0u
        else
            let w =
                uint64 (AgxOpcode.LdVar ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0x7F) <<< 8)
                ||| (uint64 (slot &&& 0xFF) <<< 16)
                ||| (uint64 ((components - 1) &&& 0x3) <<< 24)
                ||| (uint64 (int mode &&& 0x3) <<< 26)
                ||| (if persp then 1UL <<< 28 else 0UL)
            putParcels buf off 8 w 0u

    // --- 64-bit (8B) ---
    | FCmpSel (cond, d, a, b, tVal, fVal) ->
        let w =
            uint64 AgxOpcode.FCmpSel
            ||| (uint64 (d.Index &&& 0x7F) <<< 8)
            ||| (uint64 (int d.Size &&& 1) <<< 15)
            ||| (uint64 (int cond &&& 0x7) <<< 16)
            ||| (uint64 (a.Index &&& 0xFF) <<< 20)
            ||| (uint64 (int a.Kind &&& 0x3) <<< 28)
            ||| (uint64 (b.Index &&& 0xFF) <<< 30)
            ||| (uint64 (int b.Kind &&& 0x3) <<< 38)
            ||| (uint64 (tVal.Index &&& 0xFF) <<< 40)
            ||| (uint64 (int tVal.Kind &&& 0x3) <<< 48)
            ||| (uint64 (fVal.Index &&& 0xFF) <<< 50)
            ||| (uint64 (int fVal.Kind &&& 0x3) <<< 58)
            ||| (if a.Neg then 1UL <<< 60 else 0UL)
            ||| (if b.Neg then 1UL <<< 61 else 0UL)
            ||| (if tVal.Neg then 1UL <<< 62 else 0UL)
            ||| (if fVal.Neg then 1UL <<< 63 else 0UL)
        putParcels buf off 8 w 0u

    | ICmpSel (cond, d, a, b, tVal, fVal) ->
        let w =
            uint64 AgxOpcode.ICmpSel
            ||| (uint64 (d.Index &&& 0x7F) <<< 8)
            ||| (uint64 (int d.Size &&& 1) <<< 15)
            ||| (uint64 (int cond &&& 0xF) <<< 16)
            ||| (uint64 (a.Index &&& 0xFF) <<< 20)
            ||| (uint64 (int a.Kind &&& 0x3) <<< 28)
            ||| (uint64 (b.Index &&& 0xFF) <<< 30)
            ||| (uint64 (int b.Kind &&& 0x3) <<< 38)
            ||| (uint64 (tVal.Index &&& 0xFF) <<< 40)
            ||| (uint64 (int tVal.Kind &&& 0x3) <<< 48)
            ||| (uint64 (fVal.Index &&& 0xFF) <<< 50)
            ||| (uint64 (int fVal.Kind &&& 0x3) <<< 58)
        putParcels buf off 8 w 0u

    | FMin (d, a, b) ->
        let w =
            uint64 AgxOpcode.FMin
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 a <<< 16)
            ||| (packSrc12 b <<< 28)
            ||| (uint64 (int d.Size &&& 1) <<< 40)
        putParcels buf off 8 w 0u

    | FMax (d, a, b) ->
        let w =
            uint64 AgxOpcode.FMax
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 a <<< 16)
            ||| (packSrc12 b <<< 28)
            ||| (uint64 (int d.Size &&& 1) <<< 40)
        putParcels buf off 8 w 0u

    | Bfi (d, ins, baseVal, bitOff, width) ->
        let w =
            uint64 AgxOpcode.Bfi
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 ins <<< 16)
            ||| (packSrc12 baseVal <<< 28)
            ||| (uint64 (bitOff &&& 0x1F) <<< 40)
            ||| (uint64 (width &&& 0x3F) <<< 48)
            ||| (uint64 (int d.Size &&& 1) <<< 56)
        putParcels buf off 8 w 0u

    | Extr (sub, d, a, b, shift) ->
        let w =
            uint64 AgxOpcode.Extr
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 a <<< 16)
            ||| (packSrc12 b <<< 28)
            ||| (uint64 (int sub &&& 0x3) <<< 40)
            ||| (uint64 (shift &&& 0x1F) <<< 42)
            ||| (uint64 (int d.Size &&& 1) <<< 48)
        putParcels buf off 8 w 0u

    | Asr (d, a, shift) ->
        let w =
            uint64 AgxOpcode.Asr
            ||| (uint64 (d.Index &&& 0xFF) <<< 8)
            ||| (packSrc12 a <<< 16)
            ||| (packSrc12 shift <<< 28)
            ||| (uint64 (int d.Size &&& 1) <<< 40)
        putParcels buf off 8 w 0u

    | StackLoad (d, offsetBytes, mask, score) ->
        let w =
            uint64 AgxOpcode.StackLoad
            ||| (uint64 (d.Index &&& 0x7F) <<< 8)
            ||| (uint64 (offsetBytes &&& 0xFFFF) <<< 16)
            ||| (uint64 (mask &&& 0xF) <<< 32)
            ||| (uint64 (score &&& 0x7) <<< 36)
        putParcels buf off 8 w 0u

    | StackStore (s, offsetBytes, mask, score) ->
        let w =
            uint64 AgxOpcode.StackStore
            ||| (uint64 (s.Index &&& 0x7F) <<< 8)
            ||| (uint64 (offsetBytes &&& 0xFFFF) <<< 16)
            ||| (uint64 (mask &&& 0xF) <<< 32)
            ||| (uint64 (score &&& 0x7) <<< 36)
        putParcels buf off 8 w 0u

    | LocalLoad (d, addrReg, mask, score) ->
        let w =
            uint64 AgxOpcode.LocalLoad
            ||| (uint64 (d.Index &&& 0x7F) <<< 8)
            ||| (uint64 (addrReg &&& 0x7F) <<< 16)
            ||| (uint64 (mask &&& 0xF) <<< 24)
            ||| (uint64 (score &&& 0x7) <<< 28)
        putParcels buf off 8 w 0u

    | LocalStore (s, addrReg, mask, score) ->
        let w =
            uint64 AgxOpcode.LocalStore
            ||| (uint64 (s.Index &&& 0x7F) <<< 8)
            ||| (uint64 (addrReg &&& 0x7F) <<< 16)
            ||| (uint64 (mask &&& 0xF) <<< 24)
            ||| (uint64 (score &&& 0x7) <<< 28)
        putParcels buf off 8 w 0u

    | Atomic (op, d, baseReg, idxReg, dataReg, isSigned, isLocal, score) ->
        let w =
            uint64 AgxOpcode.Atomic
            ||| (uint64 (d.Index &&& 0x7F) <<< 8)
            ||| (uint64 (baseReg &&& 0x7F) <<< 16)
            ||| (uint64 (idxReg &&& 0x7F) <<< 24)
            ||| (uint64 (dataReg &&& 0x7F) <<< 32)
            ||| (uint64 (int op &&& 0x7) <<< 40)
            ||| (if isSigned then 1UL <<< 43 else 0UL)
            ||| (if isLocal then 1UL <<< 44 else 0UL)
            ||| (uint64 (score &&& 0x7) <<< 48)
        putParcels buf off 8 w 0u

    | LdTile (d, rtIndex, mask, fmt) ->
        let w =
            uint64 AgxOpcode.LdTile
            ||| (uint64 (d.Index &&& 0x7F) <<< 8)
            ||| (uint64 (rtIndex &&& 0x7) <<< 16)
            ||| (uint64 (mask &&& 0xF) <<< 20)
            ||| (uint64 (int fmt &&& 0x7) <<< 24)
        putParcels buf off 8 w 0u

    | StTile (s, rtIndex, mask, fmt) ->
        let w =
            uint64 AgxOpcode.StTile
            ||| (uint64 (s.Index &&& 0x7F) <<< 8)
            ||| (uint64 (rtIndex &&& 0x7) <<< 16)
            ||| (uint64 (mask &&& 0xF) <<< 20)
            ||| (uint64 (int fmt &&& 0x7) <<< 24)
        putParcels buf off 8 w 0u

    | ExecFCmp (execOp, cond, nest, a, b) ->
        let w =
            uint64 AgxOpcode.IfFCmp
            ||| (uint64 (nest &&& 0x3F) <<< 8)
            ||| (uint64 (int execOp &&& 0x3) <<< 14)
            ||| (uint64 (int cond &&& 0x7) <<< 16)
            ||| (uint64 (int a.Size &&& 1) <<< 19)
            ||| (packSrc12 a <<< 20)
            ||| (packSrc12 b <<< 32)
        putParcels buf off 8 w 0u

    | ExecICmp (execOp, cond, nest, a, b) ->
        let w =
            uint64 AgxOpcode.IfICmp
            ||| (uint64 (nest &&& 0x3F) <<< 8)
            ||| (uint64 (int execOp &&& 0x3) <<< 14)
            ||| (uint64 (int cond &&& 0xF) <<< 16)
            ||| (packSrc12 a <<< 20)
            ||| (packSrc12 b <<< 32)
            ||| (uint64 (int a.Size &&& 1) <<< 44)
        putParcels buf off 8 w 0u

    // --- 64-bit (8B) or 80-bit (10B) ---
    | IMad (d, a, b, c, isSigned) ->
        if len = 8 then
            let w =
                uint64 AgxOpcode.IMad
                ||| (uint64 (d.Index &&& 0x3F) <<< 8)
                ||| (packShortSrc8 a <<< 16)
                ||| (packShortSrc8 b <<< 24)
                ||| (packShortSrc8 c <<< 32)
                ||| (if isSigned then 1UL <<< 40 else 0UL)
                ||| (uint64 (int d.Size &&& 1) <<< 41)
            putParcels buf off 8 w 0u
        else
            let lo =
                uint64 (AgxOpcode.IMad ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0xFF) <<< 8)
                ||| (packSrc12 a <<< 16)
                ||| (packSrc12 b <<< 28)
                ||| (packSrc12 c <<< 40)
                ||| (if isSigned then 1UL <<< 52 else 0UL)
                ||| (uint64 (int d.Size &&& 1) <<< 53)
            putParcels buf off 10 lo 0u

    | DeviceLoad (d, baseReg, idx, shift, mask, fmt, score, signedIdx) ->
        if len = 8 then
            let w =
                uint64 AgxOpcode.DeviceLoad
                ||| (uint64 (d.Index &&& 0x3F) <<< 8)
                ||| (uint64 (baseReg &&& 0x3F) <<< 16)
                ||| (uint64 (idx.Index &&& 0x3F) <<< 24)
                ||| (uint64 (mask &&& 0xF) <<< 32)
                ||| (uint64 (int fmt &&& 0x3) <<< 36)
                ||| (uint64 (score &&& 0x7) <<< 40)
            putParcels buf off 8 w 0u
        else
            let lo =
                uint64 (AgxOpcode.DeviceLoad ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0x7F) <<< 8)
                ||| (uint64 (baseReg &&& 0x7F) <<< 16)
                ||| (packSrc12 idx <<< 24)
                ||| (uint64 (shift &&& 0x7) <<< 36)
                ||| (uint64 (mask &&& 0xF) <<< 40)
                ||| (uint64 (int fmt &&& 0x3) <<< 44)
                ||| (uint64 (score &&& 0x7) <<< 48)
                ||| (if signedIdx then 1UL <<< 52 else 0UL)
            putParcels buf off 10 lo 0u

    | DeviceStore (s, baseReg, idx, shift, mask, fmt, score, signedIdx) ->
        if len = 8 then
            let w =
                uint64 AgxOpcode.DeviceStore
                ||| (uint64 (s.Index &&& 0x3F) <<< 8)
                ||| (uint64 (baseReg &&& 0x3F) <<< 16)
                ||| (uint64 (idx.Index &&& 0x3F) <<< 24)
                ||| (uint64 (mask &&& 0xF) <<< 32)
                ||| (uint64 (int fmt &&& 0x3) <<< 36)
                ||| (uint64 (score &&& 0x7) <<< 40)
            putParcels buf off 8 w 0u
        else
            let lo =
                uint64 (AgxOpcode.DeviceStore ||| AgxOpcode.LengthBit)
                ||| (uint64 (s.Index &&& 0x7F) <<< 8)
                ||| (uint64 (baseReg &&& 0x7F) <<< 16)
                ||| (packSrc12 idx <<< 24)
                ||| (uint64 (shift &&& 0x7) <<< 36)
                ||| (uint64 (mask &&& 0xF) <<< 40)
                ||| (uint64 (int fmt &&& 0x3) <<< 44)
                ||| (uint64 (score &&& 0x7) <<< 48)
                ||| (if signedIdx then 1UL <<< 52 else 0UL)
            putParcels buf off 10 lo 0u

    // --- 64-bit (8B) or 96-bit (12B) ---
    | FFma (d, a, b, c, sat) ->
        let baseOp = if d.Size = AgxSize.S32 then AgxOpcode.FFma32 else AgxOpcode.FFma16
        if len = 8 then
            let w =
                uint64 baseOp
                ||| (uint64 (d.Index &&& 0x3F) <<< 8)
                ||| (packShortSrc8 a <<< 16)
                ||| (packShortSrc8 b <<< 24)
                ||| (packShortSrc8 c <<< 32)
            putParcels buf off 8 w 0u
        else
            let lo =
                uint64 (baseOp ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0xFF) <<< 8)
                ||| (packSrc12 a <<< 16)
                ||| (packSrc12 b <<< 28)
                ||| (packSrc12 c <<< 40)
                ||| (if sat then 1UL <<< 52 else 0UL)
            putParcels buf off 12 lo 0u

    // --- 80-bit (10B) or 96-bit (12B) ---
    | TextureSample (mode, dim, d, texIdx, sampIdx, coordReg, lodReg, mask, score) ->
        if len = 10 then
            let lo =
                uint64 AgxOpcode.TextureSample
                ||| (uint64 (d.Index &&& 0x7F) <<< 8)
                ||| (uint64 (int mode &&& 0x7) <<< 16)
                ||| (uint64 (int dim &&& 0x3) <<< 20)
                ||| (uint64 (texIdx &&& 0xFF) <<< 24)
                ||| (uint64 (sampIdx &&& 0xFF) <<< 32)
                ||| (uint64 (coordReg &&& 0x7F) <<< 40)
                ||| (uint64 (lodReg &&& 0x7F) <<< 48)
                ||| (uint64 (mask &&& 0xF) <<< 56)
                ||| (uint64 (score &&& 0x7) <<< 60)
            putParcels buf off 10 lo 0u
        else
            let lo =
                uint64 (AgxOpcode.TextureSample ||| AgxOpcode.LengthBit)
                ||| (uint64 (d.Index &&& 0x7F) <<< 8)
                ||| (uint64 (int mode &&& 0x7) <<< 16)
                ||| (uint64 (int dim &&& 0x3) <<< 20)
                ||| (uint64 (texIdx &&& 0xFF) <<< 24)
                ||| (uint64 (sampIdx &&& 0xFF) <<< 32)
                ||| (uint64 (coordReg &&& 0x7F) <<< 40)
                ||| (uint64 (lodReg &&& 0x7F) <<< 48)
                ||| (uint64 (mask &&& 0xF) <<< 56)
                ||| (uint64 (score &&& 0x7) <<< 60)
            let hi = uint32 ((int mode &&& 0x7) ||| ((int dim &&& 0x3) <<< 4))
            putParcels buf off 12 lo hi
    len

/// Encode a single instruction into a fresh byte[].
let encodeSingle (inst: AgxInst) : byte[] =
    let buf = Array.zeroCreate<byte> (encodedLength inst)
    encodeInto inst buf 0 |> ignore
    buf

/// Encode an entire AGX instruction array into a contiguous variable-length byte stream.
let encodeProgram (insts: AgxInst[]) : byte[] =
    let mutable total = 0
    let mutable i = 0
    while i < insts.Length do
        total <- total + encodedLength insts.[i]
        i <- i + 1
    let buf = Array.zeroCreate<byte> total
    let mutable pos = 0
    i <- 0
    while i < insts.Length do
        pos <- pos + encodeInto insts.[i] buf pos
        i <- i + 1
    buf

// -----------------------------------------------------------------------------
// Binary Decoder (Exact Variable-Length AGX Parcel Disassembler)
// -----------------------------------------------------------------------------

let inline private toSize (b: uint64) : AgxSize =
    if (b &&& 1UL) <> 0UL then AgxSize.S32 else AgxSize.S16

let inline private toFCond (v: int) : AgxFCond =
    match v &&& 7 with
    | 0 -> AgxFCond.Eq | 1 -> AgxFCond.Lt | 2 -> AgxFCond.Gt | 3 -> AgxFCond.Ne
    | 4 -> AgxFCond.Gtn | 5 -> AgxFCond.Ge | 6 -> AgxFCond.Le | _ -> AgxFCond.Ltn

let inline private toICond (v: int) : AgxICond =
    match v &&& 0xF with
    | 0 -> AgxICond.UEq | 1 -> AgxICond.ULt | 2 -> AgxICond.UGt | 3 -> AgxICond.UNe
    | 4 -> AgxICond.SLt | 5 -> AgxICond.SGt | 6 -> AgxICond.SGe | 7 -> AgxICond.SLe
    | 8 -> AgxICond.UGe | _ -> AgxICond.ULe

let inline private toExecOp (v: int) : AgxExecOp =
    match v &&& 3 with
    | 0 -> AgxExecOp.If | 1 -> AgxExecOp.Else | _ -> AgxExecOp.While

let inline private toMemFmt (v: int) : AgxMemFormat =
    match v &&& 3 with
    | 0 -> AgxMemFormat.I8 | 1 -> AgxMemFormat.I16 | _ -> AgxMemFormat.I32

let inline private toTexMode (v: int) : AgxTexMode =
    match v &&& 7 with
    | 0 -> AgxTexMode.Sample2D | 1 -> AgxTexMode.SampleLod | 2 -> AgxTexMode.SampleGrad
    | 3 -> AgxTexMode.TexelFetch | 4 -> AgxTexMode.TextureSize | _ -> AgxTexMode.SampleCube

let inline private toTexDim (v: int) : AgxTexDim =
    match v &&& 3 with
    | 0 -> AgxTexDim.Dim2D | 1 -> AgxTexDim.Dim2DArray | 2 -> AgxTexDim.DimCube | _ -> AgxTexDim.Dim3D

let inline private toTileFmt (v: int) : AgxTileFormat =
    match v &&& 7 with
    | 0 -> AgxTileFormat.RGBA8Unorm | 1 -> AgxTileFormat.BGRA8Unorm
    | 2 -> AgxTileFormat.RGBA16Float | 3 -> AgxTileFormat.RGBA32Float
    | _ -> AgxTileFormat.R32Float

let inline private toFUnaryOp (v: int) : AgxFUnaryOp =
    match v &&& 0x1F with
    | 0 -> AgxFUnaryOp.FMov | 1 -> AgxFUnaryOp.Floor | 2 -> AgxFUnaryOp.Ceil
    | 3 -> AgxFUnaryOp.Trunc | 4 -> AgxFUnaryOp.Rint | 5 -> AgxFUnaryOp.FRcp
    | 6 -> AgxFUnaryOp.FRsq | 7 -> AgxFUnaryOp.FLog2 | 8 -> AgxFUnaryOp.FExp2
    | 9 -> AgxFUnaryOp.FSinPt1 | _ -> AgxFUnaryOp.FSinPt2

let inline private toConvertOp (v: int) : AgxConvertOp =
    match v &&& 0xF with
    | 0 -> AgxConvertOp.F2I | 1 -> AgxConvertOp.I2F | 2 -> AgxConvertOp.F2U
    | 3 -> AgxConvertOp.U2F | 4 -> AgxConvertOp.F16ToF32 | _ -> AgxConvertOp.F32ToF16

let inline private toAtomicOp (v: int) : AgxAtomicOp =
    match v &&& 7 with
    | 0 -> AgxAtomicOp.Add | 1 -> AgxAtomicOp.Min | 2 -> AgxAtomicOp.Max
    | 3 -> AgxAtomicOp.And | 4 -> AgxAtomicOp.Or | 5 -> AgxAtomicOp.Xor
    | _ -> AgxAtomicOp.Xchg

let inline private toShiftSub (v: int) : AgxShiftSubOp =
    match v &&& 3 with
    | 0 -> AgxShiftSubOp.Extr | 1 -> AgxShiftSubOp.Lsl | _ -> AgxShiftSubOp.Lsr

let inline private toInterpMode (v: int) : AgxInterpMode =
    match v &&& 3 with
    | 0 -> AgxInterpMode.Smooth | 1 -> AgxInterpMode.Flat | _ -> AgxInterpMode.Linear

let inline private unpackCmpSrc (idxBits: uint64) (kindBits: uint64) (negBit: bool) (sz: AgxSize) : AgxSrc =
    let kind =
        match int (kindBits &&& 3UL) with
        | 1 -> AgxSrcKind.Uniform
        | 2 -> AgxSrcKind.Imm8
        | _ -> AgxSrcKind.Gpr
    let idx = int (idxBits &&& 0xFFUL)
    { Kind = kind
      Index = if kind = AgxSrcKind.Gpr && sz = AgxSize.S32 then idx &&& 0x7F else idx
      Size = sz
      Abs = false
      Neg = negBit }

/// Decode one variable-length AGX instruction at `off`, returning `(inst, bytesConsumed)`.
let decodeAt (buf: byte[]) (off: int) : Result<AgxInst * int, DecodeError> =
    if off < 0 || off + 2 > buf.Length then
        Error (TruncatedStream (off, 2, buf.Length - off))
    else
        let op0 = buf.[off]
        let isLong = (op0 &&& AgxOpcode.LengthBit) <> 0uy
        let baseOp = op0 &&& 0x7Fuy
        let need (n: int) (f: uint64 -> uint32 -> AgxInst) =
            if off + n > buf.Length then
                Error (TruncatedStream (off, n, buf.Length - off))
            else
                Ok (f (getLo64 buf off n) (getHi32 buf off n), n)

        if op0 = AgxOpcode.Stop then
            Ok (Stop, 2)
        elif op0 = AgxOpcode.Trap then
            Ok (Trap, 2)
        elif op0 = AgxOpcode.Wait then
            need 2 (fun w _ -> Wait (int ((w >>> 8) &&& 7UL)))
        elif op0 = AgxOpcode.ThreadgroupBarrier then
            Ok (ThreadgroupBarrier, 2)
        elif op0 = AgxOpcode.MemoryBarrier then
            Ok (MemoryBarrier, 2)
        elif op0 = AgxOpcode.GetSr then
            need 4 (fun w _ ->
                let sz = toSize (w >>> 16)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let sr = int ((w >>> 24) &&& 0xFFUL)
                GetSr ({ Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }, sr))
        elif op0 = AgxOpcode.PopExec then
            need 4 (fun w _ -> PopExec (int ((w >>> 8) &&& 0x3FUL)))
        elif op0 = AgxOpcode.JmpExecNone then
            need 6 (fun w _ -> JmpExecNone (int32 ((w >>> 16) &&& 0xFFFFFFFFUL)))
        elif op0 = AgxOpcode.JmpExecAny then
            need 6 (fun w _ -> JmpExecAny (int32 ((w >>> 16) &&& 0xFFFFFFFFUL)))
        elif baseOp = AgxOpcode.MovImm then
            let n = if isLong then 6 else 4
            need n (fun w _ ->
                let sz = toSize (w >>> 15)
                let idx = int ((w >>> 8) &&& 0x7FUL)
                let imm = if isLong then uint32 ((w >>> 16) &&& 0xFFFFFFFFUL) else uint32 ((w >>> 16) &&& 0xFFFFUL)
                MovImm ({ Index = idx; Size = sz }, imm))
        elif baseOp = AgxOpcode.FAdd32 || baseOp = AgxOpcode.FAdd16 then
            let sz = if baseOp = AgxOpcode.FAdd32 then AgxSize.S32 else AgxSize.S16
            if not isLong then
                need 4 (fun w _ ->
                    let d = { Index = int ((w >>> 8) &&& 0x3FUL); Size = sz }
                    let a = unpackShortSrc8 (w >>> 16) sz
                    let b = unpackShortSrc8 (w >>> 24) sz
                    FAdd (d, a, b, false))
            else
                need 6 (fun w _ ->
                    let idx = int ((w >>> 8) &&& 0xFFUL)
                    let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                    let a = unpackSrc12 (w >>> 16) sz
                    let b = unpackSrc12 (w >>> 28) sz
                    let sat = ((w >>> 40) &&& 1UL) <> 0UL
                    FAdd (d, a, b, sat))
        elif baseOp = AgxOpcode.FMul32 || baseOp = AgxOpcode.FMul16 then
            let sz = if baseOp = AgxOpcode.FMul32 then AgxSize.S32 else AgxSize.S16
            if not isLong then
                need 4 (fun w _ ->
                    let d = { Index = int ((w >>> 8) &&& 0x3FUL); Size = sz }
                    let a = unpackShortSrc8 (w >>> 16) sz
                    let b = unpackShortSrc8 (w >>> 24) sz
                    FMul (d, a, b, false))
            else
                need 6 (fun w _ ->
                    let idx = int ((w >>> 8) &&& 0xFFUL)
                    let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                    let a = unpackSrc12 (w >>> 16) sz
                    let b = unpackSrc12 (w >>> 28) sz
                    let sat = ((w >>> 40) &&& 1UL) <> 0UL
                    FMul (d, a, b, sat))
        elif baseOp = AgxOpcode.FFma32 || baseOp = AgxOpcode.FFma16 then
            let sz = if baseOp = AgxOpcode.FFma32 then AgxSize.S32 else AgxSize.S16
            if not isLong then
                need 8 (fun w _ ->
                    let d = { Index = int ((w >>> 8) &&& 0x3FUL); Size = sz }
                    let a = unpackShortSrc8 (w >>> 16) sz
                    let b = unpackShortSrc8 (w >>> 24) sz
                    let c = unpackShortSrc8 (w >>> 32) sz
                    FFma (d, a, b, c, false))
            else
                need 12 (fun w _ ->
                    let idx = int ((w >>> 8) &&& 0xFFUL)
                    let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                    let a = unpackSrc12 (w >>> 16) sz
                    let b = unpackSrc12 (w >>> 28) sz
                    let c = unpackSrc12 (w >>> 40) sz
                    let sat = ((w >>> 52) &&& 1UL) <> 0UL
                    FFma (d, a, b, c, sat))
        elif op0 = AgxOpcode.FUnary32 || op0 = AgxOpcode.FUnary16 then
            let sz = if op0 = AgxOpcode.FUnary32 then AgxSize.S32 else AgxSize.S16
            need 6 (fun w _ ->
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                let s = unpackSrc12 (w >>> 16) sz
                let op = toFUnaryOp (int ((w >>> 28) &&& 0x1FUL))
                let sat = ((w >>> 33) &&& 1UL) <> 0UL
                FUnary (op, d, s, sat))
        elif op0 = AgxOpcode.FCmpSel then
            need 8 (fun w _ ->
                let sz = toSize (w >>> 15)
                let d = { Index = int ((w >>> 8) &&& 0x7FUL); Size = sz }
                let cond = toFCond (int ((w >>> 16) &&& 7UL))
                let a = unpackCmpSrc (w >>> 20) (w >>> 28) (((w >>> 60) &&& 1UL) <> 0UL) sz
                let b = unpackCmpSrc (w >>> 30) (w >>> 38) (((w >>> 61) &&& 1UL) <> 0UL) sz
                let tVal = unpackCmpSrc (w >>> 40) (w >>> 48) (((w >>> 62) &&& 1UL) <> 0UL) sz
                let fVal = unpackCmpSrc (w >>> 50) (w >>> 58) (((w >>> 63) &&& 1UL) <> 0UL) sz
                FCmpSel (cond, d, a, b, tVal, fVal))
        elif op0 = AgxOpcode.ICmpSel then
            need 8 (fun w _ ->
                let sz = toSize (w >>> 15)
                let d = { Index = int ((w >>> 8) &&& 0x7FUL); Size = sz }
                let cond = toICond (int ((w >>> 16) &&& 0xFUL))
                let a = unpackCmpSrc (w >>> 20) (w >>> 28) false sz
                let b = unpackCmpSrc (w >>> 30) (w >>> 38) false sz
                let tVal = unpackCmpSrc (w >>> 40) (w >>> 48) false sz
                let fVal = unpackCmpSrc (w >>> 50) (w >>> 58) false sz
                ICmpSel (cond, d, a, b, tVal, fVal))
        elif op0 = AgxOpcode.FMin then
            need 8 (fun w _ ->
                let sz = toSize (w >>> 40)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                FMin (d, unpackSrc12 (w >>> 16) sz, unpackSrc12 (w >>> 28) sz))
        elif op0 = AgxOpcode.FMax then
            need 8 (fun w _ ->
                let sz = toSize (w >>> 40)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                FMax (d, unpackSrc12 (w >>> 16) sz, unpackSrc12 (w >>> 28) sz))
        elif baseOp = AgxOpcode.IAdd then
            if not isLong then
                need 6 (fun w _ ->
                    let sz = toSize (w >>> 33)
                    let idx = int ((w >>> 8) &&& 0xFFUL)
                    let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                    let a = { Kind = AgxSrcKind.Gpr; Index = int ((w >>> 16) &&& 0x3FUL); Size = sz; Abs = false; Neg = false }
                    let b = { Kind = AgxSrcKind.Gpr; Index = int ((w >>> 24) &&& 0x3FUL); Size = sz; Abs = false; Neg = false }
                    let isSub = ((w >>> 32) &&& 1UL) <> 0UL
                    IAdd (d, a, b, 0, isSub))
            else
                need 8 (fun w _ ->
                    let sz = toSize (w >>> 43)
                    let idx = int ((w >>> 8) &&& 0xFFUL)
                    let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                    let a = unpackSrc12 (w >>> 16) sz
                    let b = unpackSrc12 (w >>> 28) sz
                    let sh = int ((w >>> 40) &&& 3UL)
                    let isSub = ((w >>> 42) &&& 1UL) <> 0UL
                    IAdd (d, a, b, sh, isSub))
        elif baseOp = AgxOpcode.IMad then
            if not isLong then
                need 8 (fun w _ ->
                    let sz = toSize (w >>> 41)
                    let d = { Index = int ((w >>> 8) &&& 0x3FUL); Size = sz }
                    let a = unpackShortSrc8 (w >>> 16) sz
                    let b = unpackShortSrc8 (w >>> 24) sz
                    let c = unpackShortSrc8 (w >>> 32) sz
                    let isSigned = ((w >>> 40) &&& 1UL) <> 0UL
                    IMad (d, a, b, c, isSigned))
            else
                need 10 (fun w _ ->
                    let sz = toSize (w >>> 53)
                    let idx = int ((w >>> 8) &&& 0xFFUL)
                    let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                    let a = unpackSrc12 (w >>> 16) sz
                    let b = unpackSrc12 (w >>> 28) sz
                    let c = unpackSrc12 (w >>> 40) sz
                    let isSigned = ((w >>> 52) &&& 1UL) <> 0UL
                    IMad (d, a, b, c, isSigned))
        elif op0 = AgxOpcode.BitOp then
            need 6 (fun w _ ->
                let sz = toSize (w >>> 44)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                let a = unpackSrc12 (w >>> 16) sz
                let b = unpackSrc12 (w >>> 28) sz
                let lut = byte ((w >>> 40) &&& 0xFUL)
                BitOp (lut, d, a, b))
        elif op0 = AgxOpcode.Bfi then
            need 8 (fun w _ ->
                let sz = toSize (w >>> 56)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                let ins = unpackSrc12 (w >>> 16) sz
                let bv = unpackSrc12 (w >>> 28) sz
                let bitOff = int ((w >>> 40) &&& 0x1FUL)
                let width = int ((w >>> 48) &&& 0x3FUL)
                Bfi (d, ins, bv, bitOff, width))
        elif op0 = AgxOpcode.Extr then
            need 8 (fun w _ ->
                let sz = toSize (w >>> 48)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                let a = unpackSrc12 (w >>> 16) sz
                let b = unpackSrc12 (w >>> 28) sz
                let sub = toShiftSub (int ((w >>> 40) &&& 3UL))
                let sh = int ((w >>> 42) &&& 0x1FUL)
                Extr (sub, d, a, b, sh))
        elif op0 = AgxOpcode.Asr then
            need 8 (fun w _ ->
                let sz = toSize (w >>> 40)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if sz = AgxSize.S32 then idx &&& 0x7F else idx); Size = sz }
                let a = unpackSrc12 (w >>> 16) sz
                let sh = unpackSrc12 (w >>> 28) sz
                Asr (d, a, sh))
        elif op0 = AgxOpcode.Convert then
            need 6 (fun w _ ->
                let dsz = toSize (w >>> 32)
                let ssz = toSize (w >>> 33)
                let idx = int ((w >>> 8) &&& 0xFFUL)
                let d = { Index = (if dsz = AgxSize.S32 then idx &&& 0x7F else idx); Size = dsz }
                let s = unpackSrc12 (w >>> 16) ssz
                let op = toConvertOp (int ((w >>> 28) &&& 0xFUL))
                Convert (op, d, s))
        elif baseOp = AgxOpcode.DeviceLoad then
            if not isLong then
                need 8 (fun w _ ->
                    let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x3FUL))
                    let br = int ((w >>> 16) &&& 0x3FUL)
                    let idx = AgxSrc.gpr32 (int ((w >>> 24) &&& 0x3FUL))
                    let mask = int ((w >>> 32) &&& 0xFUL)
                    let fmt = toMemFmt (int ((w >>> 36) &&& 3UL))
                    let sc = int ((w >>> 40) &&& 7UL)
                    DeviceLoad (d, br, idx, 0, mask, fmt, sc, false))
            else
                need 10 (fun w _ ->
                    let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                    let br = int ((w >>> 16) &&& 0x7FUL)
                    let idx = unpackSrc12 (w >>> 24) AgxSize.S32
                    let sh = int ((w >>> 36) &&& 7UL)
                    let mask = int ((w >>> 40) &&& 0xFUL)
                    let fmt = toMemFmt (int ((w >>> 44) &&& 3UL))
                    let sc = int ((w >>> 48) &&& 7UL)
                    let sIdx = ((w >>> 52) &&& 1UL) <> 0UL
                    DeviceLoad (d, br, idx, sh, mask, fmt, sc, sIdx))
        elif baseOp = AgxOpcode.DeviceStore then
            if not isLong then
                need 8 (fun w _ ->
                    let s = AgxDst.gpr32 (int ((w >>> 8) &&& 0x3FUL))
                    let br = int ((w >>> 16) &&& 0x3FUL)
                    let idx = AgxSrc.gpr32 (int ((w >>> 24) &&& 0x3FUL))
                    let mask = int ((w >>> 32) &&& 0xFUL)
                    let fmt = toMemFmt (int ((w >>> 36) &&& 3UL))
                    let sc = int ((w >>> 40) &&& 7UL)
                    DeviceStore (s, br, idx, 0, mask, fmt, sc, false))
            else
                need 10 (fun w _ ->
                    let s = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                    let br = int ((w >>> 16) &&& 0x7FUL)
                    let idx = unpackSrc12 (w >>> 24) AgxSize.S32
                    let sh = int ((w >>> 36) &&& 7UL)
                    let mask = int ((w >>> 40) &&& 0xFUL)
                    let fmt = toMemFmt (int ((w >>> 44) &&& 3UL))
                    let sc = int ((w >>> 48) &&& 7UL)
                    let sIdx = ((w >>> 52) &&& 1UL) <> 0UL
                    DeviceStore (s, br, idx, sh, mask, fmt, sc, sIdx))
        elif op0 = AgxOpcode.StackLoad then
            need 8 (fun w _ ->
                let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let offB = int ((w >>> 16) &&& 0xFFFFUL)
                let mask = int ((w >>> 32) &&& 0xFUL)
                let sc = int ((w >>> 36) &&& 7UL)
                StackLoad (d, offB, mask, sc))
        elif op0 = AgxOpcode.StackStore then
            need 8 (fun w _ ->
                let s = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let offB = int ((w >>> 16) &&& 0xFFFFUL)
                let mask = int ((w >>> 32) &&& 0xFUL)
                let sc = int ((w >>> 36) &&& 7UL)
                StackStore (s, offB, mask, sc))
        elif op0 = AgxOpcode.LocalLoad then
            need 8 (fun w _ ->
                let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let ar = int ((w >>> 16) &&& 0x7FUL)
                let mask = int ((w >>> 24) &&& 0xFUL)
                let sc = int ((w >>> 28) &&& 7UL)
                LocalLoad (d, ar, mask, sc))
        elif op0 = AgxOpcode.LocalStore then
            need 8 (fun w _ ->
                let s = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let ar = int ((w >>> 16) &&& 0x7FUL)
                let mask = int ((w >>> 24) &&& 0xFUL)
                let sc = int ((w >>> 28) &&& 7UL)
                LocalStore (s, ar, mask, sc))
        elif op0 = AgxOpcode.Atomic then
            need 8 (fun w _ ->
                let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let br = int ((w >>> 16) &&& 0x7FUL)
                let ir = int ((w >>> 24) &&& 0x7FUL)
                let dr = int ((w >>> 32) &&& 0x7FUL)
                let op = toAtomicOp (int ((w >>> 40) &&& 7UL))
                let isSigned = ((w >>> 43) &&& 1UL) <> 0UL
                let isLocal = ((w >>> 44) &&& 1UL) <> 0UL
                let sc = int ((w >>> 48) &&& 7UL)
                Atomic (op, d, br, ir, dr, isSigned, isLocal, sc))
        elif baseOp = AgxOpcode.TextureSample then
            let n = if isLong then 12 else 10
            need n (fun w _ ->
                let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let mode = toTexMode (int ((w >>> 16) &&& 7UL))
                let dim = toTexDim (int ((w >>> 20) &&& 3UL))
                let texIdx = int ((w >>> 24) &&& 0xFFUL)
                let sampIdx = int ((w >>> 32) &&& 0xFFUL)
                let cr = int ((w >>> 40) &&& 0x7FUL)
                let lr = int ((w >>> 48) &&& 0x7FUL)
                let mask = int ((w >>> 56) &&& 0xFUL)
                let sc = int ((w >>> 60) &&& 7UL)
                TextureSample (mode, dim, d, texIdx, sampIdx, cr, lr, mask, sc))
        elif baseOp = AgxOpcode.LdVar then
            if not isLong then
                need 6 (fun w _ ->
                    let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                    let slot = int ((w >>> 16) &&& 0xFUL)
                    let comps = int ((w >>> 20) &&& 3UL) + 1
                    let mode = toInterpMode (int ((w >>> 24) &&& 3UL))
                    LdVar (d, slot, comps, mode, false))
            else
                need 8 (fun w _ ->
                    let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                    let slot = int ((w >>> 16) &&& 0xFFUL)
                    let comps = int ((w >>> 24) &&& 3UL) + 1
                    let mode = toInterpMode (int ((w >>> 26) &&& 3UL))
                    let persp = ((w >>> 28) &&& 1UL) <> 0UL
                    LdVar (d, slot, comps, mode, persp))
        elif op0 = AgxOpcode.LdTile then
            need 8 (fun w _ ->
                let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let rt = int ((w >>> 16) &&& 7UL)
                let mask = int ((w >>> 20) &&& 0xFUL)
                let fmt = toTileFmt (int ((w >>> 24) &&& 7UL))
                LdTile (d, rt, mask, fmt))
        elif op0 = AgxOpcode.StTile then
            need 8 (fun w _ ->
                let s = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let rt = int ((w >>> 16) &&& 7UL)
                let mask = int ((w >>> 20) &&& 0xFUL)
                let fmt = toTileFmt (int ((w >>> 24) &&& 7UL))
                StTile (s, rt, mask, fmt))
        elif op0 = AgxOpcode.ZsEmit then
            need 6 (fun w _ ->
                let dr = int ((w >>> 8) &&& 0x7FUL)
                let sr = int ((w >>> 16) &&& 0x7FUL)
                let wd = ((w >>> 24) &&& 1UL) <> 0UL
                let ws = ((w >>> 25) &&& 1UL) <> 0UL
                ZsEmit (dr, sr, wd, ws))
        elif op0 = AgxOpcode.SampleMask then
            need 6 (fun w _ ->
                let mr = int ((w >>> 8) &&& 0x7FUL)
                let ki = ((w >>> 16) &&& 1UL) <> 0UL
                SampleMask (mr, ki))
        elif op0 = AgxOpcode.QuadShuffle then
            need 6 (fun w _ ->
                let d = AgxDst.gpr32 (int ((w >>> 8) &&& 0x7FUL))
                let sr = int ((w >>> 16) &&& 0x7FUL)
                let xm = int ((w >>> 24) &&& 3UL)
                QuadShuffle (d, sr, xm))
        elif op0 = AgxOpcode.IfFCmp then
            need 8 (fun w _ ->
                let nest = int ((w >>> 8) &&& 0x3FUL)
                let eop = toExecOp (int ((w >>> 14) &&& 3UL))
                let cond = toFCond (int ((w >>> 16) &&& 7UL))
                let sz = toSize (w >>> 19)
                let a = unpackSrc12 (w >>> 20) sz
                let b = unpackSrc12 (w >>> 32) sz
                ExecFCmp (eop, cond, nest, a, b))
        elif op0 = AgxOpcode.IfICmp then
            need 8 (fun w _ ->
                let nest = int ((w >>> 8) &&& 0x3FUL)
                let eop = toExecOp (int ((w >>> 14) &&& 3UL))
                let cond = toICond (int ((w >>> 16) &&& 0xFUL))
                let sz = toSize (w >>> 44)
                let a = unpackSrc12 (w >>> 20) sz
                let b = unpackSrc12 (w >>> 32) sz
                ExecICmp (eop, cond, nest, a, b))
        else
            Error (UnknownOpcode (off, op0))

/// Decode a complete variable-length AGX binary stream into an array of `(byteOffset, AgxInst)`.
let decodeProgram (buf: byte[]) : Result<(int * AgxInst)[], DecodeError> =
    let mutable cap = if buf.Length / 4 < 16 then 16 else buf.Length / 4
    let mutable arr = Array.zeroCreate<int * AgxInst> cap
    let mutable count = 0
    let mutable pos = 0
    let mutable err : DecodeError voption = ValueNone
    while pos < buf.Length && err.IsNone do
        match decodeAt buf pos with
        | Error e -> err <- ValueSome e
        | Ok (ins, len) ->
            if count >= cap then
                let next = Array.zeroCreate<int * AgxInst> (cap * 2)
                let mutable j = 0
                while j < count do next.[j] <- arr.[j]; j <- j + 1
                arr <- next
                cap <- cap * 2
            arr.[count] <- (pos, ins)
            count <- count + 1
            pos <- pos + len
    match err with
    | ValueSome e -> Error e
    | ValueNone -> Ok (Array.init count (fun i -> arr.[i]))

/// Freestanding Asahi-style mnemonic printer (zero sprintf).
let formatDst (d: AgxDst) : string =
    if d.Size = AgxSize.S32 then "r" + string d.Index
    else "r" + string (d.Index >>> 1) + (if (d.Index &&& 1) = 0 then "l" else "h")

let formatSrc (s: AgxSrc) : string =
    let core =
        match s.Kind with
        | AgxSrcKind.Gpr ->
            if s.Size = AgxSize.S32 then "r" + string s.Index
            else "r" + string (s.Index >>> 1) + (if (s.Index &&& 1) = 0 then "l" else "h")
        | AgxSrcKind.Uniform -> "u" + string s.Index
        | _ -> "#" + string s.Index
    let a = if s.Abs then "|" + core + "|" else core
    if s.Neg then "-" + a else a

let formatInst (inst: AgxInst) : string =
    match inst with
    | FAdd (d, a, b, sat) -> (if sat then "fadd.sat " else "fadd ") + formatDst d + ", " + formatSrc a + ", " + formatSrc b
    | FMul (d, a, b, sat) -> (if sat then "fmul.sat " else "fmul ") + formatDst d + ", " + formatSrc a + ", " + formatSrc b
    | FFma (d, a, b, c, sat) -> (if sat then "ffma.sat " else "ffma ") + formatDst d + ", " + formatSrc a + ", " + formatSrc b + ", " + formatSrc c
    | FUnary (op, d, s, _) ->
        let mnem =
            match op with
            | AgxFUnaryOp.FMov -> "fmov" | AgxFUnaryOp.Floor -> "floor" | AgxFUnaryOp.Ceil -> "ceil"
            | AgxFUnaryOp.Trunc -> "trunc" | AgxFUnaryOp.Rint -> "rint" | AgxFUnaryOp.FRcp -> "frcp"
            | AgxFUnaryOp.FRsq -> "frsq" | AgxFUnaryOp.FLog2 -> "flog2" | AgxFUnaryOp.FExp2 -> "fexp2"
            | AgxFUnaryOp.FSinPt1 -> "fsin_pt_1" | _ -> "fsin_pt_2"
        mnem + " " + formatDst d + ", " + formatSrc s
    | FCmpSel (_, d, a, b, t, f) -> "fcmpsel " + formatDst d + ", " + formatSrc a + ", " + formatSrc b + ", " + formatSrc t + ", " + formatSrc f
    | FMin (d, a, b) -> "fmin " + formatDst d + ", " + formatSrc a + ", " + formatSrc b
    | FMax (d, a, b) -> "fmax " + formatDst d + ", " + formatSrc a + ", " + formatSrc b
    | IAdd (d, a, b, sh, isSub) -> (if isSub then "isub " else "iadd ") + formatDst d + ", " + formatSrc a + ", " + formatSrc b + (if sh > 0 then " << " + string sh else "")
    | IMad (d, a, b, c, _) -> "imad " + formatDst d + ", " + formatSrc a + ", " + formatSrc b + ", " + formatSrc c
    | BitOp (lut, d, a, b) -> "bitop." + string (int lut) + " " + formatDst d + ", " + formatSrc a + ", " + formatSrc b
    | Bfi (d, ins, bv, off, w) -> "bfi " + formatDst d + ", " + formatSrc ins + ", " + formatSrc bv + ", #" + string off + ", #" + string w
    | Extr (sub, d, a, b, sh) ->
        let m = match sub with AgxShiftSubOp.Lsl -> "lsl" | AgxShiftSubOp.Lsr -> "lsr" | _ -> "extr"
        m + " " + formatDst d + ", " + formatSrc a + ", " + formatSrc b + ", #" + string sh
    | Asr (d, a, sh) -> "asr " + formatDst d + ", " + formatSrc a + ", " + formatSrc sh
    | ICmpSel (_, d, a, b, t, f) -> "icmpsel " + formatDst d + ", " + formatSrc a + ", " + formatSrc b + ", " + formatSrc t + ", " + formatSrc f
    | MovImm (d, imm) -> "mov_imm " + formatDst d + ", " + string imm
    | Convert (_, d, s) -> "convert " + formatDst d + ", " + formatSrc s
    | DeviceLoad (d, br, idx, sh, m, _, sc, _) -> "device_load " + formatDst d + ", r" + string br + ", " + formatSrc idx + " << " + string sh + " mask=" + string m + " sb=" + string sc
    | DeviceStore (s, br, idx, sh, m, _, sc, _) -> "device_store " + formatDst s + ", r" + string br + ", " + formatSrc idx + " << " + string sh + " mask=" + string m + " sb=" + string sc
    | StackLoad (d, offB, m, _) -> "stack_load " + formatDst d + ", [sp+" + string offB + "] mask=" + string m
    | StackStore (s, offB, m, _) -> "stack_store " + formatDst s + ", [sp+" + string offB + "] mask=" + string m
    | LocalLoad (d, ar, m, _) -> "local_load " + formatDst d + ", r" + string ar + " mask=" + string m
    | LocalStore (s, ar, m, _) -> "local_store " + formatDst s + ", r" + string ar + " mask=" + string m
    | Atomic (_, d, br, ir, dr, _, loc, _) -> (if loc then "local_atomic " else "device_atomic ") + formatDst d + ", r" + string br + ", r" + string ir + ", r" + string dr
    | TextureSample (_, _, d, ti, si, cr, lr, m, _) -> "texture_sample " + formatDst d + ", t" + string ti + ", s" + string si + ", r" + string cr + ", r" + string lr + " mask=" + string m
    | GetSr (d, sr) -> "get_sr " + formatDst d + ", sr" + string sr
    | LdVar (d, slot, c, _, _) -> "ld_var " + formatDst d + ", cf" + string slot + " (" + string c + ")"
    | LdTile (d, rt, m, _) -> "ld_tile " + formatDst d + ", rt" + string rt + " mask=" + string m
    | StTile (s, rt, m, _) -> "st_tile " + formatDst s + ", rt" + string rt + " mask=" + string m
    | ZsEmit (dr, sr, wd, ws) -> "zs_emit r" + string dr + ", r" + string sr + (if wd then " z" else "") + (if ws then " s" else "")
    | SampleMask (mr, ki) -> "sample_mask r" + string mr + (if ki then " kill" else "")
    | QuadShuffle (d, sr, xm) -> "quad_shuffle " + formatDst d + ", r" + string sr + ", ^" + string xm
    | ExecFCmp (eop, _, n, a, b) ->
        let m = match eop with AgxExecOp.If -> "if_fcmp" | AgxExecOp.Else -> "else_fcmp" | _ -> "while_fcmp"
        m + " n=" + string n + " " + formatSrc a + ", " + formatSrc b
    | ExecICmp (eop, _, n, a, b) ->
        let m = match eop with AgxExecOp.If -> "if_icmp" | AgxExecOp.Else -> "else_icmp" | _ -> "while_icmp"
        m + " n=" + string n + " " + formatSrc a + ", " + formatSrc b
    | PopExec n -> "pop_exec " + string n
    | JmpExecNone r -> "jmp_exec_none " + string r
    | JmpExecAny r -> "jmp_exec_any " + string r
    | Wait s -> "wait " + string s
    | ThreadgroupBarrier -> "threadgroup_barrier"
    | MemoryBarrier -> "memory_barrier"
    | Trap -> "trap"
    | Stop -> "stop"
