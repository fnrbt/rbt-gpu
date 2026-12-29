module Gpu.Intel.LegacyEu

// SKL/KBL compute and graphics instructions (SKL PRM Vol 2a, EU ISA).
// Decode the original bytes at their GPU VA. Only semantic operands and
// execution are shared with Xe; opcodes, regions and messages are pre-Xe.
open System
open System.Numerics
open Gpu.Intel.Gen12Types
open Gpu.Intel.Gen12Decode
open Gpu.Intel.Gen12Emu

let private unsupported detail = raise (NotSupportedException("Gen9 EU: " + detail))

let private opcodes =
    let ops = Array.create 128 Ops.ILLEGAL
    for hw, name in [ 1,"mov"; 2,"sel"; 4,"not"; 5,"and"; 6,"or"; 7,"xor"; 8,"shr"; 9,"shl"
                      12,"asr"; 16,"cmp"; 18,"csel"; 23,"bfrev"; 24,"bfe"; 25,"bfi1"; 26,"bfi2"
                      34,"if"; 36,"else"; 37,"endif"; 39,"while"; 40,"break"; 41,"continue"
                      49,"send"; 50,"sendc"; 51,"send"; 52,"sendc"; 56,"math"
                      64,"add"; 65,"mul"; 66,"avg"; 67,"frc"; 68,"rndu"; 69,"rndd"; 70,"rnde"
                      71,"rndz"; 72,"mac"; 73,"mach"; 74,"lzd"; 75,"fbh"; 76,"fbl"; 77,"cbit"
                      78,"addc"; 79,"subb"; 90,"pln"; 91,"mad"; 92,"lrp"; 126,"nop" ] do
        ops.[hw] <- Ops.idx name
    ops

// Gen9 EU compact instruction tables (SKL PRM, Compact Instruction Format;
// same hardware indices as Mesa brw_eu_compact.c gfx8_* tables).
let private control =
    [| 0x2UL; 0x4000UL; 0x4001UL; 0x4002UL; 0x4003UL; 0x4004UL; 0x4005UL; 0x4007UL
       0x4008UL; 0x4009UL; 0x400dUL; 0x6000UL; 0x6001UL; 0x6002UL; 0x6003UL; 0x6004UL
       0x6005UL; 0x6007UL; 0x6009UL; 0x600dUL; 0x6010UL; 0x6100UL; 0x8000UL; 0x8002UL
       0x8004UL; 0x8100UL; 0x16000UL; 0x16010UL; 0x18000UL; 0x18100UL; 0x28000UL; 0x28100UL |]
let private datatype =
    [| 0x40001UL; 0x40040UL; 0x40041UL; 0x400c1UL; 0x4015dUL; 0x405ddUL; 0x40741UL; 0x40745UL
       0x4075dUL; 0x41041UL; 0x43040UL; 0x43041UL; 0x45145UL; 0x47144UL; 0x47145UL; 0x5c75dUL
       0x5d71dUL; 0x5d75cUL; 0x5d75dUL; 0x5f75cUL; 0x40cUL; 0x4005dUL; 0x40145UL; 0x41040UL
       0x45144UL; 0x47104UL; 0x49209UL; 0x5775dUL; 0x5f75dUL; 0x4f34cUL; 0x49248UL; 0x4b248UL |]
let private subreg =
    [| 0x0UL; 0x1UL; 0x8UL; 0xfUL; 0x10UL; 0x80UL; 0x100UL; 0x180UL
       0x200UL; 0x210UL; 0x280UL; 0x1000UL; 0x1001UL; 0x1081UL; 0x1082UL; 0x1083UL
       0x1084UL; 0x1087UL; 0x1088UL; 0x108eUL; 0x108fUL; 0x1180UL; 0x11e8UL; 0x2000UL
       0x2180UL; 0x3000UL; 0x3c87UL; 0x4000UL; 0x5000UL; 0x6000UL; 0x7000UL; 0x701cUL |]
let private sourceIndex =
    [| 0x0UL; 0x2UL; 0x10UL; 0x12UL; 0x18UL; 0x20UL; 0x28UL; 0x48UL
       0x50UL; 0x70UL; 0x78UL; 0x300UL; 0x302UL; 0x308UL; 0x310UL; 0x312UL
       0x320UL; 0x328UL; 0x338UL; 0x340UL; 0x342UL; 0x348UL; 0x350UL; 0x360UL
       0x368UL; 0x370UL; 0x371UL; 0x378UL; 0x468UL; 0x469UL; 0x46aUL; 0x588UL |]
let private control3 = [| 0x806001UL; 0x6001UL; 0x8001UL; 0x8021UL |]
let private source3 = [| 0x7272720f000UL; 0x7272720f002UL; 0x7272720f008UL; 0x7272720f020UL |]

let private expand (w: uint64) =
    let field v start width pos = ((v >>> start) &&& ((1UL <<< width) - 1UL)) <<< pos
    let index start = int (field w start 5 0)
    let op = w &&& 127UL
    if Ops.format opcodes.[int op] = Format.ThreeSrc then
        let c = control3.[int (field w 8 2 0)]
        let s = source3.[int (field w 10 2 0)]
        let lo = op ||| field c 0 21 8 ||| field w 30 2 30 ||| field c 21 5 32
                 ||| field s 0 19 37 ||| field w 12 7 56
        let mutable hi = field w 28 1 0 ||| field w 32 1 21 ||| field w 33 1 42
        for k = 0 to 2 do
            let pos = k * 21
            hi <- hi ||| field s (19 + 8*k) 8 (pos + 1) ||| field w (34 + 3*k) 3 (pos + 9)
                     ||| field w (43 + 7*k) 7 (pos + 12)
        struct (lo, hi)
    else
        let c, t, r = control.[index 8], datatype.[index 13], subreg.[index 18]
        let lo = op ||| field c 0 1 8 ||| field c 1 1 34 ||| field c 2 2 9 ||| field c 4 12 12
                 ||| field c 16 3 31 ||| field w 23 1 28 ||| field w 24 4 24 ||| field w 7 1 30
                 ||| field t 0 12 35 ||| field t 18 3 61 ||| field r 0 5 48 ||| field w 40 8 53
        let src0 = field r 5 5 0 ||| field w 48 8 5 ||| (sourceIndex.[index 30] <<< 13) ||| field t 12 6 25
        let src1 =
            if field t 6 2 0 = 3UL || field t 12 2 0 = 3UL then
                let imm = int (field w 35 5 8 ||| field w 56 8 0)
                uint64 (uint32 ((imm <<< 19) >>> 19))
            else field r 10 5 0 ||| field w 56 8 5 ||| (sourceIndex.[index 35] <<< 13)
        struct (lo, src0 ||| (src1 <<< 32))

let private regFile = function
    | 0 -> File.Arf | 1 -> File.Grf | 3 -> File.Imm
    | _ -> unsupported "reserved register file"

let private dataType icl file code =
    match code with
    | 5 when icl && file = File.Imm -> Ty.V
    | 9 when icl -> Ty.F
    | _ when icl && code > 3 -> unsupported "ICL operand type"
    | 0 -> Ty.UD | 1 -> Ty.D | 2 -> Ty.UW | 3 -> Ty.W
    | 4 -> if file = File.Imm then Ty.UV else Ty.UB
    | 5 -> if file = File.Imm then Ty.VF else Ty.B
    | 6 when file = File.Imm -> Ty.V
    | 7 -> Ty.F
    | 10 when file <> File.Imm -> Ty.HF
    | 11 when file = File.Imm -> Ty.HF
    | _ -> unsupported "operand type"

let private stride code = if code = 0 then 0 else 1 <<< (code - 1)

let private decodeAlu icl (i: Inst) =
    let bits h l = int (getBits i.Raw0 i.Raw1 h l)
    let d = i.Dst
    d.File <- regFile (bits 36 35)
    if d.File = File.Imm || bits 63 63 <> 0 then unsupported "ALU destination"
    d.Type <- dataType icl d.File (bits 40 37)
    d.Nr <- bits 60 53
    d.SubNr <- bits 52 48
    d.HStride <- stride (bits 62 61)
    let source (o: Operand) file ty lo =
        o.File <- regFile file
        o.Type <- dataType icl o.File ty
        if o.File = File.Imm then o.Imm <- i.Raw1 >>> 32
        else
            let field h l = bits (lo + h) (lo + l)
            if field 15 15 <> 0 then unsupported "indirect source"
            o.Nr <- field 12 5
            o.SubNr <- field 4 0
            o.Negate <- field 14 14 <> 0
            o.Abs <- field 13 13 <> 0
            o.HStride <- stride (field 17 16)
            o.Width <- 1 <<< field 20 18
            o.VStride <- stride (field 24 21)
            if o.Width > 16 || o.VStride > 32 then unsupported "register region"
    source i.Src0 (bits 42 41) (bits 46 43) 64
    if Ops.numSrcs i.Op = 2 then
        if i.Src0.File = File.Imm then unsupported "immediate first source of binary ALU"
        source i.Src1 (bits 90 89) (bits 94 91) 96
    if i.Op = Ops.MATH then i.MathFunc <- bits 27 24 else i.Cmod <- bits 27 24
    i.AccWrControl <- bits 28 28 <> 0
    i.Saturate <- bits 31 31 <> 0

let private decodeAlign16Three (i: Inst) =
    let bits h l = int (getBits i.Raw0 i.Raw1 h l)
    if bits 52 49 <> 15 || bits 36 35 <> 0 then unsupported "Align16 mask or precision"
    let ty = function 0 -> Ty.F | 1 -> Ty.D | 2 -> Ty.UD | _ -> unsupported "Align16 type"
    i.Cmod <- bits 27 24
    i.Saturate <- bits 31 31 <> 0
    i.Dst.File <- File.Grf
    i.Dst.Type <- ty (bits 48 46)
    i.Dst.Nr <- bits 63 56
    i.Dst.SubNr <- 4 * bits 55 53
    i.Dst.HStride <- 1
    for k = 0 to 2 do
        let s = i.Src k
        let lo = 64 + 21 * k
        s.File <- File.Grf
        s.Type <- ty (bits 45 43)
        s.Nr <- bits (lo + 19) (lo + 12)
        s.SubNr <- 4 * bits (lo + 11) (lo + 9)
        s.Abs <- bits (37 + 2*k) (37 + 2*k) <> 0
        s.Negate <- bits (38 + 2*k) (38 + 2*k) <> 0
        s.Width <- 1
        if bits lo lo = 0 then
            if bits (lo + 8) (lo + 1) <> 0xe4 then unsupported "Align16 swizzle"
            s.VStride <- 1
            s.HStride <- 1

// Check the descriptor before the execution engine indexes the payload.
let private validateHdc (i: Inst) =
    let desc = int i.DescImm
    let mc = (desc >>> 8) &&& 63
    let mt = (desc >>> 14) &&& 31
    let mlen = (desc >>> 25) &&& 15
    let exlen = int (i.ExDescImm >>> 6) &&& 15
    let rlen = (desc >>> 20) &&& 31
    let regs = i.ExecSize / 8
    if (desc &&& 0x80000) <> 0 || (regs <> 1 && regs <> 2) then unsupported "HDC header or SIMD width"
    let check data response =
        if mlen + exlen <> regs * (1 + data) || rlen <> regs * response ||
           (rlen <> 0 && i.Dst.File <> File.Grf) || (exlen <> 0 && i.Src1.File <> File.Grf) then
            unsupported "HDC payload or response length"
    match mt with
    | 1 | 9 ->
        if mc >>> 4 <> 3 - regs then unsupported "untyped SIMD mode"
        let components = 4 - BitOperations.PopCount(uint32 mc &&& 15u)
        if mt = 1 then check 0 components else check components 0
    | 2 ->
        if (mc >>> 4) &&& 1 <> 2 - regs then unsupported "atomic SIMD mode"
        let data = match mc &&& 15 with 0 -> unsupported "atomic function" | 5 | 6 | 15 -> 0 | 14 -> 2 | _ -> 1
        check data (mc >>> 5)
    | _ -> unsupported "HDC1 message"

let private decodeSend (i: Inst) split =
    let bits h l = int (getBits i.Raw0 i.Raw1 h l)
    i.SendSfid <- bits 27 24
    i.DescImm <- uint32 (bits 126 96)
    i.Eot <- bits 127 127 <> 0
    i.Src0.File <- File.Grf
    i.Src0.Nr <- bits 76 69
    i.Dst.Nr <- bits 60 53
    if bits 79 79 <> 0 || bits 63 63 <> 0 then unsupported "indirect send"
    if split then
        if bits 77 77 <> 0 || bits 61 61 <> 0 then unsupported "register SENDS descriptor"
        i.Dst.File <- regFile (bits 35 35)
        i.Src1.File <- regFile (bits 36 36)
        i.Src1.Nr <- bits 51 44
        i.ExDescImm <- (uint32 (bits 95 80) <<< 16) ||| (uint32 (bits 67 64) <<< 6)
    else
        if bits 90 89 <> 3 || bits 42 41 <> 1 then unsupported "SEND descriptor or payload file"
        i.Dst.File <- regFile (bits 36 35)
        i.ExDescImm <- (uint32 (bits 94 91) <<< 28) ||| (uint32 (bits 88 85) <<< 24)
                       ||| (uint32 (bits 83 80) <<< 20) ||| (uint32 (bits 67 64) <<< 16)
    match i.SendSfid with
    | Sfid.ThreadSpawner when i.Eot && not split && i.Src0.Nr >= 112 && i.Src0.Nr < 128 &&
                              (i.DescImm = 0x02000000u || i.DescImm = 0x02000010u) -> ()
    | Sfid.Hdc1 when not i.Eot -> validateHdc i
    | Sfid.Urb | Sfid.RenderCache -> ()
    | Sfid.Sampler | Sfid.PixelInterp when not i.Eot -> ()
    | _ -> unsupported "shared function or EOT"

/// Decode one instruction in little-endian memory order. The compact form
/// lives entirely in the low qword; JIP and UIP remain guest byte offsets.
let private decode gfx (lo: uint64) (hi: uint64) =
    let struct (lo, hi) =
        if not (isCompact lo) then struct (lo, hi)
        elif gfx = 900 then expand lo
        else unsupported "compacted instruction"
    let bits h l = int (getBits lo hi h l)
    let hw = bits 6 0
    let op = opcodes.[hw]
    if op = Ops.ILLEGAL then unsupported ("opcode " + string hw)
    let i = Inst(Op = op, Raw0 = lo, Raw1 = hi, ExecSize = (1 <<< bits 23 21),
                 ChanOffset = 4 * bits 13 11, PredControl = bits 19 16, PredInv = (bits 20 20 <> 0),
                 NoMask = (bits 34 34 <> 0), FlagNr = bits 33 33, FlagSubNr = bits 32 32)
    if i.ExecSize + i.ChanOffset > 32 then unsupported "execution size or channel offset"
    if bits 8 8 <> 0 then
        if Ops.format op <> Format.ThreeSrc || gfx = 1100 then unsupported "Align16 opcode"
        decodeAlign16Three i
    elif Ops.isBranch op then
        i.BranchControl <- bits 28 28 <> 0
        i.Src0.File <- File.Imm
        i.Src0.Type <- Ty.D
        i.Src0.Imm <- hi >>> 32
        if Ops.hasUip op then
            i.Src1.File <- File.Imm
            i.Src1.Type <- Ty.D
            i.Src1.Imm <- hi &&& 0xffffffffUL
    elif (hw = 51 || hw = 52) && gfx = 800 then unsupported "Broadwell split send"
    elif Ops.isSend op then decodeSend i (hw >= 51)
    elif hw = 91 && gfx = 1100 then
        if bits 55 34 <> 0x1002 || bits 75 64 <> 0x39 || bits 95 84 <> 0x72 ||
           bits 96 96 <> 0 || bits 117 105 <> 0x42 || bits 127 126 <> 0 then
            unsupported "ICL MAD region or type"
        i.Dst.File <- File.Grf
        i.Dst.Type <- Ty.F
        i.Dst.Nr <- bits 63 56
        i.Dst.HStride <- 1
        for k = 0 to 2 do
            let s = i.Src k
            s.File <- File.Grf
            s.Type <- Ty.F
            s.Nr <- bits (83 + k * 21) (76 + k * 21)
            s.Width <- 8
            s.VStride <- 8
            s.HStride <- 1
    elif Ops.format op = Format.ThreeSrc then unsupported "Align1 three-source opcode"
    elif op <> Ops.NOP then
        decodeAlu (gfx = 1100) i
        if hw = 90 then
            // PLN implicitly reads [A,B,unused,C] and SIMD8 pairs of X,Y.
            for k = 0 to 1 do
                let src = i.Src k
                if src.Type <> Ty.F || src.File <> File.Grf then unsupported "PLN operand"
                src.HStride <- 1
    i

let decodeInst lo hi = decode 900 lo hi
let private decoder = Func<uint64, uint64, Inst>(decodeInst)
let private bdwDecoder = Func<uint64, uint64, Inst>(decode 800)
let private iclDecoder = Func<uint64, uint64, Inst>(decode 1100)
let runBroadwellGroup (mem: IEuMemory) (st: EuState) threads maxSteps =
    runLegacyGroup bdwDecoder mem st threads maxSteps

let runIceLakeGroup (mem: IEuMemory) (st: EuState) threads maxSteps =
    runLegacyGroup iclDecoder mem st threads maxSteps

/// Execute directly from guest memory. The decoded cache lives for this group only.
let runThreadGroup (mem: IEuMemory) (st: EuState) (threads: EuThreadInit[]) (maxSteps: int64) : EuResult =
    runLegacyGroup decoder mem st threads maxSteps
