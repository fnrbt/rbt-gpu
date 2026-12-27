module Gpu.Intel.LegacyEu

// SKL/KBL uncompacted compute instructions (SKL PRM Vol 2a, EU ISA).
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
                      12,"asr"; 16,"cmp"; 23,"bfrev"; 25,"bfi1"; 34,"if"; 36,"else"; 37,"endif"
                      39,"while"; 40,"break"; 41,"continue"; 49,"send"; 51,"send"; 56,"math"
                      64,"add"; 65,"mul"; 66,"avg"; 67,"frc"; 68,"rndu"; 69,"rndd"; 70,"rnde"
                      71,"rndz"; 72,"mac"; 73,"mach"; 74,"lzd"; 75,"fbh"; 76,"fbl"; 77,"cbit"
                      78,"addc"; 79,"subb"; 91,"mad"; 126,"nop" ] do
        ops.[hw] <- Ops.idx name
    ops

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

let private decodeMad (i: Inst) =
    let bits h l = int (getBits i.Raw0 i.Raw1 h l)
    if bits 52 49 <> 15 || bits 48 43 <> 0 || bits 36 35 <> 0 then unsupported "MAD mask or type"
    i.Cmod <- bits 27 24
    i.Saturate <- bits 31 31 <> 0
    i.Dst.File <- File.Grf
    i.Dst.Type <- Ty.F
    i.Dst.Nr <- bits 63 56
    i.Dst.SubNr <- 4 * bits 55 53
    i.Dst.HStride <- 1
    for k = 0 to 2 do
        let s = i.Src k
        let lo = 64 + 21 * k
        if bits (lo + 8) (lo + 1) <> 0xe4 then unsupported "MAD swizzle"
        s.File <- File.Grf
        s.Type <- Ty.F
        s.Nr <- bits (lo + 19) (lo + 12)
        s.SubNr <- 4 * bits (lo + 11) (lo + 9)
        s.Abs <- bits (37 + 2*k) (37 + 2*k) <> 0
        s.Negate <- bits (38 + 2*k) (38 + 2*k) <> 0
        s.Width <- 1
        if bits lo lo = 0 then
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
    | _ -> unsupported "shared function or EOT"

/// Decode one 128-bit Gen9/9.5 instruction in little-endian memory order.
let private decode gfx (lo: uint64) (hi: uint64) =
    let bits h l = int (getBits lo hi h l)
    if bits 29 29 <> 0 then unsupported "compacted instruction"
    let hw = bits 6 0
    let op = opcodes.[hw]
    if op = Ops.ILLEGAL then unsupported ("opcode " + string hw)
    let i = Inst(Op = op, Raw0 = lo, Raw1 = hi, ExecSize = (1 <<< bits 23 21),
                 ChanOffset = 4 * bits 13 11, PredControl = bits 19 16, PredInv = (bits 20 20 <> 0),
                 NoMask = (bits 34 34 <> 0), FlagNr = bits 33 33, FlagSubNr = bits 32 32)
    if i.ExecSize + i.ChanOffset > 32 then unsupported "execution size or channel offset"
    if bits 8 8 <> 0 then
        if hw <> 91 || gfx = 1100 then unsupported "Align16 opcode"
        decodeMad i
    elif Ops.isBranch op then
        i.BranchControl <- bits 28 28 <> 0
        i.Src0.File <- File.Imm
        i.Src0.Type <- Ty.D
        i.Src0.Imm <- hi >>> 32
        if Ops.hasUip op then
            i.Src1.File <- File.Imm
            i.Src1.Type <- Ty.D
            i.Src1.Imm <- hi &&& 0xffffffffUL
    elif hw = 51 && gfx = 800 then unsupported "Broadwell split send"
    elif op = Ops.SEND then decodeSend i (hw = 51)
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
    elif hw = 91 then unsupported "Align1 MAD"
    elif op <> Ops.NOP then decodeAlu (gfx = 1100) i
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
