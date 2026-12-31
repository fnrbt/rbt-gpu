module Gpu.Intel.Gen9Encode

// Uncompacted SKL/KBL EU instructions. Inst and Ops are the shared semantic
// operands/opcode IDs, not hardware bit fields. See SKL PRM vol 2a, and
// Mesa brw_inst.h (pre-Gfx12 fields) and brw_eu_emit.c (patch_IF_ELSE).
open System
open System.Buffers.Binary
open System.Collections.Generic
open System.Numerics
open Gpu.Intel.Gen12Types
open Gpu.Intel.Gen12Decode

exception EncodingError of string
let private unsupported what = raise (EncodingError ("Gen9: unsupported " + what))

let private opcode op =
    match Ops.name op with
    | "mov" -> 0x01 | "sel" -> 0x02 | "not" -> 0x04
    | "and" -> 0x05 | "or" -> 0x06 | "xor" -> 0x07
    | "shr" -> 0x08 | "shl" -> 0x09 | "asr" -> 0x0c | "cmp" -> 0x10
    | "if" -> 0x22 | "else" -> 0x24 | "endif" -> 0x25
    | "while" -> 0x27 | "break" -> 0x28 | "continue" -> 0x29
    | "math" -> 0x38 | "add" -> 0x40 | "mul" -> 0x41
    | "frc" -> 0x43 | "rndd" -> 0x45 | "rnde" -> 0x46 | "rndz" -> 0x47
    | name -> unsupported name

let private file = function
    | File.Arf -> 0 | File.Grf -> 1 | File.Imm -> 3
    | _ -> unsupported "register file"

let private ty icl = function
    | Ty.UD -> 0 | Ty.D -> 1 | Ty.UW -> 2
    | Ty.V -> if icl then 5 else 6
    | Ty.F -> if icl then 9 else 7
    | t -> unsupported ("operand type " + string t)

let private log2 (x: int) = BitOperations.Log2(uint32 x)
let private stride n = if n = 0 then 0 else 1 + log2 n
let private reg (o: Operand) = (o.Nr <<< 5) ||| o.SubNr
let private source (o: Operand) =
    reg o ||| (if o.Abs then 0x2000 else 0) ||| (if o.Negate then 0x4000 else 0)
    ||| (stride o.HStride <<< 16) ||| (log2 o.Width <<< 18) ||| (stride o.VStride <<< 21)
let private immediate (o: Operand) =
    let x = int o.Imm
    // Both halves of a word immediate must contain the value.
    if o.Type = Ty.UW then (x &&& 0xffff) * 0x10001 else x

// Recover the enclosing block and loop ends by walking backwards. Loop
// headers are implicit: WHILE already carries its signed byte displacement.
// This also handles nested loops with an identical first instruction.
let private fixBranches (code: Inst[]) =
    let blocks = Stack<int>()
    let loops = Stack<struct (int * int)>()
    let offset at target = Operand(File = File.Imm, Type = Ty.D, Imm = uint64 (uint32 ((target - at) * 16)))
    for at = code.Length - 1 downto 0 do
        let i = code.[at]
        if i.Op = Ops.WHILE then
            let start = at + int32 i.Src0.Imm / 16
            loops.Push(struct (start, at))
            blocks.Push at
        elif i.Op = Ops.ENDIF then
            i.Src0 <- offset at (if blocks.Count = 0 then at + 1 else blocks.Peek())
            blocks.Push at
        elif i.Op = Ops.ELSE then
            let finish = blocks.Peek()
            // Wa_220160235: join at the NOP before ENDIF, not ENDIF itself.
            i.BranchControl <- true
            i.Src0 <- offset at (finish - 1)
            i.Src1 <- offset at finish
            blocks.Push at
        elif i.Op = Ops.IF then
            let next = blocks.Pop()
            let hasElse = code.[next].Op = Ops.ELSE
            i.Src0 <- offset at (if hasElse then next + 1 else next)
            i.Src1 <- offset at (if hasElse then blocks.Pop() else next)
        elif i.Op = Ops.BREAK || i.Op = Ops.CONT then
            let struct (_, finish) = loops.Peek()
            i.Src0 <- offset at (blocks.Peek())
            i.Src1 <- offset at finish
        while loops.Count > 0 && (let struct (start, _) = loops.Peek() in start = at) do
            loops.Pop() |> ignore
            blocks.Pop() |> ignore

let private mad = Ops.idx "mad"

let private encode icl (i: Inst) =
    // Leave NoDDChk and NoDDClr clear: Gen9 interlocks RAW, WAR and WAW
    // (including outstanding SEND payloads/responses) in hardware, not SWSB.
    let control = (log2 i.ExecSize <<< 21) ||| (i.PredControl <<< 16) ||| ((i.ChanOffset / 8) <<< 12)
    let mask = if i.NoMask then 4 else 0
    let d, a, b = i.Dst, i.Src0, i.Src1
    if i.Op = Ops.NOP then struct (0x7e, 0, 0, 0)
    elif i.Op = Ops.SEND then
        let ctrl = control ||| (i.SendSfid <<< 24)
        if b.File = File.Grf then
            // SENDS: secondary payload register in DW1, extended message
            // length (ExDesc[9:6]) in DW2[3:0], immediate descriptor in DW3.
            let len = int (i.ExDescImm >>> 6)
            let dst = (d.Nr <<< 21) ||| (file d.File <<< 3)
            struct (ctrl ||| 0x33, dst ||| (b.Nr <<< 12) ||| 0x10 ||| mask,
                    (a.Nr <<< 5) ||| len, int i.DescImm)
        else
            // SEND uses the normal Align1 files and a UD immediate descriptor.
            let dst = 0x20000200 ||| (d.Nr <<< 21) ||| (file d.File <<< 3)
            struct (ctrl ||| 0x31, dst ||| mask, 0x06000000 ||| (a.Nr <<< 5),
                    int i.DescImm ||| (if i.Eot then Int32.MinValue else 0))
    elif Ops.isBranch i.Op then
        let ctrl = control ||| opcode i.Op ||| (if i.BranchControl then 1 <<< 28 else 0)
        if i.Op = Ops.ENDIF || i.Op = Ops.WHILE then
            struct (ctrl, 0x20000000, 0x0e000000, int a.Imm)
        else struct (ctrl, 0x20000e00, int b.Imm, int a.Imm)
    elif i.Op = mad && icl then
        // ICL removed Align16. Packed F32 MAD uses Align1 three-source
        // <8;1>, <8;1>, <1> regions with the register fields below.
        struct (control ||| 0x5b, (d.Nr <<< 24) ||| 0x4008,
                (a.Nr <<< 12) ||| 0x07200039, (b.Nr <<< 1) ||| (i.Src2.Nr <<< 22) ||| 0x8400)
    elif i.Op = mad then
        // Dot product accumulation is a packed F32 Align16 MAD, xyzw
        // writemask and identity swizzle (0xe4) for each source.
        struct (control ||| 0x15b, (d.Nr <<< 24) ||| 0x1e0000,
                (a.Nr <<< 12) ||| 0x390001c8, (b.Nr <<< 1) ||| (i.Src2.Nr <<< 22) ||| 0x72000)
    else
        let func = if i.Op = Ops.MATH then i.MathFunc else i.Cmod
        let ctrl = control ||| opcode i.Op ||| (func <<< 24)
        let dw1 = mask ||| (file d.File <<< 3) ||| (ty icl d.Type <<< 5)
                  ||| (file a.File <<< 9) ||| (ty icl a.Type <<< 11)
                  ||| (reg d <<< 16) ||| (stride d.HStride <<< 29)
        if a.File = File.Imm then struct (ctrl, dw1, 0, immediate a)
        elif b.File = File.Bad || (i.Op = Ops.MATH && b.File = File.Arf) then
            struct (ctrl, dw1, source a, 0)
        else
            let dw2 = source a ||| (file b.File <<< 25) ||| (ty icl b.Type <<< 27)
            struct (ctrl, dw1, dw2, if b.File = File.Imm then immediate b else source b)

/// Finish a register-allocated Gen9 program, including one cache line of
/// defined instruction fetch padding after EOT. Branch fixups modify code.
let private encodeLegacy icl (code: Inst[]) =
    fixBranches code
    let bytes = Array.zeroCreate<byte> ((code.Length + 4) * 16)
    let put at x = BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(at, 4), uint32 x)
    for j = 0 to code.Length - 1 do
        let struct (a, b, c, d) = encode icl code.[j]
        let at = 16 * j
        put at a
        put (at + 4) b
        put (at + 8) c
        put (at + 12) d
    for j = code.Length to code.Length + 3 do bytes.[16 * j] <- 0x7euy
    bytes

let encodeProgram code = encodeLegacy false code
let encodeIcl code = encodeLegacy true code
