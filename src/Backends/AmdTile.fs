/// Raven/Picasso boot transport. Export only the pure pixel ALU of a compiled
/// 16x16 workgroup. The VMID0 owner supplies its own addressing and store.
module Gpu.AmdTile

open System
open System.Buffers.Binary
open Gpu.AmdGcn3

exception private Unsupported of string
let private reject reason = raise (Unsupported reason)

let private export (p: Rdna.Program) =
    let words = Runtime.InteropServices.MemoryMarshal.Cast<byte,uint32>(p.Code.AsSpan()).ToArray()
    let program =
        try decodeFor Target.Gcn5 words
        with Failure message -> reject message
    let ops = ResizeArray<struct (uint32 * uint32)>()
    let mutable live = 3u // local X,Y; never expose any other initial register
    let mutable predicate = false
    let reg v =
        if v < 0 || v >= 32 || live &&& (1u <<< v) = 0u then reject "unknown pixel operand"
        uint32 v
    let emit op d a b =
        if d < 0 || d >= 32 || ops.Count >= 120 then reject "pixel program exceeds register or instruction budget"
        let src, literal =
            match a with
            | OpVgpr v -> reg v, 0u
            | OpLiteral x -> 255u, x
            | OpInlineInt x -> 255u, uint32 x
            | OpInlineFloat x -> 255u, BitConverter.SingleToUInt32Bits x
            | _ -> reject "scalar register in pixel arithmetic"
        let rhs = if op = 1u then 0u else reg b
        ops.Add(struct (op ||| (uint32 d <<< 8) ||| (src <<< 16) ||| (rhs <<< 24), literal))
        if op = 6u then predicate <- true else live <- live ||| (1u <<< d)
    let mutable baseReg = -1
    let mutable result = -1
    let mutable address = -1
    let mutable ready = false
    let mutable ended = false
    for ins in program.Instrs do
        match ins with
        | Instr.SEndpgm when result >= 0 && not ended -> ended <- true
        | _ when result >= 0 -> reject "expected a single final store"
        | Instr.SLoadDword(2,d,s,0,false) when s*2 = p.KernargSgpr && baseReg < 0 -> baseReg <- d
        | Instr.SWaitcnt(_,_,0) when baseReg >= 0 -> ready <- true
        | Instr.GlobalStoreDword(v,d,s) when ready && s = baseReg ->
            address <- int (reg v)
            result <- int (reg d)
        | Instr.VMovB32(d,a) -> emit 1u d a 0
        | Instr.VAddNoCarryU32(d,a,b) -> emit 2u d a b
        | Instr.VMulU32U24(d,a,b) -> emit 3u d a b
        | Instr.VLshlRevB32(d,a,b) -> emit 4u d a b
        | Instr.VLshlOrB32(d,OpVgpr a,OpInlineInt shift,OpVgpr b) when shift >= 0 && shift < 32 ->
            emit 5u d (OpVgpr a) b
            let struct (header,_) = ops[ops.Count-1]
            ops[ops.Count-1] <- struct (header,uint32 shift)
        | Instr.VCmpGtU32(a,b) -> emit 6u 0 a b
        | Instr.VCndMaskB32(d,a,b) when predicate -> emit 7u d a b
        | Instr.VAddF32(d,a,b) -> emit 8u d a b
        | Instr.VMulF32(d,a,b) -> emit 9u d a b
        | Instr.VMinF32(d,a,b) -> emit 10u d a b
        | Instr.VMaxF32(d,a,b) -> emit 11u d a b
        | _ -> reject $"unsupported tile instruction {ins}"
    if not ended then reject "incomplete tile program"
    // Verify the compiler's address expression over the entire domain, not a
    // sample. Replacing it with the driver's fixed address must be equivalent.
    let mem: AmdEmu.Memory = { Base = 0x100000000UL; Bytes = Array.zeroCreate 1280 }
    let args = Rdna.packKernargs p (1,1,1) (fun _ -> mem.Base + 256UL)
    args.CopyTo(mem.Bytes,0)
    let mutable hash = 0x811c9dc5u
    let wave = AmdEmu.initWave()
    for group = 0 to 3 do
        wave.Pc <- 0
        AmdEmu.writeSgprPair64 wave p.KernargSgpr mem.Base
        for lane = 0 to 63 do
            wave.Vgpr[lane,0] <- uint32 (lane % 16)
            wave.Vgpr[lane,1] <- uint32 (group*4 + lane/16)
        AmdEmu.run wave mem program program.Instrs.Length |> Result.defaultWith reject |> ignore
        for lane = 0 to 63 do
            let offset = (group*64 + lane)*4
            if wave.Vgpr[lane,address] <> uint32 offset then reject "expected row-major one-pixel-per-lane output"
            hash <- (hash ^^^ BitConverter.ToUInt32(mem.Bytes,256+offset)) * 16777619u
    let packet = Array.zeroCreate<byte> (12 + ops.Count*8)
    let put (at: int) value = BinaryPrimitives.WriteUInt32LittleEndian(packet.AsSpan(at),value)
    put 0 0x31544756u // VGT1: magic, result VGPR, FNV32, pairs of op/dst/src/rhs and immediate
    put 4 (uint32 result)
    put 8 hash
    for i = 0 to ops.Count-1 do
        let struct (op,imm) = ops[i]
        put (12+i*8) op
        put (16+i*8) imm
    packet

/// Data for opt/fsc/vega-tile alongside opt/fsc/vega-native and vega-display.
/// Neither machine code nor GPU addresses cross this boundary.
let compile (kernel: Ir.Kernel) =
    if kernel.Stage <> Ir.Compute(16,16,1) || kernel.SharedBytes <> 0 || kernel.Buffers.Length <> 1 || not kernel.Uniforms.IsEmpty then
        Error "expected one output buffer, 16x16 local size, no LDS or uniforms"
    else
        Rdna.compile Rdna.Gfx902 kernel |> Result.bind (fun program ->
            try Ok (export program) with Unsupported reason -> Error reason)
