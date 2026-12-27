#load "../src/Intel/Gen12Types.fs"
#load "../src/Intel/Gen12Tables.fs"
#load "../src/Intel/Gen12Decode.fs"
#load "../src/Intel/Gen12Math.fs"
#load "../src/Intel/Gen12Emu.fs"
#load "../src/Intel/LegacyEu.fs"

open System
open Gpu.Intel
open Gpu.Intel.Gen12Emu

// Intel Graphics Assembler 1.1.0, iga64 -a -p=9. Independent of Gen9Encode.
// r12:r13 initially contain lane indices. Read BTI 0, add 2*3 with Align16
// MAD, then add 1 in lanes 0..7 and take sqrt in lanes 8..15. Write BTI 1.
let vector = [|
    0x00600001u; 0x2fe0020cu; 0x008d0000u; 0u          // mov r127, r0
    0x00800009u; 0x20400208u; 0x068d0180u; 2u          // shl r2, r12, 2
    0x0c800031u; 0x20800208u; 0x06000040u; 0x04205e00u // send read
    0x00800001u; 0x20c03ee8u; 0u; 0x40000000u
    0x00800001u; 0x21003ee8u; 0u; 0x40400000u
    0x0080015bu; 0x0a1e0000u; 0x390041c8u; 0x0207200cu // mad r10, r4, r6, r8
    0x05800010u; 0x20000200u; 0x068d0180u; 8u          // cmp.lt
    0x00810022u; 0x20000e00u; 0x50u; 0x30u            // (f0.0) if
    0x00800040u; 0x21403ae8u; 0x3e8d0140u; 0x3f800000u
    0x00800024u; 0x20000e00u; 0x30u; 0x20u            // else
    0x04800038u; 0x21403ae8u; 0x008d0140u; 0u          // math.sqt
    0x7eu; 0u; 0u; 0u
    0x00800025u; 0x20000000u; 0x0e000000u; 0x10u       // endif
    0x0c800033u; 0x0000a010u; 0x00000042u; 0x04025e01u // sends write
    0x07600031u; 0x20000204u; 0x06000fe0u; 0x82000010u // send EOT
|]

let ram = Array.zeroCreate<byte> 4096
let mem =
    { new IEuMemory with
        member _.Read(va, b, off, n) =
            if va > uint64 (ram.Length - n) then false
            else Array.blit ram (int va) b off n; true
        member _.Write(va, b, off, n) =
            if va > uint64 (ram.Length - n) then false
            else Array.blit b off ram (int va) n; true }
let put (b: byte[]) at (v: uint32) = BitConverter.TryWriteBytes(b.AsSpan(at, 4), v) |> ignore
let state = EuState(InstructionBase = 0x800UL, KernelStartOffset = 64UL, SurfaceStateBase = 0x100UL)
let thread = { Grf = Array.zeroCreate 4096; ChannelMask = 0xbffdu }
let run (program: uint32[]) limit =
    Buffer.BlockCopy(program, 0, ram, 0x840, program.Length * 4)
    LegacyEu.runThreadGroup mem state [| thread |] limit
let check expected actual = if actual <> expected then failwithf "Expected %A, got %A" expected actual
for bti = 0 to 1 do
    let off = 64 * (1 + bti)
    put ram (0x100 + 4*bti) (uint32 off)
    put ram (0x100 + off) 0x87fc0000u // RAW buffer
    put ram (0x108 + off) 63u
    put ram (0x120 + off) (uint32 (0x400 + 64*bti))
for lane = 0 to 15 do
    put thread.Grf (12*32 + 4*lane) (uint32 lane)
    let x = float32 (lane + 1)
    put ram (0x400 + 4*lane) (BitConverter.SingleToUInt32Bits(x*x - 6.f))
    put ram (0x440 + 4*lane) 0xdeadbeefu
check (Completed 15L) (run vector 32L)
for lane = 0 to 15 do
    let result = BitConverter.ToUInt32(ram, 0x440 + 4*lane)
    if lane = 1 || lane = 14 then check 0xdeadbeefu result
    else
        let x = float32 (lane + 1)
        let expected = if lane < 8 then x*x + 1.f else x
        if not (abs (BitConverter.UInt32BitsToSingle result - expected) <= 0.00001f) then failwithf "lane %d: %x" lane result

// Reuse the exact same IP without invalidating any Xe cache. Every enabled
// lane atomically adds 3 at offset zero, returning the previous value to r6.
let atomic = [|
    0x00600001u; 0x2fe0020cu; 0x008d0000u; 0u
    0x00800001u; 0x20400608u; 0u; 0u
    0x00800001u; 0x20800608u; 0u; 3u
    0x0c800033u; 0x00c04018u; 0x00000042u; 0x0420a700u
    0x07600031u; 0x20000204u; 0x06000fe0u; 0x82000010u
|]
put ram 0x400 17u
check (Completed 5L) (run atomic 8L)
check 59u (BitConverter.ToUInt32(ram, 0x400))
check (StepLimit 2L) (run vector 2L)
let reject code ip =
    match run code 32L with
    | Unsupported (where, _) -> check ip where
    | other -> failwithf "Expected unsupported at %x, got %A" ip other
reject [| 0x80000061u; 0u; 0u; 0u |] 0x840UL // Xe MOV, not Gen9
let malformed = Array.copy atomic
malformed.[14] <- 0x40u // missing secondary atomic payload
reject malformed 0x870UL
state.InstructionBase <- 0xfb8UL
match LegacyEu.runThreadGroup mem state [| thread |] 1L with
| Fault f when not f.IsWrite -> check (0xff8UL, 0x1000UL, 8) (f.Ip, f.Va, f.Size)
| other -> failwithf "Unexpected instruction fault: %A" other
// An unsupported compact instruction ends on the mapped page, so attempting
// to fetch a second qword would report a spurious memory fault.
put ram 0xff8 0x20000001u
match LegacyEu.runThreadGroup mem state [| thread |] 1L with
| Unsupported (0xff8UL, _) -> ()
| other -> failwithf "Expected compact-instruction rejection: %A" other
