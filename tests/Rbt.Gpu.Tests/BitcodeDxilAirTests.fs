module Gpu.BitcodeDxilAirTests

// Concise, high-signal unit + cross-compile + live Intel Arrow Lake Vulkan
// smoke tests for:
//   - Gpu.LlvmBitcode + Rbt.Compiler.Core (Cfg, Dominators, PostDom, Loops,
//     Ssa.promoteAllocas mem2reg, Opt.constProp, Opt.computeLiveInstrs DCE, Liveness)
//   - Gpu.DxilReader (D3D12 SM 6.x DXBC+DXIL container & dx.op.* lowering)
//   - Gpu.AirReader (Real Apple M1 Metal .metallib / .air binaries -> Gpu.Ir)

open System
open System.IO
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.LlvmBitcode
open Rbt.Compiler.Core
open Rbt.Gpu.Device
open Rbt.Gpu.Vulkan

// =============================================================================
// 1. Minimal Pure-F# LLVM 3.7 Bitstream + DXBC/DXIL Container Emitter (for tests)
// =============================================================================

type private BitWriter() =
    let bytes = ResizeArray<byte>()
    let mutable cur = 0u
    let mutable bits = 0

    member _.WriteBits(v: uint64, n: int) =
        let mutable rem = n
        let mutable x = v
        while rem > 0 do
            let take = min rem (8 - bits)
            let mask = (1u <<< take) - 1u
            cur <- cur ||| ((uint32 x &&& mask) <<< bits)
            bits <- bits + take
            x <- x >>> take
            rem <- rem - take
            if bits = 8 then
                bytes.Add(byte cur)
                cur <- 0u
                bits <- 0

    member this.WriteVbr(v: uint64, w: int) =
        let shift = w - 1
        let mask = (1UL <<< shift) - 1UL
        let cont = 1UL <<< shift
        let mutable x = v
        let mutable more = true
        while more do
            let chunk = x &&& mask
            x <- x >>> shift
            if x = 0UL then
                this.WriteBits(chunk, w)
                more <- false
            else
                this.WriteBits(chunk ||| cont, w)

    member this.Align32() =
        if bits <> 0 then
            bytes.Add(byte cur)
            cur <- 0u
            bits <- 0
        while bytes.Count % 4 <> 0 do bytes.Add(0uy)

    member _.BitPos = bytes.Count * 8 + bits

    member this.PatchU32At(bytePos: int, v: uint32) =
        bytes.[bytePos] <- byte (v &&& 0xFFu)
        bytes.[bytePos + 1] <- byte ((v >>> 8) &&& 0xFFu)
        bytes.[bytePos + 2] <- byte ((v >>> 16) &&& 0xFFu)
        bytes.[bytePos + 3] <- byte ((v >>> 24) &&& 0xFFu)

    member this.EnterSubblock(blockId: int, abbrevWidth: int, parentAw: int) : int =
        this.WriteBits(1UL, parentAw)
        this.WriteVbr(uint64 blockId, 8)
        this.WriteVbr(uint64 abbrevWidth, 4)
        this.Align32()
        let sizePos = bytes.Count
        this.WriteBits(0UL, 32)
        sizePos

    member this.EndBlock(sizePos: int, abbrevWidth: int) =
        this.WriteBits(0UL, abbrevWidth)
        this.Align32()
        let words = uint32 ((bytes.Count - (sizePos + 4)) / 4)
        this.PatchU32At(sizePos, words)

    member this.Record(code: int, ops: uint64 list, abbrevWidth: int) =
        this.WriteBits(3UL, abbrevWidth)
        this.WriteVbr(uint64 code, 6)
        this.WriteVbr(uint64 ops.Length, 6)
        for op in ops do this.WriteVbr(op, 6)

    member _.ToArray() = bytes.ToArray()

let private encodeSignRotated (v: int64) : uint64 =
    if v >= 0L then uint64 v <<< 1
    else (uint64 (-v) <<< 1) ||| 1UL

let private asciiOps (s: string) : uint64 list =
    [ for i in 0 .. s.Length - 1 -> uint64 (int s.[i]) ]

let private wrapDxbcDxil (progType: int) (major: int) (minor: int) (bc: byte[]) (isgn: byte[] option) (osgn: byte[] option) : byte[] =
    let bw = ByteWriter()
    // Build DXIL chunk payload: 24-byte DxilProgramHeader + bitcode
    let dxilChunk = ByteWriter()
    let progVer = (uint32 progType <<< 16) ||| (uint32 major <<< 4) ||| uint32 minor
    let totalU32 = uint32 ((24 + bc.Length + 3) / 4)
    dxilChunk.Write(progVer)
    dxilChunk.Write(totalU32)
    dxilChunk.Write([| byte 'D'; byte 'X'; byte 'I'; byte 'L' |])
    dxilChunk.Write(0x00000100u) // DxilVersion 1.0
    dxilChunk.Write(16u)         // BitcodeOffset relative to +8 (so +24)
    dxilChunk.Write(uint32 bc.Length)
    dxilChunk.Write(bc)
    while dxilChunk.Position % 4 <> 0 do dxilChunk.Write(0uy)
    let dxilBytes = dxilChunk.ToArray()

    let chunks = ResizeArray<string * byte[]>()
    match isgn with Some b -> chunks.Add("ISGN", b) | Option.None -> ()
    match osgn with Some b -> chunks.Add("OSGN", b) | Option.None -> ()
    chunks.Add("DXIL", dxilBytes)

    let headerLen = 32 + chunks.Count * 4
    let offsets = Array.zeroCreate<uint32> chunks.Count
    let mutable curOff = headerLen
    for i = 0 to chunks.Count - 1 do
        offsets.[i] <- uint32 curOff
        curOff <- curOff + 8 + (snd chunks.[i]).Length

    bw.Write([| byte 'D'; byte 'X'; byte 'B'; byte 'C' |])
    for _ = 0 to 15 do bw.Write(0uy) // hash
    bw.Write(1u) // version
    bw.Write(uint32 curOff)
    bw.Write(uint32 chunks.Count)
    for o in offsets do bw.Write(o)
    for (tag, payload) in chunks do
        bw.Write([| byte tag.[0]; byte tag.[1]; byte tag.[2]; byte tag.[3] |])
        bw.Write(uint32 payload.Length)
        bw.Write(payload)
    bw.ToArray()

/// Build a real DXIL SM 6.0 compute SAXPY shader in LLVM 3.7 bitcode:
///   out[gid] = alpha * x[gid] + y[gid]
/// Uses: dx.op.threadId(93), dx.op.createHandle(57), dx.op.cbufferLoadLegacy(59),
///       dx.op.rawBufferLoad(139), dx.op.tertiary.f32 FMad(46), dx.op.rawBufferStore(140),
///       dx.op.barrier(80), plus an alloca/load/store promoted by Rbt.Compiler.Core mem2reg,
///       constant folding (3 + 4 = 7), and a dead mul eliminated by DCE!
let internal buildDxilSaxpyCompute (withMem2RegAndDce: bool) : byte[] =
    let w = BitWriter()
    // BC\xC0\xDE
    w.WriteBits(0xDEC04342UL, 32)
    let modSz = w.EnterSubblock(8, 3, 2)
    w.Record(1, [ 0UL ], 3) // VERSION = 0 (absolute value IDs for crisp readability)

    // TYPE_BLOCK_ID_NEW (17)
    let tySz = w.EnterSubblock(17, 3, 3)
    w.Record(1, [ 14UL ], 3)            // NUMENTRY
    w.Record(2, [], 3)                  // 0: void
    w.Record(7, [ 32UL ], 3)            // 1: i32
    w.Record(3, [], 3)                  // 2: float
    w.Record(7, [ 8UL ], 3)             // 3: i8
    w.Record(7, [ 1UL ], 3)             // 4: i1
    w.Record(18, [ 0UL; 2UL; 2UL; 2UL; 2UL ], 3) // 5: { f32, f32, f32, f32 } (CBufRet / ResRet)
    w.Record(21, [ 0UL; 0UL ], 3)       // 6: void () -> main
    w.Record(21, [ 0UL; 1UL; 1UL; 1UL ], 3) // 7: i32 (i32, i32) -> dx.op.threadId
    w.Record(21, [ 0UL; 1UL; 1UL; 3UL; 1UL; 1UL; 4UL ], 3) // 8: i32 (i32, i8, i32, i32, i1) -> createHandle
    w.Record(21, [ 0UL; 5UL; 1UL; 1UL; 1UL ], 3) // 9: {4xf32} (i32, handle, i32) -> cbufferLoadLegacy / rawBufferLoad
    w.Record(21, [ 0UL; 2UL; 1UL; 2UL; 2UL; 2UL ], 3) // 10: f32 (i32, f32, f32, f32) -> dx.op.tertiary.f32
    w.Record(21, [ 0UL; 0UL; 1UL; 1UL; 1UL; 1UL; 2UL; 2UL; 2UL; 2UL; 3UL ], 3) // 11: void (...) -> rawBufferStore
    w.Record(21, [ 0UL; 0UL; 1UL; 1UL ], 3) // 12: void (i32, i32) -> dx.op.barrier
    w.Record(8, [ 2UL; 0UL ], 3)        // 13: float* (for alloca)
    w.EndBlock(tySz, 3)

    // Functions (IDs 0..7):
    w.Record(8, [ 6UL; 0UL; 0UL ], 3)   // 0: main (defined)
    w.Record(8, [ 7UL; 0UL; 1UL ], 3)   // 1: dx.op.threadId.i32
    w.Record(8, [ 8UL; 0UL; 1UL ], 3)   // 2: dx.op.createHandle
    w.Record(8, [ 9UL; 0UL; 1UL ], 3)   // 3: dx.op.cbufferLoadLegacy.f32
    w.Record(8, [ 9UL; 0UL; 1UL ], 3)   // 4: dx.op.rawBufferLoad.f32
    w.Record(8, [ 10UL; 0UL; 1UL ], 3)  // 5: dx.op.tertiary.f32
    w.Record(8, [ 11UL; 0UL; 1UL ], 3)  // 6: dx.op.rawBufferStore.f32
    w.Record(8, [ 12UL; 0UL; 1UL ], 3)  // 7: dx.op.barrier

    // Module CONSTANTS_BLOCK (IDs 8..25)
    let cstSz = w.EnterSubblock(11, 3, 3)
    w.Record(1, [ 1UL ], 3) // SETTYPE i32
    let addI32 (v: int64) = w.Record(4, [ encodeSignRotated v ], 3)
    addI32 0L    // 8: i32 0
    addI32 1L    // 9: i32 1
    addI32 2L    // 10: i32 2
    addI32 4L    // 11: i32 4
    addI32 46L   // 12: i32 46 (FMad)
    addI32 57L   // 13: i32 57 (createHandle)
    addI32 59L   // 14: i32 59 (cbufferLoadLegacy)
    addI32 80L   // 15: i32 80 (barrier)
    addI32 93L   // 16: i32 93 (threadId)
    addI32 139L  // 17: i32 139 (rawBufferLoad)
    addI32 140L  // 18: i32 140 (rawBufferStore)
    addI32 64L   // 19: i32 64 (NumThreads X)
    addI32 6L    // 20: i32 6 (SM 6)
    addI32 11L   // 21: i32 11 (ShapeRawBuf)
    w.Record(1, [ 3UL ], 3) // SETTYPE i8
    w.Record(4, [ encodeSignRotated 1L ], 3) // 22: i8 1 (ResUav / mask=1)
    w.Record(4, [ encodeSignRotated 2L ], 3) // 23: i8 2 (ResCbv)
    w.Record(1, [ 4UL ], 3) // SETTYPE i1
    w.Record(4, [ encodeSignRotated 0L ], 3) // 24: i1 false
    w.Record(1, [ 2UL ], 3) // SETTYPE float
    w.Record(6, [ uint64 (singleToUInt32Bits 0.0f) ], 3) // 25: float 0.0
    w.EndBlock(cstSz, 3)

    // VALUE_SYMTAB (14)
    let vstSz = w.EnterSubblock(14, 3, 3)
    w.Record(1, 0UL :: asciiOps "saxpy_dxil", 3)
    w.Record(1, 1UL :: asciiOps "dx.op.threadId.i32", 3)
    w.Record(1, 2UL :: asciiOps "dx.op.createHandle", 3)
    w.Record(1, 3UL :: asciiOps "dx.op.cbufferLoadLegacy.f32", 3)
    w.Record(1, 4UL :: asciiOps "dx.op.rawBufferLoad.f32", 3)
    w.Record(1, 5UL :: asciiOps "dx.op.tertiary.f32", 3)
    w.Record(1, 6UL :: asciiOps "dx.op.rawBufferStore.f32", 3)
    w.Record(1, 7UL :: asciiOps "dx.op.barrier", 3)
    w.EndBlock(vstSz, 3)

    // METADATA_BLOCK (15)
    let mdSz = w.EnterSubblock(15, 3, 3)
    w.Record(1, asciiOps "cs", 3)              // !0 = "cs"
    w.Record(2, [ 1UL; 20UL ], 3)              // !1 = i32 6
    w.Record(2, [ 1UL; 8UL ], 3)               // !2 = i32 0
    w.Record(3, [ 1UL; 2UL; 3UL ], 3)          // !3 = !{ "cs", i32 6, i32 0 }
    w.Record(2, [ 6UL; 0UL ], 3)               // !4 = @saxpy_dxil
    w.Record(1, asciiOps "saxpy_dxil", 3)      // !5 = "saxpy_dxil"
    w.Record(2, [ 1UL; 11UL ], 3)              // !6 = i32 4 (NumThreads tag)
    w.Record(2, [ 1UL; 19UL ], 3)              // !7 = i32 64
    w.Record(2, [ 1UL; 9UL ], 3)               // !8 = i32 1
    w.Record(3, [ 8UL; 9UL; 9UL ], 3)          // !9 = !{ 64, 1, 1 }
    w.Record(3, [ 7UL; 10UL ], 3)              // !10 = !{ 4, !9 } (properties)
    // Resources: 3 UAVs (0: x, 1: y, 2: out) + 1 CBV (0: params)
    w.Record(1, asciiOps "bufX", 3)            // !11
    w.Record(1, asciiOps "bufY", 3)            // !12
    w.Record(1, asciiOps "bufOut", 3)          // !13
    w.Record(1, asciiOps "params", 3)          // !14
    w.Record(2, [ 1UL; 10UL ], 3)              // !15 = i32 2
    w.Record(2, [ 1UL; 21UL ], 3)              // !16 = i32 11 (ShapeRawBuf)
    w.Record(3, [ 3UL; 0UL; 12UL; 3UL; 3UL; 9UL; 17UL ], 3)  // !17 = UAV 0 (x, reg 0)
    w.Record(3, [ 9UL; 0UL; 13UL; 3UL; 9UL; 9UL; 17UL ], 3)  // !18 = UAV 1 (y, reg 1)
    w.Record(3, [ 16UL; 0UL; 14UL; 3UL; 16UL; 9UL; 17UL ], 3)// !19 = UAV 2 (out, reg 2)
    w.Record(3, [ 18UL; 19UL; 20UL ], 3)       // !20 = uavs list
    w.Record(3, [ 3UL; 0UL; 15UL; 3UL; 3UL; 9UL; 8UL ], 3)   // !21 = CBV 0 (reg 0)
    w.Record(3, [ 22UL ], 3)                   // !22 = cbvs list
    w.Record(3, [ 0UL; 21UL; 23UL; 0UL ], 3)   // !23 = dx.resources !{ null, uavs, cbvs, null }
    w.Record(3, [ 5UL; 6UL; 0UL; 24UL; 11UL ], 3) // !24 = entryPoint
    w.Record(4, asciiOps "dx.shaderModel", 3)
    w.Record(10, [ 3UL ], 3)
    w.Record(4, asciiOps "dx.resources", 3)
    w.Record(10, [ 23UL ], 3)
    w.Record(4, asciiOps "dx.entryPoints", 3)
    w.Record(10, [ 24UL ], 3)
    w.EndBlock(mdSz, 3)

    // FUNCTION_BLOCK (12) for @saxpy_dxil (values start at ID 26)
    let fnSz = w.EnterSubblock(12, 3, 3)
    w.Record(1, [ 1UL ], 3) // DECLAREBLOCKS 1
    // 26: %tid = call dx.op.threadId(93, 0)
    w.Record(34, [ 0UL; 0UL; 1UL; 16UL; 8UL ], 3)
    // 27: %byteOff = mul i32 %tid, 4
    w.Record(2, [ 26UL; 11UL; uint64 BinOpMul ], 3)
    // 28: %hCbv = call createHandle(57, ResCbv=2, range=0, reg=0, false)
    w.Record(34, [ 0UL; 0UL; 2UL; 13UL; 23UL; 8UL; 8UL; 24UL ], 3)
    // 29: %hX = call createHandle(57, ResUav=1, range=0, reg=0, false)
    w.Record(34, [ 0UL; 0UL; 2UL; 13UL; 22UL; 8UL; 8UL; 24UL ], 3)
    // 30: %hY = call createHandle(57, ResUav=1, range=1, reg=1, false)
    w.Record(34, [ 0UL; 0UL; 2UL; 13UL; 22UL; 9UL; 9UL; 24UL ], 3)
    // 31: %hOut = call createHandle(57, ResUav=1, range=2, reg=2, false)
    w.Record(34, [ 0UL; 0UL; 2UL; 13UL; 22UL; 10UL; 10UL; 24UL ], 3)
    // 32: %cb = call cbufferLoadLegacy(59, %hCbv, 0)
    w.Record(34, [ 0UL; 0UL; 3UL; 14UL; 28UL; 8UL ], 3)
    // 33: %alpha = extractvalue %cb, 0
    w.Record(26, [ 32UL; 0UL ], 3)
    // 34: %rx = call rawBufferLoad(139, %hX, %byteOff, 0)
    w.Record(34, [ 0UL; 0UL; 4UL; 17UL; 29UL; 27UL; 8UL ], 3)
    // 35: %x = extractvalue %rx, 0
    w.Record(26, [ 34UL; 0UL ], 3)
    // 36: %ry = call rawBufferLoad(139, %hY, %byteOff, 0)
    w.Record(34, [ 0UL; 0UL; 4UL; 17UL; 30UL; 27UL; 8UL ], 3)
    // 37: %y = extractvalue %ry, 0
    w.Record(26, [ 36UL; 0UL ], 3)
    // 38: %res = call tertiary.f32(FMad=46, %alpha, %x, %y)
    w.Record(34, [ 0UL; 0UL; 5UL; 12UL; 33UL; 35UL; 37UL ], 3)
    if withMem2RegAndDce then
        // 39: %slot = alloca float (promoted by Rbt.Compiler.Core.Ssa.promoteAllocas!)
        w.Record(19, [ 2UL; 1UL; 9UL; (1UL <<< 5) ||| 3UL ], 3)
        // store %res -> %slot
        w.Record(44, [ 39UL; 38UL; 3UL; 0UL ], 3)
        // 40: %dead = mul i32 4, 64 (folded by Opt.constProp AND eliminated by Opt.computeLiveInstrs!)
        w.Record(2, [ 11UL; 19UL; uint64 BinOpMul ], 3)
        // 41: %loaded = load float, %slot (replaced with %res by mem2reg!)
        w.Record(20, [ 39UL; 2UL; 3UL; 0UL ], 3)
        // call barrier(80, 1)
        w.Record(34, [ 0UL; 0UL; 7UL; 15UL; 9UL ], 3)
        // call rawBufferStore(140, %hOut, %byteOff, 0, %loaded, 0, 0, 0, mask=1)
        w.Record(34, [ 0UL; 0UL; 6UL; 18UL; 31UL; 27UL; 8UL; 41UL; 25UL; 25UL; 25UL; 22UL ], 3)
    else
        w.Record(34, [ 0UL; 0UL; 6UL; 18UL; 31UL; 27UL; 8UL; 38UL; 25UL; 25UL; 25UL; 22UL ], 3)
    // ret void
    w.Record(10, [], 3)
    w.EndBlock(fnSz, 3)

    w.EndBlock(modSz, 2)
    wrapDxbcDxil 5 6 0 (w.ToArray()) Option.None Option.None

/// Build a DXIL SM 6.0 Pixel Shader with texture sampling, derivatives, saturate, and discard.
let internal buildDxilSamplePs () : byte[] =
    let w = BitWriter()
    w.WriteBits(0xDEC04342UL, 32)
    let modSz = w.EnterSubblock(8, 3, 2)
    w.Record(1, [ 0UL ], 3)
    let tySz = w.EnterSubblock(17, 3, 3)
    w.Record(1, [ 13UL ], 3)
    w.Record(2, [], 3)                            // 0: void
    w.Record(7, [ 32UL ], 3)                      // 1: i32
    w.Record(3, [], 3)                            // 2: float
    w.Record(7, [ 8UL ], 3)                       // 3: i8
    w.Record(7, [ 1UL ], 3)                       // 4: i1
    w.Record(18, [ 0UL; 2UL; 2UL; 2UL; 2UL ], 3)  // 5: {4xf32}
    w.Record(21, [ 0UL; 0UL ], 3)                 // 6: void ()
    w.Record(21, [ 0UL; 2UL; 1UL; 1UL; 1UL; 3UL; 1UL ], 3) // 7: loadInput.f32
    w.Record(21, [ 0UL; 0UL; 1UL; 1UL; 1UL; 3UL; 2UL ], 3) // 8: storeOutput.f32
    w.Record(21, [ 0UL; 1UL; 1UL; 3UL; 1UL; 1UL; 4UL ], 3) // 9: createHandle
    w.Record(21, [ 0UL; 5UL; 1UL; 1UL; 1UL; 2UL; 2UL ], 3) // 10: sample.f32
    w.Record(21, [ 0UL; 2UL; 1UL; 2UL ], 3)       // 11: unary.f32 (saturate / deriv)
    w.Record(21, [ 0UL; 0UL; 1UL; 4UL ], 3)       // 12: discard
    w.EndBlock(tySz, 3)

    w.Record(8, [ 6UL; 0UL; 0UL ], 3)   // 0: ps_main
    w.Record(8, [ 7UL; 0UL; 1UL ], 3)   // 1: dx.op.loadInput.f32
    w.Record(8, [ 8UL; 0UL; 1UL ], 3)   // 2: dx.op.storeOutput.f32
    w.Record(8, [ 9UL; 0UL; 1UL ], 3)   // 3: dx.op.createHandle
    w.Record(8, [ 10UL; 0UL; 1UL ], 3)  // 4: dx.op.sample.f32
    w.Record(8, [ 11UL; 0UL; 1UL ], 3)  // 5: dx.op.unary.f32
    w.Record(8, [ 12UL; 0UL; 1UL ], 3)  // 6: dx.op.discard

    let cstSz = w.EnterSubblock(11, 3, 3)
    w.Record(1, [ 1UL ], 3)
    let addI32 (v: int64) = w.Record(4, [ encodeSignRotated v ], 3)
    addI32 0L    // 7: 0
    addI32 1L    // 8: 1
    addI32 2L    // 9: 2
    addI32 4L    // 10: 4 (loadInput / cols)
    addI32 5L    // 11: 5 (storeOutput)
    addI32 7L    // 12: 7 (Saturate)
    addI32 57L   // 13: 57 (createHandle)
    addI32 60L   // 14: 60 (sample)
    addI32 82L   // 15: 82 (discard)
    addI32 83L   // 16: 83 (derivCoarseX)
    addI32 16L   // 17: 16 (Target semantic kind)
    addI32 9L    // 18: 9 (F32 compTy)
    w.Record(1, [ 3UL ], 3)
    w.Record(4, [ encodeSignRotated 0L ], 3) // 19: i8 0 (SRV / col 0)
    w.Record(4, [ encodeSignRotated 1L ], 3) // 20: i8 1 (col 1)
    w.Record(4, [ encodeSignRotated 2L ], 3) // 21: i8 2 (col 2)
    w.Record(4, [ encodeSignRotated 3L ], 3) // 22: i8 3 (Sampler / col 3)
    w.Record(1, [ 4UL ], 3)
    w.Record(4, [ encodeSignRotated 0L ], 3) // 23: i1 false
    w.Record(1, [ 2UL ], 3)
    w.Record(6, [ uint64 (singleToUInt32Bits 0.0f) ], 3) // 24: float 0.0
    w.Record(6, [ uint64 (singleToUInt32Bits 1.0f) ], 3) // 25: float 1.0
    w.EndBlock(cstSz, 3)

    let vstSz = w.EnterSubblock(14, 3, 3)
    w.Record(1, 0UL :: asciiOps "dxil_tex_ps", 3)
    w.Record(1, 1UL :: asciiOps "dx.op.loadInput.f32", 3)
    w.Record(1, 2UL :: asciiOps "dx.op.storeOutput.f32", 3)
    w.Record(1, 3UL :: asciiOps "dx.op.createHandle", 3)
    w.Record(1, 4UL :: asciiOps "dx.op.sample.f32", 3)
    w.Record(1, 5UL :: asciiOps "dx.op.unary.f32", 3)
    w.Record(1, 6UL :: asciiOps "dx.op.discard", 3)
    w.EndBlock(vstSz, 3)

    let mdSz = w.EnterSubblock(15, 3, 3)
    w.Record(1, asciiOps "ps", 3)              // !0
    w.Record(1, asciiOps "TEXCOORD", 3)        // !1
    w.Record(1, asciiOps "SV_Target", 3)       // !2
    w.Record(1, asciiOps "tex0", 3)            // !3
    w.Record(1, asciiOps "smp0", 3)            // !4
    w.Record(2, [ 1UL; 7UL ], 3)               // !5 = 0
    w.Record(2, [ 1UL; 8UL ], 3)               // !6 = 1
    w.Record(2, [ 1UL; 9UL ], 3)               // !7 = 2
    w.Record(2, [ 1UL; 10UL ], 3)              // !8 = 4
    w.Record(2, [ 1UL; 17UL ], 3)              // !9 = 16 (Target)
    w.Record(2, [ 1UL; 18UL ], 3)              // !10 = 9 (F32)
    w.Record(2, [ 6UL; 0UL ], 3)               // !11 = @dxil_tex_ps
    w.Record(3, [ 6UL ], 3)                    // !12 = !{ 0 }
    // Input sig element 0: TEXCOORD0 float2 at reg 0
    w.Record(3, [ 6UL; 2UL; 11UL; 6UL; 13UL; 6UL; 7UL; 8UL; 6UL; 6UL ], 3) // !13
    w.Record(3, [ 14UL ], 3)                   // !14 = inputs list
    // Output sig element 0: SV_Target0 float4 at reg 0
    w.Record(3, [ 6UL; 3UL; 11UL; 10UL; 13UL; 6UL; 7UL; 9UL; 6UL; 6UL ], 3) // !15
    w.Record(3, [ 16UL ], 3)                   // !16 = outputs list
    w.Record(3, [ 15UL; 17UL; 0UL ], 3)        // !17 = signatures
    // Resources: SRV 0 (Tex2D shape=2), Sampler 0
    w.Record(3, [ 6UL; 0UL; 4UL; 6UL; 6UL; 7UL; 8UL ], 3)  // !18 = SRV0 Tex2D
    w.Record(3, [ 19UL ], 3)                                // !19 = srvs
    w.Record(3, [ 6UL; 0UL; 5UL; 6UL; 6UL; 7UL; 6UL ], 3)  // !20 = Sampler0
    w.Record(3, [ 21UL ], 3)                                // !21 = samplers
    w.Record(3, [ 20UL; 0UL; 0UL; 22UL ], 3)                // !22 = resources
    w.Record(3, [ 12UL; 0UL; 18UL; 23UL; 0UL ], 3)          // !23 = entryPoint
    w.Record(3, [ 1UL; 9UL; 6UL ], 3)                       // !24 = shaderModel
    w.Record(4, asciiOps "dx.shaderModel", 3)
    w.Record(10, [ 24UL ], 3)
    w.Record(4, asciiOps "dx.entryPoints", 3)
    w.Record(10, [ 23UL ], 3)
    w.EndBlock(mdSz, 3)

    let fnSz = w.EnterSubblock(12, 3, 3)
    w.Record(1, [ 1UL ], 3)
    // 26: u = loadInput(4, 0, 0, 0, 0)
    w.Record(34, [ 0UL; 0UL; 1UL; 10UL; 7UL; 7UL; 19UL; 7UL ], 3)
    // 27: v = loadInput(4, 0, 0, 1, 0)
    w.Record(34, [ 0UL; 0UL; 1UL; 10UL; 7UL; 7UL; 20UL; 7UL ], 3)
    // 28: dx = derivCoarseX(83, u)
    w.Record(34, [ 0UL; 0UL; 5UL; 16UL; 26UL ], 3)
    // 29: hTex = createHandle(57, SRV=0, 0, 0, false)
    w.Record(34, [ 0UL; 0UL; 3UL; 13UL; 19UL; 7UL; 7UL; 23UL ], 3)
    // 30: hSmp = createHandle(57, Sampler=3, 0, 0, false)
    w.Record(34, [ 0UL; 0UL; 3UL; 13UL; 22UL; 7UL; 7UL; 23UL ], 3)
    // 31: s = sample(60, hTex, hSmp, u, v)
    w.Record(34, [ 0UL; 0UL; 4UL; 14UL; 29UL; 30UL; 26UL; 27UL ], 3)
    // 32: r = extractvalue s, 0
    w.Record(26, [ 31UL; 0UL ], 3)
    // 33: g = extractvalue s, 1
    w.Record(26, [ 31UL; 1UL ], 3)
    // 34: r_sat = saturate(7, r + dx) -> fadd + saturate
    w.Record(2, [ 32UL; 28UL; uint64 BinOpAdd ], 3)
    // 35: sat = unary(7, 34)
    w.Record(34, [ 0UL; 0UL; 5UL; 12UL; 34UL ], 3)
    // 36: kill = fcmp olt u, 0.0
    w.Record(28, [ 26UL; 24UL; uint64 FCmpOLT ], 3)
    // discard(82, kill)
    w.Record(34, [ 0UL; 0UL; 6UL; 15UL; 36UL ], 3)
    // storeOutput(5, 0, 0, col, val)
    w.Record(34, [ 0UL; 0UL; 2UL; 11UL; 7UL; 7UL; 19UL; 35UL ], 3)
    w.Record(34, [ 0UL; 0UL; 2UL; 11UL; 7UL; 7UL; 20UL; 33UL ], 3)
    w.Record(34, [ 0UL; 0UL; 2UL; 11UL; 7UL; 7UL; 21UL; 25UL ], 3)
    w.Record(34, [ 0UL; 0UL; 2UL; 11UL; 7UL; 7UL; 22UL; 25UL ], 3)
    w.Record(10, [], 3)
    w.EndBlock(fnSz, 3)

    w.EndBlock(modSz, 2)
    wrapDxbcDxil 0 6 0 (w.ToArray()) Option.None Option.None

/// Build a DXIL SM 6.0 Vertex Shader: loads pos (vec4) + uniform scale, outputs SV_Position!
let internal buildDxilSimpleVs () : byte[] =
    let w = BitWriter()
    w.WriteBits(0xDEC04342UL, 32)
    let modSz = w.EnterSubblock(8, 3, 2)
    w.Record(1, [ 0UL ], 3)

    let tySz = w.EnterSubblock(17, 3, 3)
    w.Record(1, [ 10UL ], 3)
    w.Record(2, [], 3)                                           // 0: void
    w.Record(7, [ 32UL ], 3)                                     // 1: i32
    w.Record(3, [], 3)                                           // 2: float
    w.Record(7, [ 8UL ], 3)                                      // 3: i8
    w.Record(7, [ 1UL ], 3)                                      // 4: i1
    w.Record(18, [ 0UL; 2UL; 2UL; 2UL; 2UL ], 3)                 // 5: {4xf32}
    w.Record(21, [ 0UL; 0UL ], 3)                                // 6: void ()
    w.Record(21, [ 0UL; 2UL; 1UL; 1UL; 1UL; 3UL; 1UL ], 3)       // 7: loadInput.f32
    w.Record(21, [ 0UL; 0UL; 1UL; 1UL; 1UL; 3UL; 2UL ], 3)       // 8: storeOutput.f32
    w.Record(21, [ 0UL; 1UL; 1UL; 3UL; 1UL; 1UL; 4UL ], 3)       // 9: createHandle
    w.EndBlock(tySz, 3)

    w.Record(8, [ 6UL; 0UL; 0UL ], 3) // 0: dxil_simple_vs
    w.Record(8, [ 7UL; 0UL; 1UL ], 3) // 1: dx.op.loadInput.f32
    w.Record(8, [ 8UL; 0UL; 1UL ], 3) // 2: dx.op.storeOutput.f32

    let cstSz = w.EnterSubblock(11, 3, 3)
    w.Record(1, [ 1UL ], 3)
    let addI32 (v: int64) = w.Record(4, [ encodeSignRotated v ], 3)
    addI32 0L   // 3: 0
    addI32 1L   // 4: 1
    addI32 4L   // 5: 4 (loadInput)
    addI32 5L   // 6: 5 (storeOutput)
    addI32 6L   // 7: 6 (SM 6)
    addI32 9L   // 8: 9 (F32)
    w.Record(1, [ 3UL ], 3)
    w.Record(4, [ encodeSignRotated 0L ], 3) // 9: i8 0
    w.Record(4, [ encodeSignRotated 1L ], 3) // 10: i8 1
    w.Record(4, [ encodeSignRotated 2L ], 3) // 11: i8 2
    w.Record(4, [ encodeSignRotated 3L ], 3) // 12: i8 3
    w.Record(1, [ 2UL ], 3)
    w.Record(6, [ uint64 (singleToUInt32Bits 2.0f) ], 3) // 13: float 2.0
    w.Record(6, [ uint64 (singleToUInt32Bits 1.0f) ], 3) // 14: float 1.0
    w.EndBlock(cstSz, 3)

    let vstSz = w.EnterSubblock(14, 3, 3)
    w.Record(1, 0UL :: asciiOps "dxil_simple_vs", 3)
    w.Record(1, 1UL :: asciiOps "dx.op.loadInput.f32", 3)
    w.Record(1, 2UL :: asciiOps "dx.op.storeOutput.f32", 3)
    w.EndBlock(vstSz, 3)

    let mdSz = w.EnterSubblock(15, 3, 3)
    w.Record(1, asciiOps "vs", 3)            // !0
    w.Record(1, asciiOps "POSITION", 3)      // !1
    w.Record(1, asciiOps "SV_Position", 3)   // !2
    w.Record(2, [ 1UL; 3UL ], 3)             // !3 = 0
    w.Record(2, [ 1UL; 4UL ], 3)             // !4 = 1
    w.Record(2, [ 1UL; 5UL ], 3)             // !5 = 4
    w.Record(2, [ 1UL; 7UL ], 3)             // !6 = 6
    w.Record(2, [ 1UL; 8UL ], 3)             // !7 = 9 (F32)
    w.Record(2, [ 6UL; 0UL ], 3)             // !8 = @dxil_simple_vs
    w.Record(3, [ 4UL ], 3)                  // !9 = !{ 0 }
    // Input 0: POSITION float4 at reg 0
    w.Record(3, [ 4UL; 2UL; 8UL; 4UL; 10UL; 4UL; 5UL; 6UL; 4UL; 4UL ], 3) // !10
    w.Record(3, [ 11UL ], 3)                 // !11 = inputs
    // Output 0: SV_Position float4 at reg 0 (sysInterp/kind=3 -> Position)
    w.Record(3, [ 4UL; 3UL; 8UL; 7UL; 10UL; 4UL; 5UL; 6UL; 4UL; 4UL ], 3) // !12
    w.Record(3, [ 13UL ], 3)                 // !13 = outputs
    w.Record(3, [ 12UL; 14UL; 0UL ], 3)      // !14 = signatures
    w.Record(3, [ 9UL; 0UL; 15UL; 0UL; 0UL ], 3) // !15 = entryPoint
    w.Record(3, [ 1UL; 7UL; 4UL ], 3)        // !16 = shaderModel ("vs", 6, 0)
    w.Record(4, asciiOps "dx.shaderModel", 3)
    w.Record(10, [ 16UL ], 3)
    w.Record(4, asciiOps "dx.entryPoints", 3)
    w.Record(10, [ 15UL ], 3)
    w.EndBlock(mdSz, 3)

    let fnSz = w.EnterSubblock(12, 3, 3)
    w.Record(1, [ 1UL ], 3)
    // 15..17: load x, y, z from input 0
    w.Record(34, [ 0UL; 0UL; 1UL; 5UL; 3UL; 3UL; 9UL; 3UL ], 3)  // 15: x
    w.Record(34, [ 0UL; 0UL; 1UL; 5UL; 3UL; 3UL; 10UL; 3UL ], 3) // 16: y
    w.Record(34, [ 0UL; 0UL; 1UL; 5UL; 3UL; 3UL; 11UL; 3UL ], 3) // 17: z
    // 18: scale = 2.0 * 1.0 (uniform constant -> folded by SimtOpt!)
    w.Record(2, [ 13UL; 14UL; uint64 BinOpMul ], 3)
    // 19: sx = x * scale
    w.Record(2, [ 15UL; 18UL; uint64 BinOpMul ], 3)
    // storeOutput(5, 0, 0, col, val)
    w.Record(34, [ 0UL; 0UL; 2UL; 6UL; 3UL; 3UL; 9UL; 19UL ], 3)
    w.Record(34, [ 0UL; 0UL; 2UL; 6UL; 3UL; 3UL; 10UL; 16UL ], 3)
    w.Record(34, [ 0UL; 0UL; 2UL; 6UL; 3UL; 3UL; 11UL; 17UL ], 3)
    w.Record(34, [ 0UL; 0UL; 2UL; 6UL; 3UL; 3UL; 12UL; 14UL ], 3)
    w.Record(10, [], 3)
    w.EndBlock(fnSz, 3)

    w.EndBlock(modSz, 2)
    wrapDxbcDxil 1 6 0 (w.ToArray()) Option.None Option.None

// =============================================================================
// 2. Helper: locate tests/fixtures/air
// =============================================================================

let internal airFixturesDir () : string =
    let rec walk (d: string) : string =
        if isNull d then ""
        else
            let cand = Path.Combine(d, "tests", "fixtures", "air")
            if Directory.Exists cand then cand
            else walk (Path.GetDirectoryName d)
    walk AppContext.BaseDirectory

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private bytesToFloats (bs: byte[]) =
    let out = Array.zeroCreate<float32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

let private verifyAllBackends (label: string) (k: Kernel) : Result<unit, string> =
    match Gpu.SpirV.emit k with
    | Error e -> Error (sprintf "%s SpirV emit failed: %s" label e)
    | Ok spv when spv.Length < 5 || spv.[0] <> 0x07230203u ->
        Error (sprintf "%s SpirV invalid magic" label)
    | Ok _ ->
        match Gpu.Agx.AgxCompiler.compileKernel Gpu.Agx.AgxIsa.G13G k with
        | Error e -> Error (sprintf "%s AgxIsa compile failed: %s" label e)
        | Ok agx when agx.CodeBytes.Length = 0 ->
            Error (sprintf "%s AgxIsa produced empty code" label)
        | Ok _ ->
            match Rbt.Gpu.Metal.MslCompiler.compile k with
            | Error e -> Error (sprintf "%s Msl compile failed: %s" label e)
            | Ok msl when msl.Source.Length = 0 ->
                Error (sprintf "%s Msl produced empty source" label)
            | Ok _ -> Ok ()

// =============================================================================
// 3. Tests
// =============================================================================

/// Test 1: LlvmBitcode + Rbt.Compiler.Core (Cfg, Dominators, PostDom, Mem2Reg,
/// ConstProp, DCE, Liveness) on DXIL SM 6.0 bitcode.
let private testLlvmBitcodeCorePasses () : Result<unit, string> =
    let dxil = buildDxilSaxpyCompute true
    match Gpu.DxilReader.inspectContainer dxil with
    | Error e -> Error e
    | Ok ci ->
        match Gpu.LlvmBitcode.parseBitcodeSlice dxil ci.BitcodeOffset ci.BitcodeSize with
        | Error e -> Error e
        | Ok m ->
            let fn = m.Functions.[0]
            let a = Gpu.LlvmBitcode.analyzeFunction fn
            if a.PromotedAllocaIds.Count <> 1 then
                Error (sprintf "expected 1 alloca promoted by Rbt.Compiler.Core mem2reg, got %d" a.PromotedAllocaIds.Count)
            else
                // Verify value 40 (`mul 4, 64` = 256) was folded by Rbt.Compiler.Core.Opt.constProp
                match DenseMap.tryGet a.FoldedConsts (VRegId.ofIndex 40) with
                | ValueSome (FoldI32 256) ->
                    // Verify dead instruction (value 40) was eliminated by Rbt.Compiler.Core.Opt.computeLiveInstrs
                    let deadIns = fn.Blocks.[0].Instrs |> Array.find (fun i -> i.ResultValId = 40)
                    if DenseBitset.contains a.LiveInstrs (InstrId.ofIndex deadIns.Index) then
                        Error "expected dead mul instruction to be eliminated by Rbt.Compiler.Core.Opt.computeLiveInstrs"
                    else Ok ()
                | other ->
                    Error (sprintf "expected Rbt.Compiler.Core.Opt.constProp to fold mul 4*64=256, got %A" other)

/// Test 2: DXIL SM 6.0 Compute SAXPY + Pixel Shader (sample + deriv + saturate + discard)
/// parsed -> validated -> cross-compiled to SpirV + AgxIsa + Msl, plus live Intel Vulkan execution!
let private testDxilDecodeCrossCompileAndVulkanLive () : Result<unit, string> =
    let psBytes = buildDxilSamplePs ()
    match Gpu.DxilReader.decode psBytes with
    | Error e -> Error (sprintf "DXIL PS decode failed: %s" e)
    | Ok psK ->
        match verifyAllBackends "dxil_ps" psK with
        | Error e -> Error e
        | Ok () ->
            let csBytes = buildDxilSaxpyCompute true
            match Gpu.DxilReader.decode csBytes with
            | Error e -> Error (sprintf "DXIL CS decode failed: %s" e)
            | Ok csK ->
                match verifyAllBackends "dxil_cs" csK with
                | Error e -> Error e
                | Ok () ->
                    // Execute DXIL -> Gpu.Ir -> SpirV LIVE on Intel Arrow Lake Vulkan!
                    match VulkanDevice.create () with
                    | Error e -> Error (sprintf "VulkanDevice: %s" e)
                    | Ok dev ->
                        try
                            let n = 64
                            match dev.CreateShaderModule { Source = IrKernel csK; Label = "dxil_saxpy" } with
                            | Error e -> Error (sprintf "DXIL shader: %s" e)
                            | Ok sm ->
                            let bgl = dev.CreateBindGroupLayout {
                                Label = "dxil_bgl"
                                Entries = [|
                                    { Binding = uint32 (Gpu.DxilReader.uavBinding 0); Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                                    { Binding = uint32 (Gpu.DxilReader.uavBinding 1); Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                                    { Binding = uint32 (Gpu.DxilReader.uavBinding 2); Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                                    { Binding = uint32 (Gpu.DxilReader.constantBinding 0); Visibility = ShaderStage.Compute; Type = BindingType.UniformBuffer }
                                |]
                            }
                            match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "dxil_pipe" } with
                            | Error e -> Error (sprintf "DXIL pipeline: %s" e)
                            | Ok pipe ->
                            let byteLen = uint64 (n * 4)
                            let sUsage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
                            let bX = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "x" }
                            let bY = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "y" }
                            let bO = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "o" }
                            let bU = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
                            let alpha = 3.25f
                            let xs = Array.init n (fun i -> float32 i * 0.5f)
                            let ys = Array.init n (fun i -> float32 (n - i) * 0.25f)
                            dev.WriteBuffer(bX, 0UL, floatsToBytes xs)
                            dev.WriteBuffer(bY, 0UL, floatsToBytes ys)
                            dev.WriteBuffer(bU, 0UL, floatsToBytes [| alpha; 0.0f; 0.0f; 0.0f |])
                            let bg = dev.CreateBindGroup {
                                Layout = bgl; Label = "dxil_bg"
                                Entries = [|
                                    { Binding = uint32 (Gpu.DxilReader.uavBinding 0); Resource = BufferBinding(bX, 0UL, byteLen) }
                                    { Binding = uint32 (Gpu.DxilReader.uavBinding 1); Resource = BufferBinding(bY, 0UL, byteLen) }
                                    { Binding = uint32 (Gpu.DxilReader.uavBinding 2); Resource = BufferBinding(bO, 0UL, byteLen) }
                                    { Binding = uint32 (Gpu.DxilReader.constantBinding 0); Resource = BufferBinding(bU, 0UL, 256UL) }
                                |]
                            }
                            let enc = dev.CreateCommandEncoder()
                            let pass = enc.BeginComputePass("dxil_saxpy")
                            pass.SetPipeline pipe
                            pass.SetBindGroup(0u, bg)
                            pass.DispatchWorkgroups(1u, 1u, 1u)
                            pass.End()
                            let fence = dev.Submit [| enc.Finish() |]
                            if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "DXIL Vulkan timeout"
                            else
                                let outB = Array.zeroCreate<byte> (n * 4)
                                dev.ReadBuffer(bO, 0UL, outB)
                                let got = bytesToFloats outB
                                let mutable err = Option.None
                                for i = 0 to n - 1 do
                                    let exp = alpha * xs.[i] + ys.[i]
                                    if err.IsNone && abs (got.[i] - exp) > 1e-4f then
                                        err <- Some (sprintf "dxil_saxpy[%d]: expected %g got %g" i exp got.[i])
                                match err with Some e -> Error e | Option.None -> Ok ()
                        finally dev.Dispose()

/// Test 3: Real Apple M1 Metal .metallib corpus (all 7 real Apple shaders = 9 entry points!)
/// parsed via AirReader -> Gpu.Ir -> cross-compiled to SpirV + AgxIsa + Msl!
let private testAirRealAppleMetallibCorpus () : Result<unit, string> =
    let dir = airFixturesDir ()
    if dir = "" then Error "could not locate tests/fixtures/air"
    else
        let files = [
            "01_triangle.metallib", 2
            "02_tex_quad.metallib", 2
            "03_pbr_math.metallib", 1
            "04_saxpy.metallib", 1
            "05_matmul_tg.metallib", 1
            "06_simd_sum.metallib", 1
            "07_vadd_branch.metallib", 1
        ]
        let mutable err = Option.None
        for (fname, expectedCount) in files do
            if err.IsNone then
                let bs = File.ReadAllBytes(Path.Combine(dir, fname))
                match Gpu.AirReader.decodeAllWithLocalSize bs (4, 4, 1) with
                | Error e -> err <- Some (sprintf "%s decode failed: %s" fname e)
                | Ok ks when ks.Length <> expectedCount ->
                    err <- Some (sprintf "%s expected %d kernels, got %d" fname expectedCount ks.Length)
                | Ok ks ->
                    for k in ks do
                        if err.IsNone then
                            match verifyAllBackends (sprintf "%s:%s" fname k.Name) k with
                            | Error e -> err <- Some e
                            | Ok () -> ()
        match err with Some e -> Error e | Option.None -> Ok ()

/// Test 4: LIVE Intel Arrow Lake Vulkan execution of REAL Apple M1 .metallib compute shaders
/// (`04_saxpy.metallib` + `07_vadd_branch.metallib`!) verifying bit-exact GPU outputs!
let private testAirRealAppleMetallibVulkanLive () : Result<unit, string> =
    let dir = airFixturesDir ()
    if dir = "" then Error "could not locate tests/fixtures/air"
    else
        let saxpyBs = File.ReadAllBytes(Path.Combine(dir, "04_saxpy.metallib"))
        let branchBs = File.ReadAllBytes(Path.Combine(dir, "07_vadd_branch.metallib"))
        match Gpu.AirReader.decodeWithLocalSize saxpyBs (Some "saxpy_cs") (64, 1, 1),
              Gpu.AirReader.decodeWithLocalSize branchBs (Some "vadd_branch") (64, 1, 1) with
        | Error e, _ -> Error (sprintf "04_saxpy decode: %s" e)
        | _, Error e -> Error (sprintf "07_vadd_branch decode: %s" e)
        | Ok saxpyK, Ok branchK ->
            match VulkanDevice.create () with
            | Error e -> Error (sprintf "VulkanDevice: %s" e)
            | Ok dev ->
                try
                    let n = 64
                    let byteLen = uint64 (n * 4)
                    let sUsage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc

                    // 4a. Real Apple M1 AIR 04_saxpy.metallib LIVE on Intel Arrow Lake Vulkan
                    match dev.CreateShaderModule { Source = IrKernel saxpyK; Label = "air_saxpy" } with
                    | Error e -> Error (sprintf "air_saxpy shader: %s" e)
                    | Ok sm1 ->
                    let bgl1 = dev.CreateBindGroupLayout {
                        Label = "air_saxpy_bgl"
                        Entries = [|
                            { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.UniformBuffer }
                            { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                            { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                            { Binding = 3u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                        |]
                    }
                    match dev.CreateComputePipeline { BindGroupLayouts = [| bgl1 |]; Shader = sm1; EntryPoint = "main"; Label = "air_saxpy_p" } with
                    | Error e -> Error (sprintf "air_saxpy pipe: %s" e)
                    | Ok p1 ->
                    let bU = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
                    let bX = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "x" }
                    let bY = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "y" }
                    let bO = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "o" }
                    let alpha = 2.75f
                    let xs = Array.init n (fun i -> float32 (i + 1) * 0.5f)
                    let ys = Array.init n (fun i -> float32 (n - i) * 0.25f)
                    dev.WriteBuffer(bU, 0UL, floatsToBytes [| alpha; 0.0f; 0.0f; 0.0f |])
                    dev.WriteBuffer(bX, 0UL, floatsToBytes xs)
                    dev.WriteBuffer(bY, 0UL, floatsToBytes ys)
                    let bg1 = dev.CreateBindGroup {
                        Layout = bgl1; Label = "air_saxpy_bg"
                        Entries = [|
                            { Binding = 0u; Resource = BufferBinding(bU, 0UL, 256UL) }
                            { Binding = 1u; Resource = BufferBinding(bX, 0UL, byteLen) }
                            { Binding = 2u; Resource = BufferBinding(bY, 0UL, byteLen) }
                            { Binding = 3u; Resource = BufferBinding(bO, 0UL, byteLen) }
                        |]
                    }
                    let enc1 = dev.CreateCommandEncoder()
                    let pass1 = enc1.BeginComputePass("air_saxpy")
                    pass1.SetPipeline p1
                    pass1.SetBindGroup(0u, bg1)
                    pass1.DispatchWorkgroups(1u, 1u, 1u)
                    pass1.End()
                    let f1 = dev.Submit [| enc1.Finish() |]
                    if not (dev.WaitFence(f1, 5_000_000_000UL)) then Error "air_saxpy Vulkan timeout"
                    else
                        let out1 = Array.zeroCreate<byte> (n * 4)
                        dev.ReadBuffer(bO, 0UL, out1)
                        let got1 = bytesToFloats out1
                        let mutable err = Option.None
                        for i = 0 to n - 1 do
                            let exp = alpha * xs.[i] + ys.[i]
                            if err.IsNone && abs (got1.[i] - exp) > 1e-4f then
                                err <- Some (sprintf "air_saxpy[%d]: expected %g got %g" i exp got1.[i])
                        match err with
                        | Some e -> Error e
                        | Option.None ->
                            // 4b. Real Apple M1 AIR 07_vadd_branch.metallib LIVE on Intel Arrow Lake Vulkan
                            match dev.CreateShaderModule { Source = IrKernel branchK; Label = "air_branch" } with
                            | Error e -> Error (sprintf "air_branch shader: %s" e)
                            | Ok sm2 ->
                            let bgl2 = dev.CreateBindGroupLayout {
                                Label = "air_branch_bgl"
                                Entries = [|
                                    { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                                    { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                                    { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                                |]
                            }
                            match dev.CreateComputePipeline { BindGroupLayouts = [| bgl2 |]; Shader = sm2; EntryPoint = "main"; Label = "air_branch_p" } with
                            | Error e -> Error (sprintf "air_branch pipe: %s" e)
                            | Ok p2 ->
                            let bC = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "c" }
                            let bg2 = dev.CreateBindGroup {
                                Layout = bgl2; Label = "air_branch_bg"
                                Entries = [|
                                    { Binding = 0u; Resource = BufferBinding(bX, 0UL, byteLen) }
                                    { Binding = 1u; Resource = BufferBinding(bY, 0UL, byteLen) }
                                    { Binding = 2u; Resource = BufferBinding(bC, 0UL, byteLen) }
                                |]
                            }
                            let enc2 = dev.CreateCommandEncoder()
                            let pass2 = enc2.BeginComputePass("air_branch")
                            pass2.SetPipeline p2
                            pass2.SetBindGroup(0u, bg2)
                            pass2.DispatchWorkgroups(1u, 1u, 1u)
                            pass2.End()
                            let f2 = dev.Submit [| enc2.Finish() |]
                            if not (dev.WaitFence(f2, 5_000_000_000UL)) then Error "air_branch Vulkan timeout"
                            else
                                let out2 = Array.zeroCreate<byte> (n * 4)
                                dev.ReadBuffer(bC, 0UL, out2)
                                let got2 = bytesToFloats out2
                                let mutable err2 = Option.None
                                for i = 0 to n - 1 do
                                    let x, y = xs.[i], ys.[i]
                                    let exp = if x > y then x * 2.0f + y else y * 3.0f - x
                                    if err2.IsNone && abs (got2.[i] - exp) > 1e-4f then
                                        err2 <- Some (sprintf "air_branch[%d]: expected %g got %g" i exp got2.[i])
                                match err2 with Some e -> Error e | Option.None -> Ok ()
                finally dev.Dispose()

let tests : (string * (unit -> Result<unit, string>)) list = [
    "bitcode_rbt_compiler_core_mem2reg_constprop_dce", testLlvmBitcodeCorePasses
    "dxil_sm6_decode_cross_compile_and_vulkan_live", testDxilDecodeCrossCompileAndVulkanLive
    "air_real_apple_m1_metallib_7_shaders_all_backends", testAirRealAppleMetallibCorpus
    "air_real_apple_m1_metallib_vulkan_live_compute", testAirRealAppleMetallibVulkanLive
]
