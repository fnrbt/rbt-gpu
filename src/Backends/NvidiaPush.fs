module Gpu.NvidiaPush

// =============================================================================
// Pure-F# Host-Neutral NVIDIA Pushbuffer / GPFIFO / QMD Encoder
// =============================================================================
// Freestanding-compatible (zero BCL collections, zero reflection, zero printf).
// Compiles cleanly on both `.NET 10` and `rbtc --kernel` (0 undefined symbols).
//
// Implements exact Turing (SM75) -> Ampere (SM80/86) -> Ada (SM89) ->
// Blackwell (SM120) command stream formats:
//   - Subchannel Method Headers: INC, NON_INC, ONE_INC, IMMD
//   - GPFIFO 8-byte GP_ENTRY descriptors
//   - QMD (Queue Meta Data) v2.2 (Turing), v3.0 (Ampere/Ada), v4.0 (Blackwell)
//   - Hardware Engine Classes: Compute (C5C0/C7C0/C9C0/CBC0),
//                              3D      (C597/C797/C997/CB97),
//                              DMA     (C5B5/C7B5/C9B5/CBB5)
//   - HOST_SEMAPHORE Acquire/Release & Compute PCAS Dispatch

#if RBT
open Gpu.NvidiaSass.SassTypes
#else
open Gpu.Nvidia.SassTypes
#endif

// -----------------------------------------------------------------------------
// Engine Subchannel Assignments & Hardware Classes
// -----------------------------------------------------------------------------

// Grounded against NVIDIA 595.71.05 kernel headers (cla06fsubch.h, clc46f..clca6f, clc5b5..clcab5).
module Subch =
    let [<Literal>] ThreeD  = 0 // NVA06F_SUBCHANNEL_3D = 0
    let [<Literal>] Compute = 1 // NVA06F_SUBCHANNEL_COMPUTE = 1
    let [<Literal>] I2m     = 2 // NVA06F_SUBCHANNEL_I2M = 2
    let [<Literal>] TwoD    = 3 // NVA06F_SUBCHANNEL_2D = 3
    let [<Literal>] DmaCopy = 4 // NVA06F_SUBCHANNEL_COPY_ENGINE = 4

module HwClass =
    // Turing (SM75): TURING_CHANNEL_GPFIFO_A (clc46f.h), TURING_DMA_COPY_A (clc5b5.h)
    let [<Literal>] TuringCompute = 0xC5C0u
    let [<Literal>] Turing3D      = 0xC597u
    let [<Literal>] TuringDma     = 0xC5B5u
    let [<Literal>] TuringChannel = 0xC46Fu
    // Ampere GA100 (SM80) / GA10x (SM86): AMPERE_CHANNEL_GPFIFO_A (clc56f.h), AMPERE_DMA_COPY_A/B (clc6b5/clc7b5.h)
    let [<Literal>] AmpereComputeA = 0xC6C0u
    let [<Literal>] AmpereDmaA     = 0xC6B5u
    let [<Literal>] AmpereCompute  = 0xC7C0u
    let [<Literal>] Ampere3D       = 0xC797u
    let [<Literal>] AmpereDma      = 0xC7B5u
    let [<Literal>] AmpereChannel  = 0xC56Fu
    // Ada Lovelace AD10x (SM89): reuses AMPERE_CHANNEL_GPFIFO_A (0xC56F) & AMPERE_DMA_COPY_B (0xC7B5)
    let [<Literal>] AdaCompute    = 0xC9C0u
    let [<Literal>] Ada3D         = 0xC997u
    let [<Literal>] AdaDma        = 0xC7B5u
    let [<Literal>] AdaChannel    = 0xC56Fu
    // Hopper GH100: HOPPER_CHANNEL_GPFIFO_A (clc86f.h), HOPPER_DMA_COPY_A (clc8b5.h)
    let [<Literal>] HopperDma     = 0xC8B5u
    let [<Literal>] HopperChannel = 0xC86Fu
    // Blackwell GB100: BLACKWELL_CHANNEL_GPFIFO_A (clc96f.h), BLACKWELL_DMA_COPY_A (clc9b5.h)
    let [<Literal>] BlackwellGb100Dma     = 0xC9B5u
    let [<Literal>] BlackwellGb100Channel = 0xC96Fu
    // Blackwell GB20x (SM120, RTX 5090): BLACKWELL_CHANNEL_GPFIFO_B (clca6f.h), BLACKWELL_DMA_COPY_B (clcab5.h)
    let [<Literal>] BlackwellCompute = 0xCBC0u
    let [<Literal>] Blackwell3D      = 0xCB97u
    let [<Literal>] BlackwellDma     = 0xCAB5u
    let [<Literal>] BlackwellChannel = 0xCA6Fu

// Method offsets (byte offsets in class register space)
module Method =
    // Common
    let [<Literal>] SetObject = 0x0000u

    // Unified Channel GPFIFO Host Semaphores (clc46f.h .. clca6f.h: SEM_ADDR_LO..SEM_EXECUTE)
    let [<Literal>] SemAddrLo      = 0x005Cu
    let [<Literal>] SemAddrHi      = 0x0060u
    let [<Literal>] SemPayloadLo   = 0x0064u
    let [<Literal>] SemPayloadHi   = 0x0068u
    let [<Literal>] SemExecute     = 0x006Cu
    // SemExecute field encodings (clc46f.h .. clca6f.h)
    let [<Literal>] SemOpAcquire      = 0u
    let [<Literal>] SemOpRelease      = 1u
    let [<Literal>] SemOpAcqStrictGeq = 2u
    let [<Literal>] SemOpAcqCircGeq   = 3u
    let [<Literal>] SemSwitchTsgEn    = 1u <<< 12
    let [<Literal>] SemReleaseWfiEn   = 1u <<< 20
    let [<Literal>] SemPayload32Bit   = 0u
    let [<Literal>] SemPayload64Bit   = 1u <<< 24
    // Legacy aliases (for any external readers referencing old names)
    let [<Literal>] SemPayload = SemPayloadLo

    // Compute class (C5C0/C7C0/C9C0/CBC0)
    let [<Literal>] SetProgramRegionA       = 0x1608u
    let [<Literal>] SetProgramRegionB       = 0x160Cu
    let [<Literal>] SendPcasA               = 0x02B4u
    let [<Literal>] SendSignalingPcas2B     = 0x02C0u
    let [<Literal>] SetShaderSharedMemWinA  = 0x02A0u
    let [<Literal>] SetShaderSharedMemWinB  = 0x02A4u
    let [<Literal>] SetShaderLocalMemWinA   = 0x07B0u
    let [<Literal>] SetShaderLocalMemWinB   = 0x07B4u

    // DMA Copy class (C5B5/C7B5/C9B5/CBB5)
    let [<Literal>] DmaOffsetInUpper  = 0x0400u
    let [<Literal>] DmaOffsetInLower  = 0x0404u
    let [<Literal>] DmaOffsetOutUpper = 0x0408u
    let [<Literal>] DmaOffsetOutLower = 0x040Cu
    let [<Literal>] DmaPitchIn        = 0x0410u
    let [<Literal>] DmaPitchOut       = 0x0414u
    let [<Literal>] DmaLineLengthIn   = 0x0418u
    let [<Literal>] DmaLineCount      = 0x041Cu
    let [<Literal>] DmaLaunch         = 0x0300u

    // 3D class (C597/C797/C997/CB97)
    let [<Literal>] SetViewportClipH  = 0x0C00u
    let [<Literal>] SetViewportClipV  = 0x0C04u
    let [<Literal>] SetScissorEnable  = 0x0E00u
    let [<Literal>] SetScissorH       = 0x0E04u
    let [<Literal>] SetScissorV       = 0x0E08u
    let [<Literal>] SetRtColorAddrHi  = 0x0800u
    let [<Literal>] SetRtColorAddrLo  = 0x0804u
    let [<Literal>] SetRtColorWidth   = 0x0808u
    let [<Literal>] SetRtColorHeight  = 0x080Cu
    let [<Literal>] SetRtColorFormat  = 0x0810u
    let [<Literal>] ClearBuffers      = 0x19D0u
    let [<Literal>] DrawVertexBegin   = 0x1618u
    let [<Literal>] DrawVertexEnd     = 0x1614u

// -----------------------------------------------------------------------------
// Pushbuffer Method Headers (NV906F Format)
// -----------------------------------------------------------------------------

module Header =
    let [<Literal>] ModeInc    = 1u
    let [<Literal>] ModeNonInc = 3u
    let [<Literal>] ModeImmd   = 4u
    let [<Literal>] ModeOneInc = 5u

    let inline encode (mode: uint32) (subch: int) (methodByteOff: uint32) (countOrImm: uint32) : uint32 =
        ((mode &&& 0x7u) <<< 29)
        ||| ((countOrImm &&& 0x1FFFu) <<< 16)
        ||| ((uint32 subch &&& 0x7u) <<< 13)
        ||| ((methodByteOff >>> 2) &&& 0xFFFu)

    let inline inc (subch: int) (methodByteOff: uint32) (count: int) : uint32 =
        encode ModeInc subch methodByteOff (uint32 count)

    let inline nonInc (subch: int) (methodByteOff: uint32) (count: int) : uint32 =
        encode ModeNonInc subch methodByteOff (uint32 count)

    let inline oneInc (subch: int) (methodByteOff: uint32) (count: int) : uint32 =
        encode ModeOneInc subch methodByteOff (uint32 count)

    let inline immd (subch: int) (methodByteOff: uint32) (imm13: uint32) : uint32 =
        encode ModeImmd subch methodByteOff imm13

    let inline decodeMode (hdr: uint32) : uint32 = (hdr >>> 29) &&& 0x7u
    let inline decodeCount (hdr: uint32) : uint32 = (hdr >>> 16) &&& 0x1FFFu
    let inline decodeSubch (hdr: uint32) : int = int ((hdr >>> 13) &&& 0x7u)
    let inline decodeMethod (hdr: uint32) : uint32 = (hdr &&& 0xFFFu) <<< 2

// -----------------------------------------------------------------------------
// GPFIFO Entry (8 bytes = Entry0, Entry1)
// -----------------------------------------------------------------------------

[<Struct>]
type GpFifoEntry = {
    Entry0: uint32
    Entry1: uint32
}

module GpFifo =
    /// Encode an 8-byte NVIDIA GPFIFO entry pointing to a pushbuffer slice
    /// (exact clc46f.h..clca6f.h GP_ENTRY format):
    ///   ENTRY0: FETCH [0:0], GET [31:2] = gpuVa[31:2]
    ///   ENTRY1: GET_HI [7:0], LEVEL [9:9] (0=MAIN, 1=SUBROUTINE), LENGTH [30:10], SYNC [31:31] (1=WAIT)
    /// `gpuVa` must be 4-byte aligned; `lengthDwords` <= 0x1FFFFF (2M dwords).
    let encodeEntry (gpuVa: uint64) (lengthDwords: uint32) (syncWait: bool) (subroutine: bool) : GpFifoEntry =
        let e0 = uint32 (gpuVa &&& 0xFFFFFFFCUL)
        let hi8 = uint32 ((gpuVa >>> 32) &&& 0xFFUL)
        let levelBit = if subroutine then (1u <<< 9) else 0u
        let lenBits = (lengthDwords &&& 0x1FFFFFu) <<< 10
        let syncBit = if syncWait then (1u <<< 31) else 0u
        { Entry0 = e0; Entry1 = hi8 ||| levelBit ||| lenBits ||| syncBit }

    let decodeGpuVa (e: GpFifoEntry) : uint64 =
        uint64 (e.Entry0 &&& 0xFFFFFFFCu) ||| (uint64 (e.Entry1 &&& 0xFFu) <<< 32)

    let decodeLengthDwords (e: GpFifoEntry) : uint32 =
        (e.Entry1 >>> 10) &&& 0x1FFFFFu

    let decodeSync (e: GpFifoEntry) : bool =
        ((e.Entry1 >>> 31) &&& 1u) <> 0u

    let decodeIsSubroutine (e: GpFifoEntry) : bool =
        ((e.Entry1 >>> 9) &&& 1u) <> 0u

// -----------------------------------------------------------------------------
// QMD (Queue Meta Data) v2.2 / v3.0 / v4.0 — 256-Byte Compute Dispatch Descriptor
// -----------------------------------------------------------------------------

[<Struct>]
type QmdConstBuf = {
    Valid: bool
    GpuVa: uint64
    SizeBytes: uint32
}

type QmdDesc = {
    Arch: SmArch
    ProgramGpuVa: uint64     // Full 49-bit GPU VA (v3/v4) or offset from ProgramRegion (v2.2)
    GridX: uint32
    GridY: uint32
    GridZ: uint32
    BlockX: uint32
    BlockY: uint32
    BlockZ: uint32
    SharedBytes: uint32
    RegisterCount: uint32
    BarrierCount: uint32
    ConstBufs: QmdConstBuf[] // up to 8 constant buffers c[0]..c[7]
    Release0Enable: bool
    Release0GpuVa: uint64
    Release0Payload: uint32
    GlobalCachingEnable: bool
}

module Qmd =
    let [<Literal>] SizeBytes = 256
    let [<Literal>] SizeDwords = 64

    /// Write an arbitrary bit range [loBit .. hiBit] (inclusive, <= 32 bits wide) into a 64-dword QMD.
    let setBits (words: uint32[]) (loBit: int) (hiBit: int) (value: uint32) : unit =
        let width = hiBit - loBit + 1
        let mask64 = if width >= 32 then 0xFFFFFFFFUL else ((1UL <<< width) - 1UL)
        let v = uint64 value &&& mask64
        let wIdx = loBit >>> 5
        let bitOff = loBit &&& 31
        if bitOff + width <= 32 then
            let m32 = uint32 (mask64 <<< bitOff)
            words.[wIdx] <- (words.[wIdx] &&& ~~~m32) ||| uint32 (v <<< bitOff)
        else
            let loBits = 32 - bitOff
            let loMask = uint32 (((1UL <<< loBits) - 1UL) <<< bitOff)
            let hiMask = uint32 ((1UL <<< (width - loBits)) - 1UL)
            words.[wIdx] <- (words.[wIdx] &&& ~~~loMask) ||| uint32 ((v <<< bitOff) &&& 0xFFFFFFFFUL)
            words.[wIdx + 1] <- (words.[wIdx + 1] &&& ~~~hiMask) ||| uint32 (v >>> loBits)

    /// Read an arbitrary bit range [loBit .. hiBit] (inclusive, <= 32 bits wide) from a 64-dword QMD.
    let getBits (words: uint32[]) (loBit: int) (hiBit: int) : uint32 =
        let width = hiBit - loBit + 1
        let mask64 = if width >= 32 then 0xFFFFFFFFUL else ((1UL <<< width) - 1UL)
        let wIdx = loBit >>> 5
        let bitOff = loBit &&& 31
        if bitOff + width <= 32 then
            uint32 ((uint64 words.[wIdx] >>> bitOff) &&& mask64)
        else
            let loBits = 32 - bitOff
            let loPart = uint64 words.[wIdx] >>> bitOff
            let hiPart = uint64 words.[wIdx + 1] <<< loBits
            uint32 ((loPart ||| hiPart) &&& mask64)

    /// Build a 256-byte (64-dword) hardware QMD descriptor for SM75 (v2.2), SM80/86/89 (v3.0), or SM120 (v4.0).
    let build (desc: QmdDesc) : uint32[] =
        let q = Array.zeroCreate<uint32> SizeDwords
        let info = SmTarget.info desc.Arch

        // Common QMD header fields (bits 128..255 across v2.2/v3.0/v4.0)
        // QMD_VERSION_MINOR = [191:188], QMD_VERSION_MAJOR = [195:192]
        setBits q 188 191 (uint32 info.QmdMinor)
        setBits q 192 195 (uint32 info.QmdMajor)
        // QMD_GROUP_ID = [133:128], SM_GLOBAL_CACHING_ENABLE = [134]
        setBits q 128 133 0u
        setBits q 134 134 (if desc.GlobalCachingEnable then 1u else 0u)
        // API_VISIBLE_CALL_LIMIT = [151:151] (1 = NO_CHECK)
        setBits q 151 151 1u
        // BARRIER_COUNT = [166:162]
        setBits q 162 166 (desc.BarrierCount &&& 0x1Fu)

        // CTA_RASTER_WIDTH = [415:384], HEIGHT = [431:416], DEPTH = [447:432]
        setBits q 384 415 desc.GridX
        setBits q 416 431 (desc.GridY &&& 0xFFFFu)
        setBits q 432 447 (desc.GridZ &&& 0xFFFFu)

        // CTA_THREAD_DIMENSION0/1/2 = [575:560], [591:576], [607:592]
        setBits q 560 575 (desc.BlockX &&& 0xFFFFu)
        setBits q 576 591 (desc.BlockY &&& 0xFFFFu)
        setBits q 592 607 (desc.BlockZ &&& 0xFFFFu)

        // SHARED_MEMORY_SIZE = [559:542] (18-bit byte count, aligned to 256)
        let shAligned = (desc.SharedBytes + 255u) &&& ~~~255u
        setBits q 542 559 shAligned

        // REGISTER_COUNT_V = [639:631] (9 bits, up to 255 GPRs)
        setBits q 631 639 (desc.RegisterCount &&& 0x1FFu)

        // Program address (version-specific!)
        if info.QmdMajor = 2 then
            // QMD v2.2 (Turing SM75): 32-bit PROGRAM_OFFSET at [287:256]
            setBits q 256 287 (uint32 (desc.ProgramGpuVa &&& 0xFFFFFFFFUL))
        elif info.QmdMajor = 3 then
            // QMD v3.0 (Ampere/Ada SM80/86/89): 64-bit PROGRAM_ADDRESS at [1407:1344]
            setBits q 1344 1375 (uint32 (desc.ProgramGpuVa &&& 0xFFFFFFFFUL))
            setBits q 1376 1392 (uint32 ((desc.ProgramGpuVa >>> 32) &&& 0x1FFFFUL))
        else
            // QMD v4.0 (Blackwell SM120): 64-bit PROGRAM_ADDRESS at [1407:1344] + BLACKWELL_EXT_EN bit [196]
            setBits q 196 196 1u
            setBits q 1344 1375 (uint32 (desc.ProgramGpuVa &&& 0xFFFFFFFFUL))
            setBits q 1376 1392 (uint32 ((desc.ProgramGpuVa >>> 32) &&& 0x1FFFFUL))

        // Constant Buffers c[0]..c[7]: valid bitmask at [615:608], descriptors at bits 768 + i*64
        let nCb = if desc.ConstBufs.Length < 8 then desc.ConstBufs.Length else 8
        let mutable i = 0
        while i < nCb do
            let cb = desc.ConstBufs.[i]
            if cb.Valid then
                setBits q (608 + i) (608 + i) 1u
                let baseBit = 768 + i * 64
                setBits q baseBit (baseBit + 31) (uint32 (cb.GpuVa &&& 0xFFFFFFFFUL))
                setBits q (baseBit + 32) (baseBit + 48) (uint32 ((cb.GpuVa >>> 32) &&& 0x1FFFFUL))
                // SIZE_SHIFTED4 (13 bits, size / 16)
                let sz4 = ((cb.SizeBytes + 15u) >>> 4) &&& 0x1FFFu
                setBits q (baseBit + 51) (baseBit + 63) sz4
            i <- i + 1

        // Release0 Semaphore: ENABLE=[152], ADDR_LOWER=[223:192]? No, [287:256] is used by v2.2 prog off,
        // so NVIDIA places RELEASE0 at [319:288]=LO, [327:320]=HI, [351:328]=STRUCT/TYPE, [383:352]=PAYLOAD
        if desc.Release0Enable then
            setBits q 152 152 1u
            setBits q 288 319 (uint32 (desc.Release0GpuVa &&& 0xFFFFFFFFUL))
            setBits q 320 336 (uint32 ((desc.Release0GpuVa >>> 32) &&& 0x1FFFFUL))
            setBits q 352 383 desc.Release0Payload

        q

    let readMajorVersion (q: uint32[]) : int = int (getBits q 192 195)
    let readMinorVersion (q: uint32[]) : int = int (getBits q 188 191)
    let readGridDims (q: uint32[]) : uint32 * uint32 * uint32 =
        getBits q 384 415, getBits q 416 431, getBits q 432 447
    let readBlockDims (q: uint32[]) : uint32 * uint32 * uint32 =
        getBits q 560 575, getBits q 576 591, getBits q 592 607
    let readSharedBytes (q: uint32[]) : uint32 = getBits q 542 559
    let readRegCount (q: uint32[]) : uint32 = getBits q 631 639
    let readBarrierCount (q: uint32[]) : uint32 = getBits q 162 166
    let readProgramVa (q: uint32[]) : uint64 =
        if readMajorVersion q = 2 then
            uint64 (getBits q 256 287)
        else
            uint64 (getBits q 1344 1375) ||| (uint64 (getBits q 1376 1392) <<< 32)
    let readConstBuf (q: uint32[]) (idx: int) : QmdConstBuf =
        if idx < 0 || idx >= 8 then { Valid = false; GpuVa = 0UL; SizeBytes = 0u }
        else
            let valid = getBits q (608 + idx) (608 + idx) <> 0u
            let baseBit = 768 + idx * 64
            let va = uint64 (getBits q baseBit (baseBit + 31)) ||| (uint64 (getBits q (baseBit + 32) (baseBit + 48)) <<< 32)
            let sz = getBits q (baseBit + 51) (baseBit + 63) <<< 4
            { Valid = valid; GpuVa = va; SizeBytes = sz }

// -----------------------------------------------------------------------------
// Pushbuffer Command Stream Writer (Zero-Copy Flat uint32[] Cursor)
// -----------------------------------------------------------------------------

type PushBuf = {
    Words: uint32[]
    mutable Pos: int
}

module PushBuf =
    let create (capDwords: int) : PushBuf =
        { Words = Array.zeroCreate<uint32> capDwords; Pos = 0 }

    let inline push (pb: PushBuf) (w: uint32) : unit =
        if pb.Pos < pb.Words.Length then
            pb.Words.[pb.Pos] <- w
            pb.Pos <- pb.Pos + 1

    let emitInc1 (pb: PushBuf) (subch: int) (m: uint32) (v0: uint32) =
        push pb (Header.inc subch m 1)
        push pb v0

    let emitInc2 (pb: PushBuf) (subch: int) (m: uint32) (v0: uint32) (v1: uint32) =
        push pb (Header.inc subch m 2)
        push pb v0
        push pb v1

    let emitInc4 (pb: PushBuf) (subch: int) (m: uint32) (v0: uint32) (v1: uint32) (v2: uint32) (v3: uint32) =
        push pb (Header.inc subch m 4)
        push pb v0; push pb v1; push pb v2; push pb v3

    let emitInc5 (pb: PushBuf) (subch: int) (m: uint32) (v0: uint32) (v1: uint32) (v2: uint32) (v3: uint32) (v4: uint32) =
        push pb (Header.inc subch m 5)
        push pb v0; push pb v1; push pb v2; push pb v3; push pb v4

    let emitImmd (pb: PushBuf) (subch: int) (m: uint32) (imm13: uint32) =
        push pb (Header.immd subch m imm13)

    /// Bind a hardware engine class to a subchannel.
    let emitSetObject (pb: PushBuf) (subch: int) (hwClass: uint32) =
        emitInc1 pb subch Method.SetObject hwClass

    /// Emit unified Turing..Blackwell HOST_SEMAPHORE (clc46f.h..clca6f.h: 0x5C..0x6C):
    ///   SEM_ADDR_LO, SEM_ADDR_HI, SEM_PAYLOAD_LO, SEM_PAYLOAD_HI, SEM_EXECUTE
    let emitHostSemaphore (pb: PushBuf) (gpuVa: uint64) (payload: uint32) (isRelease: bool) (wfi: bool) =
        let execWord =
            if isRelease then
                let wfiBit = if wfi then Method.SemReleaseWfiEn else 0u
                Method.SemOpRelease ||| Method.SemPayload32Bit ||| wfiBit
            else
                Method.SemOpAcqCircGeq ||| Method.SemPayload32Bit ||| Method.SemSwitchTsgEn
        emitInc5 pb 0 Method.SemAddrLo
            (uint32 (gpuVa &&& 0xFFFFFFFCUL))
            (uint32 (gpuVa >>> 32))
            payload
            0u
            execWord

    /// Emit Compute Class dispatch (SET_PROGRAM_REGION for SM75 + PCAS QMD schedule).
    let emitComputeDispatch (pb: PushBuf) (arch: SmArch) (programBaseVa: uint64) (qmdGpuVa: uint64) =
        let info = SmTarget.info arch
        emitSetObject pb Subch.Compute info.ComputeClass
        if info.QmdMajor = 2 then
            emitInc2 pb Subch.Compute Method.SetProgramRegionA
                (uint32 (programBaseVa >>> 32))
                (uint32 (programBaseVa &&& 0xFFFFFFFFUL))
        // SEND_PCAS_A takes QMD GPU VA >> 8 (256-byte aligned!)
        emitInc1 pb Subch.Compute Method.SendPcasA (uint32 (qmdGpuVa >>> 8))
        // SEND_SIGNALING_PCAS2_B: PCAS_ACTION_INVALIDATE_COPY_SCHEDULE = 9
        emitImmd pb Subch.Compute Method.SendSignalingPcas2B 9u

    /// Emit DMA Copy Class linear copy (VRAM <-> VRAM or Sysmem <-> VRAM).
    let emitDmaCopyLinear (pb: PushBuf) (arch: SmArch) (srcVa: uint64) (dstVa: uint64) (byteLen: uint32) =
        let info = SmTarget.info arch
        emitSetObject pb Subch.DmaCopy info.DmaCopyClass
        emitInc4 pb Subch.DmaCopy Method.DmaOffsetInUpper
            (uint32 (srcVa >>> 32))
            (uint32 (srcVa &&& 0xFFFFFFFFUL))
            (uint32 (dstVa >>> 32))
            (uint32 (dstVa &&& 0xFFFFFFFFUL))
        emitInc2 pb Subch.DmaCopy Method.DmaLineLengthIn byteLen 1u
        // LAUNCH_DMA: DATA_TRANSFER_TYPE_NON_PIPELINED=2, SRC_MEMORY_LAYOUT_PITCH=1<<7, DST_MEMORY_LAYOUT_PITCH=1<<8, FLUSH_ENABLE=1<<2
        let launchFlags = 2u ||| (1u <<< 2) ||| (1u <<< 7) ||| (1u <<< 8)
        emitInc1 pb Subch.DmaCopy Method.DmaLaunch launchFlags

    /// Emit 3D Class header setup (viewport, scissor, render target).
    let emit3dHeader (pb: PushBuf) (arch: SmArch) (rtGpuVa: uint64) (width: uint32) (height: uint32) (formatCode: uint32) =
        let info = SmTarget.info arch
        emitSetObject pb Subch.ThreeD info.ThreeDClass
        emitInc2 pb Subch.ThreeD Method.SetViewportClipH (width <<< 16) (height <<< 16)
        emitInc1 pb Subch.ThreeD Method.SetScissorEnable 1u
        emitInc2 pb Subch.ThreeD Method.SetScissorH (width <<< 16) (height <<< 16)
        emitInc4 pb Subch.ThreeD Method.SetRtColorAddrHi
            (uint32 (rtGpuVa >>> 32))
            (uint32 (rtGpuVa &&& 0xFFFFFFFFUL))
            width
            height
        emitInc1 pb Subch.ThreeD Method.SetRtColorFormat formatCode

    let toArray (pb: PushBuf) : uint32[] =
        let out = Array.zeroCreate<uint32> pb.Pos
        let mutable i = 0
        while i < pb.Pos do
            out.[i] <- pb.Words.[i]
            i <- i + 1
        out
