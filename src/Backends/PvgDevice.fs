module Rbt.Gpu.Pvg

// =============================================================================
// Freestanding Pure-F# ParavirtualizedGraphics (`PvgDevice : IGpuDevice`)
// Guest Backend + `PVGT` v1 Trace Recorder + Real `apple-gfx-mmio`/`pci`
// Hardware MMIO Transport
// =============================================================================
// Completes PVG as BOTH Frontend (`Gpu.PvgHost`) AND Backend (`Rbt.Gpu.Pvg`):
//   IGpuDevice -> PvgDevice
//     -> AirWriter.emitSingleMetallib (Gpu.Ir -> SimtOpt -> BC\xC0\xDE -> MTLB)
//     -> PVG1 v1.2 ring opcodes (OP_CREATE_IOSURFACE, OP_SUBMIT_SHADER_LIB,
//        OP_CREATE_PIPELINE, OP_SUBMIT_COMPUTE, OP_SUBMIT_RENDER_PASS + IDX1,
//        OP_HOST_UPLOAD_SURFACE, OP_HOST_COPY_SURFACE, OP_PRESENT_SURFACE,
//        OP_SIGNAL_FENCE)
//     -> PVGT v1 binary wire stream &/or real `apple-gfx-mmio` / `apple-gfx-pci`
//        MMIO registers!
//
// 100% pure F#, freestanding (#if RBT clean — zero C++, zero host libc/app
// undefs; compiles cleanly into Rbt.Gpu.rbo).

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.AirWriter
open Rbt.Gpu.Device

// =============================================================================
// 1. Real QEMU `apple-gfx-mmio` / `apple-gfx-pci` & `PVG1` v1.2 Wire Constants
// =============================================================================

module PvgWire =
    // Real QEMU `vmapple` (`hw/vmapple/vmapple.c`) `apple-gfx-mmio` hardware map
    [<Literal>]
    let VMAPPLE_APV_GFX_BASE   = 0x30200000UL
    [<Literal>]
    let VMAPPLE_APV_GFX_SIZE   = 0x00010000UL
    [<Literal>]
    let VMAPPLE_APV_GFX_SPI    = 0x11u          // GICv3 SPI 17 (INTID 49)
    [<Literal>]
    let VMAPPLE_APV_IOSFC_BASE = 0x30210000UL
    [<Literal>]
    let VMAPPLE_APV_IOSFC_SIZE = 0x00010000UL
    [<Literal>]
    let VMAPPLE_APV_IOSFC_SPI  = 0x10u          // GICv3 SPI 16 (INTID 48)

    // Real Apple `apple-gfx-pci` (`PGDeviceSpec.h` & `hw/display/apple-gfx-pci.m`)
    [<Literal>]
    let PG_PCI_VENDOR_ID       = 0x106Bus
    [<Literal>]
    let PG_PCI_DEVICE_ID       = 0xEEEEus
    [<Literal>]
    let PG_PCI_BAR_MMIO        = 0u
    [<Literal>]
    let PG_PCI_BAR_MMIO_SIZE   = 0x00004000UL   // 16 KiB default mmioLength
    [<Literal>]
    let PG_PCI_MMIO_REG_OFFSET = 0x00001000u    // First 0x1000 = MSI vectors
    [<Literal>]
    let PG_PCI_MAX_MSI_VECTORS = 1u

    // Verified live macOS 27.2.1 `ParavirtualizedGraphics.framework` (`_PGDevice`) MMIO offsets (32-bit LE)
    [<Literal>]
    let PG_REG_ENABLE_FIFO              = 0x1000u // W:  -[_PGDevice enableFifo]
    [<Literal>]
    let PG_REG_FIFO_LENGTH              = 0x1004u // W:  -[_PGDevice setFifoLength:]
    [<Literal>]
    let PG_REG_FIFO_WRITTEN             = 0x1008u // W:  -[_PGDevice setFifoWritten:]
    [<Literal>]
    let PG_REG_FIFO_START               = 0x1010u // W:  -[_PGDevice setFifoStart:]
    [<Literal>]
    let PG_REG_ROOT_PAGE                = 0x101Cu // RW: -[_PGDevice setRootPage:] (latches PFN)
    [<Literal>]
    let PG_REG_WAKE_FIFO                = 0x1020u // W:  -[_PGDevice wakeFifo:]
    [<Literal>]
    let PG_REG_RESUME_FIFO              = 0x1024u // W:  -[_PGDevice resumeFifo]
    [<Literal>]
    let PG_REG_RESUME_CHILD_FIFO        = 0x1028u // W:  -[_PGDevice resumeChildFifo:]
    [<Literal>]
    let PG_REG_READ_INT_FAULT           = 0x102Cu // R:  -[_PGDevice readInterruptFault]
    [<Literal>]
    let PG_REG_FIFO_BASE_PAGE           = 0x1030u // W:  -[_PGDevice setFifoBasePage:]
    [<Literal>]
    let PG_REG_BINARY_VERSION           = 0x1034u // RW: -[_PGDevice setBinaryVersion:] (1..6 -> 0x80000000|ver)
    [<Literal>]
    let PG_REG_FIFO_FAULT_OFFSET        = 0x103Cu // R:  -[_PGDevice fifoFaultOffset]
    [<Literal>]
    let PG_BINARY_VERSION_ACK_BIT       = 0x80000000u
    [<Literal>]
    let PG_BINARY_VERSION_MIN           = 1u
    [<Literal>]
    let PG_BINARY_VERSION_MAX           = 6u
    [<Literal>]
    let PG_REG_EFI_DISPLAY              = 0x1200u // RW: -[_PGDevice setEFIDisplay:]
    [<Literal>]
    let PG_REG_EFI_MODE_COUNT           = 0x1204u // R:  -[_PGDevice getEFIModeCount]
    [<Literal>]
    let PG_REG_EFI_MODE_SELECT          = 0x1208u // W:  -[_PGDevice setEFIModeSelect:]
    [<Literal>]
    let PG_REG_EFI_MODE_VALUE           = 0x120Cu // R:  -[_PGDevice getEFIModeValue]
    [<Literal>]
    let PG_REG_EFI_FB_START             = 0x1210u // RW: -[_PGDevice setEFIFramebufferStart:]
    [<Literal>]
    let PG_REG_EFI_FB_LENGTH            = 0x1214u // RW: -[_PGDevice setEFIFramebufferLength:]
    [<Literal>]
    let PG_REG_EFI_FB_DEPTH             = 0x1218u // RW: -[_PGDevice setEFIFramebufferDepth:]
    [<Literal>]
    let PG_REG_EFI_FB_MODE              = 0x121Cu // RW: -[_PGDevice setEFIFramebufferMode:]
    [<Literal>]
    let PG_REG_RING_DISPLAY_DOORBELL    = 0x1220u // W:  -[_PGDevice ringDisplayDoorbellAtPort:]
    [<Literal>]
    let PG_REG_EFI_STRIDE_ALIGN         = 0x1224u // R:  -[_PGDevice getEFIStrideAlignment]
    [<Literal>]
    let PG_REG_EFI_FB_STRIDE            = 0x1228u // RW: -[_PGDevice setEFIFramebufferStride:]
    [<Literal>]
    let PG_REG_GUEST_DISPLAY_PORT_COUNT = 0x122Cu // R:  -[_PGDevice guestDisplayPortCount] (reads 1 when 1 display attached)
    [<Literal>]
    let PG_REG_GUEST_DISPLAY_PORT_CONN  = 0x1234u // R:  -[_PGDevice guestDisplayPortConnectionTypes]

    // Verified live macOS 27.2.1 `PGIOSurfaceHostDevice` MMIO offsets (64-bit LE, unmapped = ~0ULL)
    [<Literal>]
    let PGIOSFC_REG_RING_BASE           = 0x1000u // RW: -[PGIOSurfaceHostDevice setRingBase:]
    [<Literal>]
    let PGIOSFC_REG_RING_SIZE           = 0x1008u // RW: -[PGIOSurfaceHostDevice setRingSize:]
    [<Literal>]
    let PGIOSFC_REG_DESC_BASE           = 0x1010u // RW: -[PGIOSurfaceHostDevice setDescriptorBase:]
    [<Literal>]
    let PGIOSFC_REG_RING_HEAD           = 0x1018u // RW: ring head / consumer slot
    [<Literal>]
    let PGIOSFC_REG_RING_TAIL           = 0x1020u // RW: ring tail / producer slot
    [<Literal>]
    let PGIOSFC_REG_STATUS_VER          = 0x1028u // R:  status / version (reads 1 on live Apple M1)
    [<Literal>]
    let PGIOSFC_REG_WAKE_DOORBELL       = 0x1030u // W:  setDescriptorEnable: + wakeDevice

    // `os/pvg_mmio.fs` + `PvgHost.fs` PVG1 v1.2 MMIO Register Bank
    [<Literal>]
    let PVG_MAGIC            = 0x50564731u      // "PVG1"
    [<Literal>]
    let PVG_VERSION          = 0x00010002u      // PGDevice v1.2
    [<Literal>]
    let OFF_MAGIC            = 0x0000u
    [<Literal>]
    let OFF_VERSION          = 0x0004u
    [<Literal>]
    let OFF_FEATURES         = 0x0008u
    [<Literal>]
    let OFF_STATUS           = 0x000Cu
    [<Literal>]
    let OFF_CTRL             = 0x0010u
    [<Literal>]
    let OFF_INT_STATUS       = 0x0014u
    [<Literal>]
    let OFF_INT_MASK         = 0x0018u
    [<Literal>]
    let OFF_CMD_RING_IPA_LO  = 0x0020u
    [<Literal>]
    let OFF_CMD_RING_IPA_HI  = 0x0024u
    [<Literal>]
    let OFF_CMD_RING_SIZE    = 0x0028u
    [<Literal>]
    let OFF_CMD_RING_HEAD    = 0x002Cu
    [<Literal>]
    let OFF_CMD_RING_TAIL    = 0x0030u
    [<Literal>]
    let OFF_COMP_RING_IPA_LO = 0x0038u
    [<Literal>]
    let OFF_COMP_RING_IPA_HI = 0x003Cu
    [<Literal>]
    let OFF_COMP_RING_SIZE   = 0x0040u
    [<Literal>]
    let OFF_COMP_RING_HEAD   = 0x0044u
    [<Literal>]
    let OFF_COMP_RING_TAIL   = 0x0048u
    [<Literal>]
    let OFF_DOORBELL         = 0x0050u
    [<Literal>]
    let OFF_LAST_FENCE_LO    = 0x0058u
    [<Literal>]
    let OFF_LAST_FENCE_HI    = 0x005Cu
    [<Literal>]
    let OFF_DISPLAY_WIDTH    = 0x0060u
    [<Literal>]
    let OFF_DISPLAY_HEIGHT   = 0x0064u
    [<Literal>]
    let OFF_DISPLAY_SCALE    = 0x0068u

    // Submission Ring Opcodes (exact match with os/pvg_mmio.fs & PvgHost.fs)
    [<Literal>]
    let OP_NOP                 = 0u
    [<Literal>]
    let OP_CREATE_CONTEXT      = 1u
    [<Literal>]
    let OP_DESTROY_CONTEXT     = 2u
    [<Literal>]
    let OP_CREATE_IOSURFACE    = 3u
    [<Literal>]
    let OP_CREATE_SURFACE      = 3u
    [<Literal>]
    let OP_DESTROY_IOSURFACE   = 4u
    [<Literal>]
    let OP_MAP_TASK_MEMORY     = 5u
    [<Literal>]
    let OP_UNMAP_TASK_MEMORY   = 6u
    [<Literal>]
    let OP_SUBMIT_SHADER_LIB   = 7u
    [<Literal>]
    let OP_UPLOAD_SHADER       = 7u
    [<Literal>]
    let OP_CREATE_PIPELINE     = 8u
    [<Literal>]
    let OP_SUBMIT_RENDER_PASS  = 9u
    [<Literal>]
    let OP_DRAW_TRIANGLE       = 9u
    [<Literal>]
    let OP_SUBMIT_COMPUTE      = 10u
    [<Literal>]
    let OP_DISPATCH_COMPUTE    = 10u
    [<Literal>]
    let OP_PRESENT_SURFACE     = 11u
    [<Literal>]
    let OP_SUBMIT_CMDBUF       = 11u
    [<Literal>]
    let OP_SIGNAL_FENCE        = 12u
    [<Literal>]
    let OP_HOST_UPLOAD_SURFACE = 0x100u
    [<Literal>]
    let OP_HOST_COPY_SURFACE   = 0x101u
    [<Literal>]
    let OP_HOST_READBACK_SURFACE = 0x102u

    // Extended payload magics
    [<Literal>]
    let PVG_EXT_PIPELINE_MAGIC = 0x50504C31u // "PPL1"
    [<Literal>]
    let PVG_EXT_VTX_MAGIC      = 0x31585456u // "VTX1"
    [<Literal>]
    let PVG_EXT_COMPUTE_MAGIC  = 0x434D5031u // "CMP1"
    [<Literal>]
    let PVG_EXT_RENDER_MAGIC   = 0x524E4431u // "RND1"
    [<Literal>]
    let PVG_EXT_INDEX_MAGIC    = 0x49445831u // "IDX1"

    // Completion status codes
    [<Literal>]
    let COMP_OK                = 0u
    [<Literal>]
    let COMP_ERR_INVALID_OP    = 1u
    [<Literal>]
    let COMP_ERR_DMA           = 2u
    [<Literal>]
    let COMP_ERR_INVALID_HANDLE = 3u
    [<Literal>]
    let COMP_ERR_FRONTEND      = 4u

    // Binding access & pipeline kinds
    [<Literal>]
    let PVG_BIND_UNIFORM         = 0u
    [<Literal>]
    let PVG_BIND_STORAGE_RO      = 1u
    [<Literal>]
    let PVG_BIND_STORAGE_RW      = 2u
    [<Literal>]
    let PVG_BIND_SAMPLED_TEXTURE = 3u
    [<Literal>]
    let PVG_BIND_SAMPLER         = 4u
    [<Literal>]
    let PVG_PIPE_AUTO          = 0u
    [<Literal>]
    let PVG_PIPE_COMPUTE       = 1u
    [<Literal>]
    let PVG_PIPE_GRAPHICS      = 2u

    // PVGT v1 binary trace format constants (exact match with os/pvg_mmio.fs & PvgHost.fs)
    [<Literal>]
    let TRACE_MAGIC            = 0x54475650u // "PVGT"
    [<Literal>]
    let TRACE_VERSION          = 1us
    [<Literal>]
    let TRACE_HEADER_SIZE      = 24
    [<Literal>]
    let TRACE_RECORD_HDR_SIZE  = 24

    [<Literal>]
    let REC_MMIO_READ          = 1us
    [<Literal>]
    let REC_MMIO_WRITE         = 2us
    [<Literal>]
    let REC_RING_SUBMIT        = 3us
    [<Literal>]
    let REC_RING_COMPLETE      = 4us
    [<Literal>]
    let REC_IOSURFACE_CREATE   = 5us
    [<Literal>]
    let REC_IOSURFACE_DESTROY  = 6us
    [<Literal>]
    let REC_TASKMEM_MAP        = 7us
    [<Literal>]
    let REC_TASKMEM_UNMAP      = 8us
    [<Literal>]
    let REC_SHADER_BLOB        = 9us
    [<Literal>]
    let REC_IRQ_ASSERT         = 10us
    [<Literal>]
    let REC_PRESENT            = 11us
    [<Literal>]
    let REC_FENCE              = 12us
    [<Literal>]
    let REC_DEVICE_RESET       = 13us

    // Metal pixel formats (matching PvgHost.fs)
    [<Literal>]
    let MTL_FMT_RGBA8_UNORM    = 70u
    [<Literal>]
    let MTL_FMT_BGRA8_UNORM    = 80u
    [<Literal>]
    let MTL_FMT_RGBA16_FLOAT   = 115u
    [<Literal>]
    let MTL_FMT_DEPTH32_FLOAT  = 252u

    // Shader binary format tags
    [<Literal>]
    let SHADER_FMT_METALLIB    = 1u
    [<Literal>]
    let SHADER_FMT_LLVM_BC     = 2u
    [<Literal>]
    let SHADER_FMT_LLVM_WRAP   = 3u

open PvgWire

// =============================================================================
// 2. PVGT v1 Wire Stream Writer (Zero Dependency on Frontends)
// =============================================================================

let private copyRange (src: byte[]) (srcOff: int) (dst: byte[]) (dstOff: int) (len: int) =
    let mutable i = 0
    while i < len do
        dst.[dstOff + i] <- src.[srcOff + i]
        i <- i + 1

/// Accumulates `PVGT` v1 binary records matching `os/pvg_mmio.fs` and `PvgHost.fs` byte-for-byte.
type PvgWireRecorder() =
    let body = ByteWriter()
    let mutable evCount = 0u
    let mutable nextTs = 1000UL

    let appendRec (kind: uint16) (payload: byte[]) =
        let ts = nextTs
        nextTs <- nextTs + 100UL
        let hdr = Array.zeroCreate<byte> TRACE_RECORD_HDR_SIZE
        writeU16LE hdr 0 kind
        writeU16LE hdr 2 0us
        writeU32LE hdr 4 (uint32 payload.Length)
        writeU64LE hdr 8 ts
        writeU64LE hdr 16 (0xFFFF800020000000UL + ts)
        body.Write hdr
        if payload.Length > 0 then body.Write payload
        evCount <- evCount + 1u

    member _.EventCount = evCount

    member _.ResetRecord() = appendRec REC_DEVICE_RESET [||]

    member _.MmioWrite(offset: uint32, size: uint32, value: uint64) =
        let p = Array.zeroCreate<byte> 16
        writeU32LE p 0 offset; writeU32LE p 4 size; writeU64LE p 8 value
        appendRec REC_MMIO_WRITE p

    member _.MmioRead(offset: uint32, size: uint32, value: uint64) =
        let p = Array.zeroCreate<byte> 16
        writeU32LE p 0 offset; writeU32LE p 4 size; writeU64LE p 8 value
        appendRec REC_MMIO_READ p

    member _.RingSubmit(seqId: uint32, opcode: uint32, arg0: uint32, arg1: uint32, payloadIpa: uint64, payload: byte[]) =
        let p = Array.zeroCreate<byte> (32 + payload.Length)
        writeU32LE p 0 seqId
        writeU32LE p 4 opcode
        writeU32LE p 8 arg0
        writeU32LE p 12 arg1
        writeU64LE p 16 payloadIpa
        writeU32LE p 24 0u
        writeU32LE p 28 (uint32 payload.Length)
        copyRange payload 0 p 32 payload.Length
        appendRec REC_RING_SUBMIT p

    member _.RingComplete(seqId: uint32, status: uint32, result: uint64) =
        let p = Array.zeroCreate<byte> 16
        writeU32LE p 0 seqId; writeU32LE p 4 status; writeU64LE p 8 result
        appendRec REC_RING_COMPLETE p

    member _.IoSurfaceCreate(sid: uint32, w: uint32, h: uint32, rowBytes: uint32, mtlFmt: uint32, ipa: uint64, backingBytes: uint64) =
        let p = Array.zeroCreate<byte> 36
        writeU32LE p 0 sid; writeU32LE p 4 w; writeU32LE p 8 h
        writeU32LE p 12 rowBytes; writeU32LE p 16 mtlFmt
        writeU64LE p 20 ipa; writeU64LE p 28 backingBytes
        appendRec REC_IOSURFACE_CREATE p

    member _.IoSurfaceDestroy(sid: uint32) =
        let p = Array.zeroCreate<byte> 4
        writeU32LE p 0 sid
        appendRec REC_IOSURFACE_DESTROY p

    member _.ShaderBlob(libId: uint32, shaderFmt: uint32, blob: byte[]) =
        let p = Array.zeroCreate<byte> (12 + blob.Length)
        writeU32LE p 0 libId; writeU32LE p 4 shaderFmt; writeU32LE p 8 (uint32 blob.Length)
        copyRange blob 0 p 12 blob.Length
        appendRec REC_SHADER_BLOB p

    member _.Present(sid: uint32, displayId: uint32, syncToken: uint64) =
        let p = Array.zeroCreate<byte> 16
        writeU32LE p 0 sid; writeU32LE p 4 displayId; writeU64LE p 8 syncToken
        appendRec REC_PRESENT p

    member _.Fence(fenceId: uint64) =
        let p = Array.zeroCreate<byte> 8
        writeU64LE p 0 fenceId
        appendRec REC_FENCE p

    /// Export a self-contained `PVGT` v1 binary trace blob.
    member _.ExportTraceBytes() : byte[] =
        let payloadArr = body.ToArray()
        let out = Array.zeroCreate<byte> (TRACE_HEADER_SIZE + payloadArr.Length)
        writeU32LE out 0 TRACE_MAGIC
        writeU16LE out 4 TRACE_VERSION
        writeU16LE out 6 (uint16 TRACE_HEADER_SIZE)
        writeU32LE out 8 0u
        writeU32LE out 12 evCount
        writeU64LE out 16 (uint64 payloadArr.Length)
        copyRange payloadArr 0 out TRACE_HEADER_SIZE payloadArr.Length
        out

// =============================================================================
// 3. Freestanding PVG Transport Abstraction (Trace, Wire Loopback, Real MMIO)
// =============================================================================

type PvgMmioMode =
    /// `os/pvg_mmio.fs` PVG1 v1.2 register + ring MMIO transport.
    | Pvg1RingMmio of baseAddr: uint64
    /// Real QEMU `apple-gfx-mmio` (`vmapple`: GFX @ 0x30200000 + IOSFC @ 0x30210000).
    | AppleGfxMmio of gfxBase: uint64 * iosfcBase: uint64
    /// Real QEMU `apple-gfx-pci` (PCI BAR0 + 0x1000 register aperture).
    | AppleGfxPci of bar0Base: uint64

/// Transport interface decoupling `PvgDevice` from offline trace recording,
/// live `PVGT` wire loopback into `PvgHost`, and bare-metal `apple-gfx` MMIO.
type IPvgTransport =
    abstract DeviceName : string
    abstract RecordDeviceReset : unit -> unit
    abstract RecordCreateIoSurface : sid: uint32 * w: uint32 * h: uint32 * rowBytes: uint32 * mtlFmt: uint32 * ipa: uint64 * backingBytes: uint64 -> unit
    abstract RecordDestroyIoSurface : sid: uint32 -> unit
    abstract RecordShaderBlob : libId: uint32 * shaderFmt: uint32 * blob: byte[] -> unit
    abstract SubmitRing : seqId: uint32 * opcode: uint32 * arg0: uint32 * arg1: uint32 * payload: byte[] -> uint32
    abstract RecordPresent : sid: uint32 * displayId: uint32 * syncToken: uint64 -> unit
    abstract SignalFenceAndDoorbell : fenceId: uint64 -> unit
    abstract WaitFence : fenceId: uint64 * timeoutNs: uint64 -> bool
    abstract ReadSurfaceBytes : sid: uint32 * offset: int * dst: byte[] -> bool
    abstract ExportTraceBytes : unit -> byte[]

/// Pure-F# offline `PVGT` v1 trace recording transport (with local shadow IOSurface memory).
type PvgTraceTransport(?label: string) =
    let name = defaultArg label "PVGT-Trace"
    let recd = PvgWireRecorder()
    let shadowSurfaces = Dictionary<uint32, byte[]>()
    let mutable lastFence = 0UL
    let mutable doorbells = 0

    member _.DoorbellCount = doorbells
    member _.EventCount = recd.EventCount

    interface IPvgTransport with
        member _.DeviceName = name
        member _.RecordDeviceReset() = recd.ResetRecord()
        member _.RecordCreateIoSurface(sid, w, h, rowBytes, mtlFmt, ipa, backingBytes) =
            let p = Array.zeroCreate<byte> 32
            writeU32LE p 0 w; writeU32LE p 4 h; writeU32LE p 8 rowBytes; writeU32LE p 12 mtlFmt
            writeU64LE p 16 ipa; writeU64LE p 24 backingBytes
            recd.RingSubmit(0u, OP_CREATE_IOSURFACE, sid, 0u, ipa, p)
            recd.IoSurfaceCreate(sid, w, h, rowBytes, mtlFmt, ipa, backingBytes)
            shadowSurfaces.[sid] <- Array.zeroCreate<byte> (max 16 (int backingBytes))
        member _.RecordDestroyIoSurface(sid) =
            recd.RingSubmit(0u, OP_DESTROY_IOSURFACE, sid, 0u, 0UL, [||])
            recd.IoSurfaceDestroy(sid)
            shadowSurfaces.Remove sid |> ignore
        member _.RecordShaderBlob(libId, shaderFmt, blob) =
            recd.RingSubmit(0u, OP_SUBMIT_SHADER_LIB, libId, 0u, 0UL, blob)
            recd.ShaderBlob(libId, shaderFmt, blob)
        member _.SubmitRing(seqId, opcode, arg0, arg1, payload) =
            recd.RingSubmit(seqId, opcode, arg0, arg1, 0x40000000UL + uint64 seqId * 0x1000UL, payload)
            if opcode = OP_HOST_UPLOAD_SURFACE then
                match shadowSurfaces.TryGetValue arg0 with
                | true, buf when int arg1 + payload.Length <= buf.Length ->
                    copyRange payload 0 buf (int arg1) payload.Length
                | _ -> ()
            elif opcode = OP_HOST_COPY_SURFACE && payload.Length >= 12 then
                match shadowSurfaces.TryGetValue arg0, shadowSurfaces.TryGetValue arg1 with
                | (true, s), (true, d) ->
                    let so = int (readU32LE payload 0)
                    let doff = int (readU32LE payload 4)
                    let len = int (readU32LE payload 8)
                    if so >= 0 && doff >= 0 && so + len <= s.Length && doff + len <= d.Length then
                        copyRange s so d doff len
                | _ -> ()
            recd.RingComplete(seqId, COMP_OK, 0UL)
            COMP_OK
        member _.RecordPresent(sid, dispId, syncTok) =
            let p = Array.zeroCreate<byte> 8
            writeU64LE p 0 syncTok
            recd.RingSubmit(0u, OP_PRESENT_SURFACE, sid, dispId, 0UL, p)
            recd.Present(sid, dispId, syncTok)
        member _.SignalFenceAndDoorbell(fenceId) =
            let p = Array.zeroCreate<byte> 8
            writeU64LE p 0 fenceId
            recd.RingSubmit(0u, OP_SIGNAL_FENCE, uint32 (fenceId &&& 0xFFFFFFFFUL), uint32 (fenceId >>> 32), 0UL, p)
            recd.Fence(fenceId)
            recd.MmioWrite(OFF_DOORBELL, 4u, fenceId)
            lastFence <- fenceId
            doorbells <- doorbells + 1
        member _.WaitFence(fenceId, _timeoutNs) = fenceId <= lastFence
        member _.ReadSurfaceBytes(sid, offset, dst) =
            match shadowSurfaces.TryGetValue sid with
            | true, buf when offset >= 0 && offset + dst.Length <= buf.Length ->
                copyRange buf offset dst 0 dst.Length
                true
            | _ -> false
        member _.ExportTraceBytes() = recd.ExportTraceBytes()

/// Live `PVGT` v1 wire loopback transport: encodes EVERY command into genuine `PVGT` v1
/// binary wire packets, flushes each batch over the `PVGT` wire callback into a host
/// replayer (e.g., `PvgHost` -> Intel Arrow Lake Vulkan), AND retains the complete
/// concatenated `PVGT` v1 trace for archival / offline replay!
type PvgWireLoopbackTransport
    (name: string,
     replayWireChunk: byte[] -> Result<unit, string>,
     readHostSurface: uint32 -> byte[] option) =
    let fullRecd = PvgWireRecorder()
    let mutable pendingRecd = PvgWireRecorder()
    let mutable completedFence = 0UL
    let mutable wireChunksFlushed = 0
    let mutable totalWireBytes = 0L

    let flushPending () =
        if pendingRecd.EventCount > 0u then
            let chunk = pendingRecd.ExportTraceBytes()
            pendingRecd <- PvgWireRecorder()
            wireChunksFlushed <- wireChunksFlushed + 1
            totalWireBytes <- totalWireBytes + int64 chunk.Length
            match replayWireChunk chunk with
            | Ok () -> ()
            | Error e -> invalidOp ("PVGT wire loopback replay failed: " + e)

    member _.WireChunksFlushed = wireChunksFlushed
    member _.TotalWireBytes = totalWireBytes

    interface IPvgTransport with
        member _.DeviceName = name
        member _.RecordDeviceReset() =
            fullRecd.ResetRecord()
            pendingRecd.ResetRecord()
        member _.RecordCreateIoSurface(sid, w, h, rowBytes, mtlFmt, ipa, backingBytes) =
            let p = Array.zeroCreate<byte> 32
            writeU32LE p 0 w; writeU32LE p 4 h; writeU32LE p 8 rowBytes; writeU32LE p 12 mtlFmt
            writeU64LE p 16 ipa; writeU64LE p 24 backingBytes
            fullRecd.RingSubmit(0u, OP_CREATE_IOSURFACE, sid, 0u, ipa, p)
            fullRecd.IoSurfaceCreate(sid, w, h, rowBytes, mtlFmt, ipa, backingBytes)
            pendingRecd.RingSubmit(0u, OP_CREATE_IOSURFACE, sid, 0u, ipa, p)
            pendingRecd.IoSurfaceCreate(sid, w, h, rowBytes, mtlFmt, ipa, backingBytes)
        member _.RecordDestroyIoSurface(sid) =
            fullRecd.RingSubmit(0u, OP_DESTROY_IOSURFACE, sid, 0u, 0UL, [||])
            fullRecd.IoSurfaceDestroy(sid)
            pendingRecd.RingSubmit(0u, OP_DESTROY_IOSURFACE, sid, 0u, 0UL, [||])
            pendingRecd.IoSurfaceDestroy(sid)
        member _.RecordShaderBlob(libId, shaderFmt, blob) =
            fullRecd.RingSubmit(0u, OP_SUBMIT_SHADER_LIB, libId, 0u, 0UL, blob)
            fullRecd.ShaderBlob(libId, shaderFmt, blob)
            pendingRecd.RingSubmit(0u, OP_SUBMIT_SHADER_LIB, libId, 0u, 0UL, blob)
            pendingRecd.ShaderBlob(libId, shaderFmt, blob)
        member _.SubmitRing(seqId, opcode, arg0, arg1, payload) =
            let ipa = 0x40000000UL + uint64 seqId * 0x1000UL
            fullRecd.RingSubmit(seqId, opcode, arg0, arg1, ipa, payload)
            fullRecd.RingComplete(seqId, COMP_OK, 0UL)
            pendingRecd.RingSubmit(seqId, opcode, arg0, arg1, ipa, payload)
            pendingRecd.RingComplete(seqId, COMP_OK, 0UL)
            COMP_OK
        member _.RecordPresent(sid, dispId, syncTok) =
            let p = Array.zeroCreate<byte> 8
            writeU64LE p 0 syncTok
            fullRecd.RingSubmit(0u, OP_PRESENT_SURFACE, sid, dispId, 0UL, p)
            fullRecd.Present(sid, dispId, syncTok)
            pendingRecd.RingSubmit(0u, OP_PRESENT_SURFACE, sid, dispId, 0UL, p)
            pendingRecd.Present(sid, dispId, syncTok)
        member _.SignalFenceAndDoorbell(fenceId) =
            let p = Array.zeroCreate<byte> 8
            writeU64LE p 0 fenceId
            fullRecd.RingSubmit(0u, OP_SIGNAL_FENCE, uint32 (fenceId &&& 0xFFFFFFFFUL), uint32 (fenceId >>> 32), 0UL, p)
            fullRecd.Fence(fenceId)
            fullRecd.MmioWrite(OFF_DOORBELL, 4u, fenceId)
            pendingRecd.RingSubmit(0u, OP_SIGNAL_FENCE, uint32 (fenceId &&& 0xFFFFFFFFUL), uint32 (fenceId >>> 32), 0UL, p)
            pendingRecd.Fence(fenceId)
            pendingRecd.MmioWrite(OFF_DOORBELL, 4u, fenceId)
            flushPending ()
            completedFence <- fenceId
        member _.WaitFence(fenceId, _timeoutNs) =
            flushPending ()
            fenceId <= completedFence
        member _.ReadSurfaceBytes(sid, offset, dst) =
            flushPending ()
            match readHostSurface sid with
            | Some bytes when offset >= 0 && offset + dst.Length <= bytes.Length ->
                copyRange bytes offset dst 0 dst.Length
                true
            | _ -> false
        member _.ExportTraceBytes() = fullRecd.ExportTraceBytes()

/// Real freestanding MMIO transport for bare-metal / guest `apple-gfx-mmio` (`0x30200000`
/// GFX + `0x30210000` IOSFC), `apple-gfx-pci` (BAR0 + `0x1000`), or `os/pvg_mmio.fs`
/// `PVG1` v1.2 MMIO devices — with zero ambient authority (injected MMIO read/write hooks).
type PvgRealMmioTransport
    (mode: PvgMmioMode,
     mmioRead32: uint64 -> uint32,
     mmioWrite32: uint64 -> uint32 -> unit,
     ?onRingSubmit: uint32 * uint32 * uint32 * uint32 * byte[] -> uint32,
     ?readSurface: uint32 -> byte[] option) =
    let recd = PvgWireRecorder()
    let ringHook = defaultArg onRingSubmit (fun _ -> COMP_OK)
    let surfHook = defaultArg readSurface (fun _ -> Option.None)
    let mutable lastFence = 0UL
    let mutable mmioReads = 0
    let mutable mmioWrites = 0

    let gfxBaseAddr =
        match mode with
        | Pvg1RingMmio b -> b
        | AppleGfxMmio (g, _) -> g
        | AppleGfxPci bar0 -> bar0 + uint64 PG_PCI_MMIO_REG_OFFSET

    let iosfcBaseAddr =
        match mode with
        | Pvg1RingMmio b -> b
        | AppleGfxMmio (_, io) -> io
        | AppleGfxPci bar0 -> bar0 + uint64 PG_PCI_MMIO_REG_OFFSET

    member _.Mode = mode
    member _.MmioReads = mmioReads
    member _.MmioWrites = mmioWrites

    member _.ReadGfxReg32(offset: uint32) : uint32 =
        let v = mmioRead32 (gfxBaseAddr + uint64 offset)
        mmioReads <- mmioReads + 1
        recd.MmioRead(offset, 4u, uint64 v)
        v

    member _.WriteGfxReg32(offset: uint32, value: uint32) : unit =
        mmioWrite32 (gfxBaseAddr + uint64 offset) value
        mmioWrites <- mmioWrites + 1
        recd.MmioWrite(offset, 4u, uint64 value)

    member _.ReadIosfcReg32(offset: uint32) : uint32 =
        let v = mmioRead32 (iosfcBaseAddr + uint64 offset)
        mmioReads <- mmioReads + 1
        recd.MmioRead(offset, 4u, uint64 v)
        v

    member _.WriteIosfcReg32(offset: uint32, value: uint32) : unit =
        mmioWrite32 (iosfcBaseAddr + uint64 offset) value
        mmioWrites <- mmioWrites + 1
        recd.MmioWrite(offset, 4u, uint64 value)

    /// Probe hardware identification / readiness registers according to `mode`.
    member this.ProbeHardware() : uint32 * uint32 =
        match mode with
        | Pvg1RingMmio _ ->
            let magic = this.ReadGfxReg32 OFF_MAGIC
            let ver = this.ReadGfxReg32 OFF_VERSION
            magic, ver
        | AppleGfxMmio _ ->
            let dispCount = this.ReadGfxReg32 PG_REG_GUEST_DISPLAY_PORT_COUNT
            let iosfcVer = this.ReadIosfcReg32 PGIOSFC_REG_STATUS_VER
            dispCount, iosfcVer
        | AppleGfxPci _ ->
            // PCI BAR0 already offset by +0x1000 in gfxBaseAddr, so 0x122C - 0x1000 = 0x022C
            let dispCount = this.ReadGfxReg32 (PG_REG_GUEST_DISPLAY_PORT_COUNT - PG_PCI_MMIO_REG_OFFSET)
            dispCount, 0u

    /// Execute the live-verified Apple `_PGDevice` MMIO handshake:
    ///   1. Negotiate `binaryVersion` via `PG_REG_BINARY_VERSION` (`0x1034`, ACK bit 31)
    ///   2. Configure `RootPage` (`0x101C`), `FifoBasePage` (`0x1030`), `FifoLength` (`0x1004`),
    ///      `FifoStart` (`0x1010`), and `EnableFifo` (`0x1000`)
    ///   3. Return `(negotiatedOk, ackedVersion, faultStatus)`.
    member this.HandshakeAppleGfx(binaryVersion: uint32, rootPfn: uint32, fifoBasePfn: uint32, fifoLengthBytes: uint32) : bool * uint32 * uint32 =
        let adj (reg: uint32) =
            match mode with
            | AppleGfxPci _ -> reg - PG_PCI_MMIO_REG_OFFSET
            | _ -> reg
        this.WriteGfxReg32(adj PG_REG_BINARY_VERSION, binaryVersion)
        let ack = this.ReadGfxReg32(adj PG_REG_BINARY_VERSION)
        let ok = (ack &&& PG_BINARY_VERSION_ACK_BIT) <> 0u && (ack &&& 0x7FFFFFFFu) = binaryVersion
        if ok then
            this.WriteGfxReg32(adj PG_REG_ROOT_PAGE, rootPfn)
            this.WriteGfxReg32(adj PG_REG_FIFO_BASE_PAGE, fifoBasePfn)
            this.WriteGfxReg32(adj PG_REG_FIFO_LENGTH, fifoLengthBytes)
            this.WriteGfxReg32(adj PG_REG_FIFO_START, 0u)
            this.WriteGfxReg32(adj PG_REG_ENABLE_FIFO, 1u)
        let fault = this.ReadGfxReg32(adj PG_REG_READ_INT_FAULT)
        ok, ack, fault

    interface IPvgTransport with
        member _.DeviceName =
            match mode with
            | Pvg1RingMmio _ -> "apple-gfx-mmio (PVG1)"
            | AppleGfxMmio _ -> "apple-gfx-mmio (vmapple)"
            | AppleGfxPci _ -> "apple-gfx-pci (106b:eeee)"
        member this.RecordDeviceReset() =
            recd.ResetRecord()
            match mode with
            | Pvg1RingMmio _ -> this.WriteGfxReg32(OFF_CTRL, 1u)
            | _ -> ()
        member _.RecordCreateIoSurface(sid, w, h, rowBytes, mtlFmt, ipa, backingBytes) =
            recd.IoSurfaceCreate(sid, w, h, rowBytes, mtlFmt, ipa, backingBytes)
        member _.RecordDestroyIoSurface(sid) =
            recd.IoSurfaceDestroy(sid)
        member _.RecordShaderBlob(libId, shaderFmt, blob) =
            recd.ShaderBlob(libId, shaderFmt, blob)
        member _.SubmitRing(seqId, opcode, arg0, arg1, payload) =
            recd.RingSubmit(seqId, opcode, arg0, arg1, 0x40000000UL + uint64 seqId * 0x1000UL, payload)
            let st = ringHook (seqId, opcode, arg0, arg1, payload)
            recd.RingComplete(seqId, st, 0UL)
            st
        member this.RecordPresent(sid, dispId, syncTok) =
            recd.Present(sid, dispId, syncTok)
            match mode with
            | AppleGfxMmio _ -> this.WriteGfxReg32(PG_REG_RING_DISPLAY_DOORBELL, dispId)
            | AppleGfxPci _ -> this.WriteGfxReg32(PG_REG_RING_DISPLAY_DOORBELL - PG_PCI_MMIO_REG_OFFSET, dispId)
            | _ -> ()
        member this.SignalFenceAndDoorbell(fenceId) =
            recd.Fence(fenceId)
            match mode with
            | Pvg1RingMmio _ -> this.WriteGfxReg32(OFF_DOORBELL, uint32 fenceId)
            | AppleGfxMmio _ ->
                this.WriteGfxReg32(PG_REG_FIFO_WRITTEN, uint32 fenceId)
                this.WriteGfxReg32(PG_REG_WAKE_FIFO, 0u)
                this.WriteIosfcReg32(PGIOSFC_REG_WAKE_DOORBELL, uint32 fenceId)
            | AppleGfxPci _ ->
                this.WriteGfxReg32(PG_REG_FIFO_WRITTEN - PG_PCI_MMIO_REG_OFFSET, uint32 fenceId)
                this.WriteGfxReg32(PG_REG_WAKE_FIFO - PG_PCI_MMIO_REG_OFFSET, 0u)
            lastFence <- fenceId
        member _.WaitFence(fenceId, _timeoutNs) = fenceId <= lastFence
        member _.ReadSurfaceBytes(sid, offset, dst) =
            match surfHook sid with
            | Some bytes when offset >= 0 && offset + dst.Length <= bytes.Length ->
                copyRange bytes offset dst 0 dst.Length
                true
            | _ -> false
        member _.ExportTraceBytes() = recd.ExportTraceBytes()

// =============================================================================
// 4. Pure-F# `PvgDevice : IGpuDevice` Backend Implementation
// =============================================================================

let private encodeMtlPixelFormat (fmt: TextureFormat) : uint32 * uint32 =
    match fmt with
    | TextureFormat.BGRA8Unorm | TextureFormat.BGRA8UnormSrgb -> MTL_FMT_BGRA8_UNORM, 4u
    | TextureFormat.RGBA8Unorm | TextureFormat.RGBA8UnormSrgb -> MTL_FMT_RGBA8_UNORM, 4u
    | TextureFormat.RGBA16Float -> MTL_FMT_RGBA16_FLOAT, 8u
    | TextureFormat.Depth32Float | TextureFormat.Depth24Plus | TextureFormat.Depth24PlusStencil8 | TextureFormat.Depth16Unorm -> MTL_FMT_DEPTH32_FLOAT, 4u
    | TextureFormat.RGBA32Float -> MTL_FMT_RGBA8_UNORM, 16u
    | TextureFormat.RG8Unorm -> MTL_FMT_RGBA8_UNORM, 2u
    | TextureFormat.R8Unorm -> MTL_FMT_RGBA8_UNORM, 1u

type private PvgBufferObj =
    { SurfaceId: uint32
      Size: uint64 }

type private PvgTextureObj =
    { SurfaceId: uint32
      Desc: TextureDescriptor
      RowStride: uint32 }

type private PvgViewObj =
    { TexId: uint64
      SurfaceId: uint32 }

type private PvgShaderObj =
    { LibId: uint32
      Stage: Stage
      MetallibBytes: byte[] }

type private PvgBglObj =
    { Entries: BindGroupLayoutEntry[] }

type private PvgBgObj =
    { Bindings: (uint32 * uint32 * uint32)[] } // (binding, surfaceId, accessKind)

type private PvgPipeObj =
    { PipelineId: uint32
      IsCompute: bool }

type private PvgCmdOp =
    | OpCompute of pipeId: uint32 * gx: uint32 * gy: uint32 * gz: uint32 * bindings: (uint32 * uint32 * uint32)[]
    | OpRenderDraw of targetSurfId: uint32 * pipeId: uint32 * vertexCount: uint32 * instCount: uint32 * vbSurfId: uint32 * clear: Color4 * bindings: (uint32 * uint32 * uint32)[]
    | OpRenderDrawIndexed of targetSurfId: uint32 * pipeId: uint32 * indexCount: uint32 * instCount: uint32 * firstIndex: uint32 * vbSurfId: uint32 * ibSurfId: uint32 * ibFmt: IndexFormat * ibOff: uint32 * clear: Color4 * bindings: (uint32 * uint32 * uint32)[]
    | OpCopySurface of srcSurfId: uint32 * dstSurfId: uint32 * srcOff: uint32 * dstOff: uint32 * byteLen: uint32

type PvgDeviceStats =
    { mutable SurfacesCreated: int
      mutable SurfacesDestroyed: int
      mutable ShadersEmitted: int
      mutable TotalMetallibBytes: int
      mutable PipelinesCreated: int
      mutable ComputeDispatches: int
      mutable RenderDraws: int
      mutable IndexedDraws: int
      mutable SurfaceCopies: int
      mutable Submits: int
      mutable LastFence: uint64 }

type private PvgRenderPass
    (ops: ResizeArray<PvgCmdOp>,
     pipes: Dictionary<uint64, PvgPipeObj>,
     bgs: Dictionary<uint64, PvgBgObj>,
     buffers: Dictionary<uint64, PvgBufferObj>,
     targetSurfId: uint32,
     clearCol: Color4) =
    let mutable curPipeId = 0u
    let mutable curVbSurfId = 0u
    let mutable curIbSurfId = 0u
    let mutable curIbFmt = IndexFormat.Uint32
    let mutable curIbOff = 0u
    let mutable curBindings : (uint32 * uint32 * uint32)[] = [||]

    interface IGpuRenderPass with
        member _.SetPipeline(p) =
            match pipes.TryGetValue p.Id with true, pe -> curPipeId <- pe.PipelineId | _ -> ()
        member _.SetBindGroup(_slot, bg) =
            match bgs.TryGetValue bg.Id with true, b -> curBindings <- b.Bindings | _ -> ()
        member _.SetVertexBuffer(_slot, buf, _off) =
            match buffers.TryGetValue buf.Id with true, b -> curVbSurfId <- b.SurfaceId | _ -> ()
        member _.SetIndexBuffer(buf, fmt, off) =
            match buffers.TryGetValue buf.Id with
            | true, b -> curIbSurfId <- b.SurfaceId; curIbFmt <- fmt; curIbOff <- uint32 off
            | _ -> ()
        member _.SetViewport(_, _, _, _, _, _) = ()
        member _.SetScissorRect(_, _, _, _) = ()
        member _.SetBlendConstant(_) = ()
        member _.SetStencilReference(_) = ()
#if RBT
        member _.SetStencilReferences(_, _) = ()
#endif
        member _.Draw(vc, ic, _fv, _fi) =
            ops.Add(OpRenderDraw(targetSurfId, curPipeId, vc, max 1u ic, curVbSurfId, clearCol, curBindings))
        member _.DrawIndexed(idxCnt, instCnt, firstIdx, _baseVtx, _firstInst) =
            ops.Add(OpRenderDrawIndexed(targetSurfId, curPipeId, idxCnt, max 1u instCnt, firstIdx, curVbSurfId, curIbSurfId, curIbFmt, curIbOff, clearCol, curBindings))
        member _.End() = ()

type private PvgComputePass
    (ops: ResizeArray<PvgCmdOp>,
     pipes: Dictionary<uint64, PvgPipeObj>,
     bgs: Dictionary<uint64, PvgBgObj>) =
    let mutable curPipeId = 0u
    let mutable curBindings : (uint32 * uint32 * uint32)[] = [||]

    interface IGpuComputePass with
        member _.SetPipeline(p) =
            match pipes.TryGetValue p.Id with true, pe -> curPipeId <- pe.PipelineId | _ -> ()
        member _.SetBindGroup(_slot, bg) =
            match bgs.TryGetValue bg.Id with true, b -> curBindings <- b.Bindings | _ -> ()
        member _.DispatchWorkgroups(gx, gy, gz) =
            ops.Add(OpCompute(curPipeId, gx, gy, gz, curBindings))
        member _.End() = ()

type private PvgCommandEncoder
    (allocHandle: unit -> uint64,
     buffers: Dictionary<uint64, PvgBufferObj>,
     textures: Dictionary<uint64, PvgTextureObj>,
     views: Dictionary<uint64, PvgViewObj>,
     bgs: Dictionary<uint64, PvgBgObj>,
     pipes: Dictionary<uint64, PvgPipeObj>,
     cmdBufs: Dictionary<uint64, PvgCmdOp[]>) =
    let ops = ResizeArray<PvgCmdOp>()

    interface IGpuCommandEncoder with
        member _.BeginRenderPass(desc) =
            let targetSurfId, clearCol =
                if desc.ColorAttachments.Length > 0 then
                    let ca = desc.ColorAttachments.[0]
                    let sid = match views.TryGetValue ca.View.Id with true, v -> v.SurfaceId | _ -> 0u
                    let col =
                        if ca.LoadOp = LoadOp.Load then { R = 0.0f; G = 0.0f; B = 0.0f; A = -1.0f }
                        else ca.ClearValue
                    sid, col
                else 0u, { R = 0.0f; G = 0.0f; B = 0.0f; A = 1.0f }
            PvgRenderPass(ops, pipes, bgs, buffers, targetSurfId, clearCol) :> IGpuRenderPass

        member _.BeginComputePass(_label) =
            PvgComputePass(ops, pipes, bgs) :> IGpuComputePass

        member _.PrepareSampledTexture(_) = ()
        member _.CopyBufferToBuffer(src, sOff, dst, dOff, size) =
            match buffers.TryGetValue src.Id, buffers.TryGetValue dst.Id with
            | (true, s), (true, d) -> ops.Add(OpCopySurface(s.SurfaceId, d.SurfaceId, uint32 sOff, uint32 dOff, uint32 size))
            | _ -> ()
        member _.CopyBufferToTexture(src, sOff, stride, dst, _x, _y, _w, h) =
            match buffers.TryGetValue src.Id, textures.TryGetValue dst.Id with
            | (true, s), (true, d) -> ops.Add(OpCopySurface(s.SurfaceId, d.SurfaceId, uint32 sOff, 0u, stride * h))
            | _ -> ()
        member _.CopyTextureToBuffer(src, _x, _y, _w, h, dst, dOff, stride) =
            match textures.TryGetValue src.Id, buffers.TryGetValue dst.Id with
            | (true, s), (true, d) -> ops.Add(OpCopySurface(s.SurfaceId, d.SurfaceId, 0u, uint32 dOff, stride * h))
            | _ -> ()
        member _.CopyTextureToTexture(src, dst, _w, h) =
            match textures.TryGetValue src.Id, textures.TryGetValue dst.Id with
            | (true, s), (true, d) -> ops.Add(OpCopySurface(s.SurfaceId, d.SurfaceId, 0u, 0u, s.RowStride * h))
            | _ -> ()
        member _.Finish() =
            let h = allocHandle ()
            cmdBufs.[h] <- ops.ToArray()
            { Id = h }

/// Freestanding pure-F# `IGpuDevice` backend implementing the guest side of
/// Apple ParavirtualizedGraphics (`PvgDevice` -> `AirWriter` `MTLB` -> `PVGT` v1 /
/// `apple-gfx-mmio` / `apple-gfx-pci`).
type PvgDevice(transport: IPvgTransport, ?contextId: uint32) =
    let ctxId = defaultArg contextId 1u
    let mutable nextHandle = 1UL
    let mutable nextSurfId = 1u
    let mutable nextLibId = 100u
    let mutable nextPipeId = 200u
    let mutable nextSeq = 1u
    let mutable nextIpa = 0x80000000UL
    let mutable nextFence = 1UL

    let allocHandle () =
        let h = nextHandle
        nextHandle <- nextHandle + 1UL
        h

    let allocSeq () =
        let s = nextSeq
        nextSeq <- nextSeq + 1u
        s

    let allocIpa (bytes: uint64) =
        let a = nextIpa
        let aligned = (max 4096UL bytes + 4095UL) &&& ~~~4095UL
        nextIpa <- nextIpa + aligned
        a

    let buffers = Dictionary<uint64, PvgBufferObj>()
    let textures = Dictionary<uint64, PvgTextureObj>()
    let views = Dictionary<uint64, PvgViewObj>()
    let shaders = Dictionary<uint64, PvgShaderObj>()
    let bgls = Dictionary<uint64, PvgBglObj>()
    let bgs = Dictionary<uint64, PvgBgObj>()
    let pipes = Dictionary<uint64, PvgPipeObj>()
    let cmdBufs = Dictionary<uint64, PvgCmdOp[]>()

    let stats : PvgDeviceStats =
        { SurfacesCreated = 0
          SurfacesDestroyed = 0
          ShadersEmitted = 0
          TotalMetallibBytes = 0
          PipelinesCreated = 0
          ComputeDispatches = 0
          RenderDraws = 0
          IndexedDraws = 0
          SurfaceCopies = 0
          Submits = 0
          LastFence = 0UL }

    do
        transport.RecordDeviceReset()
        transport.SubmitRing(allocSeq (), OP_CREATE_CONTEXT, ctxId, 0u, [||]) |> ignore

    let encodeMtlVertexFormat (fmt: VertexFormat) : uint32 =
        match fmt with
        | VertexFormat.Float32 -> 28u
        | VertexFormat.Float32x2 -> 29u
        | VertexFormat.Float32x3 -> 30u
        | VertexFormat.Float32x4 -> 31u
        | VertexFormat.Int32 -> 32u
        | VertexFormat.Int32x2 -> 33u
        | VertexFormat.Int32x3 -> 34u
        | VertexFormat.Int32x4 -> 35u
        | VertexFormat.Uint32 -> 36u
        | VertexFormat.Uint32x2 -> 37u
        | VertexFormat.Uint32x3 -> 38u
        | VertexFormat.Uint32x4 -> 39u
        | VertexFormat.Unorm8x4 -> 45u

    let encodePipelinePayload
        (libA: uint32) (libB: uint32) (pipeKind: uint32)
        (localSize: (uint32 * uint32 * uint32) option)
        (vtxExt: (uint32 * uint32 * (uint32 * uint32 * uint32)[]) option) : byte[] =
        let lx, ly, lz = match localSize with Some (x, y, z) -> x, y, z | Option.None -> 0u, 0u, 0u
        let extraBytes =
            match vtxExt with
            | Some (_, _, attrs) -> 16 + attrs.Length * 12
            | Option.None -> 0
        let p = Array.zeroCreate<byte> (28 + extraBytes)
        writeU32LE p 0 libA
        writeU32LE p 4 libB
        writeU32LE p 8 PVG_EXT_PIPELINE_MAGIC
        writeU32LE p 12 pipeKind
        writeU32LE p 16 lx
        writeU32LE p 20 ly
        writeU32LE p 24 lz
        match vtxExt with
        | Some (colorMtlFmt, stride, attrs) ->
            writeU32LE p 28 PVG_EXT_VTX_MAGIC
            writeU32LE p 32 colorMtlFmt
            writeU32LE p 36 stride
            writeU32LE p 40 (uint32 attrs.Length)
            for i = 0 to attrs.Length - 1 do
                let loc, vfmt, aoff = attrs.[i]
                let o = 44 + i * 12
                writeU32LE p o loc
                writeU32LE p (o + 4) vfmt
                writeU32LE p (o + 8) aoff
        | Option.None -> ()
        p

    let encodeComputePayload (gx: uint32) (gy: uint32) (gz: uint32) (bindings: (uint32 * uint32 * uint32)[]) : byte[] =
        let p = Array.zeroCreate<byte> (20 + bindings.Length * 12)
        writeU32LE p 0 gx
        writeU32LE p 4 gy
        writeU32LE p 8 gz
        writeU32LE p 12 PVG_EXT_COMPUTE_MAGIC
        writeU32LE p 16 (uint32 bindings.Length)
        for i = 0 to bindings.Length - 1 do
            let b, sid, kind = bindings.[i]
            let o = 20 + i * 12
            writeU32LE p o b
            writeU32LE p (o + 4) sid
            writeU32LE p (o + 8) kind
        p

    let encodeRenderPayload
        (pipeId: uint32) (count: uint32) (instCount: uint32) (vbSurfId: uint32) (clear: Color4)
        (bindings: (uint32 * uint32 * uint32)[])
        (indexedOpt: (uint32 * IndexFormat * uint32 * uint32) option) : byte[] =
        let baseLen = 40 + bindings.Length * 12
        let extra = match indexedOpt with Some _ -> 20 | Option.None -> 0
        let p = Array.zeroCreate<byte> (baseLen + extra)
        writeU32LE p 0 pipeId
        writeU32LE p 4 count
        writeU32LE p 8 instCount
        writeU32LE p 12 PVG_EXT_RENDER_MAGIC
        writeU32LE p 16 vbSurfId
        writeF32LE p 20 clear.R
        writeF32LE p 24 clear.G
        writeF32LE p 28 clear.B
        writeF32LE p 32 clear.A
        writeU32LE p 36 (uint32 bindings.Length)
        for i = 0 to bindings.Length - 1 do
            let b, sid, kind = bindings.[i]
            let o = 40 + i * 12
            writeU32LE p o b
            writeU32LE p (o + 4) sid
            writeU32LE p (o + 8) kind
        match indexedOpt with
        | Some (ibSurfId, ibFmt, ibOff, firstIdx) ->
            writeU32LE p baseLen PVG_EXT_INDEX_MAGIC
            writeU32LE p (baseLen + 4) ibSurfId
            writeU32LE p (baseLen + 8) (match ibFmt with IndexFormat.Uint16 -> 0u | IndexFormat.Uint32 -> 1u)
            writeU32LE p (baseLen + 12) ibOff
            writeU32LE p (baseLen + 16) firstIdx
        | Option.None -> ()
        p

    let encodeCopyPayload (srcOff: uint32) (dstOff: uint32) (byteLen: uint32) : byte[] =
        let p = Array.zeroCreate<byte> 12
        writeU32LE p 0 srcOff
        writeU32LE p 4 dstOff
        writeU32LE p 8 byteLen
        p

    member _.Transport = transport
    member _.Stats = stats
    member _.ExportTraceBytes() : byte[] = transport.ExportTraceBytes()

    member _.PresentSurface(tex: GpuTexture, ?displayId: uint32, ?syncToken: uint64) =
        match textures.TryGetValue tex.Id with
        | true, t ->
            transport.RecordPresent(t.SurfaceId, defaultArg displayId 0u, defaultArg syncToken nextFence)
        | _ -> ()

    interface IGpuDevice with
        member _.DeviceName = "PVG (" + transport.DeviceName + ")"

        member _.CreateBuffer(desc) =
            let h = allocHandle ()
            let sid = nextSurfId in nextSurfId <- nextSurfId + 1u
            let sz = max 16UL desc.Size
            let w = max 1u (uint32 ((sz + 3UL) / 4UL))
            let ipa = allocIpa sz
            transport.RecordCreateIoSurface(sid, w, 1u, uint32 sz, MTL_FMT_RGBA8_UNORM, ipa, sz)
            buffers.[h] <- { SurfaceId = sid; Size = sz }
            stats.SurfacesCreated <- stats.SurfacesCreated + 1
            { Id = h }

        member _.DestroyBuffer(buf) =
            match buffers.TryGetValue buf.Id with
            | true, b ->
                buffers.Remove buf.Id |> ignore
                transport.RecordDestroyIoSurface(b.SurfaceId)
                stats.SurfacesDestroyed <- stats.SurfacesDestroyed + 1
            | _ -> ()

        member _.WriteBuffer(buf, offset, data) =
            match buffers.TryGetValue buf.Id with
            | true, b when data.Length > 0 ->
                transport.SubmitRing(allocSeq (), OP_HOST_UPLOAD_SURFACE, b.SurfaceId, uint32 offset, data) |> ignore
            | _ -> ()

        member _.ReadBuffer(buf, offset, dst) =
            match buffers.TryGetValue buf.Id with
            | true, b when dst.Length > 0 ->
                if stats.LastFence > 0UL then
                    transport.WaitFence(stats.LastFence, 5_000_000_000UL) |> ignore
                transport.ReadSurfaceBytes(b.SurfaceId, int offset, dst) |> ignore
            | _ -> ()

#if !RBT
        member this.ReadBufferSpan(buf, offset, dst) =
            let tmp = Array.zeroCreate<byte> dst.Length
            (this :> IGpuDevice).ReadBuffer(buf, offset, tmp)
            ReadOnlySpan<byte>(tmp).CopyTo(dst)
#endif

        member _.CreateTexture(desc) =
            let h = allocHandle ()
            let sid = nextSurfId in nextSurfId <- nextSurfId + 1u
            let mtlFmt, bpp = encodeMtlPixelFormat desc.Format
            let w = max 1u desc.Width
            let hPx = max 1u desc.Height
            let rowBytes = w * bpp
            let totalBytes = uint64 rowBytes * uint64 hPx * uint64 (max 1u desc.DepthOrArrayLayers)
            let ipa = allocIpa totalBytes
            transport.RecordCreateIoSurface(sid, w, hPx, rowBytes, mtlFmt, ipa, totalBytes)
            textures.[h] <- { SurfaceId = sid; Desc = desc; RowStride = rowBytes }
            stats.SurfacesCreated <- stats.SurfacesCreated + 1
            { Id = h }

        member _.DestroyTexture(tex) =
            match textures.TryGetValue tex.Id with
            | true, t ->
                textures.Remove tex.Id |> ignore
                transport.RecordDestroyIoSurface(t.SurfaceId)
                stats.SurfacesDestroyed <- stats.SurfacesDestroyed + 1
            | _ -> ()

        member _.WriteTexture(tex, data, _rowStride, _w, _h) =
            match textures.TryGetValue tex.Id with
            | true, t when data.Length > 0 ->
                transport.SubmitRing(allocSeq (), OP_HOST_UPLOAD_SURFACE, t.SurfaceId, 0u, data) |> ignore
            | _ -> ()

        member _.CreateTextureView(tex, _desc) =
            let h = allocHandle ()
            match textures.TryGetValue tex.Id with
            | true, t -> views.[h] <- { TexId = tex.Id; SurfaceId = t.SurfaceId }
            | _ -> ()
            { Id = h }

        member _.DestroyTextureView(view) =
            views.Remove view.Id |> ignore

        member _.CreateSampler(_desc) =
            { Id = allocHandle () }

        member _.DestroySampler(_s) = ()

        member _.CreateShaderModule(desc) =
            let kRes =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bs -> Gpu.IrBinary.decode bs
            match kRes with
            | Error e -> Error e
            | Ok k ->
                match emitSingleMetallib k with
                | Error e -> Error ("PvgDevice AirWriter failed: " + e)
                | Ok mtlbBytes ->
                    let h = allocHandle ()
                    let libId = nextLibId in nextLibId <- nextLibId + 1u
                    transport.RecordShaderBlob(libId, SHADER_FMT_METALLIB, mtlbBytes)
                    shaders.[h] <- { LibId = libId; Stage = k.Stage; MetallibBytes = mtlbBytes }
                    stats.ShadersEmitted <- stats.ShadersEmitted + 1
                    stats.TotalMetallibBytes <- stats.TotalMetallibBytes + mtlbBytes.Length
                    Ok { Id = h }

        member _.DestroyShaderModule(sm) =
            shaders.Remove sm.Id |> ignore

        member _.CreateBindGroupLayout(desc) =
            let h = allocHandle ()
            bgls.[h] <- { Entries = desc.Entries }
            { Id = h }

        member _.DestroyBindGroupLayout(bgl) =
            bgls.Remove bgl.Id |> ignore

        member _.CreateBindGroup(desc) =
            let h = allocHandle ()
            let layoutEntries =
                match bgls.TryGetValue desc.Layout.Id with
                | true, l -> l.Entries
                | _ -> [||]
            let accessOf (binding: uint32) =
                let mutable kind = PVG_BIND_STORAGE_RW
                for i = 0 to layoutEntries.Length - 1 do
                    if layoutEntries.[i].Binding = binding then
                        kind <-
                            match layoutEntries.[i].Type with
                            | BindingType.UniformBuffer -> PVG_BIND_UNIFORM
                            | BindingType.StorageBuffer true -> PVG_BIND_STORAGE_RO
                            | BindingType.StorageBuffer false -> PVG_BIND_STORAGE_RW
                            | _ -> PVG_BIND_STORAGE_RO
                kind
            let ra = ResizeArray<uint32 * uint32 * uint32>()
            for i = 0 to desc.Entries.Length - 1 do
                let e = desc.Entries.[i]
                match e.Resource with
                | BufferBinding(gb, _, _) ->
                    match buffers.TryGetValue gb.Id with
                    | true, b -> ra.Add(e.Binding, b.SurfaceId, accessOf e.Binding)
                    | _ -> ()
                | TextureViewBinding tv ->
                    match views.TryGetValue tv.Id with
                    | true, v -> ra.Add(e.Binding, v.SurfaceId, PVG_BIND_SAMPLED_TEXTURE)
                    | _ -> ()
                | CombinedImageSamplerBinding(tv, _) ->
                    match views.TryGetValue tv.Id with
                    | true, v -> ra.Add(e.Binding, v.SurfaceId, PVG_BIND_SAMPLED_TEXTURE)
                    | _ -> ()
                | SamplerBinding _ ->
                    ra.Add(e.Binding, 0u, PVG_BIND_SAMPLER)
            bgs.[h] <- { Bindings = ra.ToArray() }
            { Id = h }

        member _.DestroyBindGroup(bg) =
            bgs.Remove bg.Id |> ignore

        member _.CreateRenderPipeline(desc) =
            match shaders.TryGetValue desc.VertexShader.Id with
            | false, _ -> Error "PvgDevice.CreateRenderPipeline: unknown vertex shader"
            | true, vs ->
                let fsLibId =
                    match desc.FragmentShader with
                    | Some fs ->
                        match shaders.TryGetValue fs.Id with
                        | true, f -> f.LibId
                        | _ -> 0u
                    | Option.None -> 0u
                let h = allocHandle ()
                let pipeId = nextPipeId in nextPipeId <- nextPipeId + 1u
                let colorMtlFmt =
                    if desc.Targets.Length > 0 then fst (encodeMtlPixelFormat desc.Targets.[0].Format)
                    else MTL_FMT_RGBA8_UNORM
                let blendFlags =
                    if desc.Targets.Length > 0 && desc.Targets.[0].Blend.IsSome then 1u else 0u
                let vtxExt =
                    if desc.VertexBuffers.Length > 0 then
                        let vb = desc.VertexBuffers.[0]
                        let attrs =
                            Array.init vb.Attributes.Length (fun i ->
                                let a = vb.Attributes.[i]
                                a.ShaderLocation, encodeMtlVertexFormat a.Format, uint32 a.Offset)
                        Some (colorMtlFmt, uint32 vb.ArrayStride, attrs)
                    else Some (colorMtlFmt, 0u, [||])
                let p = encodePipelinePayload vs.LibId fsLibId PVG_PIPE_GRAPHICS Option.None vtxExt
                let st = transport.SubmitRing(allocSeq (), OP_CREATE_PIPELINE, pipeId, blendFlags, p)
                if st <> COMP_OK then Error "PvgDevice.CreateRenderPipeline: host rejected pipeline"
                else
                    pipes.[h] <- { PipelineId = pipeId; IsCompute = false }
                    stats.PipelinesCreated <- stats.PipelinesCreated + 1
                    Ok { Id = h }

        member _.DestroyRenderPipeline(rp) =
            pipes.Remove rp.Id |> ignore

        member _.CreateComputePipeline(desc) =
            match shaders.TryGetValue desc.Shader.Id with
            | false, _ -> Error "PvgDevice.CreateComputePipeline: unknown compute shader"
            | true, cs ->
                let localSz =
                    match cs.Stage with
                    | Stage.Compute (x, y, z) -> Some (uint32 x, uint32 y, uint32 z)
                    | _ -> Some (64u, 1u, 1u)
                let h = allocHandle ()
                let pipeId = nextPipeId in nextPipeId <- nextPipeId + 1u
                let p = encodePipelinePayload cs.LibId 0u PVG_PIPE_COMPUTE localSz Option.None
                let st = transport.SubmitRing(allocSeq (), OP_CREATE_PIPELINE, pipeId, 0u, p)
                if st <> COMP_OK then Error "PvgDevice.CreateComputePipeline: host rejected compute pipeline"
                else
                    pipes.[h] <- { PipelineId = pipeId; IsCompute = true }
                    stats.PipelinesCreated <- stats.PipelinesCreated + 1
                    Ok { Id = h }

        member _.DestroyComputePipeline(cp) =
            pipes.Remove cp.Id |> ignore

        member _.CreateCommandEncoder() =
            PvgCommandEncoder(allocHandle, buffers, textures, views, bgs, pipes, cmdBufs) :> IGpuCommandEncoder

        member _.Submit(cbs) =
            for ci = 0 to cbs.Length - 1 do
                match cmdBufs.TryGetValue cbs.[ci].Id with
                | true, ops ->
                    cmdBufs.Remove cbs.[ci].Id |> ignore
                    for oi = 0 to ops.Length - 1 do
                        match ops.[oi] with
                        | OpCompute(pid, gx, gy, gz, bindings) ->
                            let p = encodeComputePayload gx gy gz bindings
                            transport.SubmitRing(allocSeq (), OP_SUBMIT_COMPUTE, ctxId, pid, p) |> ignore
                            stats.ComputeDispatches <- stats.ComputeDispatches + 1
                        | OpRenderDraw(tSid, pid, vc, ic, vbSid, clear, bindings) ->
                            let p = encodeRenderPayload pid vc ic vbSid clear bindings Option.None
                            transport.SubmitRing(allocSeq (), OP_SUBMIT_RENDER_PASS, ctxId, tSid, p) |> ignore
                            stats.RenderDraws <- stats.RenderDraws + 1
                        | OpRenderDrawIndexed(tSid, pid, idxCnt, ic, firstIdx, vbSid, ibSid, ibFmt, ibOff, clear, bindings) ->
                            let p = encodeRenderPayload pid idxCnt ic vbSid clear bindings (Some (ibSid, ibFmt, ibOff, firstIdx))
                            transport.SubmitRing(allocSeq (), OP_SUBMIT_RENDER_PASS, ctxId, tSid, p) |> ignore
                            stats.RenderDraws <- stats.RenderDraws + 1
                            stats.IndexedDraws <- stats.IndexedDraws + 1
                        | OpCopySurface(srcSid, dstSid, sOff, dOff, len) ->
                            let p = encodeCopyPayload sOff dOff len
                            transport.SubmitRing(allocSeq (), OP_HOST_COPY_SURFACE, srcSid, dstSid, p) |> ignore
                            stats.SurfaceCopies <- stats.SurfaceCopies + 1
                | _ -> ()
            let fid = nextFence
            nextFence <- nextFence + 1UL
            transport.SignalFenceAndDoorbell(fid)
            stats.Submits <- stats.Submits + 1
            stats.LastFence <- fid
            { Id = fid }

        member _.WaitFence(fence, timeoutNs) =
            if fence.Id = 0UL then true
            else transport.WaitFence(fence.Id, timeoutNs)

        member _.WaitIdle() =
            if stats.LastFence > 0UL then
                transport.WaitFence(stats.LastFence, 5_000_000_000UL) |> ignore

#if RBT
        member this.CreateStencilRenderPipeline(desc, _stencil) = (this :> IGpuDevice).CreateRenderPipeline desc
        member _.WriteTextureLayer(_tex, _layer, _data, _off, _pitch, _x, _y, _w, _h) = ()
#endif

        member _.Dispose() =
            transport.SubmitRing(allocSeq (), OP_DESTROY_CONTEXT, ctxId, 0u, [||]) |> ignore
