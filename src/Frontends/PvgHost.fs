module Gpu.PvgHost

// =============================================================================
// Phase 4 — Pure-F# ParavirtualizedGraphics (PGDevice / apple-gfx-mmio) Host
// Frontend & Deterministic `PVGT` v1 Binary Trace Replayer
// =============================================================================
// Consumes `os/pvg_mmio.fs` `PvgFrontend` callbacks AND self-contained `PVGT` v1
// binary traces byte-for-byte:
//   - IOSurface create/map/destroy (`MemRegionCap`-compatible backing table)
//   - Task memory map/unmap (`MemRegionCap`-compatible backing table)
//   - Apple AIR `.metallib` (`MTLB`) & raw LLVM bitcode (`BC\xC0\xDE` /
//     `0x0B17C0DE`) shader library upload
//       -> `Gpu.AirReader.parseMetallib` / `Gpu.AirReader.parseBitcode`
//       -> `Gpu.SimtOpt.optimizeIr` (Divergence + Scalarize + ExecMask + DCE)
//       -> Target backend lowering:
//            * `Gpu.SpirV.emit` -> live `IGpuDevice` (Intel Arrow Lake Vulkan /
//              AMD / Venus / Software)
//            * `Gpu.Agx.AgxCompiler.compileKernel` -> bare-metal Apple Silicon
//              AGX ISA (M1 G13G / M2 G14G)
//            * `DualTarget` -> lowers BOTH simultaneously!
//   - Compute & Graphics pipeline creation, command-buffer submission
//     (compute dispatch / graphics triangle render pass / surface copy) +
//     completion fence signaling & IOSurface readback.
//
// 100% pure F#, freestanding (#if RBT clean — compiles into Rbt.Gpu.rbo with
// zero app/libc undefined symbols).

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.SimtOpt
open Gpu.Agx.AgxIsa
open Gpu.Agx.AgxCompiler
open Rbt.Gpu.Device

// =============================================================================
// 1. Wire Constants (Exact Byte-for-Byte Match with os/pvg_mmio.fs)
// =============================================================================

[<Literal>]
let PVG_MAGIC = 0x50564731u             // "PVG1"
[<Literal>]
let PVG_VERSION = 0x00010002u           // PGDevice v1.2

// Submission Ring Opcodes (matching os/pvg_mmio.fs)
[<Literal>]
let OP_NOP = 0u
[<Literal>]
let OP_CREATE_CONTEXT = 1u
[<Literal>]
let OP_DESTROY_CONTEXT = 2u
[<Literal>]
let OP_CREATE_IOSURFACE = 3u
[<Literal>]
let OP_DESTROY_IOSURFACE = 4u
[<Literal>]
let OP_MAP_TASK_MEMORY = 5u
[<Literal>]
let OP_UNMAP_TASK_MEMORY = 6u
[<Literal>]
let OP_SUBMIT_SHADER_LIB = 7u
[<Literal>]
let OP_CREATE_PIPELINE = 8u
[<Literal>]
let OP_SUBMIT_RENDER_PASS = 9u
[<Literal>]
let OP_SUBMIT_COMPUTE = 10u
[<Literal>]
let OP_PRESENT_SURFACE = 11u
[<Literal>]
let OP_SIGNAL_FENCE = 12u

// Extended host/trace vendor opcodes (decoded as CmdRawVendor by os/pvg_mmio.fs)
[<Literal>]
let OP_HOST_UPLOAD_SURFACE = 0x100u     // arg0=surfaceId, arg1=byteOffset, payload=bytes
[<Literal>]
let OP_HOST_COPY_SURFACE = 0x101u       // arg0=srcSurfaceId, arg1=dstSurfaceId, payload=opt(srcOff,dstOff,len)

// Extended optional trailing descriptor magics inside standard ring payloads
[<Literal>]
let PVG_EXT_PIPELINE_MAGIC = 0x50504C31u // "PPL1"
[<Literal>]
let PVG_EXT_COMPUTE_MAGIC  = 0x434D5031u // "CMP1"
[<Literal>]
let PVG_EXT_RENDER_MAGIC   = 0x524E4431u // "RND1"
[<Literal>]
let PVG_EXT_INDEX_MAGIC    = 0x49445831u // "IDX1"

// Real QEMU `apple-gfx-mmio` (vmapple) & `apple-gfx-pci` (`PGDeviceSpec.h`) hardware constants
[<Literal>]
let VMAPPLE_APV_GFX_BASE   = 0x30200000UL
[<Literal>]
let VMAPPLE_APV_GFX_SIZE   = 0x00010000UL
[<Literal>]
let VMAPPLE_APV_GFX_SPI    = 0x11u
[<Literal>]
let VMAPPLE_APV_IOSFC_BASE = 0x30210000UL
[<Literal>]
let VMAPPLE_APV_IOSFC_SIZE = 0x00010000UL
[<Literal>]
let VMAPPLE_APV_IOSFC_SPI  = 0x10u
[<Literal>]
let PG_PCI_VENDOR_ID       = 0x106Bus
[<Literal>]
let PG_PCI_DEVICE_ID       = 0xEEEEus
[<Literal>]
let PG_PCI_BAR_MMIO        = 0u
[<Literal>]
let PG_PCI_BAR_MMIO_SIZE   = 0x00004000UL
[<Literal>]
let PG_PCI_MMIO_REG_OFFSET = 0x00001000u
[<Literal>]
let PG_PCI_MAX_MSI_VECTORS = 1u

// Verified live macOS 27.2.1 `ParavirtualizedGraphics.framework` (`_PGDevice`) MMIO offsets (32-bit LE)
[<Literal>]
let PG_REG_ENABLE_FIFO              = 0x1000u
[<Literal>]
let PG_REG_FIFO_LENGTH              = 0x1004u
[<Literal>]
let PG_REG_FIFO_WRITTEN             = 0x1008u
[<Literal>]
let PG_REG_FIFO_START               = 0x1010u
[<Literal>]
let PG_REG_ROOT_PAGE                = 0x101Cu
[<Literal>]
let PG_REG_WAKE_FIFO                = 0x1020u
[<Literal>]
let PG_REG_RESUME_FIFO              = 0x1024u
[<Literal>]
let PG_REG_RESUME_CHILD_FIFO        = 0x1028u
[<Literal>]
let PG_REG_READ_INT_FAULT           = 0x102Cu
[<Literal>]
let PG_REG_FIFO_BASE_PAGE           = 0x1030u
[<Literal>]
let PG_REG_BINARY_VERSION           = 0x1034u
[<Literal>]
let PG_REG_FIFO_FAULT_OFFSET        = 0x103Cu
[<Literal>]
let PG_BINARY_VERSION_ACK_BIT       = 0x80000000u
[<Literal>]
let PG_BINARY_VERSION_MIN           = 1u
[<Literal>]
let PG_BINARY_VERSION_MAX           = 6u
[<Literal>]
let PG_REG_EFI_DISPLAY              = 0x1200u
[<Literal>]
let PG_REG_EFI_MODE_COUNT           = 0x1204u
[<Literal>]
let PG_REG_EFI_MODE_SELECT          = 0x1208u
[<Literal>]
let PG_REG_EFI_MODE_VALUE           = 0x120Cu
[<Literal>]
let PG_REG_EFI_FB_START             = 0x1210u
[<Literal>]
let PG_REG_EFI_FB_LENGTH            = 0x1214u
[<Literal>]
let PG_REG_EFI_FB_DEPTH             = 0x1218u
[<Literal>]
let PG_REG_EFI_FB_MODE              = 0x121Cu
[<Literal>]
let PG_REG_RING_DISPLAY_DOORBELL    = 0x1220u
[<Literal>]
let PG_REG_EFI_STRIDE_ALIGN         = 0x1224u
[<Literal>]
let PG_REG_EFI_FB_STRIDE            = 0x1228u
[<Literal>]
let PG_REG_GUEST_DISPLAY_PORT_COUNT = 0x122Cu
[<Literal>]
let PG_REG_GUEST_DISPLAY_PORT_CONN  = 0x1234u

// Verified live macOS 27.2.1 `PGIOSurfaceHostDevice` MMIO offsets (64-bit LE, unmapped = ~0ULL)
[<Literal>]
let PGIOSFC_REG_RING_BASE           = 0x1000u
[<Literal>]
let PGIOSFC_REG_RING_SIZE           = 0x1008u
[<Literal>]
let PGIOSFC_REG_DESC_BASE           = 0x1010u
[<Literal>]
let PGIOSFC_REG_RING_HEAD           = 0x1018u
[<Literal>]
let PGIOSFC_REG_RING_TAIL           = 0x1020u
[<Literal>]
let PGIOSFC_REG_STATUS_VER          = 0x1028u
[<Literal>]
let PGIOSFC_REG_WAKE_DOORBELL       = 0x1030u

// Completion Status Codes (matching os/pvg_mmio.fs)
[<Literal>]
let COMP_OK = 0u
[<Literal>]
let COMP_ERR_INVALID_OP = 1u
[<Literal>]
let COMP_ERR_DMA = 2u
[<Literal>]
let COMP_ERR_INVALID_HANDLE = 3u
[<Literal>]
let COMP_ERR_FRONTEND = 4u
[<Literal>]
let COMP_ERR_TABLE_FULL = 5u

// Shader Magics (matching os/pvg_mmio.fs)
[<Literal>]
let MAGIC_APPLE_METALLIB = 0x424C544Du  // "MTLB"
[<Literal>]
let MAGIC_LLVM_BITCODE   = 0xDEC04342u  // "BC\xC0\xDE"
[<Literal>]
let MAGIC_LLVM_WRAPPER   = 0x0B17C0DEu  // LLVM Darwin bitcode wrapper

// PVG-TRACE v1 Binary Stream Constants (matching os/pvg_mmio.fs)
[<Literal>]
let TRACE_MAGIC = 0x54475650u           // "PVGT"
[<Literal>]
let TRACE_VERSION = 1us
[<Literal>]
let TRACE_HEADER_SIZE = 24
[<Literal>]
let TRACE_RECORD_HDR_SIZE = 24

[<Literal>]
let REC_MMIO_READ = 1us
[<Literal>]
let REC_MMIO_WRITE = 2us
[<Literal>]
let REC_RING_SUBMIT = 3us
[<Literal>]
let REC_RING_COMPLETE = 4us
[<Literal>]
let REC_IOSURFACE_CREATE = 5us
[<Literal>]
let REC_IOSURFACE_DESTROY = 6us
[<Literal>]
let REC_TASKMEM_MAP = 7us
[<Literal>]
let REC_TASKMEM_UNMAP = 8us
[<Literal>]
let REC_SHADER_BLOB = 9us
[<Literal>]
let REC_IRQ_ASSERT = 10us
[<Literal>]
let REC_PRESENT = 11us
[<Literal>]
let REC_FENCE = 12us
[<Literal>]
let REC_DEVICE_RESET = 13us

[<Literal>]
let PVG_MAX_SURFACES = 256
[<Literal>]
let PVG_MAX_TASKMEMS = 256

// Binding access kinds inside extended compute/render payloads
[<Literal>]
let PVG_BIND_UNIFORM = 0u
[<Literal>]
let PVG_BIND_STORAGE_RO = 1u
[<Literal>]
let PVG_BIND_STORAGE_RW = 2u
[<Literal>]
let PVG_BIND_SAMPLED_TEXTURE = 3u
[<Literal>]
let PVG_BIND_SAMPLER = 4u

// Pipeline kinds inside extended OP_CREATE_PIPELINE payload
[<Literal>]
let PVG_PIPE_AUTO = 0u
[<Literal>]
let PVG_PIPE_COMPUTE = 1u
[<Literal>]
let PVG_PIPE_GRAPHICS = 2u

// =============================================================================
// 2. Protocol Types & Codec (Matching os/pvg_mmio.fs Byte-for-Byte)
// =============================================================================

type PvgPixelFormat =
    | Bgra8Unorm
    | Rgba8Unorm
    | Rgba16Float
    | Depth32Float
    | UnknownPixelFormat of uint32

let encodePixelFormat (fmt: PvgPixelFormat) : uint32 =
    match fmt with
    | Bgra8Unorm -> 80u     // MTLPixelFormatBGRA8Unorm
    | Rgba8Unorm -> 70u     // MTLPixelFormatRGBA8Unorm
    | Rgba16Float -> 115u   // MTLPixelFormatRGBA16Float
    | Depth32Float -> 252u  // MTLPixelFormatDepth32Float
    | UnknownPixelFormat v -> v

let decodePixelFormat (raw: uint32) : PvgPixelFormat =
    if raw = 80u then Bgra8Unorm
    elif raw = 70u then Rgba8Unorm
    elif raw = 115u then Rgba16Float
    elif raw = 252u then Depth32Float
    else UnknownPixelFormat raw

let pixelFormatToGpu (fmt: PvgPixelFormat) : TextureFormat =
    match fmt with
    | Bgra8Unorm -> TextureFormat.BGRA8Unorm
    | Rgba8Unorm -> TextureFormat.RGBA8Unorm
    | Rgba16Float -> TextureFormat.RGBA16Float
    | Depth32Float -> TextureFormat.Depth32Float
    | UnknownPixelFormat _ -> TextureFormat.RGBA8Unorm

let bytesPerPixel (fmt: PvgPixelFormat) : uint32 =
    match fmt with
    | Bgra8Unorm | Rgba8Unorm | Depth32Float -> 4u
    | Rgba16Float -> 8u
    | UnknownPixelFormat _ -> 4u

type PvgShaderFormat =
    | AppleAirMetallib
    | LlvmBitcode
    | LlvmBitcodeWrapper
    | UnknownShaderBinary of uint32

let encodeShaderFormat (fmt: PvgShaderFormat) : uint32 =
    match fmt with
    | AppleAirMetallib -> 1u
    | LlvmBitcode -> 2u
    | LlvmBitcodeWrapper -> 3u
    | UnknownShaderBinary v -> v

let decodeShaderFormat (raw: uint32) : PvgShaderFormat =
    if raw = 1u then AppleAirMetallib
    elif raw = 2u then LlvmBitcode
    elif raw = 3u then LlvmBitcodeWrapper
    else UnknownShaderBinary raw

let detectShaderFormat (blob: byte[]) : PvgShaderFormat =
    if blob.Length < 4 then UnknownShaderBinary 0u
    else
        let magic = readU32LE blob 0
        if magic = MAGIC_APPLE_METALLIB then AppleAirMetallib
        elif magic = MAGIC_LLVM_BITCODE then LlvmBitcode
        elif magic = MAGIC_LLVM_WRAPPER then LlvmBitcodeWrapper
        elif blob.[0] = 0xCBuy && blob.[1] = 0xFEuy && blob.[2] = 0xBAuy && blob.[3] = 0xBEuy then
            AppleAirMetallib
        else UnknownShaderBinary magic

type PvgIoSurfaceInfo =
    { SurfaceId: uint32
      Width: uint32
      Height: uint32
      BytesPerRow: uint32
      Format: PvgPixelFormat
      BackingIpa: uint64
      BackingBytes: uint64 }

type PvgTaskMemoryMap =
    { TaskId: uint32
      MapId: uint32
      GuestIpa: uint64
      GuestVa: uint64
      Length: uint64
      Flags: uint32 }

type PvgCommandKind =
    | CmdNop
    | CmdCreateContext of contextId: uint32 * flags: uint32
    | CmdDestroyContext of contextId: uint32
    | CmdCreateIoSurface of PvgIoSurfaceInfo
    | CmdDestroyIoSurface of surfaceId: uint32
    | CmdMapTaskMemory of PvgTaskMemoryMap
    | CmdUnmapTaskMemory of taskId: uint32 * mapId: uint32
    | CmdSubmitShaderLibrary of libId: uint32 * format: PvgShaderFormat * byteLen: int
    | CmdCreatePipeline of pipelineId: uint32 * vertexLibId: uint32 * fragmentLibId: uint32
    | CmdSubmitRenderPass of contextId: uint32 * targetSurfaceId: uint32 * pipelineId: uint32 * vertexCount: uint32 * instanceCount: uint32
    | CmdSubmitCompute of contextId: uint32 * pipelineId: uint32 * gridX: uint32 * gridY: uint32 * gridZ: uint32
    | CmdPresentSurface of surfaceId: uint32 * displayId: uint32 * syncToken: uint64
    | CmdSignalFence of fenceId: uint64
    | CmdRawVendor of opcode: uint32 * arg0: uint32 * arg1: uint32

/// Exact Phase 4 callback boundary matching `os/pvg_mmio.fs` `PvgFrontend`.
type PvgFrontend =
    { OnDeviceReset: unit -> unit
      OnCreateIoSurface: PvgIoSurfaceInfo -> bool
      OnDestroyIoSurface: uint32 -> unit
      OnMapTaskMemory: PvgTaskMemoryMap -> bool
      OnUnmapTaskMemory: uint32 -> uint32 -> unit
      OnShaderBlob: uint32 -> PvgShaderFormat -> byte[] -> bool
      OnCommand: uint32 -> PvgCommandKind -> byte[] -> uint32
      OnPresent: uint32 -> uint32 -> uint64 -> unit
      OnFenceCompleted: uint64 -> unit }

type PvgTracePayload =
    | EvMmioRead of offset: uint32 * size: uint32 * value: uint64
    | EvMmioWrite of offset: uint32 * size: uint32 * value: uint64
    | EvRingSubmit of seqId: uint32 * opcode: uint32 * arg0: uint32 * arg1: uint32 * payloadIpa: uint64 * flags: uint32 * payloadBytes: byte[]
    | EvRingComplete of seqId: uint32 * status: uint32 * result: uint64
    | EvIoSurfaceCreate of PvgIoSurfaceInfo
    | EvIoSurfaceDestroy of surfaceId: uint32
    | EvTaskMemMap of PvgTaskMemoryMap
    | EvTaskMemUnmap of taskId: uint32 * mapId: uint32
    | EvShaderBlob of libId: uint32 * format: PvgShaderFormat * blob: byte[]
    | EvIrqAssert of irqStatus: uint32
    | EvPresent of surfaceId: uint32 * displayId: uint32 * syncToken: uint64
    | EvFence of fenceId: uint64
    | EvDeviceReset

type PvgTraceEvent =
    { Timestamp: uint64
      Pc: uint64
      Payload: PvgTracePayload }

type PvgTraceError =
    | TraceTruncatedHeader
    | TraceBadMagic of uint32
    | TraceUnsupportedVersion of uint16
    | TraceTruncatedRecord of offset: int
    | TraceTruncatedPayload of offset: int * expectedLen: int
    | TraceUnknownRecordKind of uint16
    | TraceMalformedPayload of uint16 * offset: int

type PvgTraceResult<'T> =
    | TraceOk of 'T
    | TraceErr of PvgTraceError

type PvgReplayReport =
    { TotalEvents: int
      MmioReads: int
      MmioWrites: int
      RingSubmits: int
      SurfacesCreated: int
      SurfacesDestroyed: int
      TaskMemsMapped: int
      TaskMemsUnmapped: int
      ShadersReplayed: int
      CommandsReplayed: int
      PresentsReplayed: int
      FencesReplayed: int
      DeviceResets: int
      FrontendFailures: int }

let private copyBytes (src: byte[]) (srcOff: int) (dst: byte[]) (dstOff: int) (len: int) : unit =
    let mutable i = 0
    while i < len do
        dst.[dstOff + i] <- src.[srcOff + i]
        i <- i + 1

let private copySub (src: byte[]) (off: int) (len: int) : byte[] =
    let dst = Array.zeroCreate<byte> len
    copyBytes src off dst 0 len
    dst

let private revList (xs: 'T list) : 'T list =
    let mutable acc = []
    let mutable cur = xs
    while not (List.isEmpty cur) do
        acc <- List.head cur :: acc
        cur <- List.tail cur
    acc

/// Exact ring command decoder matching `os/pvg_mmio.fs` `decodeRingCommand`.
let decodeRingCommand (opcode: uint32) (arg0: uint32) (arg1: uint32) (payload: byte[]) : PvgCommandKind option =
    if opcode = OP_NOP then Some CmdNop
    elif opcode = OP_CREATE_CONTEXT then Some (CmdCreateContext (arg0, arg1))
    elif opcode = OP_DESTROY_CONTEXT then Some (CmdDestroyContext arg0)
    elif opcode = OP_CREATE_IOSURFACE then
        if payload.Length < 32 then Option.None
        else
            Some (CmdCreateIoSurface {
                SurfaceId = arg0
                Width = readU32LE payload 0
                Height = readU32LE payload 4
                BytesPerRow = readU32LE payload 8
                Format = decodePixelFormat (readU32LE payload 12)
                BackingIpa = readU64LE payload 16
                BackingBytes = readU64LE payload 24 })
    elif opcode = OP_DESTROY_IOSURFACE then Some (CmdDestroyIoSurface arg0)
    elif opcode = OP_MAP_TASK_MEMORY then
        if payload.Length < 28 then Option.None
        else
            Some (CmdMapTaskMemory {
                TaskId = arg0
                MapId = arg1
                GuestIpa = readU64LE payload 0
                GuestVa = readU64LE payload 8
                Length = readU64LE payload 16
                Flags = readU32LE payload 24 })
    elif opcode = OP_UNMAP_TASK_MEMORY then Some (CmdUnmapTaskMemory (arg0, arg1))
    elif opcode = OP_SUBMIT_SHADER_LIB then
        let fmt = detectShaderFormat payload
        Some (CmdSubmitShaderLibrary (arg0, fmt, payload.Length))
    elif opcode = OP_CREATE_PIPELINE then
        if payload.Length < 8 then Option.None
        else Some (CmdCreatePipeline (arg0, readU32LE payload 0, readU32LE payload 4))
    elif opcode = OP_SUBMIT_RENDER_PASS then
        if payload.Length < 12 then Option.None
        else Some (CmdSubmitRenderPass (arg0, arg1, readU32LE payload 0, readU32LE payload 4, readU32LE payload 8))
    elif opcode = OP_SUBMIT_COMPUTE then
        if payload.Length < 12 then Option.None
        else Some (CmdSubmitCompute (arg0, arg1, readU32LE payload 0, readU32LE payload 4, readU32LE payload 8))
    elif opcode = OP_PRESENT_SURFACE then
        let tok = if payload.Length >= 8 then readU64LE payload 0 else 0UL
        Some (CmdPresentSurface (arg0, arg1, tok))
    elif opcode = OP_SIGNAL_FENCE then
        let fid = if payload.Length >= 8 then readU64LE payload 0 else (uint64 arg0 ||| (uint64 arg1 <<< 32))
        Some (CmdSignalFence fid)
    else
        Some (CmdRawVendor (opcode, arg0, arg1))

// =============================================================================
// 3. PVGT v1 Binary Trace Codec (Exact Byte-for-Byte Match with os/pvg_mmio.fs)
// =============================================================================

module PvgTraceCodec =

    let private writeRecord (bw: ByteWriter) (kind: uint16) (ts: uint64) (pc: uint64) (payload: byte[]) : unit =
        let hdr = Array.zeroCreate<byte> TRACE_RECORD_HDR_SIZE
        writeU16LE hdr 0 kind
        writeU16LE hdr 2 0us
        writeU32LE hdr 4 (uint32 payload.Length)
        writeU64LE hdr 8 ts
        writeU64LE hdr 16 pc
        bw.Write hdr
        if payload.Length > 0 then bw.Write payload

    /// Encode typed `PvgTraceEvent list` into a self-contained `PVGT` v1 binary trace.
    let encode (events: PvgTraceEvent list) : byte[] =
        let body = ByteWriter()
        let mutable evCount = 0u
        let mutable cur = events
        while not (List.isEmpty cur) do
            let ev = List.head cur
            evCount <- evCount + 1u
            match ev.Payload with
            | EvMmioRead (off, sz, v) ->
                let p = Array.zeroCreate<byte> 16
                writeU32LE p 0 off; writeU32LE p 4 sz; writeU64LE p 8 v
                writeRecord body REC_MMIO_READ ev.Timestamp ev.Pc p
            | EvMmioWrite (off, sz, v) ->
                let p = Array.zeroCreate<byte> 16
                writeU32LE p 0 off; writeU32LE p 4 sz; writeU64LE p 8 v
                writeRecord body REC_MMIO_WRITE ev.Timestamp ev.Pc p
            | EvRingSubmit (seqId, opcode, arg0, arg1, payloadIpa, flags, data) ->
                let p = Array.zeroCreate<byte> (32 + data.Length)
                writeU32LE p 0 seqId
                writeU32LE p 4 opcode
                writeU32LE p 8 arg0
                writeU32LE p 12 arg1
                writeU64LE p 16 payloadIpa
                writeU32LE p 24 flags
                writeU32LE p 28 (uint32 data.Length)
                copyBytes data 0 p 32 data.Length
                writeRecord body REC_RING_SUBMIT ev.Timestamp ev.Pc p
            | EvRingComplete (seqId, status, result) ->
                let p = Array.zeroCreate<byte> 16
                writeU32LE p 0 seqId; writeU32LE p 4 status; writeU64LE p 8 result
                writeRecord body REC_RING_COMPLETE ev.Timestamp ev.Pc p
            | EvIoSurfaceCreate info ->
                let p = Array.zeroCreate<byte> 36
                writeU32LE p 0 info.SurfaceId
                writeU32LE p 4 info.Width
                writeU32LE p 8 info.Height
                writeU32LE p 12 info.BytesPerRow
                writeU32LE p 16 (encodePixelFormat info.Format)
                writeU64LE p 20 info.BackingIpa
                writeU64LE p 28 info.BackingBytes
                writeRecord body REC_IOSURFACE_CREATE ev.Timestamp ev.Pc p
            | EvIoSurfaceDestroy sid ->
                let p = Array.zeroCreate<byte> 4
                writeU32LE p 0 sid
                writeRecord body REC_IOSURFACE_DESTROY ev.Timestamp ev.Pc p
            | EvTaskMemMap tm ->
                let p = Array.zeroCreate<byte> 36
                writeU32LE p 0 tm.TaskId
                writeU32LE p 4 tm.MapId
                writeU64LE p 8 tm.GuestIpa
                writeU64LE p 16 tm.GuestVa
                writeU64LE p 24 tm.Length
                writeU32LE p 32 tm.Flags
                writeRecord body REC_TASKMEM_MAP ev.Timestamp ev.Pc p
            | EvTaskMemUnmap (tid, mid) ->
                let p = Array.zeroCreate<byte> 8
                writeU32LE p 0 tid; writeU32LE p 4 mid
                writeRecord body REC_TASKMEM_UNMAP ev.Timestamp ev.Pc p
            | EvShaderBlob (libId, fmt, blob) ->
                let p = Array.zeroCreate<byte> (12 + blob.Length)
                writeU32LE p 0 libId
                writeU32LE p 4 (encodeShaderFormat fmt)
                writeU32LE p 8 (uint32 blob.Length)
                copyBytes blob 0 p 12 blob.Length
                writeRecord body REC_SHADER_BLOB ev.Timestamp ev.Pc p
            | EvIrqAssert irqSt ->
                let p = Array.zeroCreate<byte> 4
                writeU32LE p 0 irqSt
                writeRecord body REC_IRQ_ASSERT ev.Timestamp ev.Pc p
            | EvPresent (sid, dispId, token) ->
                let p = Array.zeroCreate<byte> 16
                writeU32LE p 0 sid; writeU32LE p 4 dispId; writeU64LE p 8 token
                writeRecord body REC_PRESENT ev.Timestamp ev.Pc p
            | EvFence fid ->
                let p = Array.zeroCreate<byte> 8
                writeU64LE p 0 fid
                writeRecord body REC_FENCE ev.Timestamp ev.Pc p
            | EvDeviceReset ->
                writeRecord body REC_DEVICE_RESET ev.Timestamp ev.Pc [||]
            cur <- List.tail cur

        let payloadArr = body.ToArray()
        let out = Array.zeroCreate<byte> (TRACE_HEADER_SIZE + payloadArr.Length)
        writeU32LE out 0 TRACE_MAGIC
        writeU16LE out 4 TRACE_VERSION
        writeU16LE out 6 (uint16 TRACE_HEADER_SIZE)
        writeU32LE out 8 0u
        writeU32LE out 12 evCount
        writeU64LE out 16 (uint64 payloadArr.Length)
        copyBytes payloadArr 0 out TRACE_HEADER_SIZE payloadArr.Length
        out

    /// Decode a binary `PVGT` v1 stream into typed `PvgTraceEvent list`.
    let decode (blob: byte[]) : PvgTraceResult<PvgTraceEvent list> =
        if blob.Length < TRACE_HEADER_SIZE then TraceErr TraceTruncatedHeader
        else
            let magic = readU32LE blob 0
            let ver = readU16LE blob 4
            let hdrSz = int (readU16LE blob 6)
            let payloadBytes = readU64LE blob 16
            if magic <> TRACE_MAGIC then TraceErr (TraceBadMagic magic)
            elif ver <> TRACE_VERSION then TraceErr (TraceUnsupportedVersion ver)
            elif hdrSz < TRACE_HEADER_SIZE || hdrSz > blob.Length then TraceErr TraceTruncatedHeader
            else
                let endPos =
                    let declared = uint64 hdrSz + payloadBytes
                    if declared > uint64 blob.Length then blob.Length else int declared
                let mutable pos = hdrSz
                let mutable accRev = []
                let mutable err : PvgTraceError option = Option.None
                while pos < endPos && Option.isNone err do
                    if pos + TRACE_RECORD_HDR_SIZE > endPos then
                        err <- Some (TraceTruncatedRecord pos)
                    else
                        let kind = readU16LE blob pos
                        let pLen = int (readU32LE blob (pos + 4))
                        let ts = readU64LE blob (pos + 8)
                        let pc = readU64LE blob (pos + 16)
                        let pStart = pos + TRACE_RECORD_HDR_SIZE
                        if pLen < 0 || pStart + pLen > endPos then
                            err <- Some (TraceTruncatedPayload (pStart, pLen))
                        else
                            let decoded : PvgTracePayload option =
                                if kind = REC_MMIO_READ && pLen >= 16 then
                                    Some (EvMmioRead (readU32LE blob pStart, readU32LE blob (pStart + 4), readU64LE blob (pStart + 8)))
                                elif kind = REC_MMIO_WRITE && pLen >= 16 then
                                    Some (EvMmioWrite (readU32LE blob pStart, readU32LE blob (pStart + 4), readU64LE blob (pStart + 8)))
                                elif kind = REC_RING_SUBMIT && pLen >= 32 then
                                    let dLen = int (readU32LE blob (pStart + 28))
                                    if dLen < 0 || 32 + dLen > pLen then Option.None
                                    else
                                        Some (EvRingSubmit (
                                            readU32LE blob pStart,
                                            readU32LE blob (pStart + 4),
                                            readU32LE blob (pStart + 8),
                                            readU32LE blob (pStart + 12),
                                            readU64LE blob (pStart + 16),
                                            readU32LE blob (pStart + 24),
                                            copySub blob (pStart + 32) dLen))
                                elif kind = REC_RING_COMPLETE && pLen >= 16 then
                                    Some (EvRingComplete (readU32LE blob pStart, readU32LE blob (pStart + 4), readU64LE blob (pStart + 8)))
                                elif kind = REC_IOSURFACE_CREATE && pLen >= 36 then
                                    Some (EvIoSurfaceCreate {
                                        SurfaceId = readU32LE blob pStart
                                        Width = readU32LE blob (pStart + 4)
                                        Height = readU32LE blob (pStart + 8)
                                        BytesPerRow = readU32LE blob (pStart + 12)
                                        Format = decodePixelFormat (readU32LE blob (pStart + 16))
                                        BackingIpa = readU64LE blob (pStart + 20)
                                        BackingBytes = readU64LE blob (pStart + 28) })
                                elif kind = REC_IOSURFACE_DESTROY && pLen >= 4 then
                                    Some (EvIoSurfaceDestroy (readU32LE blob pStart))
                                elif kind = REC_TASKMEM_MAP && pLen >= 36 then
                                    Some (EvTaskMemMap {
                                        TaskId = readU32LE blob pStart
                                        MapId = readU32LE blob (pStart + 4)
                                        GuestIpa = readU64LE blob (pStart + 8)
                                        GuestVa = readU64LE blob (pStart + 16)
                                        Length = readU64LE blob (pStart + 24)
                                        Flags = readU32LE blob (pStart + 32) })
                                elif kind = REC_TASKMEM_UNMAP && pLen >= 8 then
                                    Some (EvTaskMemUnmap (readU32LE blob pStart, readU32LE blob (pStart + 4)))
                                elif kind = REC_SHADER_BLOB && pLen >= 12 then
                                    let bLen = int (readU32LE blob (pStart + 8))
                                    if bLen < 0 || 12 + bLen > pLen then Option.None
                                    else
                                        Some (EvShaderBlob (
                                            readU32LE blob pStart,
                                            decodeShaderFormat (readU32LE blob (pStart + 4)),
                                            copySub blob (pStart + 12) bLen))
                                elif kind = REC_IRQ_ASSERT && pLen >= 4 then
                                    Some (EvIrqAssert (readU32LE blob pStart))
                                elif kind = REC_PRESENT && pLen >= 16 then
                                    Some (EvPresent (readU32LE blob pStart, readU32LE blob (pStart + 4), readU64LE blob (pStart + 8)))
                                elif kind = REC_FENCE && pLen >= 8 then
                                    Some (EvFence (readU64LE blob pStart))
                                elif kind = REC_DEVICE_RESET then
                                    Some EvDeviceReset
                                else Option.None
                            match decoded with
                            | Some pay ->
                                accRev <- { Timestamp = ts; Pc = pc; Payload = pay } :: accRev
                                pos <- pStart + pLen
                            | Option.None ->
                                if kind < 1us || kind > 13us then
                                    err <- Some (TraceUnknownRecordKind kind)
                                else
                                    err <- Some (TraceMalformedPayload (kind, pStart))
                match err with
                | Some e -> TraceErr e
                | Option.None -> TraceOk (revList accRev)

// =============================================================================
// 4. Structured Ring Command Payload Encoders & Trace Builder
// =============================================================================

[<Struct>]
type PvgResourceBinding =
    { Binding: uint32
      SurfaceId: uint32
      AccessKind: uint32 } // PVG_BIND_UNIFORM | PVG_BIND_STORAGE_RO | PVG_BIND_STORAGE_RW

/// Encode `OP_CREATE_PIPELINE` payload (compatible with standard 8-byte `os/pvg_mmio.fs` header
/// plus optional `PPL1` extension for explicit kind & compute local size).
let encodeCreatePipelinePayload (vertexOrComputeLibId: uint32) (fragmentLibId: uint32) (pipeKind: uint32) (localSize: (uint32 * uint32 * uint32) option) : byte[] =
    match localSize with
    | Option.None when pipeKind = PVG_PIPE_AUTO ->
        let p = Array.zeroCreate<byte> 8
        writeU32LE p 0 vertexOrComputeLibId
        writeU32LE p 4 fragmentLibId
        p
    | _ ->
        let lx, ly, lz = match localSize with Some (x, y, z) -> x, y, z | Option.None -> 0u, 0u, 0u
        let p = Array.zeroCreate<byte> 28
        writeU32LE p 0 vertexOrComputeLibId
        writeU32LE p 4 fragmentLibId
        writeU32LE p 8 PVG_EXT_PIPELINE_MAGIC
        writeU32LE p 12 pipeKind
        writeU32LE p 16 lx
        writeU32LE p 20 ly
        writeU32LE p 24 lz
        p

/// Encode `OP_SUBMIT_COMPUTE` payload (standard 12-byte grid + optional `CMP1` IOSurface bindings).
let encodeSubmitComputePayload (gridX: uint32) (gridY: uint32) (gridZ: uint32) (bindings: PvgResourceBinding[]) : byte[] =
    if bindings.Length = 0 then
        let p = Array.zeroCreate<byte> 12
        writeU32LE p 0 gridX
        writeU32LE p 4 gridY
        writeU32LE p 8 gridZ
        p
    else
        let p = Array.zeroCreate<byte> (20 + bindings.Length * 12)
        writeU32LE p 0 gridX
        writeU32LE p 4 gridY
        writeU32LE p 8 gridZ
        writeU32LE p 12 PVG_EXT_COMPUTE_MAGIC
        writeU32LE p 16 (uint32 bindings.Length)
        for i = 0 to bindings.Length - 1 do
            let b = bindings.[i]
            let o = 20 + i * 12
            writeU32LE p o b.Binding
            writeU32LE p (o + 4) b.SurfaceId
            writeU32LE p (o + 8) b.AccessKind
        p

/// Encode `OP_SUBMIT_RENDER_PASS` payload (standard 12-byte header + optional `RND1` vertex buffer,
/// clear color, and resource bindings).
let encodeSubmitRenderPassPayload
    (pipelineId: uint32)
    (vertexCount: uint32)
    (instanceCount: uint32)
    (vertexSurfaceId: uint32)
    (clearR: float32)
    (clearG: float32)
    (clearB: float32)
    (clearA: float32)
    (bindings: PvgResourceBinding[]) : byte[] =
    let p = Array.zeroCreate<byte> (40 + bindings.Length * 12)
    writeU32LE p 0 pipelineId
    writeU32LE p 4 vertexCount
    writeU32LE p 8 instanceCount
    writeU32LE p 12 PVG_EXT_RENDER_MAGIC
    writeU32LE p 16 vertexSurfaceId
    writeF32LE p 20 clearR
    writeF32LE p 24 clearG
    writeF32LE p 28 clearB
    writeF32LE p 32 clearA
    writeU32LE p 36 (uint32 bindings.Length)
    for i = 0 to bindings.Length - 1 do
        let b = bindings.[i]
        let o = 40 + i * 12
        writeU32LE p o b.Binding
        writeU32LE p (o + 4) b.SurfaceId
        writeU32LE p (o + 8) b.AccessKind
    p

/// Encode `OP_HOST_COPY_SURFACE` payload (`srcOff`, `dstOff`, `byteLen`).
let encodeCopySurfacePayload (srcOffset: uint32) (dstOffset: uint32) (byteLen: uint32) : byte[] =
    let p = Array.zeroCreate<byte> 12
    writeU32LE p 0 srcOffset
    writeU32LE p 4 dstOffset
    writeU32LE p 8 byteLen
    p

/// Ergonomic pure-F# `PVGT` v1 binary trace builder (produces byte-exact `os/pvg_mmio.fs` traces).
type PvgTraceBuilder() =
    let events = ResizeArray<PvgTraceEvent>()
    let mutable nextTs = 1000UL
    let mutable nextSeq = 1u

    let add (payload: PvgTracePayload) =
        let ts = nextTs
        nextTs <- nextTs + 100UL
        events.Add { Timestamp = ts; Pc = 0xFFFF800010000000UL + ts; Payload = payload }

    let addRing (opcode: uint32) (arg0: uint32) (arg1: uint32) (payload: byte[]) =
        let seq = nextSeq
        nextSeq <- nextSeq + 1u
        add (EvRingSubmit (seq, opcode, arg0, arg1, 0x40000000UL + uint64 seq * 0x1000UL, 0u, payload))
        seq

    member _.DeviceReset() = add EvDeviceReset

    member _.CreateIoSurface(info: PvgIoSurfaceInfo) =
        let p = Array.zeroCreate<byte> 32
        writeU32LE p 0 info.Width
        writeU32LE p 4 info.Height
        writeU32LE p 8 info.BytesPerRow
        writeU32LE p 12 (encodePixelFormat info.Format)
        writeU64LE p 16 info.BackingIpa
        writeU64LE p 24 info.BackingBytes
        let seq = addRing OP_CREATE_IOSURFACE info.SurfaceId 0u p
        add (EvIoSurfaceCreate info)
        add (EvRingComplete (seq, COMP_OK, uint64 info.SurfaceId))

    member _.DestroyIoSurface(surfaceId: uint32) =
        let seq = addRing OP_DESTROY_IOSURFACE surfaceId 0u [||]
        add (EvIoSurfaceDestroy surfaceId)
        add (EvRingComplete (seq, COMP_OK, 0UL))

    member _.MapTaskMemory(tm: PvgTaskMemoryMap) =
        let p = Array.zeroCreate<byte> 28
        writeU64LE p 0 tm.GuestIpa
        writeU64LE p 8 tm.GuestVa
        writeU64LE p 16 tm.Length
        writeU32LE p 24 tm.Flags
        let seq = addRing OP_MAP_TASK_MEMORY tm.TaskId tm.MapId p
        add (EvTaskMemMap tm)
        add (EvRingComplete (seq, COMP_OK, uint64 tm.MapId))

    member _.UnmapTaskMemory(taskId: uint32, mapId: uint32) =
        let seq = addRing OP_UNMAP_TASK_MEMORY taskId mapId [||]
        add (EvTaskMemUnmap (taskId, mapId))
        add (EvRingComplete (seq, COMP_OK, 0UL))

    member _.UploadSurfaceBytes(surfaceId: uint32, byteOffset: uint32, data: byte[]) =
        let seq = addRing OP_HOST_UPLOAD_SURFACE surfaceId byteOffset data
        add (EvRingComplete (seq, COMP_OK, uint64 data.Length))

    member _.CopySurface(srcSurfaceId: uint32, dstSurfaceId: uint32, srcOff: uint32, dstOff: uint32, byteLen: uint32) =
        let seq = addRing OP_HOST_COPY_SURFACE srcSurfaceId dstSurfaceId (encodeCopySurfacePayload srcOff dstOff byteLen)
        add (EvRingComplete (seq, COMP_OK, uint64 byteLen))

    member _.SubmitShaderLibrary(libId: uint32, blob: byte[]) =
        let fmt = detectShaderFormat blob
        let seq = addRing OP_SUBMIT_SHADER_LIB libId 0u blob
        add (EvShaderBlob (libId, fmt, blob))
        add (EvRingComplete (seq, COMP_OK, uint64 libId))

    member _.CreateContext(contextId: uint32, flags: uint32) =
        let seq = addRing OP_CREATE_CONTEXT contextId flags [||]
        add (EvRingComplete (seq, COMP_OK, uint64 contextId))

    member _.DestroyContext(contextId: uint32) =
        let seq = addRing OP_DESTROY_CONTEXT contextId 0u [||]
        add (EvRingComplete (seq, COMP_OK, 0UL))

    member _.CreateComputePipeline(pipelineId: uint32, computeLibId: uint32, ?localSize: uint32 * uint32 * uint32) =
        let p = encodeCreatePipelinePayload computeLibId 0u PVG_PIPE_COMPUTE localSize
        let seq = addRing OP_CREATE_PIPELINE pipelineId 0u p
        add (EvRingComplete (seq, COMP_OK, uint64 pipelineId))

    member _.CreateGraphicsPipeline(pipelineId: uint32, vertexLibId: uint32, fragmentLibId: uint32) =
        let p = encodeCreatePipelinePayload vertexLibId fragmentLibId PVG_PIPE_GRAPHICS Option.None
        let seq = addRing OP_CREATE_PIPELINE pipelineId 0u p
        add (EvRingComplete (seq, COMP_OK, uint64 pipelineId))

    member _.SubmitCompute(contextId: uint32, pipelineId: uint32, gridX: uint32, gridY: uint32, gridZ: uint32, bindings: PvgResourceBinding[]) =
        let p = encodeSubmitComputePayload gridX gridY gridZ bindings
        let seq = addRing OP_SUBMIT_COMPUTE contextId pipelineId p
        add (EvRingComplete (seq, COMP_OK, 0UL))

    member _.SubmitRenderPass
        (contextId: uint32, targetSurfaceId: uint32, pipelineId: uint32, vertexCount: uint32, instanceCount: uint32,
         vertexSurfaceId: uint32, clearR: float32, clearG: float32, clearB: float32, clearA: float32,
         ?bindings: PvgResourceBinding[]) =
        let bnds = defaultArg bindings [||]
        let p = encodeSubmitRenderPassPayload pipelineId vertexCount instanceCount vertexSurfaceId clearR clearG clearB clearA bnds
        let seq = addRing OP_SUBMIT_RENDER_PASS contextId targetSurfaceId p
        add (EvRingComplete (seq, COMP_OK, 0UL))

    member _.Present(surfaceId: uint32, displayId: uint32, syncToken: uint64) =
        let p = Array.zeroCreate<byte> 8
        writeU64LE p 0 syncToken
        let seq = addRing OP_PRESENT_SURFACE surfaceId displayId p
        add (EvPresent (surfaceId, displayId, syncToken))
        add (EvRingComplete (seq, COMP_OK, syncToken))

    member _.SignalFence(fenceId: uint64) =
        let p = Array.zeroCreate<byte> 8
        writeU64LE p 0 fenceId
        let seq = addRing OP_SIGNAL_FENCE (uint32 (fenceId &&& 0xFFFFFFFFUL)) (uint32 (fenceId >>> 32)) p
        add (EvFence fenceId)
        add (EvRingComplete (seq, COMP_OK, fenceId))

    member _.ToEvents() : PvgTraceEvent list =
        let mutable acc = []
        let mutable i = events.Count - 1
        while i >= 0 do
            acc <- events.[i] :: acc
            i <- i - 1
        acc

    member this.ToBytes() : byte[] =
        PvgTraceCodec.encode (this.ToEvents())

// =============================================================================
// 5. MemRegionCap-Compatible IOSurface Table & Backend Target Configuration
// =============================================================================

/// Freestanding `MemRegionCap`-compatible backing descriptor for IOSurfaces and
/// PGDevice task-memory mappings.
type PvgMemRegionCap =
    { RegionId: uint64
      GuestIpa: uint64
      ByteLength: uint64
      Flags: uint32
      Bytes: byte[] }

type PvgTargetBackend =
    /// Lower AIR -> SimtOpt -> SPIR-V (executing LIVE when `Some IGpuDevice` is provided).
    | SpirVTarget of device: IGpuDevice option
    /// Lower AIR -> SimtOpt -> bare-metal Apple Silicon AGX ISA (`G13G` M1 / `G14G` M2).
    | AgxTarget of gen: AgxGen
    /// Lower AIR -> SimtOpt -> BOTH SPIR-V (live if `Some IGpuDevice`) AND AGX ISA simultaneously!
    | DualTarget of device: IGpuDevice option * agxGen: AgxGen

type PvgCompiledKernel =
    { LibId: uint32
      Name: string
      Stage: Stage
      RawKernel: Kernel
      SimtResult: SimtOptResult
      SpirVWords: uint32[] option
      SpirVModule: GpuShaderModule option
      AgxShader: AgxCompiledShader option }

type PvgShaderLibrary =
    { LibId: uint32
      Format: PvgShaderFormat
      RawBytes: byte[]
      Kernels: PvgCompiledKernel[] }

type PvgIoSurfaceEntry =
    { Info: PvgIoSurfaceInfo
      MemCap: PvgMemRegionCap
      mutable GpuBuffer: GpuBuffer option
      mutable GpuBufferUsage: BufferUsage
      mutable GpuTexture: GpuTexture option
      mutable GpuTextureView: GpuTextureView option
      mutable DirtyHostToGpu: bool }

type PvgTaskMemEntry =
    { Map: PvgTaskMemoryMap
      MemCap: PvgMemRegionCap }

type PvgPipelineEntry =
    { PipelineId: uint32
      IsCompute: bool
      ComputeKernel: PvgCompiledKernel option
      VertexKernel: PvgCompiledKernel option
      FragmentKernel: PvgCompiledKernel option
      ComputeBgl: GpuBindGroupLayout option
      ComputePipe: GpuComputePipeline option
      RenderBgl: GpuBindGroupLayout option
      RenderPipesByFmt: Dictionary<uint32, GpuRenderPipeline>
      VertexLayout: VertexBufferLayout[] }

type PvgHostStats =
    { mutable DeviceResets: int
      mutable SurfacesCreated: int
      mutable SurfacesDestroyed: int
      mutable ActiveSurfaces: int
      mutable TaskMemsMapped: int
      mutable TaskMemsUnmapped: int
      mutable ActiveTaskMems: int
      mutable ContextsCreated: int
      mutable ContextsDestroyed: int
      mutable ShaderLibsUploaded: int
      mutable KernelsParsed: int
      mutable KernelsOptimized: int
      mutable TotalBaselineVgprs: int
      mutable TotalOptimizedVgprs: int
      mutable TotalSgprsAllocated: int
      mutable TotalConstsFolded: int
      mutable TotalDeadInstrsRemoved: int
      mutable SpirVModulesEmitted: int
      mutable AgxShadersCompiled: int
      mutable PipelinesCreated: int
      mutable ComputeDispatches: int
      mutable RenderPassesExecuted: int
      mutable SurfaceUploads: int
      mutable SurfaceCopies: int
      mutable PresentsCompleted: int
      mutable FencesCompleted: int
      mutable LastPresentedSurfaceId: uint32
      mutable LastPresentSyncToken: uint64
      mutable LastCompletedFence: uint64
      mutable FailureCount: int }

// =============================================================================
// 6. Pure-F# PvgHost Runtime (Live PvgFrontend + PVGT v1 Trace Replayer)
// =============================================================================

let private vertexAttrFormatOf (ty: Ty) : VertexFormat * uint64 =
    match ty with
    | Scalar F32 -> VertexFormat.Float32, 4UL
    | Vec (F32, 2) -> VertexFormat.Float32x2, 8UL
    | Vec (F32, 3) -> VertexFormat.Float32x3, 12UL
    | Vec (F32, 4) -> VertexFormat.Float32x4, 16UL
    | Scalar I32 -> VertexFormat.Int32, 4UL
    | Vec (I32, 2) -> VertexFormat.Int32x2, 8UL
    | Vec (I32, 3) -> VertexFormat.Int32x3, 12UL
    | Vec (I32, 4) -> VertexFormat.Int32x4, 16UL
    | Scalar U32 -> VertexFormat.Uint32, 4UL
    | Vec (U32, 2) -> VertexFormat.Uint32x2, 8UL
    | Vec (U32, 3) -> VertexFormat.Uint32x3, 12UL
    | Vec (U32, 4) -> VertexFormat.Uint32x4, 16UL
    | _ -> VertexFormat.Float32x4, 16UL

let private buildVertexLayoutFromKernel (vs: Kernel) : VertexBufferLayout[] =
    if List.isEmpty vs.Inputs then [||]
    else
        // Sort vertex inputs by shader location ascending (pure insertion sort for #if RBT cleanliness)
        let inpArr = ResizeArray<InputDecl>()
        let mutable cur = vs.Inputs
        while not (List.isEmpty cur) do
            inpArr.Add(List.head cur)
            cur <- List.tail cur
        let arr = inpArr.ToArray()
        for i = 1 to arr.Length - 1 do
            let key = arr.[i]
            let mutable j = i - 1
            while j >= 0 && arr.[j].Index > key.Index do
                arr.[j + 1] <- arr.[j]
                j <- j - 1
            arr.[j + 1] <- key
        let attrs = Array.zeroCreate<VertexAttribute> arr.Length
        let mutable off = 0UL
        for i = 0 to arr.Length - 1 do
            let fmt, sz = vertexAttrFormatOf arr.[i].Ty
            attrs.[i] <- { Format = fmt; Offset = off; ShaderLocation = uint32 arr.[i].Index }
            off <- off + sz
        [| { ArrayStride = off; StepMode = VertexStepMode.Vertex; Attributes = attrs } |]

let private buildBglEntriesForKernel (k: Kernel) (vis: ShaderStage) : BindGroupLayoutEntry[] =
    let seen = Dictionary<uint32, BindingType>()
    let order = ResizeArray<uint32>()
    let addBinding (b: uint32) (bt: BindingType) =
        if not (seen.ContainsKey b) then
            seen.[b] <- bt
            order.Add b
    let mutable uCur = k.Uniforms
    while not (List.isEmpty uCur) do
        let u = List.head uCur
        addBinding (uint32 u.Binding) BindingType.UniformBuffer
        uCur <- List.tail uCur
    let mutable bCur = k.Buffers
    while not (List.isEmpty bCur) do
        let buf = List.head bCur
        addBinding (uint32 buf.Binding) (BindingType.StorageBuffer false)
        bCur <- List.tail bCur
    // Detect separate texture+sampler bindings vs combined image-sampler bindings (matching SpirV.fs)
    let sepTex = HashSet<int>()
    let sepSmp = HashSet<int>()
    let rec scanTex (blk: Block) =
        let mutable cur = blk.Instrs
        while not (List.isEmpty cur) do
            match List.head cur with
            | Instr.SampleTextureWithSampler(_, _, tb, sb, _)
            | Instr.SampleTextureLodWithSampler(_, _, tb, sb, _, _)
            | Instr.SampleCubeWithSampler(_, _, tb, sb, _) ->
                sepTex.Add tb |> ignore
                sepSmp.Add sb |> ignore
            | Instr.If(_, t, e) -> scanTex t; scanTex e
            | Instr.Loop body -> scanTex body
            | _ -> ()
            cur <- List.tail cur
    scanTex k.Body
    let mutable tCur = k.Textures
    while not (List.isEmpty tCur) do
        let tex = List.head tCur
        let bt = if sepTex.Contains tex.Binding then BindingType.SampledTexture else BindingType.CombinedImageSampler
        addBinding (uint32 tex.Binding) bt
        tCur <- List.tail tCur
    for sb in sepSmp do
        addBinding (uint32 sb) BindingType.Sampler
    let out = Array.zeroCreate<BindGroupLayoutEntry> order.Count
    for i = 0 to order.Count - 1 do
        let b = order.[i]
        out.[i] <- { Binding = b; Visibility = vis; Type = seen.[b] }
    out

let private combineBglEntries (a: BindGroupLayoutEntry[]) (b: BindGroupLayoutEntry[]) : BindGroupLayoutEntry[] =
    let map = Dictionary<uint32, BindGroupLayoutEntry>()
    let order = ResizeArray<uint32>()
    let merge (xs: BindGroupLayoutEntry[]) =
        for e in xs do
            match map.TryGetValue e.Binding with
            | true, prev ->
                map.[e.Binding] <- { prev with Visibility = prev.Visibility ||| e.Visibility }
            | _ ->
                map.[e.Binding] <- e
                order.Add e.Binding
    merge a
    merge b
    Array.init order.Count (fun i -> map.[order.[i]])

let private parseBindingsAt (payload: byte[]) (offset: int) (count: int) : PvgResourceBinding[] =
    if count <= 0 || offset + count * 12 > payload.Length then [||]
    else
        Array.init count (fun i ->
            let o = offset + i * 12
            { Binding = readU32LE payload o
              SurfaceId = readU32LE payload (o + 4)
              AccessKind = readU32LE payload (o + 8) })

type PvgHost(target: PvgTargetBackend, ?defaultLocalSize: int * int * int, ?onFence: uint64 -> unit, ?shaderCache: Gpu.ShaderCache.ShaderCache) =
    let defLocal = defaultArg defaultLocalSize (64, 1, 1)
    let fenceHook = defaultArg onFence (fun _ -> ())
    let cache = defaultArg shaderCache (Gpu.ShaderCache.ShaderCache(256, Option.None))

    let liveDevice : IGpuDevice option =
        match target with
        | SpirVTarget dev -> dev
        | AgxTarget _ -> Option.None
        | DualTarget (dev, _) -> dev

    let emitSpirV : bool =
        match target with
        | SpirVTarget _ | DualTarget _ -> true
        | AgxTarget _ -> false

    let agxGenOpt : AgxGen option =
        match target with
        | AgxTarget g | DualTarget (_, g) -> Some g
        | SpirVTarget _ -> Option.None

    let surfaces = Dictionary<uint32, PvgIoSurfaceEntry>()
    let taskMems = Dictionary<uint64, PvgTaskMemEntry>()
    let contexts = Dictionary<uint32, uint32>()
    let libraries = Dictionary<uint32, PvgShaderLibrary>()
    let pipelines = Dictionary<uint32, PvgPipelineEntry>()
    let mutable defaultSampler : GpuSampler option = Option.None
    let mutable nextRegionId = 1UL
    let mutable lastError : string option = Option.None

    let ensureDefaultSampler (dev: IGpuDevice) : GpuSampler =
        match defaultSampler with
        | Some s -> s
        | Option.None ->
            let s =
                dev.CreateSampler {
                    AddressModeU = AddressMode.Repeat
                    AddressModeV = AddressMode.Repeat
                    AddressModeW = AddressMode.Repeat
                    MagFilter = FilterMode.Nearest
                    MinFilter = FilterMode.Nearest
                    MipmapFilter = FilterMode.Nearest
                    MaxAnisotropy = 1.0f
                    Compare = Option.None
                }
            defaultSampler <- Some s
            s

    let stats : PvgHostStats =
        { DeviceResets = 0
          SurfacesCreated = 0
          SurfacesDestroyed = 0
          ActiveSurfaces = 0
          TaskMemsMapped = 0
          TaskMemsUnmapped = 0
          ActiveTaskMems = 0
          ContextsCreated = 0
          ContextsDestroyed = 0
          ShaderLibsUploaded = 0
          KernelsParsed = 0
          KernelsOptimized = 0
          TotalBaselineVgprs = 0
          TotalOptimizedVgprs = 0
          TotalSgprsAllocated = 0
          TotalConstsFolded = 0
          TotalDeadInstrsRemoved = 0
          SpirVModulesEmitted = 0
          AgxShadersCompiled = 0
          PipelinesCreated = 0
          ComputeDispatches = 0
          RenderPassesExecuted = 0
          SurfaceUploads = 0
          SurfaceCopies = 0
          PresentsCompleted = 0
          FencesCompleted = 0
          LastPresentedSurfaceId = 0u
          LastPresentSyncToken = 0UL
          LastCompletedFence = 0UL
          FailureCount = 0 }

    let fail (msg: string) : unit =
        lastError <- Some msg
        stats.FailureCount <- stats.FailureCount + 1

    let taskMemKey (taskId: uint32) (mapId: uint32) : uint64 =
        (uint64 taskId <<< 32) ||| uint64 mapId

    let releaseSurfaceGpu (entry: PvgIoSurfaceEntry) : unit =
        match liveDevice with
        | Some dev ->
            match entry.GpuBuffer with
            | Some b -> dev.DestroyBuffer b; entry.GpuBuffer <- Option.None
            | Option.None -> ()
            match entry.GpuTextureView with
            | Some v -> dev.DestroyTextureView v; entry.GpuTextureView <- Option.None
            | Option.None -> ()
            match entry.GpuTexture with
            | Some t -> dev.DestroyTexture t; entry.GpuTexture <- Option.None
            | Option.None -> ()
        | Option.None -> ()

    let releasePipelineGpu (p: PvgPipelineEntry) : unit =
        match liveDevice with
        | Some dev ->
            match p.ComputePipe with Some cp -> dev.DestroyComputePipeline cp | Option.None -> ()
            match p.ComputeBgl with Some bgl -> dev.DestroyBindGroupLayout bgl | Option.None -> ()
            for kv in p.RenderPipesByFmt do dev.DestroyRenderPipeline kv.Value
            p.RenderPipesByFmt.Clear()
            match p.RenderBgl with Some bgl -> dev.DestroyBindGroupLayout bgl | Option.None -> ()
        | Option.None -> ()

    let releaseLibraryGpu (lib: PvgShaderLibrary) : unit =
        match liveDevice with
        | Some dev ->
            for k in lib.Kernels do
                match k.SpirVModule with Some m -> dev.DestroyShaderModule m | Option.None -> ()
        | Option.None -> ()

    let clearAll () : unit =
        for kv in pipelines do releasePipelineGpu kv.Value
        pipelines.Clear()
        for kv in libraries do releaseLibraryGpu kv.Value
        libraries.Clear()
        for kv in surfaces do releaseSurfaceGpu kv.Value
        surfaces.Clear()
        match liveDevice, defaultSampler with
        | Some dev, Some smp -> dev.DestroySampler smp; defaultSampler <- Option.None
        | _ -> ()
        taskMems.Clear()
        contexts.Clear()
        stats.ActiveSurfaces <- 0
        stats.ActiveTaskMems <- 0

    let compileKernel (libId: uint32) (rawK: Kernel) : Result<PvgCompiledKernel, string> =
        match SimtOpt.optimizeIr rawK with
        | Error e -> Error ("SimtOpt: " + e)
        | Ok simt ->
            let optK = simt.Kernel
            stats.KernelsOptimized <- stats.KernelsOptimized + 1
            stats.TotalBaselineVgprs <- stats.TotalBaselineVgprs + simt.Scalarize.BaselineVgprs
            stats.TotalOptimizedVgprs <- stats.TotalOptimizedVgprs + simt.Scalarize.OptimizedVgprs
            stats.TotalSgprsAllocated <- stats.TotalSgprsAllocated + simt.Scalarize.SgprsAllocated
            stats.TotalConstsFolded <- stats.TotalConstsFolded + simt.ConstsFolded
            stats.TotalDeadInstrsRemoved <- stats.TotalDeadInstrsRemoved + simt.DeadInstrsRemoved

            let spvRes =
                if emitSpirV then
                    let spvBytesRes =
                        cache.GetOrCompileKernel(optK, "pvg-spirv", "batch2-contract", optK.Name, fun () ->
                            match Gpu.SpirV.emit optK with
                            | Error e -> Error ("SpirV: " + e)
                            | Ok words when words.Length < 5 || words.[0] <> 0x07230203u ->
                                Error "SpirV: invalid magic"
                            | Ok words ->
                                let bs = Array.zeroCreate<byte> (words.Length * 4)
                                for wi = 0 to words.Length - 1 do writeU32LE bs (wi * 4) words.[wi]
                                Ok bs)
                    match spvBytesRes with
                    | Error e -> Error e
                    | Ok bs ->
                        let words = Array.init (bs.Length / 4) (fun wi -> readU32LE bs (wi * 4))
                        stats.SpirVModulesEmitted <- stats.SpirVModulesEmitted + 1
                        match liveDevice with
                        | Some dev ->
                            match dev.CreateShaderModule { Source = IrKernel optK; Label = "pvg_" + optK.Name } with
                            | Error e -> Error ("CreateShaderModule: " + e)
                            | Ok sm -> Ok (Some words, Some sm)
                        | Option.None -> Ok (Some words, Option.None)
                else Ok (Option.None, Option.None)

            match spvRes with
            | Error e -> Error e
            | Ok (spvWords, spvMod) ->
                let agxRes =
                    match agxGenOpt with
                    | Option.None -> Ok Option.None
                    | Some gen ->
                        match Gpu.Agx.AgxCompiler.compileKernel gen optK with
                        | Error e -> Error ("AgxCompiler: " + e)
                        | Ok agx when agx.CodeBytes.Length = 0 -> Error "AgxCompiler: empty CodeBytes"
                        | Ok agx ->
                            stats.AgxShadersCompiled <- stats.AgxShadersCompiled + 1
                            Ok (Some agx)
                match agxRes with
                | Error e -> Error e
                | Ok agxShader ->
                    Ok {
                        LibId = libId
                        Name = optK.Name
                        Stage = optK.Stage
                        RawKernel = rawK
                        SimtResult = simt
                        SpirVWords = spvWords
                        SpirVModule = spvMod
                        AgxShader = agxShader
                    }

    let parseAndCompileLibrary (libId: uint32) (fmt: PvgShaderFormat) (blob: byte[]) (localSize: int * int * int) : Result<PvgShaderLibrary, string> =
        let detected =
            match fmt with
            | UnknownShaderBinary _ -> detectShaderFormat blob
            | other -> other
        let parsed =
            match detected with
            | AppleAirMetallib -> Gpu.AirReader.parseMetallibWithLocalSize blob localSize
            | LlvmBitcode | LlvmBitcodeWrapper -> Gpu.AirReader.parseBitcodeWithLocalSize blob localSize
            | UnknownShaderBinary _ -> Gpu.AirReader.decodeAllWithLocalSize blob localSize
        match parsed with
        | Error e -> Error e
        | Ok ks ->
            let compiled = ResizeArray<PvgCompiledKernel>()
            let mutable err : string option = Option.None
            let mutable cur = ks
            while Option.isNone err && not (List.isEmpty cur) do
                let rawK = List.head cur
                stats.KernelsParsed <- stats.KernelsParsed + 1
                match compileKernel libId rawK with
                | Error e -> err <- Some e
                | Ok ck -> compiled.Add ck
                cur <- List.tail cur
            match err with
            | Some e -> Error e
            | Option.None ->
                Ok {
                    LibId = libId
                    Format = detected
                    RawBytes = copySub blob 0 blob.Length
                    Kernels = compiled.ToArray()
                }

    let ensureSurfaceGpuBuffer (dev: IGpuDevice) (entry: PvgIoSurfaceEntry) (neededUsage: BufferUsage) : GpuBuffer =
        let fullUsage =
            neededUsage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
            ||| BufferUsage.Storage ||| BufferUsage.Uniform ||| BufferUsage.Vertex ||| BufferUsage.Index
        let buf =
            match entry.GpuBuffer with
            | Some b when (entry.GpuBufferUsage &&& neededUsage) = neededUsage -> b
            | Some oldB ->
                dev.DestroyBuffer oldB
                let nb = dev.CreateBuffer { Size = uint64 (max 16 entry.MemCap.Bytes.Length); Usage = fullUsage; Label = "pvg_surf_buf" }
                entry.GpuBuffer <- Some nb
                entry.GpuBufferUsage <- fullUsage
                entry.DirtyHostToGpu <- true
                nb
            | Option.None ->
                let nb = dev.CreateBuffer { Size = uint64 (max 16 entry.MemCap.Bytes.Length); Usage = fullUsage; Label = "pvg_surf_buf" }
                entry.GpuBuffer <- Some nb
                entry.GpuBufferUsage <- fullUsage
                entry.DirtyHostToGpu <- true
                nb
        if entry.DirtyHostToGpu then
            dev.WriteBuffer(buf, 0UL, entry.MemCap.Bytes)
            entry.DirtyHostToGpu <- false
        buf

    let ensureSurfaceGpuTexture (dev: IGpuDevice) (entry: PvgIoSurfaceEntry) : GpuTexture * GpuTextureView =
        let w = max 1u entry.Info.Width
        let h = max 1u entry.Info.Height
        let t, v =
            match entry.GpuTexture, entry.GpuTextureView with
            | Some t, Some v -> t, v
            | _ ->
                let fmt = pixelFormatToGpu entry.Info.Format
                let t =
                    dev.CreateTexture {
                        Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                        Dimension = TextureDimension.D2; Format = fmt
                        Usage = TextureUsage.RenderAttachment ||| TextureUsage.TextureBinding ||| TextureUsage.CopySrc ||| TextureUsage.CopyDst
                        Label = "pvg_iosurface_tex"
                    }
                let v =
                    dev.CreateTextureView(t, {
                        Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u
                        BaseArrayLayer = 0u; ArrayLayerCount = 1u
                    })
                entry.GpuTexture <- Some t
                entry.GpuTextureView <- Some v
                t, v
        if entry.DirtyHostToGpu && entry.MemCap.Bytes.Length > 0 then
            let rowBytes = max (w * bytesPerPixel entry.Info.Format) entry.Info.BytesPerRow
            dev.WriteTexture(t, entry.MemCap.Bytes, rowBytes, w, h)
            entry.DirtyHostToGpu <- false
        t, v

    let findKernelByStage (lib: PvgShaderLibrary) (wantStage: int) : PvgCompiledKernel option =
        // wantStage: 0=Vertex, 1=Fragment, 2=Compute
        let mutable found : PvgCompiledKernel option = Option.None
        let mutable i = 0
        while i < lib.Kernels.Length && Option.isNone found do
            let k = lib.Kernels.[i]
            let ok =
                match wantStage, k.Stage with
                | 0, Stage.Vertex -> true
                | 1, Stage.Fragment -> true
                | 2, Stage.Compute _ -> true
                | _ -> false
            if ok then found <- Some k
            i <- i + 1
        found

    let handleCreatePipeline (pipelineId: uint32) (libA: uint32) (libB: uint32) (payload: byte[]) : uint32 =
        let mutable pipeKind = PVG_PIPE_AUTO
        let mutable customLocal : (int * int * int) option = Option.None
        if payload.Length >= 28 && readU32LE payload 8 = PVG_EXT_PIPELINE_MAGIC then
            pipeKind <- readU32LE payload 12
            let lx = int (readU32LE payload 16)
            let ly = int (readU32LE payload 20)
            let lz = int (readU32LE payload 24)
            if lx > 0 && ly > 0 && lz > 0 then
                customLocal <- Some (lx, ly, lz)

        match libraries.TryGetValue libA with
        | false, _ ->
            fail "CreatePipeline: unknown primary shader library"
            COMP_ERR_INVALID_HANDLE
        | true, primaryLib ->
            let isCompute =
                if pipeKind = PVG_PIPE_COMPUTE then true
                elif pipeKind = PVG_PIPE_GRAPHICS then false
                else libB = 0u && Option.isSome (findKernelByStage primaryLib 2)

            if isCompute then
                // Optionally re-parse with custom localSize if requested and different from compiled localSize
                let ckOpt =
                    match findKernelByStage primaryLib 2 with
                    | Some ck ->
                        match customLocal, ck.Stage with
                        | Some (lx, ly, lz), Stage.Compute (cx, cy, cz) when lx <> cx || ly <> cy || lz <> cz ->
                            match parseAndCompileLibrary primaryLib.LibId primaryLib.Format primaryLib.RawBytes (lx, ly, lz) with
                            | Ok rebuilt ->
                                releaseLibraryGpu primaryLib
                                libraries.[primaryLib.LibId] <- rebuilt
                                findKernelByStage rebuilt 2
                            | Error e ->
                                fail ("CreatePipeline recompile localSize: " + e)
                                Option.None
                        | _ -> Some ck
                    | Option.None -> Option.None
                match ckOpt with
                | Option.None ->
                    fail "CreatePipeline: compute kernel not found in shader library"
                    COMP_ERR_FRONTEND
                | Some ck ->
                    let bglOpt, cpOpt, okPipe =
                        match liveDevice, ck.SpirVModule with
                        | Some dev, Some sm ->
                            let entries = buildBglEntriesForKernel ck.SimtResult.Kernel ShaderStage.Compute
                            let bgl = dev.CreateBindGroupLayout { Label = "pvg_cs_bgl"; Entries = entries }
                            match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "pvg_cs_pipe" } with
                            | Ok cp -> Some bgl, Some cp, true
                            | Error e ->
                                dev.DestroyBindGroupLayout bgl
                                fail ("CreateComputePipeline: " + e)
                                Option.None, Option.None, false
                        | _ -> Option.None, Option.None, true
                    if not okPipe then COMP_ERR_FRONTEND
                    else
                        match pipelines.TryGetValue pipelineId with
                        | true, old -> releasePipelineGpu old
                        | _ -> ()
                        pipelines.[pipelineId] <-
                            { PipelineId = pipelineId
                              IsCompute = true
                              ComputeKernel = Some ck
                              VertexKernel = Option.None
                              FragmentKernel = Option.None
                              ComputeBgl = bglOpt
                              ComputePipe = cpOpt
                              RenderBgl = Option.None
                              RenderPipesByFmt = Dictionary()
                              VertexLayout = [||] }
                        stats.PipelinesCreated <- stats.PipelinesCreated + 1
                        COMP_OK
            else
                let fragLibId = if libB <> 0u then libB else libA
                match libraries.TryGetValue fragLibId with
                | false, _ ->
                    fail "CreatePipeline: unknown fragment shader library"
                    COMP_ERR_INVALID_HANDLE
                | true, fragLib ->
                    match findKernelByStage primaryLib 0, findKernelByStage fragLib 1 with
                    | Some vk, Some fk ->
                        let vLayout = buildVertexLayoutFromKernel vk.SimtResult.Kernel
                        let rBglOpt =
                            match liveDevice with
                            | Some dev ->
                                let vEntries = buildBglEntriesForKernel vk.SimtResult.Kernel ShaderStage.Vertex
                                let fEntries = buildBglEntriesForKernel fk.SimtResult.Kernel ShaderStage.Fragment
                                let combined = combineBglEntries vEntries fEntries
                                if combined.Length > 0 then
                                    Some (dev.CreateBindGroupLayout { Label = "pvg_gfx_bgl"; Entries = combined })
                                else Option.None
                            | Option.None -> Option.None
                        match pipelines.TryGetValue pipelineId with
                        | true, old -> releasePipelineGpu old
                        | _ -> ()
                        pipelines.[pipelineId] <-
                            { PipelineId = pipelineId
                              IsCompute = false
                              ComputeKernel = Option.None
                              VertexKernel = Some vk
                              FragmentKernel = Some fk
                              ComputeBgl = Option.None
                              ComputePipe = Option.None
                              RenderBgl = rBglOpt
                              RenderPipesByFmt = Dictionary()
                              VertexLayout = vLayout }
                        stats.PipelinesCreated <- stats.PipelinesCreated + 1
                        COMP_OK
                    | Option.None, _ ->
                        fail "CreatePipeline: vertex kernel not found"
                        COMP_ERR_FRONTEND
                    | _, Option.None ->
                        fail "CreatePipeline: fragment kernel not found"
                        COMP_ERR_FRONTEND

    let ensureRenderPipeline (dev: IGpuDevice) (pipe: PvgPipelineEntry) (fmt: PvgPixelFormat) : Result<GpuRenderPipeline, string> =
        let fmtKey = encodePixelFormat fmt
        match pipe.RenderPipesByFmt.TryGetValue fmtKey with
        | true, rp -> Ok rp
        | _ ->
            match pipe.VertexKernel, pipe.FragmentKernel with
            | Some vk, Some fk ->
                match vk.SpirVModule, fk.SpirVModule with
                | Some vsm, Some fsm ->
                    let bgls = match pipe.RenderBgl with Some b -> [| b |] | Option.None -> [||]
                    let desc : RenderPipelineDescriptor =
                        { BindGroupLayouts = bgls
                          VertexShader = vsm
                          VertexEntryPoint = "main"
                          VertexBuffers = pipe.VertexLayout
                          FragmentShader = Some fsm
                          FragmentEntryPoint = "main"
                          Targets = [| { Format = pixelFormatToGpu fmt; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
                          Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
                          DepthStencil = Option.None
                          Label = "pvg_gfx_pipe" }
                    match dev.CreateRenderPipeline desc with
                    | Ok rp ->
                        pipe.RenderPipesByFmt.[fmtKey] <- rp
                        Ok rp
                    | Error e -> Error e
                | _ -> Error "Render pipeline missing SPIR-V shader modules"
            | _ -> Error "Render pipeline missing vertex/fragment kernels"

    let handleSubmitCompute (pipelineId: uint32) (gridX: uint32) (gridY: uint32) (gridZ: uint32) (payload: byte[]) : uint32 =
        match pipelines.TryGetValue pipelineId with
        | false, _ ->
            fail "SubmitCompute: unknown pipeline"
            COMP_ERR_INVALID_HANDLE
        | true, pipe when not pipe.IsCompute ->
            fail "SubmitCompute: pipeline is not compute"
            COMP_ERR_INVALID_OP
        | true, pipe ->
            let bindings =
                if payload.Length >= 20 && readU32LE payload 12 = PVG_EXT_COMPUTE_MAGIC then
                    let cnt = int (readU32LE payload 16)
                    parseBindingsAt payload 20 cnt
                else [||]
            match liveDevice, pipe.ComputePipe, pipe.ComputeBgl with
            | Some dev, Some cp, Some bgl ->
                let bgEntries = ResizeArray<BindGroupEntry>()
                let readbackSurfaces = ResizeArray<PvgIoSurfaceEntry * GpuBuffer>()
                let mutable ok = true
                let mutable i = 0
                while ok && i < bindings.Length do
                    let b = bindings.[i]
                    match surfaces.TryGetValue b.SurfaceId with
                    | false, _ ->
                        fail "SubmitCompute: bound IOSurface not found"
                        ok <- false
                    | true, surf ->
                        let usage =
                            if b.AccessKind = PVG_BIND_UNIFORM then BufferUsage.Uniform
                            else BufferUsage.Storage
                        let gb = ensureSurfaceGpuBuffer dev surf usage
                        let sz = uint64 (max 16 surf.MemCap.Bytes.Length)
                        bgEntries.Add { Binding = b.Binding; Resource = BufferBinding (gb, 0UL, sz) }
                        if b.AccessKind = PVG_BIND_STORAGE_RW then
                            readbackSurfaces.Add(surf, gb)
                    i <- i + 1
                if not ok then COMP_ERR_INVALID_HANDLE
                else
                    let bg = dev.CreateBindGroup { Layout = bgl; Entries = bgEntries.ToArray(); Label = "pvg_cs_bg" }
                    let enc = dev.CreateCommandEncoder()
                    let pass = enc.BeginComputePass("pvg_compute")
                    pass.SetPipeline cp
                    if bgEntries.Count > 0 then pass.SetBindGroup(0u, bg)
                    pass.DispatchWorkgroups(max 1u gridX, max 1u gridY, max 1u gridZ)
                    pass.End()
                    let fence = dev.Submit [| enc.Finish() |]
                    let waited = dev.WaitFence(fence, 5_000_000_000UL)
                    dev.DestroyBindGroup bg
                    if not waited then
                        fail "SubmitCompute: GPU fence wait timed out"
                        COMP_ERR_FRONTEND
                    else
                        for (surf, gb) in readbackSurfaces do
                            dev.ReadBuffer(gb, 0UL, surf.MemCap.Bytes)
                            surf.DirtyHostToGpu <- false
                        stats.ComputeDispatches <- stats.ComputeDispatches + 1
                        COMP_OK
            | _ ->
                // Headless / AgxTarget / SpirV-offline mode: pipeline & shaders already lowered & verified
                stats.ComputeDispatches <- stats.ComputeDispatches + 1
                COMP_OK

    let handleSubmitRenderPass (targetSurfaceId: uint32) (pipelineId: uint32) (vertexCount: uint32) (instanceCount: uint32) (payload: byte[]) : uint32 =
        match surfaces.TryGetValue targetSurfaceId, pipelines.TryGetValue pipelineId with
        | (false, _), _ ->
            fail "SubmitRenderPass: target IOSurface not found"
            COMP_ERR_INVALID_HANDLE
        | _, (false, _) ->
            fail "SubmitRenderPass: pipeline not found"
            COMP_ERR_INVALID_HANDLE
        | (true, _), (true, pipe) when pipe.IsCompute ->
            fail "SubmitRenderPass: pipeline is compute, not graphics"
            COMP_ERR_INVALID_OP
        | (true, targetSurf), (true, pipe) ->
            let mutable vertexSurfId = 0u
            let mutable clearR = 0.0f
            let mutable clearG = 0.0f
            let mutable clearB = 0.0f
            let mutable clearA = 1.0f
            let mutable bindings : PvgResourceBinding[] = [||]
            let mutable indexSurfId = 0u
            let mutable indexFmt = IndexFormat.Uint32
            let mutable indexByteOff = 0UL
            let mutable firstIndex = 0u
            if payload.Length >= 40 && readU32LE payload 12 = PVG_EXT_RENDER_MAGIC then
                vertexSurfId <- readU32LE payload 16
                clearR <- readF32LE payload 20
                clearG <- readF32LE payload 24
                clearB <- readF32LE payload 28
                clearA <- readF32LE payload 32
                let bCnt = int (readU32LE payload 36)
                bindings <- parseBindingsAt payload 40 bCnt
                let idxOff = 40 + bCnt * 12
                if payload.Length >= idxOff + 20 && readU32LE payload idxOff = PVG_EXT_INDEX_MAGIC then
                    indexSurfId <- readU32LE payload (idxOff + 4)
                    indexFmt <- if readU32LE payload (idxOff + 8) = 0u then IndexFormat.Uint16 else IndexFormat.Uint32
                    indexByteOff <- uint64 (readU32LE payload (idxOff + 12))
                    firstIndex <- readU32LE payload (idxOff + 16)

            match liveDevice with
            | Some dev ->
                match ensureRenderPipeline dev pipe targetSurf.Info.Format with
                | Error e ->
                    fail ("SubmitRenderPass pipeline: " + e)
                    COMP_ERR_FRONTEND
                | Ok rp ->
                    let tex, view = ensureSurfaceGpuTexture dev targetSurf
                    let vbOpt, vbOk =
                        if vertexSurfId = 0u then Option.None, true
                        else
                            match surfaces.TryGetValue vertexSurfId with
                            | false, _ ->
                                fail "SubmitRenderPass: vertex IOSurface not found"
                                Option.None, false
                            | true, vSurf ->
                                Some (ensureSurfaceGpuBuffer dev vSurf BufferUsage.Vertex), true
                    let ibOpt, ibOk =
                        if indexSurfId = 0u then Option.None, true
                        else
                            match surfaces.TryGetValue indexSurfId with
                            | false, _ ->
                                fail "SubmitRenderPass: index IOSurface not found"
                                Option.None, false
                            | true, iSurf ->
                                Some (ensureSurfaceGpuBuffer dev iSurf BufferUsage.Index), true
                    if not vbOk || not ibOk then COMP_ERR_INVALID_HANDLE
                    else
                        let sampledTexs = ResizeArray<GpuTexture>()
                        let bgOpt, bgOk =
                            match pipe.RenderBgl with
                            | Some bgl when bindings.Length > 0 ->
                                let vEntries =
                                    match pipe.VertexKernel with
                                    | Some vk -> buildBglEntriesForKernel vk.SimtResult.Kernel ShaderStage.Vertex
                                    | Option.None -> [||]
                                let fEntries =
                                    match pipe.FragmentKernel with
                                    | Some fk -> buildBglEntriesForKernel fk.SimtResult.Kernel ShaderStage.Fragment
                                    | Option.None -> [||]
                                let bglEntries = combineBglEntries vEntries fEntries
                                let expectedType (slot: uint32) =
                                    let mutable found : BindingType option = Option.None
                                    for e in bglEntries do if e.Binding = slot then found <- Some e.Type
                                    found
                                let bgEntries = ResizeArray<BindGroupEntry>()
                                let boundSlots = HashSet<uint32>()
                                let mutable ok = true
                                let mutable i = 0
                                while ok && i < bindings.Length do
                                    let b = bindings.[i]
                                    if b.AccessKind = PVG_BIND_SAMPLER then
                                        let smp = ensureDefaultSampler dev
                                        bgEntries.Add { Binding = b.Binding; Resource = SamplerBinding smp }
                                        boundSlots.Add b.Binding |> ignore
                                    else
                                        match surfaces.TryGetValue b.SurfaceId with
                                        | false, _ ->
                                            fail "SubmitRenderPass: bound IOSurface not found"
                                            ok <- false
                                        | true, s ->
                                            if b.AccessKind = PVG_BIND_SAMPLED_TEXTURE then
                                                let st, sv = ensureSurfaceGpuTexture dev s
                                                sampledTexs.Add st
                                                match expectedType b.Binding with
                                                | Some BindingType.SampledTexture ->
                                                    bgEntries.Add { Binding = b.Binding; Resource = TextureViewBinding sv }
                                                | _ ->
                                                    let smp = ensureDefaultSampler dev
                                                    bgEntries.Add { Binding = b.Binding; Resource = CombinedImageSamplerBinding (sv, smp) }
                                            else
                                                let u = if b.AccessKind = PVG_BIND_UNIFORM then BufferUsage.Uniform else BufferUsage.Storage
                                                let gb = ensureSurfaceGpuBuffer dev s u
                                                bgEntries.Add { Binding = b.Binding; Resource = BufferBinding (gb, 0UL, uint64 (max 16 s.MemCap.Bytes.Length)) }
                                            boundSlots.Add b.Binding |> ignore
                                    i <- i + 1
                                for e in bglEntries do
                                    if e.Type = BindingType.Sampler && not (boundSlots.Contains e.Binding) then
                                        let smp = ensureDefaultSampler dev
                                        bgEntries.Add { Binding = e.Binding; Resource = SamplerBinding smp }
                                        boundSlots.Add e.Binding |> ignore
                                if ok then Some (dev.CreateBindGroup { Layout = bgl; Entries = bgEntries.ToArray(); Label = "pvg_gfx_bg" }), true
                                else Option.None, false
                            | _ -> Option.None, true
                        if not bgOk then COMP_ERR_INVALID_HANDLE
                        else
                            let w = max 1u targetSurf.Info.Width
                            let h = max 1u targetSurf.Info.Height
                            let bpp = bytesPerPixel targetSurf.Info.Format
                            let stride = max (w * bpp) targetSurf.Info.BytesPerRow
                            let rbSize = uint64 stride * uint64 h
                            let readbackBuf =
                                dev.CreateBuffer { Size = max 16UL rbSize; Usage = BufferUsage.CopyDst ||| BufferUsage.CopySrc; Label = "pvg_rt_readback" }
                            let enc = dev.CreateCommandEncoder()
                            for st in sampledTexs do
                                enc.PrepareSampledTexture st
                            let pass =
                                enc.BeginRenderPass {
                                    ColorAttachments =
                                        [| { View = view
                                             LoadOp = LoadOp.Clear
                                             StoreOp = StoreOp.Store
                                             ClearValue = { R = clearR; G = clearG; B = clearB; A = clearA } } |]
                                    DepthStencilAttachment = Option.None
                                    Label = "pvg_render"
                                }
                            pass.SetPipeline rp
                            match bgOpt with Some bg -> pass.SetBindGroup(0u, bg) | Option.None -> ()
                            match vbOpt with Some vb -> pass.SetVertexBuffer(0u, vb, 0UL) | Option.None -> ()
                            pass.SetViewport(0.0f, 0.0f, float32 w, float32 h, 0.0f, 1.0f)
                            pass.SetScissorRect(0u, 0u, w, h)
                            match ibOpt with
                            | Some ib ->
                                pass.SetIndexBuffer(ib, indexFmt, indexByteOff)
                                pass.DrawIndexed(vertexCount, max 1u instanceCount, firstIndex, 0, 0u)
                            | Option.None ->
                                pass.Draw(vertexCount, max 1u instanceCount, 0u, 0u)
                            pass.End()
                            enc.CopyTextureToBuffer(tex, 0u, 0u, w, h, readbackBuf, 0UL, stride)
                            let fence = dev.Submit [| enc.Finish() |]
                            let waited = dev.WaitFence(fence, 5_000_000_000UL)
                            match bgOpt with Some bg -> dev.DestroyBindGroup bg | Option.None -> ()
                            if not waited then
                                dev.DestroyBuffer readbackBuf
                                fail "SubmitRenderPass: GPU fence wait timed out"
                                COMP_ERR_FRONTEND
                            else
                                let copyLen = min (int rbSize) targetSurf.MemCap.Bytes.Length
                                let tmp = Array.zeroCreate<byte> copyLen
                                dev.ReadBuffer(readbackBuf, 0UL, tmp)
                                copyBytes tmp 0 targetSurf.MemCap.Bytes 0 copyLen
                                targetSurf.DirtyHostToGpu <- false
                                dev.DestroyBuffer readbackBuf
                                stats.RenderPassesExecuted <- stats.RenderPassesExecuted + 1
                                COMP_OK
            | Option.None ->
                stats.RenderPassesExecuted <- stats.RenderPassesExecuted + 1
                COMP_OK

    let handleVendorCommand (opcode: uint32) (arg0: uint32) (arg1: uint32) (payload: byte[]) : uint32 =
        if opcode = OP_HOST_UPLOAD_SURFACE then
            match surfaces.TryGetValue arg0 with
            | false, _ ->
                fail "OP_HOST_UPLOAD_SURFACE: unknown IOSurface"
                COMP_ERR_INVALID_HANDLE
            | true, surf ->
                let off = int arg1
                if off < 0 || off + payload.Length > surf.MemCap.Bytes.Length then
                    fail "OP_HOST_UPLOAD_SURFACE: write out of IOSurface bounds"
                    COMP_ERR_DMA
                else
                    copyBytes payload 0 surf.MemCap.Bytes off payload.Length
                    surf.DirtyHostToGpu <- true
                    stats.SurfaceUploads <- stats.SurfaceUploads + 1
                    COMP_OK
        elif opcode = OP_HOST_COPY_SURFACE then
            match surfaces.TryGetValue arg0, surfaces.TryGetValue arg1 with
            | (true, srcS), (true, dstS) ->
                let srcOff, dstOff, copyLen =
                    if payload.Length >= 12 then
                        int (readU32LE payload 0), int (readU32LE payload 4), int (readU32LE payload 8)
                    else
                        0, 0, min srcS.MemCap.Bytes.Length dstS.MemCap.Bytes.Length
                if srcOff < 0 || dstOff < 0 || copyLen < 0
                   || srcOff + copyLen > srcS.MemCap.Bytes.Length
                   || dstOff + copyLen > dstS.MemCap.Bytes.Length then
                    fail "OP_HOST_COPY_SURFACE: copy out of bounds"
                    COMP_ERR_DMA
                else
                    copyBytes srcS.MemCap.Bytes srcOff dstS.MemCap.Bytes dstOff copyLen
                    dstS.DirtyHostToGpu <- true
                    stats.SurfaceCopies <- stats.SurfaceCopies + 1
                    COMP_OK
            | _ ->
                fail "OP_HOST_COPY_SURFACE: unknown IOSurface"
                COMP_ERR_INVALID_HANDLE
        else
            COMP_OK

    // ---- Live PvgFrontend Callback Implementations -------------------------

    member _.OnDeviceReset() : unit =
        clearAll ()
        stats.DeviceResets <- stats.DeviceResets + 1

    member _.OnCreateIoSurface(info: PvgIoSurfaceInfo) : bool =
        if surfaces.Count >= PVG_MAX_SURFACES || surfaces.ContainsKey info.SurfaceId then
            fail "OnCreateIoSurface: table full or duplicate SurfaceId"
            false
        else
            let rowBytes =
                let minRow = info.Width * bytesPerPixel info.Format
                if info.BytesPerRow >= minRow then info.BytesPerRow else minRow
            let imageBytes = uint64 rowBytes * uint64 (max 1u info.Height)
            let allocBytes = max 16 (int (max info.BackingBytes imageBytes))
            let rid = nextRegionId
            nextRegionId <- nextRegionId + 1UL
            let memCap : PvgMemRegionCap =
                { RegionId = rid
                  GuestIpa = info.BackingIpa
                  ByteLength = uint64 allocBytes
                  Flags = 0u
                  Bytes = Array.zeroCreate<byte> allocBytes }
            let entry : PvgIoSurfaceEntry =
                { Info = { info with BytesPerRow = rowBytes; BackingBytes = uint64 allocBytes }
                  MemCap = memCap
                  GpuBuffer = Option.None
                  GpuBufferUsage = BufferUsage.None
                  GpuTexture = Option.None
                  GpuTextureView = Option.None
                  DirtyHostToGpu = false }
            surfaces.[info.SurfaceId] <- entry
            stats.SurfacesCreated <- stats.SurfacesCreated + 1
            stats.ActiveSurfaces <- surfaces.Count
            true

    member _.OnDestroyIoSurface(surfaceId: uint32) : unit =
        match surfaces.TryGetValue surfaceId with
        | true, entry ->
            releaseSurfaceGpu entry
            surfaces.Remove surfaceId |> ignore
            stats.SurfacesDestroyed <- stats.SurfacesDestroyed + 1
            stats.ActiveSurfaces <- surfaces.Count
        | _ -> ()

    member _.OnMapTaskMemory(tm: PvgTaskMemoryMap) : bool =
        let key = taskMemKey tm.TaskId tm.MapId
        if taskMems.Count >= PVG_MAX_TASKMEMS || taskMems.ContainsKey key then
            fail "OnMapTaskMemory: table full or duplicate mapping"
            false
        else
            let rid = nextRegionId
            nextRegionId <- nextRegionId + 1UL
            let sz = max 16 (min 16777216 (int tm.Length))
            let memCap : PvgMemRegionCap =
                { RegionId = rid
                  GuestIpa = tm.GuestIpa
                  ByteLength = tm.Length
                  Flags = tm.Flags
                  Bytes = Array.zeroCreate<byte> sz }
            taskMems.[key] <- { Map = tm; MemCap = memCap }
            stats.TaskMemsMapped <- stats.TaskMemsMapped + 1
            stats.ActiveTaskMems <- taskMems.Count
            true

    member _.OnUnmapTaskMemory(taskId: uint32, mapId: uint32) : unit =
        let key = taskMemKey taskId mapId
        if taskMems.Remove key then
            stats.TaskMemsUnmapped <- stats.TaskMemsUnmapped + 1
            stats.ActiveTaskMems <- taskMems.Count

    member _.OnShaderBlob(libId: uint32, fmt: PvgShaderFormat, blob: byte[]) : bool =
        match parseAndCompileLibrary libId fmt blob defLocal with
        | Error e ->
            fail ("OnShaderBlob: " + e)
            false
        | Ok lib ->
            match libraries.TryGetValue libId with
            | true, old -> releaseLibraryGpu old
            | _ -> ()
            libraries.[libId] <- lib
            stats.ShaderLibsUploaded <- stats.ShaderLibsUploaded + 1
            true

    member _.OnCommand(_seqId: uint32, cmd: PvgCommandKind, payload: byte[]) : uint32 =
        match cmd with
        | CmdNop -> COMP_OK
        | CmdCreateContext (cid, flags) ->
            contexts.[cid] <- flags
            stats.ContextsCreated <- stats.ContextsCreated + 1
            COMP_OK
        | CmdDestroyContext cid ->
            if contexts.Remove cid then
                stats.ContextsDestroyed <- stats.ContextsDestroyed + 1
                COMP_OK
            else COMP_ERR_INVALID_HANDLE
        | CmdCreatePipeline (pid, libA, libB) ->
            handleCreatePipeline pid libA libB payload
        | CmdSubmitCompute (_ctxId, pid, gx, gy, gz) ->
            handleSubmitCompute pid gx gy gz payload
        | CmdSubmitRenderPass (_ctxId, targetSid, pid, vc, ic) ->
            handleSubmitRenderPass targetSid pid vc ic payload
        | CmdRawVendor (opc, a0, a1) ->
            handleVendorCommand opc a0 a1 payload
        | _ -> COMP_OK

    member _.OnPresent(surfaceId: uint32, _displayId: uint32, syncToken: uint64) : unit =
        if surfaces.ContainsKey surfaceId then
            stats.PresentsCompleted <- stats.PresentsCompleted + 1
            stats.LastPresentedSurfaceId <- surfaceId
            stats.LastPresentSyncToken <- syncToken
        else
            fail "OnPresent: unknown IOSurface"

    member _.OnFenceCompleted(fenceId: uint64) : unit =
        stats.LastCompletedFence <- fenceId
        stats.FencesCompleted <- stats.FencesCompleted + 1
        fenceHook fenceId

    /// Export the live `PvgFrontend` callback record matching `os/pvg_mmio.fs` identically!
    member this.AsFrontend() : PvgFrontend =
        { OnDeviceReset = fun () -> this.OnDeviceReset()
          OnCreateIoSurface = fun info -> this.OnCreateIoSurface info
          OnDestroyIoSurface = fun sid -> this.OnDestroyIoSurface sid
          OnMapTaskMemory = fun tm -> this.OnMapTaskMemory tm
          OnUnmapTaskMemory = fun tid mid -> this.OnUnmapTaskMemory(tid, mid)
          OnShaderBlob = fun libId fmt blob -> this.OnShaderBlob(libId, fmt, blob)
          OnCommand = fun seqId cmd payload -> this.OnCommand(seqId, cmd, payload)
          OnPresent = fun sid disp tok -> this.OnPresent(sid, disp, tok)
          OnFenceCompleted = fun fid -> this.OnFenceCompleted fid }

    /// Replay decoded `PvgTraceEvent list` identically to `os/pvg_mmio.fs` `PvgReplayer.replayEvents`.
    member this.ReplayEvents(events: PvgTraceEvent list) : PvgReplayReport =
        let frontend = this.AsFrontend()
        let mutable total = 0
        let mutable mmioRd = 0
        let mutable mmioWr = 0
        let mutable ringSub = 0
        let mutable surfNew = 0
        let mutable surfDel = 0
        let mutable tmMap = 0
        let mutable tmUnmap = 0
        let mutable shaders = 0
        let mutable cmds = 0
        let mutable presents = 0
        let mutable fences = 0
        let mutable resets = 0
        let mutable failures = 0

        let mutable cur = events
        while not (List.isEmpty cur) do
            let ev = List.head cur
            total <- total + 1
            match ev.Payload with
            | EvMmioRead _ -> mmioRd <- mmioRd + 1
            | EvMmioWrite _ -> mmioWr <- mmioWr + 1
            | EvDeviceReset ->
                resets <- resets + 1
                frontend.OnDeviceReset ()
            | EvIoSurfaceCreate info ->
                surfNew <- surfNew + 1
                if not (frontend.OnCreateIoSurface info) then failures <- failures + 1
            | EvIoSurfaceDestroy sid ->
                surfDel <- surfDel + 1
                frontend.OnDestroyIoSurface sid
            | EvTaskMemMap tm ->
                tmMap <- tmMap + 1
                if not (frontend.OnMapTaskMemory tm) then failures <- failures + 1
            | EvTaskMemUnmap (tid, mid) ->
                tmUnmap <- tmUnmap + 1
                frontend.OnUnmapTaskMemory tid mid
            | EvShaderBlob (libId, fmt, blob) ->
                shaders <- shaders + 1
                if not (frontend.OnShaderBlob libId fmt blob) then failures <- failures + 1
            | EvPresent (sid, dispId, token) ->
                presents <- presents + 1
                frontend.OnPresent sid dispId token
            | EvFence fid ->
                fences <- fences + 1
                frontend.OnFenceCompleted fid
            | EvRingSubmit (seqId, opcode, arg0, arg1, _, _, payload) ->
                ringSub <- ringSub + 1
                match decodeRingCommand opcode arg0 arg1 payload with
                | Some (CmdCreateIoSurface _)
                | Some (CmdDestroyIoSurface _)
                | Some (CmdMapTaskMemory _)
                | Some (CmdUnmapTaskMemory _)
                | Some (CmdSubmitShaderLibrary _)
                | Some (CmdPresentSurface _)
                | Some (CmdSignalFence _)
                | Option.None -> ()
                | Some cmd ->
                    cmds <- cmds + 1
                    if frontend.OnCommand seqId cmd payload <> COMP_OK then
                        failures <- failures + 1
            | EvRingComplete _
            | EvIrqAssert _ -> ()
            cur <- List.tail cur

        { TotalEvents = total
          MmioReads = mmioRd
          MmioWrites = mmioWr
          RingSubmits = ringSub
          SurfacesCreated = surfNew
          SurfacesDestroyed = surfDel
          TaskMemsMapped = tmMap
          TaskMemsUnmapped = tmUnmap
          ShadersReplayed = shaders
          CommandsReplayed = cmds
          PresentsReplayed = presents
          FencesReplayed = fences
          DeviceResets = resets
          FrontendFailures = failures }

    /// Decode and deterministically replay a binary `PVGT` v1 trace blob.
    member this.ReplayTrace(traceBytes: byte[]) : PvgTraceResult<PvgReplayReport> =
        match PvgTraceCodec.decode traceBytes with
        | TraceErr e -> TraceErr e
        | TraceOk events -> TraceOk (this.ReplayEvents events)

    // ---- Surface & Introspection Accessors ---------------------------------

    member _.TryGetSurface(surfaceId: uint32) : PvgIoSurfaceEntry option =
        match surfaces.TryGetValue surfaceId with
        | true, s -> Some s
        | _ -> Option.None

    member _.ReadSurfaceBytes(surfaceId: uint32) : byte[] option =
        match surfaces.TryGetValue surfaceId with
        | true, s -> Some (copySub s.MemCap.Bytes 0 s.MemCap.Bytes.Length)
        | _ -> Option.None

    member _.WriteSurfaceBytes(surfaceId: uint32, offset: int, data: byte[]) : bool =
        match surfaces.TryGetValue surfaceId with
        | true, s when offset >= 0 && offset + data.Length <= s.MemCap.Bytes.Length ->
            copyBytes data 0 s.MemCap.Bytes offset data.Length
            s.DirtyHostToGpu <- true
            true
        | _ -> false

    member _.TryGetTaskMem(taskId: uint32, mapId: uint32) : PvgTaskMemEntry option =
        match taskMems.TryGetValue (taskMemKey taskId mapId) with
        | true, m -> Some m
        | _ -> Option.None

    member _.TryGetLibrary(libId: uint32) : PvgShaderLibrary option =
        match libraries.TryGetValue libId with
        | true, l -> Some l
        | _ -> Option.None

    member _.GetAllCompiledKernels() : PvgCompiledKernel[] =
        let out = ResizeArray<PvgCompiledKernel>()
        for kv in libraries do
            for k in kv.Value.Kernels do
                out.Add k
        out.ToArray()

    member _.Stats : PvgHostStats = stats
    member _.ShaderCache : Gpu.ShaderCache.ShaderCache = cache
    member _.LastError : string option = lastError

    interface IDisposable with
        member _.Dispose() = clearAll ()
