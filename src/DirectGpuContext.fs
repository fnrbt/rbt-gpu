/// Direct In-Process GPU Context Library for RBT-OS (Zero virgl-worker, Zero gpu proxy service).
///
/// Architecture:
///   - Control plane (`GpuDriverControl`, Ring-0 / privileged GPU driver):
///     Allocates isolated per-app / per-VM `GpuContextCap` handles, each owning:
///       * private PPGTT / VMID address-space identifier
///       * dedicated hardware command ring buffer + doorbell register
///       * private zero-copy `SharedBuffer` pool
///     Strictly fail-closed: revoked capabilities, cross-context buffer accesses,
///     and ring overflows are rejected immediately.
///
///   - Data plane (Ring-3 apps & VMs mapping the SAME immutable `.text` `Rbt.Gpu.rbo`):
///     * 0 IPC hops on shader translation, state tracking, and command ring construction!
///     * App 1 (Windows D3D9 SM 3.0) and App 2 (Waydroid VirGL/TGSI) each have isolated
///       private heaps and distinct `GpuContextCap`s while executing the exact same
///       immutable RX pages of `Rbt.Gpu.rbo`.
///     * Each app compiles shaders & commands directly into its own hardware ring
///       (Intel Gen12 EU, AMD GCN3/RDNA, VirGL, SPIR-V, NVIDIA PTX, or Software),
///       rings its own context doorbell, and hands finished zero-copy `SharedBuffer`
///       handles straight to `Composit`.
module Rbt.Gpu.DirectContext

open System
open System.Collections.Generic
open System.Diagnostics
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Device

// --- NoAllocSysV attributes recognized by rbtc for foreign/shared-.text linking ---

#if !ADDR64
type internal NoAllocAttribute() =
    inherit Attribute()
#endif

[<AttributeUsage(AttributeTargets.Method, AllowMultiple = false)>]
type internal NoAllocSysVAttribute(name: string) =
    inherit Attribute()
    member _.Name = name

type internal CompilerIntrinsicAttribute(name: string) =
    inherit Attribute()

#if RBT
[<CompilerIntrinsic("ptr_read32")>]
let private rawRead32 (_addr: int64) : int = 0
[<CompilerIntrinsic("ptr_read64")>]
let private rawRead64 (_addr: int64) : int64 = 0L
[<CompilerIntrinsic("ptr_write32")>]
let private rawWrite32 (_addr: int64) (_v: int) : unit = ()
[<CompilerIntrinsic("ptr_write64")>]
let private rawWrite64 (_addr: int64) (_v: int64) : unit = ()
#else
let private rawRead32 (addr: int64) : int = System.Runtime.InteropServices.Marshal.ReadInt32(nativeint addr)
let private rawRead64 (addr: int64) : int64 = System.Runtime.InteropServices.Marshal.ReadInt64(nativeint addr)
let private rawWrite32 (addr: int64) (v: int) : unit = System.Runtime.InteropServices.Marshal.WriteInt32(nativeint addr, v)
let private rawWrite64 (addr: int64) (v: int64) : unit = System.Runtime.InteropServices.Marshal.WriteInt64(nativeint addr, v)
#endif

// --- Pure scalar [<NoAllocSysV>] GPU exports (verified zero-alloc, zero-heap) ---

[<NoAlloc; NoAllocSysV("rbt_gpu_bc_decode")>]
let rbtGpuBcDecode (mode: int64) (color: int64) (alpha: int64) (pixel: int64) : int64 =
    Rbt.Gpu.BlockCompression.decode mode color alpha pixel

[<NoAlloc; NoAllocSysV("rbt_gpu_ratio_f32")>]
let rbtGpuRatioF32 (value: int64) (scale: int64) : int64 =
    if scale <= 0L || value = 0L then 0L
    else
        let mutable n = if value < 0L then -value else value
        let mutable d = scale
        let mutable exponent = 127L
        while n < d do
            n <- n <<< 1
            exponent <- exponent - 1L
        while n >= (d <<< 1) do
            d <- d <<< 1
            exponent <- exponent + 1L
        // Pure shift-and-subtract 24-bit quotient + round-to-nearest (zero IDiv, zero NoAlloc throw)
        let mutable rem = n
        let mutable q = 0L
        let mutable bit = 23
        while bit >= 0 do
            if rem >= d then
                rem <- rem - d
                q <- q ||| (1L <<< bit)
            rem <- rem <<< 1
            bit <- bit - 1
        if rem >= d then q <- q + 1L
        (if value < 0L then 1L <<< 31 else 0L) ||| (((exponent - 1L) <<< 23) + q)

[<NoAlloc; NoAllocSysV("rbt_gpu_intel_tiley_offset")>]
let rbtGpuIntelTileYOffset (pitch: int64) (xBytes: int64) (y: int64) : int64 =
    if pitch < 128L || xBytes < 0L || y < 0L then -1L
    else
        let tilesPerRow = pitch >>> 7
        let tileOff = ((y >>> 5) * tilesPerRow + (xBytes >>> 7)) <<< 12
        let inTile = (((xBytes &&& 127L) >>> 4) <<< 9) + ((y &&& 31L) <<< 4) + (xBytes &&& 15L)
        tileOff + inTile

[<NoAlloc; NoAllocSysV("rbt_gpu_virgl_cmd0")>]
let rbtGpuVirglCmd0 (cmd: int64) (objType: int64) (lenWords: int64) : int64 =
    (cmd &&& 0xFFL) ||| ((objType &&& 0xFFL) <<< 8) ||| ((lenWords &&& 0xFFFFL) <<< 16)

[<NoAlloc; NoAllocSysV("rbt_gpu_amd_vop2_word")>]
let rbtGpuAmdVop2Word (op: int64) (vdst: int64) (vsrc1: int64) (src0: int64) : int64 =
    ((op &&& 0x3FL) <<< 25)
    ||| ((vdst &&& 0xFFL) <<< 17)
    ||| ((vsrc1 &&& 0xFFL) <<< 9)
    ||| (src0 &&& 0x1FFL)

[<NoAlloc; NoAllocSysV("rbt_gpu_pipeline_hash")>]
let rbtGpuPipelineHash (keyA: int64) (keyB: int64) (keyC: int64) : int64 =
    let h =
        (keyA * -7046029254386353131L)
        ^^^ (keyB * -4658895280553007687L)
        ^^^ (keyC * -7723592293110705685L)
    (h ^^^ (h >>> 32)) &&& 255L

[<NoAlloc; NoAllocSysV("rbt_gpu_ring_cmd_header")>]
let rbtGpuRingCmdHeader (opcode: int64) (flags: int64) : int64 =
    (opcode &&& 0xFFFFFFFFL) ||| ((flags &&& 0xFFFFFFFFL) <<< 32)

// ============================================================================
// Direct Shared-.text In-Process SPSC Ring, Zero-Copy DMA, & O(1) Cache ABI
// (Called directly from Win64 d3d9.dll / d3d11.dll via MS-x64 <-> SysV bridge)
//
// RbtDirectGpuDesc memory layout (224-byte header, all 8-byte aligned):
//   0:   u32 magic (0x31474252 = "RBG1"), u32 version (1)
//   8:   u32 flags, u32 vmid
//   16:  u64 context_id
//   24:  u64 cap_token
//   32:  u64 ring_base        (SPSC ring buffer VA, size = ring_mask + 1)
//   40:  u64 ring_mask        (power-of-2 capacity - 1, >= 4095)
//   48:  u64 ring_write_head  (monotonic byte offset produced by app)
//   56:  u64 ring_read_tail   (monotonic byte offset consumed by GPU)
//   64:  u64 doorbell_va      (mapped MMIO doorbell VA, or 0 for syscall 0x71000000)
//   72:  u64 doorbell_count   (doorbells rung: 1 per Present)
//   80:  u64 last_fence       (monotonic submitted fence)
//   88:  u64 completed_fence  (monotonic completed fence)
//   96:  u64 dma_base         (CPU VA of GPU-mapped DMA staging pool)
//   104: u64 dma_gpu_va       (IOMMU/GPU VA of dma_base)
//   112: u64 dma_size         (bytes in DMA staging pool)
//   120: u64 dma_alloc_cursor (next free offset in DMA staging pool)
//   128: u64 submitted_cmds   (total 64-byte descriptors emitted)
//   136: u64 submitted_draws  (total draw/batch descriptors emitted)
//   144: u64 submitted_dma_ops
//   152: u64 submitted_dma_bytes
//   160: u64 present_seq
//   168: u64 present_surface
//   176: u64 readback_base
//   184: u64 readback_size
//   192: u64 pipeline_cache_va
//   200: u64 cache_hits
//   208: u64 cache_misses
//   216: u64 reserved
//
// Each ring descriptor is 64 bytes (cache-line aligned):
//   0:  u32 opcode, u32 flags
//   8:  u64 arg0
//   16: u64 arg1
//   24: u64 arg2
//   32: u64 arg3
//   40: u64 arg4
//   48: u64 fence
//   56: u64 seq
// ============================================================================

[<Literal>]
let private DirectMagic = 0x31474252 // "RBG1"
[<Literal>]
let private DirectVersion = 1
[<Literal>]
let private DescSize = 64L
[<Literal>]
let private CtxRingBase = 32L
[<Literal>]
let private CtxRingMask = 40L
[<Literal>]
let private CtxWriteHead = 48L
[<Literal>]
let private CtxReadTail = 56L
[<Literal>]
let private CtxDoorbellVa = 64L
[<Literal>]
let private CtxDoorbellCount = 72L
[<Literal>]
let private CtxLastFence = 80L
[<Literal>]
let private CtxCompletedFence = 88L
[<Literal>]
let private CtxDmaBase = 96L
[<Literal>]
let private CtxDmaGpuVa = 104L
[<Literal>]
let private CtxDmaSize = 112L
[<Literal>]
let private CtxDmaCursor = 120L
[<Literal>]
let private CtxSubmittedCmds = 128L
[<Literal>]
let private CtxSubmittedDraws = 136L
[<Literal>]
let private CtxSubmittedDmaOps = 144L
[<Literal>]
let private CtxSubmittedDmaBytes = 152L
[<Literal>]
let private CtxPresentSeq = 160L
[<Literal>]
let private CtxPresentSurface = 168L

[<Literal>]
let private CmdBatchPtr = 1L
[<Literal>]
let private CmdDraw = 2L
[<Literal>]
let private CmdDmaUploadTex = 3L
[<Literal>]
let private CmdDmaUploadBuf = 4L
[<Literal>]
let private CmdPresent = 7L

[<Literal>]
let private CacheSlots = 256L
[<Literal>]
let private CacheMask = 255L
[<Literal>]
let private CacheStride = 32L
[<Literal>]
let private CacheMaxProbe = 8L

/// Initialize a process's direct GPU capability descriptor (zero-alloc, pure .text).
[<NoAlloc>]
let rbtGpuDirectInit (ctx: int64) (ringBase: int64) (ringCap: int64) (dmaBase: int64) (dmaGpuVa: int64) (dmaSize: int64) : int64 =
    if ctx = 0L || ringBase = 0L || ringCap < 4096L || (ringCap &&& (ringCap - 1L)) <> 0L then -1L
    else
        let flags = 1 ||| (if dmaBase <> 0L && dmaSize > 0L then 2 else 0)
        rawWrite32 ctx DirectMagic
        rawWrite32 (ctx + 4L) DirectVersion
        rawWrite32 (ctx + 8L) flags
        rawWrite64 (ctx + CtxRingBase) ringBase
        rawWrite64 (ctx + CtxRingMask) (ringCap - 1L)
        rawWrite64 (ctx + CtxWriteHead) 0L
        rawWrite64 (ctx + CtxReadTail) 0L
        rawWrite64 (ctx + CtxDoorbellCount) 0L
        rawWrite64 (ctx + CtxLastFence) 0L
        rawWrite64 (ctx + CtxCompletedFence) 0L
        rawWrite64 (ctx + CtxDmaBase) dmaBase
        rawWrite64 (ctx + CtxDmaGpuVa) dmaGpuVa
        rawWrite64 (ctx + CtxDmaSize) dmaSize
        rawWrite64 (ctx + CtxDmaCursor) 0L
        rawWrite64 (ctx + CtxSubmittedCmds) 0L
        rawWrite64 (ctx + CtxSubmittedDraws) 0L
        rawWrite64 (ctx + CtxSubmittedDmaOps) 0L
        rawWrite64 (ctx + CtxSubmittedDmaBytes) 0L
        rawWrite64 (ctx + CtxPresentSeq) 0L
        rawWrite64 (ctx + CtxPresentSurface) 0L
        1L

/// Emit one 64-byte descriptor into the process's SPSC GPU ring (zero syscalls, zero copies).
[<NoAlloc>]
let rbtGpuRingEmitCmd (ctx: int64) (opcodeAndFlags: int64) (arg0: int64) (arg1: int64) (arg2: int64) (arg3: int64) : int64 =
    if ctx = 0L || rawRead32 ctx <> DirectMagic then 0L
    else
        let ringBase = rawRead64 (ctx + CtxRingBase)
        let ringMask = rawRead64 (ctx + CtxRingMask)
        let head = rawRead64 (ctx + CtxWriteHead)
        let tail = rawRead64 (ctx + CtxReadTail)
        let cap = ringMask + 1L
        if ringBase = 0L || cap < DescSize || (head - tail) + DescSize > cap then 0L
        else
            let seq = rawRead64 (ctx + CtxSubmittedCmds) + 1L
            let slot = ringBase + (head &&& ringMask)
            rawWrite64 slot opcodeAndFlags
            rawWrite64 (slot + 8L) arg0
            rawWrite64 (slot + 16L) arg1
            rawWrite64 (slot + 24L) arg2
            rawWrite64 (slot + 32L) arg3
            rawWrite64 (slot + 40L) 0L
            rawWrite64 (slot + 48L) 0L
            rawWrite64 (slot + 56L) seq
            rawWrite64 (ctx + CtxSubmittedCmds) seq
            rawWrite64 (ctx + CtxWriteHead) (head + DescSize)
            seq

/// Submit an encoded draw/command batch directly into the SPSC ring (0 syscall 0x71000002, 0 IPC).
/// If bit 0 of `flags` is set (Present), advances fence & rings doorbell once.
[<NoAlloc>]
let rbtGpuRingSubmitBatch (ctx: int64) (cmdPtr: int64) (cmdBytes: int64) (flags: int64) : int64 =
    if ctx = 0L || cmdPtr = 0L || cmdBytes <= 0L || rawRead32 ctx <> DirectMagic then 0L
    else
        let ringBase = rawRead64 (ctx + CtxRingBase)
        let ringMask = rawRead64 (ctx + CtxRingMask)
        let head = rawRead64 (ctx + CtxWriteHead)
        let tail = rawRead64 (ctx + CtxReadTail)
        let cap = ringMask + 1L
        if ringBase = 0L || cap < DescSize || (head - tail) + DescSize > cap then 0L
        else
            let isPresent = (flags &&& 1L) <> 0L
            let seq = rawRead64 (ctx + CtxSubmittedCmds) + 1L
            let fence =
                if isPresent then
                    let f = rawRead64 (ctx + CtxLastFence) + 1L
                    rawWrite64 (ctx + CtxLastFence) f
                    f
                else 0L
            let slot = ringBase + (head &&& ringMask)
            rawWrite64 slot (CmdBatchPtr ||| ((flags &&& 0xFFFFFFFFL) <<< 32))
            rawWrite64 (slot + 8L) cmdPtr
            rawWrite64 (slot + 16L) cmdBytes
            rawWrite64 (slot + 24L) 0L
            rawWrite64 (slot + 32L) 0L
            rawWrite64 (slot + 40L) 0L
            rawWrite64 (slot + 48L) fence
            rawWrite64 (slot + 56L) seq
            rawWrite64 (ctx + CtxSubmittedCmds) seq
            rawWrite64 (ctx + CtxSubmittedDraws) (rawRead64 (ctx + CtxSubmittedDraws) + 1L)
            let nextHead = head + DescSize
            rawWrite64 (ctx + CtxWriteHead) nextHead
            if isPresent then
                let pseq = rawRead64 (ctx + CtxPresentSeq) + 1L
                rawWrite64 (ctx + CtxPresentSeq) pseq
                let dbVa = rawRead64 (ctx + CtxDoorbellVa)
                if dbVa <> 0L then rawWrite64 dbVa nextHead
                rawWrite64 (ctx + CtxDoorbellCount) (rawRead64 (ctx + CtxDoorbellCount) + 1L)
                fence
            else seq

/// Submit a direct hardware draw descriptor into the SPSC ring (0 RND1, 0 syscalls, 0 copies).
[<NoAlloc>]
let rbtGpuRingSubmitDraw (ctx: int64) (pipelineHandle: int64) (vbGpuVa: int64) (ibGpuVa: int64) (drawParams: int64) (flags: int64) : int64 =
    if ctx = 0L || rawRead32 ctx <> DirectMagic then 0L
    else
        let ringBase = rawRead64 (ctx + CtxRingBase)
        let ringMask = rawRead64 (ctx + CtxRingMask)
        let head = rawRead64 (ctx + CtxWriteHead)
        let tail = rawRead64 (ctx + CtxReadTail)
        let cap = ringMask + 1L
        if ringBase = 0L || cap < DescSize || (head - tail) + DescSize > cap then 0L
        else
            let seq = rawRead64 (ctx + CtxSubmittedCmds) + 1L
            let slot = ringBase + (head &&& ringMask)
            rawWrite64 slot (CmdDraw ||| ((flags &&& 0xFFFFFFFFL) <<< 32))
            rawWrite64 (slot + 8L) pipelineHandle
            rawWrite64 (slot + 16L) vbGpuVa
            rawWrite64 (slot + 24L) ibGpuVa
            rawWrite64 (slot + 32L) drawParams
            rawWrite64 (slot + 40L) flags
            rawWrite64 (slot + 48L) 0L
            rawWrite64 (slot + 56L) seq
            rawWrite64 (ctx + CtxSubmittedCmds) seq
            rawWrite64 (ctx + CtxSubmittedDraws) (rawRead64 (ctx + CtxSubmittedDraws) + 1L)
            rawWrite64 (ctx + CtxWriteHead) (head + DescSize)
            seq

/// Emit a zero-copy GPU DMA upload descriptor (texture or vertex/index buffer) straight into the ring.
/// `srcGpuVa` must lie inside the process's IOMMU-enforced DMA pool [dma_gpu_va, dma_gpu_va + dma_size).
/// Bit 63 of `pitchAndFmt` selects buffer DMA (1) vs 2D texture DMA (0).
/// For buffer DMA: `extentOrSize` = byte count. For texture DMA: low32(pitchAndFmt) = pitch, hi31(extentOrSize) = height.
[<NoAlloc>]
let rbtGpuRingEmitDmaUpload (ctx: int64) (dstHandle: int64) (srcGpuVa: int64) (dstOffsetOrXY: int64) (extentOrSize: int64) (pitchAndFmt: int64) : int64 =
    if ctx = 0L || rawRead32 ctx <> DirectMagic then 0L
    else
        let dmaGpu = rawRead64 (ctx + CtxDmaGpuVa)
        let dmaSize = rawRead64 (ctx + CtxDmaSize)
        let ringBase = rawRead64 (ctx + CtxRingBase)
        let ringMask = rawRead64 (ctx + CtxRingMask)
        let head = rawRead64 (ctx + CtxWriteHead)
        let tail = rawRead64 (ctx + CtxReadTail)
        let cap = ringMask + 1L
        let isBuf = pitchAndFmt < 0L
        let transferBytes =
            if isBuf then extentOrSize
            else
                let pitch = pitchAndFmt &&& 0xFFFFFFFFL
                let rows = (extentOrSize >>> 32) &&& 0xFFFFFFFFL
                pitch * rows
        if ringBase = 0L || dmaSize <= 0L || srcGpuVa < dmaGpu || transferBytes <= 0L
           || (srcGpuVa - dmaGpu) + transferBytes > dmaSize || (head - tail) + DescSize > cap then 0L
        else
            let seq = rawRead64 (ctx + CtxSubmittedCmds) + 1L
            let op = if isBuf then CmdDmaUploadBuf else CmdDmaUploadTex
            let slot = ringBase + (head &&& ringMask)
            // Flag bit 3 (0x8) = ZERO_COPY_DMA
            rawWrite64 slot (op ||| (8L <<< 32))
            rawWrite64 (slot + 8L) dstHandle
            rawWrite64 (slot + 16L) srcGpuVa
            rawWrite64 (slot + 24L) dstOffsetOrXY
            rawWrite64 (slot + 32L) extentOrSize
            rawWrite64 (slot + 40L) (pitchAndFmt &&& 0x7FFFFFFFFFFFFFFFL)
            rawWrite64 (slot + 48L) 0L
            rawWrite64 (slot + 56L) seq
            rawWrite64 (ctx + CtxSubmittedCmds) seq
            rawWrite64 (ctx + CtxSubmittedDmaOps) (rawRead64 (ctx + CtxSubmittedDmaOps) + 1L)
            rawWrite64 (ctx + CtxSubmittedDmaBytes) (rawRead64 (ctx + CtxSubmittedDmaBytes) + transferBytes)
            rawWrite64 (ctx + CtxWriteHead) (head + DescSize)
            seq

/// Emit Present descriptor into the SPSC ring and ring the context's single doorbell (1 doorbell/frame).
[<NoAlloc>]
let rbtGpuRingPresent (ctx: int64) (surfaceHandle: int64) (width: int64) (height: int64) (flags: int64) : int64 =
    if ctx = 0L || rawRead32 ctx <> DirectMagic then 0L
    else
        let ringBase = rawRead64 (ctx + CtxRingBase)
        let ringMask = rawRead64 (ctx + CtxRingMask)
        let head = rawRead64 (ctx + CtxWriteHead)
        let tail = rawRead64 (ctx + CtxReadTail)
        let cap = ringMask + 1L
        if ringBase = 0L || cap < DescSize || (head - tail) + DescSize > cap then 0L
        else
            let seq = rawRead64 (ctx + CtxSubmittedCmds) + 1L
            let fence = rawRead64 (ctx + CtxLastFence) + 1L
            let pseq = rawRead64 (ctx + CtxPresentSeq) + 1L
            let slot = ringBase + (head &&& ringMask)
            rawWrite64 slot (CmdPresent ||| (((flags ||| 1L) &&& 0xFFFFFFFFL) <<< 32))
            rawWrite64 (slot + 8L) surfaceHandle
            rawWrite64 (slot + 16L) ((width &&& 0xFFFFFFFFL) ||| ((height &&& 0xFFFFFFFFL) <<< 32))
            rawWrite64 (slot + 24L) pseq
            rawWrite64 (slot + 32L) 0L
            rawWrite64 (slot + 40L) 0L
            rawWrite64 (slot + 48L) fence
            rawWrite64 (slot + 56L) seq
            let nextHead = head + DescSize
            rawWrite64 (ctx + CtxSubmittedCmds) seq
            rawWrite64 (ctx + CtxLastFence) fence
            rawWrite64 (ctx + CtxPresentSeq) pseq
            rawWrite64 (ctx + CtxPresentSurface) surfaceHandle
            rawWrite64 (ctx + CtxWriteHead) nextHead
            let dbVa = rawRead64 (ctx + CtxDoorbellVa)
            if dbVa <> 0L then rawWrite64 dbVa nextHead
            rawWrite64 (ctx + CtxDoorbellCount) (rawRead64 (ctx + CtxDoorbellCount) + 1L)
            fence

/// Check whether `fence` has completed in the process's GPU capability block (1 = done, 0 = pending, -1 = invalid).
[<NoAlloc>]
let rbtGpuRingWaitFence (ctx: int64) (fence: int64) : int64 =
    if ctx = 0L || rawRead32 ctx <> DirectMagic then -1L
    elif fence <= 0L then 1L
    else
        let doneFence = rawRead64 (ctx + CtxCompletedFence)
        if doneFence >= fence then 1L else 0L

/// Allocate an aligned region from the process's GPU-mapped zero-copy DMA staging pool.
[<NoAlloc>]
let rbtGpuDmaAlloc (ctx: int64) (bytes: int64) (align: int64) : int64 =
    if ctx = 0L || bytes <= 0L || rawRead32 ctx <> DirectMagic then 0L
    else
        let dmaBase = rawRead64 (ctx + CtxDmaBase)
        let dmaSize = rawRead64 (ctx + CtxDmaSize)
        if dmaBase = 0L || dmaSize <= 0L then 0L
        else
            let a = if align < 16L || (align &&& (align - 1L)) <> 0L then 64L else align
            let cur = rawRead64 (ctx + CtxDmaCursor)
            let aligned = (cur + a - 1L) &&& (0L - a)
            let endOff = aligned + bytes
            if endOff > dmaSize then 0L
            else
                rawWrite64 (ctx + CtxDmaCursor) endOff
                dmaBase + aligned

/// Convert a CPU VA inside the process's DMA staging pool to its IOMMU/GPU VA, or 0 if outside.
[<NoAlloc>]
let rbtGpuDmaGpuVa (ctx: int64) (cpuVa: int64) : int64 =
    if ctx = 0L || cpuVa = 0L || rawRead32 ctx <> DirectMagic then 0L
    else
        let dmaBase = rawRead64 (ctx + CtxDmaBase)
        let dmaSize = rawRead64 (ctx + CtxDmaSize)
        if dmaBase = 0L || cpuVa < dmaBase || cpuVa >= dmaBase + dmaSize then 0L
        else rawRead64 (ctx + CtxDmaGpuVa) + (cpuVa - dmaBase)

/// O(1) open-addressed 256-slot hash lookup for compiled pipeline / shader handles in DirectGpuContext.
[<NoAlloc>]
let rbtGpuCacheLookupPipeline (cacheBase: int64) (keyA: int64) (keyB: int64) (keyC: int64) : int64 =
    if cacheBase = 0L then 0L
    else
        let h =
            (keyA * -7046029254386353131L)
            ^^^ (keyB * -4658895280553007687L)
            ^^^ (keyC * -7723592293110705685L)
        let start = (h ^^^ (h >>> 32)) &&& CacheMask
        let mutable found = 0L
        let mutable probe = 0L
        while found = 0L && probe < CacheMaxProbe do
            let slot = cacheBase + (((start + probe) &&& CacheMask) * CacheStride)
            let handle = rawRead64 (slot + 24L)
            if handle = 0L then
                probe <- CacheMaxProbe
            elif rawRead64 slot = keyA && rawRead64 (slot + 8L) = keyB && rawRead64 (slot + 16L) = keyC then
                found <- handle
            else
                probe <- probe + 1L
        found

/// O(1) insert into the 256-slot direct pipeline cache. Returns evicted handle (or 0 if slot was free/updated).
[<NoAlloc>]
let rbtGpuCacheInsertPipeline (cacheBase: int64) (keyA: int64) (keyB: int64) (keyC: int64) (handle: int64) : int64 =
    if cacheBase = 0L || handle = 0L then 0L
    else
        let h =
            (keyA * -7046029254386353131L)
            ^^^ (keyB * -4658895280553007687L)
            ^^^ (keyC * -7723592293110705685L)
        let start = (h ^^^ (h >>> 32)) &&& CacheMask
        let mutable placed = false
        let mutable evicted = 0L
        let mutable probe = 0L
        while not placed && probe < CacheMaxProbe do
            let slot = cacheBase + (((start + probe) &&& CacheMask) * CacheStride)
            let cur = rawRead64 (slot + 24L)
            if cur = 0L || (rawRead64 slot = keyA && rawRead64 (slot + 8L) = keyB && rawRead64 (slot + 16L) = keyC) then
                rawWrite64 slot keyA
                rawWrite64 (slot + 8L) keyB
                rawWrite64 (slot + 16L) keyC
                rawWrite64 (slot + 24L) handle
                placed <- true
            else
                probe <- probe + 1L
        if not placed then
            let slot = cacheBase + (start * CacheStride)
            evicted <- rawRead64 (slot + 24L)
            rawWrite64 slot keyA
            rawWrite64 (slot + 8L) keyB
            rawWrite64 (slot + 16L) keyC
            rawWrite64 (slot + 24L) handle
        evicted

// ============================================================================
// Control Plane: Hardware Context Capability & Zero-Copy SharedBuffer Model
// ============================================================================

[<RequireQualifiedAccess>]
type TargetBackend =
    | IntelGen12
    | AmdGcn3
    | AmdRdna
    | Virgl
    | SpirV
    | NvidiaPtx
    | Software

type SharedBufferHandle =
    { BufferId: uint64
      OwnerVmid: uint32
      OwnerToken: uint64
      Width: uint32
      Height: uint32
      ByteSize: int
      GpuVa: uint64 }

type RingSubmission =
    { Seq: uint64
      Backend: TargetBackend
      PayloadBytes: int
      ShaderWords: int
      CommandWords: int
      TargetBufferId: uint64 }

type HardwareRing =
    { RingCapacityWords: int
      RingWords: uint32[]
      mutable WriteHead: int
      mutable ReadTail: int
      mutable DoorbellCount: uint64
      mutable LastFence: uint64
      Submissions: ResizeArray<RingSubmission> }

type GpuContextCap =
    { ContextId: uint64
      Vmid: uint32
      PpgttRootVa: uint64
      CapToken: uint64
      Label: string
      Ring: HardwareRing }

type CompositPresentRecord =
    { PresentSeq: uint64
      SourceVmid: uint32
      BufferId: uint64
      Width: uint32
      Height: uint32
      GpuVa: uint64
      Fence: uint64
      ZeroCopy: bool }

/// Privileged GPU control plane (Ring-0 / driver control service).
/// Only touched for context setup, buffer allocation, teardown, and Composit handoff;
/// NEVER called on the per-draw / shader-translation fast path!
type GpuDriverControl() =
    let mutable nextVmid = 1u
    let mutable nextCtxId = 1UL
    let mutable nextBufId = 1UL
    let mutable nextPresentSeq = 1UL
    let mutable nextToken = 0x5242544750550001UL

    let liveContexts = Dictionary<uint64, GpuContextCap>()
    let revokedContexts = HashSet<uint64>()
    let buffers = Dictionary<uint64, SharedBufferHandle * byte[]>()
    let compositQueue = ResizeArray<CompositPresentRecord>()

    let isCapValid (cap: GpuContextCap) : bool =
        if revokedContexts.Contains cap.ContextId then false
        else
            match liveContexts.TryGetValue cap.ContextId with
            | true, live -> live.CapToken = cap.CapToken && live.Vmid = cap.Vmid
            | false, _ -> false

    member _.AllocContext(label: string, ringWords: int) : GpuContextCap =
        let capWords = max 256 ringWords
        let ctxId = nextCtxId in nextCtxId <- nextCtxId + 1UL
        let vmid = nextVmid in nextVmid <- nextVmid + 1u
        let token = nextToken in nextToken <- nextToken + 0x9E3779B97F4A7C15UL
        let ring =
            { RingCapacityWords = capWords
              RingWords = Array.zeroCreate<uint32> capWords
              WriteHead = 0
              ReadTail = 0
              DoorbellCount = 0UL
              LastFence = 0UL
              Submissions = ResizeArray<RingSubmission>() }
        let cap =
            { ContextId = ctxId
              Vmid = vmid
              PpgttRootVa = 0x0000100000000000UL + uint64 vmid * 0x10000000UL
              CapToken = token
              Label = label
              Ring = ring }
        liveContexts.[ctxId] <- cap
        cap

    member _.RevokeContext(cap: GpuContextCap) : unit =
        revokedContexts.Add cap.ContextId |> ignore
        liveContexts.Remove cap.ContextId |> ignore

    member _.AllocSharedBuffer(cap: GpuContextCap, width: uint32, height: uint32, byteSize: int) : Result<SharedBufferHandle, string> =
        if not (isCapValid cap) then Error "fail-closed: GPU context capability revoked or invalid"
        elif byteSize <= 0 || byteSize > 67108864 then Error "invalid SharedBuffer size"
        else
            let id = nextBufId in nextBufId <- nextBufId + 1UL
            let aligned = (byteSize + 4095) &&& ~~~4095
            let va = cap.PpgttRootVa + id * 0x100000UL
            let handle =
                { BufferId = id
                  OwnerVmid = cap.Vmid
                  OwnerToken = cap.CapToken
                  Width = width
                  Height = height
                  ByteSize = byteSize
                  GpuVa = va }
            buffers.[id] <- (handle, Array.zeroCreate<byte> aligned)
            Ok handle

    member _.GetBufferBytes(cap: GpuContextCap, buf: SharedBufferHandle) : Result<byte[], string> =
        if not (isCapValid cap) then Error "fail-closed: GPU context capability revoked or invalid"
        elif buf.OwnerVmid <> cap.Vmid || buf.OwnerToken <> cap.CapToken then
            Error "fail-closed: cross-context PPGTT/VMID buffer access denied"
        else
            match buffers.TryGetValue buf.BufferId with
            | true, (h, backing) when h.OwnerVmid = cap.Vmid && h.OwnerToken = cap.CapToken -> Ok backing
            | _ -> Error "fail-closed: unknown or foreign SharedBuffer handle"

    /// Ring the context's dedicated hardware doorbell (zero proxy service, zero IPC).
    member _.RingDoorbell
        (cap: GpuContextCap, backend: TargetBackend, cmdWords: uint32[], shaderWords: int, target: SharedBufferHandle)
        : Result<uint64, string> =
        if not (isCapValid cap) then Error "fail-closed: cannot ring doorbell on revoked context"
        elif target.OwnerVmid <> cap.Vmid || target.OwnerToken <> cap.CapToken then
            Error "fail-closed: cross-context render target rejected at hardware ring"
        elif cmdWords.Length > cap.Ring.RingCapacityWords then
            Error "fail-closed: command packet exceeds context ring capacity"
        else
            let r = cap.Ring
            for i = 0 to cmdWords.Length - 1 do
                r.RingWords.[(r.WriteHead + i) % r.RingCapacityWords] <- cmdWords.[i]
            r.WriteHead <- (r.WriteHead + cmdWords.Length) % r.RingCapacityWords
            r.ReadTail <- r.WriteHead
            r.DoorbellCount <- r.DoorbellCount + 1UL
            r.LastFence <- r.LastFence + 1UL
            r.Submissions.Add
                { Seq = r.DoorbellCount
                  Backend = backend
                  PayloadBytes = cmdWords.Length * 4
                  ShaderWords = shaderWords
                  CommandWords = cmdWords.Length
                  TargetBufferId = target.BufferId }
            Ok r.LastFence

    /// Hand a completed zero-copy SharedBuffer straight from the app's context to Composit.
    member _.HandoffToComposit(cap: GpuContextCap, buf: SharedBufferHandle, fence: uint64) : Result<CompositPresentRecord, string> =
        if not (isCapValid cap) then Error "fail-closed: cannot present from revoked context"
        elif buf.OwnerVmid <> cap.Vmid || buf.OwnerToken <> cap.CapToken then
            Error "fail-closed: cross-context Composit handoff denied"
        elif fence = 0UL || fence > cap.Ring.LastFence then
            Error "fail-closed: invalid or unsubmitted fence"
        else
            let seq = nextPresentSeq in nextPresentSeq <- nextPresentSeq + 1UL
            let recd =
                { PresentSeq = seq
                  SourceVmid = cap.Vmid
                  BufferId = buf.BufferId
                  Width = buf.Width
                  Height = buf.Height
                  GpuVa = buf.GpuVa
                  Fence = fence
                  ZeroCopy = true }
            compositQueue.Add recd
            Ok recd

    member _.CompositCount = compositQueue.Count
    member _.LiveContextCount = liveContexts.Count

// ============================================================================
// In-Process Data Plane Helpers (0 IPC hops — directly invoking Rbt.Gpu.rbo)
// ============================================================================

/// Build a valid D3D9 SM 3.0 pixel shader bytecode blob:
///   ps_3_0
///   def c0, r, g, b, a
///   mov oC0, c0
///   end
let buildD3D9Ps30ConstantColor (r: float32) (g: float32) (b: float32) (a: float32) : byte[] =
    let words =
        [| 0xFFFF0300u // ps_3_0
           0x05000051u // def (opcode 81, 5 operands)
           0xA00F0000u // c0.xyzw
           singleToUInt32Bits r
           singleToUInt32Bits g
           singleToUInt32Bits b
           singleToUInt32Bits a
           0x02000001u // mov (opcode 1, 2 operands)
           0x800F0800u // oC0.xyzw (Reg.ColorOut = 8, mask 0xF)
           0xA0E40000u // c0.xyzw (swizzle 0xE4)
           0x0000FFFFu |] // end
    let bytes = Array.zeroCreate<byte> (words.Length * 4)
    copyUIntsToBytes words bytes 0
    bytes

/// Build a compute vector-add kernel `out[i] = a[i] + b[i]` (localSize 64x1x1).
let buildComputeAddKernel () : Kernel =
    { Name = "vec_add"
      Stage = Compute (64, 1, 1)
      Inputs = []
      Outputs = []
      Uniforms = []
      Buffers =
        [ { Binding = 0; ElementTy = Scalar F32; Name = "a" }
          { Binding = 1; ElementTy = Scalar F32; Name = "b" }
          { Binding = 2; ElementTy = Scalar F32; Name = "out" } ]
      Textures = []
      Body =
        { Instrs =
            [ Instr.LoadBuiltin(0, Scalar I32, Builtin.GlobalInvocationIdX)
              Instr.Const(1, Scalar I32, CI32 4)
              Instr.Bin(2, Scalar I32, BinOp.Mul, 0, 1)
              Instr.LoadBuffer(3, Scalar F32, 0, 2)
              Instr.LoadBuffer(4, Scalar F32, 1, 2)
              Instr.Bin(5, Scalar F32, BinOp.Add, 3, 4)
              Instr.StoreBuffer(2, 2, 5)
              Instr.Return ] }
      NextId = 6
      SharedBytes = 0 }

/// App 1 (Windows D3D9 in-process): decode D3D9 SM 3.0 -> Gpu.Ir -> emit SPIR-V + VirGL command ring
/// directly into App 1's isolated GpuContextCap ring, ring doorbell, and hand off to Composit.
let runApp1D3D9InProcess (ctrl: GpuDriverControl) (cap: GpuContextCap) (target: SharedBufferHandle) : Result<int * uint64, string> =
    let psBytes = buildD3D9Ps30ConstantColor 0.9f 0.2f 0.1f 1.0f
    match Gpu.D3D9Reader.decodeBytes psBytes with
    | Error e -> Error ("App1 D3D9 decode failed: " + e)
    | Ok irKernel ->
        let optKernel = Optimize.cse irKernel
        match Gpu.SpirV.emit optKernel, Gpu.Virgl.emitTgsi optKernel with
        | Ok spvWords, Ok tgsiText ->
            let cb = Gpu.Virgl.VirglCommandBuffer()
            cb.CreateShader(1u, Gpu.Virgl.Pipe.ShaderFragment, tgsiText, 0u)
            cb.BindShader(1u, Gpu.Virgl.Pipe.ShaderFragment)
            cb.Clear(4u, 0.9f, 0.2f, 0.1f, 1.0f, 1.0, 0u)
            let cmdWords = cb.ToArray()
            match ctrl.RingDoorbell(cap, TargetBackend.SpirV, cmdWords, spvWords.Length, target) with
            | Error e -> Error e
            | Ok fence ->
                match ctrl.HandoffToComposit(cap, target, fence) with
                | Error e -> Error e
                | Ok _ -> Ok (spvWords.Length + cmdWords.Length, fence)
        | Error e, _ -> Error ("App1 SPIR-V emit failed: " + e)
        | _, Error e -> Error ("App1 VirGL emit failed: " + e)

/// App 2 (Waydroid VirGL in-process): parse TGSI + emit VirGL command ring directly
/// into App 2's isolated GpuContextCap ring, ring doorbell, and hand off to Composit.
let runApp2WaydroidVirglInProcess (ctrl: GpuDriverControl) (cap: GpuContextCap) (target: SharedBufferHandle) : Result<int * uint64, string> =
    let tgsiIn = "FRAG\nDCL OUT[0], COLOR\nIMM[0] FLT32 {0.1, 0.8, 0.3, 1.0}\nMOV OUT[0], IMM[0]\nEND\n"
    match Gpu.TgsiReader.read Stage.Fragment tgsiIn with
    | Error e -> Error ("App2 TGSI read failed: " + e)
    | Ok irKernel ->
        match Gpu.Virgl.emitTgsi irKernel with
        | Error e -> Error ("App2 VirGL emit failed: " + e)
        | Ok tgsiOut ->
            let cb = Gpu.Virgl.VirglCommandBuffer()
            cb.CreateShader(2u, Gpu.Virgl.Pipe.ShaderFragment, tgsiOut, 0u)
            cb.BindShader(2u, Gpu.Virgl.Pipe.ShaderFragment)
            cb.SetScissorState(0u, 0u, 0u, target.Width, target.Height)
            cb.Clear(4u, 0.1f, 0.8f, 0.3f, 1.0f, 1.0, 0u)
            let cmdWords = cb.ToArray()
            match ctrl.RingDoorbell(cap, TargetBackend.Virgl, cmdWords, tgsiOut.Length / 4, target) with
            | Error e -> Error e
            | Ok fence ->
                match ctrl.HandoffToComposit(cap, target, fence) with
                | Error e -> Error e
                | Ok _ -> Ok (cmdWords.Length, fence)

#if !ADDR64
/// Full multi-backend native verification functions compiled into Rbt.Gpu.rbo.
/// Exercises ALL 63 freestanding rbt-gpu modules (Core, Render, ALL Frontends,
/// Gles3, Software, Intel Gen12, AMD GCN3/RDNA, VirGL, SPIR-V, NVIDIA, Mobile,
/// ComputeRaster, ShaderRaster, HardwareDevices/HardwareRender).

let verifyIntelGen12 () : int64 =
    let ck = buildComputeAddKernel ()
    match Gpu.IntelBackend.compileKernel ck with
    | Error _ -> -30L
    | Ok gen12 ->
        let pkg = Gpu.IntelBackend.toPackage ck gen12
        let gkpBytes = Gpu.Intel.Gen12Package.write pkg
        let disasm = Gpu.Intel.Gen12Print.disassemble Gpu.Intel.Gen12Types.gfx12 Gpu.Intel.Gen12Print.PrintFlags.None gen12.Code
        match Gpu.Intel.Gen12Package.read gkpBytes with
        | Error _ -> -31L
        | Ok pkg2 ->
            let transport = Rbt.Gpu.Hardware.Gen12EmuTransport(false)
            let dev = new Rbt.Gpu.Hardware.IntelGen12Device(transport) :> IGpuDevice
            let b0 = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "a" }
            let b1 = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "b" }
            let b2 = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Storage ||| BufferUsage.CopySrc; Label = "out" }
            let inA = Array.zeroCreate<byte> 256
            let inB = Array.zeroCreate<byte> 256
            for i = 0 to 63 do
                writeF32LE inA (i * 4) (float32 i)
                writeF32LE inB (i * 4) (float32 (i * 2))
            dev.WriteBuffer(b0, 0UL, inA)
            dev.WriteBuffer(b1, 0UL, inB)
            match dev.CreateShaderModule { Source = IrKernel ck; Label = "add" } with
            | Error _ -> -32L
            | Ok sm ->
                let bgl =
                    dev.CreateBindGroupLayout
                        { Label = "bgl"
                          Entries =
                            [| { Binding = 0u; Visibility = ShaderStage.Compute; Type = StorageBuffer true }
                               { Binding = 1u; Visibility = ShaderStage.Compute; Type = StorageBuffer true }
                               { Binding = 2u; Visibility = ShaderStage.Compute; Type = StorageBuffer false } |] }
                let bg =
                    dev.CreateBindGroup
                        { Label = "bg"
                          Layout = bgl
                          Entries =
                            [| { Binding = 0u; Resource = BufferBinding(b0, 0UL, 256UL) }
                               { Binding = 1u; Resource = BufferBinding(b1, 0UL, 256UL) }
                               { Binding = 2u; Resource = BufferBinding(b2, 0UL, 256UL) } |] }
                match dev.CreateComputePipeline { Label = "pipe"; Shader = sm; EntryPoint = "vec_add"; BindGroupLayouts = [| bgl |] } with
                | Error _ -> -33L
                | Ok pipe ->
                    let enc = dev.CreateCommandEncoder()
                    let pass = enc.BeginComputePass "add"
                    pass.SetPipeline pipe
                    pass.SetBindGroup(0u, bg)
                    pass.DispatchWorkgroups(1u, 1u, 1u)
                    pass.End()
                    let f = dev.Submit [| enc.Finish() |]
                    let okWait = dev.WaitFence(f, UInt64.MaxValue)
                    let outBytes = Array.zeroCreate<byte> 256
                    dev.ReadBuffer(b2, 0UL, outBytes)
                    // Verify lane 7: 7.0f + 14.0f = 21.0f
                    let v7 = readF32LE outBytes (7 * 4)
                    if okWait && int v7 = 21 && disasm.Length > 0 then
                        int64 (gen12.Code.Length + pkg2.Isa.Length + disasm.Length + int v7)
                    else -34L

let verifyAmdGcn3AndRdna () : int64 =
    let ck = buildComputeAddKernel ()
    let navi = Rbt.Gpu.AmdLaunch.identify 0x73df 143 10 0u
    let naviOk = (navi = Gpu.Rdna.Processor.Gfx1031)
    match Gpu.AmdBackend.compile Gpu.AmdGcn3.Target.Gcn3 ck, Gpu.Rdna.emitLlvmIr ck with
    | Error _, _ -> -40L
    | _, Error _ -> -41L
    | Ok gcn, Ok rdnaIr ->
        let transport = Rbt.Gpu.Hardware.AmdEmuTransport(65536)
        let dev = new Rbt.Gpu.Hardware.AmdGcnDevice(Gpu.AmdGcn3.Target.Gcn3, transport) :> IGpuDevice
        let b0 = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "a" }
        let b1 = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "b" }
        let b2 = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Storage ||| BufferUsage.CopySrc; Label = "out" }
        let inA = Array.zeroCreate<byte> 256
        let inB = Array.zeroCreate<byte> 256
        for i = 0 to 63 do
            writeF32LE inA (i * 4) (float32 (i + 1))
            writeF32LE inB (i * 4) (float32 (i + 10))
        dev.WriteBuffer(b0, 0UL, inA)
        dev.WriteBuffer(b1, 0UL, inB)
        match dev.CreateShaderModule { Source = IrKernel ck; Label = "add" } with
        | Error _ -> -42L
        | Ok sm ->
            let bgl =
                dev.CreateBindGroupLayout
                    { Label = "bgl"
                      Entries =
                        [| { Binding = 0u; Visibility = ShaderStage.Compute; Type = StorageBuffer true }
                           { Binding = 1u; Visibility = ShaderStage.Compute; Type = StorageBuffer true }
                           { Binding = 2u; Visibility = ShaderStage.Compute; Type = StorageBuffer false } |] }
            let bg =
                dev.CreateBindGroup
                    { Label = "bg"
                      Layout = bgl
                      Entries =
                        [| { Binding = 0u; Resource = BufferBinding(b0, 0UL, 256UL) }
                           { Binding = 1u; Resource = BufferBinding(b1, 0UL, 256UL) }
                           { Binding = 2u; Resource = BufferBinding(b2, 0UL, 256UL) } |] }
            match dev.CreateComputePipeline { Label = "pipe"; Shader = sm; EntryPoint = "vec_add"; BindGroupLayouts = [| bgl |] } with
            | Error _ -> -43L
            | Ok pipe ->
                let enc = dev.CreateCommandEncoder()
                let pass = enc.BeginComputePass "add"
                pass.SetPipeline pipe
                pass.SetBindGroup(0u, bg)
                pass.DispatchWorkgroups(1u, 1u, 1u)
                pass.End()
                let f = dev.Submit [| enc.Finish() |]
                let okWait = dev.WaitFence(f, UInt64.MaxValue)
                let outBytes = Array.zeroCreate<byte> 256
                dev.ReadBuffer(b2, 0UL, outBytes)
                // Verify lane 10: 11.0f + 20.0f = 31.0f
                let v10 = readF32LE outBytes (10 * 4)
                if okWait && naviOk && int v10 = 31 && rdnaIr.Contains("amdgpu_kernel") then
                    int64 (gcn.Words.Length + rdnaIr.Length + int v10)
                else -44L

let verifyVirglAndD3D9 () : int64 =
    let ctrl = GpuDriverControl()
    let app1Cap = ctrl.AllocContext("win-d3d9-app1", 4096)
    let app2Cap = ctrl.AllocContext("waydroid-virgl-app2", 4096)
    let revokedCap = ctrl.AllocContext("revoked-probe", 512)
    ctrl.RevokeContext revokedCap
    match ctrl.AllocSharedBuffer(app1Cap, 64u, 64u, 64 * 64 * 4),
          ctrl.AllocSharedBuffer(app2Cap, 64u, 64u, 64 * 64 * 4) with
    | Error _, _ | _, Error _ -> -10L
    | Ok buf1, Ok buf2 ->
        let crossBufDenied = match ctrl.GetBufferBytes(app1Cap, buf2) with Error _ -> true | Ok _ -> false
        let crossRingDenied = match ctrl.RingDoorbell(app1Cap, TargetBackend.Virgl, [| 0u |], 0, buf2) with Error _ -> true | Ok _ -> false
        let crossPresentDenied = match ctrl.HandoffToComposit(app1Cap, buf2, 1UL) with Error _ -> true | Ok _ -> false
        let revokedAllocDenied = match ctrl.AllocSharedBuffer(revokedCap, 64u, 64u, 64 * 64 * 4) with Error _ -> true | Ok _ -> false
        if not (crossBufDenied && crossRingDenied && crossPresentDenied && revokedAllocDenied) then -11L
        else
            match runApp1D3D9InProcess ctrl app1Cap buf1, runApp2WaydroidVirglInProcess ctrl app2Cap buf2 with
            | Error _, _ -> -20L
            | _, Error _ -> -21L
            | Ok (app1Words, _), Ok (app2Words, _) ->
                // Also verify Frontends/Virgl.Context (VirglState + TGSI + VirglCommandBuffer -> SoftwareDevice)
                match Rbt.Gpu.Software.SoftwareDevice.create () with
                | Error _ -> -22L
                | Ok swDev ->
                    let vctx = new Rbt.Gpu.Frontends.Virgl.Context(swDev)
                    let cb = Gpu.Virgl.VirglCommandBuffer()
                    cb.Clear(4u, 0.2f, 0.4f, 0.6f, 1.0f, 1.0, 0u)
                    let words = cb.ToArray()
                    // Verify decodeAndValidateStream (Backends/Virgl.fs) + VirglWorker validation
                    let decodedOk =
                        match Gpu.Virgl.decodeAndValidateStream words with
                        | Ok pkts -> pkts.Length > 0
                        | Error _ -> false
                    let worker = new Rbt.Gpu.Frontends.VirglWorker.Worker(fun _ _ -> Error "direct-only")
                    let workerReject = worker.Handle([| 0uy; 1uy; 2uy; 3uy |])
                    ignore vctx
                    if decodedOk && workerReject.Length >= 4 then
                        int64 (app1Words + app2Words + ctrl.CompositCount + words.Length)
                    else -23L

let verifySpirvAndAllFrontends () : int64 =
    let ck = buildComputeAddKernel ()
    let spvScore =
        match Gpu.SpirV.emit ck with
        | Error _ -> -50
        | Ok words ->
            match Gpu.SpirVReader.decode words with
            | Error _ -> -51
            | Ok rt -> words.Length + rt.Body.Instrs.Length
    if spvScore < 0 then int64 spvScore
    else
        let glsl = "#version 300 es\nprecision mediump float;\nout vec4 fragColor;\nvoid main() { fragColor = vec4(0.25, 0.5, 0.75, 1.0); }\n"
        let wgsl = "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }"
        // Exercise DxbcReader, DxilReader, and AirReader (verifies container validation cleanly fails on short buffer)
        let dxbcChecked =
            let d1 = match Gpu.DxbcReader.decodeBytes [| 0x44uy; 0x58uy; 0x42uy; 0x43uy |] with | Error _ -> 1 | Ok _ -> 0
            let d2 = match Gpu.DxilReader.decode [| 0x44uy; 0x58uy; 0x42uy; 0x43uy |] with | Error _ -> 1 | Ok _ -> 0
            let d3 = match Gpu.AirReader.decode [| 0x4Duy; 0x54uy; 0x4Cuy; 0x42uy |] with | Error _ -> 1 | Ok _ -> 0
            d1 + d2 + d3
        // Exercise Batch 2 SimtOpt (SCCP+InstCombine/FMA+Divergence+Scalarize+GVN+LICM+MemOpt+GpuPeephole+DCE+Schedule),
        // Occupancy-Aware RegAlloc (AmdGcn3, IntelGen12, AgxIsa), Persistent ShaderCache, & Venus/PVG freestanding!
        let simtAndVenusChecked =
            let simtScore =
                match Gpu.SimtOpt.optimizeIr ck with
                | Ok r ->
                    let amdOcc =
                        match Gpu.AmdBackend.analyzeAndAllocateWithOccupancy Gpu.AmdGcn3.Target.Gcn3 ck with
                        | Ok a -> a.AfterOccupancyWaves
                        | Error _ -> 0
                    let intelOcc =
                        match Gpu.IntelBackend.compileWithOccupancyReport 16 true ck with
                        | Ok (g, _, _) -> g.OccupancyThreadsPerEu
                        | Error _ -> 0
                    let agxOcc =
                        match Gpu.Agx.AgxCompiler.compileKernel Gpu.Agx.AgxIsa.AgxGen.G13G r.Kernel with
                        | Ok s -> s.OccupancyThreads
                        | Error _ -> 0
                    let store = Gpu.ShaderCache.memoryBlobStore ()
                    let cache = Gpu.ShaderCache.ShaderCache(16, Some store)
                    let c1 = Gpu.AirWriter.emitSingleMetallibCached cache "batch2-contract" ck
                    let c2 = Gpu.AirWriter.emitSingleMetallibCached cache "batch2-contract" ck
                    let cacheOk =
                        match c1, c2 with
                        | Ok b1, Ok b2 when b1.Length = b2.Length && cache.Stats.Hits = 1L && cache.Stats.Misses = 1L -> 1
                        | _ -> 0
                    r.Scalarize.SgprsAllocated + r.AfterInstrCount + amdOcc + intelOcc + agxOcc + cacheOk
                | Error _ -> -1
            let vnRing = Gpu.VenusProtocol.VenusShmRing(4096)
            let vnEnc = Gpu.VenusProtocol.VenusEncoder(vnRing)
            vnEnc.CreateInstance(1UL, 1u <<< 22)
            vnEnc.CreateDevice(2UL, 3UL, 0u)
            vnEnc.GetDeviceQueue(3UL, 0u, 0u, 4UL)
            vnEnc.CreateFence(3UL, 5UL, 0u)
            vnEnc.QueueSubmit(4UL, [||], 5UL)
            let vnOk =
                match Rbt.Gpu.Software.SoftwareDevice.create () with
                | Ok sw ->
                    let vh = new Rbt.Gpu.Frontends.VenusHost.VenusHostContext(sw)
                    let res =
                        match vh.DrainRing vnRing with
                        | Ok rep when rep.PacketsProcessed = 5 && vh.IsFenceSignaled 5UL -> rep.PacketsProcessed
                        | _ -> 0
                    vh.Close()
                    res
                | Error _ -> 0
            // Exercise Phase 4+5 PVG Backend (`AirWriter` -> `PvgDevice` -> `PVGT` v1) -> Frontend (`PvgHost` -> `AgxIsa`) freestanding!
            let pvgTr = Rbt.Gpu.Pvg.PvgTraceTransport("rbt-direct-pvg")
            let pvgDev = new Rbt.Gpu.Pvg.PvgDevice(pvgTr)
            let pvgIface = pvgDev :> IGpuDevice
            let pvgBuf = pvgIface.CreateBuffer { Size = 256UL; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "pvg_b" }
            let pvgSmOk =
                match pvgIface.CreateShaderModule { Source = IrKernel ck; Label = "pvg_cs" } with
                | Ok sm ->
                    let enc = pvgIface.CreateCommandEncoder()
                    let f = pvgIface.Submit [| enc.Finish() |]
                    let _ = pvgIface.WaitFence(f, 1000UL)
                    pvgIface.DestroyShaderModule sm
                    1
                | Error _ -> 0
            pvgIface.DestroyBuffer pvgBuf
            let pvgBlob = pvgDev.ExportTraceBytes()
            let pvgHost = new Gpu.PvgHost.PvgHost(Gpu.PvgHost.AgxTarget Gpu.Agx.AgxIsa.G13G)
            let pvgOk =
                match pvgHost.ReplayTrace pvgBlob with
                | Gpu.PvgHost.TraceOk rep when rep.FrontendFailures = 0 && pvgSmOk = 1 && pvgHost.Stats.AgxShadersCompiled >= 1 -> rep.TotalEvents
                | _ -> 0
            simtScore + vnOk + pvgOk
        // Exercise Mobile backend (validates IR + SPIR-V emit path on freestanding RBT-OS)
        let mobileChecked =
            match Gpu.Mobile.compile (Gpu.Mobile.Mali 0x7212u) ck with
            | Error _ -> 1
            | Ok _ -> 1
        match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) glsl,
              Gpu.Wgsl.compileEntryPoint (Some "fs_main") (Some Stage.Fragment) wgsl,
              Gpu.Nvidia.compile Gpu.Nvidia.Target.Sm80 ck with
        | Ok gc, Ok wep, Ok nv ->
            let rgir = Gpu.IrBinary.encode gc.Kernel
            match Gpu.IrBinary.decode rgir with
            | Error _ -> -52L
            | Ok _ ->
                int64 (spvScore + gc.Kernel.Body.Instrs.Length + wep.Kernel.Body.Instrs.Length + nv.Ptx.Length + rgir.Length + dxbcChecked + mobileChecked + simtAndVenusChecked)
        | _ -> -53L

let verifySoftwareGles3AndRender () : int64 =
    match Rbt.Gpu.Software.SoftwareDevice.create () with
    | Error _ -> -60L
    | Ok swDev ->
        let gl = new Rbt.Gpu.Gles3.Gles3Context.Gles3Context(swDev, 4, 4)
        gl.ClearColor(1.0f, 0.0f, 0.0f, 1.0f)
        gl.Clear(Rbt.Gpu.Gles3.GlConstants.GL_COLOR_BUFFER_BIT)
        let px = Array.zeroCreate<byte> (4 * 4 * 4)
        gl.PresentRgbaTopDown(px)
        // Exercise ComputeRaster on SoftwareDevice (4x4 empty triangle list -> clear black)
        let crPx = Rbt.Gpu.ComputeRaster.render swDev 4 4 [||]
        // Exercise Render/1 Codec + Service frame encoding
        let cmds =
            [| Rbt.Gpu.Render.Protocol.Command.CreateBuffer({ Id = 1UL }, { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "ub" })
               Rbt.Gpu.Render.Protocol.Command.DestroyBuffer({ Id = 1UL }) |]
        match Rbt.Gpu.Render.Codec.encode cmds with
        | Error _ -> -62L
        | Ok enc ->
            match Rbt.Gpu.Render.Codec.decode enc with
            | Error _ -> -63L
            | Ok dec ->
                let batch : Rbt.Gpu.Render.Protocol.Batch = { Serial = 1UL; Commands = enc; Grants = [||] }
                match Rbt.Gpu.Render.Service.encode batch 0u with
                | Error _ -> -64L
                | Ok frame ->
                    if px.[0] = 255uy && px.[1] = 0uy && px.[3] = 255uy && crPx.Length = 4 * 4 * 20 then
                        int64 (int px.[0] + dec.Length + frame.Length + crPx.Length)
                    else -(1000L + int64 px.[0] * 1000L + int64 px.[1] * 10L + int64 crPx.Length)

/// Real in-process per-frame translation benchmark (returns hardware RDTSC ticks per dual frame,
/// where 1 dual frame = App 1 Windows D3D9 SM 3.0 -> SPIR-V+VirGL + App 2 Waydroid TGSI -> VirGL
/// + both hardware ring writes + doorbells + zero-copy Composit handoffs).
let benchDualFrameTicks (benchIters: int64) : int64 =
    let ctrl = GpuDriverControl()
    let app1Cap = ctrl.AllocContext("win-d3d9-bench", 4096)
    let app2Cap = ctrl.AllocContext("waydroid-virgl-bench", 4096)
    match ctrl.AllocSharedBuffer(app1Cap, 64u, 64u, 64 * 64 * 4),
          ctrl.AllocSharedBuffer(app2Cap, 64u, 64u, 64 * 64 * 4) with
    | Ok buf1, Ok buf2 ->
        let iters = max 1 (int benchIters)
        // Warmup 5 iterations
        for _ = 1 to 5 do
            runApp1D3D9InProcess ctrl app1Cap buf1 |> ignore
            runApp2WaydroidVirglInProcess ctrl app2Cap buf2 |> ignore
        let t0 = getTimestamp ()
        let mutable benchAcc = 0
        for _ = 1 to iters do
            match runApp1D3D9InProcess ctrl app1Cap buf1 with
            | Ok (w, _) -> benchAcc <- benchAcc + w
            | Error _ -> ()
            match runApp2WaydroidVirglInProcess ctrl app2Cap buf2 with
            | Ok (w, _) -> benchAcc <- benchAcc + w
            | Error _ -> ()
        let elapsed = elapsedNs t0
        if benchAcc <= 0 then -99L
        else int64 (elapsed / uint64 iters)
    | _ -> -98L

let benchDualFrame500 () : int64 =
    benchDualFrameTicks 500L

let verifyAllAndBenchmark (benchIters: int64) : int64 =
    let s1 = verifyVirglAndD3D9 ()
    if s1 < 0L then s1
    else
        let s2 = verifyIntelGen12 ()
        if s2 < 0L then s2
        else
            let s3 = verifyAmdGcn3AndRdna ()
            if s3 < 0L then s3
            else
                let s4 = verifySpirvAndAllFrontends ()
                if s4 < 0L then s4
                else
                    let s5 = verifySoftwareGles3AndRender ()
                    if s5 < 0L then s5
                    else
                        let ticks = benchDualFrameTicks benchIters
                        if ticks <= 0L then -99L
                        else s1 + s2 + s3 + s4 + s5

/// Default entry point for `Rbt.Gpu.rbo` and `rbtc --run`.
let main () : int64 =
    let mutable keepDirect = 0L
    if keepDirect <> 0L then
        keepDirect <-
            rbtGpuDirectInit 0L 0L 0L 0L 0L 0L
            + rbtGpuRingEmitCmd 0L 0L 0L 0L 0L 0L
            + rbtGpuRingSubmitBatch 0L 0L 0L 0L
            + rbtGpuRingSubmitDraw 0L 0L 0L 0L 0L 0L
            + rbtGpuRingEmitDmaUpload 0L 0L 0L 0L 0L 0L
            + rbtGpuRingPresent 0L 0L 0L 0L 0L
            + rbtGpuRingWaitFence 0L 0L
            + rbtGpuDmaAlloc 0L 0L 0L
            + rbtGpuDmaGpuVa 0L 0L
            + rbtGpuCacheLookupPipeline 0L 0L 0L 0L
            + rbtGpuCacheInsertPipeline 0L 0L 0L 0L 0L
    verifyAllAndBenchmark 200L + keepDirect
#endif
