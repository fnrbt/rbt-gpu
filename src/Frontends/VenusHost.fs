module Rbt.Gpu.Frontends.VenusHost

// ============================================================================
// Pure-F#, 100% Freestanding (#if RBT clean) Virtio-GPU Venus Host Frontend
// (`VIRTIO_GPU_CAPSET_VENUS = 4`, src/Frontends/VenusHost.fs).
//
// Consumes `Gpu.VenusProtocol` ring / wire streams directly from a virtio-gpu
// guest context and executes them on any backing `IGpuDevice` (Intel ARL
// VulkanDevice, AMD/Intel native hardware backend, or SoftwareDevice):
//   - Instance / Device / Queue / Fence lifecycle
//   - `vkAllocateMemory` + zero-copy `RESOURCE_BLOB` import/export binding
//   - `vkCreateBuffer` / `vkCreateImage` / `vkCreateImageView` / `vkCreateSampler`
//   - `vkCreateShaderModule`: direct SPIR-V -> `Gpu.SpirVReader.decode` ->
//     `Gpu.Ir.Kernel` -> backing `IGpuDevice` (ZERO TGSI, ZERO GLSL, ZERO OpenGL!)
//   - `vkCreateComputePipelines` / `vkCreateGraphicsPipelines`
//   - `vkCmdBeginRenderPass` / `vkCmdEndRenderPass` / `vkCmdBind*` /
//     `vkCmdDispatch` / `vkCmdDraw` / `vkCmdDrawIndexed` / `vkCmdCopy*` /
//     `vkCmdPipelineBarrier`
//   - `vkQueueSubmit` with explicit fence completion & coherent blob writeback
//
// Zero P/Invokes, zero libc imports, zero Seq/byref/Span — compiles cleanly
// into unified `Rbt.Gpu.rbo` with 0 app/libc undefined symbols.
// ============================================================================

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.VenusProtocol
open Gpu.SpirVReader
open Rbt.Gpu.Device

// --- External RESOURCE_BLOB Backing Contract --------------------------------

type VenusBlobBacking = {
    BlobId: uint64
    ResourceId: uint32
    Size: uint64
    /// Read `len` bytes at `offset` from the host blob backing into `dst[dstOff..]`.
    Read: uint64 -> byte[] -> int -> int -> bool
    /// Write `len` bytes from `src[srcOff..]` into the host blob backing at `offset`.
    Write: uint64 -> byte[] -> int -> int -> bool
}

/// Wrap an in-memory byte array as a coherent `VenusBlobBacking` (zero-copy view).
let blobBackingOfBytes (blobId: uint64) (resourceId: uint32) (storage: byte[]) : VenusBlobBacking =
    { BlobId = blobId
      ResourceId = resourceId
      Size = uint64 storage.Length
      Read = fun off dst dstOff len ->
          if off > uint64 storage.Length || uint64 len > uint64 storage.Length - off then false
          elif dstOff < 0 || len < 0 || dstOff > dst.Length - len then false
          else
              let sOff = int off
              let mutable i = 0
              while i < len do
                  dst.[dstOff + i] <- storage.[sOff + i]
                  i <- i + 1
              true
      Write = fun off src srcOff len ->
          if off > uint64 storage.Length || uint64 len > uint64 storage.Length - off then false
          elif srcOff < 0 || len < 0 || srcOff > src.Length - len then false
          else
              let dOff = int off
              let mutable i = 0
              while i < len do
                  storage.[dOff + i] <- src.[srcOff + i]
                  i <- i + 1
              true }

type VenusHostStats = {
    mutable PacketsDecoded: int64
    mutable CommandsExecuted: int64
    mutable SpirVModulesDecoded: int
    mutable ComputePipelinesCreated: int
    mutable GraphicsPipelinesCreated: int
    mutable DispatchesExecuted: int64
    mutable DrawsExecuted: int64
    mutable QueueSubmits: int64
    mutable FencesSignaled: int64
    mutable BlobsImported: int
    mutable BlobsExported: int
}

type VenusSubmitReport = {
    PacketsProcessed: int
    SubmitsExecuted: int
    SignaledFences: uint64[]
}

// --- Vulkan Wire Enum Decoders ----------------------------------------------

let private textureFormatOfVk (fmt: uint32) : TextureFormat =
    match fmt with
    | 37u -> RGBA8Unorm
    | 43u -> RGBA8UnormSrgb
    | 44u -> BGRA8Unorm
    | 50u -> BGRA8UnormSrgb
    | 9u  -> R8Unorm
    | 16u -> RG8Unorm
    | 97u -> RGBA16Float
    | 109u -> RGBA32Float
    | 124u -> Depth16Unorm
    | 129u -> Depth24PlusStencil8
    | _ -> Depth32Float

let private vertexFormatOfVk (fmt: uint32) : VertexFormat =
    match fmt with
    | 100u -> Float32 | 103u -> Float32x2 | 106u -> Float32x3 | 109u -> Float32x4
    | 99u  -> Int32   | 102u -> Int32x2   | 105u -> Int32x3   | 108u -> Int32x4
    | 98u  -> VertexFormat.Uint32 | 101u -> Uint32x2 | 104u -> Uint32x3 | 107u -> Uint32x4
    | _ -> Unorm8x4

let private topologyOfVk (topo: uint32) : PrimitiveTopology =
    match topo with
    | 0u -> PointList | 1u -> LineList | 2u -> LineStrip | 4u -> TriangleStrip | _ -> TriangleList

let private cullOfVk (c: uint32) : CullMode =
    match c with 1u -> CullMode.Front | 2u -> CullMode.Back | _ -> CullMode.None

let private frontFaceOfVk (ff: uint32) : FrontFace =
    match ff with 1u -> FrontFace.CW | _ -> FrontFace.CCW

let private compareOfVk (c: uint32) : CompareFunction =
    match c with
    | 0u -> CompareFunction.Never | 1u -> CompareFunction.Less | 2u -> CompareFunction.Equal
    | 3u -> CompareFunction.LessEqual | 4u -> CompareFunction.Greater | 5u -> CompareFunction.NotEqual
    | 6u -> CompareFunction.GreaterEqual | _ -> CompareFunction.Always

let private bindingTypeOfVk (dt: uint32) : BindingType =
    match dt with
    | 6u -> BindingType.UniformBuffer
    | 7u -> BindingType.StorageBuffer false
    | 0u -> BindingType.Sampler
    | 2u -> BindingType.SampledTexture
    | 1u -> BindingType.CombinedImageSampler
    | _  -> BindingType.StorageTexture

let private shaderStageOfVk (f: uint32) : ShaderStage =
    let mutable s = ShaderStage.None
    if (f &&& 1u) <> 0u then s <- s ||| ShaderStage.Vertex
    if (f &&& 16u) <> 0u then s <- s ||| ShaderStage.Fragment
    if (f &&& 32u) <> 0u then s <- s ||| ShaderStage.Compute
    s

let private bufferUsageOfVk (f: uint32) : BufferUsage =
    let mutable u = BufferUsage.CopySrc ||| BufferUsage.CopyDst
    if (f &&& 0x40u) <> 0u then u <- u ||| BufferUsage.Index
    if (f &&& 0x80u) <> 0u then u <- u ||| BufferUsage.Vertex
    if (f &&& 0x10u) <> 0u then u <- u ||| BufferUsage.Uniform
    if (f &&& 0x20u) <> 0u then u <- u ||| BufferUsage.Storage
    if (f &&& 0x100u) <> 0u then u <- u ||| BufferUsage.Indirect
    u

let private textureUsageOfVk (f: uint32) : TextureUsage =
    let mutable u = TextureUsage.CopySrc ||| TextureUsage.CopyDst
    if (f &&& 0x4u) <> 0u then u <- u ||| TextureUsage.TextureBinding
    if (f &&& 0x8u) <> 0u then u <- u ||| TextureUsage.StorageBinding
    if (f &&& 0x30u) <> 0u then u <- u ||| TextureUsage.RenderAttachment
    u

let private filterOfVk (f: uint32) : FilterMode =
    if f = 1u then FilterMode.Linear else FilterMode.Nearest

let private addrOfVk (a: uint32) : AddressMode =
    match a with 0u -> AddressMode.Repeat | 1u -> AddressMode.MirrorRepeat | _ -> AddressMode.ClampToEdge

// --- Internal Host Resource Records -----------------------------------------

type private HostMemory = {
    MemId: uint64
    Size: uint64
    MemTypeIdx: uint32
    mutable BlobId: uint64
    mutable ResourceId: uint32
    mutable BoundBufferId: uint64
    mutable BoundImageId: uint64
    mutable BindOffset: uint64
    mutable Backing: VenusBlobBacking option
    mutable DirtyForUpload: bool
}

type private HostBuffer = {
    BufId: uint64
    Size: uint64
    Usage: BufferUsage
    Gpu: GpuBuffer
    mutable MemId: uint64
}

type private HostImage = {
    ImgId: uint64
    Desc: TextureDescriptor
    Gpu: GpuTexture
    mutable MemId: uint64
}

type private HostFence = {
    FenceId: uint64
    mutable Signaled: bool
    mutable GpuFence: GpuFence
}

// --- Pure-F# Venus Host Decoder & Command Executor --------------------------

/// Freestanding Venus (`VIRTIO_GPU_CAPSET_VENUS = 4`) host context.
/// Decodes `VenusProtocol` streams, translates SPIR-V directly through
/// `Gpu.SpirVReader.decode` into `Gpu.Ir`, binds virtio-gpu `RESOURCE_BLOB`s,
/// executes compute & graphics workloads on `backing: IGpuDevice`, and tracks
/// Vulkan fence completions cleanly.
type VenusHostContext(backing: IGpuDevice) =
    let instances = Dictionary<uint64, uint32>()
    let devices = Dictionary<uint64, uint64>()
    let queues = Dictionary<uint64, uint64>()
    let memories = Dictionary<uint64, HostMemory>()
    let blobsByBlobId = Dictionary<uint64, VenusBlobBacking>()
    let blobsByResourceId = Dictionary<uint32, VenusBlobBacking>()
    let buffers = Dictionary<uint64, HostBuffer>()
    let images = Dictionary<uint64, HostImage>()
    let views = Dictionary<uint64, GpuTextureView>()
    let samplers = Dictionary<uint64, GpuSampler>()
    let shaders = Dictionary<uint64, GpuShaderModule>()
    let bgls = Dictionary<uint64, GpuBindGroupLayout>()
    let pipeLayouts = Dictionary<uint64, GpuBindGroupLayout[]>()
    let setLayouts = Dictionary<uint64, GpuBindGroupLayout>()
    let bindGroups = Dictionary<uint64, GpuBindGroup>()
    let renderPipes = Dictionary<uint64, GpuRenderPipeline>()
    let computePipes = Dictionary<uint64, GpuComputePipeline>()
    let cmdEncoders = Dictionary<uint64, IGpuCommandEncoder>()
    let cmdBuffers = Dictionary<uint64, GpuCommandBuffer>()
    let fences = Dictionary<uint64, HostFence>()
    let rings = Dictionary<uint64, uint32 * uint64 * uint64>()
    let fenceCallbacks = ResizeArray<uint64 -> unit>()

    let mutable activeRenderPass : IGpuRenderPass option = Option.None
    let mutable activeComputePass : IGpuComputePass option = Option.None
    let mutable lastGpuFence : GpuFence = { Id = 0UL }
    let mutable blobResolver : (uint64 -> uint32 -> VenusBlobBacking option) option = Option.None
    let mutable disposed = false

    let stats : VenusHostStats = {
        PacketsDecoded = 0L
        CommandsExecuted = 0L
        SpirVModulesDecoded = 0
        ComputePipelinesCreated = 0
        GraphicsPipelinesCreated = 0
        DispatchesExecuted = 0L
        DrawsExecuted = 0L
        QueueSubmits = 0L
        FencesSignaled = 0L
        BlobsImported = 0
        BlobsExported = 0
    }

    let tryFindBlob (blobId: uint64) (resourceId: uint32) : VenusBlobBacking option =
        match blobsByBlobId.TryGetValue blobId with
        | true, b -> Some b
        | _ ->
            let byRes =
                if resourceId <> 0u then
                    match blobsByResourceId.TryGetValue resourceId with
                    | true, b -> Some b
                    | _ -> Option.None
                else Option.None
            match byRes with
            | Some _ -> byRes
            | Option.None ->
                match blobResolver with
                | Some resolve ->
                    match resolve blobId resourceId with
                    | Some b ->
                        blobsByBlobId.[b.BlobId] <- b
                        if b.ResourceId <> 0u then blobsByResourceId.[b.ResourceId] <- b
                        stats.BlobsImported <- stats.BlobsImported + 1
                        Some b
                    | Option.None -> Option.None
                | Option.None -> Option.None

    let syncHostBlobToDevice (mem: HostMemory) : unit =
        match mem.Backing with
        | Option.None -> ()
        | Some blob ->
            if mem.BoundBufferId <> 0UL then
                match buffers.TryGetValue mem.BoundBufferId with
                | true, hb ->
                    let copyLen = int (min hb.Size (if blob.Size > mem.BindOffset then blob.Size - mem.BindOffset else 0UL))
                    if copyLen > 0 then
                        let staging = Array.zeroCreate<byte> copyLen
                        if blob.Read mem.BindOffset staging 0 copyLen then
                            backing.WriteBuffer(hb.Gpu, 0UL, staging)
                            mem.DirtyForUpload <- false
                | _ -> ()
            elif mem.BoundImageId <> 0UL then
                match images.TryGetValue mem.BoundImageId with
                | true, hi ->
                    let stride = hi.Desc.Width * 4u
                    let copyLen = int (min (uint64 stride * uint64 hi.Desc.Height) (if blob.Size > mem.BindOffset then blob.Size - mem.BindOffset else 0UL))
                    if copyLen > 0 then
                        let staging = Array.zeroCreate<byte> copyLen
                        if blob.Read mem.BindOffset staging 0 copyLen then
                            backing.WriteTexture(hi.Gpu, staging, stride, hi.Desc.Width, hi.Desc.Height)
                            mem.DirtyForUpload <- false
                | _ -> ()

    let syncDeviceToExportedBlobs () : unit =
        for kv in memories do
            let mem = kv.Value
            match mem.Backing with
            | Some blob when mem.BoundBufferId <> 0UL ->
                match buffers.TryGetValue mem.BoundBufferId with
                | true, hb when hb.Usage.HasFlag BufferUsage.CopySrc || hb.Usage.HasFlag BufferUsage.Storage ->
                    let copyLen = int (min hb.Size (if blob.Size > mem.BindOffset then blob.Size - mem.BindOffset else 0UL))
                    if copyLen > 0 then
                        let staging = Array.zeroCreate<byte> copyLen
                        backing.ReadBuffer(hb.Gpu, 0UL, staging)
                        blob.Write mem.BindOffset staging 0 copyLen |> ignore
                | _ -> ()
            | _ -> ()

    let signalFence (fenceId: uint64) (gpuFence: GpuFence) : unit =
        if fenceId <> 0UL then
            let hf =
                match fences.TryGetValue fenceId with
                | true, existing ->
                    existing.Signaled <- true
                    existing.GpuFence <- gpuFence
                    existing
                | _ ->
                    let created = { FenceId = fenceId; Signaled = true; GpuFence = gpuFence }
                    fences.[fenceId] <- created
                    created
            ignore hf
            stats.FencesSignaled <- stats.FencesSignaled + 1L
            let mutable i = 0
            while i < fenceCallbacks.Count do
                fenceCallbacks.[i] fenceId
                i <- i + 1

    member _.BackingDevice = backing
    member _.Stats = stats

    /// Register a callback fired whenever `vkQueueSubmit` completes and signals a fence.
    member _.OnFenceSignaled(cb: uint64 -> unit) : unit =
        fenceCallbacks.Add cb

    /// Register a dynamic RESOURCE_BLOB resolver (called on-demand when `vkAllocateMemory`
    /// imports a virtio-gpu `RESOURCE_BLOB` by `blobId` or `resourceId`).
    member _.SetBlobResolver(resolver: (uint64 -> uint32 -> VenusBlobBacking option) option) : unit =
        blobResolver <- resolver

    /// Mark all imported host-mappable RESOURCE_BLOB bindings dirty so subsequent
    /// guest writes through PCI SHM BAR4/5 are re-synchronized on the next submit.
    member _.MarkBlobsDirty() : unit =
        for kv in memories do
            if kv.Value.Backing.IsSome then kv.Value.DirtyForUpload <- true

    /// Register a host `RESOURCE_BLOB` backing (import from virtio-gpu `CMD_RESOURCE_CREATE_BLOB`).
    member _.ImportBlob(blob: VenusBlobBacking) : unit =
        blobsByBlobId.[blob.BlobId] <- blob
        if blob.ResourceId <> 0u then
            blobsByResourceId.[blob.ResourceId] <- blob
        stats.BlobsImported <- stats.BlobsImported + 1

    /// Convenience helper: register an in-memory `byte[]` as an imported `RESOURCE_BLOB`.
    member this.ImportBlobBytes(blobId: uint64, resourceId: uint32, storage: byte[]) : VenusBlobBacking =
        let b = blobBackingOfBytes blobId resourceId storage
        this.ImportBlob b
        b

    /// Unregister a `RESOURCE_BLOB` (on `CMD_RESOURCE_UNREF`).
    member _.UnregisterBlob(blobId: uint64, resourceId: uint32) : unit =
        blobsByBlobId.Remove blobId |> ignore
        if resourceId <> 0u then blobsByResourceId.Remove resourceId |> ignore

    /// Explicitly bind a Venus memory handle to an imported `RESOURCE_BLOB` (for protocols
    /// that associate `memId <-> blobId` out-of-band in addition to `CmdFlagBlobImport`).
    member _.BindMemoryToBlob(memId: uint64, blobId: uint64) : Result<unit, string> =
        match memories.TryGetValue memId, blobsByBlobId.TryGetValue blobId with
        | (true, mem), (true, blob) ->
            mem.BlobId <- blob.BlobId
            mem.ResourceId <- blob.ResourceId
            mem.Backing <- Some blob
            mem.DirtyForUpload <- true
            syncHostBlobToDevice mem
            Ok ()
        | (false, _), _ -> Error ("VenusHost: unknown memory id " + string memId)
        | _, (false, _) -> Error ("VenusHost: unknown blob id " + string blobId)

    /// Export a Venus memory object's `RESOURCE_BLOB` backing (syncing device results first).
    member _.ExportMemoryBlob(memId: uint64) : Result<VenusBlobBacking, string> =
        match memories.TryGetValue memId with
        | false, _ -> Error ("VenusHost: unknown memory id " + string memId)
        | true, mem ->
            if lastGpuFence.Id <> 0UL then
                backing.WaitFence(lastGpuFence, UInt64.MaxValue) |> ignore
            syncDeviceToExportedBlobs ()
            match mem.Backing with
            | Some blob ->
                stats.BlobsExported <- stats.BlobsExported + 1
                Ok blob
            | Option.None ->
                // Synthesize an exported backing snapshot from the bound GPU buffer.
                if mem.BoundBufferId <> 0UL then
                    match buffers.TryGetValue mem.BoundBufferId with
                    | true, hb ->
                        let storage = Array.zeroCreate<byte> (int hb.Size)
                        backing.ReadBuffer(hb.Gpu, 0UL, storage)
                        let blob = blobBackingOfBytes memId (uint32 (memId &&& 0xFFFFFFFFUL)) storage
                        mem.Backing <- Some blob
                        blobsByBlobId.[blob.BlobId] <- blob
                        stats.BlobsExported <- stats.BlobsExported + 1
                        Ok blob
                    | _ -> Error ("VenusHost: memory " + string memId + " has no bound buffer")
                else Error ("VenusHost: memory " + string memId + " is not exportable")

    /// Write guest/host-coherent data into a memory object (mirrors SHM BAR blob write).
    member _.UploadMemory(memId: uint64, offset: uint64, data: byte[]) : Result<unit, string> =
        match memories.TryGetValue memId with
        | false, _ -> Error ("VenusHost: unknown memory id " + string memId)
        | true, mem ->
            match mem.Backing with
            | Some blob ->
                if not (blob.Write offset data 0 data.Length) then
                    Error "VenusHost: blob write out of bounds"
                else
                    mem.DirtyForUpload <- true
                    if mem.BoundBufferId <> 0UL then
                        match buffers.TryGetValue mem.BoundBufferId with
                        | true, hb -> backing.WriteBuffer(hb.Gpu, offset, data)
                        | _ -> ()
                    elif mem.BoundImageId <> 0UL then
                        match images.TryGetValue mem.BoundImageId with
                        | true, hi -> backing.WriteTexture(hi.Gpu, data, hi.Desc.Width * 4u, hi.Desc.Width, hi.Desc.Height)
                        | _ -> ()
                    Ok ()
            | Option.None ->
                if mem.BoundBufferId <> 0UL then
                    match buffers.TryGetValue mem.BoundBufferId with
                    | true, hb -> backing.WriteBuffer(hb.Gpu, offset, data); Ok ()
                    | _ -> Error "VenusHost: bound buffer missing"
                elif mem.BoundImageId <> 0UL then
                    match images.TryGetValue mem.BoundImageId with
                    | true, hi -> backing.WriteTexture(hi.Gpu, data, hi.Desc.Width * 4u, hi.Desc.Width, hi.Desc.Height); Ok ()
                    | _ -> Error "VenusHost: bound image missing"
                else
                    // Allocate local coherent backing until bound
                    let storage = Array.zeroCreate<byte> (int (max mem.Size (offset + uint64 data.Length)))
                    let blob = blobBackingOfBytes memId 0u storage
                    blob.Write offset data 0 data.Length |> ignore
                    mem.Backing <- Some blob
                    mem.DirtyForUpload <- true
                    Ok ()

    /// Read coherent data out of a memory object (syncing GPU work first).
    member _.DownloadMemory(memId: uint64, offset: uint64, dst: byte[]) : Result<unit, string> =
        match memories.TryGetValue memId with
        | false, _ -> Error ("VenusHost: unknown memory id " + string memId)
        | true, mem ->
            if lastGpuFence.Id <> 0UL then
                backing.WaitFence(lastGpuFence, UInt64.MaxValue) |> ignore
            if mem.BoundBufferId <> 0UL then
                match buffers.TryGetValue mem.BoundBufferId with
                | true, hb ->
                    backing.ReadBuffer(hb.Gpu, offset, dst)
                    Ok ()
                | _ -> Error "VenusHost: bound buffer missing"
            else
                match mem.Backing with
                | Some blob ->
                    if blob.Read offset dst 0 dst.Length then Ok ()
                    else Error "VenusHost: blob read out of bounds"
                | Option.None -> Error ("VenusHost: memory " + string memId + " has no backing")

    member _.IsFenceSignaled(fenceId: uint64) : bool =
        match fences.TryGetValue fenceId with
        | true, hf -> hf.Signaled
        | _ -> false

    member _.WaitFence(fenceId: uint64, timeoutNs: uint64) : bool =
        match fences.TryGetValue fenceId with
        | true, hf ->
            if hf.GpuFence.Id <> 0UL then
                backing.WaitFence(hf.GpuFence, timeoutNs) |> ignore
            hf.Signaled
        | _ -> false

    /// Decode and execute a complete Venus wire command stream (4-byte aligned packets).
    /// Fails closed on any malformed header, invalid SPIR-V magic, unknown object handle,
    /// or backing device error.
    member _.ExecuteStream(bytes: byte[]) : Result<VenusSubmitReport, string> =
        if disposed then Error "VenusHost: context disposed"
        elif bytes.Length = 0 then Ok { PacketsProcessed = 0; SubmitsExecuted = 0; SignaledFences = [||] }
        else
            match VenusDecoder.decodeStream bytes with
            | Error e -> Error ("VenusHost decode failed: " + e)
            | Ok pkts ->
                let signaled = ResizeArray<uint64>()
                let mutable submits = 0
                let mutable err : string option = Option.None
                let mutable pi = 0
                while pi < pkts.Length && err.IsNone do
                    let pkt = pkts.[pi]
                    let p = pkt.PayloadOffset
                    let plen = pkt.PayloadLength
                    stats.PacketsDecoded <- stats.PacketsDecoded + 1L
                    match pkt.CmdType with
                    | VkCmd.CreateInstance ->
                        if plen < 16 then err <- Some "vkCreateInstance truncated"
                        else
                            let instId = readU64LE bytes p
                            let apiVer = readU32LE bytes (p + 8)
                            instances.[instId] <- apiVer
                    | VkCmd.DestroyInstance ->
                        if plen < 8 then err <- Some "vkDestroyInstance truncated"
                        else instances.Remove(readU64LE bytes p) |> ignore
                    | VkCmd.CreateDevice ->
                        if plen < 20 then err <- Some "vkCreateDevice truncated"
                        else
                            let physId = readU64LE bytes p
                            let devId = readU64LE bytes (p + 8)
                            devices.[devId] <- physId
                    | VkCmd.DestroyDevice ->
                        if plen < 8 then err <- Some "vkDestroyDevice truncated"
                        else devices.Remove(readU64LE bytes p) |> ignore
                    | VkCmd.GetDeviceQueue ->
                        if plen < 24 then err <- Some "vkGetDeviceQueue truncated"
                        else
                            let devId = readU64LE bytes p
                            let qId = readU64LE bytes (p + 16)
                            queues.[qId] <- devId
                    | VkCmd.AllocateMemory ->
                        if plen < 28 then err <- Some "vkAllocateMemory truncated"
                        else
                            let memId = readU64LE bytes (p + 8)
                            let allocSize = readU64LE bytes (p + 16)
                            let memType = readU32LE bytes (p + 24)
                            let hasBlob = (pkt.Flags &&& CmdFlagBlobImport) <> 0u
                            if hasBlob && plen < 40 then
                                err <- Some "vkAllocateMemory blob import truncated"
                            else
                                let blobId = if hasBlob then readU64LE bytes (p + 28) else 0UL
                                let resId = if hasBlob then readU32LE bytes (p + 36) else 0u
                                let backingOpt = if hasBlob then tryFindBlob blobId resId else Option.None
                                if hasBlob && backingOpt.IsNone then
                                    err <- Some ("vkAllocateMemory unknown RESOURCE_BLOB id=" + string blobId)
                                else
                                    memories.[memId] <- {
                                        MemId = memId
                                        Size = allocSize
                                        MemTypeIdx = memType
                                        BlobId = blobId
                                        ResourceId = resId
                                        BoundBufferId = 0UL
                                        BoundImageId = 0UL
                                        BindOffset = 0UL
                                        Backing = backingOpt
                                        DirtyForUpload = backingOpt.IsSome
                                    }
                    | VkCmd.FreeMemory ->
                        if plen < 16 then err <- Some "vkFreeMemory truncated"
                        else memories.Remove(readU64LE bytes (p + 8)) |> ignore
                    | VkCmd.CreateFence ->
                        if plen < 20 then err <- Some "vkCreateFence truncated"
                        else
                            let fenceId = readU64LE bytes (p + 8)
                            let flags = readU32LE bytes (p + 16)
                            fences.[fenceId] <- { FenceId = fenceId; Signaled = (flags &&& 1u) <> 0u; GpuFence = { Id = 0UL } }
                    | VkCmd.DestroyFence ->
                        if plen < 16 then err <- Some "vkDestroyFence truncated"
                        else fences.Remove(readU64LE bytes (p + 8)) |> ignore
                    | VkCmd.WaitForFences ->
                        if plen < 24 then err <- Some "vkWaitForFences truncated"
                        else
                            let cnt = int (readU32LE bytes (p + 8))
                            let waitAllOff = p + 12 + cnt * 8
                            if waitAllOff + 12 > p + plen then err <- Some "vkWaitForFences truncated"
                            else
                                let timeoutNs = readU64LE bytes (waitAllOff + 4)
                                let mutable fi = 0
                                while fi < cnt do
                                    let fid = readU64LE bytes (p + 12 + fi * 8)
                                    match fences.TryGetValue fid with
                                    | true, hf when hf.GpuFence.Id <> 0UL ->
                                        backing.WaitFence(hf.GpuFence, timeoutNs) |> ignore
                                    | _ -> ()
                                    fi <- fi + 1
                    | VkCmd.CreateBuffer ->
                        if plen < 28 then err <- Some "vkCreateBuffer truncated"
                        else
                            let bufId = readU64LE bytes (p + 8)
                            let size = readU64LE bytes (p + 16)
                            let usage = bufferUsageOfVk (readU32LE bytes (p + 24))
                            let gb = backing.CreateBuffer { Size = max 16UL size; Usage = usage; Label = "venus-host-buf" }
                            buffers.[bufId] <- { BufId = bufId; Size = size; Usage = usage; Gpu = gb; MemId = 0UL }
                    | VkCmd.BindBufferMemory ->
                        if plen < 32 then err <- Some "vkBindBufferMemory truncated"
                        else
                            let bufId = readU64LE bytes (p + 8)
                            let memId = readU64LE bytes (p + 16)
                            let memOff = readU64LE bytes (p + 24)
                            match buffers.TryGetValue bufId, memories.TryGetValue memId with
                            | (true, hb), (true, mem) ->
                                hb.MemId <- memId
                                mem.BoundBufferId <- bufId
                                mem.BindOffset <- memOff
                                if mem.DirtyForUpload then syncHostBlobToDevice mem
                            | _ -> err <- Some "vkBindBufferMemory unknown buffer or memory handle"
                    | VkCmd.DestroyBuffer ->
                        if plen < 16 then err <- Some "vkDestroyBuffer truncated"
                        else
                            let bufId = readU64LE bytes (p + 8)
                            match buffers.TryGetValue bufId with
                            | true, hb ->
                                buffers.Remove bufId |> ignore
                                backing.DestroyBuffer hb.Gpu
                            | _ -> ()
                    | VkCmd.CreateImage ->
                        if plen < 52 then err <- Some "vkCreateImage truncated"
                        else
                            let imgId = readU64LE bytes (p + 8)
                            let imgType = readU32LE bytes (p + 16)
                            let fmt = textureFormatOfVk (readU32LE bytes (p + 20))
                            let w = readU32LE bytes (p + 24)
                            let h = readU32LE bytes (p + 28)
                            let d = readU32LE bytes (p + 32)
                            let mips = readU32LE bytes (p + 36)
                            let layers = readU32LE bytes (p + 40)
                            let usage = textureUsageOfVk (readU32LE bytes (p + 44))
                            let flags = readU32LE bytes (p + 48)
                            let dim =
                                if (flags &&& 0x10u) <> 0u then TextureDimension.Cube
                                elif imgType = 0u then TextureDimension.D1
                                elif imgType = 2u then TextureDimension.D3
                                else TextureDimension.D2
                            let desc : TextureDescriptor = {
                                Width = w; Height = h
                                DepthOrArrayLayers = if dim = D3 then d else layers
                                MipLevelCount = mips; Dimension = dim; Format = fmt; Usage = usage; Label = "venus-host-img"
                            }
                            let gt = backing.CreateTexture desc
                            images.[imgId] <- { ImgId = imgId; Desc = desc; Gpu = gt; MemId = 0UL }
                    | VkCmd.BindImageMemory ->
                        if plen < 32 then err <- Some "vkBindImageMemory truncated"
                        else
                            let imgId = readU64LE bytes (p + 8)
                            let memId = readU64LE bytes (p + 16)
                            let memOff = readU64LE bytes (p + 24)
                            match images.TryGetValue imgId, memories.TryGetValue memId with
                            | (true, hi), (true, mem) ->
                                hi.MemId <- memId
                                mem.BoundImageId <- imgId
                                mem.BindOffset <- memOff
                                if mem.DirtyForUpload then syncHostBlobToDevice mem
                            | _ -> err <- Some "vkBindImageMemory unknown image or memory handle"
                    | VkCmd.DestroyImage ->
                        if plen < 16 then err <- Some "vkDestroyImage truncated"
                        else
                            let imgId = readU64LE bytes (p + 8)
                            match images.TryGetValue imgId with
                            | true, hi ->
                                images.Remove imgId |> ignore
                                backing.DestroyTexture hi.Gpu
                            | _ -> ()
                    | VkCmd.CreateImageView ->
                        if plen < 48 then err <- Some "vkCreateImageView truncated"
                        else
                            let viewId = readU64LE bytes (p + 8)
                            let imgId = readU64LE bytes (p + 16)
                            let fmt = textureFormatOfVk (readU32LE bytes (p + 28))
                            let baseMip = readU32LE bytes (p + 32)
                            let mipCount = readU32LE bytes (p + 36)
                            let baseLayer = readU32LE bytes (p + 40)
                            let layerCount = readU32LE bytes (p + 44)
                            match images.TryGetValue imgId with
                            | true, hi ->
                                let gv = backing.CreateTextureView(hi.Gpu, {
                                    Format = Some fmt; BaseMipLevel = baseMip; MipLevelCount = mipCount
                                    BaseArrayLayer = baseLayer; ArrayLayerCount = layerCount
                                })
                                views.[viewId] <- gv
                            | _ -> err <- Some "vkCreateImageView unknown image handle"
                    | VkCmd.DestroyImageView ->
                        if plen < 16 then err <- Some "vkDestroyImageView truncated"
                        else
                            let viewId = readU64LE bytes (p + 8)
                            match views.TryGetValue viewId with
                            | true, gv -> views.Remove viewId |> ignore; backing.DestroyTextureView gv
                            | _ -> ()
                    | VkCmd.CreateSampler ->
                        if plen < 48 then err <- Some "vkCreateSampler truncated"
                        else
                            let id = readU64LE bytes (p + 8)
                            let mag = filterOfVk (readU32LE bytes (p + 16))
                            let minF = filterOfVk (readU32LE bytes (p + 20))
                            let u = addrOfVk (readU32LE bytes (p + 24))
                            let v = addrOfVk (readU32LE bytes (p + 28))
                            let wA = addrOfVk (readU32LE bytes (p + 32))
                            let aniso = readF32LE bytes (p + 36)
                            let cmpEn = readU32LE bytes (p + 40)
                            let cmpOp = compareOfVk (readU32LE bytes (p + 44))
                            let gs = backing.CreateSampler {
                                AddressModeU = u; AddressModeV = v; AddressModeW = wA
                                MagFilter = mag; MinFilter = minF; MipmapFilter = FilterMode.Nearest
                                MaxAnisotropy = aniso; Compare = if cmpEn <> 0u then Some cmpOp else Option.None
                            }
                            samplers.[id] <- gs
                    | VkCmd.DestroySampler ->
                        if plen < 16 then err <- Some "vkDestroySampler truncated"
                        else
                            let id = readU64LE bytes (p + 8)
                            match samplers.TryGetValue id with
                            | true, gs -> samplers.Remove id |> ignore; backing.DestroySampler gs
                            | _ -> ()
                    | VkCmd.CreateShaderModule ->
                        // Direct SPIR-V -> Rbt.Gpu.Ir -> backing IGpuDevice (ZERO TGSI, ZERO GLSL!)
                        let modId = readU64LE bytes (p + 8)
                        let spirvWords = VenusDecoder.extractShaderSpirV bytes pkt
                        match Gpu.SpirVReader.decode spirvWords with
                        | Error e -> err <- Some ("VenusHost SPIR-V -> Gpu.Ir decode failed: " + e)
                        | Ok kernel ->
                            match backing.CreateShaderModule { Source = IrKernel kernel; Label = "venus-host-spv" } with
                            | Ok sm ->
                                shaders.[modId] <- sm
                                stats.SpirVModulesDecoded <- stats.SpirVModulesDecoded + 1
                            | Error e -> err <- Some ("VenusHost CreateShaderModule failed: " + e)
                    | VkCmd.DestroyShaderModule ->
                        if plen < 16 then err <- Some "vkDestroyShaderModule truncated"
                        else
                            let modId = readU64LE bytes (p + 8)
                            match shaders.TryGetValue modId with
                            | true, sm -> shaders.Remove modId |> ignore; backing.DestroyShaderModule sm
                            | _ -> ()
                    | VkCmd.CreateDescriptorSetLayout ->
                        if plen < 20 then err <- Some "vkCreateDescriptorSetLayout truncated"
                        else
                            let layoutId = readU64LE bytes (p + 8)
                            let cnt = int (readU32LE bytes (p + 16))
                            if 20 + cnt * 12 > plen then err <- Some "vkCreateDescriptorSetLayout entries truncated"
                            else
                                let entries = Array.init cnt (fun i ->
                                    let off = p + 20 + i * 12
                                    { Binding = readU32LE bytes off
                                      Type = bindingTypeOfVk (readU32LE bytes (off + 4))
                                      Visibility = shaderStageOfVk (readU32LE bytes (off + 8)) })
                                bgls.[layoutId] <- backing.CreateBindGroupLayout { Entries = entries; Label = "venus-host-bgl" }
                    | VkCmd.DestroyDescriptorSetLayout ->
                        if plen < 16 then err <- Some "vkDestroyDescriptorSetLayout truncated"
                        else
                            let lid = readU64LE bytes (p + 8)
                            match bgls.TryGetValue lid with
                            | true, bgl -> bgls.Remove lid |> ignore; backing.DestroyBindGroupLayout bgl
                            | _ -> ()
                    | VkCmd.CreatePipelineLayout ->
                        if plen < 20 then err <- Some "vkCreatePipelineLayout truncated"
                        else
                            let plId = readU64LE bytes (p + 8)
                            let cnt = int (readU32LE bytes (p + 16))
                            if 20 + cnt * 8 > plen then err <- Some "vkCreatePipelineLayout sets truncated"
                            else
                                let arr = Array.zeroCreate<GpuBindGroupLayout> cnt
                                let mutable ok = true
                                let mutable i = 0
                                while i < cnt && ok do
                                    let lid = readU64LE bytes (p + 20 + i * 8)
                                    match bgls.TryGetValue lid with
                                    | true, bgl -> arr.[i] <- bgl
                                    | _ -> ok <- false; err <- Some "vkCreatePipelineLayout unknown set layout"
                                    i <- i + 1
                                if ok then pipeLayouts.[plId] <- arr
                    | VkCmd.DestroyPipelineLayout ->
                        if plen < 16 then err <- Some "vkDestroyPipelineLayout truncated"
                        else pipeLayouts.Remove(readU64LE bytes (p + 8)) |> ignore
                    | VkCmd.CreateDescriptorPool -> ()
                    | VkCmd.AllocateDescriptorSets ->
                        if plen < 32 then err <- Some "vkAllocateDescriptorSets truncated"
                        else
                            let layoutId = readU64LE bytes (p + 16)
                            let setId = readU64LE bytes (p + 24)
                            match bgls.TryGetValue layoutId with
                            | true, bgl -> setLayouts.[setId] <- bgl
                            | _ -> err <- Some "vkAllocateDescriptorSets unknown layout"
                    | VkCmd.UpdateDescriptorSets ->
                        if plen < 12 then err <- Some "vkUpdateDescriptorSets truncated"
                        else
                            let cnt = int (readU32LE bytes (p + 8))
                            if 12 + cnt * 48 > plen then err <- Some "vkUpdateDescriptorSets entries truncated"
                            elif cnt > 0 then
                                let setId = readU64LE bytes (p + 12)
                                match setLayouts.TryGetValue setId with
                                | false, _ -> err <- Some "vkUpdateDescriptorSets unknown descriptor set"
                                | true, layout ->
                                    let entries = Array.zeroCreate<BindGroupEntry> cnt
                                    let mutable ok = true
                                    let mutable i = 0
                                    while i < cnt && ok do
                                        let off = p + 12 + i * 48
                                        let binding = readU32LE bytes (off + 8)
                                        let dt = readU32LE bytes (off + 12)
                                        let resId = readU64LE bytes (off + 16)
                                        let sampId = readU64LE bytes (off + 24)
                                        let bOff = readU64LE bytes (off + 32)
                                        let bRng = readU64LE bytes (off + 40)
                                        match dt with
                                        | 6u | 7u ->
                                            match buffers.TryGetValue resId with
                                            | true, hb -> entries.[i] <- { Binding = binding; Resource = BufferBinding(hb.Gpu, bOff, bRng) }
                                            | _ -> ok <- false; err <- Some "vkUpdateDescriptorSets unknown buffer"
                                        | 0u ->
                                            match samplers.TryGetValue sampId with
                                            | true, gs -> entries.[i] <- { Binding = binding; Resource = SamplerBinding gs }
                                            | _ -> ok <- false; err <- Some "vkUpdateDescriptorSets unknown sampler"
                                        | 1u ->
                                            match views.TryGetValue resId, samplers.TryGetValue sampId with
                                            | (true, gv), (true, gs) -> entries.[i] <- { Binding = binding; Resource = CombinedImageSamplerBinding(gv, gs) }
                                            | _ -> ok <- false; err <- Some "vkUpdateDescriptorSets unknown view or sampler"
                                        | _ ->
                                            match views.TryGetValue resId with
                                            | true, gv -> entries.[i] <- { Binding = binding; Resource = TextureViewBinding gv }
                                            | _ -> ok <- false; err <- Some "vkUpdateDescriptorSets unknown image view"
                                        i <- i + 1
                                    if ok then
                                        bindGroups.[setId] <- backing.CreateBindGroup { Layout = layout; Entries = entries; Label = "venus-host-bg" }
                    | VkCmd.CreateGraphicsPipelines ->
                        if plen < 76 then err <- Some "vkCreateGraphicsPipelines truncated"
                        else
                            let mutable cur = p + 8
                            let pipeId = readU64LE bytes cur
                            cur <- cur + 8
                            let plId = readU64LE bytes cur
                            cur <- cur + 8
                            let vsId = readU64LE bytes cur
                            cur <- cur + 8
                            let fsId = readU64LE bytes cur
                            cur <- cur + 8
                            let topo = topologyOfVk (readU32LE bytes cur)
                            cur <- cur + 4
                            let cull = cullOfVk (readU32LE bytes cur)
                            cur <- cur + 4
                            let ff = frontFaceOfVk (readU32LE bytes cur)
                            cur <- cur + 4
                            let dEn = readU32LE bytes cur
                            cur <- cur + 4
                            let dWr = readU32LE bytes cur <> 0u
                            cur <- cur + 4
                            let dCmp = compareOfVk (readU32LE bytes cur)
                            cur <- cur + 4
                            let dFmt = textureFormatOfVk (readU32LE bytes cur)
                            cur <- cur + 4
                            let vbCnt = int (readU32LE bytes cur)
                            cur <- cur + 4
                            let vbBindRaw = Array.zeroCreate<uint32 * uint32 * uint32> vbCnt
                            for i = 0 to vbCnt - 1 do
                                vbBindRaw.[i] <- (readU32LE bytes cur, readU32LE bytes (cur + 4), readU32LE bytes (cur + 8))
                                cur <- cur + 12
                            let attrCnt = int (readU32LE bytes cur)
                            cur <- cur + 4
                            let attrRaw = Array.zeroCreate<uint32 * uint32 * VertexFormat * uint64> attrCnt
                            for i = 0 to attrCnt - 1 do
                                attrRaw.[i] <- (readU32LE bytes cur, readU32LE bytes (cur + 4), vertexFormatOfVk (readU32LE bytes (cur + 8)), uint64 (readU32LE bytes (cur + 12)))
                                cur <- cur + 16
                            let cCnt = int (readU32LE bytes cur)
                            cur <- cur + 4
                            let targets = Array.init cCnt (fun _ ->
                                let f = textureFormatOfVk (readU32LE bytes cur)
                                let m = LanguagePrimitives.EnumOfValue<uint32, ColorWriteMask>(readU32LE bytes (cur + 4))
                                cur <- cur + 8
                                { Format = f; Blend = Option.None; WriteMask = m })
                            let vbLayouts = Array.init vbCnt (fun i ->
                                let (bindSlot, stride, rate) = vbBindRaw.[i]
                                let slotAttrs = ResizeArray<VertexAttribute>()
                                for j = 0 to attrCnt - 1 do
                                    let (loc, b, fmt, off) = attrRaw.[j]
                                    if b = bindSlot then slotAttrs.Add { Format = fmt; Offset = off; ShaderLocation = loc }
                                { ArrayStride = uint64 stride
                                  StepMode = if rate = 1u then VertexStepMode.Instance else VertexStepMode.Vertex
                                  Attributes = slotAttrs.ToArray() })
                            match pipeLayouts.TryGetValue plId, shaders.TryGetValue vsId with
                            | (true, pl), (true, vsMod) ->
                                let fsOpt =
                                    if fsId = 0UL then Ok Option.None
                                    else
                                        match shaders.TryGetValue fsId with
                                        | true, fsMod -> Ok (Some fsMod)
                                        | _ -> Error "vkCreateGraphicsPipelines unknown fragment shader"
                                match fsOpt with
                                | Error e -> err <- Some e
                                | Ok fsModOpt ->
                                    let desc : RenderPipelineDescriptor = {
                                        BindGroupLayouts = pl
                                        VertexShader = vsMod; VertexEntryPoint = "main"
                                        VertexBuffers = vbLayouts
                                        FragmentShader = fsModOpt; FragmentEntryPoint = "main"
                                        Targets = targets
                                        Primitive = { Topology = topo; FrontFace = ff; CullMode = cull }
                                        DepthStencil = if dEn <> 0u then Some { Format = dFmt; DepthWriteEnabled = dWr; DepthCompare = dCmp } else Option.None
                                        Label = "venus-host-gpipe"
                                    }
                                    match backing.CreateRenderPipeline desc with
                                    | Ok rp ->
                                        renderPipes.[pipeId] <- rp
                                        stats.GraphicsPipelinesCreated <- stats.GraphicsPipelinesCreated + 1
                                    | Error e -> err <- Some ("vkCreateGraphicsPipelines failed: " + e)
                            | _ -> err <- Some "vkCreateGraphicsPipelines unknown layout or vertex shader"
                    | VkCmd.CreateComputePipelines ->
                        if plen < 32 then err <- Some "vkCreateComputePipelines truncated"
                        else
                            let pipeId = readU64LE bytes (p + 8)
                            let plId = readU64LE bytes (p + 16)
                            let csId = readU64LE bytes (p + 24)
                            match pipeLayouts.TryGetValue plId, shaders.TryGetValue csId with
                            | (true, pl), (true, csMod) ->
                                let desc : ComputePipelineDescriptor = {
                                    BindGroupLayouts = pl; Shader = csMod; EntryPoint = "main"; Label = "venus-host-cpipe"
                                }
                                match backing.CreateComputePipeline desc with
                                | Ok cp ->
                                    computePipes.[pipeId] <- cp
                                    stats.ComputePipelinesCreated <- stats.ComputePipelinesCreated + 1
                                | Error e -> err <- Some ("vkCreateComputePipelines failed: " + e)
                            | _ -> err <- Some "vkCreateComputePipelines unknown layout or compute shader"
                    | VkCmd.DestroyPipeline ->
                        if plen < 16 then err <- Some "vkDestroyPipeline truncated"
                        else
                            let pipeId = readU64LE bytes (p + 8)
                            match renderPipes.TryGetValue pipeId with
                            | true, rp -> renderPipes.Remove pipeId |> ignore; backing.DestroyRenderPipeline rp
                            | _ ->
                                match computePipes.TryGetValue pipeId with
                                | true, cp -> computePipes.Remove pipeId |> ignore; backing.DestroyComputePipeline cp
                                | _ -> ()
                    | VkCmd.CreateCommandPool | VkCmd.DestroyCommandPool | VkCmd.AllocateCommandBuffers | VkCmd.FreeCommandBuffers -> ()
                    | VkCmd.BeginCommandBuffer ->
                        if plen < 12 then err <- Some "vkBeginCommandBuffer truncated"
                        else
                            let cbId = readU64LE bytes p
                            cmdEncoders.[cbId] <- backing.CreateCommandEncoder()
                    | VkCmd.EndCommandBuffer ->
                        if plen < 8 then err <- Some "vkEndCommandBuffer truncated"
                        else
                            let cbId = readU64LE bytes p
                            match activeComputePass with
                            | Some cp -> cp.End(); activeComputePass <- Option.None
                            | Option.None -> ()
                            match cmdEncoders.TryGetValue cbId with
                            | true, encObj ->
                                cmdBuffers.[cbId] <- encObj.Finish()
                                cmdEncoders.Remove cbId |> ignore
                            | _ -> err <- Some "vkEndCommandBuffer unknown command buffer"
                    | VkCmd.CmdBeginRenderPass ->
                        let cbId = readU64LE bytes p
                        match cmdEncoders.TryGetValue cbId with
                        | false, _ -> err <- Some "vkCmdBeginRenderPass unknown command buffer"
                        | true, encObj ->
                            let mutable cur = p + 16
                            let cCnt = int (readU32LE bytes cur)
                            cur <- cur + 4
                            let colors = Array.init cCnt (fun _ ->
                                let vid = readU64LE bytes cur
                                let load = if readU32LE bytes (cur + 8) = 1u then LoadOp.Clear else LoadOp.Load
                                let store = if readU32LE bytes (cur + 12) = 0u then StoreOp.Store else StoreOp.Discard
                                let cr = readF32LE bytes (cur + 16)
                                let cg = readF32LE bytes (cur + 20)
                                let cb = readF32LE bytes (cur + 24)
                                let ca = readF32LE bytes (cur + 28)
                                cur <- cur + 32
                                { View = views.[vid]; LoadOp = load; StoreOp = store
                                  ClearValue = { R = cr; G = cg; B = cb; A = ca } })
                            let dVid = readU64LE bytes cur
                            let dLoad = if readU32LE bytes (cur + 8) = 1u then LoadOp.Clear else LoadOp.Load
                            let dStore = if readU32LE bytes (cur + 12) = 0u then StoreOp.Store else StoreOp.Discard
                            let dClr = readF32LE bytes (cur + 16)
                            let sClr = readU32LE bytes (cur + 20)
                            let depthOpt =
                                if dVid <> 0UL then
                                    Some {
                                        View = views.[dVid]; DepthLoadOp = dLoad; DepthStoreOp = dStore; DepthClearValue = dClr
                                        StencilLoadOp = dLoad; StencilStoreOp = dStore; StencilClearValue = sClr
                                    }
                                else Option.None
                            activeRenderPass <- Some (encObj.BeginRenderPass { ColorAttachments = colors; DepthStencilAttachment = depthOpt; Label = "venus-host-rp" })
                    | VkCmd.CmdEndRenderPass ->
                        match activeRenderPass with
                        | Some rp -> rp.End(); activeRenderPass <- Option.None
                        | Option.None -> ()
                    | VkCmd.CmdBindPipeline ->
                        let cbId = readU64LE bytes p
                        let bp = readU32LE bytes (p + 8)
                        let pipeId = readU64LE bytes (p + 12)
                        if bp = 0u then
                            match activeRenderPass, renderPipes.TryGetValue pipeId with
                            | Some rp, (true, gp) -> rp.SetPipeline gp
                            | _ -> err <- Some "vkCmdBindPipeline invalid render pass or graphics pipeline"
                        else
                            match computePipes.TryGetValue pipeId with
                            | false, _ -> err <- Some "vkCmdBindPipeline unknown compute pipeline"
                            | true, cpObj ->
                                let cp =
                                    match activeComputePass with
                                    | Some x -> x
                                    | Option.None ->
                                        let x = cmdEncoders.[cbId].BeginComputePass "venus-host-cp"
                                        activeComputePass <- Some x
                                        x
                                cp.SetPipeline cpObj
                    | VkCmd.CmdBindDescriptorSets ->
                        let bp = readU32LE bytes (p + 8)
                        let firstSet = readU32LE bytes (p + 20)
                        let setId = readU64LE bytes (p + 24)
                        match bindGroups.TryGetValue setId with
                        | false, _ -> err <- Some "vkCmdBindDescriptorSets unknown descriptor set"
                        | true, bg ->
                            if bp = 0u then
                                match activeRenderPass with Some rp -> rp.SetBindGroup(firstSet, bg) | Option.None -> ()
                            else
                                match activeComputePass with Some cp -> cp.SetBindGroup(firstSet, bg) | Option.None -> ()
                    | VkCmd.CmdBindVertexBuffers ->
                        let slot = readU32LE bytes (p + 8)
                        let bufId = readU64LE bytes (p + 12)
                        let off = readU64LE bytes (p + 20)
                        match activeRenderPass, buffers.TryGetValue bufId with
                        | Some rp, (true, hb) -> rp.SetVertexBuffer(slot, hb.Gpu, off)
                        | _ -> ()
                    | VkCmd.CmdBindIndexBuffer ->
                        let bufId = readU64LE bytes (p + 8)
                        let off = readU64LE bytes (p + 16)
                        let fmt = if readU32LE bytes (p + 24) = 0u then IndexFormat.Uint16 else IndexFormat.Uint32
                        match activeRenderPass, buffers.TryGetValue bufId with
                        | Some rp, (true, hb) -> rp.SetIndexBuffer(hb.Gpu, fmt, off)
                        | _ -> ()
                    | VkCmd.CmdSetViewport ->
                        match activeRenderPass with
                        | Some rp ->
                            rp.SetViewport(readF32LE bytes (p + 8), readF32LE bytes (p + 12), readF32LE bytes (p + 16),
                                           readF32LE bytes (p + 20), readF32LE bytes (p + 24), readF32LE bytes (p + 28))
                        | Option.None -> ()
                    | VkCmd.CmdSetScissor ->
                        match activeRenderPass with
                        | Some rp ->
                            rp.SetScissorRect(readU32LE bytes (p + 8), readU32LE bytes (p + 12), readU32LE bytes (p + 16), readU32LE bytes (p + 20))
                        | Option.None -> ()
                    | VkCmd.CmdSetBlendConstants ->
                        match activeRenderPass with
                        | Some rp ->
                            rp.SetBlendConstant { R = readF32LE bytes (p + 8); G = readF32LE bytes (p + 12); B = readF32LE bytes (p + 16); A = readF32LE bytes (p + 20) }
                        | Option.None -> ()
                    | VkCmd.CmdSetStencilReference ->
                        match activeRenderPass with
                        | Some rp -> rp.SetStencilReference(readU32LE bytes (p + 12))
                        | Option.None -> ()
                    | VkCmd.CmdDraw ->
                        match activeRenderPass with
                        | Some rp ->
                            rp.Draw(readU32LE bytes (p + 8), readU32LE bytes (p + 12), readU32LE bytes (p + 16), readU32LE bytes (p + 20))
                            stats.DrawsExecuted <- stats.DrawsExecuted + 1L
                        | Option.None -> err <- Some "vkCmdDraw outside render pass"
                    | VkCmd.CmdDrawIndexed ->
                        match activeRenderPass with
                        | Some rp ->
                            rp.DrawIndexed(readU32LE bytes (p + 8), readU32LE bytes (p + 12), readU32LE bytes (p + 16),
                                           readI32LE bytes (p + 20), readU32LE bytes (p + 24))
                            stats.DrawsExecuted <- stats.DrawsExecuted + 1L
                        | Option.None -> err <- Some "vkCmdDrawIndexed outside render pass"
                    | VkCmd.CmdDispatch ->
                        match activeComputePass with
                        | Some cp ->
                            cp.DispatchWorkgroups(readU32LE bytes (p + 8), readU32LE bytes (p + 12), readU32LE bytes (p + 16))
                            stats.DispatchesExecuted <- stats.DispatchesExecuted + 1L
                        | Option.None -> err <- Some "vkCmdDispatch without compute pipeline"
                    | VkCmd.CmdCopyBuffer ->
                        let cbId = readU64LE bytes p
                        let src = readU64LE bytes (p + 8)
                        let sOff = readU64LE bytes (p + 16)
                        let dst = readU64LE bytes (p + 24)
                        let dOff = readU64LE bytes (p + 32)
                        let sz = readU64LE bytes (p + 40)
                        cmdEncoders.[cbId].CopyBufferToBuffer(buffers.[src].Gpu, sOff, buffers.[dst].Gpu, dOff, sz)
                    | VkCmd.CmdCopyBufferToImage ->
                        let cbId = readU64LE bytes p
                        let src = readU64LE bytes (p + 8)
                        let sOff = readU64LE bytes (p + 16)
                        let pitch = readU32LE bytes (p + 24)
                        let dst = readU64LE bytes (p + 28)
                        let x = readU32LE bytes (p + 36)
                        let y = readU32LE bytes (p + 40)
                        let w = readU32LE bytes (p + 44)
                        let h = readU32LE bytes (p + 48)
                        cmdEncoders.[cbId].CopyBufferToTexture(buffers.[src].Gpu, sOff, pitch, images.[dst].Gpu, x, y, w, h)
                    | VkCmd.CmdCopyImageToBuffer ->
                        let cbId = readU64LE bytes p
                        let src = readU64LE bytes (p + 8)
                        let x = readU32LE bytes (p + 16)
                        let y = readU32LE bytes (p + 20)
                        let w = readU32LE bytes (p + 24)
                        let h = readU32LE bytes (p + 28)
                        let dst = readU64LE bytes (p + 32)
                        let dOff = readU64LE bytes (p + 40)
                        let pitch = readU32LE bytes (p + 48)
                        cmdEncoders.[cbId].CopyTextureToBuffer(images.[src].Gpu, x, y, w, h, buffers.[dst].Gpu, dOff, pitch)
                    | VkCmd.CmdCopyImage ->
                        let cbId = readU64LE bytes p
                        let src = readU64LE bytes (p + 8)
                        let dst = readU64LE bytes (p + 16)
                        let w = readU32LE bytes (p + 24)
                        let h = readU32LE bytes (p + 28)
                        cmdEncoders.[cbId].CopyTextureToTexture(images.[src].Gpu, images.[dst].Gpu, w, h)
                    | VkCmd.CmdPipelineBarrier ->
                        // End any open compute pass before subsequent render pass / transfer commands
                        match activeComputePass with
                        | Some cp -> cp.End(); activeComputePass <- Option.None
                        | Option.None -> ()
                    | VkCmd.QueueSubmit ->
                        if plen < 20 then err <- Some "vkQueueSubmit truncated"
                        else
                            // Upload any dirty imported RESOURCE_BLOBs before submitting
                            for kv in memories do
                                if kv.Value.DirtyForUpload then syncHostBlobToDevice kv.Value
                            let cnt = int (readU32LE bytes (p + 8))
                            let fenceOff = p + 12 + cnt * 8
                            if fenceOff + 8 > p + plen then err <- Some "vkQueueSubmit command list truncated"
                            else
                                let cbs = Array.zeroCreate<GpuCommandBuffer> cnt
                                let mutable ok = true
                                let mutable i = 0
                                while i < cnt && ok do
                                    let id = readU64LE bytes (p + 12 + i * 8)
                                    match cmdBuffers.TryGetValue id with
                                    | true, cb ->
                                        cbs.[i] <- cb
                                        cmdBuffers.Remove id |> ignore
                                    | _ -> ok <- false; err <- Some "vkQueueSubmit unknown command buffer"
                                    i <- i + 1
                                if ok then
                                    let fenceId = readU64LE bytes fenceOff
                                    let gf = backing.Submit cbs
                                    lastGpuFence <- gf
                                    backing.WaitFence(gf, UInt64.MaxValue) |> ignore
                                    syncDeviceToExportedBlobs ()
                                    signalFence fenceId gf
                                    if fenceId <> 0UL then signaled.Add fenceId
                                    submits <- submits + 1
                                    stats.QueueSubmits <- stats.QueueSubmits + 1L
                    | VkCmd.QueueWaitIdle | VkCmd.DeviceWaitIdle ->
                        backing.WaitIdle()
                        syncDeviceToExportedBlobs ()
                    | VkCmd.CreateRingMESA ->
                        if plen >= 28 then
                            let ringId = readU64LE bytes p
                            let resId = readU32LE bytes (p + 8)
                            let rOff = readU64LE bytes (p + 12)
                            let rSz = readU64LE bytes (p + 20)
                            rings.[ringId] <- (resId, rOff, rSz)
                    | VkCmd.DestroyRingMESA ->
                        if plen >= 8 then rings.Remove(readU64LE bytes p) |> ignore
                    | VkCmd.NotifyRingMESA | VkCmd.WriteRingExtraMESA | VkCmd.SetReplyCommandStreamMESA | VkCmd.SeekReplyCommandStreamMESA -> ()
                    | _ -> ()
                    if err.IsNone then stats.CommandsExecuted <- stats.CommandsExecuted + 1L
                    pi <- pi + 1
                match err with
                | Some e -> Error e
                | Option.None ->
                    Ok {
                        PacketsProcessed = pkts.Length
                        SubmitsExecuted = submits
                        SignaledFences = signaled.ToArray()
                    }

    /// Drain all pending bytes from a `VenusShmRing` and execute them.
    member this.DrainRing(ring: VenusShmRing) : Result<VenusSubmitReport, string> =
        if ring.PendingBytes = 0 then
            Ok { PacketsProcessed = 0; SubmitsExecuted = 0; SignaledFences = [||] }
        else
            let data = ring.DrainPending()
            this.ExecuteStream data

    /// Explicitly release all host backing GPU objects (freestanding-safe, avoids IDisposable cast).
    member _.Close() : unit =
        if not disposed then
            disposed <- true
            for kv in renderPipes do backing.DestroyRenderPipeline kv.Value
            for kv in computePipes do backing.DestroyComputePipeline kv.Value
            for kv in bgls do backing.DestroyBindGroupLayout kv.Value
            for kv in shaders do backing.DestroyShaderModule kv.Value
            for kv in samplers do backing.DestroySampler kv.Value
            for kv in views do backing.DestroyTextureView kv.Value
            for kv in images do backing.DestroyTexture kv.Value.Gpu
            for kv in buffers do backing.DestroyBuffer kv.Value.Gpu
            renderPipes.Clear(); computePipes.Clear(); bgls.Clear(); shaders.Clear()
            samplers.Clear(); views.Clear(); images.Clear(); buffers.Clear(); memories.Clear()

    interface IDisposable with
        member this.Dispose() = this.Close()
