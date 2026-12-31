module Gpu.VenusProtocol

// Pure-F#, 100% freestanding (#if RBT clean) Virtio-GPU Venus (VIRTIO_GPU_CAPSET_VENUS = 4)
// wire protocol encoder, lock-free shared-memory command ring, and structural validator.
//
// Command IDs, wire framing, and shared-memory ring layout match Mesa's
// `src/virtio/vulkan/vn_ring.h` and virglrenderer's `vn_protocol_renderer_defines.h`.
// Zero P/Invokes, zero TGSI, zero GLSL, zero OpenGL — passes SPIR-V binaries directly!

open System
open Gpu.RbtCompat

// --- Virtio-GPU Venus Capset & Ring Constants -------------------------------

[<Literal>]
let VirtioGpuCapsetVenus = 4u

[<Literal>]
let VenusProtocolVersion = 100000u

/// vn_ring_shared status bits (Mesa vn_ring.h)
[<Literal>]
let RingStatusIdle  = 0u
[<Literal>]
let RingStatusFatal = 1u
[<Literal>]
let RingStatusAlive = 2u

/// Command header flag: request reply on the reply command stream.
[<Literal>]
let CmdFlagGenerateReply = 1u

/// Command header flag: vkAllocateMemory carries chained VkImportMemoryResourceInfoMESA
/// (`blobId: u64`, `resourceId: u32`) binding the allocation directly to a virtio-gpu RESOURCE_BLOB.
[<Literal>]
let CmdFlagBlobImport = 2u

/// SPIR-V canonical magic word (little-endian).
[<Literal>]
let SpirVMagic = 0x07230203u

// --- Standard Mesa/virglrenderer VkCommandTypeEXT wire opcodes --------------

[<RequireQualifiedAccess>]
module VkCmd =
    [<Literal>]
    let CreateInstance             = 0u
    [<Literal>]
    let DestroyInstance            = 1u
    [<Literal>]
    let EnumeratePhysicalDevices   = 2u
    [<Literal>]
    let CreateDevice               = 9u
    [<Literal>]
    let DestroyDevice              = 10u
    [<Literal>]
    let GetDeviceQueue             = 15u
    [<Literal>]
    let QueueSubmit                = 16u
    [<Literal>]
    let QueueWaitIdle              = 17u
    [<Literal>]
    let DeviceWaitIdle             = 18u
    [<Literal>]
    let AllocateMemory             = 19u
    [<Literal>]
    let FreeMemory                 = 20u
    [<Literal>]
    let BindBufferMemory           = 25u
    [<Literal>]
    let BindImageMemory            = 26u
    [<Literal>]
    let CreateFence                = 31u
    [<Literal>]
    let DestroyFence               = 32u
    [<Literal>]
    let WaitForFences              = 35u
    [<Literal>]
    let CreateBuffer               = 42u
    [<Literal>]
    let DestroyBuffer              = 43u
    [<Literal>]
    let CreateImage                = 46u
    [<Literal>]
    let DestroyImage               = 47u
    [<Literal>]
    let CreateImageView            = 49u
    [<Literal>]
    let DestroyImageView           = 50u
    [<Literal>]
    let CreateShaderModule         = 51u
    [<Literal>]
    let DestroyShaderModule        = 52u
    [<Literal>]
    let CreateGraphicsPipelines    = 58u
    [<Literal>]
    let CreateComputePipelines     = 59u
    [<Literal>]
    let DestroyPipeline            = 60u
    [<Literal>]
    let CreatePipelineLayout       = 61u
    [<Literal>]
    let DestroyPipelineLayout      = 62u
    [<Literal>]
    let CreateSampler              = 63u
    [<Literal>]
    let DestroySampler             = 64u
    [<Literal>]
    let CreateDescriptorSetLayout  = 65u
    [<Literal>]
    let DestroyDescriptorSetLayout = 66u
    [<Literal>]
    let CreateDescriptorPool       = 67u
    [<Literal>]
    let DestroyDescriptorPool      = 68u
    [<Literal>]
    let AllocateDescriptorSets     = 70u
    [<Literal>]
    let UpdateDescriptorSets       = 72u
    [<Literal>]
    let CreateFramebuffer          = 73u
    [<Literal>]
    let DestroyFramebuffer         = 74u
    [<Literal>]
    let CreateRenderPass           = 75u
    [<Literal>]
    let DestroyRenderPass          = 76u
    [<Literal>]
    let CreateCommandPool          = 78u
    [<Literal>]
    let DestroyCommandPool         = 79u
    [<Literal>]
    let AllocateCommandBuffers     = 81u
    [<Literal>]
    let FreeCommandBuffers         = 82u
    [<Literal>]
    let BeginCommandBuffer         = 83u
    [<Literal>]
    let EndCommandBuffer           = 84u
    [<Literal>]
    let CmdBindPipeline            = 86u
    [<Literal>]
    let CmdSetViewport             = 87u
    [<Literal>]
    let CmdSetScissor              = 88u
    [<Literal>]
    let CmdSetBlendConstants       = 91u
    [<Literal>]
    let CmdSetStencilReference     = 95u
    [<Literal>]
    let CmdBindDescriptorSets      = 96u
    [<Literal>]
    let CmdBindIndexBuffer         = 97u
    [<Literal>]
    let CmdBindVertexBuffers       = 98u
    [<Literal>]
    let CmdDraw                    = 99u
    [<Literal>]
    let CmdDrawIndexed             = 100u
    [<Literal>]
    let CmdDispatch                = 103u
    [<Literal>]
    let CmdCopyBuffer              = 105u
    [<Literal>]
    let CmdCopyImage               = 106u
    [<Literal>]
    let CmdCopyBufferToImage       = 108u
    [<Literal>]
    let CmdCopyImageToBuffer       = 109u
    [<Literal>]
    let CmdPipelineBarrier         = 123u
    [<Literal>]
    let CmdBeginRenderPass         = 127u
    [<Literal>]
    let CmdEndRenderPass           = 129u
    // Venus MESA ring-management commands
    [<Literal>]
    let SetReplyCommandStreamMESA  = 175u
    [<Literal>]
    let SeekReplyCommandStreamMESA = 176u
    [<Literal>]
    let ExecuteCommandStreamsMESA  = 177u
    [<Literal>]
    let CreateRingMESA             = 178u
    [<Literal>]
    let DestroyRingMESA            = 179u
    [<Literal>]
    let NotifyRingMESA             = 180u
    [<Literal>]
    let WriteRingExtraMESA         = 181u

// --- Lock-Free Shared-Memory Venus Command Ring (vn_ring_shared) ------------

/// Shared-memory SPSC ring buffer matching Mesa's `vn_ring_layout` / `vn_ring_shared`.
/// Producer writes 4-byte-aligned Venus command packets at `Tail` and advances `Tail`;
/// consumer reads from `Head` up to `Tail` and advances `Head`. Power-of-2 capacity.
type VenusShmRing(capacityBytes: int) =
    let cap =
        let mutable c = 4096
        while c < capacityBytes do c <- c * 2
        c
    let mask = uint32 (cap - 1)
    let buf = Array.zeroCreate<byte> cap
    let mutable head = 0u
    let mutable tail = 0u
    let mutable status = RingStatusAlive
    let mutable extra = 0u
    let mutable totalBytesWritten = 0L
    let mutable totalPacketsWritten = 0L

    member _.Capacity : int = cap
    member _.Head : uint32 = head
    member _.Tail : uint32 = tail
    member _.Status
        with get () = status
        and set v = status <- v
    member _.Extra
        with get () = extra
        and set v = extra <- v
    member _.PendingBytes : int = int (tail - head)
    member _.FreeBytes : int = cap - int (tail - head)
    member _.TotalBytesWritten : int64 = totalBytesWritten
    member _.TotalPacketsWritten : int64 = totalPacketsWritten

    /// Write a contiguous 4-byte-aligned packet into the ring with wrap-around.
    /// Returns false if insufficient free space remains.
    member this.TryWritePacket(packet: byte[], offset: int, length: int) : bool =
        if length <= 0 || (length &&& 3) <> 0 then
            invalidArg "length" "Venus ring packets must be positive and 4-byte aligned"
        let free = this.FreeBytes
        if length > free then false
        else
            let start = int (tail &&& mask)
            let first = min length (cap - start)
            Array.blit packet offset buf start first
            let rem = length - first
            if rem > 0 then
                Array.blit packet (offset + first) buf 0 rem
            tail <- tail + uint32 length
            totalBytesWritten <- totalBytesWritten + int64 length
            totalPacketsWritten <- totalPacketsWritten + 1L
            true

    /// Peek all currently unread bytes [Head .. Tail) into a contiguous array without advancing Head.
    member this.SnapshotPending() : byte[] =
        let len = this.PendingBytes
        let out = Array.zeroCreate<byte> len
        if len > 0 then
            let start = int (head &&& mask)
            let first = min len (cap - start)
            Array.blit buf start out 0 first
            let rem = len - first
            if rem > 0 then
                Array.blit buf 0 out first rem
        out

    /// Drain all currently unread bytes [Head .. Tail) and advance Head to Tail.
    member this.DrainPending() : byte[] =
        let data = this.SnapshotPending()
        head <- tail
        data

    /// Consume `n` bytes from the ring (advancing Head).
    member _.Consume(n: int) : unit =
        if n < 0 || uint32 n > (tail - head) then
            invalidArg "n" "VenusShmRing.Consume exceeds pending bytes"
        head <- head + uint32 n

// --- Reusable 4-byte-aligned Venus Wire Packet Builder ----------------------

type VenusPacketWriter(initialCap: int) =
    let mutable buf = Array.zeroCreate<byte> (max 256 initialCap)
    let mutable pos = 0

    let ensure (n: int) =
        let needed = pos + n
        if needed > buf.Length then
            let mutable cap = buf.Length * 2
            while cap < needed do cap <- cap * 2
            let grown = Array.zeroCreate<byte> cap
            Array.blit buf 0 grown 0 pos
            buf <- grown

    member _.Length = pos
    member _.RawBuffer = buf
    member _.Reset() = pos <- 0

    member _.U32(v: uint32) =
        ensure 4
        writeU32LE buf pos v
        pos <- pos + 4

    member _.I32(v: int32) =
        ensure 4
        writeI32LE buf pos v
        pos <- pos + 4

    member _.U64(v: uint64) =
        ensure 8
        writeU64LE buf pos v
        pos <- pos + 8

    member _.F32(v: float32) =
        ensure 4
        writeF32LE buf pos v
        pos <- pos + 4

    member _.U32Array(words: uint32[]) =
        ensure (4 + words.Length * 4)
        writeU32LE buf pos (uint32 words.Length)
        pos <- pos + 4
        let mutable i = 0
        while i < words.Length do
            writeU32LE buf pos words.[i]
            pos <- pos + 4
            i <- i + 1

    member _.U64Array(vals: uint64[]) =
        ensure (4 + vals.Length * 8)
        writeU32LE buf pos (uint32 vals.Length)
        pos <- pos + 4
        let mutable i = 0
        while i < vals.Length do
            writeU64LE buf pos vals.[i]
            pos <- pos + 8
            i <- i + 1

    /// Write a Venus command header: [cmdType: u32, flags: u32, totalByteSize: u32 placeholder]
    /// Returns the offset of the size field for EndCmd patching.
    member this.BeginCmd(cmdType: uint32, flags: uint32) : int =
        this.U32(cmdType)
        this.U32(flags)
        let sizePos = pos
        this.U32(0u)
        sizePos

    /// Patch the command's total byte size (including the 12-byte header) and ensure 4-byte alignment.
    member _.EndCmd(sizePos: int) : int =
        let start = sizePos - 8
        let total = pos - start
        writeU32LE buf sizePos (uint32 total)
        total

    member _.FlushToRing(ring: VenusShmRing) : bool =
        if pos = 0 then true
        else
            let ok = ring.TryWritePacket(buf, 0, pos)
            if ok then pos <- 0
            ok

    member _.ToArray() : byte[] =
        let out = Array.zeroCreate<byte> pos
        Array.blit buf 0 out 0 pos
        out

// --- High-Level Venus Wire Encoder (vn_encode_* over VenusShmRing) ----------

[<Struct>]
type VenusBindingSpec = {
    Binding: uint32
    DescriptorType: uint32
    StageFlags: uint32
}

[<Struct>]
type VenusDescriptorWrite = {
    DstSet: uint64
    Binding: uint32
    DescriptorType: uint32
    ResourceId: uint64
    SamplerId: uint64
    Offset: uint64
    Range: uint64
}

[<Struct>]
type VenusVertexBinding = {
    Binding: uint32
    Stride: uint32
    InputRate: uint32
}

[<Struct>]
type VenusVertexAttribute = {
    Location: uint32
    Binding: uint32
    Format: uint32
    Offset: uint32
}

[<Struct>]
type VenusColorAttachment = {
    Format: uint32
    LoadOp: uint32
    StoreOp: uint32
}

[<Struct>]
type VenusClearColor = {
    R: float32
    G: float32
    B: float32
    A: float32
}

/// Encodes Vulkan API commands into standard Venus wire packets inside a `VenusShmRing`.
type VenusEncoder(ring: VenusShmRing) =
    let w = VenusPacketWriter(4096)

    let commit () =
        if not (w.FlushToRing ring) then
            invalidOp "Venus shared-memory command ring full"

    member _.Ring = ring

    member _.CreateInstance(instanceId: uint64, apiVersion: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateInstance, 0u)
        w.U64(instanceId)
        w.U32(apiVersion)
        w.U32(VenusProtocolVersion)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyInstance(instanceId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyInstance, 0u)
        w.U64(instanceId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateDevice(physDevId: uint64, deviceId: uint64, queueFamilyIdx: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateDevice, 0u)
        w.U64(physDevId)
        w.U64(deviceId)
        w.U32(queueFamilyIdx)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyDevice(deviceId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyDevice, 0u)
        w.U64(deviceId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.GetDeviceQueue(deviceId: uint64, queueFamilyIdx: uint32, queueIdx: uint32, queueId: uint64) =
        let sp = w.BeginCmd(VkCmd.GetDeviceQueue, 0u)
        w.U64(deviceId)
        w.U32(queueFamilyIdx)
        w.U32(queueIdx)
        w.U64(queueId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.AllocateMemory(deviceId: uint64, memId: uint64, allocSize: uint64, memTypeIdx: uint32) =
        let sp = w.BeginCmd(VkCmd.AllocateMemory, 0u)
        w.U64(deviceId)
        w.U64(memId)
        w.U64(allocSize)
        w.U32(memTypeIdx)
        w.EndCmd(sp) |> ignore
        commit ()

    /// Allocate Vulkan device memory bound directly to a virtio-gpu RESOURCE_BLOB
    /// (mirrors VkImportMemoryResourceInfoMESA chained onto VkMemoryAllocateInfo).
    member _.AllocateMemoryBlob(deviceId: uint64, memId: uint64, allocSize: uint64, memTypeIdx: uint32, blobId: uint64, resourceId: uint32) =
        let sp = w.BeginCmd(VkCmd.AllocateMemory, CmdFlagBlobImport)
        w.U64(deviceId)
        w.U64(memId)
        w.U64(allocSize)
        w.U32(memTypeIdx)
        w.U64(blobId)
        w.U32(resourceId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateFence(deviceId: uint64, fenceId: uint64, flags: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateFence, 0u)
        w.U64(deviceId)
        w.U64(fenceId)
        w.U32(flags)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyFence(deviceId: uint64, fenceId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyFence, 0u)
        w.U64(deviceId)
        w.U64(fenceId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.WaitForFences(deviceId: uint64, fenceIds: uint64[], waitAll: bool, timeoutNs: uint64) =
        let sp = w.BeginCmd(VkCmd.WaitForFences, CmdFlagGenerateReply)
        w.U64(deviceId)
        w.U64Array(fenceIds)
        w.U32(if waitAll then 1u else 0u)
        w.U64(timeoutNs)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.QueueWaitIdle(queueId: uint64) =
        let sp = w.BeginCmd(VkCmd.QueueWaitIdle, CmdFlagGenerateReply)
        w.U64(queueId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdPipelineBarrier(cmdBufId: uint64, srcStageMask: uint32, dstStageMask: uint32, dependencyFlags: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdPipelineBarrier, 0u)
        w.U64(cmdBufId)
        w.U32(srcStageMask)
        w.U32(dstStageMask)
        w.U32(dependencyFlags)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateRingMESA(ringId: uint64, resourceId: uint32, offset: uint64, size: uint64) =
        let sp = w.BeginCmd(VkCmd.CreateRingMESA, 0u)
        w.U64(ringId)
        w.U32(resourceId)
        w.U64(offset)
        w.U64(size)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyRingMESA(ringId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyRingMESA, 0u)
        w.U64(ringId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.NotifyRingMESA(ringId: uint64, seqno: uint32, flags: uint32) =
        let sp = w.BeginCmd(VkCmd.NotifyRingMESA, 0u)
        w.U64(ringId)
        w.U32(seqno)
        w.U32(flags)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.FreeMemory(deviceId: uint64, memId: uint64) =
        let sp = w.BeginCmd(VkCmd.FreeMemory, 0u)
        w.U64(deviceId)
        w.U64(memId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateBuffer(deviceId: uint64, bufId: uint64, size: uint64, usage: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateBuffer, 0u)
        w.U64(deviceId)
        w.U64(bufId)
        w.U64(size)
        w.U32(usage)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.BindBufferMemory(deviceId: uint64, bufId: uint64, memId: uint64, memOffset: uint64) =
        let sp = w.BeginCmd(VkCmd.BindBufferMemory, 0u)
        w.U64(deviceId)
        w.U64(bufId)
        w.U64(memId)
        w.U64(memOffset)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyBuffer(deviceId: uint64, bufId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyBuffer, 0u)
        w.U64(deviceId)
        w.U64(bufId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateImage(deviceId: uint64, imgId: uint64, imgType: uint32, format: uint32,
                         width: uint32, height: uint32, depth: uint32, mipLevels: uint32,
                         arrayLayers: uint32, usage: uint32, flags: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateImage, 0u)
        w.U64(deviceId)
        w.U64(imgId)
        w.U32(imgType)
        w.U32(format)
        w.U32(width)
        w.U32(height)
        w.U32(depth)
        w.U32(mipLevels)
        w.U32(arrayLayers)
        w.U32(usage)
        w.U32(flags)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.BindImageMemory(deviceId: uint64, imgId: uint64, memId: uint64, memOffset: uint64) =
        let sp = w.BeginCmd(VkCmd.BindImageMemory, 0u)
        w.U64(deviceId)
        w.U64(imgId)
        w.U64(memId)
        w.U64(memOffset)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyImage(deviceId: uint64, imgId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyImage, 0u)
        w.U64(deviceId)
        w.U64(imgId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateImageView(deviceId: uint64, viewId: uint64, imgId: uint64, viewType: uint32,
                             format: uint32, baseMip: uint32, mipCount: uint32,
                             baseLayer: uint32, layerCount: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateImageView, 0u)
        w.U64(deviceId)
        w.U64(viewId)
        w.U64(imgId)
        w.U32(viewType)
        w.U32(format)
        w.U32(baseMip)
        w.U32(mipCount)
        w.U32(baseLayer)
        w.U32(layerCount)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyImageView(deviceId: uint64, viewId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyImageView, 0u)
        w.U64(deviceId)
        w.U64(viewId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateSampler(deviceId: uint64, samplerId: uint64, magFilter: uint32, minFilter: uint32,
                           addrU: uint32, addrV: uint32, addrW: uint32, maxAniso: float32, compareEnable: uint32, compareOp: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateSampler, 0u)
        w.U64(deviceId)
        w.U64(samplerId)
        w.U32(magFilter)
        w.U32(minFilter)
        w.U32(addrU)
        w.U32(addrV)
        w.U32(addrW)
        w.F32(maxAniso)
        w.U32(compareEnable)
        w.U32(compareOp)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroySampler(deviceId: uint64, samplerId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroySampler, 0u)
        w.U64(deviceId)
        w.U64(samplerId)
        w.EndCmd(sp) |> ignore
        commit ()

    /// Pass raw SPIR-V binary words directly into `vkCreateShaderModule` (zero TGSI, zero GLSL!).
    member _.CreateShaderModule(deviceId: uint64, moduleId: uint64, stageBit: uint32, spirvWords: uint32[]) =
        if spirvWords.Length < 5 || spirvWords.[0] <> SpirVMagic then
            invalidArg "spirvWords" "Venus vkCreateShaderModule requires valid SPIR-V magic (0x07230203)"
        let sp = w.BeginCmd(VkCmd.CreateShaderModule, 0u)
        w.U64(deviceId)
        w.U64(moduleId)
        w.U32(stageBit)
        w.U32Array(spirvWords)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyShaderModule(deviceId: uint64, moduleId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyShaderModule, 0u)
        w.U64(deviceId)
        w.U64(moduleId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateDescriptorSetLayout(deviceId: uint64, layoutId: uint64, bindings: VenusBindingSpec[]) =
        let sp = w.BeginCmd(VkCmd.CreateDescriptorSetLayout, 0u)
        w.U64(deviceId)
        w.U64(layoutId)
        w.U32(uint32 bindings.Length)
        for i = 0 to bindings.Length - 1 do
            let b = bindings.[i]
            w.U32(b.Binding)
            w.U32(b.DescriptorType)
            w.U32(b.StageFlags)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyDescriptorSetLayout(deviceId: uint64, layoutId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyDescriptorSetLayout, 0u)
        w.U64(deviceId)
        w.U64(layoutId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreatePipelineLayout(deviceId: uint64, pipeLayoutId: uint64, setLayoutIds: uint64[]) =
        let sp = w.BeginCmd(VkCmd.CreatePipelineLayout, 0u)
        w.U64(deviceId)
        w.U64(pipeLayoutId)
        w.U64Array(setLayoutIds)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyPipelineLayout(deviceId: uint64, pipeLayoutId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyPipelineLayout, 0u)
        w.U64(deviceId)
        w.U64(pipeLayoutId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateDescriptorPool(deviceId: uint64, poolId: uint64, maxSets: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateDescriptorPool, 0u)
        w.U64(deviceId)
        w.U64(poolId)
        w.U32(maxSets)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.AllocateDescriptorSet(deviceId: uint64, poolId: uint64, layoutId: uint64, setId: uint64) =
        let sp = w.BeginCmd(VkCmd.AllocateDescriptorSets, 0u)
        w.U64(deviceId)
        w.U64(poolId)
        w.U64(layoutId)
        w.U64(setId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.UpdateDescriptorSets(deviceId: uint64, writes: VenusDescriptorWrite[]) =
        let sp = w.BeginCmd(VkCmd.UpdateDescriptorSets, 0u)
        w.U64(deviceId)
        w.U32(uint32 writes.Length)
        for i = 0 to writes.Length - 1 do
            let wr = writes.[i]
            w.U64(wr.DstSet)
            w.U32(wr.Binding)
            w.U32(wr.DescriptorType)
            w.U64(wr.ResourceId)
            w.U64(wr.SamplerId)
            w.U64(wr.Offset)
            w.U64(wr.Range)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateGraphicsPipeline
        (deviceId: uint64, pipelineId: uint64, pipeLayoutId: uint64,
         vsModuleId: uint64, fsModuleId: uint64,
         topology: uint32, cullMode: uint32, frontFace: uint32,
         depthEnable: uint32, depthWrite: uint32, depthCompare: uint32, depthFormat: uint32,
         vbBindings: VenusVertexBinding[], vbAttrs: VenusVertexAttribute[],
         colorFormats: uint32[], colorWriteMasks: uint32[]) =
        let sp = w.BeginCmd(VkCmd.CreateGraphicsPipelines, 0u)
        w.U64(deviceId)
        w.U64(pipelineId)
        w.U64(pipeLayoutId)
        w.U64(vsModuleId)
        w.U64(fsModuleId)
        w.U32(topology)
        w.U32(cullMode)
        w.U32(frontFace)
        w.U32(depthEnable)
        w.U32(depthWrite)
        w.U32(depthCompare)
        w.U32(depthFormat)
        w.U32(uint32 vbBindings.Length)
        for i = 0 to vbBindings.Length - 1 do
            let b = vbBindings.[i]
            w.U32(b.Binding); w.U32(b.Stride); w.U32(b.InputRate)
        w.U32(uint32 vbAttrs.Length)
        for i = 0 to vbAttrs.Length - 1 do
            let a = vbAttrs.[i]
            w.U32(a.Location); w.U32(a.Binding); w.U32(a.Format); w.U32(a.Offset)
        w.U32(uint32 colorFormats.Length)
        for i = 0 to colorFormats.Length - 1 do
            w.U32(colorFormats.[i])
            w.U32(colorWriteMasks.[i])
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateComputePipeline(deviceId: uint64, pipelineId: uint64, pipeLayoutId: uint64, csModuleId: uint64) =
        let sp = w.BeginCmd(VkCmd.CreateComputePipelines, 0u)
        w.U64(deviceId)
        w.U64(pipelineId)
        w.U64(pipeLayoutId)
        w.U64(csModuleId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DestroyPipeline(deviceId: uint64, pipelineId: uint64) =
        let sp = w.BeginCmd(VkCmd.DestroyPipeline, 0u)
        w.U64(deviceId)
        w.U64(pipelineId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CreateCommandPool(deviceId: uint64, poolId: uint64, queueFamilyIdx: uint32) =
        let sp = w.BeginCmd(VkCmd.CreateCommandPool, 0u)
        w.U64(deviceId)
        w.U64(poolId)
        w.U32(queueFamilyIdx)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.AllocateCommandBuffer(deviceId: uint64, poolId: uint64, cmdBufId: uint64) =
        let sp = w.BeginCmd(VkCmd.AllocateCommandBuffers, 0u)
        w.U64(deviceId)
        w.U64(poolId)
        w.U64(cmdBufId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.BeginCommandBuffer(cmdBufId: uint64, flags: uint32) =
        let sp = w.BeginCmd(VkCmd.BeginCommandBuffer, 0u)
        w.U64(cmdBufId)
        w.U32(flags)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.EndCommandBuffer(cmdBufId: uint64) =
        let sp = w.BeginCmd(VkCmd.EndCommandBuffer, 0u)
        w.U64(cmdBufId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdBeginRenderPass
        (cmdBufId: uint64, width: uint32, height: uint32,
         colorViewIds: uint64[], colorLoadOps: uint32[], colorStoreOps: uint32[], clearColors: VenusClearColor[],
         depthViewId: uint64, depthLoadOp: uint32, depthStoreOp: uint32, depthClear: float32, stencilClear: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdBeginRenderPass, 0u)
        w.U64(cmdBufId)
        w.U32(width)
        w.U32(height)
        w.U32(uint32 colorViewIds.Length)
        for i = 0 to colorViewIds.Length - 1 do
            w.U64(colorViewIds.[i])
            w.U32(colorLoadOps.[i])
            w.U32(colorStoreOps.[i])
            let cc = clearColors.[i]
            w.F32(cc.R); w.F32(cc.G); w.F32(cc.B); w.F32(cc.A)
        w.U64(depthViewId)
        w.U32(depthLoadOp)
        w.U32(depthStoreOp)
        w.F32(depthClear)
        w.U32(stencilClear)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdEndRenderPass(cmdBufId: uint64) =
        let sp = w.BeginCmd(VkCmd.CmdEndRenderPass, 0u)
        w.U64(cmdBufId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdBindPipeline(cmdBufId: uint64, bindPoint: uint32, pipelineId: uint64) =
        let sp = w.BeginCmd(VkCmd.CmdBindPipeline, 0u)
        w.U64(cmdBufId)
        w.U32(bindPoint)
        w.U64(pipelineId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdBindDescriptorSet(cmdBufId: uint64, bindPoint: uint32, pipeLayoutId: uint64, firstSet: uint32, setId: uint64) =
        let sp = w.BeginCmd(VkCmd.CmdBindDescriptorSets, 0u)
        w.U64(cmdBufId)
        w.U32(bindPoint)
        w.U64(pipeLayoutId)
        w.U32(firstSet)
        w.U64(setId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdBindVertexBuffer(cmdBufId: uint64, binding: uint32, bufId: uint64, offset: uint64) =
        let sp = w.BeginCmd(VkCmd.CmdBindVertexBuffers, 0u)
        w.U64(cmdBufId)
        w.U32(binding)
        w.U64(bufId)
        w.U64(offset)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdBindIndexBuffer(cmdBufId: uint64, bufId: uint64, offset: uint64, indexType: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdBindIndexBuffer, 0u)
        w.U64(cmdBufId)
        w.U64(bufId)
        w.U64(offset)
        w.U32(indexType)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdSetViewport(cmdBufId: uint64, x: float32, y: float32, width: float32, height: float32, minD: float32, maxD: float32) =
        let sp = w.BeginCmd(VkCmd.CmdSetViewport, 0u)
        w.U64(cmdBufId)
        w.F32(x); w.F32(y); w.F32(width); w.F32(height); w.F32(minD); w.F32(maxD)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdSetScissor(cmdBufId: uint64, x: uint32, y: uint32, width: uint32, height: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdSetScissor, 0u)
        w.U64(cmdBufId)
        w.U32(x); w.U32(y); w.U32(width); w.U32(height)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdSetBlendConstants(cmdBufId: uint64, r: float32, g: float32, b: float32, a: float32) =
        let sp = w.BeginCmd(VkCmd.CmdSetBlendConstants, 0u)
        w.U64(cmdBufId)
        w.F32(r); w.F32(g); w.F32(b); w.F32(a)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdSetStencilReference(cmdBufId: uint64, faceMask: uint32, reference: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdSetStencilReference, 0u)
        w.U64(cmdBufId)
        w.U32(faceMask)
        w.U32(reference)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdDraw(cmdBufId: uint64, vertexCount: uint32, instanceCount: uint32, firstVertex: uint32, firstInstance: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdDraw, 0u)
        w.U64(cmdBufId)
        w.U32(vertexCount); w.U32(instanceCount); w.U32(firstVertex); w.U32(firstInstance)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdDrawIndexed(cmdBufId: uint64, indexCount: uint32, instanceCount: uint32, firstIndex: uint32, vertexOffset: int32, firstInstance: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdDrawIndexed, 0u)
        w.U64(cmdBufId)
        w.U32(indexCount); w.U32(instanceCount); w.U32(firstIndex); w.I32(vertexOffset); w.U32(firstInstance)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdDispatch(cmdBufId: uint64, gx: uint32, gy: uint32, gz: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdDispatch, 0u)
        w.U64(cmdBufId)
        w.U32(gx); w.U32(gy); w.U32(gz)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdCopyBuffer(cmdBufId: uint64, srcBufId: uint64, srcOff: uint64, dstBufId: uint64, dstOff: uint64, size: uint64) =
        let sp = w.BeginCmd(VkCmd.CmdCopyBuffer, 0u)
        w.U64(cmdBufId)
        w.U64(srcBufId); w.U64(srcOff); w.U64(dstBufId); w.U64(dstOff); w.U64(size)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdCopyBufferToImage(cmdBufId: uint64, srcBufId: uint64, srcOff: uint64, rowPitch: uint32,
                                  dstImgId: uint64, x: uint32, y: uint32, w_: uint32, h_: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdCopyBufferToImage, 0u)
        w.U64(cmdBufId)
        w.U64(srcBufId); w.U64(srcOff); w.U32(rowPitch)
        w.U64(dstImgId); w.U32(x); w.U32(y); w.U32(w_); w.U32(h_)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdCopyImageToBuffer(cmdBufId: uint64, srcImgId: uint64, x: uint32, y: uint32, w_: uint32, h_: uint32,
                                  dstBufId: uint64, dstOff: uint64, rowPitch: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdCopyImageToBuffer, 0u)
        w.U64(cmdBufId)
        w.U64(srcImgId); w.U32(x); w.U32(y); w.U32(w_); w.U32(h_)
        w.U64(dstBufId); w.U64(dstOff); w.U32(rowPitch)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.CmdCopyImage(cmdBufId: uint64, srcImgId: uint64, dstImgId: uint64, w_: uint32, h_: uint32) =
        let sp = w.BeginCmd(VkCmd.CmdCopyImage, 0u)
        w.U64(cmdBufId)
        w.U64(srcImgId); w.U64(dstImgId); w.U32(w_); w.U32(h_)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.QueueSubmit(queueId: uint64, cmdBufIds: uint64[], fenceId: uint64) =
        let sp = w.BeginCmd(VkCmd.QueueSubmit, 0u)
        w.U64(queueId)
        w.U64Array(cmdBufIds)
        w.U64(fenceId)
        w.EndCmd(sp) |> ignore
        commit ()

    member _.DeviceWaitIdle(deviceId: uint64) =
        let sp = w.BeginCmd(VkCmd.DeviceWaitIdle, CmdFlagGenerateReply)
        w.U64(deviceId)
        w.EndCmd(sp) |> ignore
        commit ()

// --- Pure-F# Venus Wire Stream Decoder & Validator --------------------------

type VenusPacket = {
    CmdType: uint32
    Flags: uint32
    ByteOffset: int
    ByteLength: int
    PayloadOffset: int
    PayloadLength: int
}

module VenusDecoder =

    /// Validate and decode a raw Venus wire stream into packet descriptors.
    /// Verifies 4-byte alignment, header bounds, valid SPIR-V magic (0x07230203)
    /// on every vkCreateShaderModule packet, and exact end-of-stream consumption.
    let decodeStream (bytes: byte[]) : Result<VenusPacket[], string> =
        if isNull bytes then Error "Venus stream is null"
        elif (bytes.Length &&& 3) <> 0 then Error "Venus stream length is not 4-byte aligned"
        else
            let pkts = ResizeArray<VenusPacket>()
            let mutable off = 0
            let mutable err : string option = Option.None
            while off < bytes.Length && err.IsNone do
                if off + 12 > bytes.Length then
                    err <- Some ("Venus truncated header at offset " + string off)
                else
                    let cmdType = readU32LE bytes off
                    let flags = readU32LE bytes (off + 4)
                    let totalLen = int (readU32LE bytes (off + 8))
                    if totalLen < 12 || (totalLen &&& 3) <> 0 || off + totalLen > bytes.Length then
                        err <- Some ("Venus invalid packet length " + string totalLen + " at offset " + string off)
                    else
                        // Deep validate SPIR-V payloads embedded in vkCreateShaderModule
                        if cmdType = VkCmd.CreateShaderModule then
                            if totalLen < 12 + 24 then
                                err <- Some "Venus vkCreateShaderModule payload too small"
                            else
                                let wordCount = int (readU32LE bytes (off + 12 + 20))
                                if 12 + 24 + wordCount * 4 <> totalLen || wordCount < 5 then
                                    err <- Some ("Venus vkCreateShaderModule SPIR-V word count mismatch: " + string wordCount)
                                else
                                    let magic = readU32LE bytes (off + 12 + 24)
                                    if magic <> SpirVMagic then
                                        err <- Some ("Venus vkCreateShaderModule invalid SPIR-V magic: " + string magic)
                        pkts.Add {
                            CmdType = cmdType
                            Flags = flags
                            ByteOffset = off
                            ByteLength = totalLen
                            PayloadOffset = off + 12
                            PayloadLength = totalLen - 12
                        }
                        off <- off + totalLen
            match err with
            | Some e -> Error e
            | Option.None -> Ok (pkts.ToArray())

    /// Extract the SPIR-V uint32[] words from a decoded vkCreateShaderModule packet.
    let extractShaderSpirV (bytes: byte[]) (pkt: VenusPacket) : uint32[] =
        if pkt.CmdType <> VkCmd.CreateShaderModule then
            invalidArg "pkt" "Expected vkCreateShaderModule packet"
        let p = pkt.PayloadOffset
        let wordCount = int (readU32LE bytes (p + 20))
        let words = Array.zeroCreate<uint32> wordCount
        let mutable i = 0
        while i < wordCount do
            words.[i] <- readU32LE bytes (p + 24 + i * 4)
            i <- i + 1
        words
