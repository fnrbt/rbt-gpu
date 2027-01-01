module Rbt.Gpu.Virgl

// Userland IGpuDevice implementation targeting the VirGL3D wire protocol.
// Pure F#, zero native P/Invokes: speaks to any host/guest bridge via the
// thin IVirglTransport interface (QEMU virtio-gpu in rbt-os, in-memory
// recording/validating transport in tests).

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.Virgl
open Rbt.Gpu.Device

// --- Minimal VirGL transport interface --------------------------------------

type VirglResourceDesc = {
    Target: uint32
    Format: uint32
    Bind: uint32
    Width: uint32
    Height: uint32
    Depth: uint32
    ArraySize: uint32
    LastLevel: uint32
    NrSamples: uint32
    Flags: uint32
}

type IVirglTransport =
    abstract DeviceName : string
    abstract CreateResource : resId: uint32 * desc: VirglResourceDesc -> unit
    abstract DestroyResource : resId: uint32 -> unit
    abstract UploadResource : resId: uint32 * level: uint32 * x: uint32 * y: uint32 * z: uint32 * w: uint32 * h: uint32 * d: uint32 * stride: uint32 * data: byte[] -> unit
    abstract DownloadResource : resId: uint32 * level: uint32 * x: uint32 * y: uint32 * z: uint32 * w: uint32 * h: uint32 * d: uint32 * stride: uint32 * dst: byte[] -> unit
    abstract Submit3d : words: uint32[] -> uint64
    abstract WaitFence : fence: uint64 * timeoutNs: uint64 -> bool

/// Optional transport capability: hand off a rendered color resource without
/// CPU readback. Returns a positive, opaque, worker-session-local ticket once
/// per rendered image; throws when the resource has no exportable image. The
/// exported image is a snapshot: later use of the resource does not change it.
type IVirglImageTransport =
    abstract ExportImage : resId: uint32 -> int

/// Optional transport capability: keep packed vertex and index data on the GPU
/// between submissions. Marking a buffer only permits that. Its CPU contents stay
/// authoritative, and the transport may ignore the hint.
type IVirglGeometryTransport =
    abstract MarkGeometry : resId: uint32 -> unit

/// Optional transport capability: upload a rectangle to one texture layer straight
/// from a byte offset in `data`. Neither `offset` nor `pitch` need be aligned, and
/// the last row needs only its texel bytes. The caller has validated the region.
///
/// Implementations must guarantee that every texel of every cube face reads as zero
/// until it is written, even if nothing is ever uploaded to the cube. VirglDevice
/// relies on this and uploads no zeros itself, so storage can be created lazily but
/// must never expose earlier contents. A plain IVirglTransport promises no such
/// thing; for those, VirglDevice clears each cube when it creates it.
type IVirglLayerTransport =
    abstract UploadLayer : id: uint32 * layer: uint32 * data: byte[] * offset: uint64 * pitch: uint32 * x: uint32 * y: uint32 * width: uint32 * height: uint32 -> unit

/// Optional transport capability: zero-copy slice upload from a caller-owned byte[] buffer.
type IVirglSliceTransport =
    abstract UploadSlice : id: uint32 * x: uint32 * y: uint32 * z: uint32 * w: uint32 * h: uint32 * stride: uint32 * data: byte[] * srcOffset: int * srcLength: int -> unit

// --- 64-bit Dirty Bitmask & Flat Handle Table (Phase 1 Fast Path) -----------

[<RequireQualifiedAccess>]
module VirglDirty =
    [<Literal>]
    let None     = 0UL
    [<Literal>]
    let Pipeline = 1UL <<< 0
    [<Literal>]
    let Vb       = 1UL <<< 1
    [<Literal>]
    let Ib       = 1UL <<< 2
    [<Literal>]
    let Ubo      = 1UL <<< 3
    [<Literal>]
    let Samplers = 1UL <<< 4
    [<Literal>]
    let Viewport = 1UL <<< 5
    [<Literal>]
    let Scissor  = 1UL <<< 6
    [<Literal>]
    let Blend    = 1UL <<< 7
    [<Literal>]
    let Stencil  = 1UL <<< 8
    [<Literal>]
    let All      = 0x1FFUL

/// Integer-indexed flat handle table with O(1) array lookup for dense sequential
/// handle IDs (zero hashing on hot draw paths) and automatic Dictionary fallback
/// for sparse/out-of-window handles. 100% freestanding (#if RBT clean).
type private FlatHandleTable<'T>() =
    [<Literal>]
    let MaxFlatSlots = 65536
    let mutable baseId = 0UL
    let mutable hasBase = false
    let mutable slots : 'T[] = Array.zeroCreate<'T> 64
    let mutable present : byte[] = Array.zeroCreate<byte> 64
    let mutable highWater = 0
    let mutable count = 0
    let mutable overflow : Dictionary<uint64, 'T> = null

    let growTo (needed: int) =
        let mutable cap = slots.Length
        while cap <= needed && cap < MaxFlatSlots do cap <- cap * 2
        if cap > MaxFlatSlots then cap <- MaxFlatSlots
        let ns = Array.zeroCreate<'T> cap
        let np = Array.zeroCreate<byte> cap
        Array.blit slots 0 ns 0 slots.Length
        Array.blit present 0 np 0 present.Length
        slots <- ns
        present <- np

    member _.Count = count

    member this.TryFind(id: uint64) : 'T voption =
        if hasBase && id >= baseId then
            let delta = id - baseId
            if delta < uint64 slots.Length then
                let idx = int delta
                if present.[idx] <> 0uy then ValueSome slots.[idx]
                else ValueNone
            elif not (isNull overflow) then
                match overflow.TryGetValue id with
                | true, v -> ValueSome v
                | _ -> ValueNone
            else ValueNone
        elif not (isNull overflow) then
            match overflow.TryGetValue id with
            | true, v -> ValueSome v
            | _ -> ValueNone
        else ValueNone

    member this.ContainsKey(id: uint64) : bool =
        match this.TryFind id with ValueSome _ -> true | ValueNone -> false

    member this.Item
        with get (id: uint64) : 'T =
            match this.TryFind id with
            | ValueSome v -> v
            | ValueNone -> invalidOp ("Unknown VirGL handle " + string id)
        and set (id: uint64) (v: 'T) =
            if not hasBase then
                baseId <- id
                hasBase <- true
            if id >= baseId then
                let delta = id - baseId
                if delta < uint64 MaxFlatSlots then
                    let idx = int delta
                    if idx >= slots.Length then growTo idx
                    if present.[idx] = 0uy then
                        present.[idx] <- 1uy
                        count <- count + 1
                    if idx >= highWater then highWater <- idx + 1
                    slots.[idx] <- v
                else
                    if isNull overflow then overflow <- Dictionary<uint64, 'T>()
                    if not (overflow.ContainsKey id) then count <- count + 1
                    overflow.[id] <- v
            else
                if isNull overflow then overflow <- Dictionary<uint64, 'T>()
                if not (overflow.ContainsKey id) then count <- count + 1
                overflow.[id] <- v

    member _.Remove(id: uint64) : bool =
        if hasBase && id >= baseId then
            let delta = id - baseId
            if delta < uint64 slots.Length then
                let idx = int delta
                if present.[idx] <> 0uy then
                    present.[idx] <- 0uy
                    slots.[idx] <- Unchecked.defaultof<'T>
                    count <- count - 1
                    true
                else false
            elif not (isNull overflow) && overflow.Remove id then
                count <- count - 1
                true
            else false
        elif not (isNull overflow) && overflow.Remove id then
            count <- count - 1
            true
        else false

    member _.Iter(f: uint64 -> 'T -> unit) : unit =
        let mutable i = 0
        while i < highWater do
            if present.[i] <> 0uy then f (baseId + uint64 i) slots.[i]
            i <- i + 1
        if not (isNull overflow) then
            for kv in overflow do f kv.Key kv.Value

    member _.Clear() : unit =
        let mutable i = 0
        while i < highWater do
            if present.[i] <> 0uy then
                present.[i] <- 0uy
                slots.[i] <- Unchecked.defaultof<'T>
            i <- i + 1
        highWater <- 0
        count <- 0
        if not (isNull overflow) then overflow.Clear()

/// Contiguous bump-appended UBO streaming ring buffer: eliminates per-draw
/// uniform buffer allocations and copies. Callers bump-append aligned uniform
/// slices into one contiguous staging slab and flush once per frame.
type VirglUboRing(device: IGpuDevice, capacityBytes: int, alignment: int) =
    let align = max 16 alignment
    let cap = max align ((capacityBytes + align - 1) &&& ~~~(align - 1))
    let staging = Array.zeroCreate<byte> cap
    let gpuBuf =
        device.CreateBuffer
            { Size = uint64 cap
              Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst
              Label = "virgl-ubo-ring" }
    let mutable cursor = 0
    let mutable flushedCursor = 0
    let mutable drawSlices = 0

    member _.Buffer : GpuBuffer = gpuBuf
    member _.Capacity : int = cap
    member _.UsedBytes : int = cursor
    member _.SliceCount : int = drawSlices
    member _.StagingBytes : byte[] = staging

    /// Reset bump cursor at frame start (zero allocations).
    member _.Reset() : unit =
        cursor <- 0
        flushedCursor <- 0
        drawSlices <- 0

    /// Bump-allocate an aligned slice of `byteLen` bytes inside the ring and return its byte offset.
    member _.Alloc(byteLen: int) : int =
        let alignedLen = (byteLen + align - 1) &&& ~~~(align - 1)
        if cursor + alignedLen > cap then
            invalidOp ("VirglUboRing overflow: needed " + string (cursor + alignedLen) + " > " + string cap)
        let off = cursor
        cursor <- cursor + alignedLen
        drawSlices <- drawSlices + 1
        off

    /// Bump-append raw bytes into the ring (zero allocations). Returns (byteOffset, alignedSize).
    member this.AppendBytes(src: byte[], srcOff: int, len: int) : struct (uint64 * uint64) =
        let alignedLen = (len + align - 1) &&& ~~~(align - 1)
        let off = this.Alloc(len)
        if len > 0 then Array.blit src srcOff staging off len
        struct (uint64 off, uint64 alignedLen)

    /// Bump-append 4 floats (16 bytes, 1 vec4) directly into the ring with zero allocations.
    member this.AppendVec4(x: float32, y: float32, z: float32, w: float32) : struct (uint64 * uint64) =
        let off = this.Alloc(16)
        Gpu.RbtCompat.writeF32LE staging off x
        Gpu.RbtCompat.writeF32LE staging (off + 4) y
        Gpu.RbtCompat.writeF32LE staging (off + 8) z
        Gpu.RbtCompat.writeF32LE staging (off + 12) w
        struct (uint64 off, uint64 align)

    /// Bump-append a 4x4 float matrix (64 bytes) directly into the ring with zero allocations.
    member this.AppendMat4(m: float32[], srcOff: int) : struct (uint64 * uint64) =
        let off = this.Alloc(64)
        let mutable i = 0
        while i < 16 do
            Gpu.RbtCompat.writeF32LE staging (off + i * 4) m.[srcOff + i]
            i <- i + 1
        struct (uint64 off, uint64 ((64 + align - 1) &&& ~~~(align - 1)))

    /// Upload all newly appended bytes in ONE single contiguous transfer.
    member _.Flush() : unit =
        let dirtyLen = cursor - flushedCursor
        if dirtyLen > 0 then
            if flushedCursor = 0 && dirtyLen = cap then
                device.WriteBuffer(gpuBuf, 0UL, staging)
            else
                // Upload contiguous [flushedCursor .. cursor) slice in one call
                let slice =
                    if flushedCursor = 0 && dirtyLen = staging.Length then staging
                    else
                        let tmp = Array.zeroCreate<byte> dirtyLen
                        Array.blit staging flushedCursor tmp 0 dirtyLen
                        tmp
                device.WriteBuffer(gpuBuf, uint64 flushedCursor, slice)
            flushedCursor <- cursor

    /// Zero-alloc flush when caller uses a transport/device supporting direct range upload.
    member _.FlushTo(uploadFn: GpuBuffer -> uint64 -> byte[] -> int -> int -> unit) : unit =
        let dirtyLen = cursor - flushedCursor
        if dirtyLen > 0 then
            uploadFn gpuBuf (uint64 flushedCursor) staging flushedCursor dirtyLen
            flushedCursor <- cursor

    member _.Destroy() : unit =
        device.DestroyBuffer gpuBuf

// --- Internal handle records ------------------------------------------------

[<Struct>]
type private UniformSlotSpec = {
    SetIdx: uint32
    Binding: uint32
    Slot: uint32
    RequiredBytes: uint64
    IsDynamic: bool
}

[<Struct>]
type private TexSlotSpec = {
    TexBinding: uint32
    SampBinding: uint32
    Slot: int
    IsCube: bool
}

type private VBuffer = {
    ResId: uint32
    Size: uint64
    Usage: BufferUsage
}

type private VTexture = {
    ResId: uint32
    Desc: TextureDescriptor
    VirglFormat: uint32
    Target: uint32
}

type private VTextureView = {
    TexId: uint64
    Format: TextureFormat
    BaseMip: uint32
    LastMip: uint32
    BaseLayer: uint32
    LastLayer: uint32
    mutable SurfaceHandle: uint32
    mutable SamplerViewHandle: uint32
    mutable HasMips: bool
}

type private VSampler = {
    Handle: uint32
    NoMipHandle: uint32
    Desc: SamplerDescriptor
}

type private VShader = {
    Tgsi: TgsiShader
    /// Bytes the shader needs bound for each CONST slot; zero if unused.
    UniformBytes: int[]
    /// Bit N is set if CONST slot N has a runtime-indexed load.
    DynamicUniforms: uint64
    /// Texture bindings the shader samples as cubes.
    CubeTextures: Set<int>
    /// Pre-flattened uniform binding specs (avoids Map iteration on every draw).
    UniformSpecs: UniformSlotSpec[]
    /// Pre-flattened texture/sampler binding specs (avoids Map iteration on every draw).
    TexSpecs: TexSlotSpec[]
    Handle: uint32
    mutable References: int
}

type private VBindGroupLayout = {
    Entries: BindGroupLayoutEntry[]
}

[<Literal>]
let private MaxFastBgBindings = 32

type private VBindGroup = {
    Layout: BindGroupLayoutEntry[]
    Entries: Map<uint32, BindGroupResource>
    /// Flat integer-indexed binding slots 0..31 for O(1) lookup without Map traversal.
    FastMask: uint32
    FastSlots: BindGroupResource[]
}

let inline private tryGetBgEntry (bg: VBindGroup) (binding: uint32) : BindGroupResource voption =
    if binding < uint32 MaxFastBgBindings then
        if ((bg.FastMask >>> int binding) &&& 1u) <> 0u then ValueSome bg.FastSlots.[int binding]
        else ValueNone
    else
        match bg.Entries.TryFind binding with
        | Some r -> ValueSome r
        | Option.None -> ValueNone

type private VRenderPipeline = {
    Desc: RenderPipelineDescriptor
    Vs: VShader
    Fs: VShader option
    BlendHandle: uint32
    RasterHandle: uint32
    DsaHandle: uint32
    UsesStencil: bool
    VeHandle: uint32
    VbSlots: uint32[]
    VbStrides: uint32[]
}

type private VComputePipeline = {
    Desc: ComputePipelineDescriptor
    Cs: VShader
}

// Compact struct-packed pass operation (eliminates per-draw DU + linked-list cons allocations).
[<Literal>]
let private OpSetPipeline     = 1uy
[<Literal>]
let private OpSetBindGroup    = 2uy
[<Literal>]
let private OpSetVertexBuffer = 3uy
[<Literal>]
let private OpSetIndexBuffer  = 4uy
[<Literal>]
let private OpSetViewport     = 5uy
[<Literal>]
let private OpSetScissor      = 6uy
[<Literal>]
let private OpSetBlendColor   = 7uy
[<Literal>]
let private OpSetStencilRef   = 8uy
[<Literal>]
let private OpDraw            = 9uy
[<Literal>]
let private OpDrawIndexed     = 10uy
[<Literal>]
let private OpSetUboSlice     = 11uy

[<Struct>]
type private PassOpStruct = {
    Kind: byte
    U0: uint32
    U1: uint32
    U2: uint32
    U3: uint32
    I0: int32
    L0: uint64
    L1: uint64
}

type private CmdOp =
    | CmdRenderPass of RenderPassDescriptor * PassOpStruct[] * int
    | CmdComputePass of ComputeOp list
    | CmdCopyBufToBuf of src: uint64 * srcOff: uint64 * dst: uint64 * dstOff: uint64 * size: uint64
    | CmdCopyBufToTex of src: uint64 * srcOff: uint64 * rowStride: uint32 * dst: uint64 * x: uint32 * y: uint32 * w: uint32 * h: uint32
    | CmdCopyTexToBuf of src: uint64 * x: uint32 * y: uint32 * w: uint32 * h: uint32 * dst: uint64 * dstOff: uint64 * rowStride: uint32
    | CmdCopyTexToTex of src: uint64 * dst: uint64 * w: uint32 * h: uint32

and private ComputeOp =
    | CSetPipeline of uint64
    | CSetBindGroup of uint32 * uint64
    | CDispatch of uint32 * uint32 * uint32

let inline private mkOp (kind: byte) (u0: uint32) (u1: uint32) (u2: uint32) (u3: uint32) (i0: int32) (l0: uint64) (l1: uint64) : PassOpStruct =
    { Kind = kind; U0 = u0; U1 = u1; U2 = u2; U3 = u3; I0 = i0; L0 = l0; L1 = l1 }

type private VirglRenderPass
    (
        ops: List<CmdOp>,
        desc: RenderPassDescriptor,
        requireStencilBacking: RenderPassDescriptor -> GpuRenderPipeline -> unit,
        borrowBuf: unit -> PassOpStruct[],
        returnBuf: PassOpStruct[] -> unit
    ) =
    let mutable arr = borrowBuf ()
    let mutable len = 0
    let push (op: PassOpStruct) =
        if len >= arr.Length then
            let grown = Array.zeroCreate<PassOpStruct> (arr.Length * 2)
            Array.blit arr 0 grown 0 len
            arr <- grown
            returnBuf arr
        arr.[len] <- op
        len <- len + 1

    /// Fast-path direct UBO slice bind (for VirglUboRing bump-appended per-draw uniforms).
    member _.SetUniformSlice(pipeShaderType: uint32, constSlot: uint32, buf: GpuBuffer, offset: uint64, size: uint64) =
        push (mkOp OpSetUboSlice pipeShaderType constSlot (uint32 offset) (uint32 size) 0 buf.Id 0UL)

    interface IGpuRenderPass with
        member _.SetPipeline(p) =
            requireStencilBacking desc p
            push (mkOp OpSetPipeline 0u 0u 0u 0u 0 p.Id 0UL)
        member _.SetBindGroup(s, bg) =
            push (mkOp OpSetBindGroup s 0u 0u 0u 0 bg.Id 0UL)
        member _.SetVertexBuffer(s, b, o) =
            push (mkOp OpSetVertexBuffer s 0u 0u 0u 0 b.Id o)
        member _.SetIndexBuffer(b, f, o) =
            let fmtTag = match f with IndexFormat.Uint16 -> 2u | IndexFormat.Uint32 -> 4u
            push (mkOp OpSetIndexBuffer fmtTag 0u 0u 0u 0 b.Id o)
        member _.SetViewport(x, y, w, h, mn, mx) =
            let b0 = Gpu.RbtCompat.singleToUInt32Bits x
            let b1 = Gpu.RbtCompat.singleToUInt32Bits y
            let b2 = Gpu.RbtCompat.singleToUInt32Bits w
            let b3 = Gpu.RbtCompat.singleToUInt32Bits h
            let b4 = Gpu.RbtCompat.singleToUInt32Bits mn
            let b5 = Gpu.RbtCompat.singleToUInt32Bits mx
            push (mkOp OpSetViewport b0 b1 b2 b3 0 (uint64 b4 ||| (uint64 b5 <<< 32)) 0UL)
        member _.SetScissorRect(x, y, w, h) =
            push (mkOp OpSetScissor x y w h 0 0UL 0UL)
        member _.SetBlendConstant(c) =
            let r = Gpu.RbtCompat.singleToUInt32Bits c.R
            let g = Gpu.RbtCompat.singleToUInt32Bits c.G
            let b = Gpu.RbtCompat.singleToUInt32Bits c.B
            let a = Gpu.RbtCompat.singleToUInt32Bits c.A
            push (mkOp OpSetBlendColor r g b a 0 0UL 0UL)
        member _.SetStencilReference(r) =
            let b = uint32 (byte r)
            push (mkOp OpSetStencilRef b b 0u 0u 0 0UL 0UL)
#if RBT
        member _.SetStencilReferences(front, back) =
            push (mkOp OpSetStencilRef (uint32 front) (uint32 back) 0u 0u 0 0UL 0UL)
#endif
        member _.Draw(c, i, fv, fi) =
            push (mkOp OpDraw c i fv fi 0 0UL 0UL)
        member _.DrawIndexed(c, i, fi, bias, fInst) =
            push (mkOp OpDrawIndexed c i fi fInst bias 0UL 0UL)
        member _.End() = ops.Add(CmdRenderPass(desc, arr, len))
    interface IStencilRenderPass with
        member _.SetStencilReferences(front, back) =
            push (mkOp OpSetStencilRef (uint32 front) (uint32 back) 0u 0u 0 0UL 0UL)

type private VirglComputePass(ops: List<CmdOp>) =
    let cops = List<ComputeOp>()
    interface IGpuComputePass with
        member _.SetPipeline(p) = cops.Add(CSetPipeline p.Id)
        member _.SetBindGroup(s, bg) = cops.Add(CSetBindGroup(s, bg.Id))
        member _.DispatchWorkgroups(x, y, z) = cops.Add(CDispatch(x, y, z))
        member _.End() = ops.Add(CmdComputePass(List.ofSeq cops))

type private VirglCommandEncoder
    (
        rejectCubeAttachments: RenderPassDescriptor -> unit,
        requireStencilBacking: RenderPassDescriptor -> GpuRenderPipeline -> unit,
        rejectCubeCopy: GpuTexture -> unit,
        borrowBuf: unit -> PassOpStruct[],
        returnBuf: PassOpStruct[] -> unit,
        finishFn: List<CmdOp> -> GpuCommandBuffer
    ) =
    let ops = List<CmdOp>()
    let mutable passUsedScratch = false
    interface IGpuCommandEncoder with
        member _.BeginRenderPass(desc) =
            rejectCubeAttachments desc
            let borrow, ret =
                if not passUsedScratch then
                    passUsedScratch <- true
                    borrowBuf, returnBuf
                else
                    (fun () -> Array.zeroCreate<PassOpStruct> 64), (fun _ -> ())
            VirglRenderPass(ops, desc, requireStencilBacking, borrow, ret) :> IGpuRenderPass
        member _.BeginComputePass(_label) =
            VirglComputePass(ops) :> IGpuComputePass
        member _.PrepareSampledTexture(_tex) = ()
        member _.CopyBufferToBuffer(src, sOff, dst, dOff, size) =
            ops.Add(CmdCopyBufToBuf(src.Id, sOff, dst.Id, dOff, size))
        member _.CopyBufferToTexture(src, sOff, stride, dst, x, y, w, h) =
            rejectCubeCopy dst
            ops.Add(CmdCopyBufToTex(src.Id, sOff, stride, dst.Id, x, y, w, h))
        member _.CopyTextureToBuffer(src, x, y, w, h, dst, dOff, stride) =
            rejectCubeCopy src
            ops.Add(CmdCopyTexToBuf(src.Id, x, y, w, h, dst.Id, dOff, stride))
        member _.CopyTextureToTexture(src, dst, w, h) =
            rejectCubeCopy src
            rejectCubeCopy dst
            ops.Add(CmdCopyTexToTex(src.Id, dst.Id, w, h))
        member _.Finish() = finishFn ops

// --- Oversized submissions --------------------------------------------------

/// Splits a render pass that exceeds a transport's command budget. Only for that
/// case: a submission that fits needs none of this.
module internal DrawBudget =
    let private maxParts = 64

    /// Split a stream with one pipeline and one render pass, after any clears, into
    /// streams of at most `maxWords` words. Run in order, each in a fresh context but
    /// with the same resources, they clear and draw exactly what the original does.
    ///
    /// Parts end at draws. The first is the start of the original, so it alone has the
    /// clears. The others start with every object created and the latest state set so
    /// far. An index buffer is bound only once an indexed draw needs it.
    ///
    /// Throws InvalidOperationException, before returning any part, if the stream has
    /// anything else in it, or if a draw and its state don't fit in one part.
    [<Struct>]
    type private WordSeg =
        { Array: uint32[]
          Offset: int
          Count: int }

    let private emptyWordSeg : WordSeg = { Array = Array.empty; Offset = 0; Count = 0 }

    let split (maxWords: int) (words: uint32[]) : uint32[][] =
        let fail reason = invalidOp ("Cannot split VirGL stream: " + reason)
        let require ok reason = if not ok then fail reason
        match validateStreamOnly words with
        | Error e -> fail e
        | Ok _ -> ()
        let sizeList (segments: List<WordSeg>) =
            let mutable total = 0
            for i = 0 to segments.Count - 1 do total <- total + segments.[i].Count
            total
        let sizeArr (segments: WordSeg[]) =
            let mutable total = 0
            for i = 0 to segments.Length - 1 do total <- total + segments.[i].Count
            total

        let objects = Dictionary<uint32, int>() // handle -> object type
        let creates = List<WordSeg>()
        let createByHandle = Dictionary<uint32, WordSeg>()
        let emittedInPart = HashSet<uint32>()
        // The latest packet for each (replay order, stage or object type, slot).
        let state = Dictionary<struct (int * int * uint32), WordSeg>()
        let mutable index = emptyWordSeg
        // Everything since the last draw, except index buffers.
        let pending = List<WordSeg>()
        let parts = List<List<uint32>>()
        // Offset of the index buffer packet in effect in the last part.
        let mutable boundIndex = -1
        let emptySegs : WordSeg[] = [||]

        let collectRefs (seg: WordSeg) (target: HashSet<uint32>) =
            let hdr = seg.Array.[seg.Offset]
            let c = int (hdr &&& 0xFFu)
            let plen = int (hdr >>> 16)
            let add h = if h <> 0u then target.Add h |> ignore
            if c = ContextCmd.SetFramebufferState then
                for i in 2 .. plen do add seg.Array.[seg.Offset + i]
            elif c = ContextCmd.BindObject || c = ContextCmd.BindShader then
                add seg.Array.[seg.Offset + 1]
            elif c = ContextCmd.SetSamplerViews || c = ContextCmd.BindSamplerStates then
                for i in 3 .. plen do add seg.Array.[seg.Offset + i]

        let mutable pktOff = 0
        while pktOff < words.Length do
            let hdr = words.[pktOff]
            let cmd = int (hdr &&& 0xFFu)
            let pObjType = int ((hdr >>> 8) &&& 0xFFu)
            let pPayloadLen = int ((hdr >>> 16) &&& 0xFFFFu)
            let packet : WordSeg = { Array = words; Offset = pktOff; Count = pPayloadLen + 1 }
            let at i = words.[pktOff + i]
            let isObject kind handle =
                match objects.TryGetValue handle with
                | true, k -> k = kind
                | _ -> false
            let set order stage slot =
                pending.Add packet
                state.[struct (order, stage, slot)] <- packet
            let segEqual (a: WordSeg) (b: WordSeg) =
                if a.Count <> b.Count then false
                else
                    let mutable eq = true
                    let mutable k = 0
                    while eq && k < a.Count do
                        if a.Array.[a.Offset + k] <> b.Array.[b.Offset + k] then eq <- false
                        k <- k + 1
                    eq
            /// Set state that can be repeated but not changed.
            let setFixed order stage name =
                match state.TryGetValue(struct (order, stage, 0u)) with
                | true, old when not (segEqual old packet) -> fail ("it changes the " + name)
                | _ -> set order stage 0u

            if cmd = ContextCmd.CreateObject then
                require (pObjType <= ObjectType.Surface) "unsupported object type"
                require (Gpu.RbtCompat.dictTryAdd objects (at 1) pObjType) "object handle created twice"
                creates.Add packet
                createByHandle.[at 1] <- packet
                pending.Add packet
            elif cmd = ContextCmd.SetFramebufferState then
                for i in 2 .. pPayloadLen do
                    require (at i = 0u || isObject ObjectType.Surface (at i)) "unknown surface"
                // Clears can use other framebuffers before the first draw.
                if parts.Count = 0 then set 0 0 0u else setFixed 0 0 "framebuffer"
            elif cmd = ContextCmd.Clear then
                require (parts.Count = 0) "clear after a draw"
                pending.Add packet
            elif cmd = ContextCmd.BindObject then
                let kind = pObjType
                require (kind = ObjectType.Blend || kind = ObjectType.Rasterizer ||
                         kind = ObjectType.Dsa || kind = ObjectType.VertexElements) "unsupported object binding"
                require (isObject kind (at 1)) "unknown pipeline object"
                set 1 kind 0u
            elif cmd = ContextCmd.BindShader then
                let handle, stage = at 1, at 2
                require (stage <= Pipe.ShaderFragment) "unsupported shader stage"
                require (isObject ObjectType.Shader handle || (handle = 0u && stage = Pipe.ShaderFragment)) "unknown shader"
                set 2 (int stage) 0u
            elif cmd = ContextCmd.SetViewportState then
                // virglrenderer interprets viewport depth using the *bound* rasterizer.
                require (state.ContainsKey(struct (1, ObjectType.Rasterizer, 0u))) "viewport set before the rasterizer"
                require (pPayloadLen = 7 && at 1 = 0u) "unsupported viewport"
                set 3 0 0u
            elif cmd = ContextCmd.SetScissorState then
                require (pPayloadLen = 3 && at 1 = 0u) "unsupported scissor"
                set 4 0 0u
            elif cmd = ContextCmd.SetConstantBuffer then
                require (pPayloadLen = 6 && at 1 = Pipe.ShaderVertex && at 2 = 0u) "inline constants other than the viewport correction"
                set 5 0 0u
            elif cmd = ContextCmd.SetUniformBuffer then
                require (at 1 <= Pipe.ShaderFragment) "unsupported uniform buffer stage"
                set 6 (int (at 1)) (at 2)
            elif cmd = ContextCmd.SetSamplerViews || cmd = ContextCmd.BindSamplerStates then
                let order, kind =
                    if cmd = ContextCmd.SetSamplerViews then 7, ObjectType.SamplerView else 8, ObjectType.SamplerState
                require (at 1 <= Pipe.ShaderFragment) "unsupported sampler stage"
                let stage = int (at 1)
                require (at 2 = 0u) "partial sampler update"
                for i in 3 .. pPayloadLen do
                    require (at i = 0u || isObject kind (at i)) "unknown sampler object"
                set order stage 0u
            elif cmd = ContextCmd.SetVertexBuffers then set 9 0 0u
            elif cmd = ContextCmd.SetBlendColor then set 10 0 0u
            elif cmd = ContextCmd.SetStencilRef then set 11 0 0u
            elif cmd = ContextCmd.SetIndexBuffer then index <- packet
            elif cmd = ContextCmd.DrawVbo then
                require (pPayloadLen = 12 && at 4 <= 1u && at 12 = 0u) "unsupported draw"
                let indexed = at 4 = 1u
                require (not indexed || index.Count = 4) "indexed draw without an index buffer"
                let newIndex = if indexed && boundIndex <> index.Offset then index else emptyWordSeg
                let extraCreates = List<WordSeg>()
                if parts.Count > 0 then
                    let refs = HashSet<uint32>()
                    for seg in pending do
                        let c = int (seg.Array.[seg.Offset] &&& 0xFFu)
                        if c = ContextCmd.CreateObject then
                            let h = seg.Array.[seg.Offset + 1]
                            emittedInPart.Add h |> ignore
                        else collectRefs seg refs
                    for h in refs do
                        if not (emittedInPart.Contains h) then
                            match createByHandle.TryGetValue h with
                            | true, seg -> extraCreates.Add seg
                            | _ -> ()
                let fits =
                    parts.Count > 0 &&
                    parts.[parts.Count - 1].Count + sizeList extraCreates + sizeList pending + newIndex.Count + packet.Count <= maxWords
                let setup =
                    if fits || parts.Count = 0 then
                        if extraCreates.Count = 0 then
                            if pending.Count = 0 then emptySegs else pending.ToArray()
                        else
                            let combined = Array.zeroCreate<WordSeg> (extraCreates.Count + pending.Count)
                            for i = 0 to extraCreates.Count - 1 do combined.[i] <- extraCreates.[i]
                            for i = 0 to pending.Count - 1 do combined.[extraCreates.Count + i] <- pending.[i]
                            combined
                    else
                        let arr = ResizeArray<struct (int * int * uint32) * WordSeg>()
                        for kv in state do arr.Add(kv.Key, kv.Value)
                        let sorted = arr.ToArray()
                        for i = 1 to sorted.Length - 1 do
                            let item = sorted.[i]
                            let mutable j = i - 1
                            while j >= 0 && fst sorted.[j] > fst item do
                                sorted.[j + 1] <- sorted.[j]
                                j <- j - 1
                            sorted.[j + 1] <- item
                        let neededHandles = HashSet<uint32>()
                        for i = 0 to sorted.Length - 1 do collectRefs (snd sorted.[i]) neededHandles
                        let neededCreates = List<WordSeg>(neededHandles.Count)
                        for h in neededHandles do
                            match createByHandle.TryGetValue h with
                            | true, seg -> neededCreates.Add seg
                            | _ -> ()
                        let combined = Array.zeroCreate<WordSeg> (neededCreates.Count + sorted.Length)
                        for i = 0 to neededCreates.Count - 1 do combined.[i] <- neededCreates.[i]
                        for i = 0 to sorted.Length - 1 do combined.[neededCreates.Count + i] <- snd sorted.[i]
                        combined
                let indexSetup = if fits || not indexed then newIndex else index
                if not fits then
                    require (parts.Count < maxParts) "too many parts"
                    require (sizeArr setup + indexSetup.Count + packet.Count <= maxWords) "a single draw exceeds the budget"
                    parts.Add(List<uint32>(min maxWords 4096))
                    emittedInPart.Clear()
                    boundIndex <- -1
                let part = parts.[parts.Count - 1]
                for si = 0 to setup.Length - 1 do
                    let segment = setup.[si]
                    if int (segment.Array.[segment.Offset] &&& 0xFFu) = ContextCmd.CreateObject then
                        emittedInPart.Add segment.Array.[segment.Offset + 1] |> ignore
                    for wi = 0 to segment.Count - 1 do part.Add segment.Array.[segment.Offset + wi]
                for wi = 0 to indexSetup.Count - 1 do part.Add indexSetup.Array.[indexSetup.Offset + wi]
                for wi = 0 to packet.Count - 1 do part.Add packet.Array.[packet.Offset + wi]
                if indexed then boundIndex <- index.Offset
                pending.Clear()
            else fail ("unsupported command " + string cmd)
            pktOff <- pktOff + 1 + pPayloadLen

        require (parts.Count > 0) "it draws nothing"
        Array.init parts.Count (fun i -> parts.[i].ToArray())

// --- VirglDevice ------------------------------------------------------------

let mutable private lastHandleId = 0L

/// Managed handle IDs are unique across every VirglDevice in the process, so
/// one device can never mistake another's handle for its own. They are never
/// reused, and are unrelated to the per-device VirGL resource and object IDs.
let private allocId () : uint64 =
#if RBT
    lastHandleId <- lastHandleId + 1L
    let id = lastHandleId
#else
    let id = Threading.Interlocked.Increment(&lastHandleId)
#endif
    if id <= 0L then invalidOp "VirGL handle space exhausted"
    uint64 id

/// virglrenderer truncates viewport origins and extents to integers. Fit one axis
/// of a viewport to an integer range that it represents exactly, and find the
/// clip-space transform that puts vertices back where the real viewport would.
///
/// The range is the pixels whose centers are in [origin, origin + extent), so
/// clipping to it neither adds nor removes triangle samples at the viewport's
/// edges. An integral extent keeps its size, whatever the origin, so its scale is
/// exactly one; an integral origin as well gives the identity.
///
/// Returns the viewport's half size and center, then the clip-space scale and
/// offset. The half size is zero if the viewport contains no pixel center.
let private fitViewportAxis (origin: float32) (extent: float32) (targetSize: uint32) =
    let origin, extent = float origin, float extent
    let mutable first = ceil (origin - 0.5)
    let mutable last = ceil (origin + extent - 0.5)
    // GL silently clamps viewports beyond its limits, which would move vertices.
    // Pixels outside the target don't matter, so leave them out instead.
    if first < -16384.0 || last > 32767.0 || last - first > 16384.0 then
        first <- max first 0.0
        last <- min last (float targetSize)
    let size = last - first
    if size > 0.0 then
        struct (float32 (size * 0.5), float32 (first + size * 0.5),
                float32 (extent / size), float32 ((2.0 * (origin - first) + (extent - size)) / size))
    else struct (0.0f, 0.0f, 1.0f, 0.0f)

type VirglDevice(transport: IVirglTransport) =
    let mutable imageExt : IVirglImageTransport option = Option.None
    let mutable layerExt : IVirglLayerTransport option = Option.None
    let mutable geomExt : IVirglGeometryTransport option = Option.None
    let mutable sliceExt : IVirglSliceTransport option = Option.None
    // Wire IDs, scoped to this device's transport and context.
    let mutable nextResId = 1u
    let mutable nextObjHandle = 1u
    let allocRes () = let r = nextResId in nextResId <- nextResId + 1u; r
    let allocObj () = let h = nextObjHandle in nextObjHandle <- nextObjHandle + 1u; h

    let buffers = FlatHandleTable<VBuffer>()
    let textures = FlatHandleTable<VTexture>()
    let views = FlatHandleTable<VTextureView>()
    let samplers = FlatHandleTable<VSampler>()
    let shaders = FlatHandleTable<VShader>()
    let bgls = FlatHandleTable<VBindGroupLayout>()
    let bgs = FlatHandleTable<VBindGroup>()
    let renderPipes = FlatHandleTable<VRenderPipeline>()
    let computePipes = FlatHandleTable<VComputePipeline>()
    let cmdBufs = Dictionary<uint64, CmdOp list>()

    // Reusable per-device scratch arrays (eliminates per-draw allocations on hot path).
    let vbStridesScratch = Array.zeroCreate<uint32> 16
    let vbOffsetsScratch = Array.zeroCreate<uint32> 16
    let vbResScratch     = Array.zeroCreate<uint32> 16
    let viewHandlesScratch = Array.zeroCreate<uint32> 32
    let sampHandlesScratch = Array.zeroCreate<uint32> 32
    let mutable lastVsViewsScratch = Array.zeroCreate<uint32> 16
    let mutable lastVsSampsScratch = Array.zeroCreate<uint32> 16
    let mutable lastFsViewsScratch = Array.zeroCreate<uint32> 16
    let mutable lastFsSampsScratch = Array.zeroCreate<uint32> 16
    let boundBgsArr = Array.zeroCreate<VBindGroup> 8
    let boundVbIds  = Array.zeroCreate<uint64> 16
    let boundVbOffs = Array.zeroCreate<uint64> 16
    let reusableCb = VirglCommandBuffer()
    let mutable reusablePassOps = Array.zeroCreate<PassOpStruct> 1024
    let mutable passOpsInUse = false

    // Pending object lifecycle commands flushed at the start of Submit3d
    let pendingCmds = VirglCommandBuffer()
    let mutable lastFence = 0UL
    let mutable disposed = false
#if !RBT
    let mutable readScratch : byte[] = [||]
#endif

#if RBT_GPU_QA
    // Depth-tested indexed draws per color texture, for QA builds only. Each recorded
    // entry is a texture, whether its earlier contents were replaced, draws and indices.
    let qaRecorded = List<struct (uint64 * bool * int * uint64)>()
    // What has been submitted successfully since each texture's last export.
    let qaDrawn = Dictionary<uint64, struct (int * uint64)>()
    let mutable qaExported = struct (0, 0UL)

    let qaCommit () =
        for entry in qaRecorded do
            let struct (texture, replaced, draws, indices) = entry
            let struct (oldDraws, oldIndices) =
                match qaDrawn.TryGetValue texture with
                | true, drawn when not replaced -> drawn
                | _ -> struct (0, 0UL)
            qaDrawn.[texture] <- struct (oldDraws + draws, oldIndices + indices)
        qaRecorded.Clear()

    /// Whether the pipeline writes color, and tests and writes depth.
    let qaTestsDepth (rp: VRenderPipeline) =
        rp.Fs.IsSome
        && rp.Desc.Targets |> Array.exists (fun t -> t.WriteMask <> ColorWriteMask.None)
        && (match rp.Desc.DepthStencil with
            | Some ds ->
                ds.DepthWriteEnabled && ds.DepthCompare <> CompareFunction.Always && ds.DepthCompare <> CompareFunction.Never
            | Option.None -> false)
#endif

    let bytesPerTexel = function
        | RGBA16Float -> 8
        | RGBA32Float -> 16
        | R8Unorm -> 1
        | RG8Unorm | Depth16Unorm -> 2
        | _ -> 4

    /// The zeros that `clearCube` needs for a cube of this extent: whole rows of one
    /// face, at most 16 MiB. Empty if the transport itself guarantees zeroed cubes.
    let cubeZeros (extent: uint32) : byte[] =
        let hasLayer =
#if RBT
            layerExt.IsSome
#else
            match box transport with | :? IVirglLayerTransport -> true | _ -> false
#endif
        if hasLayer then Array.empty
        else
            // The largest extent of common GL hosts. It also keeps the sizes below,
            // and every pitch and coordinate in clearCube, far from overflowing.
            if extent > 16384u then invalidArg "desc" "VirGL cube texture exceeds 16384 texels per side"
            let pitch = extent * 4u // CubeRules only allows 4-byte formats.
            let rows = min extent (16u * 1024u * 1024u / pitch)
            Array.zeroCreate (int (pitch * rows))

    /// Zero all six faces of a new cube, reusing `zeros` for every upload. Nothing
    /// submitted so far can use the resource, so there is no need to wait.
    let clearCube resId (extent: uint32) (zeros: byte[]) =
        let pitch = extent * 4u
        let blockRows = uint32 zeros.Length / pitch
        for face in 0u .. 5u do
            let mutable y = 0u
            while y < extent do
                let rows = min blockRows (extent - y)
                transport.UploadResource(resId, 0u, 0u, y, face, extent, rows, 1u, pitch, zeros)
                y <- y + rows

    let flushPendingOnly () =
        if pendingCmds.Count > 0 then
            let words = pendingCmds.ToArray()
            pendingCmds.ClearBuffer()
            lastFence <- transport.Submit3d words

    let waitForSubmission () =
        if lastFence <> 0UL && not (transport.WaitFence(lastFence, UInt64.MaxValue)) then
            invalidOp "VirGL submission did not complete"

    // A shader module may be destroyed immediately after pipeline creation.
    // VirGL pipelines bind the underlying shader object again on every use.
    let retainShader (s: VShader) = s.References <- s.References + 1

    let releaseShader (s: VShader) =
        s.References <- s.References - 1
        if s.References = 0 then pendingCmds.DestroyObject(ObjectType.Shader, s.Handle)

    let releasePipeline (p: VRenderPipeline) =
        releaseShader p.Vs
        Option.iter releaseShader p.Fs
        pendingCmds.DestroyObject(ObjectType.Blend, p.BlendHandle)
        pendingCmds.DestroyObject(ObjectType.Rasterizer, p.RasterHandle)
        pendingCmds.DestroyObject(ObjectType.Dsa, p.DsaHandle)
        pendingCmds.DestroyObject(ObjectType.VertexElements, p.VeHandle)

    let releaseView (v: VTextureView) =
        if v.SurfaceHandle <> 0u then pendingCmds.DestroyObject(ObjectType.Surface, v.SurfaceHandle)
        if v.SamplerViewHandle <> 0u then pendingCmds.DestroyObject(ObjectType.SamplerView, v.SamplerViewHandle)

    let ensureSurface (tex: VTexture) (v: VTextureView) (cb: VirglCommandBuffer) : uint32 =
        if v.SurfaceHandle = 0u then
            let h = allocObj ()
            cb.CreateSurface(h, tex.ResId, textureFormatToVirgl v.Format, v.BaseMip, v.BaseLayer, v.LastLayer)
            v.SurfaceHandle <- h
        v.SurfaceHandle

    let ensureSamplerView (tex: VTexture) (v: VTextureView) (cb: VirglCommandBuffer) : uint32 =
        if v.SamplerViewHandle = 0u then
            let h = allocObj ()
            let lastMip =
                if v.LastMip > v.BaseMip then v.LastMip
                elif tex.Target = Pipe.Texture2D &&
                     not (tex.Desc.Usage.HasFlag TextureUsage.RenderAttachment) &&
                     (tex.VirglFormat = Pipe.FmtB8G8R8A8Unorm || tex.VirglFormat = Pipe.FmtR8G8B8A8Unorm) &&
                     tex.Desc.Width >= 2u && tex.Desc.Height >= 2u &&
                     (tex.Desc.Width &&& (tex.Desc.Width - 1u)) = 0u &&
                     (tex.Desc.Height &&& (tex.Desc.Height - 1u)) = 0u then
                    let mutable d = max tex.Desc.Width tex.Desc.Height
                    let mutable lvls = 0u
                    while d > 1u do
                        d <- d >>> 1
                        lvls <- lvls + 1u
                    lvls
                else v.LastMip
            cb.CreateSamplerView(h, tex.ResId, textureFormatToVirgl v.Format, tex.Target,
                                 v.BaseLayer, v.LastLayer, v.BaseMip, lastMip, Pipe.SwizzleIdentityRgba)
            v.SamplerViewHandle <- h
            v.HasMips <- lastMip > v.BaseMip
        v.SamplerViewHandle

    /// Bind exactly the uniform bytes that `shader` can read using flat precomputed specs.
    let bindUniformsFlat (cb: VirglCommandBuffer) (shader: VShader) (groups: VBindGroup[]) (groupMask: uint32) =
        let specs = shader.UniformSpecs
        let mutable i = 0
        while i < specs.Length do
            let sp = specs.[i]
            let required = sp.RequiredBytes
            if required > 0UL then
                let inline where () = " at set " + string sp.SetIdx + ", binding " + string sp.Binding
                let resource =
                    if sp.SetIdx < 8u && ((groupMask >>> int sp.SetIdx) &&& 1u) <> 0u then
                        tryGetBgEntry groups.[int sp.SetIdx] sp.Binding
                    else ValueNone
                match resource with
                | ValueSome (BufferBinding(gb, off, sz)) ->
                    match buffers.TryFind gb.Id with
                    | ValueSome bo ->
                        if not (bo.Usage.HasFlag BufferUsage.Uniform) then
                            invalidOp ("VirGL buffer lacks uniform usage" + where ())
                        if off % 16UL <> 0UL then
                            invalidArg "binding" ("VirGL uniform offset is not a multiple of 16" + where ())
                        if off > bo.Size || sz > bo.Size - off then
                            invalidArg "binding" ("VirGL uniform range exceeds buffer" + where ())
                        let available = if sz = 0UL then bo.Size - off else sz
                        if available < required then
                            invalidArg "binding" ("VirGL shader needs " + string required + " uniform bytes but has " + string available + where ())
                        if available > required && sp.IsDynamic then
                            invalidArg "binding" ("Unsupported VirGL uniform range: dynamically indexed uniforms are limited to " + string required + " bytes but the binding has " + string available + where ())
                        cb.SetUniformBuffer(shader.Tgsi.PipeShaderType, sp.Slot, uint32 off, uint32 required, bo.ResId)
                    | ValueNone -> invalidOp ("Unknown or destroyed VirGL uniform buffer" + where ())
                | ValueSome _ -> invalidOp ("Expected a VirGL uniform buffer" + where ())
                | ValueNone -> invalidOp ("Missing VirGL uniform buffer" + where ())
            i <- i + 1

    /// Bind exactly the uniform bytes that `shader` can read (Dictionary path for compute).
    let bindUniforms (cb: VirglCommandBuffer) (shader: VShader) (groups: Dictionary<uint32, VBindGroup>) =
        let specs = shader.UniformSpecs
        let mutable i = 0
        while i < specs.Length do
            let sp = specs.[i]
            let required = sp.RequiredBytes
            if required > 0UL then
                let inline where () = " at set " + string sp.SetIdx + ", binding " + string sp.Binding
                let resource =
                    match groups.TryGetValue sp.SetIdx with
                    | true, bg -> tryGetBgEntry bg sp.Binding
                    | _ -> ValueNone
                match resource with
                | ValueSome (BufferBinding(gb, off, sz)) ->
                    match buffers.TryFind gb.Id with
                    | ValueSome bo ->
                        if not (bo.Usage.HasFlag BufferUsage.Uniform) then
                            invalidOp ("VirGL buffer lacks uniform usage" + where ())
                        if off % 16UL <> 0UL then
                            invalidArg "binding" ("VirGL uniform offset is not a multiple of 16" + where ())
                        if off > bo.Size || sz > bo.Size - off then
                            invalidArg "binding" ("VirGL uniform range exceeds buffer" + where ())
                        let available = if sz = 0UL then bo.Size - off else sz
                        if available < required then
                            invalidArg "binding" ("VirGL shader needs " + string required + " uniform bytes but has " + string available + where ())
                        if available > required && sp.IsDynamic then
                            invalidArg "binding" ("Unsupported VirGL uniform range: dynamically indexed uniforms are limited to " + string required + " bytes but the binding has " + string available + where ())
                        cb.SetUniformBuffer(shader.Tgsi.PipeShaderType, sp.Slot, uint32 off, uint32 required, bo.ResId)
                    | ValueNone -> invalidOp ("Unknown or destroyed VirGL uniform buffer" + where ())
                | ValueSome _ -> invalidOp ("Expected a VirGL uniform buffer" + where ())
                | ValueNone -> invalidOp ("Missing VirGL uniform buffer" + where ())
            i <- i + 1

    /// Everything is validated before any state changes. Stencil is enabled only if given.
    let createRenderPipeline (desc: RenderPipelineDescriptor) (stencil: StencilState option) : Result<GpuRenderPipeline, string> =
        match shaders.TryFind desc.VertexShader.Id with
        | ValueNone -> Error "missing vertex shader module"
        | ValueSome vs when vs.Tgsi.Stage <> Stage.Vertex -> Error "expected a vertex shader module"
        | ValueSome _ when desc.FragmentShader |> Option.exists (fun fm ->
            not (shaders.ContainsKey fm.Id) || shaders.[fm.Id].Tgsi.Stage <> Stage.Fragment) ->
            Error "missing or invalid fragment shader module"
        | ValueSome vs when vs.Tgsi.InputMap |> Map.exists (fun location _ ->
            not (desc.VertexBuffers |> Array.exists (fun vb ->
                vb.Attributes |> Array.exists (fun a -> a.ShaderLocation = uint32 location)))) ->
            Error "missing VirGL vertex input"
        // CreateBlend encodes one state for all targets.
        | ValueSome _ when desc.Targets |> Array.exists (fun t ->
            t.WriteMask <> desc.Targets.[0].WriteMask || t.Blend <> desc.Targets.[0].Blend) ->
            Error "VirGL color targets must share their blend state and write mask"
        | ValueSome _ when stencil.IsSome && desc.DepthStencil |> Option.forall (fun ds ->
            ds.Format <> TextureFormat.Depth24PlusStencil8) ->
            Error "VirGL stencil pipelines require a Depth24PlusStencil8 target"
        | ValueSome vs ->
            let fsOpt = desc.FragmentShader |> Option.map (fun fm -> shaders.[fm.Id])
            retainShader vs
            Option.iter retainShader fsOpt
            let id = allocId ()
            let blendH = allocObj ()
            let rasterH = allocObj ()
            let dsaH = allocObj ()
            let veH = allocObj ()

            let writeMask, blendOpt =
                if desc.Targets.Length > 0 then desc.Targets.[0].WriteMask, desc.Targets.[0].Blend
                else ColorWriteMask.All, Option.None
            pendingCmds.CreateBlend(blendH, writeMask, blendOpt)
            pendingCmds.CreateRasterizer(
                rasterH,
                desc.Primitive.FrontFace = FrontFace.CCW,
                desc.Primitive.CullMode,
                true,
                true)
            match desc.DepthStencil with
            | Some ds -> pendingCmds.CreateDsa(dsaH, true, ds.DepthWriteEnabled, ds.DepthCompare, ?stencil = stencil)
            | Option.None -> pendingCmds.CreateDsa(dsaH, false, false, CompareFunction.Always)

            let elements = Array.zeroCreate<uint32 * uint32 * uint32 * uint32> vs.Tgsi.InputMap.Count
            let vbCount = desc.VertexBuffers.Length
            let vbSlots = Array.zeroCreate<uint32> vbCount
            let vbStrides = Array.zeroCreate<uint32> vbCount
            for slotIdx = 0 to vbCount - 1 do
                let vbl = desc.VertexBuffers.[slotIdx]
                let slot = uint32 slotIdx
                let divisor = match vbl.StepMode with VertexStepMode.Instance -> 1u | VertexStepMode.Vertex -> 0u
                vbSlots.[slotIdx] <- slot
                vbStrides.[slotIdx] <- uint32 vbl.ArrayStride
                for attr in vbl.Attributes do
                    match vs.Tgsi.InputMap.TryFind(int attr.ShaderLocation) with
                    | Some input -> elements.[input] <- uint32 attr.Offset, divisor, slot, vertexFormatToVirgl attr.Format
                    | Option.None -> ()
            pendingCmds.CreateVertexElements(veH, elements)

            renderPipes.[id] <- {
                Desc = desc; Vs = vs; Fs = fsOpt
                BlendHandle = blendH; RasterHandle = rasterH; DsaHandle = dsaH; UsesStencil = stencil.IsSome; VeHandle = veH
                VbSlots = vbSlots; VbStrides = vbStrides
            }
            Ok { Id = id }

    /// Refuse a stencil pipeline in a pass without stencil storage. This runs while the
    /// pass is encoded, so a bad pass cannot fail a submission that has other work in it.
    let requireStencilBacking (pass: RenderPassDescriptor) (pipeline: GpuRenderPipeline) =
        match renderPipes.TryFind pipeline.Id with
        | ValueSome rp when rp.UsesStencil ->
            let isBacked (attachment: RenderPassDepthStencilAttachment) =
                match views.TryFind attachment.View.Id with
                | ValueSome v ->
                    v.Format = TextureFormat.Depth24PlusStencil8 &&
                    (match textures.TryFind v.TexId with
                     | ValueSome t -> t.Desc.Format = TextureFormat.Depth24PlusStencil8
                     | ValueNone -> false)
                | ValueNone -> false
            if not (Option.exists isBacked pass.DepthStencilAttachment) then
                invalidOp "VirGL stencil pipelines require a Depth24PlusStencil8 attachment"
        | _ -> ()

    // Cubes are only sampled and written by layer. As with stencil backing, other uses
    // are refused while encoding, so they cannot fail a submission.
    let rejectCubeCopy (texture: GpuTexture) =
        match textures.TryFind texture.Id with
        | ValueSome t when t.Target = Pipe.TextureCube ->
            invalidArg "texture" "VirGL cube textures can only be written with WriteTextureLayer"
        | _ -> ()

    let rejectCubeAttachments (pass: RenderPassDescriptor) =
        let check (view: GpuTextureView) =
            match views.TryFind view.Id with
            | ValueSome v ->
                match textures.TryFind v.TexId with
                | ValueSome t when t.Target = Pipe.TextureCube ->
                    invalidArg "desc" "VirGL cube textures cannot be render attachments"
                | _ -> ()
            | ValueNone -> ()
        for ca in pass.ColorAttachments do check ca.View
        match pass.DepthStencilAttachment with
        | Some da -> check da.View
        | Option.None -> ()

    let recordRenderPass (cb: VirglCommandBuffer) (rpDesc: RenderPassDescriptor) (ops: PassOpStruct[]) (opCount: int) =
        // Resolve color & depth surfaces and dimensions
        let mutable fbW = 1u
        let mutable fbH = 1u
        let colorCount = rpDesc.ColorAttachments.Length
        let cbufHandles = Array.zeroCreate<uint32> colorCount
        let surface viewId =
            let v = views.[viewId]
            let t = textures.[v.TexId]
            fbW <- max 1u (t.Desc.Width >>> int v.BaseMip)
            fbH <- max 1u (t.Desc.Height >>> int v.BaseMip)
            ensureSurface t v cb
        for ci = 0 to colorCount - 1 do
            cbufHandles.[ci] <- surface rpDesc.ColorAttachments.[ci].View.Id
        let zHandle =
            match rpDesc.DepthStencilAttachment with
            | Some da -> surface da.View.Id
            | Option.None -> 0u

        // CLEAR has one color for all the buffers it names, and hosts differ in whether
        // they clear only those. So clear each of several targets while it alone is bound.
        let several = colorCount > 1
        if several && rpDesc.ColorAttachments |> Array.exists (fun ca -> ca.LoadOp = LoadOp.Clear) then
            cb.SetScissorState(0u, 0u, 0u, fbW, fbH)
            for i = 0 to colorCount - 1 do
                let ca = rpDesc.ColorAttachments.[i]
                if ca.LoadOp = LoadOp.Clear then
                    let cv = ca.ClearValue
                    cb.SetFramebufferState(0u, [| cbufHandles.[i] |])
                    cb.Clear(Pipe.ClearColor0, cv.R, cv.G, cv.B, cv.A, 1.0, 0u)

        cb.SetFramebufferState(zHandle, cbufHandles)

        // Default full-target viewport & scissor
        let mutable viewport = struct (0.0f, 0.0f, float32 fbW, float32 fbH, 0.0f, 1.0f)
        let mutable viewportEmpty = false
        let mutable correctionValid = false
        let mutable correction = struct (0.0f, 0.0f, 0.0f, 0.0f)
        let emitViewport () =
            let struct (x, y, w, h, minD, maxD) = viewport
            let struct (halfW, centerX, scaleX, offsetX) = fitViewportAxis x w fbW
            let struct (halfH, centerY, scaleY, offsetY) = fitViewportAxis y h fbH
            viewportEmpty <- halfW = 0.0f || halfH = 0.0f
            if not viewportEmpty then
                cb.SetViewportState(0u, halfW, halfH, maxD - minD, centerX, centerY, minD)
                let struct (sx, sy, ox, oy) = correction
                if not correctionValid || sx <> scaleX || sy <> scaleY || ox <> offsetX || oy <> offsetY then
                    correctionValid <- true
                    correction <- struct (scaleX, scaleY, offsetX, offsetY)
                    cb.SetViewportCorrection(scaleX, scaleY, offsetX, offsetY)
        cb.SetScissorState(0u, 0u, 0u, fbW, fbH)
        let mutable lastScX = 0u
        let mutable lastScY = 0u
        let mutable lastScW = fbW
        let mutable lastScH = fbH

        // Clears of depth, stencil and a single color target
        let mutable clearMask = 0u
        let mutable cr, cg, cb_, ca_ = 0.0f, 0.0f, 0.0f, 0.0f
        let mutable cd = 1.0
        let mutable cs = 0u
        if colorCount = 1 && rpDesc.ColorAttachments.[0].LoadOp = LoadOp.Clear then
            let cv = rpDesc.ColorAttachments.[0].ClearValue
            clearMask <- clearMask ||| Pipe.ClearColor0
            cr <- cv.R; cg <- cv.G; cb_ <- cv.B; ca_ <- cv.A
        match rpDesc.DepthStencilAttachment with
        | Some da ->
            if da.DepthLoadOp = LoadOp.Clear then
                clearMask <- clearMask ||| Pipe.ClearDepth
                cd <- float da.DepthClearValue
            if da.StencilLoadOp = LoadOp.Clear then
                clearMask <- clearMask ||| Pipe.ClearStencil
                cs <- da.StencilClearValue
        | Option.None -> ()
        if clearMask <> 0u then
            cb.Clear(clearMask, cr, cg, cb_, ca_, cd, cs)

        // 64-bit dirty-bitset state tracker + flat integer-indexed binding arrays (zero heap allocs)
        let mutable dirty = VirglDirty.All
        let mutable curPipe : VRenderPipeline voption = ValueNone
        let mutable curPipeId = 0UL
        let mutable lastBlendHandle = 0u
        let mutable lastRasterHandle = 0u
        let mutable lastDsaHandle = 0u
        let mutable lastVeHandle = 0u
        let mutable lastVsHandle = 0u
        let mutable lastFsHandle = UInt32.MaxValue
        let mutable lastVpSent = false
        let mutable lastBgPipeId = 0UL
        let mutable lastVbPipeId = 0UL
        let mutable indexBufValid = false
        let mutable indexBo = Unchecked.defaultof<VBuffer>
        let mutable indexSize = 0UL
        let mutable indexOff = 0UL
        let mutable lastIbResId = 0u
        let mutable lastIbSize = 0u
        let mutable lastIbOff = UInt32.MaxValue
        let mutable lastBlendBits0 = 0u
        let mutable lastBlendBits1 = 0u
        let mutable lastBlendBits2 = 0u
        let mutable lastBlendBits3 = 0u
        let mutable blendSet = false
        let mutable stencilRefsSet = false
        let mutable lastStencilFront = 0uy
        let mutable lastStencilBack = 0uy
        let mutable boundBgMask = 0u
        let mutable boundVbMask = 0u
        let mutable lastVsViewsLen = -1
        let mutable lastVsSampsLen = -1
        let mutable lastFsViewsLen = -1
        let mutable lastFsSampsLen = -1
        let arrEqualN (a: uint32[]) (aLen: int) (b: uint32[]) (bLen: int) =
            if aLen <> bLen then false
            else
                let mutable eq = true
                let mutable i = 0
                while eq && i < bLen do
                    if a.[i] <> b.[i] then eq <- false
                    i <- i + 1
                eq
        let setStencilRefs (front: byte) (back: byte) =
            if not stencilRefsSet || front <> lastStencilFront || back <> lastStencilBack then
                stencilRefsSet <- true
                lastStencilFront <- front
                lastStencilBack <- back
                cb.SetStencilRef(uint32 front, uint32 back)
#if RBT_GPU_QA
        let mutable qaDraws = 0
        let mutable qaIndices = 0UL
#endif

        let bindResources (rp: VRenderPipeline) =
            let bindStage (shader: VShader) (shaderType: uint32) =
                if shader.UniformSpecs.Length > 0 then
                    bindUniformsFlat cb shader boundBgsArr boundBgMask
                let texSpecs = shader.TexSpecs
                let texCount = texSpecs.Length
                if texCount > 0 then
                    let vArr = if texCount <= viewHandlesScratch.Length then viewHandlesScratch else Array.zeroCreate<uint32> texCount
                    let sArr = if texCount <= sampHandlesScratch.Length then sampHandlesScratch else Array.zeroCreate<uint32> texCount
                    let mutable ti = 0
                    while ti < texCount do
                        vArr.[ti] <- 0u
                        sArr.[ti] <- 0u
                        ti <- ti + 1
                    ti <- 0
                    while ti < texCount do
                        let ts = texSpecs.[ti]
                        let isCube = ts.IsCube
                        let mutable viewIsCube = false
                        let mutable viewHasMips = false
                        let mutable cubeSamplerValid = false
                        let mutable boundSampler : VSampler = Unchecked.defaultof<VSampler>
                        let mutable m = boundBgMask
                        let mutable gi = 0
                        while m <> 0u do
                            if (m &&& 1u) <> 0u then
                                let bg = boundBgsArr.[gi]
                                match tryGetBgEntry bg ts.TexBinding with
                                | ValueSome (CombinedImageSamplerBinding(tv, _) | TextureViewBinding tv) ->
                                    let v = views.[tv.Id]
                                    let t = textures.[v.TexId]
                                    viewIsCube <- (t.Target = Pipe.TextureCube)
                                    vArr.[ts.Slot] <- ensureSamplerView t v cb
                                    viewHasMips <- v.HasMips
                                | _ -> ()
                                match tryGetBgEntry bg ts.SampBinding with
                                | ValueSome (CombinedImageSamplerBinding(_, gs) | SamplerBinding gs) ->
                                    let s = samplers.[gs.Id]
                                    if isCube then cubeSamplerValid <- CubeRules.validSampler s.Desc
                                    boundSampler <- s
                                | _ -> ()
                            m <- m >>> 1
                            gi <- gi + 1
                        if not (isNull (box boundSampler)) then
                            sArr.[ts.Slot] <-
                                if isCube || not viewHasMips then boundSampler.NoMipHandle
                                else boundSampler.Handle
                        if vArr.[ts.Slot] = 0u || ((isCube || ts.TexBinding <> ts.SampBinding) && sArr.[ts.Slot] = 0u) then
                            invalidOp "Missing VirGL texture or sampler binding"
                        if isCube <> viewIsCube then
                            invalidOp ("VirGL texture binding " + string ts.TexBinding +
                                       (if isCube then " needs a cube view" else " cannot use a cube view"))
                        if isCube && not cubeSamplerValid then
                            invalidOp ("VirGL cube sampler binding " + string ts.SampBinding + " must use nearest or linear filtering and clamp to edge")
                        ti <- ti + 1
                    if shaderType = Pipe.ShaderVertex then
                        if not (arrEqualN lastVsViewsScratch lastVsViewsLen vArr texCount) then
                            cb.SetSamplerViewsSlice(shaderType, 0u, vArr, texCount)
                            if lastVsViewsScratch.Length < texCount then lastVsViewsScratch <- Array.zeroCreate<uint32> texCount
                            for k = 0 to texCount - 1 do lastVsViewsScratch.[k] <- vArr.[k]
                            lastVsViewsLen <- texCount
                        if not (arrEqualN lastVsSampsScratch lastVsSampsLen sArr texCount) then
                            cb.BindSamplerStatesSlice(shaderType, 0u, sArr, texCount)
                            if lastVsSampsScratch.Length < texCount then lastVsSampsScratch <- Array.zeroCreate<uint32> texCount
                            for k = 0 to texCount - 1 do lastVsSampsScratch.[k] <- sArr.[k]
                            lastVsSampsLen <- texCount
                    else
                        if not (arrEqualN lastFsViewsScratch lastFsViewsLen vArr texCount) then
                            cb.SetSamplerViewsSlice(shaderType, 0u, vArr, texCount)
                            if lastFsViewsScratch.Length < texCount then lastFsViewsScratch <- Array.zeroCreate<uint32> texCount
                            for k = 0 to texCount - 1 do lastFsViewsScratch.[k] <- vArr.[k]
                            lastFsViewsLen <- texCount
                        if not (arrEqualN lastFsSampsScratch lastFsSampsLen sArr texCount) then
                            cb.BindSamplerStatesSlice(shaderType, 0u, sArr, texCount)
                            if lastFsSampsScratch.Length < texCount then lastFsSampsScratch <- Array.zeroCreate<uint32> texCount
                            for k = 0 to texCount - 1 do lastFsSampsScratch.[k] <- sArr.[k]
                            lastFsSampsLen <- texCount

            if rp.UsesStencil && not stencilRefsSet then setStencilRefs 0uy 0uy
            if ((dirty &&& (VirglDirty.Ubo ||| VirglDirty.Samplers ||| VirglDirty.Pipeline)) <> 0UL) || lastBgPipeId <> curPipeId then
                bindStage rp.Vs Pipe.ShaderVertex
                match rp.Fs with
                | Some fs -> bindStage fs Pipe.ShaderFragment
                | Option.None -> ()
                dirty <- dirty &&& ~~~(VirglDirty.Ubo ||| VirglDirty.Samplers ||| VirglDirty.Pipeline)
                lastBgPipeId <- curPipeId

            let vbCount = rp.VbSlots.Length
            if vbCount > 0 && (((dirty &&& VirglDirty.Vb) <> 0UL) || lastVbPipeId <> curPipeId) then
                let mutable vi = 0
                while vi < vbCount do
                    let slot = rp.VbSlots.[vi]
                    let stride = rp.VbStrides.[vi]
                    vbStridesScratch.[vi] <- stride
                    if slot < 16u && ((boundVbMask >>> int slot) &&& 1u) <> 0u then
                        let bufId = boundVbIds.[int slot]
                        let off = boundVbOffs.[int slot]
                        match buffers.TryFind bufId with
                        | ValueSome bo ->
                            vbOffsetsScratch.[vi] <- uint32 off
                            vbResScratch.[vi] <- bo.ResId
                        | ValueNone ->
                            vbOffsetsScratch.[vi] <- uint32 off
                            vbResScratch.[vi] <- 0u
                    else
                        vbOffsetsScratch.[vi] <- 0u
                        vbResScratch.[vi] <- 0u
                    vi <- vi + 1
                cb.SetVertexBuffersFlat(vbCount, vbStridesScratch, vbOffsetsScratch, vbResScratch)
                dirty <- dirty &&& ~~~VirglDirty.Vb
                lastVbPipeId <- curPipeId

        let mutable oi = 0
        while oi < opCount do
            let op = ops.[oi]
            match op.Kind with
            | OpSetPipeline ->
                let pid = op.L0
                if pid <> curPipeId then
                    match renderPipes.TryFind pid with
                    | ValueSome rp ->
                        curPipe <- ValueSome rp
                        curPipeId <- pid
                        dirty <- dirty ||| VirglDirty.Pipeline
                        if rp.BlendHandle <> lastBlendHandle then
                            cb.BindObject(ObjectType.Blend, rp.BlendHandle)
                            lastBlendHandle <- rp.BlendHandle
                        if rp.RasterHandle <> lastRasterHandle then
                            cb.BindObject(ObjectType.Rasterizer, rp.RasterHandle)
                            lastRasterHandle <- rp.RasterHandle
                        if not lastVpSent then
                            emitViewport ()
                            lastVpSent <- true
                        if rp.DsaHandle <> lastDsaHandle then
                            cb.BindObject(ObjectType.Dsa, rp.DsaHandle)
                            lastDsaHandle <- rp.DsaHandle
                        if rp.VeHandle <> lastVeHandle then
                            cb.BindObject(ObjectType.VertexElements, rp.VeHandle)
                            lastVeHandle <- rp.VeHandle
                        if rp.Vs.Handle <> lastVsHandle then
                            cb.BindShader(rp.Vs.Handle, Pipe.ShaderVertex)
                            lastVsHandle <- rp.Vs.Handle
                        let fsH = match rp.Fs with Some fs -> fs.Handle | Option.None -> 0u
                        if fsH <> lastFsHandle then
                            cb.BindShader(fsH, Pipe.ShaderFragment)
                            lastFsHandle <- fsH
                    | ValueNone -> ()
            | OpSetBindGroup ->
                let setIdx = op.U0
                let bgId = op.L0
                if setIdx < 8u then
                    let bit = 1u <<< int setIdx
                    match bgs.TryFind bgId with
                    | ValueSome bg ->
                        if (boundBgMask &&& bit) = 0u || not (obj.ReferenceEquals(boundBgsArr.[int setIdx], bg)) then
                            boundBgsArr.[int setIdx] <- bg
                            boundBgMask <- boundBgMask ||| bit
                            dirty <- dirty ||| VirglDirty.Ubo ||| VirglDirty.Samplers
                    | ValueNone ->
                        if (boundBgMask &&& bit) <> 0u then
                            boundBgsArr.[int setIdx] <- Unchecked.defaultof<VBindGroup>
                            boundBgMask <- boundBgMask &&& ~~~bit
                            dirty <- dirty ||| VirglDirty.Ubo ||| VirglDirty.Samplers
            | OpSetUboSlice ->
                // Direct bump-appended UBO ring slice bind (bypasses BindGroup indirection!)
                let pipeShaderType = op.U0
                let constSlot = op.U1
                let uboOff = op.U2
                let uboLen = op.U3
                match buffers.TryFind op.L0 with
                | ValueSome bo ->
                    cb.SetUniformBuffer(pipeShaderType, constSlot, uboOff, uboLen, bo.ResId)
                | ValueNone -> ()
            | OpSetVertexBuffer ->
                let slot = op.U0
                let bufId = op.L0
                let off = op.L1
                if slot < 16u then
                    let bit = 1u <<< int slot
                    let idx = int slot
                    if (boundVbMask &&& bit) = 0u || boundVbIds.[idx] <> bufId || boundVbOffs.[idx] <> off then
                        boundVbIds.[idx] <- bufId
                        boundVbOffs.[idx] <- off
                        boundVbMask <- boundVbMask ||| bit
                        dirty <- dirty ||| VirglDirty.Vb
            | OpSetIndexBuffer ->
                let bufId = op.L0
                let iSize = uint64 op.U0
                let off = op.L1
                let bo = buffers.[bufId]
                if not (bo.Usage.HasFlag BufferUsage.Index) || off > bo.Size || off % iSize <> 0UL then
                    invalidArg "off" "Invalid VirGL index buffer binding"
                indexBufValid <- true
                indexBo <- bo
                indexSize <- iSize
                indexOff <- off
                dirty <- dirty ||| VirglDirty.Ib
            | OpSetViewport ->
                let x = Gpu.RbtCompat.uint32BitsToSingle op.U0
                let y = Gpu.RbtCompat.uint32BitsToSingle op.U1
                let w = Gpu.RbtCompat.uint32BitsToSingle op.U2
                let h = Gpu.RbtCompat.uint32BitsToSingle op.U3
                let minD = Gpu.RbtCompat.uint32BitsToSingle (uint32 (op.L0 &&& 0xFFFFFFFFUL))
                let maxD = Gpu.RbtCompat.uint32BitsToSingle (uint32 (op.L0 >>> 32))
                let nextVp = struct (x, y, w, h, minD, maxD)
                if not lastVpSent || viewport <> nextVp then
                    viewport <- nextVp
                    if curPipe.IsSome then
                        emitViewport ()
                        lastVpSent <- true
            | OpSetScissor ->
                let x = op.U0
                let y = op.U1
                let w = op.U2
                let h = op.U3
                if x <> lastScX || y <> lastScY || w <> lastScW || h <> lastScH then
                    lastScX <- x; lastScY <- y; lastScW <- w; lastScH <- h
                    cb.SetScissorState(0u, x, y, x + w, y + h)
            | OpSetBlendColor ->
                if not blendSet || op.U0 <> lastBlendBits0 || op.U1 <> lastBlendBits1 || op.U2 <> lastBlendBits2 || op.U3 <> lastBlendBits3 then
                    blendSet <- true
                    lastBlendBits0 <- op.U0; lastBlendBits1 <- op.U1; lastBlendBits2 <- op.U2; lastBlendBits3 <- op.U3
                    cb.SetBlendColor(
                        Gpu.RbtCompat.uint32BitsToSingle op.U0,
                        Gpu.RbtCompat.uint32BitsToSingle op.U1,
                        Gpu.RbtCompat.uint32BitsToSingle op.U2,
                        Gpu.RbtCompat.uint32BitsToSingle op.U3)
            | OpSetStencilRef ->
                setStencilRefs (byte op.U0) (byte op.U1)
            | OpDraw ->
                match curPipe with
                | ValueSome rp ->
                    bindResources rp
                    let mode = topologyToPipe rp.Desc.Primitive.Topology
                    let count = op.U0
                    let inst = op.U1
                    let firstV = op.U2
                    let firstInst = op.U3
                    let maxIdx = if count > 0u then firstV + count - 1u else 0u
                    if not viewportEmpty then
                        cb.DrawVbo(firstV, count, mode, false, inst, 0, firstInst, firstV, maxIdx)
                | ValueNone -> ()
            | OpDrawIndexed ->
                match curPipe with
                | ValueSome rp ->
                    if not indexBufValid then invalidOp "Missing VirGL index buffer"
                    let count = op.U0
                    let inst = op.U1
                    let firstIdx = op.U2
                    let firstInst = op.U3
                    let bias = op.I0
                    if (uint64 firstIdx + uint64 count) * indexSize > indexBo.Size - indexOff then
                        invalidArg "count" "VirGL draw exceeds index buffer"
                    bindResources rp
                    let ibByteOff = uint32 (indexOff + uint64 firstIdx * indexSize)
                    let ibSz = uint32 indexSize
                    if indexBo.ResId <> lastIbResId || ibSz <> lastIbSize || ibByteOff <> lastIbOff then
                        lastIbResId <- indexBo.ResId
                        lastIbSize <- ibSz
                        lastIbOff <- ibByteOff
                        cb.SetIndexBufferDirect(indexBo.ResId, ibSz, ibByteOff)
                    let mode = topologyToPipe rp.Desc.Primitive.Topology
                    if not viewportEmpty then
                        cb.DrawVbo(0u, count, mode, true, inst, bias, firstInst, 0u, UInt32.MaxValue)
#if RBT_GPU_QA
                        if count > 0u && inst > 0u && zHandle <> 0u && qaTestsDepth rp then
                            qaDraws <- qaDraws + 1
                            qaIndices <- qaIndices + uint64 count
#endif
                | ValueNone -> ()
            | _ -> ()
            oi <- oi + 1
        // Clear references in scratch array so GC can reclaim destroyed bind groups
        for ci = 0 to 7 do boundBgsArr.[ci] <- Unchecked.defaultof<VBindGroup>
#if RBT_GPU_QA
        for ca in rpDesc.ColorAttachments do
            qaRecorded.Add(struct (views.[ca.View.Id].TexId, (ca.LoadOp = LoadOp.Clear), qaDraws, qaIndices))
#endif

    let recordComputePass (cb: VirglCommandBuffer) (ops: ComputeOp list) =
        let mutable curPipe : VComputePipeline voption = ValueNone
        let boundBgs = Dictionary<uint32, VBindGroup>()
        for op in ops do
            match op with
            | CSetPipeline pid ->
                match computePipes.TryFind pid with
                | ValueSome cp ->
                    curPipe <- ValueSome cp
                    cb.BindShader(cp.Cs.Handle, Pipe.ShaderCompute)
                | ValueNone -> ()
            | CSetBindGroup(setIdx, bgId) ->
                match bgs.TryFind bgId with
                | ValueSome bg -> boundBgs.[setIdx] <- bg
                | ValueNone -> boundBgs.Remove setIdx |> ignore // don't dispatch with the previous group
            | CDispatch(gx, gy, gz) ->
                match curPipe with
                | ValueSome cp ->
                    let (lx, ly, lz) = match cp.Cs.Tgsi.Stage with Stage.Compute s -> s | _ -> (1, 1, 1)
                    bindUniforms cb cp.Cs boundBgs
                    let ssbos = Dictionary<int, uint32 * uint32 * uint32>()
                    for kv in boundBgs do
                        let setIdx = int kv.Key
                        for ekv in kv.Value.Entries do
                            let b = int ekv.Key
                            match ekv.Value with
                            | BufferBinding(gb, off, sz) when not (cp.Cs.Tgsi.UniformMap.ContainsKey((setIdx, b))) ->
                                match buffers.TryFind gb.Id with
                                | ValueSome bo ->
                                    match cp.Cs.Tgsi.BufferMap.TryFind b with
                                    | Some slot ->
                                        let len = if sz > 0UL then uint32 sz else uint32 bo.Size
                                        ssbos.[slot] <- (uint32 off, len, bo.ResId)
                                    | Option.None -> ()
                                | ValueNone -> ()
                            | _ -> ()
                    if ssbos.Count > 0 then
                        let mutable maxSlot = 0
                        for k in ssbos.Keys do
                            if k > maxSlot then maxSlot <- k
                        let arr = Array.create (maxSlot + 1) (0u, 0u, 0u)
                        for kv in ssbos do arr.[kv.Key] <- kv.Value
                        cb.SetShaderBuffers(Pipe.ShaderCompute, 0u, arr)
                    cb.LaunchGrid(uint32 lx, uint32 ly, uint32 lz, gx, gy, gz)
                | ValueNone -> ()

    /// Snapshot the image last rendered into `texture` and return its ticket.
    /// Requires a transport with image export. Each rendered image can be
    /// exported once; rendering into the texture again makes a new one.
    member _.SetExtensions
        (image: IVirglImageTransport option, layer: IVirglLayerTransport option, geom: IVirglGeometryTransport option) : unit =
        imageExt <- image
        layerExt <- layer
        geomExt <- geom

    member _.SetSliceExtension(slice: IVirglSliceTransport option) : unit =
        sliceExt <- slice

    static member CreateDirect
        (transport: IVirglTransport,
         image: IVirglImageTransport option,
         layer: IVirglLayerTransport option,
         geom: IVirglGeometryTransport option) : VirglDevice =
        let d = new VirglDevice(transport)
        d.SetExtensions(image, layer, geom)
        d

    member _.ExportImage(texture: GpuTexture) : int =
        if disposed then raise (ObjectDisposedException "VirglDevice")
#if RBT_GPU_QA
        qaExported <- struct (0, 0UL)
#endif
        match textures.TryFind texture.Id with
        | ValueNone -> invalidArg "texture" "Unknown or destroyed VirGL texture"
        | ValueSome t ->
            if isDepthFormat t.Desc.Format || not (t.Desc.Usage.HasFlag TextureUsage.RenderAttachment) then
                invalidArg "texture" "VirGL image export requires a color render attachment"
            let imgOpt =
#if RBT
                imageExt
#else
                match imageExt with
                | Some _ -> imageExt
                | Option.None ->
                    match box transport with
                    | :? IVirglImageTransport as images -> Some images
                    | _ -> Option.None
#endif
            match imgOpt with
            | Some images ->
                waitForSubmission ()
                let ticket = images.ExportImage t.ResId
                if ticket <= 0 then invalidOp "VirGL transport returned an invalid image ticket"
#if RBT_GPU_QA
                match qaDrawn.TryGetValue texture.Id with
                | true, drawn ->
                    qaExported <- drawn
                    qaDrawn.Remove texture.Id |> ignore
                | _ -> ()
#endif
                ticket
            | Option.None -> invalidOp "VirGL transport does not support image export"

#if RBT_GPU_QA
    /// The depth-tested indexed draws, and their total index count, submitted to the
    /// texture of the last ExportImage call since its previous export or clear. Zeros
    /// if that call failed.
    member _.LastExportDraws : struct (int * uint64) = qaExported
#endif

    interface IStencilDevice with
        member _.CreateStencilRenderPipeline(desc, stencil) = createRenderPipeline desc (Some stencil)

    interface ITextureLayerWriter with
        member _.WriteTextureLayer(texture: GpuTexture, layer: uint32, data: byte[], offset: uint64, pitch: uint32,
                                   x: uint32, y: uint32, width: uint32, height: uint32) : unit =
            match textures.TryFind texture.Id with
            | ValueNone -> invalidArg "texture" "Unknown or destroyed VirGL texture"
            | ValueSome t ->
                if not (CubeRules.validWrite t.Desc layer (uint64 data.Length) offset pitch x y width height) then
                    invalidArg "data" "Invalid VirGL texture layer write"
                waitForSubmission ()
                let layOpt =
#if RBT
                    layerExt
#else
                    match layerExt with
                    | Some _ -> layerExt
                    | Option.None ->
                        match box transport with
                        | :? IVirglLayerTransport as layers -> Some layers
                        | _ -> Option.None
#endif
                match layOpt with
                | Some layers ->
                    layers.UploadLayer(t.ResId, layer, data, offset, pitch, x, y, width, height)
                | Option.None ->
                    let texel = uint32 (bytesPerTexel t.Desc.Format)
                    // UploadResource has no byte offset, and hosts may convert its
                    // stride to whole texels.
                    if offset = 0UL && pitch % texel = 0u then
                        transport.UploadResource(t.ResId, 0u, x, y, layer, width, height, 1u, pitch, data)
                    else
                        // Validation bounds the packed size by data.Length.
                        let row = int (width * texel)
                        let packed = Array.zeroCreate<byte> (row * int height)
                        for i in 0 .. int height - 1 do
                            Array.blit data (int (offset + uint64 i * uint64 pitch)) packed (i * row) row
                        transport.UploadResource(t.ResId, 0u, x, y, layer, width, height, 1u, uint32 row, packed)

    member _.Close() : unit =
        if not disposed then
            disposed <- true
            let errors = List<exn>()
            let attempt action = try action () with e -> errors.Add e
            views.Iter (fun _ v -> releaseView v)
            views.Clear()
            renderPipes.Iter (fun _ p -> releasePipeline p)
            computePipes.Iter (fun _ p -> releaseShader p.Cs)
            shaders.Iter (fun _ s -> releaseShader s)
            samplers.Iter (fun _ s ->
                pendingCmds.DestroyObject(ObjectType.SamplerState, s.Handle)
                if s.NoMipHandle <> 0u && s.NoMipHandle <> s.Handle then
                    pendingCmds.DestroyObject(ObjectType.SamplerState, s.NoMipHandle))
            renderPipes.Clear()
            computePipes.Clear()
            shaders.Clear()
            samplers.Clear()
            attempt flushPendingOnly
            attempt waitForSubmission
            textures.Iter (fun _ t -> attempt (fun () -> transport.DestroyResource t.ResId))
            textures.Clear()
            buffers.Iter (fun _ b -> attempt (fun () -> transport.DestroyResource b.ResId))
            buffers.Clear()
            if errors.Count > 0 then
#if RBT
                invalidOp "VirGL device disposal failed"
#else
                raise (AggregateException("VirGL device disposal failed", errors))
#endif

    /// Create a contiguous bump-appended UBO streaming ring on this VirglDevice.
    member this.CreateUboRing(capacityBytes: int) : VirglUboRing =
        new VirglUboRing(this :> IGpuDevice, capacityBytes, 16)

    /// Zero-alloc slice upload of [0..len) from a caller-owned staging buffer (used by VirglUboRing).
    member _.WriteBufferPrefix(buf: GpuBuffer, offset: uint64, data: byte[], len: int) : unit =
        if len > 0 then
            match buffers.TryFind buf.Id with
            | ValueSome bo ->
                if offset > bo.Size || uint64 len > bo.Size - offset || len > data.Length then
                    invalidArg "offset" "VirGL write out of bounds"
                waitForSubmission ()
                let n = uint32 len
                transport.UploadResource(bo.ResId, 0u, uint32 offset, 0u, 0u, n, 1u, 1u, n, data)
            | ValueNone -> ()

#if RBT
    interface ISliceTransferRbt with
        member _.WriteBufferSlice(buf, dstOffset, data, srcOffset, srcLength) =
            if srcLength > 0 then
                match buffers.TryFind buf.Id with
                | ValueSome bo ->
                    if dstOffset > bo.Size || uint64 srcLength > bo.Size - dstOffset || srcOffset < 0 || srcOffset + srcLength > data.Length then
                        invalidArg "dstOffset" "VirGL write slice out of bounds"
                    waitForSubmission ()
                    match sliceExt with
                    | Some sl ->
                        sl.UploadSlice(bo.ResId, uint32 dstOffset, 0u, 0u, uint32 srcLength, 1u, uint32 srcLength, data, srcOffset, srcLength)
                    | Option.None ->
                        let copy = if srcOffset = 0 && srcLength = data.Length then data else Array.sub data srcOffset srcLength
                        transport.UploadResource(bo.ResId, 0u, uint32 dstOffset, 0u, 0u, uint32 srcLength, 1u, 1u, uint32 srcLength, copy)
                | ValueNone -> ()

        member _.WriteTextureSlice(tex, data, srcOffset, srcLength, rowStride, width, height) =
            match textures.TryFind tex.Id with
            | ValueSome t when t.Target = Pipe.TextureCube ->
                invalidArg "tex" "VirGL cube textures can only be written with WriteTextureLayer"
            | ValueSome t when width > 0u && height > 0u ->
                let row = uint64 width * uint64 (bytesPerTexel t.Desc.Format)
                let pitch = if rowStride = 0u then row else uint64 rowStride
                if width > t.Desc.Width || height > t.Desc.Height || pitch < row || row > uint64 srcLength ||
                   uint64 (height - 1u) > (uint64 srcLength - row) / pitch || srcOffset < 0 || srcOffset + srcLength > data.Length then
                    invalidArg "data" "VirGL texture slice write out of bounds"
                waitForSubmission ()
                match sliceExt with
                | Some sl ->
                    sl.UploadSlice(t.ResId, 0u, 0u, 0u, width, height, uint32 pitch, data, srcOffset, srcLength)
                | Option.None ->
                    let copy = if srcOffset = 0 && srcLength = data.Length then data else Array.sub data srcOffset srcLength
                    transport.UploadResource(t.ResId, 0u, 0u, 0u, 0u, width, height, 1u, uint32 pitch, copy)
            | _ -> ()

        member _.WriteTextureLayerSlice(texture, layer, data, srcOffset, srcLength, offset, pitch, x, y, width, height) =
            match textures.TryFind texture.Id with
            | ValueNone -> invalidArg "texture" "Unknown or destroyed VirGL texture"
            | ValueSome t ->
                if not (CubeRules.validWrite t.Desc layer (uint64 srcLength) offset pitch x y width height) || srcOffset < 0 || srcOffset + srcLength > data.Length then
                    invalidArg "data" "Invalid VirGL texture layer slice write"
                waitForSubmission ()
                match layerExt with
                | Some layers ->
                    layers.UploadLayer(t.ResId, layer, data, uint64 srcOffset + offset, pitch, x, y, width, height)
                | Option.None ->
                    let texel = uint32 (bytesPerTexel t.Desc.Format)
                    let row = int (width * texel)
                    let packed = Array.zeroCreate<byte> (row * int height)
                    for i in 0 .. int height - 1 do
                        Array.blit data (srcOffset + int (offset + uint64 i * uint64 pitch)) packed (i * row) row
                    transport.UploadResource(t.ResId, 0u, x, y, layer, width, height, 1u, uint32 row, packed)
#endif

    interface IGpuDevice with
        member _.DeviceName = "VirGL (" + transport.DeviceName + ")"

        member _.CreateBuffer(desc) =
            if desc.Size > uint64 Gpu.RbtCompat.maxArrayLength then invalidArg "desc" "VirGL buffer exceeds addressable size"
            let id = allocId ()
            let resId = allocRes ()
            let size = max 16UL desc.Size
            // virglrenderer accepts exactly one buffer bind flag: it only picks the
            // GL target used to allocate the storage. GL buffers are untyped, so
            // the resource can still be bound for every usage kept in VBuffer.Usage.
            let bind =
                if desc.Usage.HasFlag BufferUsage.Vertex then Pipe.BindVertexBuffer
                elif desc.Usage.HasFlag BufferUsage.Index then Pipe.BindIndexBuffer
                elif desc.Usage.HasFlag BufferUsage.Uniform then Pipe.BindConstantBuffer
                elif desc.Usage.HasFlag BufferUsage.Storage then Pipe.BindShaderBuffer
                else Pipe.BindVertexBuffer
            transport.CreateResource(resId, {
                Target = Pipe.Buffer; Format = Pipe.FmtR8Unorm; Bind = bind
                Width = uint32 size; Height = 1u; Depth = 1u
                ArraySize = 1u; LastLevel = 0u; NrSamples = 0u; Flags = 0u
            })
            // Exactly this usage means packed geometry. Any other bit, such as Uniform on
            // transient buffers, means contents that change too often or are used otherwise.
            if desc.Usage = (BufferUsage.Vertex ||| BufferUsage.Index ||| BufferUsage.CopyDst) then
                let geomOpt =
#if RBT
                    geomExt
#else
                    match geomExt with
                    | Some _ -> geomExt
                    | Option.None ->
                        match box transport with
                        | :? IVirglGeometryTransport as geometry -> Some geometry
                        | _ -> Option.None
#endif
                match geomOpt with
                | Some geometry -> geometry.MarkGeometry resId
                | Option.None -> ()
            buffers.[id] <- { ResId = resId; Size = desc.Size; Usage = desc.Usage }
            { Id = id }

        member _.DestroyBuffer(buf) =
            match buffers.TryFind buf.Id with
            | ValueSome bo ->
                waitForSubmission ()
                transport.DestroyResource bo.ResId
                buffers.Remove buf.Id |> ignore
            | ValueNone -> ()

        member _.WriteBuffer(buf, offset, data) =
            match buffers.TryFind buf.Id with
            | ValueSome bo when data.Length > 0 ->
                if offset > bo.Size || uint64 data.Length > bo.Size - offset then invalidArg "offset" "VirGL write out of bounds"
                waitForSubmission ()
                let n = uint32 data.Length
                transport.UploadResource(bo.ResId, 0u, uint32 offset, 0u, 0u, n, 1u, 1u, n, data)
            | _ -> ()

        member _.ReadBuffer(buf, offset, dst) =
            match buffers.TryFind buf.Id with
            | ValueSome bo when dst.Length > 0 ->
                if offset > bo.Size || uint64 dst.Length > bo.Size - offset then invalidArg "offset" "VirGL read out of bounds"
                waitForSubmission ()
                let n = uint32 dst.Length
                transport.DownloadResource(bo.ResId, 0u, uint32 offset, 0u, 0u, n, 1u, 1u, n, dst)
            | _ -> ()
#if !RBT
        member _.ReadBufferSpan(buf, offset, dst) =
            match buffers.TryFind buf.Id with
            | ValueSome bo when dst.Length > 0 ->
                if offset > bo.Size || uint64 dst.Length > bo.Size - offset then invalidArg "offset" "VirGL read out of bounds"
                waitForSubmission ()
                let n = dst.Length
                if readScratch.Length <> n then
                    readScratch <- System.GC.AllocateUninitializedArray<byte> n
                transport.DownloadResource(bo.ResId, 0u, uint32 offset, 0u, 0u, uint32 n, 1u, 1u, uint32 n, readScratch)
                System.ReadOnlySpan<byte>(readScratch, 0, n).CopyTo(dst)
            | _ -> ()
#endif

        member _.CreateTexture(desc) =
            if desc.Dimension = TextureDimension.Cube && not (CubeRules.validTexture desc) then
                invalidArg "desc" "Unsupported VirGL cube texture"
            // Allocated before the resource, so that a failure here leaves nothing behind.
            let zeros = if desc.Dimension = TextureDimension.Cube then cubeZeros desc.Width else Array.empty
            let id = allocId ()
            let resId = allocRes ()
            let vFmt = textureFormatToVirgl desc.Format
            let target =
                match desc.Dimension with
                | TextureDimension.D1 -> if desc.DepthOrArrayLayers > 1u then Pipe.Texture1DArray else Pipe.Texture1D
                | TextureDimension.D2 -> if desc.DepthOrArrayLayers > 1u then Pipe.Texture2DArray else Pipe.Texture2D
                | TextureDimension.D3 -> Pipe.Texture3D
                | TextureDimension.Cube -> Pipe.TextureCube
            let mutable bind = 0u
            if desc.Usage.HasFlag TextureUsage.RenderAttachment then
                bind <- bind ||| (if isDepthFormat desc.Format then Pipe.BindDepthStencil else Pipe.BindRenderTarget)
            if desc.Usage.HasFlag TextureUsage.TextureBinding then
                bind <- bind ||| Pipe.BindSamplerView
            if bind = 0u then bind <- Pipe.BindSamplerView
            let w = max 1u desc.Width
            let h = max 1u desc.Height
            let d = max 1u desc.DepthOrArrayLayers
            transport.CreateResource(resId, {
                Target = target; Format = vFmt; Bind = bind
                Width = w; Height = h; Depth = (if target = Pipe.Texture3D then d else 1u)
                ArraySize = (if target = Pipe.Texture3D then 1u else d)
                LastLevel = (if desc.MipLevelCount > 0u then desc.MipLevelCount - 1u else 0u)
                NrSamples = 0u; Flags = 0u
            })
            textures.[id] <- { ResId = resId; Desc = desc; VirglFormat = vFmt; Target = target }
            if zeros.Length > 0 then
                try clearCube resId desc.Width zeros
                with error ->
                    // The caller gets no handle. If the release fails too, the entry
                    // stays in `textures`, so that Dispose tries again.
                    let releaseError =
                        try
                            transport.DestroyResource resId
                            textures.Remove id |> ignore
                            ValueNone
                        with e -> ValueSome e
                    match releaseError with
                    | ValueNone -> reraise ()
                    | ValueSome e ->
#if RBT
                        ignore (error, e)
                        invalidOp "VirGL cube initialization and its cleanup failed"
#else
                        raise (AggregateException("VirGL cube initialization and its cleanup failed", [| error; e |]))
#endif
            { Id = id }

        member _.DestroyTexture(tex) =
            match textures.TryFind tex.Id with
            | ValueSome t ->
                let toRemove = ResizeArray<uint64>()
                views.Iter (fun k v ->
                    if v.TexId = tex.Id then
                        releaseView v
                        toRemove.Add k)
                for k in toRemove do views.Remove k |> ignore
                flushPendingOnly ()
                waitForSubmission ()
                transport.DestroyResource t.ResId
                textures.Remove tex.Id |> ignore
#if RBT_GPU_QA
                qaDrawn.Remove tex.Id |> ignore
#endif
            | ValueNone -> ()

        member _.WriteTexture(tex, data, rowStride, width, height) =
            match textures.TryFind tex.Id with
            | ValueSome t when t.Target = Pipe.TextureCube ->
                invalidArg "tex" "VirGL cube textures can only be written with WriteTextureLayer"
            | ValueSome t when width > 0u && height > 0u ->
                let row = uint64 width * uint64 (bytesPerTexel t.Desc.Format)
                let pitch = if rowStride = 0u then row else uint64 rowStride
                if width > t.Desc.Width || height > t.Desc.Height || pitch < row || row > uint64 data.Length ||
                   uint64 (height - 1u) > (uint64 data.Length - row) / pitch then
                    invalidArg "data" "VirGL texture write out of bounds"
                waitForSubmission ()
                transport.UploadResource(t.ResId, 0u, 0u, 0u, 0u, width, height, 1u, uint32 pitch, data)
#if RBT_GPU_QA
                qaDrawn.Remove tex.Id |> ignore
#endif
            | _ -> ()

        member _.CreateTextureView(tex, desc) =
            let id = allocId ()
            let t = textures.[tex.Id]
            if t.Target = Pipe.TextureCube && not (CubeRules.validView t.Desc desc) then
                invalidArg "desc" "VirGL cube views must cover the whole cube in its own format"
            let levels = max 1u t.Desc.MipLevelCount
            let mipCount = max 1u desc.MipLevelCount
            if desc.BaseMipLevel >= levels || desc.BaseMipLevel >= 32u || mipCount > levels - desc.BaseMipLevel then
                invalidArg "desc" "Texture view mip range exceeds resource"
            let layers =
                if t.Target = Pipe.Texture3D then max 1u (t.Desc.DepthOrArrayLayers >>> int desc.BaseMipLevel)
                else max 1u t.Desc.DepthOrArrayLayers
            let layerCount = max 1u desc.ArrayLayerCount
            if desc.BaseArrayLayer >= layers || layerCount > layers - desc.BaseArrayLayer then
                invalidArg "desc" "Texture view layer range exceeds resource"
            views.[id] <- {
                TexId = tex.Id; Format = defaultArg desc.Format t.Desc.Format
                BaseMip = desc.BaseMipLevel; LastMip = desc.BaseMipLevel + mipCount - 1u
                BaseLayer = desc.BaseArrayLayer; LastLayer = desc.BaseArrayLayer + layerCount - 1u
                SurfaceHandle = 0u; SamplerViewHandle = 0u; HasMips = false
            }
            { Id = id }

        member _.DestroyTextureView(view) =
            match views.TryFind view.Id with
            | ValueSome v ->
                releaseView v
                views.Remove view.Id |> ignore
            | ValueNone -> ()

        member _.CreateSampler(desc) =
            let id = allocId ()
            let noMipH = allocObj ()
            // Single-mip / cubemap / D3DTEXF_NONE (MaxAnisotropy = 0.0f) sampler: maxLod = 0.0f.
            pendingCmds.CreateSamplerState(
                noMipH,
                addressModeToPipe desc.AddressModeU,
                addressModeToPipe desc.AddressModeV,
                addressModeToPipe desc.AddressModeW,
                filterModeToPipe desc.MinFilter,
                filterModeToPipe desc.MagFilter,
                Pipe.MipFilterNone,
                1u,
                desc.Compare,
                maxLod = 0.0f)
            let h =
                if desc.MaxAnisotropy = 0.0f then noMipH
                else
                    let mh = allocObj ()
                    let mipFilter =
                        match desc.MipmapFilter with
                        | FilterMode.Nearest -> Pipe.MipFilterNearest
                        | FilterMode.Linear -> Pipe.MipFilterLinear
                    pendingCmds.CreateSamplerState(
                        mh,
                        addressModeToPipe desc.AddressModeU,
                        addressModeToPipe desc.AddressModeV,
                        addressModeToPipe desc.AddressModeW,
                        filterModeToPipe desc.MinFilter,
                        filterModeToPipe desc.MagFilter,
                        mipFilter,
                        uint32 (max 1.0f desc.MaxAnisotropy),
                        desc.Compare,
                        maxLod = 1000.0f)
                    mh
            samplers.[id] <- { Handle = h; NoMipHandle = noMipH; Desc = desc }
            { Id = id }

        member _.DestroySampler(smp) =
            match samplers.TryFind smp.Id with
            | ValueSome s ->
                samplers.Remove smp.Id |> ignore
                pendingCmds.DestroyObject(ObjectType.SamplerState, s.Handle)
                if s.NoMipHandle <> 0u && s.NoMipHandle <> s.Handle then
                    pendingCmds.DestroyObject(ObjectType.SamplerState, s.NoMipHandle)
            | ValueNone -> ()

        member _.CreateShaderModule(desc) =
            let kRes =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bs -> Gpu.IrBinary.decode bs
            match kRes with
            | Error e -> Error e
            | Ok k ->
            match emitTgsiForDevice k with
            | Error e -> Error e
            | Ok (struct (tgsi, uniformBytes, dynamicUniforms)) ->
                let id = allocId ()
                let h = allocObj ()
                pendingCmds.CreateShader(h, tgsi.PipeShaderType, tgsi.Text, uint32 tgsi.SharedBytes)
                let cubeSet = TextureOps.cubeBindings k
                let uSpecs = ResizeArray<UniformSlotSpec>(tgsi.UniformMap.Count)
                for KeyValue((setIdx, binding), slot) in tgsi.UniformMap do
                    uSpecs.Add {
                        SetIdx = uint32 setIdx
                        Binding = uint32 binding
                        Slot = uint32 slot
                        RequiredBytes = uint64 uniformBytes.[slot]
                        IsDynamic = ((dynamicUniforms >>> slot) &&& 1UL) <> 0UL
                    }
                let tSpecs = ResizeArray<TexSlotSpec>(tgsi.TextureMap.Count)
                for KeyValue((texBinding, sampBinding), slot) in tgsi.TextureMap do
                    tSpecs.Add {
                        TexBinding = uint32 texBinding
                        SampBinding = uint32 sampBinding
                        Slot = slot
                        IsCube = not cubeSet.IsEmpty && cubeSet.Contains texBinding
                    }
                shaders.[id] <- {
                    Tgsi = tgsi; UniformBytes = uniformBytes; DynamicUniforms = dynamicUniforms
                    CubeTextures = cubeSet
                    UniformSpecs = uSpecs.ToArray()
                    TexSpecs = tSpecs.ToArray()
                    Handle = h; References = 1
                }
                Ok { Id = id }

        member _.DestroyShaderModule(sm) =
            match shaders.TryFind sm.Id with
            | ValueSome s ->
                shaders.Remove sm.Id |> ignore
                releaseShader s
            | ValueNone -> ()

        member _.CreateBindGroupLayout(desc) =
            let id = allocId ()
            bgls.[id] <- { Entries = desc.Entries }
            { Id = id }

        member _.DestroyBindGroupLayout(bgl) =
            bgls.Remove bgl.Id |> ignore

        member _.CreateBindGroup(desc) =
            let id = allocId ()
            let layout = match bgls.TryFind desc.Layout.Id with ValueSome l -> l.Entries | ValueNone -> [||]
            let entries = desc.Entries |> Array.map (fun e -> e.Binding, e.Resource) |> Map.ofArray
            let fastSlots = Array.zeroCreate<BindGroupResource> MaxFastBgBindings
            let mutable fastMask = 0u
            for i = 0 to desc.Entries.Length - 1 do
                let e = desc.Entries.[i]
                if e.Binding < uint32 MaxFastBgBindings then
                    fastSlots.[int e.Binding] <- e.Resource
                    fastMask <- fastMask ||| (1u <<< int e.Binding)
            bgs.[id] <- { Layout = layout; Entries = entries; FastMask = fastMask; FastSlots = fastSlots }
            { Id = id }

        member _.DestroyBindGroup(bg) =
            bgs.Remove bg.Id |> ignore

        member _.CreateRenderPipeline(desc) = createRenderPipeline desc Option.None
#if RBT
        member _.CreateStencilRenderPipeline(desc, stencil) = createRenderPipeline desc (Some stencil)
        member this.WriteTextureLayer(texture, layer, data, offset, pitch, x, y, width, height) =
            (this :> ITextureLayerWriter).WriteTextureLayer(texture, layer, data, offset, pitch, x, y, width, height)
#endif

        member _.DestroyRenderPipeline(rp) =
            match renderPipes.TryFind rp.Id with
            | ValueSome p ->
                renderPipes.Remove rp.Id |> ignore
                releasePipeline p
            | ValueNone -> ()

        member _.CreateComputePipeline(desc) =
            match shaders.TryFind desc.Shader.Id with
            | ValueNone -> Error "missing compute shader module"
            | ValueSome cs when cs.Tgsi.PipeShaderType <> Pipe.ShaderCompute -> Error "expected a compute shader module"
            | ValueSome cs ->
                retainShader cs
                let id = allocId ()
                computePipes.[id] <- { Desc = desc; Cs = cs }
                Ok { Id = id }

        member _.DestroyComputePipeline(cp) =
            match computePipes.TryFind cp.Id with
            | ValueSome pipeline ->
                computePipes.Remove cp.Id |> ignore
                releaseShader pipeline.Cs
            | ValueNone -> ()

        member _.CreateCommandEncoder() =
            let borrowBuf () =
                if not passOpsInUse then
                    passOpsInUse <- true
                    reusablePassOps
                else Array.zeroCreate<PassOpStruct> 64
            let returnBuf (grown: PassOpStruct[]) =
                if passOpsInUse then reusablePassOps <- grown
            VirglCommandEncoder(
                rejectCubeAttachments,
                requireStencilBacking,
                rejectCubeCopy,
                borrowBuf,
                returnBuf,
                (fun ops ->
                    let id = allocId ()
                    cmdBufs.[id] <- List.ofSeq ops
                    { Id = id })) :> IGpuCommandEncoder

        member _.Submit(cbs) =
            let cb = reusableCb
            cb.ClearBuffer()
#if RBT_GPU_QA
            qaRecorded.Clear() // Left over if an earlier submission failed.
#endif
            let finishForTransfer () =
                if cb.Count > 0 then
                    // Clear first: after a transport failure nothing may be queued again.
                    let words = cb.ToArray()
                    cb.ClearBuffer()
                    lastFence <- transport.Submit3d words
#if RBT_GPU_QA
                    qaCommit ()
#endif
                waitForSubmission ()

            // Only texel bytes participate in a copy. Padding belongs to the
            // buffer and must survive a texture readback unchanged.
            let copyRows upload (bo: VBuffer) offset stride (tex: VTexture) x y w h =
                if w <> 0u && h <> 0u then
                    let row = uint64 w * uint64 (bytesPerTexel tex.Desc.Format)
                    let pitch = if stride = 0u then row else uint64 stride
                    if row > uint64 Int32.MaxValue || pitch < row || offset > bo.Size || row > bo.Size - offset ||
                       uint64 (h - 1u) > (bo.Size - offset - row) / pitch ||
                       x > tex.Desc.Width || w > tex.Desc.Width - x || y > tex.Desc.Height || h > tex.Desc.Height - y then
                        invalidArg "cbs" "Texture copy out of bounds"
                    finishForTransfer ()
                    let rows = if pitch = row then h else 1u
                    let count = uint32 (row * uint64 rows)
                    let tmp = Array.zeroCreate<byte> (int count)
                    let mutable i = 0u
                    while i < h do
                        let off = uint32 (offset + uint64 i * pitch)
                        if upload then
                            transport.DownloadResource(bo.ResId, 0u, off, 0u, 0u, count, 1u, 1u, count, tmp)
                            transport.UploadResource(tex.ResId, 0u, x, y + i, 0u, w, rows, 1u, uint32 row, tmp)
                        else
                            transport.DownloadResource(tex.ResId, 0u, x, y + i, 0u, w, rows, 1u, uint32 row, tmp)
                            transport.UploadResource(bo.ResId, 0u, off, 0u, 0u, count, 1u, 1u, count, tmp)
                        i <- i + rows
            if pendingCmds.Count > 0 then
                cb.EmitRange(pendingCmds.ToArray())
                pendingCmds.ClearBuffer()

            /// Queue the object creations and destructions in `cb` again. Their handles
            /// are already recorded as created or released, so they must not be lost.
            let requeueObjects () =
                let words = cb.ToArray()
                let mutable start = 0
                while start < words.Length do
                    let cmd = int (words.[start] &&& 0xFFu)
                    let next = start + 1 + int (words.[start] >>> 16)
                    if cmd = ContextCmd.CreateObject || cmd = ContextCmd.DestroyObject then
                        pendingCmds.EmitRange words.[start .. next - 1]
                    start <- next

            let record (c: GpuCommandBuffer) =
                match cmdBufs.TryGetValue c.Id with
                | false, _ -> ()
                | true, ops ->
                    cmdBufs.Remove c.Id |> ignore
                    for op in ops do
                        match op with
                        | CmdRenderPass(desc, pops, popCount) -> recordRenderPass cb desc pops popCount
                        | CmdComputePass(cops) -> recordComputePass cb cops
                        | CmdCopyBufToBuf(srcId, sOff, dstId, dOff, size) ->
                            match buffers.TryFind srcId, buffers.TryFind dstId with
                            | ValueSome s, ValueSome d ->
                                if sOff > s.Size || size > s.Size - sOff || dOff > d.Size || size > d.Size - dOff ||
                                   (srcId = dstId && sOff < dOff + size && dOff < sOff + size) then
                                    invalidArg "cbs" "Invalid VirGL buffer copy region"
                                if size > 0UL then
                                    cb.ResourceCopyRegion(d.ResId, 0u, uint32 dOff, 0u, 0u, s.ResId, 0u, uint32 sOff, 0u, 0u, uint32 size, 1u, 1u)
                            | _ -> ()
                        | CmdCopyBufToTex(srcId, sOff, stride, dstId, x, y, w, h) ->
                            match buffers.TryFind srcId, textures.TryFind dstId with
                            | ValueSome s, ValueSome d ->
                                copyRows true s sOff stride d x y w h
#if RBT_GPU_QA
                                qaRecorded.Add(struct (dstId, true, 0, 0UL))
#endif
                            | _ -> ()
                        | CmdCopyTexToBuf(srcId, x, y, w, h, dstId, dOff, stride) ->
                            match textures.TryFind srcId, buffers.TryFind dstId with
                            | ValueSome s, ValueSome d ->
                                copyRows false d dOff stride s x y w h
                            | _ -> ()
                        | CmdCopyTexToTex(srcId, dstId, w, h) ->
                            match textures.TryFind srcId, textures.TryFind dstId with
                            | ValueSome s, ValueSome d ->
                                cb.Blit(0xFu, Pipe.FilterNearest, false, 0u, 0u, w, h,
                                        d.ResId, 0u, d.VirglFormat, 0u, 0u, 0u, w, h, 1u,
                                        s.ResId, 0u, s.VirglFormat, 0u, 0u, 0u, w, h, 1u)
#if RBT_GPU_QA
                                qaRecorded.Add(struct (dstId, true, 0, 0UL))
#endif
                            | _ -> ()

            try
                for c in cbs do record c
            with _ ->
                passOpsInUse <- false
                requeueObjects ()
                reraise ()
            passOpsInUse <- false

            if cb.Count > 0 then
                lastFence <- transport.Submit3d (cb.ToArray())
#if RBT_GPU_QA
            qaCommit ()
#endif
            { Id = lastFence }

        member _.WaitFence(fence, timeoutNs) =
            if fence.Id = 0UL then true
            else transport.WaitFence(fence.Id, timeoutNs)

        member _.WaitIdle() =
            flushPendingOnly ()
            waitForSubmission ()

        member this.Dispose() = this.Close()

// --- Kernels shared by the sample scene and the stencil probe ---------------

/// Position (input 0) and color (input 1), both vec4, passed through unchanged.
let private passThroughVertex () : Kernel =
    let vb = Builder()
    let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 4), 0))
    let col = vb.Fresh() in vb.Emit(Instr.LoadInput(col, Vec(F32, 4), 1))
    vb.Emit(Instr.StoreBuiltin(Builtin.Position, pos))
    vb.Emit(Instr.StoreOutput(0, col))
    vb.Emit(Instr.Return)
    {
        Name = "sample_vs"; Stage = Stage.Vertex
        Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "pos" }; { Index = 1; Ty = Vec(F32, 4); Name = "col" } ]
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
        Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
    }

/// The interpolated color, unchanged.
let private passThroughFragment () : Kernel =
    let fb = Builder()
    let vCol = fb.Fresh() in fb.Emit(Instr.LoadInput(vCol, Vec(F32, 4), 0))
    fb.Emit(Instr.StoreOutput(0, vCol))
    fb.Emit(Instr.Return)
    {
        Name = "sample_fs"; Stage = Stage.Fragment
        Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outCol" } ]
        Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
    }

// --- Pure exported sample scene builder (for rbt-os QEMU virglrenderer) -----

module VirglDevice =

    /// Build a complete, self-contained VirGL3D SUBMIT_3D word stream compiled
    /// from real Gpu.Ir vertex + fragment shaders via Gpu.Virgl.emitTgsi.
    /// Draws a colored triangle over a cleared background into `colorResId`
    /// using `vboResId` for inline vertex upload.
    let buildSampleSceneWordsFor (colorResId: uint32) (vboResId: uint32) (width: uint32) (height: uint32) : uint32[] =
        let vsTgsi = match emitTgsi (passThroughVertex ()) with Ok s -> s | Error e -> failwith ("sample VS TGSI: " + e)
        let fsTgsi = match emitTgsi (passThroughFragment ()) with Ok s -> s | Error e -> failwith ("sample FS TGSI: " + e)

        let cb = VirglCommandBuffer()
        cb.CreateSurface(1u, colorResId, Pipe.FmtB8G8R8A8Unorm, 0u, 0u, 0u)
        cb.SetFramebufferState(0u, [| 1u |])
        cb.CreateBlend(2u, ColorWriteMask.All, Option.None)
        cb.BindObject(ObjectType.Blend, 2u)
        cb.CreateDsa(3u, false, false, CompareFunction.Always)
        cb.BindObject(ObjectType.Dsa, 3u)
        cb.CreateRasterizer(4u, true, CullMode.None, true, true)
        cb.BindObject(ObjectType.Rasterizer, 4u)
        let hw = float32 width * 0.5f
        let hh = float32 height * 0.5f
        cb.SetViewportState(0u, hw, hh, 1.0f, hw, hh, 0.0f)
        cb.Clear(Pipe.ClearColor0, 0.1f, 0.15f, 0.25f, 1.0f, 1.0, 0u)

        // 3 vertices: pos (vec4) + color (vec4) = 32 bytes/vertex, 96 bytes total
        let verts = [|
             0.0f; -0.7f; 0.0f; 1.0f;   1.0f; 0.0f; 0.0f; 1.0f;
            -0.7f;  0.7f; 0.0f; 1.0f;   0.0f; 1.0f; 0.0f; 1.0f;
             0.7f;  0.7f; 0.0f; 1.0f;   0.0f; 0.0f; 1.0f; 1.0f
        |]
        let vBytes = Array.zeroCreate<byte> (verts.Length * 4)
        Gpu.RbtCompat.copySinglesToBytes verts vBytes 0
        cb.ResourceInlineWrite(vboResId, 0u, 0u, uint32 vBytes.Length, 0u, 0u, 0u, 0u, uint32 vBytes.Length, 1u, 1u, vBytes)
        cb.CreateVertexElements(5u, [|
            (0u, 0u, 0u, Pipe.FmtR32G32B32A32Float)
            (16u, 0u, 0u, Pipe.FmtR32G32B32A32Float)
        |])
        cb.BindObject(ObjectType.VertexElements, 5u)
        cb.SetVertexBuffers [| (32u, 0u, vboResId) |]

        cb.CreateShader(6u, Pipe.ShaderVertex, vsTgsi, 0u)
        cb.BindShader(6u, Pipe.ShaderVertex)
        cb.CreateShader(7u, Pipe.ShaderFragment, fsTgsi, 0u)
        cb.BindShader(7u, Pipe.ShaderFragment)
        cb.SetScissorState(0u, 0u, 0u, width, height)
        cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, false, 1u, 0, 0u, 0u, 2u)
        cb.ToArray()

    /// Default sample scene matching rbt-renderer/rbt-os resource convention:
    /// resource 3 = 160x120 B8G8R8A8_UNORM render target, resource 4 = vertex buffer.
    let buildSampleSceneWords () : uint32[] =
        buildSampleSceneWordsFor 3u 4u 160u 120u

// --- Stencil verification ---------------------------------------------------

/// Proves on the real host that stencil works: masked writes, persistence between
/// submissions, and testing. Nothing runs unless `verify` is called.
module StencilProbe =

    let private timeoutNs = 5_000_000_000UL

    let private unwrap = function Ok value -> value | Error message -> invalidOp ("VirGL stencil probe: " + message)

#if RBT
    let private run (device: IGpuDevice) (releases: Stack<unit -> unit>) : bool =
#else
    let private run (device: IGpuDevice) (stencilDevice: IStencilDevice) (releases: Stack<unit -> unit>) : bool =
#endif
        let own destroy handle =
            releases.Push(fun () -> destroy handle)
            handle

        let attachment format usage =
            let desc : TextureDescriptor = {
                Width = 2u; Height = 1u; DepthOrArrayLayers = 1u; MipLevelCount = 1u; Dimension = TextureDimension.D2
                Format = format; Usage = TextureUsage.RenderAttachment ||| usage; Label = "stencil-probe"
            }
            let viewDesc : TextureViewDescriptor = {
                Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u
            }
            let texture = device.CreateTexture desc |> own device.DestroyTexture
            let view = device.CreateTextureView(texture, viewDesc) |> own device.DestroyTextureView
            texture, view

        let buffer (usage: BufferUsage) (contents: byte[]) =
            let desc : BufferDescriptor = {
                Size = uint64 contents.Length; Usage = usage ||| BufferUsage.CopyDst; Label = "stencil-probe"
            }
            let handle = device.CreateBuffer desc |> own device.DestroyBuffer
            device.WriteBuffer(handle, 0UL, contents)
            handle

        let shader kernel =
            let desc : ShaderModuleDescriptor = { Source = IrKernel kernel; Label = "stencil-probe" }
            device.CreateShaderModule desc |> unwrap |> own device.DestroyShaderModule

        let color, colorView = attachment TextureFormat.RGBA8Unorm TextureUsage.CopySrc
        let _, depthView = attachment TextureFormat.Depth24PlusStencil8 TextureUsage.None
        // The poison differs from every expected byte.
        let readback = buffer BufferUsage.None (Array.create 8 0xA5uy)
        let vertices =
            // One white triangle covering the whole target: position, then color.
            let floats = [|
                -1.0f; -1.0f; 0.5f; 1.0f;   1.0f; 1.0f; 1.0f; 1.0f;
                 3.0f; -1.0f; 0.5f; 1.0f;   1.0f; 1.0f; 1.0f; 1.0f;
                -1.0f;  3.0f; 0.5f; 1.0f;   1.0f; 1.0f; 1.0f; 1.0f
            |]
            let bytes = Array.zeroCreate<byte> (floats.Length * 4)
            Gpu.RbtCompat.copySinglesToBytes floats bytes 0
            buffer BufferUsage.Vertex bytes
        let vs = shader (passThroughVertex ())
        let fs = shader (passThroughFragment ())

        let pipeline (writeMask: ColorWriteMask) (face: StencilFaceState) =
            let target : ColorTargetState = {
                Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = writeMask
            }
            let depth : DepthStencilState = {
                Format = TextureFormat.Depth24PlusStencil8; DepthWriteEnabled = false; DepthCompare = CompareFunction.Always
            }
            let layout : VertexBufferLayout = {
                ArrayStride = 32UL; StepMode = VertexStepMode.Vertex
                Attributes = [|
                    { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u }
                    { Format = VertexFormat.Float32x4; Offset = 16UL; ShaderLocation = 1u }
                |]
            }
            let primitive : PrimitiveState = {
                Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None
            }
            let desc : RenderPipelineDescriptor = {
                BindGroupLayouts = [||]
                VertexShader = vs; VertexEntryPoint = "main"; VertexBuffers = [| layout |]
                FragmentShader = Some fs; FragmentEntryPoint = "main"; Targets = [| target |]
                Primitive = primitive; DepthStencil = Some depth; Label = "stencil-probe"
            }
            let stencil : StencilState = { Front = face; Back = face }
#if RBT
            device.CreateStencilRenderPipeline(desc, stencil) |> unwrap |> own device.DestroyRenderPipeline
#else
            stencilDevice.CreateStencilRenderPipeline(desc, stencil) |> unwrap |> own device.DestroyRenderPipeline
#endif

        let replaceLowBits =
            pipeline ColorWriteMask.None {
                Compare = CompareFunction.Always
                FailOp = StencilOperation.Keep; DepthFailOp = StencilOperation.Keep; PassOp = StencilOperation.Replace
                ReadMask = 0xFFuy; WriteMask = 0x0Fuy
            }
        let drawWhereEqual =
            pipeline ColorWriteMask.All {
                Compare = CompareFunction.Equal
                FailOp = StencilOperation.Keep; DepthFailOp = StencilOperation.Keep; PassOp = StencilOperation.Keep
                ReadMask = 0xFFuy; WriteMask = 0xFFuy
            }

        let submit (encoder: IGpuCommandEncoder) =
            let fence = device.Submit [| encoder.Finish() |]
            if not (device.WaitFence(fence, timeoutNs)) then
                raise (TimeoutException "VirGL stencil probe submission timed out")

        /// Clear color to opaque black, then draw the triangle to the leftmost `width` pixels.
        let draw (depthStencilLoad: LoadOp) (renderPipeline: GpuRenderPipeline) (reference: byte) (width: uint32) =
            let colorAttachment : RenderPassColorAttachment = {
                View = colorView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                ClearValue = { R = 0.0f; G = 0.0f; B = 0.0f; A = 1.0f }
            }
            let depthAttachment : RenderPassDepthStencilAttachment = {
                View = depthView
                DepthLoadOp = depthStencilLoad; DepthStoreOp = StoreOp.Store; DepthClearValue = 1.0f
                StencilLoadOp = depthStencilLoad; StencilStoreOp = StoreOp.Store; StencilClearValue = 0xA9u
            }
            let desc : RenderPassDescriptor = {
                ColorAttachments = [| colorAttachment |]; DepthStencilAttachment = Some depthAttachment
                Label = "stencil-probe"
            }
            let encoder = device.CreateCommandEncoder()
            let pass = encoder.BeginRenderPass desc
            pass.SetPipeline renderPipeline
#if RBT
            pass.SetStencilReferences(reference, reference)
#else
            (pass :?> IStencilRenderPass).SetStencilReferences(reference, reference)
#endif
            pass.SetVertexBuffer(0u, vertices, 0UL)
            pass.SetScissorRect(0u, 0u, width, 1u)
            pass.Draw(3u, 1u, 0u, 0u)
            pass.End()
            submit encoder

        // Left stencil: (0xA9 &&& 0xF0) ||| (0xF3 &&& 0x0F) = 0xA3. Right stays 0xA9.
        draw LoadOp.Clear replaceLowBits 0xF3uy 1u
        draw LoadOp.Load drawWhereEqual 0xA3uy 2u

        // Submit waits without a timeout before it copies a texture, so copy only after
        // the bounded wait for the draw above. This sends no further command stream.
        let encoder = device.CreateCommandEncoder()
        encoder.CopyTextureToBuffer(color, 0u, 0u, 2u, 1u, readback, 0UL, 8u)
        submit encoder
        let pixels = Array.create 8 0xA5uy
        device.ReadBuffer(readback, 0UL, pixels)
        pixels = [| 255uy; 255uy; 255uy; 255uy; 0uy; 0uy; 0uy; 255uy |]

    /// True only if a VirglDevice rendered exactly the expected pixels; false for any
    /// other device or other pixels. Throws an AggregateException with every error from
    /// the probe and its cleanup. After false or an exception, dispose of the device.
    let verify (device: IGpuDevice) : bool =
#if RBT
        let releases = Stack<unit -> unit>()
        let mutable hadError = false
        let attempt action = try action () with _ -> hadError <- true
        let passed =
            try run device releases
            with _ ->
                hadError <- true
                false
        while releases.Count > 0 do attempt (releases.Pop())
        attempt (fun () -> device.WaitIdle())
        passed && not hadError
#else
        match device with
        | :? VirglDevice as virgl ->
            let releases = Stack<unit -> unit>()
            let errors = List<exn>()
            let attempt action = try action () with e -> errors.Add e
            let passed =
                try run device (virgl :> IStencilDevice) releases
                with e ->
                    errors.Add e
                    false
            while releases.Count > 0 do attempt (releases.Pop())
            // Pipelines and shaders are destroyed by commands that may still be queued.
            attempt (fun () -> device.WaitIdle())
            if errors.Count > 0 then raise (AggregateException("VirGL stencil probe failed", errors))
            passed
        | _ -> false
#endif
