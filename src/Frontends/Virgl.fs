module Rbt.Gpu.Frontends.Virgl

// A VirGL3D guest context rendered through IGpuDevice.
//
// Streams are fully decoded and validated by VirglState before any of them executes.
// Resources are initialized when created, so nothing can read stale memory: to zero, except
// that the alpha of X formats is one. Color textures are RGBA8 on the device whatever the
// guest's format, and only TransferWrite and readback convert.
// Depth-stencil textures are only ever attachments. Not every device has passes without a
// color target, so they are cleared by the first pass that uses them instead.
// Every submission is waited for, so host writes and destruction never race with it.
// Samplers, bind groups, the uniform buffer and the fan index buffer last for one submission,
// so none outlives what it refers to.

open System
open System.Collections.Generic
open Gpu.RbtCompat
open Rbt.Gpu.Device
open Rbt.Gpu.Frontends.VirglState

// --- limits -----------------------------------------------------------------

let private MaxResources = 4096
/// Also the largest upload and readback of a Render client, so it bounds transfers too.
let private MaxResourceBytes = 67108864UL
let private MaxTotalBytes = 536870912UL
// Conservative portable limits. Exceeding what a native backend supports fails inside the
// Render provider, which closes it for every client, so reject before creating anything.
let private MaxTextureExtent = 4096u
let private MaxBufferBytes = 4194304UL
let private ZeroChunk = 1048576UL
let private MaxDepthStencilBytes = 8388608UL
/// Largest single read when finding the range of a draw's indices. A multiple of every index size.
let private IndexChunk = 65536UL
/// VIRGL_BIND_INDEX_BUFFER. Such buffers can also hold vertices.
let private BindIndex = 32u
/// Native descriptors one stream may use: guest vertex and index buffers, the uniform buffer and
/// the fan index buffer, then those and every view together.
let private MaxBufferDescriptors = 16
let private MaxDescriptors = 16
let private MaxExtendedDescriptors = 24

/// What the caller has verified that the device's hardware supports. It is trusted: that a
/// device implements an interface does not show that what is behind it does.
type Profile =
    { /// Depth24PlusStencil8 attachments and stencil pipelines. The device must also be an IStencilDevice.
      Stencil: bool
      /// 24 descriptors for each submission instead of 16.
      ExtendedDescriptors: bool }
    /// Supported by every device.
    static member Baseline: Profile = { Stencil = false; ExtendedDescriptors = false }

// --- bindings ---------------------------------------------------------------

// Set 0 has fragment samplers at 0 to 7, vertex samplers at 8 to 15, then one uniform buffer
// for each stage. Layouts and groups have only the entries that a pipeline requires.
let private FragmentConstants = 16u
let private VertexConstants = 17u
/// The largest offset alignment a device may require of uniform buffers.
let private UniformAlignment = 256UL

let private layoutEntry (binding: uint32) : BindGroupLayoutEntry =
    let isFrag =
        binding < 8u || binding = FragmentConstants || (binding >= 19u && binding <= 32u)
    { Binding = binding
      Visibility = (if isFrag then ShaderStage.Fragment else ShaderStage.Vertex)
      Type = (if binding < FragmentConstants then BindingType.CombinedImageSampler else BindingType.UniformBuffer) }

let private groupEntry (binding: uint32) (resource: BindGroupResource) : BindGroupEntry =
    { Binding = binding; Resource = resource }

// --- helpers ----------------------------------------------------------------

/// Run f, and undo if it does not complete. The original error still propagates.
let private orUndo (undo: unit -> unit) (f: unit -> 'T) : 'T =
    let mutable completed = false
    try
        let result = f ()
        completed <- true
        result
    finally
        if not completed then undo ()

let private transparent: Color4 = { R = 0f; G = 0f; B = 0f; A = 0f }
let private opaqueBlack: Color4 = { R = 0f; G = 0f; B = 0f; A = 1f }

let private loadOp (clears: bool) : LoadOp = if clears then LoadOp.Clear else LoadOp.Load

/// Begin a pass that clears the color targets if a color is given and otherwise keeps them.
let private beginPass
    (encoder: IGpuCommandEncoder) (views: GpuTextureView[]) (color: Color4 voption)
    (depthStencil: RenderPassDepthStencilAttachment option) : IGpuRenderPass =
    let attachments: RenderPassColorAttachment[] =
        views |> Array.map (fun view ->
            { View = view
              LoadOp = loadOp color.IsSome
              StoreOp = StoreOp.Store
              ClearValue = match color with ValueSome c -> c | ValueNone -> transparent })
    encoder.BeginRenderPass { ColorAttachments = attachments; DepthStencilAttachment = depthStencil; Label = "virgl" }

/// Whether draws can share a pass: they have the same attachments, and either all have a
/// scissor or none has. A pass starts without one and cannot go back to that, while draws
/// that have one always set it.
let private sharesPass (a: DrawCall) (b: DrawCall) : bool =
    a.Targets = b.Targets
    && a.Scissor.IsSome = b.Scissor.IsSome
    && (match a.Depth, b.Depth with
        | ValueNone, ValueNone -> true
        | ValueSome x, ValueSome y -> x.View = y.View
        | _ -> false)

/// Size of the indices that expand a fan of at least three vertices to a triangle list.
let private fanIndexBytes (count: uint32) : uint64 = (uint64 count - 2UL) * 12UL

/// The most vertices of any triangle fan, or zero if there is none. Rejects fans that cannot
/// be drawn with a portable index buffer.
let private largestFan (operations: ResizeArray<Operation>) : uint32 =
    let mutable largest = 0u
    for operation in operations do
        match operation with
        | Operation.Draw call when call.Fan ->
            check (call.Count >= 3u && call.First <= uint32 Int32.MaxValue) "Invalid triangle fan range"
            largest <- max largest call.Count
        | _ -> ()
    check (largest = 0u || fanIndexBytes largest <= MaxBufferBytes) "Triangle fan is too large"
    largest

/// Reject a stream that needs more native descriptors than one submission may use. A view or
/// buffer counts once, however many ways it is used.
let private checkDescriptors (profile: Profile) (staged: Staged) (hasFans: bool) : unit =
    let views = HashSet<GpuTextureView>()
    let buffers = HashSet<GpuBuffer>()
    let addAttachments (colors: GpuTextureView[]) (depth: DepthTarget voption) =
        for color in colors do views.Add color |> ignore
        match depth with
        | ValueSome target -> views.Add target.View |> ignore
        | ValueNone -> ()
    for operation in staged.Operations do
        match operation with
        | Operation.Clear(colors, _, depth, _, _) -> addAttachments colors depth
        | Operation.Draw call ->
            addAttachments call.Targets call.Depth
            for sample in call.Bindings.Samples do views.Add sample.View |> ignore
            for u in call.Bindings.Uniforms do
                match u.Source with
                | UniformBinding.Buffer(_, buf, _, _) -> buffers.Add buf |> ignore
                | UniformBinding.Inline _ -> ()
            for (struct (buffer, _)) in call.Buffers do buffers.Add buffer |> ignore
            match call.Index with
            | ValueSome(struct (binding, _, _)) -> buffers.Add binding.Buffer |> ignore
            | ValueNone -> ()
        | Operation.BlitResolve(_, srcView, _, dstView, _, _) ->
            views.Add srcView |> ignore
            views.Add dstView |> ignore
    // All constants are packed into one buffer, and all fans share one index buffer.
    let bufferCount =
        buffers.Count + (if staged.Constants.Count > 0 then 1 else 0) + (if hasFans then 1 else 0)
    check (bufferCount <= MaxBufferDescriptors) "Stream uses too many buffers"
    let limit = if profile.ExtendedDescriptors then MaxExtendedDescriptors else MaxDescriptors
    check (views.Count + bufferCount <= limit) "Stream uses too many textures and buffers"

/// Rows of a validated transfer without padding. Data that has none is returned as is:
/// padding between rows always makes it longer than the rows themselves.
let private pack (data: byte[]) (pitch: uint64) (row: int) (rows: int) : byte[] =
    if data.Length = row * rows then data
    else
        let packed = Array.zeroCreate<byte> (row * rows)
        for y in 0 .. rows - 1 do Array.blit data (y * int pitch) packed (y * row) row
        packed

/// Like pack, but from a texture's guest format to RGBA8. Never changes data.
let private packTexels (format: uint32) (data: byte[]) (pitch: uint64) (row: int) (rows: int) : byte[] =
    if format = FormatRgba8 then pack data pitch row rows
    else
        let red = if isBgr format then 2 else 0
        let opaque = isOpaque format
        let packed = Array.zeroCreate<byte> (row * rows)
        for y in 0 .. rows - 1 do
            let source = int (uint64 y * pitch) // Within data, so this fits.
            let start = y * row
            for x in 0 .. 4 .. row - 4 do
                let i, o = source + x, start + x
                packed[o] <- data[i + red]
                packed[o + 1] <- data[i + 1]
                packed[o + 2] <- data[i + 2 - red]
                packed[o + 3] <- if opaque then 255uy else data[i + 3]
        packed

/// The least and greatest of the little-endian indices of size bytes, 2 or 4, that fill data
/// from start up to but excluding finish. There must be at least one.
let private indexBounds (size: int) (data: byte[]) (start: int) (finish: int) : struct (uint32 * uint32) =
    let mutable least = UInt32.MaxValue
    let mutable greatest = 0u
    let mutable at = start
    while at < finish do
        let index =
            if size = 2 then uint32 (readU16LE data at)
            else readU32LE data at
        least <- min least index
        greatest <- max greatest index
        at <- at + size
    struct (least, greatest)

/// Summarize data written at byte offset start of a buffer as indices of size bytes, 2 or 4.
/// Bytes of indices that are only partly within the write are left out.
///
/// The write may hold vertices before or after its indices, so intervals are split wherever
/// the first or the last 1, 2, 4, 8... triangles end. They are therefore fine at both ends,
/// each such run is exactly a union of intervals, and there are O(log n) of them.
let private summarizeIndices (size: int) (start: uint32) (data: byte[]) : IndexSummary[] =
    let skip = (size - int (start % uint32 size)) % size
    let count = if data.Length <= skip then 0 else (data.Length - skip) / size
    if count = 0 then [||]
    else
        // Buffers are at most MaxBufferBytes, so nothing below can overflow.
        let toByte (index: int) : uint32 =
            Checked.uint32 (uint64 start + uint64 skip + uint64 index * uint64 size)
        let summaries = ResizeArray<IndexSummary>()
        // Indices in the shortest leading run that ends after at.
        let mutable prefix = 3
        // Indices in the longest trailing run that starts after at, or zero if there is none.
        let mutable suffix = 3
        while suffix <= count / 2 do suffix <- suffix * 2
        let mutable at = 0
        while at < count do
            while prefix <= at do prefix <- prefix * 2
            while suffix > 0 && count - suffix <= at do suffix <- (if suffix > 3 then suffix / 2 else 0)
            let next = min prefix (count - suffix) // At most count, since suffix is not negative.
            let struct (least, greatest) = indexBounds size data (skip + at * size) (skip + next * size)
            let summary: IndexSummary =
                { FromByte = toByte at; ToByte = toByte next; Least = least; Greatest = greatest }
            summaries.Add summary
            at <- next
        summaries.ToArray()

/// Bounds of the indices from byte start up to but excluding finish, a range that is not
/// empty, or ValueNone unless the summaries cover all of it. The bounds are of every interval
/// that the range touches, so they may be too wide unless the first value is true.
let private summarizedBounds
    (summaries: IndexSummary[]) (start: uint64) (finish: uint64) : struct (bool * uint32 * uint32) voption =
    // Without gaps, only the ends matter.
    if summaries.Length = 0
       || uint64 summaries[0].FromByte > start
       || uint64 summaries[summaries.Length - 1].ToByte < finish then ValueNone
    else
        let mutable exact = true
        let mutable least = UInt32.MaxValue
        let mutable greatest = 0u
        for summary in summaries do
            let first, last = uint64 summary.FromByte, uint64 summary.ToByte
            if first < finish && last > start then
                if first < start || last > finish then exact <- false
                least <- min least summary.Least
                greatest <- max greatest summary.Greatest
        ValueSome(struct (exact, least, greatest))

/// The size in bytes of a resource that a context supports, or raise Rejected.
let internal resourceBytes
    (target: uint32, format: uint32, bind: uint32, width: uint32, height: uint32, depth: uint32,
     arraySize: uint32, lastLevel: uint32, nrSamples: uint32, flags: uint32) : uint64 =
    check (depth = 1u && arraySize >= 1u && arraySize <= MaxTextureArrayLayers && lastLevel <= 12u && nrSamples <= MaxSamples && flags = 0u)
        "Unsupported layered, mipmapped, multisampled or flagged resource"
    check (width > 0u && height > 0u) "Resource is empty"
    let isBuffer = (target = 0u)
    if isBuffer then
        // Vertex (16), index (32), or constant/UBO (64).
        let allowedBufBind = 16u ||| BindIndex ||| BindConstantBuffer
        check (format = 64u && bind <> 0u && (bind &&& ~~~allowedBufBind) = 0u && height = 1u && arraySize = 1u && nrSamples <= 1u)
            "Unsupported buffer resource"
        check (uint64 width <= MaxBufferBytes) "Buffer is too large"
    else
        let supported =
            if isDepthStencilFormat format then bind = 1u
            else isTextureFormat format && isTextureBind bind
        // target = 2 (2D) or 7 (2D_ARRAY)
        check ((target = 2u || target = 7u) && supported) "Unsupported texture resource"
        check (target = 7u || arraySize = 1u) "Array size > 1 requires 2D_ARRAY target"
        check (width <= MaxTextureExtent && height <= MaxTextureExtent) "Texture is too large"
    let bytes =
        if isBuffer then uint64 width
        else uint64 width * uint64 height * 4UL * uint64 arraySize
    check (isBuffer || not (isDepthStencilFormat format) || bytes <= MaxDepthStencilBytes) "Depth-stencil texture is too large"
    check (bytes <= MaxResourceBytes) "Resource is too large"
    bytes

/// Always a render attachment, since that is how it is initialized, and always copyable.
let private imageDescriptor (width: uint32) (height: uint32) (arraySize: uint32) (mipLevels: uint32) (sampled: bool) : TextureDescriptor =
    let usage =
        TextureUsage.RenderAttachment ||| TextureUsage.CopySrc ||| TextureUsage.CopyDst
        ||| (if sampled then TextureUsage.TextureBinding else TextureUsage.None)
    { Width = width; Height = height; DepthOrArrayLayers = max 1u arraySize; MipLevelCount = max 1u mipLevels
      Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm; Usage = usage; Label = "virgl-target" }

/// Never sampled or copied.
let private depthStencilDescriptor (width: uint32) (height: uint32) : TextureDescriptor =
    { Width = width; Height = height; DepthOrArrayLayers = 1u; MipLevelCount = 1u
      Dimension = TextureDimension.D2; Format = TextureFormat.Depth24PlusStencil8
      Usage = TextureUsage.RenderAttachment; Label = "virgl-depth-stencil" }

/// One guest context. IDs and object handles are private to it. Invalid guest input
/// returns Error and changes nothing; device exceptions propagate. The caller owns the
/// device and must dispose this first. Neither may be used concurrently, nor may peers.
///
/// Domain is compared by identity. Only contexts with the same one, which are a root and
/// the peers created from it, can attach each other's resources. Peers share its profile.
[<Sealed>]
type Context private (device: IGpuDevice, domain: obj, profile: Profile) =
#if RBT
    do if isNull (box device) then invalidArg "device" "null device"
#else
    do if isNull (box device) then nullArg "device"
#endif

    let resources = Dictionary<uint32, Resource>()
    /// Each pipeline owns its specialized modules. Others are shared in Shader.Modules.
    let pipelines = Dictionary<PipelineKey, struct (GpuRenderPipeline * GpuShaderModule list)>()
    /// Shaders that have at least one shared module.
    let compiled = HashSet<Shader>()
    /// Set 0 for each nonzero binding mask, shared by the pipelines that have it and destroyed
    /// after the last of them.
    let bindLayouts = Dictionary<uint64, GpuBindGroupLayout>()
    // Used while a stream executes, and empty between streams.
    let samplers = Dictionary<SamplerDescriptor, GpuSampler>()
    let groups = Dictionary<DrawBindings, GpuBindGroup>()
    /// Offset of each distinct block in the uniform buffer.
    let blocks = Dictionary<Constants, uint64>()
    let mutable uniforms: GpuBuffer voption = ValueNone
    /// Indices that expand any fan of the stream to a triangle list.
    let mutable fanIndices: GpuBuffer voption = ValueNone
    /// Textures already prepared for the current render pass.
    let prepared = HashSet<GpuTexture>()
    /// Depth-stencil resources that the stream being recorded initializes.
    let firstUses = HashSet<Resource>()
    let mutable totalBytes = 0UL
    let mutable session = emptySession
    let mutable disposed = false

    let guarded (f: unit -> 'T) : Result<'T, string> =
        if disposed then Error "VirGL context is disposed"
        else
            try Ok(f ())
            with Rejected reason -> Error reason

    let submit (record: IGpuCommandEncoder -> unit) =
        let encoder = device.CreateCommandEncoder()
        record encoder
        let fence = device.Submit [| encoder.Finish() |]
        // The device bounds its own waits; the work itself was bounded by validation.
        if not (device.WaitFence(fence, UInt64.MaxValue)) then raise (TimeoutException "VirGL submission did not complete")

    // --- resources ---

    let createBuffer (size: uint64) (bind: uint32) =
        let indexable = (bind &&& BindIndex) <> 0u
        let isUniform = (bind &&& BindConstantBuffer) <> 0u
        let usage =
            BufferUsage.Vertex ||| BufferUsage.CopyDst
            ||| (if indexable then BufferUsage.Index else BufferUsage.None)
            ||| (if isUniform then BufferUsage.Uniform else BufferUsage.None)
        let buffer = device.CreateBuffer { Size = size; Usage = usage; Label = "virgl-buffer" }
        orUndo (fun () -> device.DestroyBuffer buffer) (fun () ->
            let zeros = Array.zeroCreate<byte> (int (min size ZeroChunk))
            for offset in 0UL .. ZeroChunk .. size - 1UL do
                let left = size - offset
                device.WriteBuffer(buffer, offset, (if left >= uint64 zeros.Length then zeros else Array.zeroCreate (int left)))
            Storage.Buffer buffer)

    /// Create a texture and a view of it in its own format, then initialize it through that.
    let createImage (descriptor: TextureDescriptor) (initialize: GpuTextureView -> unit) =
        let texture = device.CreateTexture descriptor
        orUndo (fun () -> device.DestroyTexture texture) (fun () ->
            let description: TextureViewDescriptor =
                { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = descriptor.MipLevelCount
                  BaseArrayLayer = 0u; ArrayLayerCount = descriptor.DepthOrArrayLayers }
            let view = device.CreateTextureView(texture, description)
            orUndo (fun () -> device.DestroyTextureView view) (fun () ->
                initialize view
                Storage.Target(texture, view)))

    let createTarget (width: uint32) (height: uint32) (arraySize: uint32) (mipLevels: uint32) (sampled: bool) (color: Color4) =
        createImage (imageDescriptor width height arraySize mipLevels sampled) (fun view ->
            if arraySize = 1u && mipLevels = 1u then
                submit (fun encoder -> (beginPass encoder [| view |] (ValueSome color) Option.None).End()))

    /// Left uninitialized, for the first pass that uses it to clear.
    let createDepthStencil (width: uint32) (height: uint32) =
        createImage (depthStencilDescriptor width height) ignore

    let destroyStorage storage =
        match storage with
        | Storage.Buffer buffer -> device.DestroyBuffer buffer
        | Storage.Target(texture, view) ->
            device.DestroyTextureView view
            device.DestroyTexture texture

    let checkId id =
        check (id <> 0u && not (resources.ContainsKey id)) "Resource ID is zero or in use"
        check (resources.Count < MaxResources) "Too many resources"

    let checkMemory bytes = check (bytes <= MaxTotalBytes - totalBytes) "Resource memory limit exceeded"

    let attach (resource: Resource) =
        resources.Add(resource.Id, resource)
        resource.Attachments.Value <- resource.Attachments.Value + 1
        totalBytes <- totalBytes + resource.Bytes

    /// Give up one attachment, which must no longer be used. The last destroys the storage.
    let release (resource: Resource) =
        resource.Attachments.Value <- resource.Attachments.Value - 1
        if resource.Attachments.Value = 0 then destroyStorage resource.Storage

    let writeTexture texture x y width height (packed: byte[]) =
        let usage = BufferUsage.CopySrc ||| BufferUsage.CopyDst
        let staging = device.CreateBuffer { Size = uint64 packed.Length; Usage = usage; Label = "virgl-upload" }
        try
            device.WriteBuffer(staging, 0UL, packed)
            submit (fun encoder -> encoder.CopyBufferToTexture(staging, 0UL, width * 4u, texture, x, y, width, height))
        finally
            device.DestroyBuffer staging

    /// Run f on a texture or, if copied, on a GPU copy of it that lasts for the call.
    let useImage (id: uint32) (copied: bool) (f: Resource -> GpuTexture -> 'T) : Result<'T, string> =
        guarded (fun () ->
            let resource = find resources id
            check (not (isDepthStencilFormat resource.Format)) "Depth-stencil textures cannot be read back"
            match resource.Storage with
            | Storage.Buffer _ -> reject "Only render targets can be read back"
            | Storage.Target(texture, _) when not copied -> f resource texture
            | Storage.Target(texture, _) ->
                let copy = device.CreateTexture(imageDescriptor resource.Width resource.Height 1u 1u false)
                try
                    submit (fun encoder -> encoder.CopyTextureToTexture(texture, copy, resource.Width, resource.Height))
                    f resource copy
                finally
                    device.DestroyTexture copy)

    /// In the guest's format. The device's alpha is already one for X formats.
    let readPixels (resource: Resource) (texture: GpuTexture) : byte[] =
        let pixels = Array.zeroCreate<byte> (int resource.Bytes)
        let staging =
            device.CreateBuffer { Size = resource.Bytes; Usage = BufferUsage.CopyDst; Label = "virgl-readback" }
        try
            submit (fun encoder ->
                encoder.CopyTextureToBuffer(
                    texture, 0u, 0u, resource.Width, resource.Height, staging, 0UL, resource.Width * 4u))
            device.ReadBuffer(staging, 0UL, pixels)
        finally
            device.DestroyBuffer staging
        if isBgr resource.Format then
            for i in 0 .. 4 .. pixels.Length - 4 do
                let red = pixels[i]
                pixels[i] <- pixels[i + 2]
                pixels[i + 2] <- red
        pixels

    // --- pipelines ---

    let destroyModules (shader: Shader) =
        for i in 0 .. shader.Modules.Length - 1 do
            match shader.Modules[i] with
            | ValueSome shaderModule ->
                shader.Modules[i] <- ValueNone
                device.DestroyShaderModule shaderModule
            | ValueNone -> ()

    /// Destroy unwanted pipelines and the modules they own, then every layout that no remaining
    /// pipeline uses.
    let removePipelines (unwanted: PipelineKey -> bool) =
        let toDrop = ResizeArray<PipelineKey>()
        for key in pipelines.Keys do
            if unwanted key then toDrop.Add key
        for i = 0 to toDrop.Count - 1 do
            let key = toDrop.[i]
            let struct (pipeline, owned) = pipelines[key]
            pipelines.Remove key |> ignore
            try device.DestroyRenderPipeline pipeline
            finally owned |> List.iter device.DestroyShaderModule
        if bindLayouts.Count > 0 then
            let used = HashSet<uint64>()
            for key in pipelines.Keys do used.Add key.Bindings |> ignore
            let dropMasks = ResizeArray<uint64>()
            for mask in bindLayouts.Keys do
                if not (used.Contains mask) then dropMasks.Add mask
            for i = 0 to dropMasks.Count - 1 do
                let mask = dropMasks.[i]
                let layout = bindLayouts[mask]
                bindLayouts.Remove mask |> ignore
                device.DestroyBindGroupLayout layout

    /// Destroy pipelines and modules of shaders the session no longer has, and unused layouts.
    let collect () =
        let live = liveShaders session
        removePipelines (fun key -> not (live.Contains key.Vertex && live.Contains key.Fragment))
        let deadShaders = ResizeArray<Shader>()
        for shader in compiled do
            if not (live.Contains shader) then deadShaders.Add shader
        for i = 0 to deadShaders.Count - 1 do
            let shader = deadShaders.[i]
            compiled.Remove shader |> ignore
            destroyModules shader

    let createModule (kernel: Gpu.Ir.Kernel) : GpuShaderModule =
        let description: ShaderModuleDescriptor =
            { Source = ShaderModuleSource.IrKernel kernel; Label = "virgl-shader" }
        accept (device.CreateShaderModule description)

    let shaderModule (shader: Shader) kernel =
        match shader.Modules[kernel] with
        | ValueSome existing -> existing
        | ValueNone ->
            let created = createModule shader.Kernels[kernel]
            shader.Modules[kernel] <- ValueSome created
            compiled.Add shader |> ignore
            created

    /// The layout for a nonzero mask.
    let bindLayout (mask: uint64) =
        match bindLayouts.TryGetValue mask with
        | true, existing -> existing
        | _ ->
            let entries =
                [| 0u .. uint32 MaxBindingIndex |]
                |> Array.filter (fun binding -> (mask &&& (1UL <<< int binding)) <> 0UL)
                |> Array.map layoutEntry
            let description: BindGroupLayoutDescriptor = { Entries = entries; Label = "virgl-bind-layout" }
            let created = device.CreateBindGroupLayout description
            bindLayouts.Add(mask, created)
            created

    let buildPipeline (key: PipelineKey) (vertex: GpuShaderModule) (fragment: GpuShaderModule) : GpuRenderPipeline =
        let targets: ColorTargetState[] =
            Array.create (max 1 key.TargetCount) { Format = TextureFormat.RGBA8Unorm; Blend = key.Blend; WriteMask = key.Mask }
        // Depth tests are rejected, so depth is attached but has no effect.
        let depthStencil: DepthStencilState =
            { Format = TextureFormat.Depth24PlusStencil8; DepthWriteEnabled = false; DepthCompare = CompareFunction.Always }
        let description: RenderPipelineDescriptor =
            { BindGroupLayouts = (if key.Bindings = 0UL then [||] else [| bindLayout key.Bindings |])
              VertexShader = vertex
              VertexEntryPoint = key.Vertex.Kernels[key.Kernel].Name
              VertexBuffers = key.Layouts
              FragmentShader = Some fragment
              FragmentEntryPoint = key.Fragment.Kernels[0].Name
              Targets = targets
              Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
              DepthStencil = (if key.HasDepth then Some depthStencil else Option.None)
              Label = "virgl-pipeline" }
        match key.Stencil with
        | Some state ->
            check key.HasDepth "Stencil test without a depth-stencil buffer"
#if RBT
            ignore state
            invalidOp "Depth-stencil pipelines require IStencilDevice"
#else
            // Only an IStencilDevice has depth-stencil resources to attach.
            accept ((box device :?> IStencilDevice).CreateStencilRenderPipeline(description, state))
#endif
        | Option.None -> accept (device.CreateRenderPipeline description)

    /// A different layout or view mapping can require a private module in either stage.
    let createPipeline (key: PipelineKey) =
        let mutable owned = []
        let stage (shader: Shader) index kernel =
            let specialized = Swizzle.specialize key.Swizzles kernel
            if obj.ReferenceEquals(specialized, shader.Kernels[index]) then shaderModule shader index
            else
                let created = createModule specialized
                owned <- created :: owned
                created
        orUndo (fun () -> List.iter device.DestroyShaderModule owned) (fun () ->
            let vertex = stage key.Vertex key.Kernel (specializedVertex key)
            let fragment = stage key.Fragment 0 key.Fragment.Kernels[0]
            let pipeline = buildPipeline key vertex fragment
            pipelines.Add(key, struct (pipeline, owned)))

    // --- bindings ---

    /// Place a block after the first size bytes, unless it already has a place. Returns the new size.
    let placeBlock (size: uint64) (binding: UniformBinding) : uint64 =
        match binding with
        | UniformBinding.Inline block when not (blocks.ContainsKey block) ->
            let offset = (size + UniformAlignment - 1UL) / UniformAlignment * UniformAlignment
            blocks.Add(block, offset)
            offset + uint64 block.Bytes.Length
        | _ -> size

    /// Upload each distinct inline block once, all in one buffer. Decoding bounded their total size.
    let stageConstants (operations: ResizeArray<Operation>) =
        let mutable size = 0UL
        for operation in operations do
            match operation with
            | Operation.Draw call ->
                for u in call.Bindings.Uniforms do size <- placeBlock size u.Source
            | _ -> ()
        if blocks.Count > 0 then
            let usage = BufferUsage.Uniform ||| BufferUsage.CopyDst
            let buffer = device.CreateBuffer { Size = size; Usage = usage; Label = "virgl-uniforms" }
            uniforms <- ValueSome buffer
            let data =
                if blocks.Count = 1 then
                    let mutable single = Array.empty<byte>
                    for b in blocks.Keys do single <- b.Bytes
                    single
                else
                    let packed = Array.zeroCreate<byte> (int size)
                    for KeyValue(block, offset) in blocks do
                        Array.blit block.Bytes 0 packed (int offset) block.Bytes.Length
                    packed
            device.WriteBuffer(buffer, 0UL, data)

    let stageSampler (description: SamplerDescriptor) =
        match samplers.TryGetValue description with
        | true, existing -> existing
        | _ ->
            let created = device.CreateSampler description
            samplers.Add(description, created)
            created

    let uniformEntry (u: BoundUniform) : BindGroupEntry =
        match u.Source with
        | UniformBinding.Inline block ->
            let range = BindGroupResource.BufferBinding(uniforms.Value, blocks[block], uint64 block.Bytes.Length)
            groupEntry u.Binding range
        | UniformBinding.Buffer(_, buf, offset, length) ->
            let range = BindGroupResource.BufferBinding(buf, offset, length)
            groupEntry u.Binding range

    /// Create the uniform buffer, one sampler for each distinct descriptor, and one bind group
    /// for each distinct set of bindings. The pipelines, and so their layouts, must exist.
    let stageBindings (operations: ResizeArray<Operation>) =
        stageConstants operations
        for operation in operations do
            match operation with
            | Operation.Draw call when call.Pipeline.Bindings <> 0UL && not (groups.ContainsKey call.Bindings) ->
                let sortedSamples = Array.copy call.Bindings.Samples
                for i = 1 to sortedSamples.Length - 1 do
                    let item = sortedSamples.[i]
                    let mutable j = i - 1
                    while j >= 0 && sortedSamples.[j].Binding > item.Binding do
                        sortedSamples.[j + 1] <- sortedSamples.[j]
                        j <- j - 1
                    sortedSamples.[j + 1] <- item
                let samples =
                    sortedSamples
                    |> Array.map (fun sample ->
                        BindGroupResource.CombinedImageSamplerBinding(sample.View, stageSampler sample.Sampler)
                        |> groupEntry sample.Binding)
                let uniformEntries =
                    call.Bindings.Uniforms
                    |> Array.map uniformEntry
                let entries = Array.append samples uniformEntries
                let description: BindGroupDescriptor =
                    { Layout = bindLayout call.Pipeline.Bindings; Entries = entries; Label = "virgl-bindings" }
                groups.Add(call.Bindings, device.CreateBindGroup description)
            | _ -> ()

    /// Create the index buffer for fans of up to count vertices, unless count is zero. Smaller
    /// fans use the start of it. largestFan bounded its size.
    let stageFans (count: uint32) =
        if count > 0u then
            let data = Array.zeroCreate<byte> (int (fanIndexBytes count))
            let put (index: int) (vertex: int) =
                writeU32LE data (4 * index) (uint32 vertex)
            // Triangle i is (0, i + 1, i + 2). Its first index is already zero.
            for i in 0 .. int count - 3 do
                put (3 * i + 1) (i + 1)
                put (3 * i + 2) (i + 2)
            let usage = BufferUsage.Index ||| BufferUsage.CopyDst
            let buffer = device.CreateBuffer { Size = uint64 data.Length; Usage = usage; Label = "virgl-fan-indices" }
            fanIndices <- ValueSome buffer
            device.WriteBuffer(buffer, 0UL, data)

    /// Destroy whatever was staged, groups before the samplers and the buffer they use.
    let releaseStaged () =
        try
            try for group in groups.Values do device.DestroyBindGroup group
            finally groups.Clear()
        finally
            try
                try for sampler in samplers.Values do device.DestroySampler sampler
                finally samplers.Clear()
            finally
                let buffer, indices = uniforms, fanIndices
                uniforms <- ValueNone
                fanIndices <- ValueNone
                blocks.Clear()
                try match buffer with ValueSome b -> device.DestroyBuffer b | ValueNone -> ()
                finally match indices with ValueSome b -> device.DestroyBuffer b | ValueNone -> ()

    // --- indices ---

    /// Read count indices, at least one, and return the least and the greatest. Decoding
    /// checked that they are within the buffer. Nothing read is kept.
    let scanIndices (binding: IndexBinding) (count: uint32) : struct (uint32 * uint32) =
        let size = match binding.Format with IndexFormat.Uint16 -> 2 | IndexFormat.Uint32 -> 4
        let mutable offset = binding.Offset
        let mutable left = uint64 count * uint64 size
        let mutable chunk: byte[] = Array.zeroCreate (int (min left IndexChunk))
        let mutable least = UInt32.MaxValue
        let mutable greatest = 0u
        while left > 0UL do
            // A read fills its array, so only a shorter last chunk needs another one.
            if left < uint64 chunk.Length then chunk <- Array.zeroCreate (int left)
            device.ReadBuffer(binding.Buffer, offset, chunk)
            let struct (low, high) = indexBounds size chunk 0 chunk.Length
            least <- min least low
            greatest <- max greatest high
            offset <- offset + uint64 chunk.Length
            left <- left - uint64 chunk.Length
        struct (least, greatest)

    /// Whether the bounds of count indices, at least one, are allowed. Reads the buffer only if
    /// neither the last exact bounds nor the summaries of the last write, by any peer, decide.
    let indicesAllowed (binding: IndexBinding) (count: uint32) (allowed: uint32 -> uint32 -> bool) : bool =
        match binding.Source.IndexCache with
        | Option.None -> reject "Resource is not an index buffer"
        | Some cache ->
            let remember least greatest =
                cache.Last <- ValueSome(struct (binding.Format, binding.Offset, count, least, greatest))
            match cache.Last with
            | ValueSome(struct (format, offset, known, least, greatest))
                when format = binding.Format && offset = binding.Offset && known = count ->
                allowed least greatest
            | _ ->
                let struct (summaries, size) =
                    match binding.Format with
                    | IndexFormat.Uint16 -> struct (cache.Summaries16, 2UL)
                    | IndexFormat.Uint32 -> struct (cache.Summaries32, 4UL)
                // Decoding checked that this is within the buffer.
                match summarizedBounds summaries binding.Offset (binding.Offset + uint64 count * size) with
                | ValueSome(struct (true, least, greatest)) ->
                    remember least greatest
                    allowed least greatest
                // Too wide, perhaps from vertices taken for indices, but even so all allowed.
                // This says nothing about other vertex buffers, so it is not remembered.
                | ValueSome(struct (false, least, greatest)) when allowed least greatest -> true
                | _ ->
                    let struct (least, greatest) = scanIndices binding count
                    remember least greatest
                    allowed least greatest

    /// Reject indexed draws that would fetch any vertex outside their vertex buffers. This goes
    /// by the actual indices, never by the bounds the guest claims.
    let checkIndices (operations: ResizeArray<Operation>) =
        for operation in operations do
            match operation with
            | Operation.Draw call ->
                match call.Index with
                | ValueSome(struct (binding, bias, highest)) ->
                    let allowed (least: uint32) (greatest: uint32) : bool =
                        int64 least + int64 bias >= 0L && int64 greatest + int64 bias <= int64 highest
                    check (indicesAllowed binding call.Count allowed) "Indexed draw exceeds a vertex buffer"
                | ValueNone -> ()
            | Operation.Clear _ | Operation.BlitResolve _ -> ()

    // --- execution ---

    /// The attachment for a pass that clears depth and stencil to the values given, if any, and
    /// otherwise keeps them. The first use of a resource clears both, to zero by default. Call
    /// this once for each pass, in order.
    let depthAttachment
        (depth: DepthTarget voption) (clearDepth: float32 voption) (clearStencil: uint32 voption)
        : RenderPassDepthStencilAttachment option =
        match depth with
        | ValueNone -> Option.None
        | ValueSome target ->
            let first = not target.Source.Initialized && firstUses.Add target.Source
            let attachment: RenderPassDepthStencilAttachment =
                { View = target.View
                  DepthLoadOp = loadOp (first || clearDepth.IsSome)
                  DepthStoreOp = StoreOp.Store
                  DepthClearValue = match clearDepth with ValueSome d -> d | ValueNone -> 0f
                  StencilLoadOp = loadOp (first || clearStencil.IsSome)
                  StencilStoreOp = StoreOp.Store
                  StencilClearValue = match clearStencil with ValueSome s -> s | ValueNone -> 0u }
            Some attachment

    /// Prepare each distinct texture that the draws of the pass starting here sample.
    /// This must be recorded before the pass begins.
    let prepareSamples (encoder: IGpuCommandEncoder) (operations: ResizeArray<Operation>) start (first: DrawCall) =
        prepared.Clear()
        let mutable at = start
        let mutable scanning = true
        while scanning do
            match operations[at] with
            | Operation.Draw call when sharesPass call first ->
                for sample in call.Bindings.Samples do
                    if prepared.Add sample.Texture then encoder.PrepareSampledTexture sample.Texture
                at <- at + 1
                scanning <- at < operations.Count
            | _ -> scanning <- false

    let drawInto (pass: IGpuRenderPass) (call: DrawCall) =
        let area = call.Area
        let struct (pipeline, _) = pipelines[call.Pipeline]
        pass.SetPipeline pipeline
        // Even if zero, since an earlier draw of the pass may have set another.
        if call.Pipeline.Stencil.IsSome then pass.SetStencilReference(uint32 call.StencilRef)
        if call.Pipeline.Bindings <> 0UL then pass.SetBindGroup(0u, groups[call.Bindings])
        pass.SetViewport(area.X, area.Y, area.W, area.H, area.Near, area.Far)
        match call.Scissor with
        | ValueSome(struct (x, y, width, height)) -> pass.SetScissorRect(x, y, width, height)
        | ValueNone -> () // Nor has any earlier draw of the pass: see sharesPass.
        call.Buffers |> Array.iteri (fun slot (struct (buffer, offset)) -> pass.SetVertexBuffer(uint32 slot, buffer, offset))
        match call.Index with
        | ValueSome(struct (binding, bias, _)) ->
            // The offset is where the draw's indices start, so its first index is always zero.
            pass.SetIndexBuffer(binding.Buffer, binding.Format, binding.Offset)
            pass.DrawIndexed(call.Count, call.InstanceCount, 0u, bias, call.FirstInstance)
        | ValueNone when call.Fan ->
            pass.SetIndexBuffer(fanIndices.Value, IndexFormat.Uint32, 0UL)
            pass.DrawIndexed((call.Count - 2u) * 3u, call.InstanceCount, 0u, int32 call.First, call.FirstInstance)
        | ValueNone -> pass.Draw(call.Count, call.InstanceCount, call.First, call.FirstInstance)

    /// Consecutive draws share a pass where sharesPass allows it.
    let record (operations: ResizeArray<Operation>) (encoder: IGpuCommandEncoder) =
        let mutable at = 0
        while at < operations.Count do
            match operations[at] with
            | Operation.Clear(views, color, depth, clearDepth, clearStencil) ->
                (beginPass encoder views color (depthAttachment depth clearDepth clearStencil)).End()
                at <- at + 1
            | Operation.BlitResolve(srcTex, _, dstTex, _, width, height) ->
                encoder.CopyTextureToTexture(srcTex, dstTex, width, height)
                at <- at + 1
            | Operation.Draw first ->
                prepareSamples encoder operations at first
                let pass = beginPass encoder first.Targets ValueNone (depthAttachment first.Depth ValueNone ValueNone)
                let mutable drawing = true
                while drawing do
                    match operations[at] with
                    | Operation.Draw call when sharesPass call first ->
                        drawInto pass call
                        at <- at + 1
                        drawing <- at < operations.Count
                    | _ -> drawing <- false
                pass.End()

    let execute (staged: Staged) =
        if staged.Operations.Count > 0 then
            let fan = largestFan staged.Operations
            checkDescriptors profile staged (fan > 0u)
            checkIndices staged.Operations // Only reads, so a rejected stream has created nothing.
            let missingList = ResizeArray<PipelineKey>()
            for key in staged.Pipelines do
                if not (pipelines.ContainsKey key) then missingList.Add key
            let missing = missingList.ToArray()
            if pipelines.Count + missing.Length > MaxPipelines then removePipelines (staged.Pipelines.Contains >> not)
            for key in missing do createPipeline key
            try
                stageBindings staged.Operations
                stageFans fan
                submit (record staged.Operations)
                // Only now: if anything failed, the next use has to clear them again.
                for resource in firstUses do resource.Initialized <- true
            finally
                firstUses.Clear()
                releaseStaged ()

    /// Create a root context, isolated from every other root even on the same device. The
    /// caller must have verified that the hardware supports the profile.
    new(device: IGpuDevice, profile: Profile) = new Context(device, obj (), profile)

    /// Create a root context with the baseline profile.
    new(device: IGpuDevice) = new Context(device, Profile.Baseline)

    /// Create an empty context on the same device that can exchange resources with this one.
    /// It is otherwise independent, and either may be disposed first.
    member internal _.CreatePeer() : Context =
        if disposed then raise (ObjectDisposedException "VirGL context")
        new Context(device, domain, profile)

    /// The attached resource, for a context of the given domain, or raise Rejected.
    member private _.Export(importer: obj, id: uint32) : Resource =
        check (obj.ReferenceEquals(domain, importer)) "VirGL contexts are not peers"
        check (not disposed) "Source VirGL context is disposed"
        find resources id

    /// Attach a peer's resource under the same ID, without copying: each context sees what
    /// the other writes and draws. It counts fully against this context's limits, and lasts
    /// until this context destroys it, whatever the peer does. The caller authorizes this.
    /// Depth-stencil textures cannot be shared, as each attachment tracks initialization itself.
    member internal _.ImportResource(source: Context, id: uint32) : Result<unit, string> =
        guarded (fun () ->
            let shared = source.Export(domain, id)
            check (not (isDepthStencilFormat shared.Format)) "Depth-stencil textures cannot be shared"
            checkId id
            checkMemory shared.Bytes
            // A new identity, so handles to an earlier attachment of this storage stay stale.
            // Attachments and IndexCache are shared, as they describe the storage.
            attach { shared with Id = id })

    /// Create an initialized resource: a byte buffer for vertices, and also for indices if it
    /// is bound for them, or a BGRA8, BGRX8, RGBA8 or RGBX8 texture that is bound as a render
    /// target, a sampler view or both. The display, scanout, shared and linear bind flags are
    /// accepted but grant nothing.
    /// If the profile has stencil, also a depth-stencil texture, which can only be attached.
    member _.CreateResource
        (id: uint32, target: uint32, format: uint32, bind: uint32, width: uint32, height: uint32, depth: uint32,
         arraySize: uint32, lastLevel: uint32, nrSamples: uint32, flags: uint32) : Result<unit, string> =
        guarded (fun () ->
            checkId id
            let bytes =
                resourceBytes (target, format, bind, width, height, depth, arraySize, lastLevel, nrSamples, flags)
            let isDepthStencil = isDepthStencilFormat format
#if RBT
            check (not isDepthStencil) "Depth-stencil textures are not supported by this device"
#else
            check (not isDepthStencil || (profile.Stencil && (box device :? IStencilDevice)))
                "Depth-stencil textures are not supported by this device"
#endif
            checkMemory bytes
            let indexable = target = 0u && (bind &&& BindIndex) <> 0u
            let indexCache: IndexCache option =
                if indexable then Some { Last = ValueNone; Summaries16 = [||]; Summaries32 = [||] } else Option.None
            let storage =
                if target = 0u then createBuffer bytes bind
                elif isDepthStencil then createDepthStencil width height
                else
                    let color = if isOpaque format then opaqueBlack else transparent
                    createTarget width height arraySize (lastLevel + 1u) ((bind &&& BindSamplerView) <> 0u) color
            attach
                { Id = id; Target = target; Format = format; Bind = bind; Width = width; Height = height
                  ArraySize = arraySize; NrSamples = nrSamples; Bytes = bytes
                  Storage = storage; Attachments = ref 0; IndexCache = indexCache; Initialized = not isDepthStencil })

    /// Write a box in the resource's format, ignoring X. A zero stride means tightly packed
    /// rows; data may end after the last row or after that row's padding.
    member _.TransferWrite
        (id: uint32, level: uint32, x: uint32, y: uint32, z: uint32, width: uint32, height: uint32, depth: uint32,
         stride: uint32, layerStride: uint32, data: byte[]) : Result<unit, string> =
        guarded (fun () ->
            let resource = find resources id
            check (not (isDepthStencilFormat resource.Format)) "Depth-stencil textures cannot be written"
            check (level = 0u && z = 0u && depth = 1u) "Invalid transfer level or layer"
            check (width > 0u && height > 0u) "Transfer is empty"
            // Bounded even when most of the data is padding.
            check (uint64 stride <= MaxResourceBytes && uint64 layerStride <= MaxResourceBytes) "Transfer stride is too large"
            check (not (isNull data) && uint64 data.Length <= MaxResourceBytes) "Transfer data is missing or too large"
            check (uint64 x + uint64 width <= uint64 resource.Width && uint64 y + uint64 height <= uint64 resource.Height)
                "Transfer exceeds the resource"
            let texel = match resource.Storage with Storage.Buffer _ -> 1UL | Storage.Target _ -> 4UL
            let row = uint64 width * texel
            let pitch = if stride = 0u then row else uint64 stride
            check (pitch >= row && pitch % texel = 0UL) "Invalid transfer stride"
            // Height is at most MaxTextureExtent, so none of this can wrap.
            let needed = pitch * uint64 (height - 1u) + row
            check (layerStride = 0u || uint64 layerStride >= needed) "Invalid transfer layer stride"
            check (uint64 data.Length >= needed && uint64 data.Length <= pitch * uint64 height)
                "Transfer data has the wrong length"
            match resource.Storage with
            | Storage.Buffer buffer ->
                let bytes = pack data pitch (int row) (int height)
                match resource.IndexCache with
                | Some cache ->
                    // Before the write, since one that fails may still have changed something.
                    cache.Last <- ValueNone
                    cache.Summaries16 <- [||]
                    cache.Summaries32 <- [||]
                    device.WriteBuffer(buffer, uint64 x, bytes)
                    // Only bounds are kept, never the bytes, which are the caller's.
                    cache.Summaries16 <- summarizeIndices 2 x bytes
                    cache.Summaries32 <- summarizeIndices 4 x bytes
                | Option.None -> device.WriteBuffer(buffer, uint64 x, bytes)
            | Storage.Target(texture, _) ->
                writeTexture texture x y width height (packTexels resource.Format data pitch (int row) (int height)))

    /// Execute one command stream, all of it or, if any part is invalid, none of it.
    member this.Submit(words: uint32[]) : Result<unit, string> = this.SubmitTracked words |> resultMap ignore

    /// Submit, returning the distinct IDs of the resources it cleared or drew to.
    member internal _.SubmitTracked(words: uint32[]) : Result<uint32[], string> =
        guarded (fun () ->
            let next, staged = decode resources session words
            // Also drops anything compiled for this stream if it fails. Shaders that the
            // stream itself destroys are collected afterwards.
            orUndo collect (fun () -> execute staged)
            session <- next
            if compiled.Count > 0 then collect ()
            [| for target in staged.Targets -> target.Id |])

    /// The whole of a texture: tightly packed in its own format with X as 255, first row first.
    member _.Readback(id: uint32) : Result<byte[], string> = useImage id false readPixels

    /// Readback through a GPU copy. Image-only backends cannot read a texture directly
    /// if it was written by the host after it was last rendered to.
    member internal _.ReadbackCopy(id: uint32) : Result<byte[], string> = useImage id true readPixels

    /// Run f on the device texture of a resource, or on a GPU copy as for ReadbackCopy.
    /// It is RGBA8 whatever the resource's format. f must not keep the texture.
    member internal _.WithImage(id: uint32, copied: bool, f: GpuTexture -> 'T) : Result<'T, string> =
        useImage id copied (fun _ texture -> f texture)

    /// Destroy a resource and unbind it everywhere in this context. Surfaces of it stay
    /// unusable even if the ID is used again. Peers that attached it keep it.
    member _.DestroyResource(id: uint32) : Result<unit, string> =
        guarded (fun () ->
            let resource = find resources id
            session <- unbindResource resource session
            resources.Remove id |> ignore
            totalBytes <- totalBytes - resource.Bytes
            release resource)

    /// Destroy every GPU object of this context, but not the device or what peers attached.
    member _.Close() : unit =
        if not disposed then
            disposed <- true
            session <- emptySession
            removePipelines (fun _ -> true) // And with them every layout.
            for shader in compiled do destroyModules shader
            compiled.Clear()
            for resource in resources.Values do release resource
            resources.Clear()
            totalBytes <- 0UL

    /// Destroy every GPU object of this context, but not the device or what peers attached.
    member this.Dispose() : unit = this.Close()

    interface IDisposable with
        member this.Dispose() = this.Close()
