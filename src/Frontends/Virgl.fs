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
let private MaxTotalBytes = 1073741824UL
// Conservative portable limits. Exceeding what a native backend supports fails inside the
// Render provider, which closes it for every client, so reject before creating anything.
let private MaxTextureExtent = 4096u
let private MaxBufferBytes = 16777216UL
let private ZeroChunk = 1048576UL
let private MaxDepthStencilBytes = 8388608UL
/// Largest single read when finding the range of a draw's indices. A multiple of every index size.
let private IndexChunk = 65536UL
/// VIRGL_BIND_INDEX_BUFFER. Such buffers can also hold vertices.
let private BindIndex = 32u
/// Native descriptors one stream may use: guest vertex and index buffers, the uniform buffer and
/// the fan index buffer, then those and every view together.
let private MaxBufferDescriptors = 15
let private MaxDescriptors = 16
let private MaxExtendedDescriptors = 128
let private MaxLeaseTrackedBuffers = 96
let private MaxLeaseBufferBytes = 4194304UL
let private MaxLeaseTrackedBytes = 40UL * 1024UL * 1024UL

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

let private CubeSamplerBase = 47u

let private isCubeSamplerSlot (mask: uint64) (binding: uint32) : bool =
    binding < 16u && (mask &&& (1UL <<< (int CubeSamplerBase + int binding))) <> 0UL

let private clampCubeSampler (s: SamplerDescriptor) : SamplerDescriptor =
    { s with
        MipmapFilter = FilterMode.Nearest
        AddressModeU = AddressMode.ClampToEdge
        AddressModeV = AddressMode.ClampToEdge
        AddressModeW = AddressMode.ClampToEdge
        Compare = Option.None
        MaxAnisotropy = 1.0f }

let private layoutEntry (mask: uint64) (binding: uint32) : BindGroupLayoutEntry =
    if binding >= CubeSamplerBase then
        let isFrag = binding < CubeSamplerBase + 8u
        { Binding = binding
          Visibility = (if isFrag then ShaderStage.Fragment else ShaderStage.Vertex)
          Type = BindingType.Sampler }
    elif isCubeSamplerSlot mask binding then
        let isFrag = binding < 8u
        { Binding = binding
          Visibility = (if isFrag then ShaderStage.Fragment else ShaderStage.Vertex)
          Type = BindingType.SampledTexture }
    else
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
        | Operation.Draw call when call.Fan && call.Index.IsNone ->
            check (call.Count >= 3u && call.First <= uint32 Int32.MaxValue) "Invalid triangle fan range"
            largest <- max largest call.Count
        | _ -> ()
    check (largest = 0u || fanIndexBytes largest <= MaxBufferBytes) "Triangle fan is too large"
    largest

let private largestStrip (operations: ResizeArray<Operation>) : uint32 =
    let mutable largest = 0u
    for operation in operations do
        match operation with
        | Operation.Draw call when call.Strip && call.Index.IsNone ->
            check (call.Count >= 3u && call.First <= uint32 Int32.MaxValue) "Invalid triangle strip range"
            largest <- max largest call.Count
        | _ -> ()
    check (largest = 0u || fanIndexBytes largest <= MaxBufferBytes) "Triangle strip is too large"
    largest

let private makeBlitVertexKernel () =
    accept (Gpu.TgsiReader.read Gpu.Ir.Stage.Vertex "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\nIMM[0] FLT32 {0.0, 1.0, 0.0, 0.0}\nMOV OUT[0].xy, IN[0].xyyy\nMOV OUT[0].zw, IMM[0].xxxy\nMOV OUT[1], IN[0].zwxx\nEND")

let private makeBlitFragmentKernel () =
    accept (Gpu.TgsiReader.read Gpu.Ir.Stage.Fragment "FRAG\nDCL IN[0], GENERIC[0], PERSPECTIVE\nDCL OUT[0], COLOR\nDCL SAMP[0]\nDCL SVIEW[0], 2D, FLOAT\nTEX OUT[0], IN[0], SAMP[0], 2D\nEND")

let private makeBlitFragmentRgb1Kernel (frag: Gpu.Ir.Kernel) =
    Swizzle.specialize (Array.init SamplerSlots (fun i -> if i = 0 then 0xA88u else Swizzle.identity)) frag

let private blitSampler (linear: bool) : SamplerDescriptor =
    let mode = if linear then FilterMode.Linear else FilterMode.Nearest
    { AddressModeU = AddressMode.ClampToEdge
      AddressModeV = AddressMode.ClampToEdge
      AddressModeW = AddressMode.ClampToEdge
      MagFilter = mode
      MinFilter = mode
      MipmapFilter = FilterMode.Nearest
      MaxAnisotropy = 1f
      Compare = Option.None }

let private blitAlphaBlendState: BlendState =
    { Color = { SrcFactor = BlendFactor.SrcAlpha; DstFactor = BlendFactor.OneMinusSrcAlpha; Operation = BlendOperation.Add }
      Alpha = { SrcFactor = BlendFactor.One; DstFactor = BlendFactor.OneMinusSrcAlpha; Operation = BlendOperation.Add } }

let private blitVertexLayouts: VertexBufferLayout[] =
    [| { ArrayStride = 16UL
         StepMode = VertexStepMode.Vertex
         Attributes = [| { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u } |] } |]

/// Partition a stream's operations into sequential batches that each fit within the device's
/// per-submission descriptor limits. A view or buffer counts once per batch.
let private partitionOperations (profile: Profile) (leasedBuffers: HashSet<GpuBuffer>) (operations: ResizeArray<Operation>) : ResizeArray<ResizeArray<Operation>> =
    let limit = if profile.ExtendedDescriptors then MaxExtendedDescriptors else MaxDescriptors
    let batches = ResizeArray<ResizeArray<Operation>>()
    let mutable current = ResizeArray<Operation>()
    let views = HashSet<GpuTextureView>()
    let buffers = HashSet<GpuBuffer>()
    let mutable transientBuffers = 0
    let batchPipelines = HashSet<PipelineKey>()
    let mutable hasConstants = false
    let mutable hasFans = false
    let mutable hasStrips = false
    let mutable hasIndexedExpanded = false
    let mutable hasBlits = false
    let mutable hasDraws = false
    let mutable batchTarget = ValueNone
    let mutable batchWords = 0
    let mutable batchMaxPipeUnits = 0
    let mutable extraBlitViews = 0

    let addOp (vSet: HashSet<GpuTextureView>) (bSet: HashSet<GpuBuffer>) (op: Operation) =
        let mutable c = false
        let mutable f = false
        let mutable s = false
        let mutable ie = false
        let mutable b = false
        let mutable eb = 0
        let addAttachments (colors: GpuTextureView[]) (depth: DepthTarget voption) =
            for color in colors do vSet.Add color |> ignore
            match depth with
            | ValueSome target -> vSet.Add target.View |> ignore
            | ValueNone -> ()
        match op with
        | Operation.Clear(colors, _, depth, _, _) -> addAttachments colors depth
        | Operation.Draw call ->
            addAttachments call.Targets call.Depth
            for sample in call.Bindings.Samples do vSet.Add sample.View |> ignore
            for u in call.Bindings.Uniforms do
                match u.Source with
                | UniformBinding.Buffer(_, buf, _, _) -> bSet.Add buf |> ignore
                | UniformBinding.Inline _ -> c <- true
            for (struct (buffer, _)) in call.Buffers do bSet.Add buffer |> ignore
            match call.Index with
            | ValueSome(struct (binding, _, _)) ->
                if call.Fan || call.Strip then ie <- true
                else bSet.Add binding.Buffer |> ignore
            | ValueNone ->
                if call.Fan then f <- true
                if call.Strip then s <- true
        | Operation.CopyTexture op ->
            vSet.Add op.SrcView |> ignore
            vSet.Add op.DstView |> ignore
        | Operation.Blit op ->
            vSet.Add op.SrcView |> ignore
            vSet.Add op.DstView |> ignore
            b <- true
            if obj.ReferenceEquals(op.Src.Attachments, op.Dst.Attachments) || (op.Src.Bind &&& BindSamplerView) = 0u then
                eb <- 1
        | Operation.CopyCubeFace _ -> ()
        struct (c, f, s, ie, b, eb)

    let counts (vCount: int) (bTotalCount: int) (tbCount: int) (c: bool) (f: bool) (s: bool) (ie: bool) (b: bool) (eb: int) =
        let extraBuf = (if c then 1 else 0) + (if f then 1 else 0) + (if s then 1 else 0) + (if ie then 1 else 0) + (if b then 1 else 0)
        // Always bound total batch buffers (not just tbCount) by MaxBufferDescriptors (15)
        // because gpu-worker's global 96-slot lease pool can evict buffers still tracked per-context.
        ignore tbCount
        struct (bTotalCount + extraBuf, vCount + eb + bTotalCount + extraBuf)

    let resetBatch () =
        current <- ResizeArray<Operation>()
        views.Clear()
        buffers.Clear()
        transientBuffers <- 0
        batchPipelines.Clear()
        hasConstants <- false
        hasFans <- false
        hasStrips <- false
        hasIndexedExpanded <- false
        hasBlits <- false
        hasDraws <- false
        batchTarget <- ValueNone
        batchWords <- 0
        batchMaxPipeUnits <- 0
        extraBlitViews <- 0

    for op in operations do
        // First verify the single op fits on its own.
        let singleV = HashSet<GpuTextureView>()
        let singleB = HashSet<GpuBuffer>()
        let struct (sc, sf, ss, sie, sb, seb) = addOp singleV singleB op
        let mutable singleTB = 0
        for b in singleB do if not (profile.ExtendedDescriptors && leasedBuffers.Contains b) then singleTB <- singleTB + 1
        let struct (sBuf, sDesc) = counts singleV.Count singleB.Count singleTB sc sf ss sie sb seb
        check (sBuf <= MaxBufferDescriptors) "Stream uses too many buffers"
        check (sDesc <= limit) "Stream uses too many textures and buffers"

        // Keep normal multi-pipeline frames in 1 fast batch, while splitting BEFORE
        // a multi-pipeline stream can ever exceed maxStreamWords (16376) and trigger DrawBudget.split.
        let mutable addedV = 0
        for v in singleV do if not (views.Contains v) then addedV <- addedV + 1
        let mutable addedB = 0
        let mutable addedTB = 0
        for b in singleB do
            if not (buffers.Contains b) then
                addedB <- addedB + 1
                if not (profile.ExtendedDescriptors && leasedBuffers.Contains b) then addedTB <- addedTB + 1
        let addedP =
            match op with
            | Operation.Draw call when not (batchPipelines.Contains call.Pipeline) -> 1
            | _ -> 0
        let pipeUnits =
            match op with
            | Operation.Draw call -> call.Pipeline.Vertex.Units + call.Pipeline.Fragment.Units
            | _ -> 0
        let opWords =
            match op with
            | Operation.Draw call ->
                let pipeW =
                    if addedP = 0 then 0
                    else pipeUnits * 12 + 400
                25 + pipeW
            | Operation.Blit _ -> 600
            | _ -> 64
        let multiPipeline = batchPipelines.Count + addedP > 1
        let targetChanged =
            match op, batchTarget with
            | Operation.Draw call, ValueSome t -> t <> call.Targets
            | _ -> false
        let mixSplit =
            (hasDraws && (match op with Operation.Blit _ | Operation.CopyTexture _ -> true | _ -> false))
            || (hasBlits && (match op with Operation.Draw _ -> true | _ -> false))
        let nextWords = batchWords + opWords
        let streamRisk =
            targetChanged
            || (current.Count >= 512)
            || (batchPipelines.Count + addedP > 24)
            || (multiPipeline && nextWords > 12000)
            || (mixSplit && nextWords > 10000)
        let nc = hasConstants || sc
        let nf = hasFans || sf
        let ns = hasStrips || ss
        let nie = hasIndexedExpanded || sie
        let nb = hasBlits || sb
        let neb = extraBlitViews + seb
        let struct (nBuf, nDesc) = counts (views.Count + addedV) (buffers.Count + addedB) (transientBuffers + addedTB) nc nf ns nie nb neb
        if current.Count > 0 && (streamRisk || nBuf > MaxBufferDescriptors || nDesc > limit || buffers.Count + addedB > 112) then
            batches.Add current
            resetBatch ()
        current.Add op
        let finalOpWords =
            match op with
            | Operation.Draw call ->
                let pu = call.Pipeline.Vertex.Units + call.Pipeline.Fragment.Units
                let pipeW =
                    if batchPipelines.Contains call.Pipeline then 0
                    else pu * 12 + 400
                batchPipelines.Add call.Pipeline |> ignore
                if pu > batchMaxPipeUnits then batchMaxPipeUnits <- pu
                hasDraws <- true
                batchTarget <- ValueSome call.Targets
                25 + pipeW
            | Operation.Blit _ -> 600
            | _ -> 64
        batchWords <- batchWords + finalOpWords
        for v in singleV do views.Add v |> ignore
        for b in singleB do
            if buffers.Add b && not (profile.ExtendedDescriptors && leasedBuffers.Contains b) then
                transientBuffers <- transientBuffers + 1
        hasConstants <- hasConstants || sc
        hasFans <- hasFans || sf
        hasStrips <- hasStrips || ss
        hasIndexedExpanded <- hasIndexedExpanded || sie
        hasBlits <- hasBlits || sb
        extraBlitViews <- extraBlitViews + seb

    if current.Count > 0 then batches.Add current
    batches

/// Rows of a validated transfer without padding. Data that has none is returned as is:
/// padding between rows always makes it longer than the rows themselves.
let private pack (data: byte[]) (pitch: uint64) (row: int) (rows: int) : byte[] =
    if data.Length = row * rows then data
    else
        let packed = Array.zeroCreate<byte> (row * rows)
        for y in 0 .. rows - 1 do Array.blit data (y * int pitch) packed (y * row) row
        packed

let private floatToUnorm8 (v: float32) : byte =
    if singleIsNaN v || v <= 0f then 0uy
    elif v >= 1f then 255uy
    else byte (v * 255f + 0.5f)

let private halfToFloat (h: uint16) : float32 =
    let sign = uint32 (h >>> 15) <<< 31
    let exp = int ((h >>> 10) &&& 0x1Fus)
    let mant = uint32 (h &&& 0x3FFus)
    if exp = 0 then
        if mant = 0u then uint32BitsToSingle sign
        else
            let mutable m = mant
            let mutable e = -14
            while (m &&& 0x400u) = 0u do m <- m <<< 1; e <- e - 1
            let bits = sign ||| (uint32 (e + 127) <<< 23) ||| ((m &&& 0x3FFu) <<< 13)
            uint32BitsToSingle bits
    elif exp = 31 then
        uint32BitsToSingle (sign ||| 0x7F800000u ||| (mant <<< 13))
    else
        uint32BitsToSingle (sign ||| (uint32 (exp - 15 + 127) <<< 23) ||| (mant <<< 13))

let private snormToUnorm8 (b: byte) : byte =
    let s = int (sbyte b)
    if s <= 0 then 0uy else byte (min 255 (s * 2))

/// Like pack, but from any supported guest texture format to tightly packed RGBA8. Never changes data.
let private packTexels (format: uint32) (data: byte[]) (pitch: uint64) (width: int) (rows: int) : byte[] =
    let dstRow = width * 4
    if format = FormatRgba8 || format = 104u || format = 180u || format = 184u then
        pack data pitch dstRow rows
    else
        let bpp = int (formatBytesPerPixel format)
        let packed = Array.zeroCreate<byte> (dstRow * rows)
        for y in 0 .. rows - 1 do
            let srcBase = int (uint64 y * pitch)
            let dstBase = y * dstRow
            match format with
            | 1u | 2u | 100u | 101u -> // BGRA8 / BGRX8 / sRGB
                let opaque = isOpaque format
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 4, dstBase + x * 4
                    packed[o] <- data[i + 2]
                    packed[o + 1] <- data[i + 1]
                    packed[o + 2] <- data[i]
                    packed[o + 3] <- if opaque then 255uy else data[i + 3]
            | 134u | 230u -> // RGBX8 / sRGB
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 4, dstBase + x * 4
                    packed[o] <- data[i]; packed[o + 1] <- data[i + 1]; packed[o + 2] <- data[i + 2]; packed[o + 3] <- 255uy
            | 64u | 177u | 181u -> // R8
                for x in 0 .. width - 1 do
                    let o = dstBase + x * 4
                    packed[o] <- data[srcBase + x]; packed[o + 3] <- 255uy
            | 74u -> // R8_SNORM
                for x in 0 .. width - 1 do
                    let o = dstBase + x * 4
                    packed[o] <- snormToUnorm8 data[srcBase + x]; packed[o + 3] <- 255uy
            | 65u | 178u | 182u -> // R8G8
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 2, dstBase + x * 4
                    packed[o] <- data[i]; packed[o + 1] <- data[i + 1]; packed[o + 3] <- 255uy
            | 75u -> // R8G8_SNORM
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 2, dstBase + x * 4
                    packed[o] <- snormToUnorm8 data[i]; packed[o + 1] <- snormToUnorm8 data[i + 1]; packed[o + 3] <- 255uy
            | 77u -> // R8G8B8A8_SNORM
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 4, dstBase + x * 4
                    packed[o] <- snormToUnorm8 data[i]; packed[o + 1] <- snormToUnorm8 data[i + 1]
                    packed[o + 2] <- snormToUnorm8 data[i + 2]; packed[o + 3] <- snormToUnorm8 data[i + 3]
            | 8u | 308u | 131u | 253u -> // R10G10B10A2 / X2 / B10G10R10A2
                let bgr = format = 131u
                let opaque = format = 308u
                for x in 0 .. width - 1 do
                    let w = readU32LE data (srcBase + x * 4)
                    let c0 = byte (((w &&& 0x3FFu) * 255u + 511u) / 1023u)
                    let c1 = byte ((((w >>> 10) &&& 0x3FFu) * 255u + 511u) / 1023u)
                    let c2 = byte ((((w >>> 20) &&& 0x3FFu) * 255u + 511u) / 1023u)
                    let a = if opaque then 255uy else byte (((w >>> 30) &&& 3u) * 85u)
                    let o = dstBase + x * 4
                    packed[o] <- if bgr then c2 else c0
                    packed[o + 1] <- c1
                    packed[o + 2] <- if bgr then c0 else c2
                    packed[o + 3] <- a
            | 91u -> // R16F
                for x in 0 .. width - 1 do
                    let h = readU16LE data (srcBase + x * 2)
                    let o = dstBase + x * 4
                    packed[o] <- floatToUnorm8 (halfToFloat h); packed[o + 3] <- 255uy
            | 92u -> // R16G16F
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 4, dstBase + x * 4
                    packed[o] <- floatToUnorm8 (halfToFloat (readU16LE data (i)))
                    packed[o + 1] <- floatToUnorm8 (halfToFloat (readU16LE data (i + 2)))
                    packed[o + 3] <- 255uy
            | 94u -> // RGBA16F
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 8, dstBase + x * 4
                    for c in 0 .. 3 do
                        packed[o + c] <- floatToUnorm8 (halfToFloat (readU16LE data (i + c * 2)))
            | 28u -> // R32F
                for x in 0 .. width - 1 do
                    let f = uint32BitsToSingle(readU32LE data (srcBase + x * 4))
                    let o = dstBase + x * 4
                    packed[o] <- floatToUnorm8 f; packed[o + 3] <- 255uy
            | 29u -> // R32G32F
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 8, dstBase + x * 4
                    packed[o] <- floatToUnorm8 (uint32BitsToSingle(readU32LE data (i)))
                    packed[o + 1] <- floatToUnorm8 (uint32BitsToSingle(readU32LE data (i + 4)))
                    packed[o + 3] <- 255uy
            | 31u -> // RGBA32F
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * 16, dstBase + x * 4
                    for c in 0 .. 3 do
                        packed[o + c] <- floatToUnorm8 (uint32BitsToSingle(readU32LE data (i + c * 4)))
            | _ -> // Fallback for packed float / integer formats
                for x in 0 .. width - 1 do
                    let i, o = srcBase + x * bpp, dstBase + x * 4
                    packed[o] <- data[i]
                    packed[o + 1] <- if bpp >= 2 then data[i + 1] else 0uy
                    packed[o + 2] <- if bpp >= 3 then data[i + 2] else 0uy
                    packed[o + 3] <- if bpp >= 4 then data[i + 3] else 255uy
        packed

/// The least and greatest of the little-endian indices of size bytes, 2 or 4, that fill data
/// from start up to but excluding finish. There must be at least one.
let private indexBounds (size: int) (data: byte[]) (start: int) (finish: int) : struct (uint32 * uint32) =
    let mutable least = UInt32.MaxValue
    let mutable greatest = 0u
    let mutable at = start
    while at < finish do
        let index =
            if size = 2 then uint32 (readU16LE data (at))
            else readU32LE data (at)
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
    check (depth >= 1u && depth <= 256u && arraySize >= 1u && arraySize <= MaxTextureArrayLayers
           && lastLevel <= 15u && nrSamples <= MaxSamples && flags = 0u)
        "Unsupported layered, multisampled or flagged resource"
    check (width > 0u && height > 0u) "Resource is empty"
    let isBuffer = (target = 0u)
    if isBuffer then
        check (lastLevel = 0u && depth = 1u && arraySize = 1u && nrSamples <= 1u) "Unsupported buffer shape"
        // PBO pack/unpack (2, 8), vertex (16), index (32), constant/UBO (64), or streamout (1024).
        let allowedBufBind = 2u ||| 8u ||| 16u ||| BindIndex ||| BindConstantBuffer ||| BindStreamOutput
        check (format = 64u && bind <> 0u && (bind &&& ~~~allowedBufBind) = 0u && height = 1u) "Unsupported buffer resource"
        check (uint64 width <= MaxBufferBytes) "Buffer is too large"
    else
        let supported =
            if isDepthStencilFormat format then (bind &&& 1u) <> 0u
            else isTextureFormat format && isTextureBind bind
        // target = 2 (2D), 3 (3D), 4 (CUBE), 7 (2D_ARRAY)
        check ((target = 2u || target = 3u || target = 4u || target = 7u) && supported) "Unsupported texture resource"
        check (width <= MaxTextureExtent && height <= MaxTextureExtent) "Texture is too large"
    let bpp = if isBuffer then 1UL else uint64 (formatBytesPerPixel format)
    let faces = if not isBuffer && target = 4u && width = height then 6UL else 1UL
    let bytes = if isBuffer then uint64 width else faces * uint64 width * uint64 height * bpp
    check (isBuffer || not (isDepthStencilFormat format) || bytes <= MaxDepthStencilBytes) "Depth-stencil texture is too large"
    check (bytes <= MaxResourceBytes) "Resource is too large"
    bytes

let private cubeDescriptor (width: uint32) : TextureDescriptor =
    { Width = width; Height = width; DepthOrArrayLayers = 6u; MipLevelCount = 1u
      Dimension = TextureDimension.Cube; Format = TextureFormat.RGBA8Unorm
      Usage = TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label = "virgl-cube" }

/// Always a render attachment, since that is how it is initialized, and always copyable.
let private imageDescriptor (width: uint32) (height: uint32) (sampled: bool) : TextureDescriptor =
    let usage =
        TextureUsage.RenderAttachment ||| TextureUsage.CopySrc ||| TextureUsage.CopyDst
        ||| (if sampled then TextureUsage.TextureBinding else TextureUsage.None)
    { Width = width; Height = height; DepthOrArrayLayers = 1u; MipLevelCount = 1u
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
type Context private (device: IGpuDevice, domain: obj, profile: Profile, leasedBuffers: HashSet<GpuBuffer>, bufferSizes: Dictionary<GpuBuffer, uint64>) =
    do if isNull (box device) then invalidArg "device" "null device"

    let resources = Dictionary<uint32, Resource>()
    let viewResources = Dictionary<GpuTextureView, Resource>()
    /// Each pipeline owns its specialized modules. Others are shared in Shader.Modules.
    let pipelines = Dictionary<PipelineKey, struct (GpuRenderPipeline * GpuShaderModule list)>()
    /// Shaders that have at least one shared module.
    let compiled = HashSet<Shader>()
    /// Set 0 for each nonzero binding mask, shared by the pipelines that have it and destroyed
    /// after the last of them.
    let bindLayouts = Dictionary<uint64, GpuBindGroupLayout>()
    // Internal blit objects, created lazily on first general blit and freed on Dispose.
    let mutable blitLayout: GpuBindGroupLayout voption = ValueNone
    let mutable blitVs: GpuShaderModule voption = ValueNone
    let mutable blitFs: GpuShaderModule voption = ValueNone
    let mutable blitFsRgb1: GpuShaderModule voption = ValueNone
    let blitPipelines = Dictionary<struct (ColorWriteMask * bool * bool), GpuRenderPipeline>()
    let mutable dummyDepth: struct (GpuTexture * GpuTextureView) voption = ValueNone
    // Used while a stream executes, and empty between streams.
    let samplers = Dictionary<SamplerDescriptor, GpuSampler>()
    let groups = Dictionary<DrawBindings, GpuBindGroup>()
    let blitGroups = Dictionary<struct (GpuTextureView * bool), GpuBindGroup>()
    let blitScratch = Dictionary<int, struct (GpuTexture * GpuTextureView)>()
    let blitOffsets = Dictionary<int, uint64>()
    let mutable blitVertices: GpuBuffer voption = ValueNone
    /// Offset of each distinct block in the uniform buffer.
    let blocks = Dictionary<Constants, uint64>()
    let mutable uniforms: GpuBuffer voption = ValueNone
    /// Indices that expand any fan or strip of the stream to a triangle list.
    let mutable fanIndices: GpuBuffer voption = ValueNone
    let mutable stripIndices: GpuBuffer voption = ValueNone
    let mutable indexedExpandedIndices: GpuBuffer voption = ValueNone
    let indexedExpandedOffsets = Dictionary<int, struct (uint64 * uint32)>()
    /// Textures already prepared for the current render pass.
    let prepared = HashSet<GpuTexture>()
    /// Depth-stencil resources that the stream being recorded initializes.
    let firstUses = HashSet<Resource>()
    let mutable totalBytes = 0UL
    let mutable session = emptySession
    let mutable disposed = false
    // Coalesced guest SUBMIT_3D operations pending execution on the Render/1 lane.
    let queuedOps = ResizeArray<Operation>()
    let queuedPipelines = HashSet<PipelineKey>()
    let queuedBufRanges = Dictionary<GpuBuffer, ResizeArray<struct (uint64 * uint64)>>()
    let queuedTexs = HashSet<GpuTexture>()

    let guarded (f: unit -> 'T) : Result<'T, string> =
        if disposed then Error "VirGL context is disposed"
        else
            try Ok(f ())
            with Rejected reason ->
                Error reason

    let submit (record: IGpuCommandEncoder -> unit) =
        let encoder = device.CreateCommandEncoder()
        record encoder
        let fence = device.Submit [| encoder.Finish() |]
        // The device bounds its own waits; the work itself was bounded by validation.
        if not (device.WaitFence(fence, UInt64.MaxValue)) then raise (TimeoutException "VirGL submission did not complete")

    let submitAsync (record: IGpuCommandEncoder -> unit) =
        let encoder = device.CreateCommandEncoder()
        record encoder
        device.Submit [| encoder.Finish() |] |> ignore

    // --- resources ---

    let createBuffer (size: uint64) (bind: uint32) =
        let indexable = (bind &&& BindIndex) <> 0u
        let isUniform = (bind &&& BindConstantBuffer) <> 0u
        // Pad UBO backing buffers by +4096 bytes of zeroed tail so partial glBindBufferRange
        // slices (e.g. SuperTuxKart bone-matrix UBOs smaller than the shader's declared array)
        // always satisfy host VirGL's >= needed / 4096B binding range requirement safely.
        let allocSize = if isUniform then size + 4096UL else size
        let usage =
            if isUniform && (bind &&& (16u ||| BindIndex)) = 0u then
                BufferUsage.Uniform ||| BufferUsage.CopyDst
            else
                BufferUsage.Vertex ||| BufferUsage.CopyDst
                ||| (if indexable then BufferUsage.Index else BufferUsage.None)
                ||| (if isUniform then BufferUsage.Uniform else BufferUsage.None)
        let buffer = device.CreateBuffer { Size = allocSize; Usage = usage; Label = "virgl-buffer" }
        orUndo (fun () -> device.DestroyBuffer buffer) (fun () ->
            let zeros = Array.zeroCreate<byte> (int (min allocSize ZeroChunk))
            for offset in 0UL .. ZeroChunk .. allocSize - 1UL do
                let left = allocSize - offset
                device.WriteBuffer(buffer, offset, (if left >= uint64 zeros.Length then zeros else Array.zeroCreate (int left)))
            Storage.Buffer buffer)

    /// Create a texture and a view of it in its own format, then initialize it through that.
    let createImage (descriptor: TextureDescriptor) (initialize: GpuTextureView -> unit) =
        let texture = device.CreateTexture descriptor
        orUndo (fun () -> device.DestroyTexture texture) (fun () ->
            let description: TextureViewDescriptor =
                { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u }
            let view = device.CreateTextureView(texture, description)
            orUndo (fun () -> device.DestroyTextureView view) (fun () ->
                initialize view
                Storage.Target(texture, view)))

    let writeTextureLayer texture layer data offset pitch x y width height =
#if RBT
        device.WriteTextureLayer(texture, layer, data, offset, pitch, x, y, width, height)
#else
        (box device :?> ITextureLayerWriter).WriteTextureLayer(texture, layer, data, offset, pitch, x, y, width, height)
#endif

    let writeTexture texture x y width height (packed: byte[]) =
        if x = 0u && y = 0u then
            device.WriteTexture(texture, packed, width * 4u, width, height)
        else
            let usage = BufferUsage.CopySrc ||| BufferUsage.CopyDst
            let staging = device.CreateBuffer { Size = uint64 packed.Length; Usage = usage; Label = "virgl-upload" }
            try
                device.WriteBuffer(staging, 0UL, packed)
                submitAsync (fun encoder -> encoder.CopyBufferToTexture(staging, 0UL, width * 4u, texture, x, y, width, height))
            finally
                device.DestroyBuffer staging

    let targetInitColor (format: uint32) : Color4 = if isOpaque format then opaqueBlack else transparent

    /// Left uninitialized on the GPU until first read/partial-write/draw; avoids multi-MB LOH zero arrays.
    let createTarget (width: uint32) (height: uint32) (sampled: bool) (_color: Color4) =
        createImage (imageDescriptor width height sampled) ignore

    let createCube (width: uint32) =
        let texture = device.CreateTexture (cubeDescriptor width)
        orUndo (fun () -> device.DestroyTexture texture) (fun () ->
            let view =
                device.CreateTextureView(
                    texture,
                    { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u
                      BaseArrayLayer = 0u; ArrayLayerCount = 6u })
            Storage.Target(texture, view))

    let ensureDummyDepthSample () =
        match dummyDepth with
        | ValueSome pair -> pair
        | ValueNone ->
            let white: Color4 = { R = 1f; G = 1f; B = 1f; A = 1f }
            let tex = device.CreateTexture (imageDescriptor 1u 1u true)
            orUndo (fun () -> device.DestroyTexture tex) (fun () ->
                let view =
                    device.CreateTextureView(
                        tex,
                        { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
                orUndo (fun () -> device.DestroyTextureView view) (fun () ->
                    submitAsync (fun encoder -> (beginPass encoder [| view |] (ValueSome white) Option.None).End())
                    let pair = struct (tex, view)
                    dummyDepth <- ValueSome pair
                    pair))

    let ensureTargetInitialized (resource: Resource) =
        if not !resource.Initialized && not (isDepthStencilFormat resource.Format) then
            match resource.Storage with
            | Storage.Target(_, view) ->
                let color = targetInitColor resource.Format
                submitAsync (fun encoder -> (beginPass encoder [| view |] (ValueSome color) Option.None).End())
                resource.Initialized := true
            | Storage.Buffer _ -> resource.Initialized := true

    /// Left uninitialized, for the first pass that uses it to clear.
    let createDepthStencil (width: uint32) (height: uint32) =
        createImage (depthStencilDescriptor width height) ignore

    let destroyStorage storage =
        match storage with
        | Storage.Buffer buffer ->
            leasedBuffers.Remove buffer |> ignore
            bufferSizes.Remove buffer |> ignore
            device.DestroyBuffer buffer
        | Storage.Target(texture, view) ->
            viewResources.Remove view |> ignore
            device.DestroyTextureView view
            device.DestroyTexture texture

    let checkId id =
        check (id <> 0u && not (resources.ContainsKey id)) "Resource ID is zero or in use"
        check (resources.Count < MaxResources) "Too many resources"

    let checkMemory bytes = check (bytes <= MaxTotalBytes - totalBytes) "Resource memory limit exceeded"

    let attach (resource: Resource) =
        resources.Add(resource.Id, resource)
        match resource.Storage with
        | Storage.Target(_, view) -> viewResources[view] <- resource
        | Storage.Buffer _ -> ()
        resource.Attachments.Value <- resource.Attachments.Value + 1
        totalBytes <- totalBytes + resource.Bytes

    /// Give up one attachment, which must no longer be used. The last destroys the storage.
    let release (resource: Resource) =
        resource.Attachments.Value <- resource.Attachments.Value - 1
        if resource.Attachments.Value = 0 then destroyStorage resource.Storage

    /// Run f on a texture or, if copied, on a GPU copy of it that lasts for the call.
    let useImage (id: uint32) (copied: bool) (f: Resource -> GpuTexture -> 'T) : Result<'T, string> =
        guarded (fun () ->
            let resource = find resources id
            check (not (isDepthStencilFormat resource.Format)) "Depth-stencil textures cannot be read back"
            ensureTargetInitialized resource
            match resource.Storage with
            | Storage.Buffer _ -> reject "Only render targets can be read back"
            | Storage.Target(texture, _) when not copied -> f resource texture
            | Storage.Target(texture, _) ->
                let copy = device.CreateTexture(imageDescriptor resource.Width resource.Height false)
                try
                    submit (fun encoder -> encoder.CopyTextureToTexture(texture, copy, resource.Width, resource.Height))
                    f resource copy
                finally
                    device.DestroyTexture copy)

    /// In the guest's format. The device's alpha is already one for X formats.
    let readPixels (resource: Resource) (texture: GpuTexture) : byte[] =
        let rgbaBytes = uint64 resource.Width * uint64 resource.Height * 4UL
        let rgba = Array.zeroCreate<byte> (int rgbaBytes)
        let staging =
            device.CreateBuffer { Size = rgbaBytes; Usage = BufferUsage.CopyDst; Label = "virgl-readback" }
        try
            submit (fun encoder ->
                encoder.CopyTextureToBuffer(
                    texture, 0u, 0u, resource.Width, resource.Height, staging, 0UL, resource.Width * 4u))
            device.ReadBuffer(staging, 0UL, rgba)
        finally
            device.DestroyBuffer staging
        let bpp = int (formatBytesPerPixel resource.Format)
        if bpp = 4 then
            if isBgr resource.Format then
                for i in 0 .. 4 .. rgba.Length - 4 do
                    let red = rgba[i]
                    rgba[i] <- rgba[i + 2]
                    rgba[i + 2] <- red
            rgba
        else
            let out = Array.zeroCreate<byte> (int resource.Bytes)
            let count = int (resource.Width * resource.Height)
            for p in 0 .. count - 1 do
                let src = p * 4
                let dst = p * bpp
                if bpp = 1 then out[dst] <- rgba[src]
                elif bpp = 2 then out[dst] <- rgba[src]; out[dst + 1] <- rgba[src + 1]
                elif bpp >= 4 then
                    out[dst] <- rgba[src]; out[dst + 1] <- rgba[src + 1]
                    out[dst + 2] <- rgba[src + 2]; out[dst + 3] <- rgba[src + 3]
            out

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
        for key in pipelines.Keys do if unwanted key then toDrop.Add key
        for key in toDrop do
            let struct (pipeline, owned) = pipelines[key]
            pipelines.Remove key |> ignore
            try device.DestroyRenderPipeline pipeline
            finally owned |> List.iter device.DestroyShaderModule
        if bindLayouts.Count > 0 then
            let used = HashSet<uint64>()
            for key in pipelines.Keys do used.Add key.Bindings |> ignore
            let dropLayouts = ResizeArray<uint64>()
            for mask in bindLayouts.Keys do if not (used.Contains mask) then dropLayouts.Add mask
            for mask in dropLayouts do
                let layout = bindLayouts[mask]
                bindLayouts.Remove mask |> ignore
                device.DestroyBindGroupLayout layout

    /// Destroy pipelines and modules of shaders the session no longer has, and unused layouts.
    let collect () =
        let live = liveShaders session
        removePipelines (fun key -> not (live.Contains key.Vertex && live.Contains key.Fragment))
        let dropShaders = ResizeArray<Shader>()
        for shader in compiled do if not (live.Contains shader) then dropShaders.Add shader
        for shader in dropShaders do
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
                |> Array.map (layoutEntry mask)
            let description: BindGroupLayoutDescriptor = { Entries = entries; Label = "virgl-bind-layout" }
            let created = device.CreateBindGroupLayout description
            bindLayouts.Add(mask, created)
            created

    let buildPipeline (key: PipelineKey) (vertex: GpuShaderModule) (fragment: GpuShaderModule) : GpuRenderPipeline =
        let targets: ColorTargetState[] =
            Array.create (max 1 key.TargetCount) { Format = TextureFormat.RGBA8Unorm; Blend = key.Blend; WriteMask = key.Mask }
        let depthStencil: DepthStencilState =
            { Format = TextureFormat.Depth24PlusStencil8; DepthWriteEnabled = key.DepthWrite; DepthCompare = key.DepthCompare }
        let description: RenderPipelineDescriptor =
            { BindGroupLayouts = (if key.Bindings = 0UL then [||] else [| bindLayout key.Bindings |])
              VertexShader = vertex
              VertexEntryPoint = key.Vertex.Kernels[key.Kernel].Name
              VertexBuffers = key.Layouts
              FragmentShader = Some fragment
              FragmentEntryPoint = key.Fragment.Kernels[0].Name
              Targets = targets
              Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = key.FrontFace; CullMode = key.Cull }
              DepthStencil = (if key.HasDepth then Some depthStencil else Option.None)
              Label = "virgl-pipeline" }
        match key.Stencil with
        | Some state ->
            check key.HasDepth "Stencil test without a depth-stencil buffer"
#if RBT
            accept (device.CreateStencilRenderPipeline(description, state))
#else
            // Only an IStencilDevice has depth-stencil resources to attach.
            accept ((box device :?> IStencilDevice).CreateStencilRenderPipeline(description, state))
#endif
        | Option.None -> accept (device.CreateRenderPipeline description)

    /// A different layout or view mapping can require a private module in either stage.
    let createPipeline (key: PipelineKey) =
        let mutable owned = []
        let stage (shader: Shader) index kernel =
            let specialized = kernel |> Swizzle.specialize key.Swizzles |> BorderClamp.specialize key.Borders
            if obj.ReferenceEquals(specialized, shader.Kernels[index]) then shaderModule shader index
            else
                let created = createModule specialized
                owned <- created :: owned
                created
        orUndo (fun () -> List.iter device.DestroyShaderModule owned) (fun () ->
            let vertex = stage key.Vertex key.Kernel (specializedVertex key)
            let fragment = stage key.Fragment 0 (FragCoord.specialize key.FragCoordHeight key.Fragment.Kernels[0])
            let pipeline = buildPipeline key vertex fragment
            pipelines.Add(key, struct (pipeline, owned)))

    let ensureBlitLayout () =
        match blitLayout with
        | ValueSome existing -> existing
        | ValueNone ->
            let created =
                device.CreateBindGroupLayout
                    { Entries = [| layoutEntry 1UL 0u |]; Label = "virgl-blit-layout" }
            blitLayout <- ValueSome created
            created

    let ensureBlitPipeline (mask: ColorWriteMask) (alphaBlend: bool) (forceSrcAlphaOne: bool) =
        let key = struct (mask, alphaBlend, forceSrcAlphaOne)
        if not (blitPipelines.ContainsKey key) then
            let layout = ensureBlitLayout ()
            let vk = makeBlitVertexKernel ()
            let fk = makeBlitFragmentKernel ()
            let vs =
                match blitVs with
                | ValueSome m -> m
                | ValueNone ->
                    let m = createModule vk
                    blitVs <- ValueSome m
                    m
            let fs =
                if forceSrcAlphaOne then
                    match blitFsRgb1 with
                    | ValueSome m -> m
                    | ValueNone ->
                        let m = createModule (makeBlitFragmentRgb1Kernel fk)
                        blitFsRgb1 <- ValueSome m
                        m
                else
                    match blitFs with
                    | ValueSome m -> m
                    | ValueNone ->
                        let m = createModule fk
                        blitFs <- ValueSome m
                        m
            let target: ColorTargetState =
                { Format = TextureFormat.RGBA8Unorm
                  Blend = (if alphaBlend then Some blitAlphaBlendState else Option.None)
                  WriteMask = mask }
            let desc: RenderPipelineDescriptor =
                { BindGroupLayouts = [| layout |]
                  VertexShader = vs
                  VertexEntryPoint = vk.Name
                  VertexBuffers = blitVertexLayouts
                  FragmentShader = Some fs
                  FragmentEntryPoint = fk.Name
                  Targets = [| target |]
                  Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
                  DepthStencil = Option.None
                  Label = "virgl-blit-pipeline" }
            let created = accept (device.CreateRenderPipeline desc)
            blitPipelines.Add(key, created)

    let destroyBlitObjects () =
        try
            for p in blitPipelines.Values do device.DestroyRenderPipeline p
        finally
            blitPipelines.Clear()
            let vs, fs, fsRgb1, layout = blitVs, blitFs, blitFsRgb1, blitLayout
            blitVs <- ValueNone
            blitFs <- ValueNone
            blitFsRgb1 <- ValueNone
            blitLayout <- ValueNone
            let destroyModOpt (m: GpuShaderModule voption) = match m with ValueSome x -> device.DestroyShaderModule x | ValueNone -> ()
            let destroyLayoutOpt (l: GpuBindGroupLayout voption) = match l with ValueSome x -> device.DestroyBindGroupLayout x | ValueNone -> ()
            try destroyModOpt vs
            finally
                try destroyModOpt fs
                finally
                    try destroyModOpt fsRgb1
                    finally destroyLayoutOpt layout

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
                    let mutable firstBytes = Array.empty<byte>
                    for k in blocks.Keys do firstBytes <- k.Bytes
                    firstBytes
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
                let sortedSamples = Array.init call.Bindings.Samples.Length (fun i -> call.Bindings.Samples.[i])
                for i = 1 to sortedSamples.Length - 1 do
                    let key = sortedSamples.[i]
                    let mutable j = i - 1
                    while j >= 0 && sortedSamples.[j].Binding > key.Binding do
                        sortedSamples.[j + 1] <- sortedSamples.[j]
                        j <- j - 1
                    sortedSamples.[j + 1] <- key
                let sampleEntries = ResizeArray<BindGroupEntry>(sortedSamples.Length * 2)
                for sample in sortedSamples do
                    if isCubeSamplerSlot call.Pipeline.Bindings sample.Binding then
                        sampleEntries.Add(groupEntry sample.Binding (BindGroupResource.TextureViewBinding sample.View))
                        sampleEntries.Add(
                            groupEntry
                                (CubeSamplerBase + sample.Binding)
                                (BindGroupResource.SamplerBinding (stageSampler (clampCubeSampler sample.Sampler))))
                    else
                        sampleEntries.Add(
                            groupEntry
                                sample.Binding
                                (BindGroupResource.CombinedImageSamplerBinding(sample.View, stageSampler sample.Sampler)))
                let uniformEntries = call.Bindings.Uniforms |> Array.map uniformEntry
                let entries = Array.append (sampleEntries.ToArray()) uniformEntries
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

    let stageStrips (count: uint32) =
        if count > 0u then
            let data = Array.zeroCreate<byte> (int (fanIndexBytes count))
            let put (index: int) (vertex: int) =
                writeU32LE data (4 * index) (uint32 vertex)
            for i in 0 .. int count - 3 do
                if (i &&& 1) = 0 then
                    put (3 * i) i; put (3 * i + 1) (i + 1); put (3 * i + 2) (i + 2)
                else
                    put (3 * i) (i + 1); put (3 * i + 1) i; put (3 * i + 2) (i + 2)
            let usage = BufferUsage.Index ||| BufferUsage.CopyDst
            let buffer = device.CreateBuffer { Size = uint64 data.Length; Usage = usage; Label = "virgl-strip-indices" }
            stripIndices <- ValueSome buffer
            device.WriteBuffer(buffer, 0UL, data)

    /// Expand indexed triangle strips & fans (with fixed primitive restart) into one uint32 triangle-list buffer.
    let stageIndexedExpanded (operations: ResizeArray<Operation>) =
        let expanded = ResizeArray<uint32>()
        for opIdx in 0 .. operations.Count - 1 do
            match operations[opIdx] with
            | Operation.Draw call when (call.Fan || call.Strip) && call.Count >= 3u ->
                match call.Index with
                | ValueSome(struct (binding, bias, highest)) ->
                    let elemSize = match binding.Format with IndexFormat.Uint16 -> 2 | IndexFormat.Uint32 -> 4
                    let restart = match binding.Format with IndexFormat.Uint16 -> 0xFFFFu | IndexFormat.Uint32 -> 0xFFFFFFFFu
                    let byteLen = int call.Count * elemSize
                    let raw, rawOff =
                        match binding.Source.IndexCache with
                        | Some cache when int binding.Offset + byteLen <= cache.Shadow.Length ->
                            cache.Shadow, int binding.Offset
                        | _ ->
                            let tmp = Array.zeroCreate<byte> byteLen
                            device.ReadBuffer(binding.Buffer, binding.Offset, tmp)
                            tmp, 0
                    let startCount = expanded.Count
                    let readIdx (k: int) =
                        let p = rawOff + k * elemSize
                        if elemSize = 2 then uint32 (readU16LE raw (p))
                        else readU32LE raw (p)
                    let inBounds (idx: uint32) =
                        let v = int64 idx + int64 bias
                        v >= 0L && v <= int64 highest
                    if call.Strip then
                        let mutable run = 0
                        let mutable a = 0u
                        let mutable b = 0u
                        for k in 0 .. int call.Count - 1 do
                            let c = readIdx k
                            if c = restart then run <- 0
                            else
                                if run >= 2 && inBounds a && inBounds b && inBounds c then
                                    if ((run - 2) &&& 1) = 0 then
                                        expanded.Add a; expanded.Add b; expanded.Add c
                                    else
                                        expanded.Add b; expanded.Add a; expanded.Add c
                                a <- b
                                b <- c
                                run <- run + 1
                    else
                        let mutable hasAnchor = false
                        let mutable anchor = 0u
                        let mutable hasPrev = false
                        let mutable prev = 0u
                        for k in 0 .. int call.Count - 1 do
                            let c = readIdx k
                            if c = restart then
                                hasAnchor <- false
                                hasPrev <- false
                            elif not hasAnchor then
                                anchor <- c
                                hasAnchor <- true
                            elif not hasPrev then
                                prev <- c
                                hasPrev <- true
                            else
                                if inBounds anchor && inBounds prev && inBounds c then
                                    expanded.Add anchor; expanded.Add prev; expanded.Add c
                                prev <- c
                    let added = expanded.Count - startCount
                    if added >= 3 then
                        indexedExpandedOffsets.Add(opIdx, struct (uint64 startCount * 4UL, uint32 added))
                | ValueNone -> ()
            | _ -> ()
        if expanded.Count > 0 then
            let data = Array.zeroCreate<byte> (expanded.Count * 4)
            for i in 0 .. expanded.Count - 1 do
                writeU32LE data (i * 4) (expanded[i])
            let buffer = device.CreateBuffer { Size = uint64 data.Length; Usage = BufferUsage.Index ||| BufferUsage.CopyDst; Label = "virgl-idx-exp" }
            indexedExpandedIndices <- ValueSome buffer
            device.WriteBuffer(buffer, 0UL, data)

    /// Stage blit pipelines, scratch textures (for self-blits or non-sampled sources), bind groups,
    /// and one shared vertex buffer holding all blit quads in the stream.
    let stageBlits (operations: ResizeArray<Operation>) =
        let blits = ResizeArray<int * BlitOp>()
        for i in 0 .. operations.Count - 1 do
            match operations[i] with
            | Operation.Blit op -> blits.Add(i, op)
            | _ -> ()
        if blits.Count > 0 then
            let data = Array.zeroCreate<byte> (blits.Count * 96)
            let putF32 (at: int) (v: float32) =
                writeU32LE data (at) (singleToUInt32Bits v)
            let putVert (baseOff: int) (idx: int) (x: float32) (y: float32) (u: float32) (v: float32) =
                let o = baseOff + idx * 16
                putF32 o x; putF32 (o + 4) y; putF32 (o + 8) u; putF32 (o + 12) v
            let mutable quadIndex = 0
            for (opIdx, op) in blits do
                ensureBlitPipeline op.Mask op.AlphaBlend op.ForceSrcAlphaOne
                let needsScratch =
                    obj.ReferenceEquals(op.Src.Attachments, op.Dst.Attachments)
                    || (op.Src.Bind &&& BindSamplerView) = 0u
                let sampleView =
                    if not needsScratch then op.SrcView
                    else
                        let tex = device.CreateTexture(imageDescriptor op.Src.Width op.Src.Height true)
                        orUndo (fun () -> device.DestroyTexture tex) (fun () ->
                            let viewDesc: TextureViewDescriptor =
                                { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u }
                            let view = device.CreateTextureView(tex, viewDesc)
                            blitScratch.Add(opIdx, struct (tex, view))
                            view)
                let groupKey = struct (sampleView, op.Linear)
                if not (blitGroups.ContainsKey groupKey) then
                    let sampler = stageSampler (blitSampler op.Linear)
                    let desc: BindGroupDescriptor =
                        { Layout = ensureBlitLayout ()
                          Entries = [| groupEntry 0u (BindGroupResource.CombinedImageSamplerBinding(sampleView, sampler)) |]
                          Label = "virgl-blit-bindings" }
                    blitGroups.Add(groupKey, device.CreateBindGroup desc)
                let dstW, dstH = float32 op.Dst.Width, float32 op.Dst.Height
                let srcW, srcH = float32 op.Src.Width, float32 op.Src.Height
                let x0 = 2f * float32 op.DstX / dstW - 1f
                let x1 = 2f * float32 (op.DstX + op.DstW) / dstW - 1f
                let y0 = 2f * float32 op.DstY / dstH - 1f
                let y1 = 2f * float32 (op.DstY + op.DstH) / dstH - 1f
                let u0, u1 = float32 op.SrcX0 / srcW, float32 op.SrcX1 / srcW
                let v0, v1 = float32 op.SrcY0 / srcH, float32 op.SrcY1 / srcH
                let byteOff = quadIndex * 96
                putVert byteOff 0 x0 y0 u0 v0
                putVert byteOff 1 x1 y0 u1 v0
                putVert byteOff 2 x1 y1 u1 v1
                putVert byteOff 3 x0 y0 u0 v0
                putVert byteOff 4 x1 y1 u1 v1
                putVert byteOff 5 x0 y1 u0 v1
                blitOffsets.Add(opIdx, uint64 byteOff)
                quadIndex <- quadIndex + 1
            let buffer =
                device.CreateBuffer
                    { Size = uint64 data.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "virgl-blit-vertices" }
            blitVertices <- ValueSome buffer
            device.WriteBuffer(buffer, 0UL, data)

    /// Destroy whatever was staged, groups before the samplers and the buffer they use.
    let releaseStaged () =
        try
            try
                try for group in groups.Values do device.DestroyBindGroup group
                finally groups.Clear()
            finally
                try for group in blitGroups.Values do device.DestroyBindGroup group
                finally blitGroups.Clear()
        finally
            try
                try for sampler in samplers.Values do device.DestroySampler sampler
                finally samplers.Clear()
            finally
                try
                    try
                        for struct (tex, view) in blitScratch.Values do
                            try device.DestroyTextureView view
                            finally device.DestroyTexture tex
                    finally
                        blitScratch.Clear()
                        blitOffsets.Clear()
                finally
                    let buffer, indices, sindices, iex, bverts = uniforms, fanIndices, stripIndices, indexedExpandedIndices, blitVertices
                    uniforms <- ValueNone
                    fanIndices <- ValueNone
                    stripIndices <- ValueNone
                    indexedExpandedIndices <- ValueNone
                    blitVertices <- ValueNone
                    blocks.Clear()
                    indexedExpandedOffsets.Clear()
                    let destroyBufOpt (b: GpuBuffer voption) = match b with ValueSome x -> device.DestroyBuffer x | ValueNone -> ()
                    try destroyBufOpt buffer
                    finally
                        try destroyBufOpt indices
                        finally
                            try destroyBufOpt sindices
                            finally
                                try destroyBufOpt iex
                                finally destroyBufOpt bverts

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

    /// Whether the bounds of count indices, at least one, are allowed. Uses the local CPU shadow
    /// and range cache so indexed draws never round-trip ReadBuffer over Render/1 IPC.
    let indicesAllowed (binding: IndexBinding) (count: uint32) (allowed: uint32 -> uint32 -> bool) : bool =
        match binding.Source.IndexCache with
        | Option.None -> reject "Resource is not an index buffer"
        | Some cache ->
            let key = struct (binding.Format, binding.Offset, count)
            match cache.Ranges.TryGetValue key with
            | true, struct (least, greatest) -> allowed least greatest
            | _ ->
                let size = match binding.Format with IndexFormat.Uint16 -> 2 | IndexFormat.Uint32 -> 4
                let start = int binding.Offset
                let finish = start + int count * size
                let struct (least, greatest) =
                    if finish <= cache.Shadow.Length then indexBounds size cache.Shadow start finish
                    else scanIndices binding count
                if cache.Ranges.Count < 4096 then cache.Ranges.[key] <- struct (least, greatest)
                allowed least greatest

    /// Reject indexed draws that would fetch any vertex outside their vertex buffers. This goes
    /// by the actual indices, never by the bounds the guest claims.
    let checkIndices (operations: ResizeArray<Operation>) =
        for operation in operations do
            match operation with
            | Operation.Draw call when not (call.Fan || call.Strip) ->
                match call.Index with
                | ValueSome(struct (binding, bias, highest)) ->
                    let allowed (least: uint32) (greatest: uint32) : bool =
                        int64 least + int64 bias >= 0L && int64 greatest + int64 bias <= int64 highest
                    check (indicesAllowed binding call.Count allowed) "Indexed draw exceeds a vertex buffer"
                | ValueNone -> ()
            | Operation.Draw _ | Operation.Clear _ | Operation.CopyTexture _ | Operation.Blit _ | Operation.CopyCubeFace _ -> ()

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
            let first = not !target.Source.Initialized && firstUses.Add target.Source
            let attachment: RenderPassDepthStencilAttachment =
                { View = target.View
                  DepthLoadOp = loadOp (first || clearDepth.IsSome)
                  DepthStoreOp = StoreOp.Store
                  DepthClearValue = match clearDepth with ValueSome d -> d | ValueNone -> 0f
                  StencilLoadOp = loadOp (first || clearStencil.IsSome)
                  StencilStoreOp = StoreOp.Store
                  StencilClearValue = match clearStencil with ValueSome st -> st | ValueNone -> 0u }
            Some attachment

    /// Prepare each distinct texture that the draws of the pass starting here sample.
    /// This must be recorded before the pass begins.
    let ensureViewInitInEncoder (encoder: IGpuCommandEncoder) (view: GpuTextureView) =
        match viewResources.TryGetValue view with
        | true, res when not !res.Initialized && firstUses.Add res ->
            let color = targetInitColor res.Format
            (beginPass encoder [| view |] (ValueSome color) Option.None).End()
        | _ -> ()

    let prepareSamples (encoder: IGpuCommandEncoder) (operations: ResizeArray<Operation>) start (first: DrawCall) =
        prepared.Clear()
        let mutable at = start
        let mutable scanning = true
        while scanning do
            match operations[at] with
            | Operation.Draw call when sharesPass call first ->
                for sample in call.Bindings.Samples do
                    if prepared.Add sample.Texture then
                        ensureViewInitInEncoder encoder sample.View
                        encoder.PrepareSampledTexture sample.Texture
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
        | ValueNone when call.Strip ->
            pass.SetIndexBuffer(stripIndices.Value, IndexFormat.Uint32, 0UL)
            pass.DrawIndexed((call.Count - 2u) * 3u, call.InstanceCount, 0u, int32 call.First, call.FirstInstance)
        | ValueNone -> pass.Draw(call.Count, call.InstanceCount, call.First, call.FirstInstance)

    /// Consecutive draws share a pass where sharesPass allows it.
    let record (operations: ResizeArray<Operation>) (encoder: IGpuCommandEncoder) =
        let mutable at = 0
        while at < operations.Count do
            match operations[at] with
            | Operation.Clear(views, color, depth, clearDepth, clearStencil) ->
                let effColor =
                    match color with
                    | ValueSome _ ->
                        for view in views do
                            match viewResources.TryGetValue view with
                            | true, res when not !res.Initialized -> firstUses.Add res |> ignore
                            | _ -> ()
                        color
                    | ValueNone ->
                        let mutable anyUninit = false
                        let mutable initCol = transparent
                        for view in views do
                            match viewResources.TryGetValue view with
                            | true, res when not !res.Initialized && firstUses.Add res ->
                                anyUninit <- true
                                initCol <- targetInitColor res.Format
                            | _ -> ()
                        if anyUninit then ValueSome initCol else ValueNone
                (beginPass encoder views effColor (depthAttachment depth clearDepth clearStencil)).End()
                at <- at + 1
            | Operation.CopyTexture op ->
                ensureViewInitInEncoder encoder op.SrcView
                let fullDst = op.Width = op.Dst.Width && op.Height = op.Dst.Height
                if fullDst then
                    if not !op.Dst.Initialized then firstUses.Add op.Dst |> ignore
                else ensureViewInitInEncoder encoder op.DstView
                encoder.CopyTextureToTexture(op.SrcTexture, op.DstTexture, op.Width, op.Height)
                at <- at + 1
            | Operation.Blit op ->
                ensureViewInitInEncoder encoder op.SrcView
                let fullDst =
                    not op.AlphaBlend && op.Scissor.IsNone && op.Mask = ColorWriteMask.All
                    && op.DstX = 0 && op.DstY = 0 && op.DstW = int op.Dst.Width && op.DstH = int op.Dst.Height
                if fullDst then
                    if not !op.Dst.Initialized then firstUses.Add op.Dst |> ignore
                else ensureViewInitInEncoder encoder op.DstView
                let sampleTex, sampleView =
                    match blitScratch.TryGetValue at with
                    | true, struct (tex, view) ->
                        encoder.CopyTextureToTexture(op.SrcTexture, tex, op.Src.Width, op.Src.Height)
                        tex, view
                    | _ -> op.SrcTexture, op.SrcView
                encoder.PrepareSampledTexture sampleTex
                let pass = beginPass encoder [| op.DstView |] ValueNone Option.None
                let key = struct (op.Mask, op.AlphaBlend, op.ForceSrcAlphaOne)
                pass.SetPipeline blitPipelines[key]
                pass.SetBindGroup(0u, blitGroups[struct (sampleView, op.Linear)])
                pass.SetViewport(0f, 0f, float32 op.Dst.Width, float32 op.Dst.Height, 0f, 1f)
                match op.Scissor with
                | ValueSome(struct (x, y, w, h)) -> pass.SetScissorRect(x, y, w, h)
                | ValueNone -> ()
                pass.SetVertexBuffer(0u, blitVertices.Value, blitOffsets[at])
                pass.Draw(6u, 1u, 0u, 0u)
                pass.End()
                at <- at + 1
            | Operation.CopyCubeFace _ ->
                at <- at + 1
            | Operation.Draw first ->
                let mutable scanAt = at
                while scanAt < operations.Count do
                    match operations[scanAt] with
                    | Operation.Draw call when sharesPass call first ->
                        for sample in call.Bindings.Samples do ensureViewInitInEncoder encoder sample.View
                        scanAt <- scanAt + 1
                    | _ -> scanAt <- operations.Count
                prepareSamples encoder operations at first
                let firstColorClear =
                    let mutable anyUninit = false
                    let mutable initCol = transparent
                    for view in first.Targets do
                        match viewResources.TryGetValue view with
                        | true, res when not !res.Initialized && firstUses.Add res ->
                            anyUninit <- true
                            initCol <- targetInitColor res.Format
                        | _ -> ()
                    if anyUninit then ValueSome initCol else ValueNone
                let pass = beginPass encoder first.Targets firstColorClear (depthAttachment first.Depth ValueNone ValueNone)
                let mutable lastPipeId = 0UL
                let mutable lastBgId = 0UL
                let mutable lastArea = ValueNone
                let mutable lastScissor = ValueNone
                let mutable lastStencil = -1
                let mutable drawing = true
                while drawing do
                    match operations[at] with
                    | Operation.Draw call when sharesPass call first ->
                        let area = call.Area
                        let struct (pipeline, _) = pipelines[call.Pipeline]
                        if pipeline.Id <> lastPipeId then
                            pass.SetPipeline pipeline
                            lastPipeId <- pipeline.Id
                        if call.Pipeline.Stencil.IsSome && int call.StencilRef <> lastStencil then
                            pass.SetStencilReference(uint32 call.StencilRef)
                            lastStencil <- int call.StencilRef
                        if call.Pipeline.Bindings <> 0UL then
                            let bg = groups[call.Bindings]
                            if bg.Id <> lastBgId then
                                pass.SetBindGroup(0u, bg)
                                lastBgId <- bg.Id
                        let areaChanged =
                            match lastArea with
                            | ValueSome a -> a.X <> area.X || a.Y <> area.Y || a.W <> area.W || a.H <> area.H || a.Near <> area.Near || a.Far <> area.Far
                            | ValueNone -> true
                        if areaChanged then
                            pass.SetViewport(area.X, area.Y, area.W, area.H, area.Near, area.Far)
                            lastArea <- ValueSome area
                        match call.Scissor with
                        | ValueSome sc ->
                            let scChanged =
                                match lastScissor with
                                | ValueSome prev -> prev <> sc
                                | ValueNone -> true
                            if scChanged then
                                let struct (x, y, width, height) = sc
                                pass.SetScissorRect(x, y, width, height)
                                lastScissor <- ValueSome sc
                        | ValueNone -> ()
                        call.Buffers |> Array.iteri (fun slot (struct (buffer, offset)) -> pass.SetVertexBuffer(uint32 slot, buffer, offset))
                        match call.Index with
                        | ValueSome(struct (_, bias, _)) when call.Fan || call.Strip ->
                            match indexedExpandedOffsets.TryGetValue at with
                            | true, struct (off, triCount) when triCount >= 3u ->
                                pass.SetIndexBuffer(indexedExpandedIndices.Value, IndexFormat.Uint32, off)
                                pass.DrawIndexed(triCount, call.InstanceCount, 0u, bias, call.FirstInstance)
                            | _ -> ()
                        | ValueSome(struct (binding, bias, _)) ->
                            pass.SetIndexBuffer(binding.Buffer, binding.Format, binding.Offset)
                            pass.DrawIndexed(call.Count, call.InstanceCount, 0u, bias, call.FirstInstance)
                        | ValueNone when call.Fan ->
                            pass.SetIndexBuffer(fanIndices.Value, IndexFormat.Uint32, 0UL)
                            pass.DrawIndexed((call.Count - 2u) * 3u, call.InstanceCount, 0u, int32 call.First, call.FirstInstance)
                        | ValueNone when call.Strip ->
                            pass.SetIndexBuffer(stripIndices.Value, IndexFormat.Uint32, 0UL)
                            pass.DrawIndexed((call.Count - 2u) * 3u, call.InstanceCount, 0u, int32 call.First, call.FirstInstance)
                        | ValueNone -> pass.Draw(call.Count, call.InstanceCount, call.First, call.FirstInstance)
                        at <- at + 1
                        drawing <- at < operations.Count
                    | _ -> drawing <- false
                pass.End()

    let execute (staged: Staged) =
        if staged.Operations.Count > 0 then
            let _ = largestFan staged.Operations
            let _ = largestStrip staged.Operations
            let batches = partitionOperations profile leasedBuffers staged.Operations
            let mutable lastFence : GpuFence voption = ValueNone
            for batch in batches do
                for op in batch do
                    match op with
                    | Operation.Draw call ->
                        if not (pipelines.ContainsKey call.Pipeline) then
                            if pipelines.Count >= MaxPipelines then removePipelines (staged.Pipelines.Contains >> not)
                            createPipeline call.Pipeline
                    | _ -> ()
                let fan = largestFan batch
                let strip = largestStrip batch
                try
                    stageBindings batch
                    stageBlits batch
                    stageFans fan
                    stageStrips strip
                    stageIndexedExpanded batch
                    let encoder = device.CreateCommandEncoder()
                    record batch encoder
                    lastFence <- ValueSome(device.Submit [| encoder.Finish() |])
                    // Only now: if anything failed, the next use has to clear them again.
                    for resource in firstUses do resource.Initialized := true
                finally
                    firstUses.Clear()
                    releaseStaged ()
            match lastFence with
            | ValueSome fence ->
                if not (device.WaitFence(fence, UInt64.MaxValue)) then raise (TimeoutException "VirGL submission did not complete")
                if profile.ExtendedDescriptors && leasedBuffers.Count < MaxLeaseTrackedBuffers then
                    let mutable curBytes = 0UL
                    for lb in leasedBuffers do
                        match bufferSizes.TryGetValue lb with
                        | true, sz -> curBytes <- curBytes + ((sz + 4095UL) &&& ~~~4095UL)
                        | _ -> ()
                    let trackBuf (b: GpuBuffer) =
                        if leasedBuffers.Count < MaxLeaseTrackedBuffers && not (leasedBuffers.Contains b) then
                            match bufferSizes.TryGetValue b with
                            | true, sz when sz <= MaxLeaseBufferBytes ->
                                let aligned = (sz + 4095UL) &&& ~~~4095UL
                                if curBytes + aligned <= MaxLeaseTrackedBytes then
                                    leasedBuffers.Add b |> ignore
                                    curBytes <- curBytes + aligned
                            | _ -> ()
                    for op in staged.Operations do
                        match op with
                        | Operation.Draw call ->
                            for (struct (b, _)) in call.Buffers do trackBuf b
                            match call.Index with
                            | ValueSome(struct (binding, _, _)) -> trackBuf binding.Buffer
                            | ValueNone -> ()
                        | _ -> ()
            | ValueNone -> ()

    let recordQueuedView (v: GpuTextureView) =
        match viewResources.TryGetValue v with
        | true, r ->
            match r.Storage with
            | Storage.Target(tex, _) -> queuedTexs.Add tex |> ignore
            | Storage.Buffer _ -> ()
        | _ -> ()

    let addBufRange (b: GpuBuffer) (rStart: uint64) (rEnd: uint64) =
        let list =
            match queuedBufRanges.TryGetValue b with
            | true, existing -> existing
            | _ ->
                let created = ResizeArray<struct (uint64 * uint64)>()
                queuedBufRanges.[b] <- created
                created
        list.Add(struct (rStart, rEnd))

    let recordQueuedOp (op: Operation) =
        match op with
        | Operation.Clear(views, _, depth, _, _) ->
            for view in views do recordQueuedView view
            match depth with ValueSome d -> recordQueuedView d.View | ValueNone -> ()
        | Operation.Draw call ->
            for view in call.Targets do recordQueuedView view
            match call.Depth with ValueSome d -> recordQueuedView d.View | ValueNone -> ()
            for sample in call.Bindings.Samples do queuedTexs.Add sample.Texture |> ignore
            for u in call.Bindings.Uniforms do
                match u.Source with
                | UniformBinding.Buffer(_, buf, off, len) -> addBufRange buf off (off + len)
                | UniformBinding.Inline _ -> ()
            let mutable vRange : struct (uint64 * uint64) voption = ValueNone
            match call.Index with
            | ValueSome(struct (binding, bias, _)) ->
                let idxSize = match binding.Format with IndexFormat.Uint16 -> 2UL | IndexFormat.Uint32 -> 4UL
                addBufRange binding.Buffer binding.Offset (binding.Offset + uint64 call.Count * idxSize)
                match binding.Source.IndexCache with
                | Some cache ->
                    match cache.Ranges.TryGetValue(struct (binding.Format, binding.Offset, call.Count)) with
                    | true, struct (least, greatest) ->
                        vRange <- ValueSome(struct (uint64 (int64 least + int64 bias), uint64 (int64 greatest + int64 bias)))
                    | _ -> ()
                | Option.None -> ()
            | ValueNone ->
                vRange <- ValueSome(struct (uint64 call.First, uint64 call.First + uint64 call.Count - 1UL))
            for slot = 0 to call.Buffers.Length - 1 do
                let struct (b, offset) = call.Buffers[slot]
                let layout = call.Pipeline.Layouts[slot]
                let stride = layout.ArrayStride
                match vRange with
                | ValueSome(struct (minV, maxV)) when layout.StepMode = VertexStepMode.Vertex ->
                    let mutable maxAttrEnd = max stride 16UL
                    for attr in layout.Attributes do
                        let attrEnd = attr.Offset + 16UL
                        if attrEnd > maxAttrEnd then maxAttrEnd <- attrEnd
                    let rStart = offset + minV * stride
                    let rEnd = offset + maxV * stride + maxAttrEnd
                    addBufRange b rStart rEnd
                | _ ->
                    addBufRange b 0UL UInt64.MaxValue
        | Operation.CopyTexture op ->
            queuedTexs.Add op.SrcTexture |> ignore
            queuedTexs.Add op.DstTexture |> ignore
        | Operation.Blit op ->
            queuedTexs.Add op.SrcTexture |> ignore
            queuedTexs.Add op.DstTexture |> ignore
        | Operation.CopyCubeFace _ -> ()

    let flushQueued () =
        if queuedOps.Count > 0 then
            let batchStaged = Staged()
            for op in queuedOps do batchStaged.Operations.Add op
            for p in queuedPipelines do batchStaged.Pipelines.Add p |> ignore
            queuedOps.Clear()
            queuedPipelines.Clear()
            queuedBufRanges.Clear()
            queuedTexs.Clear()
            orUndo collect (fun () -> execute batchStaged)
            if compiled.Count > 0 then collect ()

    let flushIfUsing (resource: Resource) =
        if queuedOps.Count > 0 then
            let used =
                match resource.Storage with
                | Storage.Buffer b -> queuedBufRanges.ContainsKey b
                | Storage.Target(tex, _) -> queuedTexs.Contains tex
            if used then flushQueued ()

    let flushIfUsingRange (resource: Resource) (writeStart: uint64) (writeEnd: uint64) =
        if queuedOps.Count > 0 then
            let used =
                match resource.Storage with
                | Storage.Buffer b ->
                    match queuedBufRanges.TryGetValue b with
                    | true, ranges ->
                        let mutable overlap = false
                        let mutable i = 0
                        while i < ranges.Count && not overlap do
                            let struct (rStart, rEnd) = ranges[i]
                            if writeStart < rEnd && rStart < writeEnd then overlap <- true
                            i <- i + 1
                        overlap
                    | _ -> false
                | Storage.Target(tex, _) -> queuedTexs.Contains tex
            if used then flushQueued ()

    /// Create a root context, isolated from every other root even on the same device. The
    /// caller must have verified that the hardware supports the profile.
    new(device: IGpuDevice, profile: Profile) = new Context(device, obj (), profile, HashSet<GpuBuffer>(), Dictionary<GpuBuffer, uint64>())

    /// Create a root context with the baseline profile.
    new(device: IGpuDevice) = new Context(device, Profile.Baseline)

    /// Create an empty context on the same device that can exchange resources with this one.
    /// It is otherwise independent, and either may be disposed first.
    member internal _.CreatePeer() : Context =
        if disposed then raise (ObjectDisposedException "VirGL context")
        new Context(device, domain, profile, leasedBuffers, bufferSizes)

    /// The attached resource, for a context of the given domain, or raise Rejected.
    member private _.Export(importer: obj, id: uint32) : Resource =
        check (obj.ReferenceEquals(domain, importer)) "VirGL contexts are not peers"
        check (not disposed) "Source VirGL context is disposed"
        find resources id

    member internal _.FlushQueued() : unit =
        if not disposed then flushQueued ()

    member internal _.FlushIfUsingId(id: uint32) : unit =
        if not disposed && queuedOps.Count > 0 then
            match resources.TryGetValue id with
            | true, r -> flushIfUsing r
            | _ -> ()

    member internal _.FlushIfUsingRange(id: uint32, x: uint32, width: uint32) : unit =
        if not disposed && queuedOps.Count > 0 then
            match resources.TryGetValue id with
            | true, r -> flushIfUsingRange r (uint64 x) (uint64 x + uint64 width)
            | _ -> ()

    /// Attach a peer's resource under the same ID, without copying: each context sees what
    /// the other writes and draws. It counts fully against this context's limits, and lasts
    /// until this context destroys it, whatever the peer does. The caller authorizes this.
    /// Depth-stencil textures cannot be shared, as each attachment tracks initialization itself.
    member internal _.ImportResource(source: Context, id: uint32) : Result<unit, string> =
        guarded (fun () ->
            let shared = source.Export(domain, id)
            checkId id
            checkMemory shared.Bytes
            // A new identity, so handles to an earlier attachment of this storage stay stale.
            // Attachments, Initialized and IndexCache are shared, as they describe the storage.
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
            check (not isDepthStencil || profile.Stencil)
                "Depth-stencil textures are not supported by this device"
#else
            let hasStencil = match box device with | :? IStencilDevice -> true | _ -> false
            check (not isDepthStencil || (profile.Stencil && hasStencil))
                "Depth-stencil textures are not supported by this device"
#endif
            checkMemory bytes
            let indexable = target = 0u && (bind &&& BindIndex) <> 0u
            let indexCache: IndexCache option =
                if indexable then
                    Some { Last = ValueNone; Summaries16 = [||]; Summaries32 = [||]
                           Shadow = Array.zeroCreate<byte> (int bytes)
                           Ranges = Dictionary<struct (IndexFormat * uint64 * uint32), struct (uint32 * uint32)>() }
                else Option.None
            let isCube =
                not isDepthStencil && target = 4u && width = height
                && (6UL * uint64 width * uint64 height * 4UL <= MaxResourceBytes)
            let storage =
                if target = 0u then
                    let s = createBuffer bytes bind
                    let allocBytes = if (bind &&& BindConstantBuffer) <> 0u then bytes + 4096UL else bytes
                    match s with Storage.Buffer b -> bufferSizes.[b] <- allocBytes | _ -> ()
                    s
                elif isDepthStencil then createDepthStencil width height
                elif isCube then createCube width
                else
                    let color = if isOpaque format then opaqueBlack else transparent
                    createTarget width height true color
            attach
                { Id = id; Target = target; Format = format; Bind = bind; Width = width; Height = height
                  Depth = depth; ArraySize = arraySize; NrSamples = nrSamples; Bytes = bytes
                  Storage = storage; Attachments = ref 0; IndexCache = indexCache; Initialized = ref (target = 0u || isCube)
                  CubeFaces = if isCube then Array.zeroCreate<byte[]> 6 else Array.empty })

    /// Write a box in the resource's format, ignoring X. A zero stride means tightly packed
    /// rows; data may end after the last row or after that row's padding.
    member _.TransferWrite
        (id: uint32, level: uint32, x: uint32, y: uint32, z: uint32, width: uint32, height: uint32, depth: uint32,
         stride: uint32, layerStride: uint32, data: byte[]) : Result<unit, string> =
        guarded (fun () ->
            let resource = find resources id
            check (not (isDepthStencilFormat resource.Format)) "Depth-stencil textures cannot be written"
            let maxZ = max 1u (if resource.Target = 3u then resource.Depth else resource.ArraySize)
            check (level <= 15u && z < maxZ && depth >= 1u && z + depth <= maxZ) "Invalid transfer level or layer"
            let isCube =
                resource.Target = 4u && resource.Width = resource.Height
                && (6UL * uint64 resource.Width * uint64 resource.Height * 4UL <= MaxResourceBytes)
            if level > 0u || (not isCube && z > 0u) then ()
            else
                check (width > 0u && height > 0u) "Transfer is empty"
                // Bounded even when most of the data is padding.
                check (uint64 stride <= MaxResourceBytes && uint64 layerStride <= MaxResourceBytes) "Transfer stride is too large"
                check (not (isNull data) && uint64 data.Length <= MaxResourceBytes) "Transfer data is missing or too large"
                check (uint64 x + uint64 width <= uint64 resource.Width && uint64 y + uint64 height <= uint64 resource.Height)
                    "Transfer exceeds the resource"
                let texel = match resource.Storage with Storage.Buffer _ -> 1UL | Storage.Target _ -> uint64 (formatBytesPerPixel resource.Format)
                let row = uint64 width * texel
                let pitch = if stride = 0u then row else uint64 stride
                check (pitch >= row && pitch % texel = 0UL) "Invalid transfer stride"
                // Height is at most MaxTextureExtent, so none of this can wrap.
                let needed = pitch * uint64 (height - 1u) + row
                check (layerStride = 0u || uint64 layerStride >= needed) "Invalid transfer layer stride"
                if isCube && depth > 1u then
                    let layerStep = if layerStride <> 0u then uint64 layerStride else pitch * uint64 height
                    let totalNeeded = layerStep * uint64 (depth - 1u) + needed
                    check (uint64 data.Length >= totalNeeded) "Transfer data has the wrong length"
                else
                    check (uint64 data.Length >= needed && uint64 data.Length <= pitch * uint64 height)
                        "Transfer data has the wrong length"
                flushIfUsingRange resource (uint64 x) (uint64 x + uint64 width)
                match resource.Storage with
                | Storage.Buffer buffer ->
                    leasedBuffers.Remove buffer |> ignore
                    let bytes = pack data pitch (int row) (int height)
                    match resource.IndexCache with
                    | Some cache ->
                        // Before the write, since one that fails may still have changed something.
                        cache.Last <- ValueNone
                        cache.Summaries16 <- [||]
                        cache.Summaries32 <- [||]
                        cache.Ranges.Clear()
                        if int x + bytes.Length <= cache.Shadow.Length then
                            Array.blit bytes 0 cache.Shadow (int x) bytes.Length
                        device.WriteBuffer(buffer, uint64 x, bytes)
                    | Option.None -> device.WriteBuffer(buffer, uint64 x, bytes)
                | Storage.Target(texture, _) when isCube ->
                    let layerStep = if layerStride <> 0u then uint64 layerStride else pitch * uint64 height
                    let faceLen = int (min (uint64 data.Length) (pitch * uint64 height))
                    for face = 0 to int depth - 1 do
                        let faceBytes =
                            if face = 0 && depth = 1u then data
                            else
                                let off = int (uint64 face * layerStep)
                                let len = min faceLen (data.Length - off)
                                let slice = Array.zeroCreate<byte> len
                                Array.blit data off slice 0 len
                                slice
                        let packed = packTexels resource.Format faceBytes pitch (int width) (int height)
                        let layerIdx = int (z + uint32 face)
                        if layerIdx >= 0 && layerIdx < resource.CubeFaces.Length then
                            let fullRow = int resource.Width * 4
                            let fullSize = fullRow * int resource.Height
                            if x = 0u && y = 0u && width = resource.Width && height = resource.Height && packed.Length = fullSize then
                                resource.CubeFaces.[layerIdx] <- packed
                            else
                                let dstFace =
                                    if isNull resource.CubeFaces.[layerIdx] || resource.CubeFaces.[layerIdx].Length <> fullSize then
                                        let a = Array.zeroCreate<byte> fullSize
                                        resource.CubeFaces.[layerIdx] <- a
                                        a
                                    else resource.CubeFaces.[layerIdx]
                                let copyRow = int width * 4
                                for r = 0 to int height - 1 do
                                    Array.blit packed (r * copyRow) dstFace ((int y + r) * fullRow + int x * 4) copyRow
                        writeTextureLayer texture (z + uint32 face) packed 0UL (width * 4u) x y width height
                    resource.Initialized := true
                | Storage.Target(texture, _) ->
                    let full = x = 0u && y = 0u && width = resource.Width && height = resource.Height
                    if not full then ensureTargetInitialized resource
                    writeTexture texture x y width height (packTexels resource.Format data pitch (int width) (int height))
                    resource.Initialized := true)

    /// Execute one command stream, all of it or, if any part is invalid, none of it.
    member this.Submit(words: uint32[]) : Result<unit, string> =
        this.SubmitTracked words |> resultMap (fun _ -> this.FlushQueued())

    /// Submit, returning the distinct IDs of the resources it cleared or drew to.
    /// Operations are coalesced across consecutive submits on the same context and
    /// flushed on resource hazards, context switches, readbacks, or presents.
    member internal _.SubmitTracked(words: uint32[]) : Result<uint32[], string> =
        guarded (fun () ->
            let next, staged = decode ensureDummyDepthSample resources session words
            if staged.Operations.Count > 0 then
                checkIndices staged.Operations
                if queuedOps.Count > 0 && queuedOps.Count + staged.Operations.Count > 512 then
                    flushQueued ()
                for op in staged.Operations do
                    match op with
                    | Operation.CopyCubeFace c ->
                        flushIfUsing c.Dst
                        if c.SrcFace >= 0 && c.SrcFace < c.Src.CubeFaces.Length && c.DstFace >= 0 && c.DstFace < c.Dst.CubeFaces.Length then
                            let raw = c.Src.CubeFaces.[c.SrcFace]
                            let expected = int (c.Dst.Width * c.Dst.Height * 4u)
                            if not (isNull raw) && raw.Length = expected then
                                let pixels =
                                    if not c.FlipY then raw
                                    else
                                        let flipped = Array.zeroCreate<byte> expected
                                        let row = int c.Dst.Width * 4
                                        let h = int c.Dst.Height
                                        for r = 0 to h - 1 do
                                            Array.blit raw (r * row) flipped ((h - 1 - r) * row) row
                                        flipped
                                c.Dst.CubeFaces.[c.DstFace] <- pixels
                                writeTextureLayer c.DstTexture (uint32 c.DstFace) pixels 0UL (c.Dst.Width * 4u) 0u 0u c.Dst.Width c.Dst.Height
                                c.Dst.Initialized := true
                    | _ ->
                        queuedOps.Add op
                        recordQueuedOp op
                for p in staged.Pipelines do queuedPipelines.Add p |> ignore
            session <- next
            if compiled.Count > 0 && queuedOps.Count = 0 then collect ()
            [| for target in staged.Targets -> target.Id |])

    /// The whole of a texture: tightly packed in its own format with X as 255, first row first.
    member _.Readback(id: uint32) : Result<byte[], string> = flushQueued (); useImage id false readPixels

    /// Readback through a GPU copy. Image-only backends cannot read a texture directly
    /// if it was written by the host after it was last rendered to.
    member internal _.ReadbackCopy(id: uint32) : Result<byte[], string> = flushQueued (); useImage id true readPixels

    /// Run f on the device texture of a resource, or on a GPU copy as for ReadbackCopy.
    /// It is RGBA8 whatever the resource's format. f must not keep the texture.
    member internal _.WithImage(id: uint32, copied: bool, f: GpuTexture -> 'T) : Result<'T, string> =
        flushQueued ()
        useImage id copied (fun _ texture -> f texture)

    /// Destroy a resource and unbind it everywhere in this context. Surfaces of it stay
    /// unusable even if the ID is used again. Peers that attached it keep it.
    member _.DestroyResource(id: uint32) : Result<unit, string> =
        guarded (fun () ->
            let resource = find resources id
            flushIfUsing resource
            session <- unbindResource resource session
            resources.Remove id |> ignore
            totalBytes <- totalBytes - resource.Bytes
            release resource)

    /// Destroy every GPU object of this context, but not the device or what peers attached.
    member _.Close() : unit =
        if not disposed then
            disposed <- true
            queuedOps.Clear()
            queuedPipelines.Clear()
            queuedBufRanges.Clear()
            queuedTexs.Clear()
            session <- emptySession
            removePipelines (fun _ -> true) // And with them every layout.
            destroyBlitObjects ()
            match dummyDepth with
            | ValueSome (tex, view) ->
                dummyDepth <- ValueNone
                try device.DestroyTextureView view finally device.DestroyTexture tex
            | ValueNone -> ()
            for shader in compiled do destroyModules shader
            compiled.Clear()
            for resource in resources.Values do release resource
            resources.Clear()
            totalBytes <- 0UL

    member this.Dispose() : unit = this.Close()

    interface IDisposable with
        member this.Dispose() = this.Close()
