module Rbt.Gpu.Frontends.Virgl

// A VirGL3D guest context rendered through IGpuDevice.
//
// Streams are fully decoded and validated by VirglState before any of them executes.
// Resources are initialized to zero when created, so nothing can read stale memory.
// Every submission is waited for, so host writes and destruction never race with it.
// Samplers and bind groups last for one submission, so none outlives what it refers to.

open System
open System.Collections.Generic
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

let private beginPass (encoder: IGpuCommandEncoder) view load color =
    let attachment: RenderPassColorAttachment =
        { View = view; LoadOp = load; StoreOp = StoreOp.Store; ClearValue = color }
    encoder.BeginRenderPass { ColorAttachments = [| attachment |]; DepthStencilAttachment = Option.None; Label = "virgl" }

let private clearView encoder view color = (beginPass encoder view LoadOp.Clear color).End()

/// Rows of a validated transfer without padding. Data that has none is returned as is:
/// padding between rows always makes it longer than the rows themselves.
let private pack (data: byte[]) (pitch: uint64) (row: int) (rows: int) : byte[] =
    if data.Length = row * rows then data
    else
        let packed = Array.zeroCreate<byte> (row * rows)
        for y in 0 .. rows - 1 do Array.Copy(data, int64 y * int64 pitch, packed, int64 y * int64 row, int64 row)
        packed

/// The size in bytes of a resource that a context supports, or raise Rejected.
let internal resourceBytes
    (target: uint32, format: uint32, bind: uint32, width: uint32, height: uint32, depth: uint32,
     arraySize: uint32, lastLevel: uint32, nrSamples: uint32, flags: uint32) : uint64 =
    check (depth = 1u && arraySize = 1u && lastLevel = 0u && nrSamples <= 1u && flags = 0u)
        "Layered, mipmapped, multisampled and flagged resources are not supported"
    check (width > 0u && height > 0u) "Resource is empty"
    let isBuffer = (target = 0u)
    if isBuffer then
        check (format = 64u && bind = 16u && height = 1u) "Unsupported buffer resource"
        check (uint64 width <= MaxBufferBytes) "Buffer is too large"
    else
        // VIRGL_BIND_RENDER_TARGET is 2 and VIRGL_BIND_SAMPLER_VIEW is 8.
        check (target = 2u && format = 67u && (bind = 2u || bind = 8u || bind = 10u)) "Unsupported texture resource"
        check (width <= MaxTextureExtent && height <= MaxTextureExtent) "Texture is too large"
    let bytes = if isBuffer then uint64 width else uint64 width * uint64 height * 4UL
    check (bytes <= MaxResourceBytes) "Resource is too large"
    bytes

/// Always a render attachment, since that is how it is zeroed, and always copyable.
let private imageDescriptor (width: uint32) (height: uint32) (sampled: bool) : TextureDescriptor =
    let usage =
        TextureUsage.RenderAttachment ||| TextureUsage.CopySrc ||| TextureUsage.CopyDst
        ||| (if sampled then TextureUsage.TextureBinding else TextureUsage.None)
    { Width = width; Height = height; DepthOrArrayLayers = 1u; MipLevelCount = 1u
      Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm; Usage = usage; Label = "virgl-target" }

/// One guest context. IDs and object handles are private to it. Invalid guest input
/// returns Error and changes nothing; device exceptions propagate. The caller owns the
/// device and must dispose this first. Neither may be used concurrently.
[<Sealed>]
type Context(device: IGpuDevice) =
    do if isNull (box device) then nullArg "device"

    let resources = Dictionary<uint32, Resource>()
    let pipelines = Dictionary<PipelineKey, GpuRenderPipeline>()
    /// Shaders that have at least one module.
    let compiled = HashSet<Shader>()
    /// Set 0 of every sampled pipeline. Created when first used and kept until disposal.
    let mutable sampleLayout: GpuBindGroupLayout voption = ValueNone
    // Used while a stream executes, and empty between streams.
    let samplers = Dictionary<SamplerDescriptor, GpuSampler>()
    let groups = Dictionary<Sample, GpuBindGroup>()
    /// Textures already prepared for the current render pass.
    let prepared = HashSet<GpuTexture>()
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

    let createBuffer (size: uint64) =
        let buffer =
            device.CreateBuffer { Size = size; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "virgl-buffer" }
        orUndo (fun () -> device.DestroyBuffer buffer) (fun () ->
            let zeros = Array.zeroCreate<byte> (int (min size ZeroChunk))
            for offset in 0UL .. ZeroChunk .. size - 1UL do
                let left = size - offset
                device.WriteBuffer(buffer, offset, (if left >= uint64 zeros.Length then zeros else Array.zeroCreate (int left)))
            Storage.Buffer buffer)

    let createTarget (width: uint32) (height: uint32) (sampled: bool) =
        let texture = device.CreateTexture(imageDescriptor width height sampled)
        orUndo (fun () -> device.DestroyTexture texture) (fun () ->
            let description: TextureViewDescriptor =
                { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u }
            let view = device.CreateTextureView(texture, description)
            orUndo (fun () -> device.DestroyTextureView view) (fun () ->
                submit (fun encoder -> clearView encoder view transparent)
                Storage.Target(texture, view)))

    let destroyStorage storage =
        match storage with
        | Storage.Buffer buffer -> device.DestroyBuffer buffer
        | Storage.Target(texture, view) ->
            device.DestroyTextureView view
            device.DestroyTexture texture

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
        pixels

    // --- pipelines ---

    let destroyModules (shader: Shader) =
        for i in 0 .. shader.Modules.Length - 1 do
            match shader.Modules[i] with
            | ValueSome shaderModule ->
                shader.Modules[i] <- ValueNone
                device.DestroyShaderModule shaderModule
            | ValueNone -> ()

    let removePipelines (unwanted: PipelineKey -> bool) =
        for key in pipelines.Keys |> Seq.filter unwanted |> Seq.toArray do
            let pipeline = pipelines[key]
            pipelines.Remove key |> ignore
            device.DestroyRenderPipeline pipeline

    /// Destroy pipelines and modules of shaders the session no longer has.
    let collect () =
        let live = liveShaders session
        removePipelines (fun key -> not (live.Contains key.Vertex && live.Contains key.Fragment))
        for shader in compiled |> Seq.filter (live.Contains >> not) |> Seq.toArray do
            compiled.Remove shader |> ignore
            destroyModules shader

    let shaderModule (shader: Shader) kernel =
        match shader.Modules[kernel] with
        | ValueSome existing -> existing
        | ValueNone ->
            let description: ShaderModuleDescriptor =
                { Source = ShaderModuleSource.IrKernel(shader.Kernels[kernel]); Label = "virgl-shader" }
            let created = accept (device.CreateShaderModule description)
            shader.Modules[kernel] <- ValueSome created
            compiled.Add shader |> ignore
            created

    let getSampleLayout () =
        match sampleLayout with
        | ValueSome existing -> existing
        | ValueNone ->
            let entry: BindGroupLayoutEntry =
                { Binding = 0u; Visibility = ShaderStage.Fragment; Type = BindingType.CombinedImageSampler }
            let description: BindGroupLayoutDescriptor = { Entries = [| entry |]; Label = "virgl-sample-layout" }
            let created = device.CreateBindGroupLayout description
            sampleLayout <- ValueSome created
            created

    let createPipeline (key: PipelineKey) =
        let target: ColorTargetState = { Format = TextureFormat.RGBA8Unorm; Blend = key.Blend; WriteMask = key.Mask }
        let vertex = shaderModule key.Vertex key.Kernel
        let fragment = shaderModule key.Fragment 0
        let description: RenderPipelineDescriptor =
            { BindGroupLayouts = (if key.Sampled then [| getSampleLayout () |] else [||])
              VertexShader = vertex
              VertexEntryPoint = key.Vertex.Kernels[key.Kernel].Name
              VertexBuffers = key.Layouts
              FragmentShader = Some fragment
              FragmentEntryPoint = key.Fragment.Kernels[0].Name
              Targets = [| target |]
              Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
              DepthStencil = Option.None
              Label = "virgl-pipeline" }
        pipelines.Add(key, accept (device.CreateRenderPipeline description))

    // --- samples ---

    let stageSampler (description: SamplerDescriptor) =
        match samplers.TryGetValue description with
        | true, existing -> existing
        | _ ->
            let created = device.CreateSampler description
            samplers.Add(description, created)
            created

    /// Create one bind group for each distinct sample, and one sampler for each distinct descriptor.
    let stageSamples (operations: ResizeArray<Operation>) =
        for operation in operations do
            match operation with
            | Operation.Draw { Sample = ValueSome sample } when not (groups.ContainsKey sample) ->
                let binding = BindGroupResource.CombinedImageSamplerBinding(sample.View, stageSampler sample.Sampler)
                let entry: BindGroupEntry = { Binding = 0u; Resource = binding }
                let description: BindGroupDescriptor =
                    { Layout = getSampleLayout (); Entries = [| entry |]; Label = "virgl-sample" }
                groups.Add(sample, device.CreateBindGroup description)
            | _ -> ()

    /// Destroy whatever was staged, groups before the samplers they use.
    let releaseSamples () =
        try
            try for group in groups.Values do device.DestroyBindGroup group
            finally groups.Clear()
        finally
            try for sampler in samplers.Values do device.DestroySampler sampler
            finally samplers.Clear()

    // --- execution ---

    /// Prepare each distinct texture that the draws of the pass starting here sample.
    /// This must be recorded before the pass begins.
    let prepareSamples (encoder: IGpuCommandEncoder) (operations: ResizeArray<Operation>) start (target: GpuTextureView) =
        prepared.Clear()
        let mutable at = start
        let mutable scanning = true
        while scanning do
            match operations[at] with
            | Operation.Draw call when call.Target = target ->
                match call.Sample with
                | ValueSome sample -> if prepared.Add sample.Texture then encoder.PrepareSampledTexture sample.Texture
                | ValueNone -> ()
                at <- at + 1
                scanning <- at < operations.Count
            | _ -> scanning <- false

    let drawInto (pass: IGpuRenderPass) (call: DrawCall) =
        let area = call.Area
        pass.SetPipeline(pipelines[call.Pipeline])
        match call.Sample with
        | ValueSome sample -> pass.SetBindGroup(0u, groups[sample])
        | ValueNone -> ()
        pass.SetViewport(area.X, area.Y, area.W, area.H, area.Near, area.Far)
        call.Buffers |> Array.iteri (fun slot (struct (buffer, offset)) -> pass.SetVertexBuffer(uint32 slot, buffer, offset))
        pass.Draw(call.Count, 1u, call.First, 0u)

    /// Consecutive draws to one target share a pass.
    let record (operations: ResizeArray<Operation>) (encoder: IGpuCommandEncoder) =
        let mutable at = 0
        while at < operations.Count do
            match operations[at] with
            | Operation.Clear(view, color) ->
                clearView encoder view color
                at <- at + 1
            | Operation.Draw first ->
                prepareSamples encoder operations at first.Target
                let pass = beginPass encoder first.Target LoadOp.Load transparent
                let mutable drawing = true
                while drawing do
                    match operations[at] with
                    | Operation.Draw call when call.Target = first.Target ->
                        drawInto pass call
                        at <- at + 1
                        drawing <- at < operations.Count
                    | _ -> drawing <- false
                pass.End()

    let execute (staged: Staged) =
        if staged.Operations.Count > 0 then
            let missing = staged.Pipelines |> Seq.filter (pipelines.ContainsKey >> not) |> Seq.toArray
            if pipelines.Count + missing.Length > MaxPipelines then removePipelines (staged.Pipelines.Contains >> not)
            for key in missing do createPipeline key
            try
                stageSamples staged.Operations
                submit (record staged.Operations)
            finally
                releaseSamples ()

    /// Create a zeroed resource: a byte buffer for vertices, or an RGBA8 texture that is
    /// bound as a render target, a sampler view or both.
    member _.CreateResource
        (id: uint32, target: uint32, format: uint32, bind: uint32, width: uint32, height: uint32, depth: uint32,
         arraySize: uint32, lastLevel: uint32, nrSamples: uint32, flags: uint32) : Result<unit, string> =
        guarded (fun () ->
            check (id <> 0u && not (resources.ContainsKey id)) "Resource ID is zero or in use"
            check (resources.Count < MaxResources) "Too many resources"
            let bytes =
                resourceBytes (target, format, bind, width, height, depth, arraySize, lastLevel, nrSamples, flags)
            check (bytes <= MaxTotalBytes - totalBytes) "Resource memory limit exceeded"
            let storage = if target = 0u then createBuffer bytes else createTarget width height ((bind &&& 8u) <> 0u)
            let resource: Resource =
                { Id = id; Bind = bind; Width = width; Height = height; Bytes = bytes; Storage = storage }
            resources.Add(id, resource)
            totalBytes <- totalBytes + bytes)

    /// Write a box. A zero stride means tightly packed rows; data may end after the last
    /// row or after that row's padding.
    member _.TransferWrite
        (id: uint32, level: uint32, x: uint32, y: uint32, z: uint32, width: uint32, height: uint32, depth: uint32,
         stride: uint32, layerStride: uint32, data: byte[]) : Result<unit, string> =
        guarded (fun () ->
            let resource = find resources id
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
            let packed = pack data pitch (int row) (int height)
            match resource.Storage with
            | Storage.Buffer buffer -> device.WriteBuffer(buffer, uint64 x, packed)
            | Storage.Target(texture, _) -> writeTexture texture x y width height packed)

    /// Execute one command stream, all of it or, if any part is invalid, none of it.
    member this.Submit(words: uint32[]) : Result<unit, string> = this.SubmitTracked words |> Result.map ignore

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

    /// The whole of a texture: tightly packed RGBA8, first row first.
    member _.Readback(id: uint32) : Result<byte[], string> = useImage id false readPixels

    /// Readback through a GPU copy. Image-only backends cannot read a texture directly
    /// if it was written by the host after it was last rendered to.
    member internal _.ReadbackCopy(id: uint32) : Result<byte[], string> = useImage id true readPixels

    /// Run f on the device texture of a resource, or on a GPU copy as for ReadbackCopy.
    /// f must not keep the texture.
    member internal _.WithImage(id: uint32, copied: bool, f: GpuTexture -> 'T) : Result<'T, string> =
        useImage id copied (fun _ texture -> f texture)

    /// Destroy a resource and unbind it everywhere. Surfaces of it stay unusable even if
    /// the ID is used again.
    member _.DestroyResource(id: uint32) : Result<unit, string> =
        guarded (fun () ->
            let resource = find resources id
            session <- unbindResource resource session
            resources.Remove id |> ignore
            totalBytes <- totalBytes - resource.Bytes
            destroyStorage resource.Storage)

    /// Destroy every GPU object of this context, but not the device.
    member _.Dispose() : unit =
        if not disposed then
            disposed <- true
            session <- emptySession
            removePipelines (fun _ -> true)
            sampleLayout |> ValueOption.iter device.DestroyBindGroupLayout
            sampleLayout <- ValueNone
            for shader in compiled do destroyModules shader
            compiled.Clear()
            for resource in resources.Values do destroyStorage resource.Storage
            resources.Clear()
            totalBytes <- 0UL

    interface IDisposable with
        member this.Dispose() = this.Dispose()
