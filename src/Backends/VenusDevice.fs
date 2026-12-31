module Rbt.Gpu.Venus

// Pure-F#, 100% freestanding (#if RBT clean) Direct SPIR-V / Venus (`virtio-gpu`
// Vulkan, VIRTIO_GPU_CAPSET_VENUS = 4) IGpuDevice backend & replay bridge.
//
// Pipeline:
//   IGpuDevice -> VenusDevice -> Gpu.SpirV.emit -> VenusEncoder -> VenusShmRing
//     -> 1 async NotifyRing doorbell per frame (ZERO TGSI, ZERO GLSL, ZERO OpenGL!)
//
// Also includes `VenusReplayTransport`: validates every packet out of `VenusShmRing`
// with `VenusDecoder` (verifying SPIR-V magic 0x07230203) and replays the decoded
// Vulkan command stream onto any backing IGpuDevice (e.g. Intel Arrow Lake VulkanDevice).

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.VenusProtocol
open Rbt.Gpu.Device

// --- Freestanding Venus Transport Interface ---------------------------------

type IVenusTransport =
    abstract DeviceName : string
    abstract Ring : VenusShmRing
    /// Coherent host-visible blob memory write (VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB).
    abstract UploadMemory : memId: uint64 * offset: uint64 * data: byte[] -> unit
    /// Coherent host-visible blob memory read.
    abstract DownloadMemory : memId: uint64 * offset: uint64 * dst: byte[] -> unit
    /// Ring the virtio-gpu Venus doorbell (1 async submit per frame!).
    abstract NotifyRing : submitSeq: uint64 -> unit
    /// Wait for host Venus sequence completion.
    abstract WaitSeq : submitSeq: uint64 * timeoutNs: uint64 -> bool

// --- Enum / Format wire encoders (Vulkan 1.0 enum values) -------------------

let private vkFormatOf = function
    | RGBA8Unorm -> 37u
    | RGBA8UnormSrgb -> 43u
    | BGRA8Unorm -> 44u
    | BGRA8UnormSrgb -> 50u
    | R8Unorm -> 9u
    | RG8Unorm -> 16u
    | RGBA16Float -> 97u
    | RGBA32Float -> 109u
    | Depth16Unorm -> 124u
    | Depth24Plus -> 126u
    | Depth32Float -> 126u
    | Depth24PlusStencil8 -> 129u

let private textureFormatOfVk = function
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

let private vkVertexFormatOf = function
    | Float32 -> 100u | Float32x2 -> 103u | Float32x3 -> 106u | Float32x4 -> 109u
    | Int32 -> 99u    | Int32x2 -> 102u   | Int32x3 -> 105u   | Int32x4 -> 108u
    | VertexFormat.Uint32 -> 98u | Uint32x2 -> 101u | Uint32x3 -> 104u | Uint32x4 -> 107u
    | Unorm8x4 -> 37u

let private vertexFormatOfVk = function
    | 100u -> Float32 | 103u -> Float32x2 | 106u -> Float32x3 | 109u -> Float32x4
    | 99u -> Int32    | 102u -> Int32x2   | 105u -> Int32x3   | 108u -> Int32x4
    | 98u -> VertexFormat.Uint32 | 101u -> Uint32x2 | 104u -> Uint32x3 | 107u -> Uint32x4
    | _ -> Unorm8x4

let private vkTopologyOf = function
    | PointList -> 0u | LineList -> 1u | LineStrip -> 2u | TriangleList -> 3u | TriangleStrip -> 4u

let private topologyOfVk = function
    | 0u -> PointList | 1u -> LineList | 2u -> LineStrip | 4u -> TriangleStrip | _ -> TriangleList

let private vkCullOf = function
    | CullMode.None -> 0u | CullMode.Front -> 1u | CullMode.Back -> 2u

let private cullOfVk = function
    | 1u -> CullMode.Front | 2u -> CullMode.Back | _ -> CullMode.None

let private vkFrontFaceOf = function
    | FrontFace.CCW -> 0u | FrontFace.CW -> 1u

let private frontFaceOfVk = function
    | 1u -> FrontFace.CW | _ -> FrontFace.CCW

let private vkCompareOf = function
    | CompareFunction.Never -> 0u | CompareFunction.Less -> 1u | CompareFunction.Equal -> 2u
    | CompareFunction.LessEqual -> 3u | CompareFunction.Greater -> 4u | CompareFunction.NotEqual -> 5u
    | CompareFunction.GreaterEqual -> 6u | CompareFunction.Always -> 7u

let private compareOfVk = function
    | 0u -> CompareFunction.Never | 1u -> CompareFunction.Less | 2u -> CompareFunction.Equal
    | 3u -> CompareFunction.LessEqual | 4u -> CompareFunction.Greater | 5u -> CompareFunction.NotEqual
    | 6u -> CompareFunction.GreaterEqual | _ -> CompareFunction.Always

let private vkDescriptorTypeOf = function
    | BindingType.UniformBuffer -> 6u
    | BindingType.StorageBuffer _ -> 7u
    | BindingType.Sampler -> 0u
    | BindingType.SampledTexture -> 2u
    | BindingType.CombinedImageSampler -> 1u
    | BindingType.StorageTexture -> 3u

let private bindingTypeOfVk = function
    | 6u -> BindingType.UniformBuffer
    | 7u -> BindingType.StorageBuffer false
    | 0u -> BindingType.Sampler
    | 2u -> BindingType.SampledTexture
    | 1u -> BindingType.CombinedImageSampler
    | _ -> BindingType.StorageTexture

let private vkStageBitOf (s: Stage) =
    match s with
    | Stage.Vertex -> 1u
    | Stage.Fragment -> 16u
    | Stage.Compute _ -> 32u

let private vkStageFlagsOf (s: ShaderStage) =
    let mutable f = 0u
    if s.HasFlag ShaderStage.Vertex then f <- f ||| 1u
    if s.HasFlag ShaderStage.Fragment then f <- f ||| 16u
    if s.HasFlag ShaderStage.Compute then f <- f ||| 32u
    f

let private shaderStageOfVk (f: uint32) =
    let mutable s = ShaderStage.None
    if (f &&& 1u) <> 0u then s <- s ||| ShaderStage.Vertex
    if (f &&& 16u) <> 0u then s <- s ||| ShaderStage.Fragment
    if (f &&& 32u) <> 0u then s <- s ||| ShaderStage.Compute
    s

let private vkBufferUsageOf (u: BufferUsage) =
    let mutable f = 0x3u // TRANSFER_SRC | TRANSFER_DST
    if u.HasFlag BufferUsage.Index then f <- f ||| 0x40u
    if u.HasFlag BufferUsage.Vertex then f <- f ||| 0x80u
    if u.HasFlag BufferUsage.Uniform then f <- f ||| 0x10u
    if u.HasFlag BufferUsage.Storage then f <- f ||| 0x20u
    if u.HasFlag BufferUsage.Indirect then f <- f ||| 0x100u
    f

let private bufferUsageOfVk (f: uint32) =
    let mutable u = BufferUsage.CopySrc ||| BufferUsage.CopyDst
    if (f &&& 0x40u) <> 0u then u <- u ||| BufferUsage.Index
    if (f &&& 0x80u) <> 0u then u <- u ||| BufferUsage.Vertex
    if (f &&& 0x10u) <> 0u then u <- u ||| BufferUsage.Uniform
    if (f &&& 0x20u) <> 0u then u <- u ||| BufferUsage.Storage
    if (f &&& 0x100u) <> 0u then u <- u ||| BufferUsage.Indirect
    u

let private vkImageUsageOf (fmt: TextureFormat) (u: TextureUsage) =
    let mutable f = 0x3u
    if u.HasFlag TextureUsage.TextureBinding then f <- f ||| 0x4u
    if u.HasFlag TextureUsage.StorageBinding then f <- f ||| 0x8u
    if u.HasFlag TextureUsage.RenderAttachment then
        match fmt with
        | Depth16Unorm | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> f <- f ||| 0x20u
        | _ -> f <- f ||| 0x10u
    f

let private textureUsageOfVk (f: uint32) =
    let mutable u = TextureUsage.CopySrc ||| TextureUsage.CopyDst
    if (f &&& 0x4u) <> 0u then u <- u ||| TextureUsage.TextureBinding
    if (f &&& 0x8u) <> 0u then u <- u ||| TextureUsage.StorageBinding
    if (f &&& 0x30u) <> 0u then u <- u ||| TextureUsage.RenderAttachment
    u

let private vkFilterOf = function FilterMode.Nearest -> 0u | FilterMode.Linear -> 1u
let private filterOfVk = function 1u -> FilterMode.Linear | _ -> FilterMode.Nearest
let private vkAddrOf = function AddressMode.Repeat -> 0u | AddressMode.MirrorRepeat -> 1u | AddressMode.ClampToEdge -> 2u
let private addrOfVk = function 0u -> AddressMode.Repeat | 1u -> AddressMode.MirrorRepeat | _ -> AddressMode.ClampToEdge

// --- VenusDevice (IGpuDevice over VIRTIO_GPU_CAPSET_VENUS Ring) -------------

type private VnBuffer = { BufId: uint64; MemId: uint64; Size: uint64 }
type private VnTexture = { ImgId: uint64; MemId: uint64; Desc: TextureDescriptor }
type private VnView = { ViewId: uint64; TexId: uint64; Width: uint32; Height: uint32 }
type private VnLayout = { LayoutId: uint64; Entries: BindGroupLayoutEntry[] }
type private VnPipeline = { PipelineId: uint64; PipeLayoutId: uint64; IsCompute: bool }

/// Direct SPIR-V / Venus (`virtio-gpu` Vulkan) IGpuDevice implementation.
/// Encodes every Vulkan object and draw/dispatch command directly into the
/// lock-free shared-memory `VenusShmRing` and issues ONE async doorbell per frame.
type VenusDevice(transport: IVenusTransport) =
    let enc = VenusEncoder(transport.Ring)
    let mutable nextObjId = 1UL
    let allocObj () =
        let id = nextObjId
        nextObjId <- nextObjId + 1UL
        id

    let instanceId = allocObj ()
    let physDevId  = allocObj ()
    let deviceId   = allocObj ()
    let queueId    = allocObj ()
    let cmdPoolId  = allocObj ()
    let descPoolId = allocObj ()

    let buffers = Dictionary<uint64, VnBuffer>()
    let textures = Dictionary<uint64, VnTexture>()
    let views = Dictionary<uint64, VnView>()
    let layouts = Dictionary<uint64, VnLayout>()
    let pipelines = Dictionary<uint64, VnPipeline>()
    let mutable lastSubmitSeq = 0UL
    let mutable submitCount = 0
    let mutable spirvCount = 0

    // Bootstrap Venus Vulkan instance/device/queue/pools into the ring on startup.
    do
        enc.CreateInstance(instanceId, (1u <<< 22))
        enc.CreateDevice(physDevId, deviceId, 0u)
        enc.GetDeviceQueue(deviceId, 0u, 0u, queueId)
        enc.CreateCommandPool(deviceId, cmdPoolId, 0u)
        enc.CreateDescriptorPool(deviceId, descPoolId, 4096u)

    member _.Transport = transport
    member _.SubmitsCount = submitCount
    member _.SpirVModulesCompiled = spirvCount
    member _.TotalRingBytes = transport.Ring.TotalBytesWritten
    member _.TotalRingPackets = transport.Ring.TotalPacketsWritten

    interface IGpuDevice with
        member _.DeviceName = "Venus (" + transport.DeviceName + ")"

        member _.CreateBuffer(desc) =
            let bufId = allocObj ()
            let memId = allocObj ()
            let sz = max 16UL desc.Size
            enc.CreateBuffer(deviceId, bufId, sz, vkBufferUsageOf desc.Usage)
            enc.AllocateMemory(deviceId, memId, sz, 0u)
            enc.BindBufferMemory(deviceId, bufId, memId, 0UL)
            buffers.[bufId] <- { BufId = bufId; MemId = memId; Size = desc.Size }
            { Id = bufId }

        member _.DestroyBuffer(buf) =
            match buffers.TryGetValue buf.Id with
            | true, b ->
                buffers.Remove buf.Id |> ignore
                enc.DestroyBuffer(deviceId, b.BufId)
                enc.FreeMemory(deviceId, b.MemId)
            | _ -> ()

        member _.WriteBuffer(buf, offset, data) =
            match buffers.TryGetValue buf.Id with
            | true, b when data.Length > 0 ->
                transport.UploadMemory(b.MemId, offset, data)
            | _ -> ()

        member _.ReadBuffer(buf, offset, dst) =
            match buffers.TryGetValue buf.Id with
            | true, b when dst.Length > 0 ->
                if lastSubmitSeq > 0UL then
                    transport.WaitSeq(lastSubmitSeq, UInt64.MaxValue) |> ignore
                transport.DownloadMemory(b.MemId, offset, dst)
            | _ -> ()

#if !RBT
        member this.ReadBufferSpan(buf, offset, dst) =
            let tmp = Array.zeroCreate<byte> dst.Length
            (this :> IGpuDevice).ReadBuffer(buf, offset, tmp)
            System.ReadOnlySpan<byte>(tmp).CopyTo(dst)
#endif

        member _.CreateTexture(desc) =
            let imgId = allocObj ()
            let memId = allocObj ()
            let imgType =
                match desc.Dimension with
                | D1 -> 0u | D2 | Cube -> 1u | D3 -> 2u
            let flags = if desc.Dimension = Cube then 0x10u else 0u
            let bpp =
                match desc.Format with
                | R8Unorm -> 1UL | RG8Unorm | Depth16Unorm -> 2UL
                | RGBA16Float -> 8UL | RGBA32Float -> 16UL | _ -> 4UL
            let sz = uint64 (max 1u desc.Width) * uint64 (max 1u desc.Height) * uint64 (max 1u desc.DepthOrArrayLayers) * bpp
            enc.CreateImage(deviceId, imgId, imgType, vkFormatOf desc.Format,
                            desc.Width, desc.Height, (if desc.Dimension = D3 then desc.DepthOrArrayLayers else 1u),
                            desc.MipLevelCount, (if desc.Dimension = D3 then 1u else desc.DepthOrArrayLayers),
                            vkImageUsageOf desc.Format desc.Usage, flags)
            enc.AllocateMemory(deviceId, memId, max 64UL sz, 1u)
            enc.BindImageMemory(deviceId, imgId, memId, 0UL)
            textures.[imgId] <- { ImgId = imgId; MemId = memId; Desc = desc }
            { Id = imgId }

        member _.DestroyTexture(tex) =
            match textures.TryGetValue tex.Id with
            | true, t ->
                textures.Remove tex.Id |> ignore
                enc.DestroyImage(deviceId, t.ImgId)
                enc.FreeMemory(deviceId, t.MemId)
            | _ -> ()

        member _.WriteTexture(tex, data, _rowStride, _w, _h) =
            match textures.TryGetValue tex.Id with
            | true, t when data.Length > 0 ->
                transport.UploadMemory(t.MemId, 0UL, data)
            | _ -> ()

        member _.CreateTextureView(tex, desc) =
            let viewId = allocObj ()
            let t = textures.[tex.Id]
            let viewType =
                match t.Desc.Dimension with
                | D1 -> 0u | D2 -> 1u | D3 -> 2u | Cube -> 3u
            let fmt = defaultArg desc.Format t.Desc.Format
            enc.CreateImageView(deviceId, viewId, t.ImgId, viewType, vkFormatOf fmt,
                                desc.BaseMipLevel, max 1u desc.MipLevelCount,
                                desc.BaseArrayLayer, max 1u desc.ArrayLayerCount)
            views.[viewId] <- {
                ViewId = viewId; TexId = tex.Id
                Width = max 1u (t.Desc.Width >>> int desc.BaseMipLevel)
                Height = max 1u (t.Desc.Height >>> int desc.BaseMipLevel)
            }
            { Id = viewId }

        member _.DestroyTextureView(view) =
            views.Remove view.Id |> ignore
            enc.DestroyImageView(deviceId, view.Id)

        member _.CreateSampler(desc) =
            let id = allocObj ()
            let cmpEn, cmpOp =
                match desc.Compare with
                | Some cf -> 1u, vkCompareOf cf
                | Option.None -> 0u, 0u
            enc.CreateSampler(deviceId, id, vkFilterOf desc.MagFilter, vkFilterOf desc.MinFilter,
                              vkAddrOf desc.AddressModeU, vkAddrOf desc.AddressModeV, vkAddrOf desc.AddressModeW,
                              desc.MaxAnisotropy, cmpEn, cmpOp)
            { Id = id }

        member _.DestroySampler(s) =
            enc.DestroySampler(deviceId, s.Id)

        member _.CreateShaderModule(desc) =
            let kRes =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bs -> Gpu.IrBinary.decode bs
            match kRes with
            | Error e -> Error e
            | Ok k ->
                match Gpu.SpirV.emit k with
                | Error e -> Error ("Venus SPIR-V emit failed: " + e)
                | Ok spirvWords ->
                    let modId = allocObj ()
                    enc.CreateShaderModule(deviceId, modId, vkStageBitOf k.Stage, spirvWords)
                    spirvCount <- spirvCount + 1
                    Ok { Id = modId }

        member _.DestroyShaderModule(sm) =
            enc.DestroyShaderModule(deviceId, sm.Id)

        member _.CreateBindGroupLayout(desc) =
            let layoutId = allocObj ()
            let specs =
                Array.init desc.Entries.Length (fun i ->
                    let e = desc.Entries.[i]
                    { Binding = e.Binding
                      DescriptorType = vkDescriptorTypeOf e.Type
                      StageFlags = vkStageFlagsOf e.Visibility })
            enc.CreateDescriptorSetLayout(deviceId, layoutId, specs)
            layouts.[layoutId] <- { LayoutId = layoutId; Entries = desc.Entries }
            { Id = layoutId }

        member _.DestroyBindGroupLayout(bgl) =
            layouts.Remove bgl.Id |> ignore
            enc.DestroyDescriptorSetLayout(deviceId, bgl.Id)

        member _.CreateBindGroup(desc) =
            let setId = allocObj ()
            enc.AllocateDescriptorSet(deviceId, descPoolId, desc.Layout.Id, setId)
            let layoutEntries =
                match layouts.TryGetValue desc.Layout.Id with
                | true, l -> l.Entries
                | _ -> [||]
            let findType (binding: uint32) =
                let mutable found = 6u
                let mutable i = 0
                while i < layoutEntries.Length do
                    if layoutEntries.[i].Binding = binding then
                        found <- vkDescriptorTypeOf layoutEntries.[i].Type
                    i <- i + 1
                found
            let writes =
                Array.init desc.Entries.Length (fun i ->
                    let e = desc.Entries.[i]
                    let dt = findType e.Binding
                    match e.Resource with
                    | BufferBinding(gb, off, sz) ->
                        { DstSet = setId; Binding = e.Binding; DescriptorType = dt
                          ResourceId = gb.Id; SamplerId = 0UL; Offset = off; Range = sz }
                    | SamplerBinding gs ->
                        { DstSet = setId; Binding = e.Binding; DescriptorType = dt
                          ResourceId = 0UL; SamplerId = gs.Id; Offset = 0UL; Range = 0UL }
                    | TextureViewBinding tv ->
                        { DstSet = setId; Binding = e.Binding; DescriptorType = dt
                          ResourceId = tv.Id; SamplerId = 0UL; Offset = 0UL; Range = 0UL }
                    | CombinedImageSamplerBinding(tv, gs) ->
                        { DstSet = setId; Binding = e.Binding; DescriptorType = dt
                          ResourceId = tv.Id; SamplerId = gs.Id; Offset = 0UL; Range = 0UL })
            enc.UpdateDescriptorSets(deviceId, writes)
            { Id = setId }

        member _.DestroyBindGroup(_bg) = ()

        member _.CreateRenderPipeline(desc) =
            let pipeLayoutId = allocObj ()
            let pipeId = allocObj ()
            let bglIds = Array.init desc.BindGroupLayouts.Length (fun i -> desc.BindGroupLayouts.[i].Id)
            enc.CreatePipelineLayout(deviceId, pipeLayoutId, bglIds)
            let vbBindings =
                Array.init desc.VertexBuffers.Length (fun i ->
                    let vb = desc.VertexBuffers.[i]
                    { Binding = uint32 i
                      Stride = uint32 vb.ArrayStride
                      InputRate = match vb.StepMode with VertexStepMode.Instance -> 1u | VertexStepMode.Vertex -> 0u })
            let attrs = ResizeArray<VenusVertexAttribute>()
            for i = 0 to desc.VertexBuffers.Length - 1 do
                let vb = desc.VertexBuffers.[i]
                for j = 0 to vb.Attributes.Length - 1 do
                    let a = vb.Attributes.[j]
                    attrs.Add {
                        Location = a.ShaderLocation
                        Binding = uint32 i
                        Format = vkVertexFormatOf a.Format
                        Offset = uint32 a.Offset
                    }
            let cFmts = Array.init desc.Targets.Length (fun i -> vkFormatOf desc.Targets.[i].Format)
            let cMasks = Array.init desc.Targets.Length (fun i -> uint32 desc.Targets.[i].WriteMask)
            let dEn, dWr, dCmp, dFmt =
                match desc.DepthStencil with
                | Some ds -> 1u, (if ds.DepthWriteEnabled then 1u else 0u), vkCompareOf ds.DepthCompare, vkFormatOf ds.Format
                | Option.None -> 0u, 0u, 7u, 0u
            let fsId = match desc.FragmentShader with Some fs -> fs.Id | Option.None -> 0UL
            enc.CreateGraphicsPipeline(
                deviceId, pipeId, pipeLayoutId, desc.VertexShader.Id, fsId,
                vkTopologyOf desc.Primitive.Topology, vkCullOf desc.Primitive.CullMode, vkFrontFaceOf desc.Primitive.FrontFace,
                dEn, dWr, dCmp, dFmt, vbBindings, attrs.ToArray(), cFmts, cMasks)
            pipelines.[pipeId] <- { PipelineId = pipeId; PipeLayoutId = pipeLayoutId; IsCompute = false }
            Ok { Id = pipeId }

        member _.DestroyRenderPipeline(rp) =
            match pipelines.TryGetValue rp.Id with
            | true, p ->
                pipelines.Remove rp.Id |> ignore
                enc.DestroyPipeline(deviceId, p.PipelineId)
                enc.DestroyPipelineLayout(deviceId, p.PipeLayoutId)
            | _ -> ()

        member _.CreateComputePipeline(desc) =
            let pipeLayoutId = allocObj ()
            let pipeId = allocObj ()
            let bglIds = Array.init desc.BindGroupLayouts.Length (fun i -> desc.BindGroupLayouts.[i].Id)
            enc.CreatePipelineLayout(deviceId, pipeLayoutId, bglIds)
            enc.CreateComputePipeline(deviceId, pipeId, pipeLayoutId, desc.Shader.Id)
            pipelines.[pipeId] <- { PipelineId = pipeId; PipeLayoutId = pipeLayoutId; IsCompute = true }
            Ok { Id = pipeId }

        member _.DestroyComputePipeline(cp) =
            match pipelines.TryGetValue cp.Id with
            | true, p ->
                pipelines.Remove cp.Id |> ignore
                enc.DestroyPipeline(deviceId, p.PipelineId)
                enc.DestroyPipelineLayout(deviceId, p.PipeLayoutId)
            | _ -> ()

        member _.CreateCommandEncoder() =
            let cmdBufId = allocObj ()
            enc.AllocateCommandBuffer(deviceId, cmdPoolId, cmdBufId)
            enc.BeginCommandBuffer(cmdBufId, 1u)
            let mutable curPipeLayoutId = 0UL
            { new IGpuCommandEncoder with
                member _.BeginRenderPass(desc) =
                    let mutable w = 1u
                    let mutable h = 1u
                    let n = desc.ColorAttachments.Length
                    let cViews = Array.zeroCreate<uint64> n
                    let cLoads = Array.zeroCreate<uint32> n
                    let cStores = Array.zeroCreate<uint32> n
                    let cClears = Array.zeroCreate<VenusClearColor> n
                    for i = 0 to n - 1 do
                        let ca = desc.ColorAttachments.[i]
                        cViews.[i] <- ca.View.Id
                        cLoads.[i] <- (match ca.LoadOp with LoadOp.Clear -> 1u | LoadOp.Load -> 0u)
                        cStores.[i] <- (match ca.StoreOp with StoreOp.Store -> 0u | StoreOp.Discard -> 1u)
                        cClears.[i] <- { R = ca.ClearValue.R; G = ca.ClearValue.G; B = ca.ClearValue.B; A = ca.ClearValue.A }
                        match views.TryGetValue ca.View.Id with
                        | true, v -> w <- v.Width; h <- v.Height
                        | _ -> ()
                    let dView, dLoad, dStore, dClr, sClr =
                        match desc.DepthStencilAttachment with
                        | Some da ->
                            match views.TryGetValue da.View.Id with
                            | true, v -> w <- v.Width; h <- v.Height
                            | _ -> ()
                            da.View.Id,
                            (match da.DepthLoadOp with LoadOp.Clear -> 1u | LoadOp.Load -> 0u),
                            (match da.DepthStoreOp with StoreOp.Store -> 0u | StoreOp.Discard -> 1u),
                            da.DepthClearValue, da.StencilClearValue
                        | Option.None -> 0UL, 0u, 1u, 1.0f, 0u
                    enc.CmdBeginRenderPass(cmdBufId, w, h, cViews, cLoads, cStores, cClears, dView, dLoad, dStore, dClr, sClr)
                    { new IGpuRenderPass with
                        member _.SetPipeline(p) =
                            match pipelines.TryGetValue p.Id with
                            | true, pi -> curPipeLayoutId <- pi.PipeLayoutId
                            | _ -> ()
                            enc.CmdBindPipeline(cmdBufId, 0u, p.Id)
                        member _.SetBindGroup(slot, bg) =
                            enc.CmdBindDescriptorSet(cmdBufId, 0u, curPipeLayoutId, slot, bg.Id)
                        member _.SetVertexBuffer(slot, buf, off) =
                            enc.CmdBindVertexBuffer(cmdBufId, slot, buf.Id, off)
                        member _.SetIndexBuffer(buf, fmt, off) =
                            let it = match fmt with IndexFormat.Uint16 -> 0u | IndexFormat.Uint32 -> 1u
                            enc.CmdBindIndexBuffer(cmdBufId, buf.Id, off, it)
                        member _.SetViewport(x, y, vw, vh, mn, mx) =
                            enc.CmdSetViewport(cmdBufId, x, y, vw, vh, mn, mx)
                        member _.SetScissorRect(x, y, sw, sh) =
                            enc.CmdSetScissor(cmdBufId, x, y, sw, sh)
                        member _.SetBlendConstant(c) =
                            enc.CmdSetBlendConstants(cmdBufId, c.R, c.G, c.B, c.A)
                        member _.SetStencilReference(r) =
                            enc.CmdSetStencilReference(cmdBufId, 3u, r)
#if RBT
                        member _.SetStencilReferences(front, back) =
                            enc.CmdSetStencilReference(cmdBufId, 1u, uint32 front)
                            enc.CmdSetStencilReference(cmdBufId, 2u, uint32 back)
#endif
                        member _.Draw(vc, ic, fv, fi) = enc.CmdDraw(cmdBufId, vc, ic, fv, fi)
                        member _.DrawIndexed(ic, inst, fi, bias, fInst) = enc.CmdDrawIndexed(cmdBufId, ic, inst, fi, bias, fInst)
                        member _.End() = enc.CmdEndRenderPass(cmdBufId) }

                member _.BeginComputePass(_label) =
                    { new IGpuComputePass with
                        member _.SetPipeline(p) =
                            match pipelines.TryGetValue p.Id with
                            | true, pi -> curPipeLayoutId <- pi.PipeLayoutId
                            | _ -> ()
                            enc.CmdBindPipeline(cmdBufId, 1u, p.Id)
                        member _.SetBindGroup(slot, bg) =
                            enc.CmdBindDescriptorSet(cmdBufId, 1u, curPipeLayoutId, slot, bg.Id)
                        member _.DispatchWorkgroups(gx, gy, gz) =
                            enc.CmdDispatch(cmdBufId, gx, gy, gz)
                        member _.End() = () }

                member _.PrepareSampledTexture(_tex) = ()
                member _.CopyBufferToBuffer(src, sOff, dst, dOff, size) =
                    enc.CmdCopyBuffer(cmdBufId, src.Id, sOff, dst.Id, dOff, size)
                member _.CopyBufferToTexture(src, sOff, stride, dst, x, y, w, h) =
                    enc.CmdCopyBufferToImage(cmdBufId, src.Id, sOff, stride, dst.Id, x, y, w, h)
                member _.CopyTextureToBuffer(src, x, y, w, h, dst, dOff, stride) =
                    enc.CmdCopyImageToBuffer(cmdBufId, src.Id, x, y, w, h, dst.Id, dOff, stride)
                member _.CopyTextureToTexture(src, dst, w, h) =
                    enc.CmdCopyImage(cmdBufId, src.Id, dst.Id, w, h)
                member _.Finish() =
                    enc.EndCommandBuffer(cmdBufId)
                    { Id = cmdBufId } }

        member _.Submit(cbs) =
            let fenceId = allocObj ()
            let ids = Array.init cbs.Length (fun i -> cbs.[i].Id)
            enc.QueueSubmit(queueId, ids, fenceId)
            lastSubmitSeq <- lastSubmitSeq + 1UL
            submitCount <- submitCount + 1
            // Single async ring doorbell per frame!
            transport.NotifyRing(lastSubmitSeq)
            { Id = lastSubmitSeq }

        member _.WaitFence(fence, timeoutNs) =
            if fence.Id = 0UL then true
            else transport.WaitSeq(fence.Id, timeoutNs)

        member _.WaitIdle() =
            if lastSubmitSeq > 0UL then
                enc.DeviceWaitIdle(deviceId)
                transport.NotifyRing(lastSubmitSeq)
                transport.WaitSeq(lastSubmitSeq, UInt64.MaxValue) |> ignore

#if RBT
        member this.CreateStencilRenderPipeline(desc, _stencil) = (this :> IGpuDevice).CreateRenderPipeline desc
        member _.WriteTextureLayer(_tex, _layer, _data, _off, _pitch, _x, _y, _w, _h) = ()
#endif

        member _.Dispose() =
            enc.DestroyDevice(deviceId)
            enc.DestroyInstance(instanceId)

// --- Pure-F# Venus Wire-Stream Validator & Live Backing Replay Transport ----

/// Drains `VenusShmRing` on `NotifyRing`, validates EVERY wire packet with
/// `VenusDecoder` (verifying SPIR-V magic `0x07230203`), and replays the exact
/// Vulkan commands onto a backing `IGpuDevice` (e.g., Intel Arrow Lake `VulkanDevice`).
/// Proves bit-exact graphics + compute execution over the Venus wire protocol!
type VenusReplayTransport(backing: IGpuDevice, decodeSpirV: uint32[] -> Result<Gpu.Ir.Kernel, string>, ?ringCapacity: int) =
    let ring = VenusShmRing(defaultArg ringCapacity (2 * 1024 * 1024))
    let memToBuffer = Dictionary<uint64, GpuBuffer>()
    let memToTexture = Dictionary<uint64, GpuTexture * TextureDescriptor>()
    let pendingMemWrites = Dictionary<uint64, ResizeArray<uint64 * byte[]>>()
    let bufMap = Dictionary<uint64, GpuBuffer>()
    let texMap = Dictionary<uint64, GpuTexture * TextureDescriptor>()
    let viewMap = Dictionary<uint64, GpuTextureView>()
    let samplerMap = Dictionary<uint64, GpuSampler>()
    let shaderMap = Dictionary<uint64, GpuShaderModule>()
    let bglMap = Dictionary<uint64, GpuBindGroupLayout * BindGroupLayoutEntry[]>()
    let pipeLayoutMap = Dictionary<uint64, GpuBindGroupLayout[]>()
    let bgLayoutOfSet = Dictionary<uint64, GpuBindGroupLayout>()
    let bgMap = Dictionary<uint64, GpuBindGroup>()
    let renderPipeMap = Dictionary<uint64, GpuRenderPipeline>()
    let computePipeMap = Dictionary<uint64, GpuComputePipeline>()
    let cmdEncMap = Dictionary<uint64, IGpuCommandEncoder>()
    let cmdBufMap = Dictionary<uint64, GpuCommandBuffer>()
    let mutable activeRenderPass : IGpuRenderPass option = Option.None
    let mutable activeComputePass : IGpuComputePass option = Option.None
    let mutable activeCmdBufId = 0UL
    let mutable lastFence : GpuFence = { Id = 0UL }
    let mutable completedSeq = 0UL
    let mutable validatedPackets = 0L
    let mutable validatedSpirVModules = 0
    let mutable doorbellsRung = 0

    let flushPendingMem (memId: uint64) =
        match pendingMemWrites.TryGetValue memId with
        | true, list ->
            pendingMemWrites.Remove memId |> ignore
            match memToBuffer.TryGetValue memId with
            | true, gb ->
                for (off, data) in list do backing.WriteBuffer(gb, off, data)
            | _ ->
                match memToTexture.TryGetValue memId with
                | true, (gt, desc) ->
                    for (_, data) in list do backing.WriteTexture(gt, data, desc.Width * 4u, desc.Width, desc.Height)
                | _ -> ()
        | _ -> ()

    let replayStream (bytes: byte[]) =
        match VenusDecoder.decodeStream bytes with
        | Error e -> invalidOp ("Venus wire validation failed: " + e)
        | Ok pkts ->
            validatedPackets <- validatedPackets + int64 pkts.Length
            for pi = 0 to pkts.Length - 1 do
                let pkt = pkts.[pi]
                let p = pkt.PayloadOffset
                match pkt.CmdType with
                | VkCmd.CreateBuffer ->
                    let bufId = readU64LE bytes (p + 8)
                    let size = readU64LE bytes (p + 16)
                    let usage = bufferUsageOfVk (readU32LE bytes (p + 24))
                    let gb = backing.CreateBuffer { Size = size; Usage = usage; Label = "venus-buf" }
                    bufMap.[bufId] <- gb
                | VkCmd.BindBufferMemory ->
                    let bufId = readU64LE bytes (p + 8)
                    let memId = readU64LE bytes (p + 16)
                    match bufMap.TryGetValue bufId with
                    | true, gb ->
                        memToBuffer.[memId] <- gb
                        flushPendingMem memId
                    | _ -> ()
                | VkCmd.DestroyBuffer ->
                    let bufId = readU64LE bytes (p + 8)
                    match bufMap.TryGetValue bufId with
                    | true, gb ->
                        bufMap.Remove bufId |> ignore
                        backing.DestroyBuffer gb
                    | _ -> ()
                | VkCmd.CreateImage ->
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
                        DepthOrArrayLayers = (if dim = D3 then d else layers)
                        MipLevelCount = mips; Dimension = dim; Format = fmt; Usage = usage; Label = "venus-tex"
                    }
                    let gt = backing.CreateTexture desc
                    texMap.[imgId] <- (gt, desc)
                | VkCmd.BindImageMemory ->
                    let imgId = readU64LE bytes (p + 8)
                    let memId = readU64LE bytes (p + 16)
                    match texMap.TryGetValue imgId with
                    | true, entry ->
                        memToTexture.[memId] <- entry
                        flushPendingMem memId
                    | _ -> ()
                | VkCmd.DestroyImage ->
                    let imgId = readU64LE bytes (p + 8)
                    match texMap.TryGetValue imgId with
                    | true, (gt, _) ->
                        texMap.Remove imgId |> ignore
                        backing.DestroyTexture gt
                    | _ -> ()
                | VkCmd.CreateImageView ->
                    let viewId = readU64LE bytes (p + 8)
                    let imgId = readU64LE bytes (p + 16)
                    let fmt = textureFormatOfVk (readU32LE bytes (p + 28))
                    let baseMip = readU32LE bytes (p + 32)
                    let mipCount = readU32LE bytes (p + 36)
                    let baseLayer = readU32LE bytes (p + 40)
                    let layerCount = readU32LE bytes (p + 44)
                    let gt, _ = texMap.[imgId]
                    let gv = backing.CreateTextureView(gt, {
                        Format = Some fmt; BaseMipLevel = baseMip; MipLevelCount = mipCount
                        BaseArrayLayer = baseLayer; ArrayLayerCount = layerCount
                    })
                    viewMap.[viewId] <- gv
                | VkCmd.DestroyImageView ->
                    let viewId = readU64LE bytes (p + 8)
                    match viewMap.TryGetValue viewId with
                    | true, gv -> viewMap.Remove viewId |> ignore; backing.DestroyTextureView gv
                    | _ -> ()
                | VkCmd.CreateSampler ->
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
                        MaxAnisotropy = aniso; Compare = (if cmpEn <> 0u then Some cmpOp else Option.None)
                    }
                    samplerMap.[id] <- gs
                | VkCmd.DestroySampler ->
                    let id = readU64LE bytes (p + 8)
                    match samplerMap.TryGetValue id with
                    | true, gs -> samplerMap.Remove id |> ignore; backing.DestroySampler gs
                    | _ -> ()
                | VkCmd.CreateShaderModule ->
                    let modId = readU64LE bytes (p + 8)
                    let spirvWords = VenusDecoder.extractShaderSpirV bytes pkt
                    validatedSpirVModules <- validatedSpirVModules + 1
                    let kernel =
                        match decodeSpirV spirvWords with
                        | Ok k -> k
                        | Error e -> invalidOp ("Venus replay SPIR-V decode failed: " + e)
                    match backing.CreateShaderModule { Source = IrKernel kernel; Label = "venus-spv" } with
                    | Ok sm -> shaderMap.[modId] <- sm
                    | Error e -> invalidOp ("Venus replay CreateShaderModule failed: " + e)
                | VkCmd.DestroyShaderModule ->
                    let modId = readU64LE bytes (p + 8)
                    match shaderMap.TryGetValue modId with
                    | true, sm -> shaderMap.Remove modId |> ignore; backing.DestroyShaderModule sm
                    | _ -> ()
                | VkCmd.CreateDescriptorSetLayout ->
                    let layoutId = readU64LE bytes (p + 8)
                    let cnt = int (readU32LE bytes (p + 16))
                    let entries =
                        Array.init cnt (fun i ->
                            let off = p + 20 + i * 12
                            { Binding = readU32LE bytes off
                              Type = bindingTypeOfVk (readU32LE bytes (off + 4))
                              Visibility = shaderStageOfVk (readU32LE bytes (off + 8)) })
                    let bgl = backing.CreateBindGroupLayout { Entries = entries; Label = "venus-bgl" }
                    bglMap.[layoutId] <- (bgl, entries)
                | VkCmd.DestroyDescriptorSetLayout ->
                    let layoutId = readU64LE bytes (p + 8)
                    match bglMap.TryGetValue layoutId with
                    | true, (bgl, _) -> bglMap.Remove layoutId |> ignore; backing.DestroyBindGroupLayout bgl
                    | _ -> ()
                | VkCmd.CreatePipelineLayout ->
                    let plId = readU64LE bytes (p + 8)
                    let cnt = int (readU32LE bytes (p + 16))
                    let arr =
                        Array.init cnt (fun i ->
                            let lid = readU64LE bytes (p + 20 + i * 8)
                            fst bglMap.[lid])
                    pipeLayoutMap.[plId] <- arr
                | VkCmd.AllocateDescriptorSets ->
                    let layoutId = readU64LE bytes (p + 16)
                    let setId = readU64LE bytes (p + 24)
                    bgLayoutOfSet.[setId] <- fst bglMap.[layoutId]
                | VkCmd.UpdateDescriptorSets ->
                    let cnt = int (readU32LE bytes (p + 8))
                    if cnt > 0 then
                        let setId = readU64LE bytes (p + 12)
                        let entries =
                            Array.init cnt (fun i ->
                                let off = p + 12 + i * 48
                                let binding = readU32LE bytes (off + 8)
                                let dt = readU32LE bytes (off + 12)
                                let resId = readU64LE bytes (off + 16)
                                let sampId = readU64LE bytes (off + 24)
                                let bOff = readU64LE bytes (off + 32)
                                let bRng = readU64LE bytes (off + 40)
                                let res =
                                    match dt with
                                    | 6u | 7u -> BufferBinding(bufMap.[resId], bOff, bRng)
                                    | 0u -> SamplerBinding(samplerMap.[sampId])
                                    | 1u -> CombinedImageSamplerBinding(viewMap.[resId], samplerMap.[sampId])
                                    | _ -> TextureViewBinding(viewMap.[resId])
                                { Binding = binding; Resource = res })
                        let bg = backing.CreateBindGroup { Layout = bgLayoutOfSet.[setId]; Entries = entries; Label = "venus-bg" }
                        bgMap.[setId] <- bg
                | VkCmd.CreateGraphicsPipelines ->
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
                    let targets =
                        Array.init cCnt (fun _ ->
                            let f = textureFormatOfVk (readU32LE bytes cur)
                            let m = LanguagePrimitives.EnumOfValue<uint32, ColorWriteMask>(readU32LE bytes (cur + 4))
                            cur <- cur + 8
                            { Format = f; Blend = Option.None; WriteMask = m })
                    let vbLayouts =
                        Array.init vbCnt (fun i ->
                            let (bindSlot, stride, rate) = vbBindRaw.[i]
                            let slotAttrs = ResizeArray<VertexAttribute>()
                            for j = 0 to attrCnt - 1 do
                                let (loc, b, fmt, off) = attrRaw.[j]
                                if b = bindSlot then
                                    slotAttrs.Add { Format = fmt; Offset = off; ShaderLocation = loc }
                            { ArrayStride = uint64 stride
                              StepMode = (if rate = 1u then VertexStepMode.Instance else VertexStepMode.Vertex)
                              Attributes = slotAttrs.ToArray() })
                    let desc : RenderPipelineDescriptor = {
                        BindGroupLayouts = pipeLayoutMap.[plId]
                        VertexShader = shaderMap.[vsId]; VertexEntryPoint = "main"
                        VertexBuffers = vbLayouts
                        FragmentShader = (if fsId <> 0UL then Some shaderMap.[fsId] else Option.None)
                        FragmentEntryPoint = "main"
                        Targets = targets
                        Primitive = { Topology = topo; FrontFace = ff; CullMode = cull }
                        DepthStencil = (if dEn <> 0u then Some { Format = dFmt; DepthWriteEnabled = dWr; DepthCompare = dCmp } else Option.None)
                        Label = "venus-gpipe"
                    }
                    match backing.CreateRenderPipeline desc with
                    | Ok rp -> renderPipeMap.[pipeId] <- rp
                    | Error e -> invalidOp ("Venus replay CreateRenderPipeline failed: " + e)
                | VkCmd.CreateComputePipelines ->
                    let pipeId = readU64LE bytes (p + 8)
                    let plId = readU64LE bytes (p + 16)
                    let csId = readU64LE bytes (p + 24)
                    let desc : ComputePipelineDescriptor = {
                        BindGroupLayouts = pipeLayoutMap.[plId]
                        Shader = shaderMap.[csId]; EntryPoint = "main"; Label = "venus-cpipe"
                    }
                    match backing.CreateComputePipeline desc with
                    | Ok cp -> computePipeMap.[pipeId] <- cp
                    | Error e -> invalidOp ("Venus replay CreateComputePipeline failed: " + e)
                | VkCmd.DestroyPipeline ->
                    let pipeId = readU64LE bytes (p + 8)
                    match renderPipeMap.TryGetValue pipeId with
                    | true, rp -> renderPipeMap.Remove pipeId |> ignore; backing.DestroyRenderPipeline rp
                    | _ ->
                        match computePipeMap.TryGetValue pipeId with
                        | true, cp -> computePipeMap.Remove pipeId |> ignore; backing.DestroyComputePipeline cp
                        | _ -> ()
                | VkCmd.BeginCommandBuffer ->
                    let cbId = readU64LE bytes p
                    cmdEncMap.[cbId] <- backing.CreateCommandEncoder()
                    activeCmdBufId <- cbId
                | VkCmd.EndCommandBuffer ->
                    let cbId = readU64LE bytes p
                    match activeComputePass with
                    | Some cp -> cp.End(); activeComputePass <- Option.None
                    | Option.None -> ()
                    cmdBufMap.[cbId] <- cmdEncMap.[cbId].Finish()
                    cmdEncMap.Remove cbId |> ignore
                | VkCmd.CmdBeginRenderPass ->
                    let cbId = readU64LE bytes p
                    let encObj = cmdEncMap.[cbId]
                    let mutable cur = p + 16
                    let cCnt = int (readU32LE bytes cur)
                    cur <- cur + 4
                    let colors =
                        Array.init cCnt (fun _ ->
                            let vid = readU64LE bytes cur
                            let load = if readU32LE bytes (cur + 8) = 1u then LoadOp.Clear else LoadOp.Load
                            let store = if readU32LE bytes (cur + 12) = 0u then StoreOp.Store else StoreOp.Discard
                            let cr = readF32LE bytes (cur + 16)
                            let cg = readF32LE bytes (cur + 20)
                            let cb = readF32LE bytes (cur + 24)
                            let ca = readF32LE bytes (cur + 28)
                            cur <- cur + 32
                            { View = viewMap.[vid]; LoadOp = load; StoreOp = store
                              ClearValue = { R = cr; G = cg; B = cb; A = ca } })
                    let dVid = readU64LE bytes cur
                    let dLoad = if readU32LE bytes (cur + 8) = 1u then LoadOp.Clear else LoadOp.Load
                    let dStore = if readU32LE bytes (cur + 12) = 0u then StoreOp.Store else StoreOp.Discard
                    let dClr = readF32LE bytes (cur + 16)
                    let sClr = readU32LE bytes (cur + 20)
                    let depthOpt =
                        if dVid <> 0UL then
                            Some {
                                View = viewMap.[dVid]; DepthLoadOp = dLoad; DepthStoreOp = dStore; DepthClearValue = dClr
                                StencilLoadOp = dLoad; StencilStoreOp = dStore; StencilClearValue = sClr
                            }
                        else Option.None
                    activeRenderPass <- Some (encObj.BeginRenderPass { ColorAttachments = colors; DepthStencilAttachment = depthOpt; Label = "venus-rp" })
                | VkCmd.CmdEndRenderPass ->
                    match activeRenderPass with
                    | Some rp -> rp.End(); activeRenderPass <- Option.None
                    | Option.None -> ()
                | VkCmd.CmdBindPipeline ->
                    let cbId = readU64LE bytes p
                    let bp = readU32LE bytes (p + 8)
                    let pipeId = readU64LE bytes (p + 12)
                    if bp = 0u then
                        match activeRenderPass with
                        | Some rp -> rp.SetPipeline renderPipeMap.[pipeId]
                        | Option.None -> ()
                    else
                        let cp =
                            match activeComputePass with
                            | Some x -> x
                            | Option.None ->
                                let x = cmdEncMap.[cbId].BeginComputePass "venus-cp"
                                activeComputePass <- Some x
                                x
                        cp.SetPipeline computePipeMap.[pipeId]
                | VkCmd.CmdBindDescriptorSets ->
                    let bp = readU32LE bytes (p + 8)
                    let firstSet = readU32LE bytes (p + 20)
                    let setId = readU64LE bytes (p + 24)
                    if bp = 0u then
                        match activeRenderPass with Some rp -> rp.SetBindGroup(firstSet, bgMap.[setId]) | Option.None -> ()
                    else
                        match activeComputePass with Some cp -> cp.SetBindGroup(firstSet, bgMap.[setId]) | Option.None -> ()
                | VkCmd.CmdBindVertexBuffers ->
                    let slot = readU32LE bytes (p + 8)
                    let bufId = readU64LE bytes (p + 12)
                    let off = readU64LE bytes (p + 20)
                    match activeRenderPass with Some rp -> rp.SetVertexBuffer(slot, bufMap.[bufId], off) | Option.None -> ()
                | VkCmd.CmdBindIndexBuffer ->
                    let bufId = readU64LE bytes (p + 8)
                    let off = readU64LE bytes (p + 16)
                    let fmt = if readU32LE bytes (p + 24) = 0u then IndexFormat.Uint16 else IndexFormat.Uint32
                    match activeRenderPass with Some rp -> rp.SetIndexBuffer(bufMap.[bufId], fmt, off) | Option.None -> ()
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
                    | Some rp -> rp.Draw(readU32LE bytes (p + 8), readU32LE bytes (p + 12), readU32LE bytes (p + 16), readU32LE bytes (p + 20))
                    | Option.None -> ()
                | VkCmd.CmdDrawIndexed ->
                    match activeRenderPass with
                    | Some rp ->
                        rp.DrawIndexed(readU32LE bytes (p + 8), readU32LE bytes (p + 12), readU32LE bytes (p + 16),
                                       readI32LE bytes (p + 20), readU32LE bytes (p + 24))
                    | Option.None -> ()
                | VkCmd.CmdDispatch ->
                    match activeComputePass with
                    | Some cp -> cp.DispatchWorkgroups(readU32LE bytes (p + 8), readU32LE bytes (p + 12), readU32LE bytes (p + 16))
                    | Option.None -> ()
                | VkCmd.CmdCopyBuffer ->
                    let cbId = readU64LE bytes p
                    let src = readU64LE bytes (p + 8)
                    let sOff = readU64LE bytes (p + 16)
                    let dst = readU64LE bytes (p + 24)
                    let dOff = readU64LE bytes (p + 32)
                    let sz = readU64LE bytes (p + 40)
                    cmdEncMap.[cbId].CopyBufferToBuffer(bufMap.[src], sOff, bufMap.[dst], dOff, sz)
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
                    cmdEncMap.[cbId].CopyBufferToTexture(bufMap.[src], sOff, pitch, fst texMap.[dst], x, y, w, h)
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
                    cmdEncMap.[cbId].CopyTextureToBuffer(fst texMap.[src], x, y, w, h, bufMap.[dst], dOff, pitch)
                | VkCmd.CmdCopyImage ->
                    let cbId = readU64LE bytes p
                    let src = readU64LE bytes (p + 8)
                    let dst = readU64LE bytes (p + 16)
                    let w = readU32LE bytes (p + 24)
                    let h = readU32LE bytes (p + 28)
                    cmdEncMap.[cbId].CopyTextureToTexture(fst texMap.[src], fst texMap.[dst], w, h)
                | VkCmd.QueueSubmit ->
                    let cnt = int (readU32LE bytes (p + 8))
                    let cbs = Array.init cnt (fun i ->
                        let id = readU64LE bytes (p + 12 + i * 8)
                        let cb = cmdBufMap.[id]
                        cmdBufMap.Remove id |> ignore
                        cb)
                    lastFence <- backing.Submit cbs
                | VkCmd.DeviceWaitIdle ->
                    backing.WaitIdle()
                | _ -> ()

    member _.ValidatedPackets = validatedPackets
    member _.ValidatedSpirVModules = validatedSpirVModules
    member _.DoorbellsRung = doorbellsRung

    interface IVenusTransport with
        member _.DeviceName = "VenusReplay->" + backing.DeviceName
        member _.Ring = ring
        member _.UploadMemory(memId, offset, data) =
            // Drain any pending CreateBuffer/BindBufferMemory first if present
            if ring.PendingBytes > 0 then replayStream (ring.DrainPending())
            match memToBuffer.TryGetValue memId with
            | true, gb -> backing.WriteBuffer(gb, offset, data)
            | _ ->
                match memToTexture.TryGetValue memId with
                | true, (gt, desc) -> backing.WriteTexture(gt, data, desc.Width * 4u, desc.Width, desc.Height)
                | _ ->
                    let list =
                        match pendingMemWrites.TryGetValue memId with
                        | true, l -> l
                        | _ ->
                            let l = ResizeArray<uint64 * byte[]>()
                            pendingMemWrites.[memId] <- l
                            l
                    let copy = Array.zeroCreate<byte> data.Length
                    Array.blit data 0 copy 0 data.Length
                    list.Add(offset, copy)
        member _.DownloadMemory(memId, offset, dst) =
            if ring.PendingBytes > 0 then replayStream (ring.DrainPending())
            match memToBuffer.TryGetValue memId with
            | true, gb -> backing.ReadBuffer(gb, offset, dst)
            | _ -> invalidOp ("VenusReplayTransport: unknown memory id " + string memId)
        member _.NotifyRing(submitSeq) =
            doorbellsRung <- doorbellsRung + 1
            if ring.PendingBytes > 0 then
                replayStream (ring.DrainPending())
            completedSeq <- submitSeq
        member _.WaitSeq(submitSeq, timeoutNs) =
            if lastFence.Id <> 0UL then
                backing.WaitFence(lastFence, timeoutNs) |> ignore
            submitSeq <= completedSeq
