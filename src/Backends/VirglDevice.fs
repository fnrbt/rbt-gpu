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

// --- Internal handle records ------------------------------------------------

type private VBuffer = {
    ResId: uint32
    Size: uint64
    Usage: BufferUsage
    Shadow: byte[]
}

type private VTexture = {
    ResId: uint32
    Desc: TextureDescriptor
    VirglFormat: uint32
    Shadow: byte[]
    mutable SurfaceHandle: uint32
    mutable SamplerViewHandle: uint32
}

type private VTextureView = {
    TexId: uint64
    Format: TextureFormat
    BaseMip: uint32
    BaseLayer: uint32
    ArrayLayers: uint32
}

type private VSampler = {
    Handle: uint32
    Desc: SamplerDescriptor
}

type private VShader = {
    Tgsi: TgsiShader
    Handle: uint32
}

type private VBindGroupLayout = {
    Entries: BindGroupLayoutEntry[]
}

type private VBindGroup = {
    Layout: BindGroupLayoutEntry[]
    Entries: Map<uint32, BindGroupResource>
}

type private VRenderPipeline = {
    Desc: RenderPipelineDescriptor
    Vs: VShader
    Fs: VShader option
    BlendHandle: uint32
    RasterHandle: uint32
    DsaHandle: uint32
    VeHandle: uint32
    VbLocations: (uint32 * uint64)[] // (slot, arrayStride)
}

type private VComputePipeline = {
    Desc: ComputePipelineDescriptor
    Cs: VShader
}

type private CmdOp =
    | CmdRenderPass of RenderPassDescriptor * PassOp list
    | CmdComputePass of ComputeOp list
    | CmdCopyBufToBuf of src: uint64 * srcOff: uint64 * dst: uint64 * dstOff: uint64 * size: uint64
    | CmdCopyBufToTex of src: uint64 * srcOff: uint64 * rowStride: uint32 * dst: uint64 * x: uint32 * y: uint32 * w: uint32 * h: uint32
    | CmdCopyTexToBuf of src: uint64 * x: uint32 * y: uint32 * w: uint32 * h: uint32 * dst: uint64 * dstOff: uint64 * rowStride: uint32
    | CmdCopyTexToTex of src: uint64 * dst: uint64 * w: uint32 * h: uint32

and private PassOp =
    | PSetPipeline of uint64
    | PSetBindGroup of uint32 * uint64
    | PSetVertexBuffer of uint32 * uint64 * uint64
    | PSetIndexBuffer of uint64 * IndexFormat * uint64
    | PSetViewport of float32 * float32 * float32 * float32 * float32 * float32
    | PSetScissor of uint32 * uint32 * uint32 * uint32
    | PSetBlendColor of Color4
    | PSetStencilRef of uint32
    | PDraw of count: uint32 * inst: uint32 * firstV: uint32 * firstInst: uint32
    | PDrawIndexed of count: uint32 * inst: uint32 * firstIdx: uint32 * bias: int32 * firstInst: uint32

and private ComputeOp =
    | CSetPipeline of uint64
    | CSetBindGroup of uint32 * uint64
    | CDispatch of uint32 * uint32 * uint32

// --- VirglDevice ------------------------------------------------------------

type VirglDevice(transport: IVirglTransport) =
    let mutable nextId = 1UL
    let mutable nextResId = 1u
    let mutable nextObjHandle = 1u
    let allocId () = let id = nextId in nextId <- nextId + 1UL; id
    let allocRes () = let r = nextResId in nextResId <- nextResId + 1u; r
    let allocObj () = let h = nextObjHandle in nextObjHandle <- nextObjHandle + 1u; h

    let buffers = Dictionary<uint64, VBuffer>()
    let textures = Dictionary<uint64, VTexture>()
    let views = Dictionary<uint64, VTextureView>()
    let samplers = Dictionary<uint64, VSampler>()
    let shaders = Dictionary<uint64, VShader>()
    let bgls = Dictionary<uint64, VBindGroupLayout>()
    let bgs = Dictionary<uint64, VBindGroup>()
    let renderPipes = Dictionary<uint64, VRenderPipeline>()
    let computePipes = Dictionary<uint64, VComputePipeline>()
    let cmdBufs = Dictionary<uint64, CmdOp list>()

    // Pending object lifecycle commands flushed at the start of Submit3d
    let pendingCmds = VirglCommandBuffer()
    let mutable lastFence = 0UL
    let mutable disposed = false

    let bytesPerTexel = function
        | RGBA16Float -> 8
        | RGBA32Float -> 16
        | R8Unorm -> 1
        | RG8Unorm | Depth16Unorm -> 2
        | _ -> 4

    let flushPendingOnly () =
        if pendingCmds.Count > 0 then
            let words = pendingCmds.ToArray()
            pendingCmds.ClearBuffer()
            lastFence <- transport.Submit3d words

    let ensureSurface (tex: VTexture) (v: VTextureView) (cb: VirglCommandBuffer) : uint32 =
        if tex.SurfaceHandle <> 0u then tex.SurfaceHandle
        else
            let h = allocObj ()
            let fmt = textureFormatToVirgl v.Format
            let lastLayer = if v.ArrayLayers > 0u then v.BaseLayer + v.ArrayLayers - 1u else v.BaseLayer
            cb.CreateSurface(h, tex.ResId, fmt, v.BaseMip, v.BaseLayer, lastLayer)
            tex.SurfaceHandle <- h
            h

    let ensureSamplerView (tex: VTexture) (v: VTextureView) (cb: VirglCommandBuffer) : uint32 =
        if tex.SamplerViewHandle <> 0u then tex.SamplerViewHandle
        else
            let h = allocObj ()
            let fmt = textureFormatToVirgl v.Format
            let target =
                match tex.Desc.Dimension with
                | TextureDimension.D1 -> Pipe.Texture1D
                | TextureDimension.D2 -> Pipe.Texture2D
                | TextureDimension.D3 -> Pipe.Texture3D
            let lastLayer = if v.ArrayLayers > 0u then v.BaseLayer + v.ArrayLayers - 1u else v.BaseLayer
            let lastLevel = if tex.Desc.MipLevelCount > 0u then tex.Desc.MipLevelCount - 1u else 0u
            cb.CreateSamplerView(h, tex.ResId, fmt, target, v.BaseLayer, lastLayer, v.BaseMip, lastLevel, Pipe.SwizzleIdentityRgba)
            tex.SamplerViewHandle <- h
            h

    let recordRenderPass (cb: VirglCommandBuffer) (rpDesc: RenderPassDescriptor) (ops: PassOp list) =
        // Resolve color & depth surfaces and dimensions
        let mutable fbW = 1u
        let mutable fbH = 1u
        let cbufHandles = List<uint32>()
        for ca in rpDesc.ColorAttachments do
            match views.TryGetValue ca.View.Id with
            | true, v ->
                match textures.TryGetValue v.TexId with
                | true, t ->
                    fbW <- max 1u t.Desc.Width
                    fbH <- max 1u t.Desc.Height
                    cbufHandles.Add(ensureSurface t v cb)
                | _ -> ()
            | _ -> ()
        let zHandle =
            match rpDesc.DepthStencilAttachment with
            | Some da ->
                match views.TryGetValue da.View.Id with
                | true, v ->
                    match textures.TryGetValue v.TexId with
                    | true, t ->
                        fbW <- max 1u t.Desc.Width
                        fbH <- max 1u t.Desc.Height
                        ensureSurface t v cb
                    | _ -> 0u
                | _ -> 0u
            | Option.None -> 0u

        cb.SetFramebufferState(zHandle, cbufHandles.ToArray())

        // Default full-target viewport
        let halfW = float32 fbW * 0.5f
        let halfH = float32 fbH * 0.5f
        cb.SetViewportState(0u, halfW, halfH, 0.5f, halfW, halfH, 0.5f)
        cb.SetScissorState(0u, 0u, 0u, fbW, fbH)

        // Clears
        let mutable clearMask = 0u
        let mutable cr, cg, cb_, ca_ = 0.0f, 0.0f, 0.0f, 0.0f
        let mutable cd = 1.0
        let mutable cs = 0u
        if rpDesc.ColorAttachments.Length > 0 && rpDesc.ColorAttachments.[0].LoadOp = LoadOp.Clear then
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

        // Replay pass ops
        let mutable curPipe : VRenderPipeline option = Option.None
        let mutable curIndexFmt = IndexFormat.Uint32
        let mutable curIndexRes = 0u
        let boundVbs = Dictionary<uint32, uint64 * uint64>() // slot -> (bufId, offset)
        let boundBgs = Dictionary<uint32, VBindGroup>()

        let bindResources (rp: VRenderPipeline) =
            let bindStage (tgsi: TgsiShader) (shaderType: uint32) =
                for kv in boundBgs do
                    let setIdx = int kv.Key
                    let bg = kv.Value
                    let viewHandles = SortedDictionary<int, uint32>()
                    let sampHandles = SortedDictionary<int, uint32>()
                    for ekv in bg.Entries do
                        let b = int ekv.Key
                        match ekv.Value with
                        | BufferBinding(gb, off, sz) ->
                            match buffers.TryGetValue gb.Id, tgsi.UniformMap.TryFind (setIdx, b) with
                            | (true, bo), Some slot ->
                                let byteLen = if sz > 0UL then int sz else int bo.Size
                                let safeOff = min (int off) bo.Shadow.Length
                                let safeLen = min byteLen (bo.Shadow.Length - safeOff)
                                if slot = 0 && safeLen > 0 && safeLen <= 16384 then
                                    let slice = Array.zeroCreate<byte> safeLen
                                    Buffer.BlockCopy(bo.Shadow, safeOff, slice, 0, safeLen)
                                    cb.SetConstantBuffer(shaderType, uint32 slot, slice)
                                else
                                    cb.SetUniformBuffer(shaderType, uint32 slot, uint32 safeOff, uint32 safeLen, bo.ResId)
                            | _ -> ()
                        | CombinedImageSamplerBinding(tv, gs) ->
                            match tgsi.TextureMap.TryFind b with
                            | Some slot ->
                                match views.TryGetValue tv.Id with
                                | true, v ->
                                    match textures.TryGetValue v.TexId with
                                    | true, t -> viewHandles.[slot] <- ensureSamplerView t v cb
                                    | _ -> ()
                                | _ -> ()
                                match samplers.TryGetValue gs.Id with
                                | true, s -> sampHandles.[slot] <- s.Handle
                                | _ -> ()
                            | Option.None -> ()
                        | TextureViewBinding tv ->
                            match tgsi.TextureMap.TryFind b with
                            | Some slot ->
                                match views.TryGetValue tv.Id with
                                | true, v ->
                                    match textures.TryGetValue v.TexId with
                                    | true, t -> viewHandles.[slot] <- ensureSamplerView t v cb
                                    | _ -> ()
                                | _ -> ()
                            | Option.None -> ()
                        | SamplerBinding gs ->
                            match samplers.TryGetValue gs.Id with
                            | true, s ->
                                for tKv in tgsi.TextureMap do
                                    if not (sampHandles.ContainsKey tKv.Value) then
                                        sampHandles.[tKv.Value] <- s.Handle
                            | _ -> ()
                    if viewHandles.Count > 0 then
                        let maxSlot = viewHandles.Keys |> Seq.max
                        let arr = Array.zeroCreate<uint32> (maxSlot + 1)
                        for kv in viewHandles do arr.[kv.Key] <- kv.Value
                        cb.SetSamplerViews(shaderType, 0u, arr)
                    if sampHandles.Count > 0 then
                        let maxSlot = sampHandles.Keys |> Seq.max
                        let arr = Array.zeroCreate<uint32> (maxSlot + 1)
                        for kv in sampHandles do arr.[kv.Key] <- kv.Value
                        cb.BindSamplerStates(shaderType, 0u, arr)

            bindStage rp.Vs.Tgsi Pipe.ShaderVertex
            match rp.Fs with
            | Some fs -> bindStage fs.Tgsi Pipe.ShaderFragment
            | Option.None -> ()

            if rp.VbLocations.Length > 0 then
                let vbArr =
                    rp.VbLocations |> Array.map (fun (slot, stride) ->
                        match boundVbs.TryGetValue slot with
                        | true, (bufId, off) ->
                            match buffers.TryGetValue bufId with
                            | true, bo -> (uint32 stride, uint32 off, bo.ResId)
                            | _ -> (uint32 stride, uint32 off, 0u)
                        | _ -> (uint32 stride, 0u, 0u))
                cb.SetVertexBuffers vbArr

        for op in ops do
            match op with
            | PSetPipeline pid ->
                match renderPipes.TryGetValue pid with
                | true, rp ->
                    curPipe <- Some rp
                    cb.BindObject(ObjectType.Blend, rp.BlendHandle)
                    cb.BindObject(ObjectType.Rasterizer, rp.RasterHandle)
                    cb.BindObject(ObjectType.Dsa, rp.DsaHandle)
                    cb.BindObject(ObjectType.VertexElements, rp.VeHandle)
                    cb.BindShader(rp.Vs.Handle, Pipe.ShaderVertex)
                    match rp.Fs with
                    | Some fs -> cb.BindShader(fs.Handle, Pipe.ShaderFragment)
                    | Option.None -> cb.BindShader(0u, Pipe.ShaderFragment)
                | _ -> ()
            | PSetBindGroup(setIdx, bgId) ->
                match bgs.TryGetValue bgId with
                | true, bg -> boundBgs.[setIdx] <- bg
                | _ -> ()
            | PSetVertexBuffer(slot, bufId, off) ->
                boundVbs.[slot] <- (bufId, off)
            | PSetIndexBuffer(bufId, iFmt, off) ->
                curIndexFmt <- iFmt
                match buffers.TryGetValue bufId with
                | true, bo ->
                    curIndexRes <- bo.ResId
                    let iSize = match iFmt with IndexFormat.Uint16 -> 2u | IndexFormat.Uint32 -> 4u
                    cb.SetIndexBuffer(Some (bo.ResId, iSize, uint32 off))
                | _ -> ()
            | PSetViewport(x, y, w, h, minD, maxD) ->
                let sx = w * 0.5f
                let sy = h * 0.5f
                let sz = (maxD - minD) * 0.5f
                cb.SetViewportState(0u, sx, sy, sz, x + sx, y + sy, (minD + maxD) * 0.5f)
            | PSetScissor(x, y, w, h) ->
                cb.SetScissorState(0u, x, y, x + w, y + h)
            | PSetBlendColor c ->
                cb.SetBlendColor(c.R, c.G, c.B, c.A)
            | PSetStencilRef r ->
                cb.SetStencilRef(r, r)
            | PDraw(count, inst, firstV, firstInst) ->
                match curPipe with
                | Some rp ->
                    bindResources rp
                    let mode = topologyToPipe rp.Desc.Primitive.Topology
                    let maxIdx = if count > 0u then firstV + count - 1u else 0u
                    cb.DrawVbo(firstV, count, mode, false, inst, 0, firstInst, firstV, maxIdx)
                | Option.None -> ()
            | PDrawIndexed(count, inst, firstIdx, bias, firstInst) ->
                match curPipe with
                | Some rp ->
                    bindResources rp
                    let mode = topologyToPipe rp.Desc.Primitive.Topology
                    let maxIdx = if count > 0u then firstIdx + count - 1u else 0u
                    cb.DrawVbo(firstIdx, count, mode, true, inst, bias, firstInst, firstIdx, maxIdx)
                | Option.None -> ()

    let recordComputePass (cb: VirglCommandBuffer) (ops: ComputeOp list) =
        let mutable curPipe : VComputePipeline option = Option.None
        let boundBgs = Dictionary<uint32, VBindGroup>()
        for op in ops do
            match op with
            | CSetPipeline pid ->
                match computePipes.TryGetValue pid with
                | true, cp ->
                    curPipe <- Some cp
                    cb.BindShader(cp.Cs.Handle, Pipe.ShaderCompute)
                | _ -> ()
            | CSetBindGroup(setIdx, bgId) ->
                match bgs.TryGetValue bgId with
                | true, bg -> boundBgs.[setIdx] <- bg
                | _ -> ()
            | CDispatch(gx, gy, gz) ->
                match curPipe with
                | Some cp ->
                    let (lx, ly, lz) = match cp.Cs.Tgsi.Stage with Stage.Compute s -> s | _ -> (1, 1, 1)
                    let ssbos = SortedDictionary<int, uint32 * uint32 * uint32>()
                    for kv in boundBgs do
                        let setIdx = int kv.Key
                        for ekv in kv.Value.Entries do
                            let b = int ekv.Key
                            match ekv.Value with
                            | BufferBinding(gb, off, sz) ->
                                match buffers.TryGetValue gb.Id with
                                | true, bo ->
                                    match cp.Cs.Tgsi.UniformMap.TryFind (setIdx, b) with
                                    | Some slot ->
                                        let len = if sz > 0UL then uint32 sz else uint32 bo.Size
                                        cb.SetUniformBuffer(Pipe.ShaderCompute, uint32 slot, uint32 off, len, bo.ResId)
                                    | Option.None ->
                                        match cp.Cs.Tgsi.BufferMap.TryFind b with
                                        | Some slot ->
                                            let len = if sz > 0UL then uint32 sz else uint32 bo.Size
                                            ssbos.[slot] <- (uint32 off, len, bo.ResId)
                                        | Option.None -> ()
                                | _ -> ()
                            | _ -> ()
                    if ssbos.Count > 0 then
                        let maxSlot = ssbos.Keys |> Seq.max
                        let arr = Array.create (maxSlot + 1) (0u, 0u, 0u)
                        for kv in ssbos do arr.[kv.Key] <- kv.Value
                        cb.SetShaderBuffers(Pipe.ShaderCompute, 0u, arr)
                    cb.LaunchGrid(uint32 lx, uint32 ly, uint32 lz, gx, gy, gz)
                | Option.None -> ()

    interface IGpuDevice with
        member _.DeviceName = sprintf "VirGL (%s)" transport.DeviceName

        member _.CreateBuffer(desc) =
            let id = allocId ()
            let resId = allocRes ()
            let size = max 16UL desc.Size
            let mutable bind = 0u
            if desc.Usage.HasFlag BufferUsage.Vertex then bind <- bind ||| Pipe.BindVertexBuffer
            if desc.Usage.HasFlag BufferUsage.Index then bind <- bind ||| Pipe.BindIndexBuffer
            if desc.Usage.HasFlag BufferUsage.Uniform then bind <- bind ||| Pipe.BindConstantBuffer
            if desc.Usage.HasFlag BufferUsage.Storage then bind <- bind ||| Pipe.BindShaderBuffer
            if bind = 0u then bind <- Pipe.BindVertexBuffer
            transport.CreateResource(resId, {
                Target = Pipe.Buffer; Format = Pipe.FmtR8Unorm; Bind = bind
                Width = uint32 size; Height = 1u; Depth = 1u
                ArraySize = 1u; LastLevel = 0u; NrSamples = 0u; Flags = 0u
            })
            buffers.[id] <- { ResId = resId; Size = size; Usage = desc.Usage; Shadow = Array.zeroCreate<byte> (int size) }
            { Id = id }

        member _.DestroyBuffer(buf) =
            match buffers.TryGetValue buf.Id with
            | true, bo ->
                buffers.Remove buf.Id |> ignore
                transport.DestroyResource bo.ResId
            | _ -> ()

        member _.WriteBuffer(buf, offset, data) =
            match buffers.TryGetValue buf.Id with
            | true, bo when data.Length > 0 ->
                let off = int offset
                let n = min data.Length (bo.Shadow.Length - off)
                if n > 0 && off >= 0 then
                    Buffer.BlockCopy(data, 0, bo.Shadow, off, n)
                    transport.UploadResource(bo.ResId, 0u, uint32 off, 0u, 0u, uint32 n, 1u, 1u, uint32 n,
                                             (if n = data.Length then data else data.[0 .. n - 1]))
            | _ -> ()

        member _.ReadBuffer(buf, offset, dst) =
            match buffers.TryGetValue buf.Id with
            | true, bo when dst.Length > 0 ->
                let off = int offset
                let n = min dst.Length (bo.Shadow.Length - off)
                if n > 0 && off >= 0 then
                    transport.DownloadResource(bo.ResId, 0u, uint32 off, 0u, 0u, uint32 n, 1u, 1u, uint32 n, dst)
            | _ -> ()

        member _.CreateTexture(desc) =
            let id = allocId ()
            let resId = allocRes ()
            let vFmt = textureFormatToVirgl desc.Format
            let target =
                match desc.Dimension with
                | TextureDimension.D1 -> Pipe.Texture1D
                | TextureDimension.D2 -> Pipe.Texture2D
                | TextureDimension.D3 -> Pipe.Texture3D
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
            let total = int w * int h * bytesPerTexel desc.Format
            textures.[id] <- {
                ResId = resId; Desc = desc; VirglFormat = vFmt
                Shadow = Array.zeroCreate<byte> total
                SurfaceHandle = 0u; SamplerViewHandle = 0u
            }
            { Id = id }

        member _.DestroyTexture(tex) =
            match textures.TryGetValue tex.Id with
            | true, t ->
                textures.Remove tex.Id |> ignore
                if t.SurfaceHandle <> 0u then pendingCmds.DestroyObject(ObjectType.Surface, t.SurfaceHandle)
                if t.SamplerViewHandle <> 0u then pendingCmds.DestroyObject(ObjectType.SamplerView, t.SamplerViewHandle)
                transport.DestroyResource t.ResId
            | _ -> ()

        member _.WriteTexture(tex, data, rowStride, width, height) =
            match textures.TryGetValue tex.Id with
            | true, t when data.Length > 0 ->
                let n = min data.Length t.Shadow.Length
                Buffer.BlockCopy(data, 0, t.Shadow, 0, n)
                transport.UploadResource(t.ResId, 0u, 0u, 0u, 0u, width, height, 1u, rowStride, data)
            | _ -> ()

        member _.CreateTextureView(tex, desc) =
            let id = allocId ()
            let fmt =
                match desc.Format with
                | Some f -> f
                | Option.None ->
                    match textures.TryGetValue tex.Id with
                    | true, t -> t.Desc.Format
                    | _ -> TextureFormat.RGBA8Unorm
            views.[id] <- {
                TexId = tex.Id; Format = fmt
                BaseMip = desc.BaseMipLevel; BaseLayer = desc.BaseArrayLayer; ArrayLayers = max 1u desc.ArrayLayerCount
            }
            { Id = id }

        member _.DestroyTextureView(view) =
            views.Remove view.Id |> ignore

        member _.CreateSampler(desc) =
            let id = allocId ()
            let h = allocObj ()
            let mipFilter =
                match desc.MipmapFilter with
                | FilterMode.Nearest -> Pipe.MipFilterNearest
                | FilterMode.Linear -> Pipe.MipFilterLinear
            pendingCmds.CreateSamplerState(
                h,
                addressModeToPipe desc.AddressModeU,
                addressModeToPipe desc.AddressModeV,
                addressModeToPipe desc.AddressModeW,
                filterModeToPipe desc.MinFilter,
                filterModeToPipe desc.MagFilter,
                mipFilter,
                uint32 (max 1.0f desc.MaxAnisotropy),
                desc.Compare)
            samplers.[id] <- { Handle = h; Desc = desc }
            { Id = id }

        member _.DestroySampler(smp) =
            match samplers.TryGetValue smp.Id with
            | true, s ->
                samplers.Remove smp.Id |> ignore
                pendingCmds.DestroyObject(ObjectType.SamplerState, s.Handle)
            | _ -> ()

        member _.CreateShaderModule(desc) =
            let kRes =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bs -> Gpu.IrBinary.decode bs
            match kRes with
            | Error e -> Error e
            | Ok k ->
            match emitTgsiWithInfo k with
            | Error e -> Error e
            | Ok tgsi ->
                let id = allocId ()
                let h = allocObj ()
                pendingCmds.CreateShader(h, tgsi.PipeShaderType, tgsi.Text, uint32 tgsi.SharedBytes)
                shaders.[id] <- { Tgsi = tgsi; Handle = h }
                Ok { Id = id }

        member _.DestroyShaderModule(sm) =
            match shaders.TryGetValue sm.Id with
            | true, s ->
                shaders.Remove sm.Id |> ignore
                pendingCmds.DestroyObject(ObjectType.Shader, s.Handle)
            | _ -> ()

        member _.CreateBindGroupLayout(desc) =
            let id = allocId ()
            bgls.[id] <- { Entries = desc.Entries }
            { Id = id }

        member _.DestroyBindGroupLayout(bgl) =
            bgls.Remove bgl.Id |> ignore

        member _.CreateBindGroup(desc) =
            let id = allocId ()
            let layout = match bgls.TryGetValue desc.Layout.Id with true, l -> l.Entries | _ -> [||]
            let entries = desc.Entries |> Array.map (fun e -> e.Binding, e.Resource) |> Map.ofArray
            bgs.[id] <- { Layout = layout; Entries = entries }
            { Id = id }

        member _.DestroyBindGroup(bg) =
            bgs.Remove bg.Id |> ignore

        member _.CreateRenderPipeline(desc) =
            match shaders.TryGetValue desc.VertexShader.Id with
            | false, _ -> Error "missing vertex shader module"
            | true, vs ->
                let fsOpt =
                    match desc.FragmentShader with
                    | Some fm ->
                        match shaders.TryGetValue fm.Id with
                        | true, fs -> Some fs
                        | _ -> Option.None
                    | Option.None -> Option.None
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
                | Some ds -> pendingCmds.CreateDsa(dsaH, true, ds.DepthWriteEnabled, ds.DepthCompare)
                | Option.None -> pendingCmds.CreateDsa(dsaH, false, false, CompareFunction.Always)

                let elements = List<uint32 * uint32 * uint32 * uint32>()
                let vbLocs = List<uint32 * uint64>()
                desc.VertexBuffers |> Array.iteri (fun slotIdx vbl ->
                    let slot = uint32 slotIdx
                    let divisor = match vbl.StepMode with VertexStepMode.Instance -> 1u | VertexStepMode.Vertex -> 0u
                    vbLocs.Add(slot, vbl.ArrayStride)
                    for attr in vbl.Attributes do
                        elements.Add(uint32 attr.Offset, divisor, slot, vertexFormatToVirgl attr.Format))
                pendingCmds.CreateVertexElements(veH, elements.ToArray())

                renderPipes.[id] <- {
                    Desc = desc; Vs = vs; Fs = fsOpt
                    BlendHandle = blendH; RasterHandle = rasterH; DsaHandle = dsaH; VeHandle = veH
                    VbLocations = vbLocs.ToArray()
                }
                Ok { Id = id }

        member _.DestroyRenderPipeline(rp) =
            match renderPipes.TryGetValue rp.Id with
            | true, p ->
                renderPipes.Remove rp.Id |> ignore
                pendingCmds.DestroyObject(ObjectType.Blend, p.BlendHandle)
                pendingCmds.DestroyObject(ObjectType.Rasterizer, p.RasterHandle)
                pendingCmds.DestroyObject(ObjectType.Dsa, p.DsaHandle)
                pendingCmds.DestroyObject(ObjectType.VertexElements, p.VeHandle)
            | _ -> ()

        member _.CreateComputePipeline(desc) =
            match shaders.TryGetValue desc.Shader.Id with
            | false, _ -> Error "missing compute shader module"
            | true, cs ->
                let id = allocId ()
                computePipes.[id] <- { Desc = desc; Cs = cs }
                Ok { Id = id }

        member _.DestroyComputePipeline(cp) =
            computePipes.Remove cp.Id |> ignore

        member _.CreateCommandEncoder() =
            let ops = List<CmdOp>()
            { new IGpuCommandEncoder with
                member _.BeginRenderPass(desc) =
                    let pops = List<PassOp>()
                    { new IGpuRenderPass with
                        member _.SetPipeline(p) = pops.Add(PSetPipeline p.Id)
                        member _.SetBindGroup(s, bg) = pops.Add(PSetBindGroup(s, bg.Id))
                        member _.SetVertexBuffer(s, b, o) = pops.Add(PSetVertexBuffer(s, b.Id, o))
                        member _.SetIndexBuffer(b, f, o) = pops.Add(PSetIndexBuffer(b.Id, f, o))
                        member _.SetViewport(x, y, w, h, mn, mx) = pops.Add(PSetViewport(x, y, w, h, mn, mx))
                        member _.SetScissorRect(x, y, w, h) = pops.Add(PSetScissor(x, y, w, h))
                        member _.SetBlendConstant(c) = pops.Add(PSetBlendColor c)
                        member _.SetStencilReference(r) = pops.Add(PSetStencilRef r)
                        member _.Draw(c, i, fv, fi) = pops.Add(PDraw(c, i, fv, fi))
                        member _.DrawIndexed(c, i, fi, bias, fInst) = pops.Add(PDrawIndexed(c, i, fi, bias, fInst))
                        member _.End() = ops.Add(CmdRenderPass(desc, List.ofSeq pops)) }
                member _.BeginComputePass(_label) =
                    let cops = List<ComputeOp>()
                    { new IGpuComputePass with
                        member _.SetPipeline(p) = cops.Add(CSetPipeline p.Id)
                        member _.SetBindGroup(s, bg) = cops.Add(CSetBindGroup(s, bg.Id))
                        member _.DispatchWorkgroups(x, y, z) = cops.Add(CDispatch(x, y, z))
                        member _.End() = ops.Add(CmdComputePass(List.ofSeq cops)) }
                member _.PrepareSampledTexture(_tex) = ()
                member _.CopyBufferToBuffer(src, sOff, dst, dOff, size) =
                    ops.Add(CmdCopyBufToBuf(src.Id, sOff, dst.Id, dOff, size))
                member _.CopyBufferToTexture(src, sOff, stride, dst, x, y, w, h) =
                    ops.Add(CmdCopyBufToTex(src.Id, sOff, stride, dst.Id, x, y, w, h))
                member _.CopyTextureToBuffer(src, x, y, w, h, dst, dOff, stride) =
                    ops.Add(CmdCopyTexToBuf(src.Id, x, y, w, h, dst.Id, dOff, stride))
                member _.CopyTextureToTexture(src, dst, w, h) =
                    ops.Add(CmdCopyTexToTex(src.Id, dst.Id, w, h))
                member _.Finish() =
                    let id = allocId ()
                    cmdBufs.[id] <- List.ofSeq ops
                    { Id = id } }

        member _.Submit(cbs) =
            let cb = VirglCommandBuffer()
            if pendingCmds.Count > 0 then
                cb.EmitRange(pendingCmds.ToArray())
                pendingCmds.ClearBuffer()

            for c in cbs do
                match cmdBufs.TryGetValue c.Id with
                | false, _ -> ()
                | true, ops ->
                    cmdBufs.Remove c.Id |> ignore
                    for op in ops do
                        match op with
                        | CmdRenderPass(desc, pops) -> recordRenderPass cb desc pops
                        | CmdComputePass(cops) -> recordComputePass cb cops
                        | CmdCopyBufToBuf(srcId, sOff, dstId, dOff, size) ->
                            match buffers.TryGetValue srcId, buffers.TryGetValue dstId with
                            | (true, s), (true, d) ->
                                cb.ResourceCopyRegion(d.ResId, 0u, uint32 dOff, 0u, 0u, s.ResId, 0u, uint32 sOff, 0u, 0u, uint32 size, 1u, 1u)
                                let n = min (int size) (min (s.Shadow.Length - int sOff) (d.Shadow.Length - int dOff))
                                if n > 0 then Buffer.BlockCopy(s.Shadow, int sOff, d.Shadow, int dOff, n)
                            | _ -> ()
                        | CmdCopyBufToTex(srcId, sOff, stride, dstId, x, y, w, h) ->
                            match buffers.TryGetValue srcId, textures.TryGetValue dstId with
                            | (true, s), (true, d) ->
                                let byteLen = int stride * int h
                                let slice = Array.zeroCreate<byte> byteLen
                                let n = min byteLen (s.Shadow.Length - int sOff)
                                if n > 0 then Buffer.BlockCopy(s.Shadow, int sOff, slice, 0, n)
                                cb.ResourceInlineWrite(d.ResId, 0u, 0u, stride, 0u, x, y, 0u, w, h, 1u, slice)
                            | _ -> ()
                        | CmdCopyTexToBuf(srcId, x, y, w, h, dstId, dOff, stride) ->
                            match textures.TryGetValue srcId, buffers.TryGetValue dstId with
                            | (true, s), (true, d) ->
                                if cb.Count > 0 then
                                    let f = transport.Submit3d (cb.ToArray())
                                    cb.ClearBuffer()
                                    transport.WaitFence(f, UInt64.MaxValue) |> ignore
                                let byteLen = int stride * int h
                                let tmp = Array.zeroCreate<byte> byteLen
                                transport.DownloadResource(s.ResId, 0u, x, y, 0u, w, h, 1u, stride, tmp)
                                let n = min byteLen (d.Shadow.Length - int dOff)
                                if n > 0 then
                                    Buffer.BlockCopy(tmp, 0, d.Shadow, int dOff, n)
                                    transport.UploadResource(d.ResId, 0u, uint32 dOff, 0u, 0u, uint32 n, 1u, 1u, uint32 n,
                                                             (if n = tmp.Length then tmp else tmp.[0 .. n - 1]))
                            | _ -> ()
                        | CmdCopyTexToTex(srcId, dstId, w, h) ->
                            match textures.TryGetValue srcId, textures.TryGetValue dstId with
                            | (true, s), (true, d) ->
                                cb.Blit(0xFu, Pipe.FilterNearest, false, 0u, 0u, w, h,
                                        d.ResId, 0u, d.VirglFormat, 0u, 0u, 0u, w, h, 1u,
                                        s.ResId, 0u, s.VirglFormat, 0u, 0u, 0u, w, h, 1u)
                            | _ -> ()

            if cb.Count > 0 then
                lastFence <- transport.Submit3d (cb.ToArray())
            { Id = lastFence }

        member _.WaitFence(fence, timeoutNs) =
            if fence.Id = 0UL then true
            else transport.WaitFence(fence.Id, timeoutNs)

        member _.WaitIdle() =
            flushPendingOnly ()
            if lastFence <> 0UL then
                transport.WaitFence(lastFence, UInt64.MaxValue) |> ignore

        member _.Dispose() =
            if not disposed then
                disposed <- true
                flushPendingOnly ()

// --- Pure exported sample scene builder (for rbt-os QEMU virglrenderer) -----

module VirglDevice =

    /// Build a complete, self-contained VirGL3D SUBMIT_3D word stream compiled
    /// from real Gpu.Ir vertex + fragment shaders via Gpu.Virgl.emitTgsi.
    /// Draws a colored triangle over a cleared background into `colorResId`
    /// using `vboResId` for inline vertex upload.
    let buildSampleSceneWordsFor (colorResId: uint32) (vboResId: uint32) (width: uint32) (height: uint32) : uint32[] =
        let vb = Builder()
        let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 4), 0))
        let col = vb.Fresh() in vb.Emit(Instr.LoadInput(col, Vec(F32, 4), 1))
        vb.Emit(Instr.StoreBuiltin(Builtin.Position, pos))
        vb.Emit(Instr.StoreOutput(0, col))
        vb.Emit(Instr.Return)
        let vsK : Kernel = {
            Name = "sample_vs"; Stage = Stage.Vertex
            Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "pos" }; { Index = 1; Ty = Vec(F32, 4); Name = "col" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
        }
        let fb = Builder()
        let vCol = fb.Fresh() in fb.Emit(Instr.LoadInput(vCol, Vec(F32, 4), 0))
        fb.Emit(Instr.StoreOutput(0, vCol))
        fb.Emit(Instr.Return)
        let fsK : Kernel = {
            Name = "sample_fs"; Stage = Stage.Fragment
            Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outCol" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
        }
        let vsTgsi = match emitTgsi vsK with Ok s -> s | Error e -> failwithf "sample VS TGSI: %s" e
        let fsTgsi = match emitTgsi fsK with Ok s -> s | Error e -> failwithf "sample FS TGSI: %s" e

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
        cb.SetViewportState(0u, hw, hh, 0.5f, hw, hh, 0.5f)
        cb.Clear(Pipe.ClearColor0, 0.1f, 0.15f, 0.25f, 1.0f, 1.0, 0u)

        // 3 vertices: pos (vec4) + color (vec4) = 32 bytes/vertex, 96 bytes total
        let verts = [|
             0.0f; -0.7f; 0.0f; 1.0f;   1.0f; 0.0f; 0.0f; 1.0f;
            -0.7f;  0.7f; 0.0f; 1.0f;   0.0f; 1.0f; 0.0f; 1.0f;
             0.7f;  0.7f; 0.0f; 1.0f;   0.0f; 0.0f; 1.0f; 1.0f
        |]
        let vBytes = Array.zeroCreate<byte> (verts.Length * 4)
        Buffer.BlockCopy(verts, 0, vBytes, 0, vBytes.Length)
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
