module Rbt.Gpu.Software.SoftwareDevice

open System
open System.Collections.Generic
#if !RBT
open System.Numerics
#endif
open Gpu.RbtCompat
open Rbt.Gpu.Device
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Shader
open Rbt.Gpu.Software.Raster

let mutable private nextDevice = 0L

let private result f =
    try Ok (f ()) with :? InvalidOperationException as e -> Error e.Message

let private withoutSrgb = function
    | RGBA8UnormSrgb -> RGBA8Unorm
    | BGRA8UnormSrgb -> BGRA8Unorm
    | format -> format

type private Commands = { Dependencies: HashSet<uint64>; Steps: ResizeArray<unit -> unit> }
type private Group = { Layout: GpuBindGroupLayout; Values: BindGroupEntry[] }
type private Texels = Plane of Image | Layers of Image[] | Faces of Image[]

type private SoftwareComputePass
    (
        setPipeline: GpuComputePipeline -> unit,
        setBindGroup: uint32 -> GpuBindGroup -> unit,
        dispatchWorkgroups: uint32 -> uint32 -> uint32 -> unit,
        endPass: unit -> unit
    ) =
    interface IGpuComputePass with
        member _.SetPipeline p = setPipeline p
        member _.SetBindGroup(i, g) = setBindGroup i g
        member _.DispatchWorkgroups(x, y, z) = dispatchWorkgroups x y z
        member _.End() = endPass ()

type private SoftwareRenderPass
    (
        setPipeline: GpuRenderPipeline -> unit,
        setBindGroup: uint32 -> GpuBindGroup -> unit,
        setVertexBuffer: uint32 -> GpuBuffer -> uint64 -> unit,
        setIndexBuffer: GpuBuffer -> IndexFormat -> uint64 -> unit,
        setViewport: float32 -> float32 -> float32 -> float32 -> float32 -> float32 -> unit,
        setScissorRect: uint32 -> uint32 -> uint32 -> uint32 -> unit,
        setBlendConstant: Color4 -> unit,
        setStencilReference: uint32 -> unit,
        setStencilReferences: byte -> byte -> unit,
        setDepthBias: float32 -> float32 -> unit,
        draw: uint32 -> uint32 -> uint32 -> uint32 -> unit,
        drawIndexed: uint32 -> uint32 -> uint32 -> int32 -> uint32 -> unit,
        endPass: unit -> unit
    ) =
    interface IGpuRenderPass with
        member _.SetPipeline p = setPipeline p
        member _.SetBindGroup(i, g) = setBindGroup i g
        member _.SetVertexBuffer(i, b, off) = setVertexBuffer i b off
        member _.SetIndexBuffer(b, fmt, off) = setIndexBuffer b fmt off
        member _.SetViewport(x, y, vw, vh, n, f) = setViewport x y vw vh n f
        member _.SetScissorRect(x, y, sw, sh) = setScissorRect x y sw sh
        member _.SetBlendConstant c = setBlendConstant c
        member _.SetStencilReference r = setStencilReference r
#if RBT
        member _.SetStencilReferences(front, back) = setStencilReferences front back
#endif
        member _.Draw(n, m, v, i) = draw n m v i
        member _.DrawIndexed(n, m, v, b, i) = drawIndexed n m v b i
        member _.End() = endPass ()
    interface IStencilRenderPass with
        member _.SetStencilReferences(front, back) = setStencilReferences front back
    interface IDepthBiasRenderPass with
        member _.SetDepthBias(constantFactor, slopeFactor) = setDepthBias constantFactor slopeFactor

type private SoftwareCommandEncoder
    (
        beginComputePass: string -> IGpuComputePass,
        beginRenderPass: RenderPassDescriptor -> IGpuRenderPass,
        prepareSampledTexture: GpuTexture -> unit,
        copyBufferToBuffer: GpuBuffer -> uint64 -> GpuBuffer -> uint64 -> uint64 -> unit,
        copyBufferToTexture: GpuBuffer -> uint64 -> uint32 -> GpuTexture -> uint32 -> uint32 -> uint32 -> uint32 -> unit,
        copyTextureToBuffer: GpuTexture -> uint32 -> uint32 -> uint32 -> uint32 -> GpuBuffer -> uint64 -> uint32 -> unit,
        copyTextureToTexture: GpuTexture -> GpuTexture -> uint32 -> uint32 -> unit,
        finish: unit -> GpuCommandBuffer
    ) =
    interface IGpuCommandEncoder with
        member _.BeginComputePass s = beginComputePass s
        member _.BeginRenderPass d = beginRenderPass d
        member _.PrepareSampledTexture t = prepareSampledTexture t
        member _.CopyBufferToBuffer(src, a, dst, b, n) = copyBufferToBuffer src a dst b n
        member _.CopyBufferToTexture(src, off, pitch, dst, x, y, w, h) = copyBufferToTexture src off pitch dst x y w h
        member _.CopyTextureToBuffer(src, x, y, w, h, dst, off, pitch) = copyTextureToBuffer src x y w h dst off pitch
        member _.CopyTextureToTexture(src, dst, w, h) = copyTextureToTexture src dst w h
        member _.Finish() = finish ()

// Handles are device-specific. Destroying a buffer/image invalidates all outstanding references,
// including those reached indirectly through views and bind groups.
type private Device() =
#if RBT
    let prefix =
        nextDevice <- nextDevice + 1L
        uint64 nextDevice <<< 32
#else
    let prefix = uint64 (Threading.Interlocked.Increment(&nextDevice)) <<< 32
#endif
    let mutable serial = 0u
    let mutable fence = 0u
    let mutable disposed = false
    let alive = HashSet<uint64>()
    let buffers = Dictionary<uint64,BufferUsage * byte[]>()
    let textures = Dictionary<uint64,TextureDescriptor * Texels>()
    let views = Dictionary<uint64,struct (GpuTexture * TextureFormat)>()
    let samplers = Dictionary<uint64,SamplerDescriptor>()
    let shaders = Dictionary<uint64,Shader>()
    let layouts = Dictionary<uint64,BindGroupLayoutEntry[]>()
    let groups = Dictionary<uint64,Group>()
    let graphics = Dictionary<uint64,Pipeline>()
    let compute = Dictionary<uint64,GpuBindGroupLayout[] * Shader>()
    let commands = Dictionary<uint64,Commands>()
    let check () = if disposed then raise (ObjectDisposedException "SoftwareDevice")
    let add (table:Dictionary<uint64,'a>) value =
        check ()
        require (serial <> UInt32.MaxValue) "Handle space exhausted"
        serial <- serial+1u
        let id = prefix ||| uint64 serial
        table.Add(id,value)
        alive.Add id |> ignore
        id
    let get (table:Dictionary<uint64,'a>) id =
        check ()
        match table.TryGetValue id with true,x -> x | _ -> invalidOp "Invalid, foreign or destroyed GPU handle"
    let remove (table:Dictionary<uint64,'a>) id =
        check ()
        require (table.Remove id) "Invalid, foreign or destroyed GPU handle"
        alive.Remove id |> ignore
    let buffer (b:GpuBuffer) usage =
        let u,data = get buffers b.Id
        require (u &&& usage = usage) "Incorrect buffer usage"
        data
    let texture (t:GpuTexture) usage =
        let d,texels = get textures t.Id
        require (d.Usage &&& usage = usage) "Incorrect texture usage"
        texels
    let plane t usage =
        match texture t usage with Plane image -> image | Layers ls -> ls[0] | Faces _ -> invalidOp "Expected a non-cube texture"
    // Shares the texture's bytes, but reads and writes them in the view's format.
    let viewed t format usage : Image = { plane t usage with Image.Format=format }
    let layoutEntries(ls:GpuBindGroupLayout[]) = Array.map (fun (l:GpuBindGroupLayout) -> get layouts l.Id) ls
    let resolve track expected resource =
        let view (v:GpuTextureView) usage =
            let struct (t,format) = get views v.Id
            track t.Id
            viewed t format usage
        match expected,resource with
        | (UniformBuffer | StorageBuffer _),BufferBinding(b,off,size) ->
            track b.Id
            let data = buffer b (if expected = UniformBuffer then BufferUsage.Uniform else BufferUsage.Storage)
            require (size > 0UL && off%4UL = 0UL) "Invalid buffer binding"
            range data.Length off size
            Storage { Bytes=data; Start=int off; Size=int size }
        | Sampler,SamplerBinding s -> Filter (get samplers s.Id)
        | SampledTexture,TextureViewBinding v ->
            let struct (t,format) = get views v.Id
            track t.Id
            match texture t TextureUsage.TextureBinding with
            | Plane image -> Texture({ image with Image.Format=format },Option.None)
            | Layers ls -> ArrayTexture(ls |> Array.map (fun im -> { im with Image.Format=format }), Option.None)
            | Faces faces -> CubeMap faces
        | StorageTexture,TextureViewBinding v -> Texture(view v TextureUsage.StorageBinding,Option.None)
        | CombinedImageSampler,CombinedImageSamplerBinding(v,s) ->
            let struct (t,format) = get views v.Id
            track t.Id
            let samp = get samplers s.Id
            match texture t TextureUsage.TextureBinding with
            | Plane image -> Texture({ image with Image.Format=format }, Some samp)
            | Layers ls -> ArrayTexture(ls |> Array.map (fun im -> { im with Image.Format=format }), Some samp)
            | Faces _ -> invalidOp "Expected a non-cube texture"
        | _ -> invalidOp "Resource does not match bind group layout"
    let encoder () =
        check ()
        let cmd = { Dependencies=HashSet(); Steps=ResizeArray() }
        let mutable finished = false
        let mutable inPass = false
        let track id = cmd.Dependencies.Add id |> ignore
        let idle () =
            check ()
            require (not finished && not inPass) "Encoder is finished or has an active pass"
        let start () =
            idle ()
            inPass <- true
            let mutable ended = false
            let active () =
                check ()
                require (not ended) "Pass has ended"
            let finish () =
                active ()
                ended <- true
                inPass <- false
            let bound = Dictionary<uint32,Group>()
            let bind (index,g:GpuBindGroup) =
                active ()
                bound[index] <- get groups g.Id
            let resources (expected:GpuBindGroupLayout[]) =
                let values = Bindings()
                for i = 0 to expected.Length-1 do
                    let layout = get layouts expected[i].Id
                    if layout.Length <> 0 then
                        match bound.TryGetValue(uint32 i) with
                        | true,g when g.Layout = expected[i] ->
                            for j = 0 to layout.Length-1 do
                                values.Add(struct(i,int layout[j].Binding),resolve track layout[j].Type g.Values[j].Resource)
                        | _ -> invalidOp "Missing or incompatible bind group"
                values
            active,finish,bind,resources
        let copyBuffer b usage =
            idle ()
            let data = buffer b usage
            track b.Id
            data
        let copyTexture t usage =
            idle ()
            let image = plane t usage
            track t.Id
            image
        SoftwareCommandEncoder(
            (fun _ ->
                let active,finish,bind,resources = start ()
                let mutable current = Option.None
                SoftwareComputePass(
                    (fun p -> active (); current <- Some (get compute p.Id)),
                    (fun i g -> bind (i,g)),
                    (fun x y z ->
                        active ()
                        require (max x (max y z) <= 65535u) "Dispatch dimensions too large"
                        match current with
                        | Option.None -> invalidOp "No compute pipeline set"
                        | Some (ls,p) ->
                            let b = resources ls
                            validateTextures p b
                            if x <> 0u && y <> 0u && z <> 0u then cmd.Steps.Add(fun () -> Execution.dispatch p b (int x) (int y) (int z))),
                    (fun () -> finish ())) :> IGpuComputePass),
            (fun desc ->
                idle ()
                let attachments = HashSet<uint64>()
                let attach depth (v:GpuTextureView) =
                    let struct (t,format) = get views v.Id
                    require (attachments.Add t.Id) "Aliased render attachment"
                    let img = viewed t format TextureUsage.RenderAttachment
                    track t.Id
                    require (depthFormat img.Format = depth) "Wrong attachment format"
                    img
                let colors = Array.map (fun (c:RenderPassColorAttachment) -> attach false c.View) desc.ColorAttachments
                let depth = desc.DepthStencilAttachment |> Option.map (fun a -> attach true a.View)
                let first = if colors.Length > 0 then colors[0] else (match depth with Some t -> t | Option.None -> invalidOp "Empty render pass")
                let w,h = first.Width,first.Height
                let sameSize (a:Image) = a.Width = w && a.Height = h
                require (Array.forall sameSize colors && Option.forall sameSize depth) "Attachment dimensions differ"
                let target = { Colors=colors; Depth=depth; W=w; H=h }
                let active,finish,bind,resources = start ()
                let discard = ResizeArray<unit -> unit>()
                for i = 0 to colors.Length-1 do
                    let t,c = colors[i],desc.ColorAttachments[i]
                    if c.LoadOp = Clear then cmd.Steps.Add(fun () -> t.Clear(color c.ClearValue))
                    if c.StoreOp = Discard then discard.Add(fun () -> for di = 0 to t.Data.Length - 1 do t.Data.[di] <- 0uy)
                match depth,desc.DepthStencilAttachment with
                | Some t,Some a ->
                    let stencil value = for i in 3 .. 4 .. t.Data.Length-1 do t.Data[i] <- byte value
                    if a.DepthLoadOp = Clear then
                        require (a.DepthClearValue >= 0f && a.DepthClearValue <= 1f) "Invalid depth clear"
                        cmd.Steps.Add(fun () -> t.Clear(scalar a.DepthClearValue))
                    if a.DepthStoreOp = Discard then discard.Add(fun () -> t.Clear Vector4.Zero)
                    if t.Format = Depth24PlusStencil8 then
                        if a.StencilLoadOp = Clear then cmd.Steps.Add(fun () -> stencil a.StencilClearValue)
                        if a.StencilStoreOp = Discard then discard.Add(fun () -> stencil 0u)
                | _ -> ()
                let mutable current = Option.None
                let mutable viewport = { X=0f; Y=0f; W=float32 w; H=float32 h; Near=0f; Far=1f }
                let mutable scissor = { Left=0; Top=0; Right=w; Bottom=h }
                let mutable blend = Vector4.Zero
                let mutable stencilRefFront = 0uy
                let mutable stencilRefBack = 0uy
                let mutable depthBiasConstant = 0f
                let mutable depthBiasSlope = 0f
                let mutable indices = Option.None
                let vertices = Dictionary<uint32,Slice>()
                let slice b off usage =
                    let bytes = buffer b usage
                    range bytes.Length off 0UL
                    track b.Id
                    { Bytes=bytes; Start=int off; Size=bytes.Length-int off }
                let record indexed count instances first baseVertex firstInstance =
                    active ()
                    require (count <= uint32 Int32.MaxValue && instances <= uint32 Int32.MaxValue &&
                             uint64 first + uint64 count <= 0x100000000UL && uint64 firstInstance + uint64 instances <= 0x100000000UL) "Invalid draw range"
                    let p:Pipeline = match current with Some p -> p | Option.None -> invalidOp "No render pipeline set"
                    let vb = Array.init p.Desc.VertexBuffers.Length (fun i ->
                        match vertices.TryGetValue(uint32 i) with true,b -> b | _ -> invalidOp "Missing vertex buffer")
                    let ib =
                        if not indexed then Option.None else
                        match indices with
                        | Some (fmt,(b:Slice)) ->
                            let stride = if fmt = IndexFormat.Uint16 then 2UL else 4UL
                            range b.Size (uint64 first*stride) (uint64 count*stride)
                            indices
                        | Option.None -> invalidOp "Missing index buffer"
                    let bindings = resources p.Desc.BindGroupLayouts
                    validateTextures p.VS bindings
                    match p.FS with Some fs -> validateTextures fs bindings | Option.None -> ()
                    for r in bindings.Values do
                        match r with
                        | Texture(t,_) ->
                            // Views of one texture are separate images over the same bytes.
                            let aliases (a:Image) = obj.ReferenceEquals(t.Data,a.Data)
                            require (not (Array.exists aliases colors || Option.exists aliases depth)) "Render attachment feedback loop"
                        | _ -> ()
                    let d = { Pipeline=p; Vertices=vb; Indices=ib; Viewport=viewport; Scissor=scissor; Blend=blend
                              StencilRefFront=stencilRefFront; StencilRefBack=stencilRefBack
                              DepthBiasConstant=depthBiasConstant; DepthBiasSlope=depthBiasSlope
                              Count=int count; Instances=int instances; First=first; Base=baseVertex; FirstInstance=firstInstance; Bindings=bindings }
                    if count <> 0u && instances <> 0u then cmd.Steps.Add(fun () -> draw target d)
                SoftwareRenderPass(
                    (fun p ->
                        active ()
                        let pipeline = get graphics p.Id
                        compatible pipeline target
                        current <- Some pipeline),
                    (fun i g -> bind (i,g)),
                    (fun i b off -> active (); vertices[i] <- slice b off BufferUsage.Vertex),
                    (fun b fmt off ->
                        active ()
                        require (off % (if fmt = IndexFormat.Uint16 then 2UL else 4UL) = 0UL) "Misaligned index offset"
                        indices <- Some(fmt,slice b off BufferUsage.Index)),
                    (fun x y vw vh n f ->
                        active ()
                        require (abs x <= 1e8f && abs y <= 1e8f && vw >= 0f && vw <= 1e8f && vh >= 0f && vh <= 1e8f && n >= 0f && n <= 1f && f >= 0f && f <= 1f) "Invalid viewport"
                        viewport <- { X=x; Y=y; W=vw; H=vh; Near=n; Far=f }),
                    (fun x y sw sh ->
                        active ()
                        require (uint64 x+uint64 sw <= uint64 w && uint64 y+uint64 sh <= uint64 h) "Invalid scissor"
                        scissor <- { Left=int x; Top=int y; Right=int (x+sw); Bottom=int (y+sh) }),
                    (fun c -> active (); blend <- color c),
                    (fun r -> active (); let b = byte (r &&& 0xFFu) in stencilRefFront <- b; stencilRefBack <- b),
                    (fun front back -> active (); stencilRefFront <- front; stencilRefBack <- back),
                    (fun constantFactor slopeFactor -> active (); depthBiasConstant <- constantFactor; depthBiasSlope <- slopeFactor),
                    (fun n m v i -> record false n m v 0 i),
                    (fun n m v b i -> record true n m v b i),
                    (fun () -> finish (); cmd.Steps.AddRange discard)) :> IGpuRenderPass),
            (fun t ->
                idle ()
                texture t TextureUsage.TextureBinding |> ignore
                track t.Id),
            (fun src a dst b n ->
                let s,d = copyBuffer src BufferUsage.CopySrc,copyBuffer dst BufferUsage.CopyDst
                range s.Length a n
                range d.Length b n
                require (src <> dst || a+n <= b || b+n <= a) "Overlapping buffer copy"
                cmd.Steps.Add(fun () -> Array.blit s (int a) d (int b) (int n))),
            (fun src off pitch dst x y w h ->
                let s,d = copyBuffer src BufferUsage.CopySrc,copyTexture dst TextureUsage.CopyDst
                cmd.Steps.Add(transfer true d x y w h s off pitch)),
            (fun src x y w h dst off pitch ->
                let s,d = copyTexture src TextureUsage.CopySrc,copyBuffer dst BufferUsage.CopyDst
                cmd.Steps.Add(transfer false s x y w h d off pitch)),
            (fun src dst w h ->
                let s,d = copyTexture src TextureUsage.CopySrc,copyTexture dst TextureUsage.CopyDst
                require (s.Format = d.Format && src <> dst) "Incompatible texture copy"
                region s 0u 0u w h
                cmd.Steps.Add(transfer true d 0u 0u w h s.Data 0UL (uint32 (s.Width*pixelBytes s.Format)))),
            (fun () ->
                idle ()
                finished <- true
                { Id=add commands cmd })) :> IGpuCommandEncoder

    interface IGpuDevice with
        member _.DeviceName = "Rbt Software (CPU)"
        member _.CreateBuffer d =
            check ()
            require (d.Size > 0UL && d.Size <= uint64 maxArrayLength && d.Usage <> BufferUsage.None && uint32 d.Usage <= 127u) "Invalid buffer descriptor"
            { Id=add buffers (d.Usage,Array.zeroCreate (int d.Size)) }
        member _.DestroyBuffer b = remove buffers b.Id
        member _.WriteBuffer(b,off,data) =
            let dst = buffer b BufferUsage.CopyDst
            range dst.Length off (uint64 data.Length)
            Array.blit data 0 dst (int off) data.Length
        member _.ReadBuffer(b,off,data) =
            let src = buffer b BufferUsage.None
            range src.Length off (uint64 data.Length)
            Array.blit src (int off) data 0 data.Length
#if !RBT
        member _.ReadBufferSpan(b,off,data) =
            let src = buffer b BufferUsage.None
            range src.Length off (uint64 data.Length)
            if data.Length > 0 then
                System.ReadOnlySpan<byte>(src, int off, data.Length).CopyTo(data)
#endif
        member _.CreateTexture d =
            check ()
            require (d.Usage <> TextureUsage.None && uint32 d.Usage <= 31u) "Invalid texture usage"
            let texels =
                if d.Dimension = TextureDimension.Cube then Faces (cubeFaces d)
                elif d.Dimension = TextureDimension.D2 && d.DepthOrArrayLayers > 1u then Layers (arrayImages d)
                else Plane (image d)
            { Id=add textures (d,texels) }
        member _.DestroyTexture t = remove textures t.Id
        member _.WriteTexture(t,data,pitch,w,h) = transfer true (plane t TextureUsage.CopyDst) 0u 0u w h data 0UL pitch ()
        member _.CreateTextureView(t,d) =
            let desc,texels = get textures t.Id
            let format = defaultArg d.Format desc.Format
            let valid =
                match texels with
                | Faces _ -> CubeRules.validView desc d
                | Plane _ | Layers _ ->
                    d.BaseMipLevel = 0u
                    && d.MipLevelCount <= desc.MipLevelCount
                    && d.BaseArrayLayer < desc.DepthOrArrayLayers
                    && d.BaseArrayLayer + max 1u d.ArrayLayerCount <= desc.DepthOrArrayLayers
                    && withoutSrgb format = withoutSrgb desc.Format
            require valid "Unsupported view range or format"
            { Id=add views (struct (t,format)) }
        member _.DestroyTextureView v = remove views v.Id
        member _.CreateSampler s =
            require (s.MaxAnisotropy >= 0f && s.MaxAnisotropy <= 1f && s.Compare.IsNone) "Comparison and anisotropic samplers are unsupported"
            { Id=add samplers s }
        member _.DestroySampler s = remove samplers s.Id
        member _.CreateShaderModule d =
            let k = match d.Source with IrKernel kernel -> Ok kernel | IrBytes bytes -> Gpu.IrBinary.decode bytes
            k |> resultBind (fun kernel -> result (fun () -> { Id=add shaders (compile kernel) } : GpuShaderModule))
        member _.DestroyShaderModule s = remove shaders s.Id
        member _.CreateBindGroupLayout d =
            let seen = HashSet<uint32>()
            for e in d.Entries do
                require (e.Binding <= uint32 Int32.MaxValue && seen.Add e.Binding && e.Visibility <> ShaderStage.None && uint32 e.Visibility <= 7u) "Invalid layout entry"
            { Id=add layouts (Array.copy d.Entries) }
        member _.DestroyBindGroupLayout l = remove layouts l.Id
        member _.CreateBindGroup d =
            let layout = get layouts d.Layout.Id
            require (d.Entries.Length = layout.Length) "Wrong number of bindings"
            let values = layout |> Array.map (fun e ->
                match d.Entries |> Array.tryFind (fun a -> e.Binding = a.Binding) with
                | Some a -> resolve ignore e.Type a.Resource |> ignore; a
                | Option.None -> invalidOp "Missing binding")
            { Id=add groups { Layout=d.Layout; Values=values } }
        member _.DestroyBindGroup g = remove groups g.Id
        member _.CreateRenderPipeline d =
            result (fun () ->
                let p = pipeline d Option.None (layoutEntries d.BindGroupLayouts) (get shaders d.VertexShader.Id) (d.FragmentShader |> Option.map (fun s -> get shaders s.Id))
                { Id=add graphics p } : GpuRenderPipeline)
#if RBT
        member _.CreateStencilRenderPipeline(d, stencil) =
            result (fun () ->
                let p = pipeline d (Some stencil) (layoutEntries d.BindGroupLayouts) (get shaders d.VertexShader.Id) (d.FragmentShader |> Option.map (fun s -> get shaders s.Id))
                { Id=add graphics p } : GpuRenderPipeline)
        member _.WriteTextureLayer(t,layer,data,offset,pitch,x,y,w,h) =
            match get textures t.Id with
            | desc,Faces faces ->
                require (CubeRules.validWrite desc layer (uint64 data.Length) offset pitch x y w h) "Invalid cube texture write"
                transfer true faces[int layer] x y w h data offset pitch ()
            | desc,Layers ls ->
                require (desc.Usage &&& TextureUsage.CopyDst = TextureUsage.CopyDst && layer < uint32 ls.Length) "Invalid array texture write"
                transfer true ls[int layer] x y w h data offset pitch ()
            | _ -> invalidOp "Expected a cube or array texture"
#endif
        member _.DestroyRenderPipeline p = remove graphics p.Id
        member _.CreateComputePipeline d =
            result (fun () ->
                let s = get shaders d.Shader.Id
                match s.Kernel.Stage with Gpu.Ir.Compute _ -> () | _ -> invalidOp "Expected compute shader"
                validateLayout (layoutEntries d.BindGroupLayouts) d.EntryPoint s
                { Id=add compute (Array.copy d.BindGroupLayouts,s) } : GpuComputePipeline)
        member _.DestroyComputePipeline p = remove compute p.Id
        member _.CreateCommandEncoder() = encoder ()
        member _.Submit batch =
            check ()
            require (fence <> UInt32.MaxValue) "Fence space exhausted"
            let seen = HashSet<uint64>()
            let work = batch |> Array.map (fun c ->
                let cmd = get commands c.Id
                let mutable allAlive = true
                for dep in cmd.Dependencies do
                    if not (alive.Contains dep) then allAlive <- false
                require (seen.Add c.Id && allAlive) "Repeated command buffer or destroyed dependency"
                cmd)
            for c in batch do remove commands c.Id
            for cmd in work do
                for step in cmd.Steps do step ()
            fence <- fence+1u
            { Id=prefix ||| uint64 fence }
        member _.WaitFence(f,_) =
            check ()
            require (f.Id > prefix && f.Id <= prefix + uint64 fence) "Unknown fence"
            true
        member _.WaitIdle() = check ()
        member _.Dispose() =
            disposed <- true
            alive.Clear()
            buffers.Clear()
            textures.Clear()
            views.Clear()
            samplers.Clear()
            shaders.Clear()
            layouts.Clear()
            groups.Clear()
            graphics.Clear()
            compute.Clear()
            commands.Clear()

    interface IStencilDevice with
        member _.CreateStencilRenderPipeline(d, stencil) =
            result (fun () ->
                let p = pipeline d (Some stencil) (layoutEntries d.BindGroupLayouts) (get shaders d.VertexShader.Id) (d.FragmentShader |> Option.map (fun s -> get shaders s.Id))
                { Id=add graphics p } : GpuRenderPipeline)

    interface ITextureLayerWriter with
        member _.WriteTextureLayer(t,layer,data,offset,pitch,x,y,w,h) =
            match get textures t.Id with
            | desc,Faces faces ->
                require (CubeRules.validWrite desc layer (uint64 data.Length) offset pitch x y w h) "Invalid cube texture write"
                transfer true faces[int layer] x y w h data offset pitch ()
            | desc,Layers ls ->
                require (desc.Usage &&& TextureUsage.CopyDst = TextureUsage.CopyDst && layer < uint32 ls.Length) "Invalid array texture write"
                transfer true ls[int layer] x y w h data offset pitch ()
            | _ -> invalidOp "Expected a cube or array texture"

#if !RBT
    interface ISliceTransferDevice with
        member _.WriteBufferMemory(b, off, data) =
            let dst = buffer b BufferUsage.CopyDst
            range dst.Length off (uint64 data.Length)
            data.Span.CopyTo(Span<byte>(dst, int off, data.Length))
        member _.WriteTextureMemory(t, data, pitch, w, h) =
            let mutable seg = ArraySegment<byte>()
            if System.Runtime.InteropServices.MemoryMarshal.TryGetArray(data, &seg) then
                transfer true (plane t TextureUsage.CopyDst) 0u 0u w h seg.Array (uint64 seg.Offset) pitch ()
            else
                let arr = data.ToArray()
                transfer true (plane t TextureUsage.CopyDst) 0u 0u w h arr 0UL pitch ()
        member _.WriteTextureLayerMemory(t, layer, data, offset, pitch, x, y, w, h) =
            match get textures t.Id with
            | desc, Faces faces ->
                require (CubeRules.validWrite desc layer (uint64 data.Length) offset pitch x y w h) "Invalid cube texture write"
                let mutable seg = ArraySegment<byte>()
                if System.Runtime.InteropServices.MemoryMarshal.TryGetArray(data, &seg) then
                    transfer true faces[int layer] x y w h seg.Array (uint64 seg.Offset + offset) pitch ()
                else
                    transfer true faces[int layer] x y w h (data.ToArray()) offset pitch ()
            | _ -> invalidOp "Expected a cube texture"
#endif

let create () : Result<IGpuDevice,string> = Ok (new Device() :> IGpuDevice)
