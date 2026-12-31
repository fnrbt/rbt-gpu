module Rbt.Gpu.Hardware

// Shared user-space compute and programmable raster device. Render passes
// lower to ordered compute dispatches on the same BOs as compute and copies.

open System
open System.Collections.Generic
open Gpu
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.Intel
open Gpu.Intel.Gen12Emu
open Rbt.Gpu.Device
open Rbt.Gpu.HardwareRender

// --- Intel raw BO / submit transport ----------------------------------------

type ComputeBo = { Id: uint64; GpuVa: uint64; Size: uint64 }

type private HardwareComputePass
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

type private HardwareRenderPass
    (
        setPipeline: GpuRenderPipeline -> unit,
        setBindGroup: uint32 -> GpuBindGroup -> unit,
        setVertexBuffer: uint32 -> GpuBuffer -> uint64 -> unit,
        setIndexBuffer: GpuBuffer -> IndexFormat -> uint64 -> unit,
        setViewport: float32 -> float32 -> float32 -> float32 -> float32 -> float32 -> unit,
        setScissorRect: uint32 -> uint32 -> uint32 -> uint32 -> unit,
        setBlendConstant: Color4 -> unit,
        setStencilReference: uint32 -> unit,
        draw: uint32 -> uint32 -> uint32 -> uint32 -> unit,
        drawIndexed: uint32 -> uint32 -> uint32 -> int32 -> uint32 -> unit,
        endPass: unit -> unit
    ) =
    interface IGpuRenderPass with
        member _.SetPipeline p = setPipeline p
        member _.SetBindGroup(i, g) = setBindGroup i g
        member _.SetVertexBuffer(i, b, off) = setVertexBuffer i b off
        member _.SetIndexBuffer(b, fmt, off) = setIndexBuffer b fmt off
        member _.SetViewport(x, y, w, h, n, f) = setViewport x y w h n f
        member _.SetScissorRect(x, y, w, h) = setScissorRect x y w h
        member _.SetBlendConstant c = setBlendConstant c
        member _.SetStencilReference r = setStencilReference r
#if RBT
        member _.SetStencilReferences(front, _back) = setStencilReference (uint32 front)
#endif
        member _.Draw(n, m, v, i) = draw n m v i
        member _.DrawIndexed(n, m, v, b, i) = drawIndexed n m v b i
        member _.End() = endPass ()

type private HardwareCommandEncoder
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
        member _.CopyBufferToBuffer(src, so, dst, dest, size) = copyBufferToBuffer src so dst dest size
        member _.CopyBufferToTexture(src, off, pitch, dst, x, y, w, h) = copyBufferToTexture src off pitch dst x y w h
        member _.CopyTextureToBuffer(src, x, y, w, h, dst, off, pitch) = copyTextureToBuffer src x y w h dst off pitch
        member _.CopyTextureToTexture(src, dst, w, h) = copyTextureToTexture src dst w h
        member _.Finish() = finish ()

type private DelegateEuMemory
    (
        readFn: uint64 -> byte[] -> int -> int -> bool,
        writeFn: uint64 -> byte[] -> int -> int -> bool
    ) =
    interface IEuMemory with
        member _.Read(va, buf, off, len) = readFn va buf off len
        member _.Write(va, buf, off, len) = writeFn va buf off len

type IntelDispatchDesc = {
    GfxVersion: int
    KernelIsa: byte[]
    Simd: int
    LocalSize: int * int * int
    Workgroups: int * int * int
    /// (bindingTableIndex, gpuVa, sizeBytes)
    Buffers: (int * uint64 * uint64)[]
    SharedBytes: int
    ScratchBytes: int
    CrossThreadRegs: int
    PerThreadRegs: int
    /// DG2 COMPUTE_WALKER: generate local X in r1 with maxima
    /// (localSizeX * localSizeY * localSizeZ - 1, 0, 0).
    GenerateLocalX: bool
    SubgroupIdIndex: int
    PushData: byte[]
}

/// Dispatches execute in order, with writes visible to subsequent dispatches.
/// SubmitDispatch retains all referenced BOs and launch data until its
/// fence signals. FreeBo drops the client reference only. The device owns
/// the transport and disposes it after draining if it implements IDisposable.
type IComputeTransport<'Dispatch> =
    abstract DeviceName : string
    abstract AllocBo : sizeBytes: uint64 * alignment: uint64 -> ComputeBo
    abstract FreeBo : bo: ComputeBo -> unit
    abstract WriteBo : bo: ComputeBo * offset: uint64 * data: byte[] -> unit
    abstract ReadBo : bo: ComputeBo * offset: uint64 * dst: byte[] -> unit
    abstract SubmitDispatch : desc: 'Dispatch -> uint64
    abstract WaitFence : fence: uint64 * timeoutNs: uint64 -> bool

type AmdDispatchDesc = {
    Kernel: AmdBackend.CompiledKernel
    Workgroups: int * int * int
    Kernargs: byte[]
    Buffers: (int * uint64 * uint64)[]
}

type RdnaDispatchDesc = {
    Program: Rdna.Program
    Workgroups: int * int * int
    Kernargs: byte[]
}

type NvidiaDispatchDesc = {
    Program: Nvidia.CompiledKernel
    Workgroups: int * int * int
    Parameters: uint64[]
}

// --- IR normalization helpers -----------------------------------------------

/// Promote straightforward local slots (AllocLocal/StoreLocal/LoadLocal) to
/// direct SSA values so compute backends without stack-frame locals can run
/// WGSL/GLSL kernels directly.
let private promoteLocals (k: Kernel) : Kernel =
    let slotVal = Dictionary<ValueId, ValueId>()
    let remap = Dictionary<ValueId, ValueId>()
    let mutable nextId = k.NextId
    let fresh () = let id = nextId in nextId <- nextId + 1; id
    let rec mapV v =
        match remap.TryGetValue v with
        | true, m -> mapV m
        | _ -> v
    let rec rwBlock (blk: Block) : Block =
        let out = List<Instr>()
        for i in blk.Instrs do
            match i with
            | Instr.AllocLocal(slot, _) ->
                slotVal.[slot] <- -1
            | Instr.StoreLocal(slot, value) ->
                if slotVal.ContainsKey slot then
                    slotVal.[slot] <- mapV value
                else
                    out.Add(Instr.StoreLocal(slot, mapV value))
            | Instr.LoadLocal(v, t, slot) ->
                match slotVal.TryGetValue slot with
                | true, cur when cur >= 0 -> remap.[v] <- cur
                | _ -> out.Add(Instr.LoadLocal(v, t, slot))
            | Instr.If(c, t, e) ->
                let saved = Dictionary<ValueId, ValueId>()
                for kv in slotVal do saved.[kv.Key] <- kv.Value
                let t' = rwBlock t
                slotVal.Clear()
                for kv in saved do slotVal.[kv.Key] <- kv.Value
                let e' = rwBlock e
                out.Add(Instr.If(mapV c, t', e'))
                // Keep slots unchanged across branches for straight-line code
                slotVal.Clear()
                for kv in saved do slotVal.[kv.Key] <- kv.Value
            | Instr.Loop bd ->
                out.Add(Instr.Loop(rwBlock bd))
            | other ->
                out.Add(Optimize.mapInstr mapV other)
        { Instrs = List.ofSeq out }
    let body' = rwBlock k.Body
    let _ = fresh
    { k with Body = body'; NextId = nextId }

/// Rewrite LoadUniform/LoadUniformOffset into LoadBuffer on the same binding
/// so compute backends (IntelBackend) can execute WGSL/GLSL uniform-bearing
/// kernels directly without duplicating codegen.
let private lowerUniformsToBuffers (k: Kernel) : Kernel =
    // Intel lowers mutable slots directly. Straight-line substitution loses
    // loop-carried state and conditional writes.
    if k.Uniforms.IsEmpty then k
    else
    let extraBufs = HashSet<int>()
    let existing = k.Buffers |> List.map (fun b -> b.Binding) |> Set.ofList
    let mutable nextId = k.NextId
    let fresh () = let id = nextId in nextId <- nextId + 1; id
    let rec rwBlock (blk: Block) : Block =
        let out = List<Instr>()
        for i in blk.Instrs do
            match i with
            | Instr.LoadUniform(v, t, _set, binding) ->
                if not (Set.contains binding existing) then extraBufs.Add binding |> ignore
                let z = fresh ()
                out.Add(Instr.Const(z, Scalar I32, CI32 0))
                out.Add(Instr.LoadBuffer(v, t, binding, z))
            | Instr.LoadUniformOffset(v, t, _set, binding, off) ->
                if not (Set.contains binding existing) then extraBufs.Add binding |> ignore
                out.Add(Instr.LoadBuffer(v, t, binding, off))
            | Instr.If(c, t, e) ->
                out.Add(Instr.If(c, rwBlock t, rwBlock e))
            | Instr.Loop bd ->
                out.Add(Instr.Loop(rwBlock bd))
            | other -> out.Add other
        { Instrs = List.ofSeq out }
    let body' = rwBlock k.Body
    if extraBufs.Count = 0 then k
    else
        let added = extraBufs |> Seq.map (fun b -> { Binding = b; ElementTy = Scalar U32; Name = sprintf "ubo_%d" b }) |> List.ofSeq
        { k with Buffers = k.Buffers @ added; Body = body'; NextId = nextId }

/// Normalize WGSL/GLSL pointwise compute kernels into the
/// canonical form expected by AmdBackend.lowerKernelBytes:
///   - expand matrix products, so the passes below see only ordinary arithmetic
///   - promote straight-line locals
///   - fold Compose/Extract of vec3 builtins (e.g., lid.x, gid.x)
///   - cancel round-trip BitcastUToF -> BitcastFToI / BitcastIToF -> BitcastFToI
///   - CSE and drop dead pure values
let private normalizeAmdKernel (k: Kernel) : Kernel =
    let k = Lower.matrixProducts k |> promoteLocals
    let composed = Dictionary<ValueId, ValueId list>()
    let bitcastSrc = Dictionary<ValueId, ValueId>()
    let remap = Dictionary<ValueId, ValueId>()
    let strideFour = HashSet<ValueId>()
    let rec mapV v =
        match remap.TryGetValue v with
        | true, m -> mapV m
        | _ -> v
    let out = List<Instr>()
    for ins in k.Body.Instrs do
        match ins with
        | Instr.LoadBuiltin(v, _, ((Builtin.GlobalInvocationIdX | Builtin.WorkitemIdX) as builtin)) ->
            out.Add(Instr.LoadBuiltin(v, Scalar I32, builtin))
        | Instr.Compose(v, _, parts) ->
            composed.[v] <- List.map mapV parts
            out.Add(Optimize.mapInstr mapV ins)
        | Instr.Extract(v, _, src, idx) ->
            let s = mapV src
            match composed.TryGetValue s with
            | true, parts when idx < parts.Length -> remap.[v] <- parts.[idx]
            | _ -> out.Add(Optimize.mapInstr mapV ins)
        | Instr.Un(v, _, (UnOp.BitcastUToF | UnOp.BitcastIToF), src) ->
            bitcastSrc.[v] <- mapV src
            out.Add(Optimize.mapInstr mapV ins)
        | Instr.Un(v, _, (UnOp.BitcastFToI | UnOp.BitcastFToU), src) ->
            let s = mapV src
            match bitcastSrc.TryGetValue s with
            | true, orig -> remap.[v] <- orig
            | _ -> out.Add(Optimize.mapInstr mapV ins)
        | Instr.Bin(v, Scalar U32, BinOp.Mul, a, b) when strideFour.Contains (mapV a) || strideFour.Contains (mapV b) ->
            out.Add(Instr.Bin(v, Scalar I32, BinOp.Mul, mapV a, mapV b))
        | Instr.Const(v, Scalar U32, CU32 4u) ->
            strideFour.Add v |> ignore
            out.Add(Instr.Const(v, Scalar I32, CI32 4))
        | other ->
            out.Add(Optimize.mapInstr mapV other)
    let k1 = Optimize.cse { k with Body = { Instrs = List.ofSeq out } }
    // Drop dead pure instructions (e.g., unused workitem_id.y/z, compose, bitcast)
    let used = HashSet<ValueId>()
    let rec markUsed (blk: Block) =
        for i in List.rev blk.Instrs do
            match i with
            | Instr.StoreBuffer(_, off, v) -> used.Add off |> ignore; used.Add v |> ignore
            | Instr.StoreShared(off, v) -> used.Add off |> ignore; used.Add v |> ignore
            | Instr.StoreOutput(_, v) | Instr.StoreBuiltin(_, v) -> used.Add v |> ignore
            | Instr.StoreLocal(_, v) -> used.Add v |> ignore
            | Instr.Bin(v, _, _, a, b) when used.Contains v -> used.Add a |> ignore; used.Add b |> ignore
            | Instr.Un(v, _, _, a) when used.Contains v -> used.Add a |> ignore
            | Instr.LoadBuffer(v, _, _, off) when used.Contains v -> used.Add off |> ignore
            | Instr.LoadUniformOffset(v, _, _, _, off) when used.Contains v -> used.Add off |> ignore
            | Instr.Extract(v, _, s, _) when used.Contains v -> used.Add s |> ignore
            | Instr.Compose(v, _, ps) when used.Contains v -> for p in ps do used.Add p |> ignore
            | Instr.Select(v, _, c, a, b) when used.Contains v -> used.Add c |> ignore; used.Add a |> ignore; used.Add b |> ignore
            | Instr.If(c, t, e) -> used.Add c |> ignore; markUsed t; markUsed e
            | Instr.Loop bd -> markUsed bd
            | _ -> ()
    markUsed k1.Body
    let live =
        k1.Body.Instrs |> List.filter (function
            | Instr.LoadBuiltin(v, _, _)
            | Instr.Const(v, _, _)
            | Instr.Bin(v, _, _, _, _)
            | Instr.Un(v, _, _, _)
            | Instr.Extract(v, _, _, _)
            | Instr.Compose(v, _, _)
            | Instr.Select(v, _, _, _, _) -> used.Contains v
            | _ -> true)
    { k1 with Body = { Instrs = live } }

type private BindingMap = Dictionary<struct (int * int), struct (uint64 * uint64)>
type private Allocation = { Bo: ComputeBo; Size: uint64 }
type private Image = { Memory: Allocation; Desc: TextureDescriptor }
type private Commands = { Dependencies: HashSet<uint64>; Steps: ResizeArray<unit -> unit> }
type private Group = { Layout: GpuBindGroupLayout; Entries: BindGroupEntry[] }
type private Pipeline<'K> = {
    Desc: RenderPipelineDescriptor
    VS: Kernel
    PS: Kernel option
    Layouts: BindGroupLayoutEntry[][]
    Variants: Dictionary<ShaderRaster.Draw,'K>
}

let mutable private deviceId = 0L

let private cache (variants: Dictionary<'Key,'K>) key build =
    match variants.TryGetValue key with
    | true, value -> value
    | _ ->
        let value = build key
        // Draw state is specialized into IR; bound retention for animated state.
        if variants.Count >= 32 then variants.Clear()
        variants.Add(key,value)
        value

let private result f =
    try Ok (f ()) with :? InvalidOperationException as e -> Error e.Message

[<AbstractClass>]
type BufferComputeDevice<'Kernel,'Dispatch> internal
    (transport: IComputeTransport<'Dispatch>, name: string, compile: Kernel -> Result<'Kernel, string>,
     pack: 'Kernel -> int * int * int -> BindingMap -> 'Dispatch, render: bool) =
#if RBT
    let prefix =
        deviceId <- deviceId + 1L
        uint64 deviceId <<< 32
#else
    let prefix = uint64 (Threading.Interlocked.Increment(&deviceId)) <<< 32
#endif
    let mutable nextId = 0u
    let mutable disposed = false
    let check () = if disposed then raise (ObjectDisposedException name)
    let graphics () =
        check ()
        if not render then invalidOp (name + " supports buffer compute only")
    let add (table: Dictionary<uint64,'T>) value =
        check ()
        require (nextId <> UInt32.MaxValue) "GPU handle space exhausted"
        nextId <- nextId + 1u
        let id = prefix ||| uint64 nextId
        table.Add(id,value)
        id
    let get (table: Dictionary<uint64,'T>) id =
        check ()
        match table.TryGetValue id with
        | true,v -> v
        | _ -> invalidOp "Missing, destroyed or foreign GPU handle"

    let buffers = Dictionary<uint64,BufferUsage * Allocation>()
    let images = Dictionary<uint64,Image>()
    let views = Dictionary<uint64,GpuTexture>()
    let samplers = Dictionary<uint64,SamplerDescriptor>()
    let shaders = Dictionary<uint64,Kernel>()
    let bgls = Dictionary<uint64,BindGroupLayoutEntry[]>()
    let bgs = Dictionary<uint64,Group>()
    let pipes = Dictionary<uint64,'Kernel * GpuBindGroupLayout[] * BindGroupLayoutEntry[][]>()
    let renders = Dictionary<uint64,Pipeline<'Kernel>>()
    let cmdBufs = Dictionary<uint64,Commands>()
    let clears = Dictionary<struct (int * uint32),'Kernel>()
    let copies = Dictionary<struct (int * int * int * int),'Kernel>()
    let mutable lastFence = 0UL
    let mutable pending = false
    let wait () =
        check ()
        if pending then
            if not (transport.WaitFence(lastFence, UInt64.MaxValue)) then
                raise (TimeoutException(name + " fence wait failed"))
            pending <- false

    let allocate size =
        check ()
        require (size > 0UL && size <= UInt64.MaxValue-4095UL) "Invalid BO size"
        // Uint16 index fetches use aligned dword loads, including the final halfword.
        { Bo = transport.AllocBo((size+3UL) &&& ~~~3UL,4096UL); Size = size }
    let buffer (b: GpuBuffer) usage =
        let flags,memory = get buffers b.Id
        require (flags &&& usage = usage) "Incorrect buffer usage"
        memory
    let texture (t: GpuTexture) usage =
        let image = get images t.Id
        require (image.Desc.Usage &&& usage = usage) "Incorrect texture usage"
        image
    let range (memory: Allocation) offset size =
        require (offset <= memory.Size && size <= memory.Size-offset) "Buffer range out of bounds"
    let layouts (handles: GpuBindGroupLayout[]) = handles |> Array.map (fun h -> get bgls h.Id)
    let validateResource kind resource =
        let sampled (v: GpuTextureView) =
            let image = texture (get views v.Id) TextureUsage.TextureBinding
            require (colorFormat image.Desc.Format) "Expected color sample texture"
        match kind,resource with
        | (UniformBuffer | StorageBuffer _),BufferBinding(b,off,size) ->
            let memory = buffer b (if kind = UniformBuffer then BufferUsage.Uniform else BufferUsage.Storage)
            require (off < memory.Size && off % 4UL = 0UL) "Invalid buffer binding offset"
            range memory off size
        | Sampler,SamplerBinding s -> get samplers s.Id |> ignore
        | SampledTexture,TextureViewBinding v -> sampled v
        | CombinedImageSampler,CombinedImageSamplerBinding(v,s) -> sampled v; get samplers s.Id |> ignore
        | _ -> invalidOp "Resource does not match bind group layout"
    let compileKernel k = match compile k with Ok g -> g | Error message -> invalidOp message

    let encoder () =
        check ()
        let cmd = { Dependencies = HashSet(); Steps = ResizeArray() }
        let mutable finished = false
        let mutable inPass = false
        let idle () =
            check ()
            require (not finished && not inPass) "Encoder finished or pass active"
        let track id = cmd.Dependencies.Add id |> ignore
        let useBuffer (b: GpuBuffer) usage =
            let memory = buffer b usage
            track b.Id
            memory
        let useTexture (t: GpuTexture) usage =
            let image = texture t usage
            track t.Id
            image
        let view (v: GpuTextureView) usage = useTexture (get views v.Id) usage
        let start () =
            idle ()
            inPass <- true
            let mutable ended = false
            let active () = check (); require (not ended) "Pass has ended"
            let finish () = active (); ended <- true; inPass <- false
            let bound = Dictionary<uint32,Group>()
            let bind (index,g: GpuBindGroup) = active (); bound[index] <- get bgs g.Id
            let resources (expected: GpuBindGroupLayout[]) (entries: BindGroupLayoutEntry[][]) visit =
                for set = 0 to expected.Length-1 do
                    if entries[set].Length <> 0 then
                        match bound.TryGetValue(uint32 set) with
                        | true,group when group.Layout = expected[set] ->
                            for e in group.Entries do visit set (int e.Binding) e.Resource
                        | _ -> invalidOp "Missing or incompatible bind group"
            active,finish,bind,resources
        let dispatch kernel groups bindings =
            let desc = pack kernel groups bindings
            cmd.Steps.Add(fun () ->
                lastFence <- transport.SubmitDispatch desc
                pending <- lastFence <> 0UL)
        let pixels kernel count bindings =
            dispatch kernel ((count+63)/64,1,1) bindings
        let bindMemory (bindings: BindingMap) binding (memory: Allocation) offset length =
            bindings.Add(struct (0,binding),struct (memory.Bo.GpuVa+offset,length))
        let clear (image: Image) value =
            let count = int (image.Memory.Size/4UL)
            let kernel = cache clears (struct (count,value)) (fun struct (n,v) -> ShaderRaster.clearKernel n v |> compileKernel)
            let bindings = BindingMap()
            bindMemory bindings 0 image.Memory 0UL image.Memory.Size
            pixels kernel count bindings
        let copy (src: Allocation) so sp (dst: Allocation) dest dp bytes rows =
            let srcPitch = transferRange src.Size so sp bytes rows
            let dstPitch = transferRange dst.Size dest dp bytes rows
            if bytes <> 0UL && rows <> 0u then
                let extent pitch = uint64 (rows-1u)*pitch+bytes
                let sl,dl = extent srcPitch,extent dstPitch
                if render && (so ||| dest ||| bytes ||| srcPitch ||| dstPitch) % 4UL = 0UL && max sl dl <= uint64 Int32.MaxValue then
                    let bindings = BindingMap()
                    bindMemory bindings 0 src so sl
                    bindMemory bindings 1 dst dest dl
                    let key = struct (int bytes,int rows,int srcPitch,int dstPitch)
                    let kernel = cache copies key (fun struct (w,h,s,d) -> copyKernel w h s d |> compileKernel)
                    pixels kernel (int (bytes/4UL)*int rows) bindings
                else
                    // Byte-granular copies and pointwise-only devices use BO transfers.
                    require (bytes <= uint64 maxArrayLength) "Transfer row too large"
                    cmd.Steps.Add(fun () ->
                        wait ()
                        let row = Array.zeroCreate<byte> (int bytes)
                        for y = 0 to int rows-1 do
                            transport.ReadBo(src.Bo,so+uint64 y*srcPitch,row)
                            transport.WriteBo(dst.Bo,dest+uint64 y*dstPitch,row))
        HardwareCommandEncoder(
            (fun _ ->
                let active,finish,bind,resources = start ()
                let mutable current = Option.None
                HardwareComputePass(
                    (fun p -> active (); current <- Some (get pipes p.Id)),
                    (fun i g -> bind (i,g)),
                    (fun x y z ->
                        active ()
                        let kernel,expected,entries = match current with Some p -> p | _ -> invalidOp "Missing compute pipeline"
                        require (max x (max y z) <= uint32 Int32.MaxValue) "Workgroup count overflow"
                        let bindings = BindingMap()
                        resources expected entries (fun set binding resource ->
                            match resource with
                            | BufferBinding(b,off,size) ->
                                let memory = useBuffer b BufferUsage.None
                                let length = if size = 0UL then memory.Size-off else size
                                bindings.Add(struct (set,binding),struct (memory.Bo.GpuVa+off,length))
                            | _ -> invalidOp "Compute requires buffer bindings")
                        if x <> 0u && y <> 0u && z <> 0u then dispatch kernel (int x,int y,int z) bindings),
                    (fun () -> finish ())) :> IGpuComputePass),
            (fun desc ->
                graphics ()
                idle ()
                require (desc.ColorAttachments.Length <= 1) "Multiple color attachments are unsupported"
                let color =
                    if desc.ColorAttachments.Length = 0 then Option.None else
                    let a = desc.ColorAttachments[0]
                    let image = view a.View TextureUsage.RenderAttachment
                    require (colorFormat image.Desc.Format) "Expected color attachment"
                    Some image
                let depth = desc.DepthStencilAttachment |> Option.map (fun a ->
                    let image = view a.View TextureUsage.RenderAttachment
                    require (image.Desc.Format = Depth32Float) "Expected Depth32Float attachment"
                    if a.DepthLoadOp = LoadOp.Clear then require (a.DepthClearValue >= 0.f && a.DepthClearValue <= 1.f) "Invalid depth clear"
                    image)
                let target = match color,depth with Some image,_ | _,Some image -> image.Desc | _ -> invalidOp "Empty render pass"
                require (depth |> Option.forall (fun image -> image.Desc.Width = target.Width && image.Desc.Height = target.Height)) "Mismatched attachment dimensions"
                let width,height = int target.Width,int target.Height
                let active,finish,bind,resources = start ()
                match color with
                | Some image ->
                    let a = desc.ColorAttachments[0]
                    if a.LoadOp = LoadOp.Clear then clear image (packedColor image.Desc.Format a.ClearValue)
                | _ -> ()
                match depth,desc.DepthStencilAttachment with
                | Some image,Some a when a.DepthLoadOp = LoadOp.Clear -> clear image (singleToUInt32Bits a.DepthClearValue)
                | _ -> ()
                let mutable current = Option.None
                let mutable viewport = 0.f,0.f,single width,single height,0.f,1.f
                let mutable scissor = 0,0,width,height
                let mutable blend = Unchecked.defaultof<Color4>
                let vertices = Dictionary<uint32,Allocation * uint64>()
                let mutable indices = Option.None
                let slice b offset usage =
                    let memory = useBuffer b usage
                    require (memory.Size <= uint64 Int32.MaxValue && offset <= memory.Size) "Invalid draw buffer range"
                    memory,offset
                let indexSize fmt = if fmt = IndexFormat.Uint16 then 2UL else 4UL
                let draw indexed count instances first baseVertex firstInstance =
                    active ()
                    let pipeline: Pipeline<'Kernel> = match current with Some p -> p | _ -> invalidOp "Missing render pipeline"
                    let d = pipeline.Desc
                    require (uint64 first + uint64 count <= uint64 Int32.MaxValue && uint64 firstInstance + uint64 instances <= uint64 Int32.MaxValue) "Draw range overflow"
                    let bindings = BindingMap()
                    color |> Option.iter (fun t -> bindMemory bindings 0 t.Memory 0UL t.Memory.Size)
                    if d.DepthStencil.IsSome then depth |> Option.iter (fun t -> bindMemory bindings 1 t.Memory 0UL t.Memory.Size)
                    let mutable next = 2
                    let assign memory length =
                        require (next < 253) "Too many draw bindings"
                        let slot = next
                        next <- next+1
                        bindMemory bindings slot memory 0UL ((length+3UL) &&& ~~~3UL)
                        slot
                    let vb = Array.init d.VertexBuffers.Length (fun i ->
                        match vertices.TryGetValue(uint32 i) with
                        | true,(memory,off) -> assign memory memory.Size,int off,int (memory.Size-off)
                        | _ -> invalidOp "Missing vertex buffer")
                    let ib =
                        if not indexed then Option.None else
                        match indices with
                        | Some (fmt,(memory,off)) ->
                            range memory off ((uint64 first+uint64 count)*indexSize fmt)
                            Some (assign memory memory.Size,int off,fmt)
                        | _ -> invalidOp "Missing index buffer"
                    let mutable uniforms = Map.empty
                    let mutable textures = Map.empty
                    let mutable filters = Map.empty
                    let sample set binding v =
                        require (set = 0) "Texture bindings require group zero"
                        let image = view v TextureUsage.TextureBinding
                        let distinct (t: Image) = t.Memory.Bo.Id <> image.Memory.Bo.Id
                        require (Option.forall distinct color && Option.forall distinct depth) "Render attachment feedback loop"
                        let sampled: ShaderRaster.Sampled =
                            { Binding = assign image.Memory image.Memory.Size; Offset = 0; Width = int image.Desc.Width
                              Height = int image.Desc.Height; Format = image.Desc.Format }
                        textures <- Map.add binding sampled textures
                    let sampler set binding (s: GpuSampler) =
                        require (set = 0) "Sampler bindings require group zero"
                        filters <- Map.add binding (get samplers s.Id) filters
                    resources d.BindGroupLayouts pipeline.Layouts (fun set binding resource ->
                        match resource with
                        | BufferBinding(b,off,size) ->
                            let memory = useBuffer b BufferUsage.Uniform
                            let length = if size = 0UL then memory.Size-off else size
                            require (off+length <= uint64 Int32.MaxValue) "Uniform range overflow"
                            uniforms <- Map.add (set,binding) (assign memory (off+length),int off,int length) uniforms
                        | TextureViewBinding v -> sample set binding v
                        | SamplerBinding s -> sampler set binding s
                        | CombinedImageSamplerBinding(v,s) -> sample set binding v; sampler set binding s)
                    if count >= 3u && instances > 0u then
                        let state: ShaderRaster.Draw =
                            { Pipeline = d; VS = pipeline.VS; PS = pipeline.PS; Width = width; Height = height
                              Viewport = viewport; Scissor = scissor; BlendConstant = blend; Vertices = vb; Index = ib
                              Uniforms = uniforms; Textures = textures; Samplers = filters; Count = int count; Instances = int instances
                              First = int first; BaseVertex = baseVertex; FirstInstance = int firstInstance }
                        let kernel = cache pipeline.Variants state (ShaderRaster.drawKernel >> compileKernel)
                        pixels kernel (width*height) bindings
                HardwareRenderPass(
                    (fun p ->
                        active ()
                        let pipeline = get renders p.Id
                        let d = pipeline.Desc
                        require (d.Targets.Length = Option.count color && Option.forall (fun (t: Image) -> d.Targets[0].Format = t.Desc.Format) color) "Mismatched color attachment"
                        require (d.DepthStencil.IsNone || depth.IsSome) "Missing depth attachment"
                        current <- Some pipeline),
                    (fun i g -> bind (i,g)),
                    (fun i b off ->
                        active ()
                        require (off % 4UL = 0UL) "Misaligned vertex offset"
                        vertices[i] <- slice b off BufferUsage.Vertex),
                    (fun b fmt off ->
                        active ()
                        require (off % indexSize fmt = 0UL) "Misaligned index offset"
                        indices <- Some(fmt,slice b off BufferUsage.Index)),
                    (fun x y w h n f ->
                        active ()
                        require (singleIsFinite x && singleIsFinite y && singleIsFinite w && singleIsFinite h && w > 0.f && h > 0.f && n >= 0.f && n <= 1.f && f >= 0.f && f <= 1.f) "Invalid viewport"
                        viewport <- x,y,w,h,n,f),
                    (fun x y w h ->
                        active ()
                        region target x y w h |> ignore
                        scissor <- int x,int y,int w,int h),
                    (fun c -> active (); blend <- c),
                    // No stencil format or stencil test is enabled by these pipelines.
                    (fun _ -> active ()),
                    (fun n m v i -> draw false n m v 0 i),
                    (fun n m v b i -> draw true n m v b i),
                    (fun () -> finish ())) :> IGpuRenderPass),
            (fun t ->
                // Linear BOs require no image-layout transition on this ordered queue.
                idle ()
                useTexture t TextureUsage.TextureBinding |> ignore),
            (fun src so dst dest size ->
                idle ()
                let s,d = useBuffer src BufferUsage.CopySrc,useBuffer dst BufferUsage.CopyDst
                range s so size
                range d dest size
                require (src <> dst || so+size <= dest || dest+size <= so) "Overlapping buffer copy"
                copy s so size d dest size size 1u),
            (fun src off pitch dst x y w h ->
                idle ()
                let s,d = useBuffer src BufferUsage.CopySrc,useTexture dst TextureUsage.CopyDst
                let dest,dp = region d.Desc x y w h
                copy s off (uint64 pitch) d.Memory dest dp (uint64 w*4UL) h),
            (fun src x y w h dst off pitch ->
                idle ()
                let s,d = useTexture src TextureUsage.CopySrc,useBuffer dst BufferUsage.CopyDst
                let so,sp = region s.Desc x y w h
                copy s.Memory so sp d off (uint64 pitch) (uint64 w*4UL) h),
            (fun src dst w h ->
                idle ()
                let s,d = useTexture src TextureUsage.CopySrc,useTexture dst TextureUsage.CopyDst
                require (src <> dst && s.Desc.Format = d.Desc.Format) "Incompatible texture copy"
                let so,sp = region s.Desc 0u 0u w h
                let dest,dp = region d.Desc 0u 0u w h
                copy s.Memory so sp d.Memory dest dp (uint64 w*4UL) h),
            (fun () ->
                idle ()
                finished <- true
                { Id = add cmdBufs cmd })) :> IGpuCommandEncoder

#if !RBT
    let mutable readScratch : byte[] = [||]
#endif

    interface IGpuDevice with
        member _.DeviceName = sprintf "%s (%s)" name transport.DeviceName
        member _.CreateBuffer d =
            require (d.Usage <> BufferUsage.None && uint32 d.Usage <= 127u) "Invalid buffer usage"
            { Id = add buffers (d.Usage,allocate d.Size) }
        member _.DestroyBuffer b =
            match buffers.TryGetValue b.Id with
            | true, removed ->
                buffers.Remove b.Id |> ignore
                transport.FreeBo (snd removed).Bo
            | _ -> ()
        member _.WriteBuffer(b,off,data) =
            let memory = buffer b BufferUsage.CopyDst
            range memory off (uint64 data.Length)
            if data.Length > 0 then
                wait ()
                transport.WriteBo(memory.Bo,off,data)
        member _.ReadBuffer(b,off,data) =
            let memory = buffer b BufferUsage.None
            range memory off (uint64 data.Length)
            if data.Length > 0 then
                wait ()
                transport.ReadBo(memory.Bo,off,data)
#if !RBT
        member _.ReadBufferSpan(b,off,data) =
            let memory = buffer b BufferUsage.None
            range memory off (uint64 data.Length)
            if data.Length > 0 then
                wait ()
                if readScratch.Length <> data.Length then
                    readScratch <- System.GC.AllocateUninitializedArray<byte> data.Length
                transport.ReadBo(memory.Bo,off,readScratch)
                System.ReadOnlySpan<byte>(readScratch, 0, data.Length).CopyTo(data)
#endif
        member _.CreateTexture d =
            graphics ()
            require (d.Dimension = D2 && d.DepthOrArrayLayers = 1u && d.MipLevelCount = 1u && d.Width > 0u && d.Height > 0u && uint64 d.Width*uint64 d.Height <= uint64 Int32.MaxValue/4UL) "Expected single-level 2D texture"
            require (colorFormat d.Format || d.Format = Depth32Float) "Unsupported texture format"
            require (d.Usage <> TextureUsage.None && uint32 d.Usage <= 31u && d.Usage &&& TextureUsage.StorageBinding = TextureUsage.None) "Invalid texture usage"
            { Id = add images { Memory = allocate (uint64 d.Width*uint64 d.Height*4UL); Desc = d } }
        member _.DestroyTexture t =
            match images.TryGetValue t.Id with
            | true, image ->
                images.Remove t.Id |> ignore
                transport.FreeBo image.Memory.Bo
            | _ -> ()
        member _.WriteTexture(t,data,pitch,w,h) =
            let image = texture t TextureUsage.CopyDst
            let _,dp = region image.Desc 0u 0u w h
            let bytes = uint64 w*4UL
            let sp = transferRange (uint64 data.Length) 0UL (uint64 pitch) bytes h
            if w > 0u && h > 0u then
                wait ()
                if sp = bytes && dp = bytes && uint64 data.Length = bytes*uint64 h then transport.WriteBo(image.Memory.Bo,0UL,data)
                else
                    let row = Array.zeroCreate<byte> (int bytes)
                    for y = 0 to int h-1 do
                        Array.blit data (int (uint64 y*sp)) row 0 row.Length
                        transport.WriteBo(image.Memory.Bo,uint64 y*dp,row)
        member _.CreateTextureView(t,d) =
            let image = texture t TextureUsage.None
            require (d.BaseMipLevel = 0u && d.MipLevelCount <= 1u && d.BaseArrayLayer = 0u && d.ArrayLayerCount <= 1u && Option.forall ((=) image.Desc.Format) d.Format) "Unsupported view range or format"
            { Id = add views t }
        member _.DestroyTextureView v = views.Remove v.Id |> ignore
        member _.CreateSampler s =
            graphics ()
            require (s.MaxAnisotropy >= 0.f && s.MaxAnisotropy <= 1.f && s.Compare.IsNone) "Comparison and anisotropic samplers are unsupported"
            { Id = add samplers s }
        member _.DestroySampler s = samplers.Remove s.Id |> ignore
        member _.CreateShaderModule d =
            let decoded =
                match d.Source with
                | IrKernel k -> Validate.kernel k |> resultMap (fun () -> k)
                | IrBytes bytes -> IrBinary.decode bytes
            decoded |> resultMap (fun k -> { Id = add shaders k } : GpuShaderModule)
        member _.DestroyShaderModule s = shaders.Remove s.Id |> ignore
        member _.CreateBindGroupLayout d =
            let seen = HashSet<uint32>()
            for e in d.Entries do
                require (e.Binding <= uint32 Int32.MaxValue && seen.Add e.Binding && e.Visibility <> ShaderStage.None && uint32 e.Visibility <= 7u) "Invalid layout entry"
            { Id = add bgls (Array.copy d.Entries) }
        member _.DestroyBindGroupLayout l = bgls.Remove l.Id |> ignore
        member _.CreateBindGroup d =
            let layout = get bgls d.Layout.Id
            require (layout.Length = d.Entries.Length) "Incorrect binding count"
            let entries = layout |> Array.map (fun e ->
                match d.Entries |> Array.tryFind (fun a -> e.Binding = a.Binding) with
                | Some a -> validateResource e.Type a.Resource; a
                | _ -> invalidOp "Missing binding")
            { Id = add bgs { Layout = d.Layout; Entries = entries } }
        member _.DestroyBindGroup g = bgs.Remove g.Id |> ignore
        member _.CreateRenderPipeline d =
            result (fun () ->
                graphics ()
                let vs = get shaders d.VertexShader.Id
                let ps = d.FragmentShader |> Option.map (fun s -> get shaders s.Id)
                let entries = layouts d.BindGroupLayouts
                let descriptor = renderDescriptor d entries vs ps
                let p = { Desc = descriptor; Layouts = entries; VS = vs; PS = ps; Variants = Dictionary() }
                { Id = add renders p } : GpuRenderPipeline)
#if RBT
        member _.CreateStencilRenderPipeline(_d, _s) = Error "Stencil pipelines are not supported on HardwareDevice"
        member _.WriteTextureLayer(_t, _layer, _data, _offset, _pitch, _x, _y, _w, _h) = invalidOp "Layered texture writes are not supported on HardwareDevice"
#endif
        member _.DestroyRenderPipeline p = renders.Remove p.Id |> ignore
        member _.CreateComputePipeline d =
            result (fun () ->
                let k = get shaders d.Shader.Id
                match k.Stage with Compute _ -> () | _ -> invalidOp "Expected compute shader"
                let entries = layouts d.BindGroupLayouts
                validateLayout entries d.EntryPoint k
                { Id = add pipes (compileKernel k,Array.copy d.BindGroupLayouts,entries) } : GpuComputePipeline)
        member _.DestroyComputePipeline p = pipes.Remove p.Id |> ignore
        member _.CreateCommandEncoder() = encoder ()
        member _.Submit batch =
            check ()
            let seen = HashSet<uint64>()
            for c in batch do
                let cmd = get cmdBufs c.Id
                require (seen.Add c.Id) "Repeated command buffer"
                for id in cmd.Dependencies do
                    require (buffers.ContainsKey id || images.ContainsKey id) "Destroyed command buffer dependency"
            for c in batch do
                let cmd = cmdBufs[c.Id]
                cmdBufs.Remove c.Id |> ignore
                for step in cmd.Steps do step ()
            { Id = lastFence }
        member _.WaitFence(fence,timeoutNs) =
            check ()
            let completed = fence.Id = 0UL || transport.WaitFence(fence.Id,timeoutNs)
            if completed && fence.Id = lastFence then pending <- false
            completed
        member _.WaitIdle() = wait ()
        member _.Dispose() =
            if not disposed then
                wait ()
                disposed <- true
                for _,memory in buffers.Values do transport.FreeBo memory.Bo
                for image in images.Values do transport.FreeBo image.Memory.Bo
                buffers.Clear()
                images.Clear()
                views.Clear()
                samplers.Clear()
                shaders.Clear()
                bgls.Clear()
                bgs.Clear()
                pipes.Clear()
                renders.Clear()
                cmdBufs.Clear()
                clears.Clear()
                copies.Clear()
                match transport with :? IDisposable as owner -> owner.Dispose() | _ -> ()

let private groupZero (buffers: BindingMap) =
    [| for kv in buffers do
           let struct (set, binding) = kv.Key
           if set <> 0 then invalidArg "set" "only group zero is supported"
           let struct (va, size) = kv.Value
           yield binding, va, size |]

let private intelDispatch (g: IntelBackend.Gen12Kernel) groups buffers =
    let bindings = groupZero buffers
    for binding,_,size in bindings do
        if binding < 0 || binding >= 253 || size > 0x100000000UL then invalidArg "buffers" "Invalid Intel RAW surface"
    for binding in g.Bindings do
        if binding < 253 && not (buffers.ContainsKey(struct (0, binding))) then invalidArg "buffers" "missing Intel binding"
    { GfxVersion = g.GfxVersion; KernelIsa = g.Code; Simd = g.Simd; LocalSize = g.LocalSize
      Workgroups = groups; Buffers = bindings; SharedBytes = g.SharedBytes; ScratchBytes = g.ScratchBytes
      CrossThreadRegs = g.CrossThreadRegs; PerThreadRegs = g.PerThreadRegs; GenerateLocalX = g.GfxVersion = 1255
      SubgroupIdIndex = if g.PerThreadRegs = 0 then -1 else 0
      PushData = [||] }

[<AbstractClass>]
type IntelComputeDevice internal (transport, name, compile) =
    inherit BufferComputeDevice<IntelBackend.Gen12Kernel,IntelDispatchDesc>(transport, name, lowerUniformsToBuffers >> compile, intelDispatch, true)

type IntelGen8Device(transport: IComputeTransport<IntelDispatchDesc>) =
    inherit IntelComputeDevice(transport, "IntelGen8", IntelBackend.compileGen8Kernel)

type IntelGen11Device(transport: IComputeTransport<IntelDispatchDesc>) =
    inherit IntelComputeDevice(transport, "IntelGen11", IntelBackend.compileGen11Kernel)

type IntelGen9Device(transport: IComputeTransport<IntelDispatchDesc>) =
    inherit IntelComputeDevice(transport, "IntelGen9", IntelBackend.compileGen9Kernel)

type IntelXeHpgDevice(transport: IComputeTransport<IntelDispatchDesc>) =
    inherit IntelComputeDevice(transport, "IntelXeHPG", IntelBackend.compileXeHpgKernel)

type IntelGen12Device(transport: IComputeTransport<IntelDispatchDesc>, ?options: IntelBackend.Options) =
    inherit IntelComputeDevice(transport, "IntelGen12", IntelBackend.compileKernelWith (defaultArg options IntelBackend.defaultOptions))

let private amdDispatch (g: AmdBackend.CompiledKernel) groups buffers =
    let bindings = groupZero buffers |> Array.sortBy (fun (binding, _, _) -> binding)
    match AmdBackend.validateDispatch g.Metadata groups bindings with
    | Error e -> invalidArg "dispatch" e
    | Ok () ->
        let args = Array.zeroCreate<byte> g.Metadata.KernargBytes
        for binding, va, _ in bindings do
            writeU64LE args (8 * binding) va
        { Kernel = g; Workgroups = groups; Kernargs = args; Buffers = bindings }

type AmdGcnDevice(target, transport) =
    inherit BufferComputeDevice<AmdBackend.CompiledKernel,AmdDispatchDesc>(
        transport, (match target with AmdGcn3.Target.Gcn3 -> "AMD Gcn3" | AmdGcn3.Target.Gcn4 -> "AMD Gcn4" | AmdGcn3.Target.Gcn5 -> "AMD Gcn5"), normalizeAmdKernel >> AmdBackend.compile target, amdDispatch, false)

let private rdnaDispatch (program: Rdna.Program) groups (buffers: BindingMap) =
    let resolve resource =
        let key = match resource with Rdna.Storage n -> struct (0, n) | Rdna.Uniform(s,n) -> struct (s,n)
        let struct (va, _) = buffers.[key]
        va
    { Program = program; Workgroups = groups; Kernargs = Rdna.packKernargs program groups resolve }

type AmdRdnaDevice(target, transport) =
    inherit BufferComputeDevice<Rdna.Program,RdnaDispatchDesc>(transport, Rdna.targetName target, Rdna.compile target, rdnaDispatch, true)

let private nvidiaDispatch (program: Nvidia.CompiledKernel) groups (buffers: BindingMap) =
    let args = Array.zeroCreate<uint64> (program.Resources.Length * 2)
    program.Resources |> List.iteri (fun i resource ->
        let key = match resource with Nvidia.Storage n -> struct (0, n) | Nvidia.Uniform(s,n) -> struct (s,n)
        let struct (va, len) = buffers.[key]
        args.[2*i] <- va
        args.[2*i+1] <- len)
    { Program = program; Workgroups = groups; Parameters = args }

type NvidiaDevice(target, transport) =
    inherit BufferComputeDevice<Nvidia.CompiledKernel,NvidiaDispatchDesc>(transport, Nvidia.architecture target, Nvidia.compile target, nvidiaDispatch, false)

// --- In-process emulator transports (Gen12Emu + AmdEmu) ---------------------

[<AbstractClass>]
type IntelEmuTransport internal (gfxVersion: int, strict: bool) =
    let name = if gfxVersion = 1255 then "XeHpgEmu" else sprintf "Gen%dEmu" (gfxVersion / 100)
    let execute =
        match gfxVersion with
        | 800 -> LegacyEu.runBroadwellGroup
        | 900 -> LegacyEu.runThreadGroup
        | 1100 -> LegacyEu.runIceLakeGroup
        | 1200 | 1255 -> runThreadGroup
        | _ -> invalidArg "gfxVersion" "unsupported Intel graphics IP"
    let instrBase = 0x1000_0000UL
    let kernelOff = 0x1000UL
    let ssBase    = 0x2000_0000UL
    let gsBase    = 0x3000_0000UL
    let mutable nextVa = 0x4000_0000UL
    let mutable nextBoId = 1UL
    let mutable nextFence = 1UL
    let pages = Dictionary<uint64, byte[]>()

    let mapPages (va: uint64) (len: int) =
        let first = va >>> 12
        let last = (va + uint64 (max 1 len) - 1UL) >>> 12
        for p in first .. last do
            if not (pages.ContainsKey p) then pages.[p] <- Array.zeroCreate<byte> 4096

    let memRead (va: uint64) (buf: byte[]) (off: int) (len: int) : bool =
        let mutable ok = true
        let mutable i = 0
        while ok && i < len do
            let a = va + uint64 i
            match pages.TryGetValue (a >>> 12) with
            | true, pg ->
                let po = int (a &&& 0xFFFUL)
                let n = min (len - i) (4096 - po)
                Array.blit pg po buf (off + i) n
                i <- i + n
            | _ -> ok <- false
        ok

    let memWrite (va: uint64) (buf: byte[]) (off: int) (len: int) : bool =
        let mutable ok = true
        let mutable i = 0
        while ok && i < len do
            let a = va + uint64 i
            match pages.TryGetValue (a >>> 12) with
            | true, pg ->
                let po = int (a &&& 0xFFFUL)
                let n = min (len - i) (4096 - po)
                Array.blit buf (off + i) pg po n
                i <- i + n
            | _ -> ok <- false
        ok

    let euMem = DelegateEuMemory(memRead, memWrite) :> IEuMemory

    interface IComputeTransport<IntelDispatchDesc> with
        member _.DeviceName = name

        member _.AllocBo(sizeBytes, alignment) =
            let align = max 4096UL alignment
            nextVa <- (nextVa + align - 1UL) &&& ~~~(align - 1UL)
            let va = nextVa
            let len = int (max 4096UL ((sizeBytes + 4095UL) &&& ~~~4095UL))
            mapPages va len
            nextVa <- nextVa + uint64 len + 0x10000UL // guard gap
            let id = nextBoId in nextBoId <- nextBoId + 1UL
            { Id = id; GpuVa = va; Size = uint64 len }

        member _.FreeBo(bo) =
            let first = bo.GpuVa >>> 12
            let last = (bo.GpuVa + bo.Size - 1UL) >>> 12
            for page in first .. last do pages.Remove page |> ignore

        member _.WriteBo(bo, offset, data) =
            if not (memWrite (bo.GpuVa + offset) data 0 data.Length) then
                failwithf "Gen12EmuTransport: write out of bounds va=0x%x len=%d" (bo.GpuVa + offset) data.Length

        member _.ReadBo(bo, offset, dst) =
            if not (memRead (bo.GpuVa + offset) dst 0 dst.Length) then
                failwithf "Gen12EmuTransport: read out of bounds va=0x%x len=%d" (bo.GpuVa + offset) dst.Length

        member _.SubmitDispatch(desc) =
            if desc.GfxVersion <> gfxVersion then invalidArg "desc" (name + ": wrong ISA generation")
            mapPages (instrBase + kernelOff) desc.KernelIsa.Length
            memWrite (instrBase + kernelOff) desc.KernelIsa 0 desc.KernelIsa.Length |> ignore
            invalidateICache ()

            // Surface states + binding table
            let bt = Array.zeroCreate<byte> (256 * 4)
            let rss = Array.zeroCreate<byte> 64
            mapPages ssBase 0x5000
            for (bti, va, size) in desc.Buffers do
                for k = 0 to rss.Length - 1 do rss.[k] <- 0uy
                let n = uint32 (max 1UL size) - 1u
                let put k (v: uint32) = writeU32LE rss (4 * k) v
                put 0 ((4u <<< 29) ||| (511u <<< 18)) // SURFTYPE_BUFFER, RAW
                put 2 ((n &&& 0x7Fu) ||| (((n >>> 7) &&& 0x3FFFu) <<< 16))
                put 3 (((n >>> 21) &&& 0x7FFu) <<< 21)
                put 8 (uint32 va); put 9 (uint32 (va >>> 32))
                let ssOff = 0x1000 + 64 * bti
                memWrite (ssBase + uint64 ssOff) rss 0 64 |> ignore
                writeU32LE bt (4 * bti) (uint32 ssOff)
            memWrite ssBase bt 0 bt.Length |> ignore

            let (lx, ly, lz) = desc.LocalSize
            let groupSize = lx * ly * lz
            let nThreads = (groupSize + desc.Simd - 1) / desc.Simd
            let st = EuState()
            st.InstructionBase <- instrBase
            st.KernelStartOffset <- kernelOff
            st.SurfaceStateBase <- ssBase
            st.GeneralStateBase <- gsBase
            st.BindingTablePointer <- 0u
            st.SimdWidth <- desc.Simd
            st.StrictSwsb <- strict
            st.GatewayEot <- (gfxVersion = 1255)
            if desc.GenerateLocalX <> st.GatewayEot then invalidArg "desc" "incompatible thread payload"
            st.NumberOfThreadsInGpgpuThreadGroup <- nThreads
            st.BarrierEnable <- true
            if desc.SharedBytes > 0 then
                let mutable slm = 1024
                while slm < desc.SharedBytes do slm <- slm * 2
                st.SharedLocalMemorySize <- slm
            st.CrossThreadConstantDataReadLength <- desc.CrossThreadRegs
            st.ConstantUrbEntryReadLength <- desc.PerThreadRegs
            if desc.ScratchBytes > 0 then
                let mutable n = 0
                while (1024 <<< n) < desc.ScratchBytes do n <- n + 1
                st.PerThreadScratchSpace <- n
                st.ScratchSpaceBasePointer <- 0x10_0000UL
                mapPages (gsBase + st.ScratchSpaceBasePointer) (nThreads * (1024 <<< n))

            let curbe = Array.zeroCreate<byte> ((desc.CrossThreadRegs + nThreads * desc.PerThreadRegs) * 32)
            if desc.PushData.Length > 0 then
                Array.blit desc.PushData 0 curbe 0 (min desc.PushData.Length (desc.CrossThreadRegs * 32))
            if desc.SubgroupIdIndex >= 0 && desc.PerThreadRegs > 0 then
                for t in 0 .. nThreads - 1 do
                    let off = desc.CrossThreadRegs * 32 + t * desc.PerThreadRegs * 32 + 4 * desc.SubgroupIdIndex
                    if off + 4 <= curbe.Length then
                        writeU32LE curbe off (uint32 t)

            let (gx, gy, gz) = desc.Workgroups
            for z in 0 .. gz - 1 do
                for y in 0 .. gy - 1 do
                    for x in 0 .. gx - 1 do
                        let threads =
                            Array.init nThreads (fun t ->
                                let grf = Gen12Payload.computeThreadGrf st (uint32 x) (uint32 y) (uint32 z) t curbe
                                if desc.GenerateLocalX then
                                    for lane = 0 to desc.Simd - 1 do
                                        writeU16LE grf (32 + 2 * lane) (uint16 (t * desc.Simd + lane))
                                { Grf = grf
                                  ChannelMask = Gen12Payload.channelMask desc.Simd groupSize t })
                        match execute euMem st threads 50_000_000L with
                        | Completed _ -> ()
                        | Fault f -> failwithf "%s fault va=0x%x write=%b ip=0x%x: %s" name f.Va f.IsWrite f.Ip f.Message
                        | Unsupported (ip, msg) -> failwithf "%s unsupported ip=0x%x: %s" name ip msg
                        | StepLimit n -> failwithf "%s step limit %d" name n

            let fence = nextFence in nextFence <- nextFence + 1UL
            fence

        member _.WaitFence(_fence, _timeoutNs) = true

type Gen8EmuTransport() =
    inherit IntelEmuTransport(800, false)

type Gen11EmuTransport() =
    inherit IntelEmuTransport(1100, false)

type Gen9EmuTransport() =
    inherit IntelEmuTransport(900, false)

type XeHpgEmuTransport() =
    inherit IntelEmuTransport(1255, true)

type Gen12EmuTransport(?strictSwsb: bool) =
    inherit IntelEmuTransport(1200, defaultArg strictSwsb true)

type AmdEmuTransport(?arenaBytes: int) =
    let baseVa = 0x10000UL
    let mem : AmdEmu.Memory = {
        Bytes = Array.zeroCreate<byte> (defaultArg arenaBytes (4 * 1024 * 1024))
        Base = baseVa
    }
    // Synchronous emulation reserves the first page for launch arguments.
    let mutable nextOff = 4096UL
    let mutable nextBoId = 1UL
    let mutable nextFence = 1UL

    interface IComputeTransport<AmdDispatchDesc> with
        member _.DeviceName = "AmdEmu"

        member _.AllocBo(sizeBytes, alignment) =
            let align = max 256UL alignment
            nextOff <- (nextOff + align - 1UL) &&& ~~~(align - 1UL)
            let alignedSz = (sizeBytes + align - 1UL) &&& ~~~(align - 1UL)
            if int (nextOff + alignedSz) > mem.Bytes.Length then
                failwithf "AmdEmuTransport: arena exhausted (need %d, have %d)" (nextOff + alignedSz) mem.Bytes.Length
            let va = baseVa + nextOff
            nextOff <- nextOff + alignedSz
            let id = nextBoId in nextBoId <- nextBoId + 1UL
            { Id = id; GpuVa = va; Size = alignedSz }

        member _.FreeBo(_bo) = ()

        member _.WriteBo(bo, offset, data) =
            let off = int (bo.GpuVa - mem.Base + offset)
            Array.blit data 0 mem.Bytes off data.Length

        member _.ReadBo(bo, offset, dst) =
            let off = int (bo.GpuVa - mem.Base + offset)
            Array.blit mem.Bytes off dst 0 dst.Length

        member _.SubmitDispatch(desc) =
            let prog = AmdGcn3.decodeFor desc.Kernel.Metadata.Target desc.Kernel.Words
            let (gx, _, _) = desc.Workgroups
            Array.blit desc.Kernargs 0 mem.Bytes 0 desc.Kernargs.Length
            for x = 0 to gx - 1 do
                let w = AmdEmu.initDispatchWave baseVa x
                match AmdEmu.run w mem prog 10_000 with
                | Ok _ -> ()
                | Error e -> failwithf "AmdEmu execution failed: %s" e
            let fence = nextFence in nextFence <- nextFence + 1UL
            fence

        member _.WaitFence(_fence, _timeoutNs) = true
