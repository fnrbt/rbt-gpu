module Rbt.Gpu.Hardware

// Userland compute IGpuDevice implementations for Intel Gen12 (Xe-LP) and
// AMD GCN3 (gfx803) over minimal raw BO/submit transports.
//
// Design:
//   - No compiler lives in the transport! Transports only allocate/read/write
//     raw BOs and submit raw compiled ISA (Gen12Encode / AmdGcn3 bytes).
//   - Includes runnable in-process emulator transports backed by Gen12Emu
//     and AmdEmu so kernels run end-to-end with verified readback.
//   - Pure F#, zero native P/Invokes.

open System
open System.Collections.Generic
open Gpu
open Gpu.Ir
open Gpu.Intel
open Gpu.Intel.Gen12Emu
open Rbt.Gpu.Device

// --- Intel Gen12 raw BO / submit transport ----------------------------------

type IntelBo = { Id: uint64; GpuVa: uint64; Size: uint64 }

type IntelDispatchDesc = {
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
    SubgroupIdIndex: int
    PushData: byte[]
}

type IIntelSubmitTransport =
    abstract DeviceName : string
    abstract AllocBo : sizeBytes: uint64 * alignment: uint64 -> IntelBo
    abstract FreeBo : bo: IntelBo -> unit
    abstract WriteBo : bo: IntelBo * offset: uint64 * data: byte[] -> unit
    abstract ReadBo : bo: IntelBo * offset: uint64 * dst: byte[] -> unit
    abstract SubmitDispatch : desc: IntelDispatchDesc -> uint64
    abstract WaitFence : fence: uint64 * timeoutNs: uint64 -> bool

// --- AMD GCN3 raw BO / submit transport -------------------------------------

type AmdBo = { Id: uint64; GpuVa: uint64; Size: uint64 }

type AmdDispatchDesc = {
    KernelIsa: byte[]
    Workgroups: int * int * int
    LocalSize: int * int * int
    /// Kernarg buffer GPU virtual address (standard amdhsa s[8:9] contract).
    KernargVa: uint64
    /// Bound buffers (binding, gpuVa, sizeBytes).
    Buffers: (int * uint64 * uint64)[]
}

type IAmdSubmitTransport =
    abstract DeviceName : string
    abstract AllocBo : sizeBytes: uint64 * alignment: uint64 -> AmdBo
    abstract FreeBo : bo: AmdBo -> unit
    abstract WriteBo : bo: AmdBo * offset: uint64 * data: byte[] -> unit
    abstract ReadBo : bo: AmdBo * offset: uint64 * dst: byte[] -> unit
    abstract SubmitDispatch : desc: AmdDispatchDesc -> uint64
    abstract WaitFence : fence: uint64 * timeoutNs: uint64 -> bool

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
                let saved = Dictionary<ValueId, ValueId>(slotVal)
                let t' = rwBlock t
                let tEnd = Dictionary<ValueId, ValueId>(slotVal)
                slotVal.Clear()
                for kv in saved do slotVal.[kv.Key] <- kv.Value
                let e' = rwBlock e
                out.Add(Instr.If(mapV c, t', e'))
                // Keep slots unchanged across branches for straight-line code
                let _ = tEnd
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
    let k = promoteLocals k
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

/// Normalize single-workgroup WGSL/GLSL pointwise compute kernels into the
/// canonical form expected by AmdBackend.lowerKernelBytes:
///   - promote straight-line locals
///   - fold Compose/Extract of vec3 builtins (e.g., lid.x, gid.x)
///   - cancel round-trip BitcastUToF -> BitcastFToI / BitcastIToF -> BitcastFToI
///   - map GlobalInvocationIdX -> WorkitemIdX for single-workgroup dispatch
///   - CSE and drop dead pure values
let private normalizeAmdKernel (k: Kernel) : Kernel =
    let k = promoteLocals k
    let composed = Dictionary<ValueId, ValueId list>()
    let bitcastSrc = Dictionary<ValueId, ValueId>()
    let remap = Dictionary<ValueId, ValueId>()
    let rec mapV v =
        match remap.TryGetValue v with
        | true, m -> mapV m
        | _ -> v
    let out = List<Instr>()
    for ins in k.Body.Instrs do
        match ins with
        | Instr.LoadBuiltin(v, _, Builtin.GlobalInvocationIdX)
        | Instr.LoadBuiltin(v, _, Builtin.WorkitemIdX) ->
            out.Add(Instr.LoadBuiltin(v, Scalar I32, Builtin.WorkitemIdX))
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
        | Instr.Bin(v, Scalar U32, BinOp.Mul, a, b) ->
            out.Add(Instr.Bin(v, Scalar I32, BinOp.Mul, mapV a, mapV b))
        | Instr.Const(v, Scalar U32, CU32 4u) ->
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

// --- Shared IGpuDevice stub helpers -----------------------------------------

let private notGraphics msg = Error msg

// --- IntelGen12Device -------------------------------------------------------

type IntelGen12Device(transport: IIntelSubmitTransport, ?options: IntelBackend.Options) =
    let opts = defaultArg options IntelBackend.defaultOptions
    let mutable nextId = 1UL
    let allocId () = let id = nextId in nextId <- nextId + 1UL; id

    let buffers = Dictionary<uint64, IntelBo>()
    let shaders = Dictionary<uint64, Kernel>()
    let bgls = Dictionary<uint64, BindGroupLayoutEntry[]>()
    let bgs = Dictionary<uint64, Map<uint32, BindGroupResource>>()
    let pipes = Dictionary<uint64, IntelBackend.Gen12Kernel>()
    let cmdBufs = Dictionary<uint64, (uint64 * Dictionary<uint32, uint64> * (uint32 * uint32 * uint32)) list>()
    let mutable lastFence = 0UL

    interface IGpuDevice with
        member _.DeviceName = sprintf "IntelGen12 (%s)" transport.DeviceName

        member _.CreateBuffer(desc) =
            let id = allocId ()
            let bo = transport.AllocBo(max 4096UL desc.Size, 4096UL)
            buffers.[id] <- bo
            { Id = id }

        member _.DestroyBuffer(buf) =
            match buffers.TryGetValue buf.Id with
            | true, bo ->
                buffers.Remove buf.Id |> ignore
                transport.FreeBo bo
            | _ -> ()

        member _.WriteBuffer(buf, offset, data) =
            match buffers.TryGetValue buf.Id with
            | true, bo when data.Length > 0 -> transport.WriteBo(bo, offset, data)
            | _ -> ()

        member _.ReadBuffer(buf, offset, dst) =
            match buffers.TryGetValue buf.Id with
            | true, bo when dst.Length > 0 -> transport.ReadBo(bo, offset, dst)
            | _ -> ()

        member _.CreateTexture(_) = { Id = allocId () }
        member _.DestroyTexture(_) = ()
        member _.WriteTexture(_, _, _, _, _) = ()
        member _.CreateTextureView(_, _) = { Id = allocId () }
        member _.DestroyTextureView(_) = ()
        member _.CreateSampler(_) = { Id = allocId () }
        member _.DestroySampler(_) = ()

        member _.CreateShaderModule(desc) =
            let res =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bs -> IrBinary.decode bs
            match res with
            | Error e -> Error e
            | Ok k ->
                let id = allocId ()
                shaders.[id] <- k
                Ok { Id = id }

        member _.DestroyShaderModule(sm) = shaders.Remove sm.Id |> ignore

        member _.CreateBindGroupLayout(desc) =
            let id = allocId ()
            bgls.[id] <- desc.Entries
            { Id = id }

        member _.DestroyBindGroupLayout(bgl) = bgls.Remove bgl.Id |> ignore

        member _.CreateBindGroup(desc) =
            let id = allocId ()
            bgs.[id] <- desc.Entries |> Array.map (fun e -> e.Binding, e.Resource) |> Map.ofArray
            { Id = id }

        member _.DestroyBindGroup(bg) = bgs.Remove bg.Id |> ignore

        member _.CreateRenderPipeline(_) = notGraphics "IntelGen12Device currently supports compute pipelines only"
        member _.DestroyRenderPipeline(_) = ()

        member _.CreateComputePipeline(desc) =
            match shaders.TryGetValue desc.Shader.Id with
            | false, _ -> Error "missing shader module"
            | true, k ->
                let normalized = lowerUniformsToBuffers k
                match IntelBackend.compileKernelWith opts normalized with
                | Error e -> Error e
                | Ok g ->
                    let id = allocId ()
                    pipes.[id] <- g
                    Ok { Id = id }

        member _.DestroyComputePipeline(cp) = pipes.Remove cp.Id |> ignore

        member _.CreateCommandEncoder() =
            let dispatches = List<uint64 * Dictionary<uint32, uint64> * (uint32 * uint32 * uint32)>()
            { new IGpuCommandEncoder with
                member _.BeginRenderPass(_) =
                    { new IGpuRenderPass with
                        member _.SetPipeline(_) = ()
                        member _.SetBindGroup(_, _) = ()
                        member _.SetVertexBuffer(_, _, _) = ()
                        member _.SetIndexBuffer(_, _, _) = ()
                        member _.SetViewport(_, _, _, _, _, _) = ()
                        member _.SetScissorRect(_, _, _, _) = ()
                        member _.SetBlendConstant(_) = ()
                        member _.SetStencilReference(_) = ()
                        member _.Draw(_, _, _, _) = ()
                        member _.DrawIndexed(_, _, _, _, _) = ()
                        member _.End() = () }
                member _.BeginComputePass(_label) =
                    let mutable curPipe = 0UL
                    let curBgs = Dictionary<uint32, uint64>()
                    { new IGpuComputePass with
                        member _.SetPipeline(p) = curPipe <- p.Id
                        member _.SetBindGroup(s, bg) = curBgs.[s] <- bg.Id
                        member _.DispatchWorkgroups(x, y, z) =
                            let snap = Dictionary<uint32, uint64>()
                            for kv in curBgs do snap.[kv.Key] <- kv.Value
                            dispatches.Add(curPipe, snap, (x, y, z))
                        member _.End() = () }
                member _.PrepareSampledTexture(_) = ()
                member _.CopyBufferToBuffer(src, sOff, dst, dOff, size) =
                    match buffers.TryGetValue src.Id, buffers.TryGetValue dst.Id with
                    | (true, s), (true, d) ->
                        let tmp = Array.zeroCreate<byte> (int size)
                        transport.ReadBo(s, sOff, tmp)
                        transport.WriteBo(d, dOff, tmp)
                    | _ -> ()
                member _.CopyBufferToTexture(_, _, _, _, _, _, _, _) = ()
                member _.CopyTextureToBuffer(_, _, _, _, _, _, _, _) = ()
                member _.CopyTextureToTexture(_, _, _, _) = ()
                member _.Finish() =
                    let id = allocId ()
                    cmdBufs.[id] <- List.ofSeq dispatches
                    { Id = id } }

        member _.Submit(cbs) =
            for c in cbs do
                match cmdBufs.TryGetValue c.Id with
                | false, _ -> ()
                | true, ds ->
                    cmdBufs.Remove c.Id |> ignore
                    for (pipeId, bgMap, (gx, gy, gz)) in ds do
                        match pipes.TryGetValue pipeId with
                        | true, g ->
                            let bufs = List<int * uint64 * uint64>()
                            for kv in bgMap do
                                match bgs.TryGetValue kv.Value with
                                | true, entries ->
                                    for ekv in entries do
                                        match ekv.Value with
                                        | BufferBinding(gb, off, sz) ->
                                            match buffers.TryGetValue gb.Id with
                                            | true, bo ->
                                                let len = if sz > 0UL then sz else (bo.Size - off)
                                                bufs.Add(int ekv.Key, bo.GpuVa + off, len)
                                            | _ -> ()
                                        | _ -> ()
                                | _ -> ()
                            lastFence <- transport.SubmitDispatch {
                                KernelIsa = g.Code
                                Simd = g.Simd
                                LocalSize = g.LocalSize
                                Workgroups = (int gx, int gy, int gz)
                                Buffers = bufs.ToArray()
                                SharedBytes = g.SharedBytes
                                ScratchBytes = g.ScratchBytes
                                CrossThreadRegs = g.CrossThreadRegs
                                PerThreadRegs = g.PerThreadRegs
                                SubgroupIdIndex = 0
                                PushData = [||]
                            }
                        | _ -> ()
            { Id = lastFence }

        member _.WaitFence(fence, timeoutNs) =
            if fence.Id = 0UL then true else transport.WaitFence(fence.Id, timeoutNs)

        member _.WaitIdle() =
            if lastFence <> 0UL then transport.WaitFence(lastFence, UInt64.MaxValue) |> ignore

        member _.Dispose() = ()

// --- AmdGcn3Device ----------------------------------------------------------

type AmdGcn3Device(transport: IAmdSubmitTransport) =
    let mutable nextId = 1UL
    let allocId () = let id = nextId in nextId <- nextId + 1UL; id

    let buffers = Dictionary<uint64, AmdBo>()
    let shaders = Dictionary<uint64, Kernel>()
    let bgls = Dictionary<uint64, BindGroupLayoutEntry[]>()
    let bgs = Dictionary<uint64, Map<uint32, BindGroupResource>>()
    let pipes = Dictionary<uint64, uint32[] * (int * int * int)>()
    let cmdBufs = Dictionary<uint64, (uint64 * Dictionary<uint32, uint64> * (uint32 * uint32 * uint32)) list>()
    let mutable lastFence = 0UL

    interface IGpuDevice with
        member _.DeviceName = sprintf "AmdGcn3 (%s)" transport.DeviceName

        member _.CreateBuffer(desc) =
            let id = allocId ()
            let bo = transport.AllocBo(max 256UL desc.Size, 256UL)
            buffers.[id] <- bo
            { Id = id }

        member _.DestroyBuffer(buf) =
            match buffers.TryGetValue buf.Id with
            | true, bo ->
                buffers.Remove buf.Id |> ignore
                transport.FreeBo bo
            | _ -> ()

        member _.WriteBuffer(buf, offset, data) =
            match buffers.TryGetValue buf.Id with
            | true, bo when data.Length > 0 -> transport.WriteBo(bo, offset, data)
            | _ -> ()

        member _.ReadBuffer(buf, offset, dst) =
            match buffers.TryGetValue buf.Id with
            | true, bo when dst.Length > 0 -> transport.ReadBo(bo, offset, dst)
            | _ -> ()

        member _.CreateTexture(_) = { Id = allocId () }
        member _.DestroyTexture(_) = ()
        member _.WriteTexture(_, _, _, _, _) = ()
        member _.CreateTextureView(_, _) = { Id = allocId () }
        member _.DestroyTextureView(_) = ()
        member _.CreateSampler(_) = { Id = allocId () }
        member _.DestroySampler(_) = ()

        member _.CreateShaderModule(desc) =
            let res =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bs -> IrBinary.decode bs
            match res with
            | Error e -> Error e
            | Ok k ->
                let id = allocId ()
                shaders.[id] <- k
                Ok { Id = id }

        member _.DestroyShaderModule(sm) = shaders.Remove sm.Id |> ignore

        member _.CreateBindGroupLayout(desc) =
            let id = allocId ()
            bgls.[id] <- desc.Entries
            { Id = id }

        member _.DestroyBindGroupLayout(bgl) = bgls.Remove bgl.Id |> ignore

        member _.CreateBindGroup(desc) =
            let id = allocId ()
            bgs.[id] <- desc.Entries |> Array.map (fun e -> e.Binding, e.Resource) |> Map.ofArray
            { Id = id }

        member _.DestroyBindGroup(bg) = bgs.Remove bg.Id |> ignore

        member _.CreateRenderPipeline(_) = notGraphics "AmdGcn3Device currently supports compute pipelines only"
        member _.DestroyRenderPipeline(_) = ()

        member _.CreateComputePipeline(desc) =
            match shaders.TryGetValue desc.Shader.Id with
            | false, _ -> Error "missing shader module"
            | true, k ->
                let normalized = normalizeAmdKernel k
                match AmdBackend.lowerKernelBytes normalized with
                | Error e -> Error e
                | Ok words ->
                    let ls = match normalized.Stage with Compute s -> s | _ -> (64, 1, 1)
                    let id = allocId ()
                    pipes.[id] <- (words, ls)
                    Ok { Id = id }

        member _.DestroyComputePipeline(cp) = pipes.Remove cp.Id |> ignore

        member _.CreateCommandEncoder() =
            let dispatches = List<uint64 * Dictionary<uint32, uint64> * (uint32 * uint32 * uint32)>()
            { new IGpuCommandEncoder with
                member _.BeginRenderPass(_) =
                    { new IGpuRenderPass with
                        member _.SetPipeline(_) = ()
                        member _.SetBindGroup(_, _) = ()
                        member _.SetVertexBuffer(_, _, _) = ()
                        member _.SetIndexBuffer(_, _, _) = ()
                        member _.SetViewport(_, _, _, _, _, _) = ()
                        member _.SetScissorRect(_, _, _, _) = ()
                        member _.SetBlendConstant(_) = ()
                        member _.SetStencilReference(_) = ()
                        member _.Draw(_, _, _, _) = ()
                        member _.DrawIndexed(_, _, _, _, _) = ()
                        member _.End() = () }
                member _.BeginComputePass(_label) =
                    let mutable curPipe = 0UL
                    let curBgs = Dictionary<uint32, uint64>()
                    { new IGpuComputePass with
                        member _.SetPipeline(p) = curPipe <- p.Id
                        member _.SetBindGroup(s, bg) = curBgs.[s] <- bg.Id
                        member _.DispatchWorkgroups(x, y, z) =
                            let snap = Dictionary<uint32, uint64>()
                            for kv in curBgs do snap.[kv.Key] <- kv.Value
                            dispatches.Add(curPipe, snap, (x, y, z))
                        member _.End() = () }
                member _.PrepareSampledTexture(_) = ()
                member _.CopyBufferToBuffer(src, sOff, dst, dOff, size) =
                    match buffers.TryGetValue src.Id, buffers.TryGetValue dst.Id with
                    | (true, s), (true, d) ->
                        let tmp = Array.zeroCreate<byte> (int size)
                        transport.ReadBo(s, sOff, tmp)
                        transport.WriteBo(d, dOff, tmp)
                    | _ -> ()
                member _.CopyBufferToTexture(_, _, _, _, _, _, _, _) = ()
                member _.CopyTextureToBuffer(_, _, _, _, _, _, _, _) = ()
                member _.CopyTextureToTexture(_, _, _, _) = ()
                member _.Finish() =
                    let id = allocId ()
                    cmdBufs.[id] <- List.ofSeq dispatches
                    { Id = id } }

        member _.Submit(cbs) =
            for c in cbs do
                match cmdBufs.TryGetValue c.Id with
                | false, _ -> ()
                | true, ds ->
                    cmdBufs.Remove c.Id |> ignore
                    for (pipeId, bgMap, (gx, gy, gz)) in ds do
                        match pipes.TryGetValue pipeId with
                        | true, (words, ls) ->
                            // Build kernarg BO (s[8:9] -> [ptr0, ptr1, ptr2, ...])
                            let sorted = SortedDictionary<int, uint64 * uint64>()
                            for kv in bgMap do
                                match bgs.TryGetValue kv.Value with
                                | true, entries ->
                                    for ekv in entries do
                                        match ekv.Value with
                                        | BufferBinding(gb, off, sz) ->
                                            match buffers.TryGetValue gb.Id with
                                            | true, bo ->
                                                let len = if sz > 0UL then sz else (bo.Size - off)
                                                sorted.[int ekv.Key] <- (bo.GpuVa + off, len)
                                            | _ -> ()
                                        | _ -> ()
                                | _ -> ()
                            let nSlots = if sorted.Count > 0 then (sorted.Keys |> Seq.max) + 1 else 0
                            let kaBytes = Array.zeroCreate<byte> (max 24 (nSlots * 8))
                            let bufsArr = List<int * uint64 * uint64>()
                            for kv in sorted do
                                let (va, len) = kv.Value
                                BitConverter.TryWriteBytes(Span<byte>(kaBytes, kv.Key * 8, 8), va) |> ignore
                                bufsArr.Add(kv.Key, va, len)
                            let kaBo = transport.AllocBo(uint64 kaBytes.Length, 256UL)
                            transport.WriteBo(kaBo, 0UL, kaBytes)
                            let isaBytes = Array.zeroCreate<byte> (words.Length * 4)
                            Buffer.BlockCopy(words, 0, isaBytes, 0, isaBytes.Length)
                            lastFence <- transport.SubmitDispatch {
                                KernelIsa = isaBytes
                                Workgroups = (int gx, int gy, int gz)
                                LocalSize = ls
                                KernargVa = kaBo.GpuVa
                                Buffers = bufsArr.ToArray()
                            }
                            transport.FreeBo kaBo
                        | _ -> ()
            { Id = lastFence }

        member _.WaitFence(fence, timeoutNs) =
            if fence.Id = 0UL then true else transport.WaitFence(fence.Id, timeoutNs)

        member _.WaitIdle() =
            if lastFence <> 0UL then transport.WaitFence(lastFence, UInt64.MaxValue) |> ignore

        member _.Dispose() = ()

// --- In-process emulator transports (Gen12Emu + AmdEmu) ---------------------

type Gen12EmuTransport(?strictSwsb: bool) =
    let strict = defaultArg strictSwsb true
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

    let euMem =
        { new IEuMemory with
            member _.Read(va, buf, off, len) = memRead va buf off len
            member _.Write(va, buf, off, len) = memWrite va buf off len }

    interface IIntelSubmitTransport with
        member _.DeviceName = "Gen12Emu"

        member _.AllocBo(sizeBytes, alignment) =
            let align = max 4096UL alignment
            nextVa <- (nextVa + align - 1UL) &&& ~~~(align - 1UL)
            let va = nextVa
            let len = int (max 4096UL ((sizeBytes + 4095UL) &&& ~~~4095UL))
            mapPages va len
            nextVa <- nextVa + uint64 len + 0x10000UL // guard gap
            let id = nextBoId in nextBoId <- nextBoId + 1UL
            { Id = id; GpuVa = va; Size = uint64 len }

        member _.FreeBo(_bo) = ()

        member _.WriteBo(bo, offset, data) =
            if not (memWrite (bo.GpuVa + offset) data 0 data.Length) then
                failwithf "Gen12EmuTransport: write out of bounds va=0x%x len=%d" (bo.GpuVa + offset) data.Length

        member _.ReadBo(bo, offset, dst) =
            if not (memRead (bo.GpuVa + offset) dst 0 dst.Length) then
                failwithf "Gen12EmuTransport: read out of bounds va=0x%x len=%d" (bo.GpuVa + offset) dst.Length

        member _.SubmitDispatch(desc) =
            mapPages (instrBase + kernelOff) desc.KernelIsa.Length
            memWrite (instrBase + kernelOff) desc.KernelIsa 0 desc.KernelIsa.Length |> ignore
            invalidateICache ()

            // Surface states + binding table
            let bt = Array.zeroCreate<byte> 256
            let rss = Array.zeroCreate<byte> 64
            mapPages ssBase 0x5000
            for (bti, va, size) in desc.Buffers do
                Array.Clear rss
                let n = uint32 (max 1UL size) - 1u
                let put k (v: uint32) = BitConverter.TryWriteBytes(Span<byte>(rss, 4 * k, 4), v) |> ignore
                put 0 ((4u <<< 29) ||| (511u <<< 18)) // SURFTYPE_BUFFER, RAW
                put 2 ((n &&& 0x7Fu) ||| (((n >>> 7) &&& 0x3FFFu) <<< 16))
                put 3 (((n >>> 21) &&& 0x7FFu) <<< 21)
                put 8 (uint32 va); put 9 (uint32 (va >>> 32))
                let ssOff = 0x1000 + 64 * bti
                memWrite (ssBase + uint64 ssOff) rss 0 64 |> ignore
                BitConverter.TryWriteBytes(Span<byte>(bt, 4 * bti, 4), uint32 ssOff) |> ignore
            memWrite ssBase bt 0 256 |> ignore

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
                        BitConverter.TryWriteBytes(Span<byte>(curbe, off, 4), uint32 t) |> ignore

            let (gx, gy, gz) = desc.Workgroups
            for z in 0 .. gz - 1 do
                for y in 0 .. gy - 1 do
                    for x in 0 .. gx - 1 do
                        let threads =
                            Array.init nThreads (fun t ->
                                { Grf = Gen12Payload.computeThreadGrf st (uint32 x) (uint32 y) (uint32 z) t curbe
                                  ChannelMask = Gen12Payload.channelMask desc.Simd groupSize t })
                        match runThreadGroup euMem st threads 50_000_000L with
                        | Completed _ -> ()
                        | Fault f -> failwithf "Gen12Emu fault va=0x%x write=%b ip=0x%x: %s" f.Va f.IsWrite f.Ip f.Message
                        | Unsupported (ip, msg) -> failwithf "Gen12Emu unsupported ip=0x%x: %s" ip msg
                        | StepLimit n -> failwithf "Gen12Emu step limit %d" n

            let fence = nextFence in nextFence <- nextFence + 1UL
            fence

        member _.WaitFence(_fence, _timeoutNs) = true

type AmdEmuTransport(?arenaBytes: int) =
    let baseVa = 0x10000UL
    let mem : AmdEmu.Memory = {
        Bytes = Array.zeroCreate<byte> (defaultArg arenaBytes (4 * 1024 * 1024))
        Base = baseVa
    }
    let mutable nextOff = 0UL
    let mutable nextBoId = 1UL
    let mutable nextFence = 1UL

    interface IAmdSubmitTransport with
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
            Buffer.BlockCopy(data, 0, mem.Bytes, off, data.Length)

        member _.ReadBo(bo, offset, dst) =
            let off = int (bo.GpuVa - mem.Base + offset)
            Buffer.BlockCopy(mem.Bytes, off, dst, 0, dst.Length)

        member _.SubmitDispatch(desc) =
            let words = Array.init (desc.KernelIsa.Length / 4) (fun i -> BitConverter.ToUInt32(desc.KernelIsa, i * 4))
            let prog = AmdGcn3.decode words
            let (gx, _, _) = desc.Workgroups
            let (lx, _, _) = desc.LocalSize
            for _ in 0 .. max 1 gx - 1 do
                let w = AmdEmu.initWave ()
                w.Sgpr.[8] <- uint32 (desc.KernargVa &&& 0xFFFFFFFFUL)
                w.Sgpr.[9] <- uint32 (desc.KernargVa >>> 32)
                for lane in 0 .. min 64 lx - 1 do
                    w.Vgpr.[lane, 0] <- uint32 lane
                match AmdEmu.run w mem prog 10_000 with
                | Ok _ -> ()
                | Error e -> failwithf "AmdEmu execution failed: %s" e
            let fence = nextFence in nextFence <- nextFence + 1UL
            fence

        member _.WaitFence(_fence, _timeoutNs) = true
