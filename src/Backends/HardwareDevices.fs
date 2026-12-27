module Rbt.Gpu.Hardware

// Shared user-space buffer compute device. Compilation and argument
// packing happen here; transports own submission and resource lifetimes.

open System
open System.Collections.Generic
open Gpu
open Gpu.Ir
open Gpu.Intel
open Gpu.Intel.Gen12Emu
open Rbt.Gpu.Device

// --- Intel raw BO / submit transport ----------------------------------------

type ComputeBo = { Id: uint64; GpuVa: uint64; Size: uint64 }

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

/// SubmitDispatch retains all referenced BOs and launch data until its
/// fence signals. FreeBo drops the client reference only.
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
///   - promote straight-line locals
///   - fold Compose/Extract of vec3 builtins (e.g., lid.x, gid.x)
///   - cancel round-trip BitcastUToF -> BitcastFToI / BitcastIToF -> BitcastFToI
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

type private ComputeCommand =
    | Dispatch of uint64 * Dictionary<uint32, uint64> * (uint32 * uint32 * uint32)
    | Copy of ComputeBo * uint64 * ComputeBo * uint64 * int

type private BindingMap = Dictionary<struct (int * int), struct (uint64 * uint64)>

[<AbstractClass>]
type BufferComputeDevice<'Kernel,'Dispatch> internal
    (transport: IComputeTransport<'Dispatch>, name: string, compile: Kernel -> Result<'Kernel, string>,
     pack: 'Kernel -> int * int * int -> BindingMap -> 'Dispatch) =
    let unsupported () = raise (NotSupportedException(name + " supports buffer compute only"))
    let mutable nextId = 1UL
    let allocId () = let id = nextId in nextId <- nextId + 1UL; id

    let buffers = Dictionary<uint64, ComputeBo>()
    let shaders = Dictionary<uint64, Kernel>()
    let bgls = Dictionary<uint64, BindGroupLayoutEntry[]>()
    let bgs = Dictionary<uint64, Map<uint32, BindGroupResource>>()
    let pipes = Dictionary<uint64, 'Kernel>()
    let cmdBufs = Dictionary<uint64, List<ComputeCommand>>()
    let mutable lastFence = 0UL
    let wait () =
        if lastFence <> 0UL && not (transport.WaitFence(lastFence, UInt64.MaxValue)) then
            raise (TimeoutException(name + " fence wait failed"))

    interface IGpuDevice with
        member _.DeviceName = sprintf "%s (%s)" name transport.DeviceName

        member _.CreateBuffer(desc) =
            let id = allocId ()
            let bo = transport.AllocBo(desc.Size, 4096UL)
            buffers.[id] <- { bo with Size = desc.Size }
            { Id = id }

        member _.DestroyBuffer(buf) =
            match buffers.TryGetValue buf.Id with
            | true, bo ->
                buffers.Remove buf.Id |> ignore
                transport.FreeBo bo
            | _ -> ()

        member _.WriteBuffer(buf, offset, data) =
            match buffers.TryGetValue buf.Id with
            | true, bo when offset <= bo.Size && uint64 data.Length <= bo.Size - offset ->
                if data.Length > 0 then transport.WriteBo(bo, offset, data)
            | _ -> invalidArg "buf" "invalid buffer or write range"

        member _.ReadBuffer(buf, offset, dst) =
            match buffers.TryGetValue buf.Id with
            | true, bo when offset <= bo.Size && uint64 dst.Length <= bo.Size - offset ->
                if dst.Length > 0 then transport.ReadBo(bo, offset, dst)
            | _ -> invalidArg "buf" "invalid buffer or read range"

        member _.CreateTexture(_) = unsupported ()
        member _.DestroyTexture(_) = unsupported ()
        member _.WriteTexture(_, _, _, _, _) = unsupported ()
        member _.CreateTextureView(_, _) = unsupported ()
        member _.DestroyTextureView(_) = unsupported ()
        member _.CreateSampler(_) = unsupported ()
        member _.DestroySampler(_) = unsupported ()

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

        member _.CreateRenderPipeline(_) = Error (name + " supports buffer compute only")
        member _.DestroyRenderPipeline(_) = ()

        member _.CreateComputePipeline(desc) =
            match shaders.TryGetValue desc.Shader.Id with
            | false, _ -> Error "missing shader module"
            | true, k ->
                match compile k with
                | Error e -> Error e
                | Ok g ->
                    let id = allocId ()
                    pipes.[id] <- g
                    Ok { Id = id }

        member _.DestroyComputePipeline(cp) = pipes.Remove cp.Id |> ignore

        member _.CreateCommandEncoder() =
            let commands = List<ComputeCommand>()
            { new IGpuCommandEncoder with
                member _.BeginRenderPass(_) = unsupported ()
                member _.BeginComputePass(_label) =
                    let mutable curPipe = 0UL
                    let curBgs = Dictionary<uint32, uint64>()
                    { new IGpuComputePass with
                        member _.SetPipeline(p) = curPipe <- p.Id
                        member _.SetBindGroup(s, bg) = curBgs.[s] <- bg.Id
                        member _.DispatchWorkgroups(x, y, z) =
                            commands.Add(Dispatch(curPipe, Dictionary(curBgs), (x, y, z)))
                        member _.End() = () }
                member _.PrepareSampledTexture(_) = unsupported ()
                member _.CopyBufferToBuffer(src, sOff, dst, dOff, size) =
                    let s, d = buffers.[src.Id], buffers.[dst.Id]
                    if size > uint64 Int32.MaxValue || sOff > s.Size || size > s.Size - sOff ||
                       dOff > d.Size || size > d.Size - dOff then invalidArg "size" "buffer copy out of range"
                    commands.Add(Copy(s, sOff, d, dOff, int size))
                member _.CopyBufferToTexture(_, _, _, _, _, _, _, _) = unsupported ()
                member _.CopyTextureToBuffer(_, _, _, _, _, _, _, _) = unsupported ()
                member _.CopyTextureToTexture(_, _, _, _) = unsupported ()
                member _.Finish() =
                    let id = allocId ()
                    cmdBufs.[id] <- commands
                    { Id = id } }

        member _.Submit(cbs) =
            for c in cbs do
                let commands = cmdBufs.[c.Id]
                cmdBufs.Remove c.Id |> ignore
                for cmd in commands do
                    match cmd with
                    | Copy(s, sOff, d, dOff, size) ->
                        wait ()
                        let tmp = Array.zeroCreate<byte> size
                        transport.ReadBo(s, sOff, tmp)
                        transport.WriteBo(d, dOff, tmp)
                    | Dispatch(pipeId, bgMap, (gx, gy, gz)) ->
                        let g = pipes.[pipeId]
                        let bufs = BindingMap()
                        for kv in bgMap do
                            for ekv in bgs.[kv.Value] do
                                match ekv.Value with
                                | BufferBinding(gb, off, sz) ->
                                    let bo = buffers.[gb.Id]
                                    if off >= bo.Size || sz > bo.Size - off then invalidArg "binding" "buffer range"
                                    let len = if sz > 0UL then sz else bo.Size - off
                                    bufs.Add(struct (int kv.Key, int ekv.Key), struct (bo.GpuVa + off, len))
                                | _ -> unsupported ()
                        if gx <> 0u && gy <> 0u && gz <> 0u then
                            if max gx (max gy gz) > uint32 Int32.MaxValue then invalidArg "groups" "workgroup count overflow"
                            lastFence <- transport.SubmitDispatch(pack g (int gx, int gy, int gz) bufs)
            { Id = lastFence }

        member _.WaitFence(fence, timeoutNs) =
            if fence.Id = 0UL then true else transport.WaitFence(fence.Id, timeoutNs)

        member _.WaitIdle() = wait ()

        member _.Dispose() =
            wait ()
            for bo in buffers.Values do transport.FreeBo bo
            buffers.Clear()

let private groupZero (buffers: BindingMap) =
    [| for kv in buffers do
           let struct (set, binding) = kv.Key
           if set <> 0 then invalidArg "set" "only group zero is supported"
           let struct (va, size) = kv.Value
           yield binding, va, size |]

let private intelDispatch (g: IntelBackend.Gen12Kernel) groups buffers =
    let bindings = groupZero buffers
    for binding in g.Bindings do
        if binding < 253 && not (buffers.ContainsKey(struct (0, binding))) then invalidArg "buffers" "missing Intel binding"
    { GfxVersion = g.GfxVersion; KernelIsa = g.Code; Simd = g.Simd; LocalSize = g.LocalSize
      Workgroups = groups; Buffers = bindings; SharedBytes = g.SharedBytes; ScratchBytes = g.ScratchBytes
      CrossThreadRegs = g.CrossThreadRegs; PerThreadRegs = g.PerThreadRegs; GenerateLocalX = g.GfxVersion = 1255
      SubgroupIdIndex = if g.PerThreadRegs = 0 then -1 else 0
      PushData = [||] }

[<AbstractClass>]
type IntelComputeDevice internal (transport, name, compile) =
    inherit BufferComputeDevice<IntelBackend.Gen12Kernel,IntelDispatchDesc>(transport, name, lowerUniformsToBuffers >> compile, intelDispatch)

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
    let bindings = groupZero buffers
    Array.sortInPlaceBy (fun (binding, _, _) -> binding) bindings
    match AmdBackend.validateDispatch g.Metadata groups bindings with
    | Error e -> invalidArg "dispatch" e
    | Ok () ->
        let args = Array.zeroCreate<byte> g.Metadata.KernargBytes
        for binding, va, _ in bindings do
            System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(args.AsSpan(8 * binding), va)
        { Kernel = g; Workgroups = groups; Kernargs = args; Buffers = bindings }

type AmdGcnDevice(target, transport) =
    inherit BufferComputeDevice<AmdBackend.CompiledKernel,AmdDispatchDesc>(
        transport, sprintf "AMD %A" target, normalizeAmdKernel >> AmdBackend.compile target, amdDispatch)

let private rdnaDispatch (program: Rdna.Program) groups (buffers: BindingMap) =
    let resolve resource =
        let key = match resource with Rdna.Storage n -> struct (0, n) | Rdna.Uniform(s,n) -> struct (s,n)
        let struct (va, _) = buffers.[key]
        va
    { Program = program; Workgroups = groups; Kernargs = Rdna.packKernargs program groups resolve }

type AmdRdnaDevice(target, transport) =
    inherit BufferComputeDevice<Rdna.Program,RdnaDispatchDesc>(transport, Rdna.targetName target, Rdna.compile target, rdnaDispatch)

let private nvidiaDispatch (program: Nvidia.CompiledKernel) groups (buffers: BindingMap) =
    let args = Array.zeroCreate<uint64> (program.Resources.Length * 2)
    program.Resources |> List.iteri (fun i resource ->
        let key = match resource with Nvidia.Storage n -> struct (0, n) | Nvidia.Uniform(s,n) -> struct (s,n)
        let struct (va, len) = buffers.[key]
        args.[2*i] <- va
        args.[2*i+1] <- len)
    { Program = program; Workgroups = groups; Parameters = args }

type NvidiaDevice(target, transport) =
    inherit BufferComputeDevice<Nvidia.CompiledKernel,NvidiaDispatchDesc>(transport, Nvidia.architecture target, Nvidia.compile target, nvidiaDispatch)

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

    let euMem =
        { new IEuMemory with
            member _.Read(va, buf, off, len) = memRead va buf off len
            member _.Write(va, buf, off, len) = memWrite va buf off len }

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

        member _.FreeBo(_bo) = ()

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
                        BitConverter.TryWriteBytes(Span<byte>(curbe, off, 4), uint32 t) |> ignore

            let (gx, gy, gz) = desc.Workgroups
            for z in 0 .. gz - 1 do
                for y in 0 .. gy - 1 do
                    for x in 0 .. gx - 1 do
                        let threads =
                            Array.init nThreads (fun t ->
                                let grf = Gen12Payload.computeThreadGrf st (uint32 x) (uint32 y) (uint32 z) t curbe
                                if desc.GenerateLocalX then
                                    for lane = 0 to desc.Simd - 1 do
                                        BitConverter.TryWriteBytes(grf.AsSpan(32 + 2 * lane, 2), uint16 (t * desc.Simd + lane)) |> ignore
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
            Buffer.BlockCopy(data, 0, mem.Bytes, off, data.Length)

        member _.ReadBo(bo, offset, dst) =
            let off = int (bo.GpuVa - mem.Base + offset)
            Buffer.BlockCopy(mem.Bytes, off, dst, 0, dst.Length)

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
