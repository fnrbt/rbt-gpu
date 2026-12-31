module Rbt.Gpu.Render.Client

// Recording IGpuDevice over an ITransport.
//
// Resource operations queue in FIFO order and leave in bounded batches. Encoders
// record privately and join that queue only at Submit, so resources created while
// recording always precede their use. Nothing waits for the provider except
// ReadBuffer, WaitFence, WaitIdle, Dispose and in-flight backpressure.
//
// Misuse detected here throws and leaves the device usable. Transport, codec and
// provider failures are terminal. Like other backends, a device and its encoders
// need external synchronization; separate devices are independent.

open System
open System.Collections.Generic
open System.Diagnostics
open System.Text
open Gpu.RbtCompat
#if !RBT
open System.Threading
#endif
open Rbt.Gpu.Device
open Rbt.Gpu.Render.Protocol

// Handle layout: 24-bit device ordinal | fence bit | 39-bit per-device counter.
// Ordinals are never reused, so a handle is unique in the process.
[<Literal>]
let private CounterBits = 39
[<Literal>]
let private MaxOrdinal = 0xFFFFFFL
let private fenceBit = 1UL <<< CounterBits
let private counterMask = fenceBit - 1UL

let mutable private lastOrdinal = 0L

let private nextOrdinal () =
#if RBT
    lastOrdinal <- lastOrdinal + 1L
    let ordinal = lastOrdinal
#else
    let ordinal = Interlocked.Increment(&lastOrdinal)
#endif
    if ordinal > MaxOrdinal then invalidOp "Render device space exhausted"
    uint64 ordinal

[<Literal>]
let private MaxInFlightBatches = 64
[<Literal>]
let private MaxInFlightBytes = 268435456L // 256 MiB
[<Literal>]
let private Infinite = UInt64.MaxValue
[<Literal>]
let private NoRead = -1

// Conservative encoded sizes, used to split batches before encoding them. Every
// command's fixed part and every descriptor array element fits in one Unit.
[<Literal>]
let private Unit = 64L
/// Exact encoded size of a StencilState: two faces of six bytes.
[<Literal>]
let private StencilStateBytes = 12L
let private byteBudget = int64 MaxCommandBytes - 256L // leaves room for the header

// The codec's own field limits, checked here because a codec error is terminal.
[<Literal>]
let private MaxTextBytes = 4096
[<Literal>]
let private MaxItems = 4096
let private textCost (s: string) : int64 =
    if isNull s then 0L
    else
        let bytes =
            match utf8BytesStrict s with
            | Ok bs -> bs.Length
            | Error _ -> invalidOp "Label or entry point is not valid Unicode"
        if bytes > MaxTextBytes then invalidOp "Label or entry point is too long"
        int64 bytes
let private arrayCost (items: 'a[]) : int64 =
    if items.Length > MaxItems then invalidOp "Too many descriptor or submission entries"
    Unit * int64 items.Length
let private text (s: string) = if isNull s then "" else s

let private checkCost cost =
    if cost > byteBudget then invalidOp "Command exceeds the render command size limit"

let private checkRange (capacity: uint64) (offset: uint64) (size: uint64) =
    if offset > capacity || size > capacity - offset then invalidOp "Buffer range out of bounds"

type private Kind =
    | Buffer = 0
    | Texture = 1
    | TextureView = 2
    | Sampler = 3
    | ShaderModule = 4
    | BindGroupLayout = 5
    | BindGroup = 6
    | RenderPipeline = 7
    | ComputePipeline = 8

/// Capacity is the byte size of a buffer. Refs are the handles that must stay
/// alive for this one to be usable, transitively.
type private Resource = { Kind: Kind; Capacity: uint64; Refs: uint64[] }

/// Fence is the fence ordinal completed by this batch, or zero.
type private InFlight = { BatchSerial: uint64; Fence: uint64; ReadLength: int; Bytes: int64 }

type private Recording() =
    member val Commands = ResizeArray<Command>()
    member val Refs = HashSet<uint64>()
    member val Cost = 0L with get, set
    member val Finished = false with get, set
    member val InPass = false with get, set
    /// Identifies the current pass, so stale pass objects are recognized.
    member val Pass = 0 with get, set

type private ClientRenderPass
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
        endPass: unit -> unit,
        setStencilReferences: byte -> byte -> unit
    ) =
    interface IGpuRenderPass with
        member _.SetPipeline p = setPipeline p
        member _.SetBindGroup(index, group) = setBindGroup index group
        member _.SetVertexBuffer(slot, b, offset) = setVertexBuffer slot b offset
        member _.SetIndexBuffer(b, format, offset) = setIndexBuffer b format offset
        member _.SetViewport(x, y, w, h, near, far) = setViewport x y w h near far
        member _.SetScissorRect(x, y, w, h) = setScissorRect x y w h
        member _.SetBlendConstant color = setBlendConstant color
        member _.SetStencilReference value = setStencilReference value
#if RBT
        member _.SetStencilReferences(front, back) = setStencilReferences front back
#endif
        member _.Draw(vertices, instances, firstVertex, firstInstance) = draw vertices instances firstVertex firstInstance
        member _.DrawIndexed(indices, instances, firstIndex, baseVertex, firstInstance) = drawIndexed indices instances firstIndex baseVertex firstInstance
        member _.End() = endPass ()
    interface IStencilRenderPass with
        member _.SetStencilReferences(front, back) = setStencilReferences front back

type private ClientComputePass
    (
        setPipeline: GpuComputePipeline -> unit,
        setBindGroup: uint32 -> GpuBindGroup -> unit,
        dispatchWorkgroups: uint32 -> uint32 -> uint32 -> unit,
        endPass: unit -> unit
    ) =
    interface IGpuComputePass with
        member _.SetPipeline p = setPipeline p
        member _.SetBindGroup(index, group) = setBindGroup index group
        member _.DispatchWorkgroups(x, y, z) = dispatchWorkgroups x y z
        member _.End() = endPass ()

type private ClientCommandEncoder
    (
        beginRenderPass: RenderPassDescriptor -> IGpuRenderPass,
        beginComputePass: string -> IGpuComputePass,
        prepareSampledTexture: GpuTexture -> unit,
        copyBufferToBuffer: GpuBuffer -> uint64 -> GpuBuffer -> uint64 -> uint64 -> unit,
        copyBufferToTexture: GpuBuffer -> uint64 -> uint32 -> GpuTexture -> uint32 -> uint32 -> uint32 -> uint32 -> unit,
        copyTextureToBuffer: GpuTexture -> uint32 -> uint32 -> uint32 -> uint32 -> GpuBuffer -> uint64 -> uint32 -> unit,
        copyTextureToTexture: GpuTexture -> GpuTexture -> uint32 -> uint32 -> unit,
        finish: unit -> GpuCommandBuffer
    ) =
    interface IGpuCommandEncoder with
        member _.BeginRenderPass d = beginRenderPass d
        member _.BeginComputePass label = beginComputePass label
        member _.PrepareSampledTexture t = prepareSampledTexture t
        member _.CopyBufferToBuffer(src, srcOffset, dst, dstOffset, size) = copyBufferToBuffer src srcOffset dst dstOffset size
        member _.CopyBufferToTexture(src, offset, bytesPerRow, dst, x, y, w, h) = copyBufferToTexture src offset bytesPerRow dst x y w h
        member _.CopyTextureToBuffer(src, x, y, w, h, dst, offset, bytesPerRow) = copyTextureToBuffer src x y w h dst offset bytesPerRow
        member _.CopyTextureToTexture(src, dst, w, h) = copyTextureToTexture src dst w h
        member _.Finish() = finish ()

type private Client(transport: ITransport) =
    let prefix = nextOrdinal () <<< (CounterBits + 1)
    let mutable lastId = 0UL
    let mutable lastFence = 0UL
    let mutable completedFence = 0UL
    let mutable lastSerial = 0UL
    let mutable disposed = false
    let mutable fault : string = null

    let live = Dictionary<uint64, Resource>()
    let recordings = Dictionary<uint64, Recording>() // finished, not yet submitted

    let pending = ResizeArray<Command>()
    let mutable pendingCost = 0L
    let grants = ResizeArray<byte[]>()
    let mutable grantBytes = 0L

    let inFlight = SimpleQueue<InFlight>()
    let mutable inFlightBytes = 0L
    let mutable readResult : byte[] = null

    // --- faults ---

    let clearPending () =
        pending.Clear()
        pendingCost <- 0L
        grants.Clear()
        grantBytes <- 0L

    /// Record a terminal fault. The first one wins.
    let poison (message: string) =
        if isNull fault then fault <- message
        clearPending ()

    let fail (message: string) : 'a =
        poison message
        invalidOp fault

    let checkDisposed () = if disposed then raise (ObjectDisposedException "Render client")

    let healthy () =
        checkDisposed ()
        if not (isNull fault) then invalidOp fault

    let attempt (what: string) (f: unit -> 'a) : 'a =
        try f () with e -> fail (what + ": " + e.Message)

    // --- completions ---

    /// Consume the oldest completion; false on timeout. A provider error poisons
    /// the device but keeps the stream in step, so later completions can follow.
    let consume (timeout: uint64) : bool =
        let head = inFlight.Peek()
        match attempt "Render transport wait failed" (fun () -> transport.Wait(head.BatchSerial, timeout)) with
        | Option.None -> false
        | Some (completion: Completion) ->
            if completion.Serial <> head.BatchSerial then fail "Render completion serial mismatch"
            inFlight.Dequeue() |> ignore
            inFlightBytes <- inFlightBytes - head.Bytes
            match completion.Outcome with
            | Error message -> poison ("Render provider failed: " + message)
            | Ok (Some data) when head.ReadLength <> NoRead && not (isNull data) && data.Length = head.ReadLength ->
                readResult <- data
            | Ok Option.None when head.ReadLength = NoRead -> ()
            | Ok _ -> fail "Invalid render completion payload"
            if head.Fence <> 0UL then completedFence <- head.Fence
            true

    /// Consume completions in order until reached, within one total timeout.
    let drain (timeout: uint64) (reached: unit -> bool) : bool =
        let start = getTimestamp ()
        let remaining () =
            if timeout = Infinite then Infinite
            else
                let elapsed = elapsedNs start
                if elapsed >= timeout then 0UL else timeout - elapsed
        let mutable arriving = true
        while arriving && not (reached ()) do
            arriving <- consume (remaining ())
        healthy ()
        if not arriving && timeout = Infinite then fail "Render transport abandoned an unbounded wait"
        arriving

    let drainAll () = drain Infinite (fun () -> inFlight.Count = 0) |> ignore

    // --- batches ---

    let flush (fence: uint64) (readLength: int) =
        if pending.Count > 0 then
            let commands =
                match attempt "Render encoding failed" (fun () -> Codec.encode (pending.ToArray())) with
                | Ok bytes when bytes.Length <= MaxCommandBytes -> bytes
                | Ok _ -> fail "Encoded render batch is too large"
                | Error message -> fail ("Render encoding failed: " + message)
            let size = int64 commands.Length + grantBytes
            drain Infinite (fun () ->
                inFlight.Count = 0
                || (inFlight.Count < MaxInFlightBatches && inFlightBytes + size <= MaxInFlightBytes))
            |> ignore
            lastSerial <- lastSerial + 1UL
            let batch : Batch = { Serial = lastSerial; Commands = commands; Grants = grants.ToArray() }
            clearPending ()
            let pushBatch () =
#if RBT
                transport.Push batch
#else
                match transport with
                | :? IOwnedTransport as owned -> owned.PushOwned batch
                | _ -> transport.Push batch
#endif
            let mutable accepted = false
            while not accepted do
                match attempt "Render transport push failed" pushBatch with
                | Ok () -> accepted <- true
                | Error QueueFull when inFlight.Count > 0 ->
                    // The transport holds fewer batches than we allow: free its oldest slot.
                    let count = inFlight.Count
                    drain Infinite (fun () -> inFlight.Count < count) |> ignore
                | Error message -> fail ("Render transport push failed: " + message)
            inFlight.Enqueue { BatchSerial = batch.Serial; Fence = fence; ReadLength = readLength; Bytes = size }
            inFlightBytes <- inFlightBytes + size

    /// Make room for commands that must share one batch.
    let reserve count cost =
        healthy ()
        if pending.Count + count > MaxCommands || pendingCost + cost > byteBudget then flush 0UL NoRead

    let append cost command =
        pending.Add command
        pendingCost <- pendingCost + cost

    let enqueue cost command =
        healthy ()
        checkCost cost
        reserve 1 cost
        append cost command

    let uploadWithCopy (takeOwnership: bool) (data: byte[]) (command: int -> Command) =
        healthy ()
        if data.Length > MaxGrantBytes then invalidOp "Upload exceeds the render grant size limit"
        // Reserve everything first: a flush restarts grant numbering.
        reserve 1 Unit
        if grants.Count = MaxGrants || grantBytes + int64 data.Length > int64 MaxGrantBytes then flush 0UL NoRead
        grants.Add(if takeOwnership then data else Array.copy data)
        grantBytes <- grantBytes + int64 data.Length
        append Unit (command (grants.Count - 1))

    let upload (data: byte[]) (command: int -> Command) =
        uploadWithCopy false data command

    // --- handles ---

    let nextId () =
        if lastId = counterMask then invalidOp "Render handle space exhausted"
        lastId <- lastId + 1UL
        prefix ||| lastId

    let isLive id = live.ContainsKey id

    let find kind id : Resource =
        match live.TryGetValue id with
        | true, resource when resource.Kind = kind -> resource
        | _ -> invalidOp "Invalid, foreign or destroyed GPU handle"

    /// Find a handle whose dependencies are also alive.
    let acquire kind id : Resource =
        let resource = find kind id
        if not (Array.forall isLive resource.Refs) then invalidOp "GPU handle depends on a destroyed resource"
        resource

    let need kind id = acquire kind id |> ignore

    let create kind capacity refs cost (command: uint64 -> Command) : uint64 =
        let id = nextId ()
        enqueue cost (command id)
        live.Add(id, { Kind = kind; Capacity = capacity; Refs = refs })
        id

    /// After a fault this is a no-op, so cleanup cannot replace the original error.
    let destroy kind id command =
        checkDisposed ()
        if isNull fault then
            find kind id |> ignore
            enqueue Unit command
            live.Remove id |> ignore

    let result (f: unit -> 'a) : Result<'a, string> =
        healthy ()
        try Ok (f ()) with :? InvalidOperationException as e -> Error e.Message

    let createRenderPipeline (d: RenderPipelineDescriptor) (stencil: StencilState option) : Result<GpuRenderPipeline, string> =
        result (fun () ->
            let stencilCost =
                match stencil, d.DepthStencil with
                | Option.None, _ -> 0L
                | Some _, Some depth when depth.Format = Depth24PlusStencil8 -> StencilStateBytes
                | _ -> invalidOp "Stencil pipeline requires a Depth24PlusStencil8 depth-stencil state"
            let mutable cost =
                2L * Unit + stencilCost
                + textCost d.Label + textCost d.VertexEntryPoint + textCost d.FragmentEntryPoint
                + arrayCost d.BindGroupLayouts + arrayCost d.Targets + arrayCost d.VertexBuffers
            for layout in d.VertexBuffers do cost <- cost + arrayCost layout.Attributes
            checkCost cost
            for layout in d.BindGroupLayouts do need Kind.BindGroupLayout layout.Id
            need Kind.ShaderModule d.VertexShader.Id
            match d.FragmentShader with
            | Some shader -> need Kind.ShaderModule shader.Id
            | Option.None -> ()
            let vertexBuffers =
                d.VertexBuffers |> Array.map (fun (layout: VertexBufferLayout) ->
                    ({ layout with Attributes = Array.copy layout.Attributes }: VertexBufferLayout))
            let snapshot : RenderPipelineDescriptor =
                { BindGroupLayouts = Array.copy d.BindGroupLayouts
                  VertexShader = d.VertexShader
                  VertexEntryPoint = text d.VertexEntryPoint
                  VertexBuffers = vertexBuffers
                  FragmentShader = d.FragmentShader
                  FragmentEntryPoint = text d.FragmentEntryPoint
                  Targets = Array.copy d.Targets
                  Primitive = d.Primitive
                  DepthStencil = d.DepthStencil
                  Label = text d.Label }
            let id =
                create Kind.RenderPipeline 0UL [||] cost (fun id ->
                    let handle : GpuRenderPipeline = { Id = id }
                    match stencil with
                    | Some state -> Command.CreateStencilRenderPipeline(handle, snapshot, state)
                    | Option.None -> Command.CreateRenderPipeline(handle, snapshot))
            ({ Id = id }: GpuRenderPipeline))

    // --- recording ---

    let encoder () : IGpuCommandEncoder =
        healthy ()
        let recording = Recording()
        let record cost command =
            if recording.Commands.Count >= MaxCommands || recording.Cost + cost > byteBudget then
                invalidOp "Command buffer exceeds the render batch limit"
            recording.Commands.Add command
            recording.Cost <- recording.Cost + cost
        let touch kind id : Resource =
            let resource = acquire kind id
            recording.Refs.Add id |> ignore
            for r in resource.Refs do recording.Refs.Add r |> ignore
            resource
        let track kind id = touch kind id |> ignore
        let buffer (b: GpuBuffer) offset size = checkRange (touch Kind.Buffer b.Id).Capacity offset size

        let outside () =
            healthy ()
            if recording.Finished || recording.InPass then invalidOp "Encoder is finished or has an active pass"
        let beginPass cost command =
            record cost command
            recording.Pass <- recording.Pass + 1
            recording.InPass <- true
            recording.Pass
        let inside pass =
            healthy ()
            if not recording.InPass || recording.Pass <> pass then invalidOp "Pass has ended"
        let endPass pass command =
            inside pass
            record Unit command
            recording.InPass <- false
        let setBindGroup pass index (group: GpuBindGroup) =
            inside pass
            track Kind.BindGroup group.Id
            record Unit (Command.SetBindGroup(index, group))

        let renderPass pass : IGpuRenderPass =
            ClientRenderPass(
                (fun p ->
                    inside pass
                    track Kind.RenderPipeline p.Id
                    record Unit (Command.SetRenderPipeline p)),
                (fun index group -> setBindGroup pass index group),
                (fun slot b offset ->
                    inside pass
                    buffer b offset 0UL
                    record Unit (Command.SetVertexBuffer(slot, b, offset))),
                (fun b format offset ->
                    inside pass
                    buffer b offset 0UL
                    record Unit (Command.SetIndexBuffer(b, format, offset))),
                (fun x y w h near far ->
                    inside pass
                    record Unit (Command.SetViewport(x, y, w, h, near, far))),
                (fun x y w h ->
                    inside pass
                    record Unit (Command.SetScissorRect(x, y, w, h))),
                (fun color ->
                    inside pass
                    record Unit (Command.SetBlendConstant color)),
                (fun value ->
                    inside pass
                    record Unit (Command.SetStencilReference value)),
                (fun vertices instances firstVertex firstInstance ->
                    inside pass
                    record Unit (Command.Draw(vertices, instances, firstVertex, firstInstance))),
                (fun indices instances firstIndex baseVertex firstInstance ->
                    inside pass
                    record Unit (Command.DrawIndexed(indices, instances, firstIndex, baseVertex, firstInstance))),
                (fun () -> endPass pass Command.EndRenderPass),
                (fun front back ->
                    inside pass
                    record Unit (Command.SetStencilReferences(front, back)))) :> IGpuRenderPass

        let computePass pass : IGpuComputePass =
            ClientComputePass(
                (fun p ->
                    inside pass
                    track Kind.ComputePipeline p.Id
                    record Unit (Command.SetComputePipeline p)),
                (fun index group -> setBindGroup pass index group),
                (fun x y z ->
                    inside pass
                    record Unit (Command.DispatchWorkgroups(x, y, z))),
                (fun () -> endPass pass Command.EndComputePass)) :> IGpuComputePass

        record Unit Command.BeginEncoder
        ClientCommandEncoder(
            (fun d ->
                outside ()
                let cost = Unit + textCost d.Label + arrayCost d.ColorAttachments
                checkCost cost
                for a in d.ColorAttachments do track Kind.TextureView a.View.Id
                match d.DepthStencilAttachment with
                | Some a -> track Kind.TextureView a.View.Id
                | Option.None -> ()
                let snapshot : RenderPassDescriptor =
                    { ColorAttachments = Array.copy d.ColorAttachments
                      DepthStencilAttachment = d.DepthStencilAttachment
                      Label = text d.Label }
                renderPass (beginPass cost (Command.BeginRenderPass snapshot))),
            (fun label ->
                outside ()
                computePass (beginPass (Unit + textCost label) (Command.BeginComputePass(text label)))),
            (fun t ->
                outside ()
                track Kind.Texture t.Id
                record Unit (Command.PrepareSampledTexture t)),
            (fun src srcOffset dst dstOffset size ->
                outside ()
                buffer src srcOffset size
                buffer dst dstOffset size
                if src.Id = dst.Id && srcOffset < dstOffset + size && dstOffset < srcOffset + size then
                    invalidOp "Overlapping buffer copy"
                record Unit (Command.CopyBufferToBuffer(src, srcOffset, dst, dstOffset, size))),
            (fun src offset bytesPerRow dst x y w h ->
                outside ()
                buffer src offset 0UL
                track Kind.Texture dst.Id
                record Unit (Command.CopyBufferToTexture(src, offset, bytesPerRow, dst, x, y, w, h))),
            (fun src x y w h dst offset bytesPerRow ->
                outside ()
                track Kind.Texture src.Id
                buffer dst offset 0UL
                record Unit (Command.CopyTextureToBuffer(src, x, y, w, h, dst, offset, bytesPerRow))),
            (fun src dst w h ->
                outside ()
                track Kind.Texture src.Id
                track Kind.Texture dst.Id
                record Unit (Command.CopyTextureToTexture(src, dst, w, h))),
            (fun () ->
                outside ()
                // Local handle only: Submit rewrites this command with its wire ID.
                let handle : GpuCommandBuffer = { Id = nextId () }
                record Unit (Command.Finish handle)
                recording.Finished <- true
                recordings.Add(handle.Id, recording)
                handle)) :> IGpuCommandEncoder

    interface IOwnedGpuWriter with
        member _.WriteBufferOwned(b, offset, data) =
            healthy ()
            checkRange (acquire Kind.Buffer b.Id).Capacity offset (uint64 data.Length)
            if data.Length > 0 then uploadWithCopy true data (fun grant -> Command.WriteBuffer(b, offset, grant))
        member _.WriteTextureOwned(t, data, bytesPerRow, w, h) =
            healthy ()
            need Kind.Texture t.Id
            if w > 0u && h > 0u then
                if data.Length = 0 then invalidOp "Texture upload is empty"
                uploadWithCopy true data (fun grant -> Command.WriteTexture(t, grant, bytesPerRow, w, h))

    interface IGpuDevice with
        member _.DeviceName = "Rbt Render client"

        member _.CreateBuffer d =
            healthy ()
            if d.Size = 0UL then invalidOp "Buffer size must be positive"
            let snapshot : BufferDescriptor = { d with Label = text d.Label }
            let id =
                create Kind.Buffer d.Size [||] (Unit + textCost d.Label) (fun id ->
                    Command.CreateBuffer(({ Id = id }: GpuBuffer), snapshot))
            ({ Id = id }: GpuBuffer)
        member _.DestroyBuffer b = destroy Kind.Buffer b.Id (Command.DestroyBuffer b)
        member _.WriteBuffer(b, offset, data) =
            healthy ()
            checkRange (acquire Kind.Buffer b.Id).Capacity offset (uint64 data.Length)
            if data.Length > 0 then upload data (fun grant -> Command.WriteBuffer(b, offset, grant))
        member _.ReadBuffer(b, offset, data) =
            healthy ()
            checkRange (acquire Kind.Buffer b.Id).Capacity offset (uint64 data.Length)
            if data.Length > MaxGrantBytes then invalidOp "Read exceeds the render grant size limit"
            if data.Length > 0 then
                enqueue Unit (Command.ReadBuffer(b, offset, data.Length))
                flush 0UL data.Length
                drainAll ()
                let bytes = readResult
                readResult <- null
                Array.blit bytes 0 data 0 data.Length
#if !RBT
        member _.ReadBufferSpan(b, offset, data) =
            healthy ()
            checkRange (acquire Kind.Buffer b.Id).Capacity offset (uint64 data.Length)
            if data.Length > MaxGrantBytes then invalidOp "Read exceeds the render grant size limit"
            if data.Length > 0 then
                enqueue Unit (Command.ReadBuffer(b, offset, data.Length))
                flush 0UL data.Length
                drainAll ()
                let bytes = readResult
                readResult <- null
                System.ReadOnlySpan<byte>(bytes, 0, data.Length).CopyTo(data)
#endif

        member _.CreateTexture d =
            let snapshot : TextureDescriptor = { d with Label = text d.Label }
            let id =
                create Kind.Texture 0UL [||] (Unit + textCost d.Label) (fun id ->
                    Command.CreateTexture(({ Id = id }: GpuTexture), snapshot))
            ({ Id = id }: GpuTexture)
        member _.DestroyTexture t = destroy Kind.Texture t.Id (Command.DestroyTexture t)
        member _.WriteTexture(t, data, bytesPerRow, w, h) =
            healthy ()
            need Kind.Texture t.Id
            if w > 0u && h > 0u then
                if data.Length = 0 then invalidOp "Texture upload is empty"
                upload data (fun grant -> Command.WriteTexture(t, grant, bytesPerRow, w, h))
        member _.CreateTextureView(t, d) =
            healthy ()
            need Kind.Texture t.Id
            let id =
                create Kind.TextureView 0UL [| t.Id |] Unit (fun id ->
                    Command.CreateTextureView(({ Id = id }: GpuTextureView), t, d))
            ({ Id = id }: GpuTextureView)
        member _.DestroyTextureView v = destroy Kind.TextureView v.Id (Command.DestroyTextureView v)

        member _.CreateSampler d =
            let id =
                create Kind.Sampler 0UL [||] Unit (fun id ->
                    Command.CreateSampler(({ Id = id }: GpuSampler), d))
            ({ Id = id }: GpuSampler)
        member _.DestroySampler s = destroy Kind.Sampler s.Id (Command.DestroySampler s)

        member _.CreateShaderModule d =
            result (fun () ->
                let cost (bytes: byte[]) = Unit + textCost d.Label + int64 bytes.Length
                // Validate and re-encode: the codec accepts only canonical RGIR, and
                // the result is a private copy of the caller's bytes.
                let bytes =
                    try
                        match d.Source with
                        | IrKernel kernel ->
                            // IrBinary.encode already produces canonical RGIR and a fresh array;
                            // validate once without re-encoding a second time.
                            let encoded = Gpu.IrBinary.encode kernel
                            checkCost (cost encoded)
                            match Gpu.IrBinary.decode encoded with
                            | Ok _ -> encoded
                            | Error message -> invalidOp message
                        | IrBytes source ->
                            checkCost (cost source)
                            match Gpu.IrBinary.decode source with
                            | Ok kernel -> Gpu.IrBinary.encode kernel
                            | Error message -> invalidOp message
                    with e -> invalidOp e.Message
                let snapshot : ShaderModuleDescriptor = { Source = IrBytes bytes; Label = text d.Label }
                let id =
                    create Kind.ShaderModule 0UL [||] (cost bytes) (fun id ->
                        Command.CreateShaderModule(({ Id = id }: GpuShaderModule), snapshot))
                ({ Id = id }: GpuShaderModule))
        member _.DestroyShaderModule s = destroy Kind.ShaderModule s.Id (Command.DestroyShaderModule s)

        member _.CreateBindGroupLayout d =
            healthy ()
            let cost = Unit + textCost d.Label + arrayCost d.Entries
            checkCost cost
            let snapshot : BindGroupLayoutDescriptor = { Entries = Array.copy d.Entries; Label = text d.Label }
            let id =
                create Kind.BindGroupLayout 0UL [||] cost (fun id ->
                    Command.CreateBindGroupLayout(({ Id = id }: GpuBindGroupLayout), snapshot))
            ({ Id = id }: GpuBindGroupLayout)
        member _.DestroyBindGroupLayout l = destroy Kind.BindGroupLayout l.Id (Command.DestroyBindGroupLayout l)

        member _.CreateBindGroup d =
            healthy ()
            let cost = Unit + textCost d.Label + arrayCost d.Entries
            checkCost cost
            need Kind.BindGroupLayout d.Layout.Id
            let refs = HashSet<uint64>()
            let refer kind id : Resource =
                let resource = acquire kind id
                refs.Add id |> ignore
                for r in resource.Refs do refs.Add r |> ignore
                resource
            for entry in d.Entries do
                match entry.Resource with
                | BufferBinding(b, offset, size) -> checkRange (refer Kind.Buffer b.Id).Capacity offset size
                | SamplerBinding s -> refer Kind.Sampler s.Id |> ignore
                | TextureViewBinding v -> refer Kind.TextureView v.Id |> ignore
                | CombinedImageSamplerBinding(v, s) ->
                    refer Kind.TextureView v.Id |> ignore
                    refer Kind.Sampler s.Id |> ignore
            let snapshot : BindGroupDescriptor =
                { Layout = d.Layout; Entries = Array.copy d.Entries; Label = text d.Label }
            let id =
                create Kind.BindGroup 0UL (Seq.toArray refs) cost (fun id ->
                    Command.CreateBindGroup(({ Id = id }: GpuBindGroup), snapshot))
            ({ Id = id }: GpuBindGroup)
        member _.DestroyBindGroup g = destroy Kind.BindGroup g.Id (Command.DestroyBindGroup g)

        member _.CreateRenderPipeline d = createRenderPipeline d Option.None
#if RBT
        member _.CreateStencilRenderPipeline(d, state) = createRenderPipeline d (Some state)
        member _.WriteTextureLayer(t, layer, data, offset, bytesPerRow, x, y, w, h) =
            healthy ()
            need Kind.Texture t.Id
            if layer > 5u then invalidOp "Cube texture layer out of range"
            if w = 0u || h = 0u then invalidOp "Texture upload region is empty"
            let row = 4UL * uint64 w
            let pitch = uint64 bytesPerRow
            if pitch < row then invalidOp "Texture upload pitch is smaller than a row"
            checkRange (uint64 data.Length) offset (uint64 (h - 1u) * pitch + row)
            upload data (fun grant ->
                Command.WriteTextureLayer(t, layer, grant, offset, bytesPerRow, x, y, w, h))
#endif
        member _.DestroyRenderPipeline p = destroy Kind.RenderPipeline p.Id (Command.DestroyRenderPipeline p)

        member _.CreateComputePipeline d =
            result (fun () ->
                let cost = Unit + textCost d.Label + textCost d.EntryPoint + arrayCost d.BindGroupLayouts
                checkCost cost
                for layout in d.BindGroupLayouts do need Kind.BindGroupLayout layout.Id
                need Kind.ShaderModule d.Shader.Id
                let snapshot : ComputePipelineDescriptor =
                    { BindGroupLayouts = Array.copy d.BindGroupLayouts
                      Shader = d.Shader
                      EntryPoint = text d.EntryPoint
                      Label = text d.Label }
                let id =
                    create Kind.ComputePipeline 0UL [||] cost (fun id ->
                        Command.CreateComputePipeline(({ Id = id }: GpuComputePipeline), snapshot))
                ({ Id = id }: GpuComputePipeline))
        member _.DestroyComputePipeline p = destroy Kind.ComputePipeline p.Id (Command.DestroyComputePipeline p)

        member _.CreateCommandEncoder() = encoder ()

        member _.Submit buffers =
            healthy ()
            let cost = Unit + arrayCost buffers
            if lastFence = counterMask then invalidOp "Render fence space exhausted"
            // Validate the whole submission before consuming any of it.
            let handles = Array.copy buffers
            let seen = HashSet<uint64>()
            let work =
                handles |> Array.map (fun (handle: GpuCommandBuffer) ->
                    match recordings.TryGetValue handle.Id with
                    | true, recording when seen.Add handle.Id ->
                        if not (Seq.forall isLive recording.Refs) then
                            invalidOp "Command buffer uses a destroyed resource"
                        recording
                    | _ -> invalidOp "Invalid, foreign, repeated or already submitted command buffer")
            if counterMask - lastId < uint64 handles.Length then invalidOp "Render handle space exhausted"
            for handle in handles do recordings.Remove handle.Id |> ignore
            // A large submission may span batches, but only between command buffers.
            for i in 0 .. work.Length - 1 do
                let recording = work[i]
                // Creation IDs must increase in wire order, which is only known now, so
                // the local handle in the trailing Finish is replaced by a fresh ID.
                let wire : GpuCommandBuffer = { Id = nextId () }
                handles[i] <- wire
                recording.Commands[recording.Commands.Count - 1] <- Command.Finish wire
                reserve recording.Commands.Count recording.Cost
                pending.AddRange recording.Commands
                pendingCost <- pendingCost + recording.Cost
            enqueue cost (Command.Submit handles)
            lastFence <- lastFence + 1UL
            flush lastFence NoRead
            ({ Id = prefix ||| fenceBit ||| lastFence }: GpuFence)

        member _.WaitFence(fence, timeout) =
            healthy ()
            // Any foreign prefix or non-fence handle leaves high bits set here.
            let ordinal = fence.Id ^^^ (prefix ||| fenceBit)
            if ordinal = 0UL || ordinal > lastFence then invalidOp "Invalid or foreign fence"
            drain timeout (fun () -> completedFence >= ordinal)

        member _.WaitIdle() =
            enqueue Unit Command.WaitIdle
            flush 0UL NoRead
            drainAll ()

        member _.Dispose() =
            if not disposed then
                try
                    if isNull fault then
                        enqueue Unit Command.WaitIdle
                        flush 0UL NoRead
                        drainAll ()
                finally
                    disposed <- true
                    clearPending ()
                    live.Clear()
                    recordings.Clear()
                    inFlight.Clear()

    // The provider alone knows whether its device supports stencil. It fails the
    // batch if not, which is terminal here like any other provider failure.
    interface IStencilDevice with
        member _.CreateStencilRenderPipeline(d, state) = createRenderPipeline d (Some state)

    // The provider validates dimension, format and destination bounds; a failure there
    // is terminal. Both supported cube formats are four bytes per texel, so the source
    // layout is checked here. Offset and pitch need no alignment.
    interface ITextureLayerWriter with
        member _.WriteTextureLayer(t, layer, data, offset, bytesPerRow, x, y, w, h) =
            healthy ()
            need Kind.Texture t.Id
            if layer > 5u then invalidOp "Cube texture layer out of range"
            if w = 0u || h = 0u then invalidOp "Texture upload region is empty"
            let row = 4UL * uint64 w
            let pitch = uint64 bytesPerRow
            if pitch < row then invalidOp "Texture upload pitch is smaller than a row"
            // Cannot overflow: row <= pitch, so the size is at most h * pitch.
            checkRange (uint64 data.Length) offset (uint64 (h - 1u) * pitch + row)
            upload data (fun grant ->
                Command.WriteTextureLayer(t, layer, grant, offset, bytesPerRow, x, y, w, h))

/// Create a recording device over transport. The caller keeps ownership of the transport.
let create (transport: ITransport) : IGpuDevice =
#if RBT
    if isNull (box transport) then invalidArg "transport" "null transport"
#else
    if isNull (box transport) then nullArg "transport"
#endif
    new Client(transport) :> IGpuDevice
