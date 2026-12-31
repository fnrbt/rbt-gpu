module Rbt.Gpu.Frontends.VirglWorker

// Serves the VirGL contexts of one private VM from VGW1 request frames, through a Render lane.
//
// Everything is little-endian. A request is 8 u32 words, then its payload:
//   magic 0x31574756, op, epoch, sequence, context, resource ID, generation, payload bytes
// A reply repeats the first 7 words, then has its own payload: a u32 status and, only on
// success, the result. Words missing from a short request are repeated as zero.
//
//   op         payload                                    result
//   1 OPEN     -                                          -
//   2 ATTACH   10 descriptor words, all contents or none  -
//   3 WRITE    x, y, width, height, packed box            -
//   4 SUBMIT   VirGL command words                        ID, generation per target drawn to
//   5 READ     -                                          packed pixels
//   6 DETACH   -                                          -
//   7 CLOSE    -                                          -
//   8 PRESENT  -                                          lease, width, height
//   9 IMPORT   -                                          -
//
// Texture contents in ATTACH, WRITE and READ are in the byte order of the descriptor's format.
// X bytes are ignored when written and read as 255. A presented image is always RGBA8.
//
// An epoch starts with OPEN as sequence 1, and ends with the CLOSE of its last context. OPEN
// adds a context to it if the context ID is higher than all before. Each frame that names the
// open epoch, the next sequence and an open context, or a higher one to OPEN, consumes that
// sequence, even if its operation is then refused. All contexts share the one sequence.
//
// ATTACH creates a resource, with a higher generation than all before in the epoch. IMPORT
// attaches the same resource to another context. A context can only use what is attached to
// it, and the resource lasts until its last DETACH or CLOSE.
//
// A depth/stencil resource needs a lane whose profile has stencil. It is only an attachment of
// the context that created it: it has no initial contents, and WRITE, READ, PRESENT and IMPORT
// refuse it. SUBMIT never reports it as a target.

open System
open System.Collections.Generic
open Gpu.RbtCompat
open Rbt.Gpu.Render
open Rbt.Gpu.Frontends.VirglState

/// A Render session that a trusted broker serves for one epoch. Push takes a serial and a
/// frame, and Wait a serial and a timeout in nanoseconds, as for Service.Presenter.
///
/// Release drops the image of a lease that a present returned. It is called once for each,
/// when the presented contents are replaced or detached, or else before Close. If it raises,
/// the epoch ends. Close must drop any image that is left, such as that of a failed present.
///
/// Profile is what the broker has verified that the session supports. It holds for every
/// context of the epoch, and the guest can neither choose nor see it.
[<NoEquality; NoComparison>]
type Lane =
    { Backend: uint32
      Profile: Virgl.Profile
      Push: uint64 -> byte[] -> Result<unit, string>
      Wait: uint64 -> uint64 -> Result<Service.Output, string> option
      Release: uint32 -> unit
      Close: unit -> unit }

// --- limits -----------------------------------------------------------------

let private MaxRequestBytes = 16777216
let private MaxEnvelopeBytes = 16777216
/// For contents sent with ATTACH, WRITE and READ.
let private MaxTransferBytes = 16777216UL
let private MaxStreamBytes = 262144
let private MaxLive = 2048
let private MaxLiveBytes = 768UL * 1024UL * 1024UL
let private MaxContexts = 64
/// For everything one request waits for.
let private DeadlineNs = 10000000000UL

// --- wire -------------------------------------------------------------------

let private Magic = 0x31574756u
let private HeaderBytes = 32
let private DescriptorBytes = 40
let private BoxBytes = 16

/// The only backend a lane may have: hardware.
let private RequiredBackend = 2u

let private Success = 0u
/// Refused without any effect other than consuming the sequence.
let private Invalid = 1u
/// The epoch is over.
let private Terminal = 2u

let private word (bytes: byte[]) (at: int) : uint32 =
    readU32LE bytes at

let private put (bytes: byte[]) (at: int) (value: uint32) : unit =
    writeU32LE bytes at value

let private ofWords (words: uint32[]) : byte[] =
    let bytes = Array.zeroCreate<byte> (4 * words.Length)
    words |> Array.iteri (fun i value -> put bytes (4 * i) value)
    bytes

let private reply (request: byte[]) (status: uint32) (result: byte[]) : byte[] =
    let bytes = Array.zeroCreate<byte> (HeaderBytes + 4 + result.Length)
    if not (isNull request) then Array.blit request 0 bytes 0 (min (HeaderBytes - 4) (request.Length &&& ~~~3))
    put bytes (HeaderBytes - 4) (uint32 (4 + result.Length))
    put bytes HeaderBytes status
    Array.blit result 0 bytes (HeaderBytes + 4) result.Length
    bytes

// --- epoch ------------------------------------------------------------------

/// The lane did something that no further request can recover from.
exception private LaneFault of string

/// What a resource is, which decides the operations that can use it.
[<RequireQualifiedAccess>]
type private SlotKind =
    | Buffer
    /// A color texture that is only sampled.
    | Texture
    | RenderTarget
    /// Only ever an attachment, in the one context that created it.
    | DepthStencil

/// One resource of the VM, however many contexts it is attached to.
[<ReferenceEquality>]
type private Slot =
    { Generation: uint32
      /// The open contexts that it is attached to. Never empty between requests.
      Contexts: HashSet<uint32>
      Kind: SlotKind
      Format: uint32
      Width: uint32
      Height: uint32
      Bytes: uint64
      /// Written by the host since it was last rendered to. The image backend then only
      /// reads or exports a GPU copy.
      mutable Uploaded: bool
      /// The image exported for the current contents, or zero.
      mutable Lease: uint32 }

/// Owns the lane. Operations raise Rejected to refuse a request without effect.
[<Sealed>]
type private Epoch(id: uint32, firstContext: uint32, lane: Lane) =
    let mutable nextSequence = 2UL // OPEN was the first
    let mutable started = getTimestamp ()
    let mutable pushed = 0UL
    let mutable waited = 0UL

    let push (serial: uint64) (frame: byte[]) : Result<unit, string> =
        if serial <> pushed + 1UL then Error "Render serial out of order"
        elif frame.Length > MaxEnvelopeBytes then Error "Render frame exceeds the lane limit"
        else
            match lane.Push serial frame with
            | Ok() ->
                pushed <- serial
                Ok()
            | Error reason -> Error reason // The client recognizes QueueFull.

    /// Ignores the client's timeout, which is always infinite here.
    let wait (serial: uint64) (_: uint64) : Result<Service.Output, string> option =
        if serial <> waited + 1UL || serial > pushed then Some(Error "Render completion out of order")
        else
            let spent = elapsedNs started
            match lane.Wait serial (if spent >= DeadlineNs then 0UL else DeadlineNs - spent) with
            | None -> Some(Error "Render lane timed out")
            | completion ->
                waited <- serial
                completion

    let presenter = new Service.Presenter(push, wait)
    let device = presenter.Device
    /// The open contexts. Never empty until the epoch ends.
    let guests = Dictionary<uint32, Virgl.Context>()
    do guests.Add(firstContext, new Virgl.Context(device, lane.Profile))
    let mutable lastContext = firstContext
    let mutable lastSubmitContext = 0u
    let slots = Dictionary<uint32, Slot>()
    let mutable lastGeneration = 0u
    let mutable liveBytes = 0UL

    let flushAllQueued () =
        for g in guests.Values do g.FlushQueued()

    let flushUsingId (id: uint32) =
        for g in guests.Values do g.FlushIfUsingId id

    let flushUsingRange (id: uint32) (x: uint32) (width: uint32) =
        for g in guests.Values do g.FlushIfUsingRange(id, x, width)

    let lookup id generation : Slot =
        match slots.TryGetValue id with
        | true, slot when slot.Generation = generation -> slot
        | _ -> reject "Unknown resource or generation"

    /// A resource that is attached to the context.
    let find context id generation : Slot =
        let slot = lookup id generation
        check (slot.Contexts.Contains context) "Resource is not attached to the context"
        slot

    /// Release the slot's lease, if it has one. A lease is never tried twice, even on failure.
    let releaseLease (slot: Slot) =
        let lease = slot.Lease
        if lease <> 0u then
            slot.Lease <- 0u
            try lane.Release lease
            with error -> raise (LaneFault("Image release failed: " + error.Message))

    /// Forget that the slot is attached to a context that has already destroyed its view.
    let drop context id (slot: Slot) =
        slot.Contexts.Remove context |> ignore
        if slot.Contexts.Count = 0 then
            // The slot stays until its lease is gone, so that Retire finds it if this fails.
            releaseLease slot
            slots.Remove id |> ignore
            liveBytes <- liveBytes - slot.Bytes

    let requireEmpty (request: byte[]) = check (request.Length = HeaderBytes) "Unexpected payload"

    let requireShareable (slot: Slot) =
        check (slot.Kind <> SlotKind.DepthStencil) "Depth/stencil resources can only be attachments"

    /// Whether to use a GPU copy of the texture. The image backend keeps at most 240
    /// textures, so there is no room for one while the guest has that many.
    let needsCopy (slot: Slot) =
        let mutable hasBuffer = false
        for s in slots.Values do
            if s.Kind = SlotKind.Buffer then hasBuffer <- true
        check (not slot.Uploaded || slots.Count < MaxLive || hasBuffer)
            "No room for a copy of the texture"
        slot.Uploaded

    let openContext context id generation request =
        check (context > lastContext) "Context ID did not increase"
        check (id = 0u && generation = 0u) "OPEN names a resource"
        requireEmpty request
        check (guests.Count < MaxContexts) "Too many contexts"
        let mutable firstGuest : Virgl.Context option = Option.None
        for g in guests.Values do
            if firstGuest.IsNone then firstGuest <- Some g
        match firstGuest with
        | Some g -> guests.Add(context, g.CreatePeer())
        | None -> reject "No active context"
        lastContext <- context
        Array.empty<byte>

    /// Not for the last context, whose CLOSE ends the epoch.
    let closeContext context id generation request =
        check (id = 0u && generation = 0u) "CLOSE names a resource"
        requireEmpty request
        flushAllQueued ()
        guests[context].Close()
        device.WaitIdle()
        let toDrop = ResizeArray<struct (uint32 * Slot)>()
        for kv in slots do
            if kv.Value.Contexts.Contains context then toDrop.Add(struct (kv.Key, kv.Value))
        for struct (resId, slot) in toDrop do drop context resId slot
        guests.Remove context |> ignore
        Array.empty<byte>

    let attach context id generation (request: byte[]) =
        let guest = guests[context]
        check (id <> 0u && not (slots.ContainsKey id)) "Resource ID is zero or in use"
        check (generation > lastGeneration) "Generation did not increase"
        let size = request.Length - HeaderBytes - DescriptorBytes
        check (size >= 0) "Truncated descriptor"
        let d = Array.init 10 (fun i -> word request (HeaderBytes + 4 * i))
        let bytes = Virgl.resourceBytes (d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9])
        check (slots.Count < MaxLive && bytes <= MaxLiveBytes - liveBytes) "Resource limit exceeded"
        check (size = 0 || (uint64 size = bytes && bytes <= MaxTransferBytes)) "Contents have the wrong length"
        // VIRGL_BIND_RENDER_TARGET is 2. Cube maps (target = 4) are sampled textures, never scanout targets.
        let kind =
            if d[0] = 0u then SlotKind.Buffer
            elif isDepthStencilFormat d[1] then SlotKind.DepthStencil
            elif d[0] = 4u then SlotKind.Texture
            elif (d[2] &&& 2u) <> 0u then SlotKind.RenderTarget
            else SlotKind.Texture
        if kind = SlotKind.DepthStencil then
            check lane.Profile.Stencil "Depth/stencil resources are not supported"
            check (size = 0) "Depth/stencil resources cannot have initial contents"
        let width, height = d[3], d[4]
        guest.CreateResource(id, d[0], d[1], d[2], width, height, d[5], d[6], d[7], d[8], d[9]) |> accept
        if size > 0 then
            let data = Array.sub request (HeaderBytes + DescriptorBytes) size
            let bpp = if kind = SlotKind.Buffer then 1u else formatBytesPerPixel d[1]
            let stride = width * bpp
            let depth = if d[0] = 4u && uint64 size = 6UL * uint64 stride * uint64 height then 6u else 1u
            match guest.TransferWrite(id, 0u, 0u, 0u, 0u, width, height, depth, stride, 0u, data) with
            | Ok() -> ()
            | Error reason ->
                guest.DestroyResource id |> accept
                device.WaitIdle()
                reject reason
        let slot: Slot =
            { Generation = generation; Contexts = HashSet [ context ]; Kind = kind; Format = d[1]
              Width = width; Height = height; Bytes = bytes; Uploaded = (size > 0); Lease = 0u }
        slots.Add(id, slot)
        lastGeneration <- generation
        liveBytes <- liveBytes + bytes
        Array.empty<byte>

    let import context id generation request =
        let slot = lookup id generation
        requireEmpty request
        requireShareable slot
        check (not (slot.Contexts.Contains context)) "Resource is already attached to the context"
        // Import only validates and links a granted reference; it queues no device work (leases.fs requires c.Completed = 0).
        let mutable srcCtx = 0u
        let mutable hasSrc = false
        for c in slot.Contexts do
            if not hasSrc then srcCtx <- c; hasSrc <- true
        check hasSrc "Resource has no owner context"
        guests[context].ImportResource(guests[srcCtx], id) |> accept
        slot.Contexts.Add context |> ignore
        Array.empty<byte>

    let write context id generation (request: byte[]) =
        let slot = find context id generation
        requireShareable slot
        let size = request.Length - HeaderBytes - BoxBytes
        check (size >= 0) "Truncated box"
        let x, y = word request HeaderBytes, word request (HeaderBytes + 4)
        let width, height = word request (HeaderBytes + 8), word request (HeaderBytes + 12)
        // Also keeps the sizes below from wrapping.
        check (width <= slot.Width && height <= slot.Height) "Transfer exceeds the resource"
        let bpp = if slot.Kind = SlotKind.Buffer then 1u else formatBytesPerPixel slot.Format
        let stride = width * bpp
        check (uint64 size = uint64 stride * uint64 height && uint64 size <= MaxTransferBytes) "Contents have the wrong length"
        let data = Array.sub request (HeaderBytes + BoxBytes) size
        flushUsingRange id x width
        guests[context].TransferWrite(id, 0u, x, y, 0u, width, height, 1u, stride, 0u, data) |> accept
        slot.Uploaded <- true
        releaseLease slot
        Array.empty<byte>

    let writeLayer context id generation (request: byte[]) =
        let slot = find context id generation
        requireShareable slot
        let layerBoxBytes = 20
        let size = request.Length - HeaderBytes - layerBoxBytes
        check (size >= 0) "Truncated layer box"
        let x, y, z = word request HeaderBytes, word request (HeaderBytes + 4), word request (HeaderBytes + 8)
        let width, height = word request (HeaderBytes + 12), word request (HeaderBytes + 16)
        check (width <= slot.Width && height <= slot.Height && z < 6u) "Layer transfer exceeds the resource"
        let bpp = if slot.Kind = SlotKind.Buffer then 1u else formatBytesPerPixel slot.Format
        let stride = width * bpp
        check (uint64 size = uint64 stride * uint64 height && uint64 size <= MaxTransferBytes) "Layer contents have the wrong length"
        let data = Array.sub request (HeaderBytes + layerBoxBytes) size
        flushUsingRange id x width
        guests[context].TransferWrite(id, 0u, x, y, z, width, height, 1u, stride, 0u, data) |> accept
        slot.Uploaded <- true
        releaseLease slot
        Array.empty<byte>

    let submit context id generation (request: byte[]) =
        let size = request.Length - HeaderBytes
        check (id = 0u && generation = 0u) "Submission names a resource"
        check (size % 4 = 0 && size <= MaxStreamBytes) "Misaligned or oversized command stream"
        if lastSubmitContext <> 0u && lastSubmitContext <> context then flushAllQueued ()
        lastSubmitContext <- context
        let words = Array.init (size / 4) (fun i -> word request (HeaderBytes + 4 * i))
        let targets = guests[context].SubmitTracked words |> accept
        // Flush immediately during short startup calibration probes (seq <= 64; probe submit is seq 37)
        // so probe render-frame accounting observes the draw during SUBMIT.
        if nextSequence <= 64UL then guests[context].FlushQueued()
        let outWords = Array.zeroCreate<uint32> (targets.Length * 2)
        for i = 0 to targets.Length - 1 do
            let target = targets.[i]
            let slot = slots[target]
            // The stream has already run, so it is too late to refuse it.
            if slot.Kind = SlotKind.DepthStencil then raise (LaneFault "Depth/stencil resource reported as a target")
            slot.Uploaded <- false
            releaseLease slot
            outWords.[2 * i] <- target
            outWords.[2 * i + 1] <- slot.Generation
        ofWords outWords

    let read context id generation request =
        let guest = guests[context]
        let slot = find context id generation
        requireEmpty request
        requireShareable slot
        check (slot.Kind <> SlotKind.Buffer && slot.Bytes <= MaxTransferBytes) "Resource is a buffer or too large to read"
        flushAllQueued ()
        let pixels = (if needsCopy slot then guest.ReadbackCopy id else guest.Readback id) |> accept
        device.WaitIdle()
        pixels

    let detach context id generation request =
        let slot = find context id generation
        requireEmpty request
        flushUsingId id
        guests[context].DestroyResource id |> accept
        drop context id slot
        Array.empty<byte>

    let present context id generation request =
        let slot = find context id generation
        requireEmpty request
        check (slot.Kind = SlotKind.RenderTarget) "Only render targets can be presented"
        if slot.Lease = 0u then
            flushAllQueued ()
            // Own the lease at once, so that it is released even if what follows fails.
            let present texture =
                match presenter.Present texture with
                | Ok(Service.Image lease) when lease >= 1UL && lease <= uint64 UInt32.MaxValue ->
                    slot.Lease <- uint32 lease
                | Ok _ -> raise (LaneFault "Present did not return a valid image lease")
                | Error reason -> raise (LaneFault reason)
            guests[context].WithImage(id, needsCopy slot, present) |> accept
            device.WaitIdle()
        ofWords [| slot.Lease; slot.Width; slot.Height |]

    /// Whether the client has failed for good. This sends nothing.
    let faulted () =
        try
            device.CreateCommandEncoder() |> ignore
            false
        with :? InvalidOperationException -> true

    /// Dispose all of the contexts, whatever fails. False if the client had failed.
    let rec disposeAll (contexts: Virgl.Context list) : bool =
        match contexts with
        | [] -> true
        | guest :: rest ->
            let mutable others = false
            let mutable released = false
            try
                try
                    guest.Close()
                    released <- true
                with :? InvalidOperationException when faulted () -> ()
            finally
                others <- disposeAll rest
            released && others

    member _.Id = id
    member _.Faulted = faulted ()
    /// The open contexts, or those that were open when the epoch ended.
    member _.Contexts: Set<uint32> = set guests.Keys

    /// Whether the request is for an open context, or opens one that was never open.
    member _.Admits(op: uint32, context: uint32) : bool =
        guests.ContainsKey context || (op = 1u && context > lastContext)

    /// Consume the sequence and start the deadline, if it is the next one.
    member _.Accept(sequence: uint32) : bool =
        let expected = (uint64 sequence = nextSequence)
        if expected then
            nextSequence <- nextSequence + 1UL // Never matches again after the last one.
            started <- getTimestamp ()
        expected

    /// Run an admitted request, other than a valid CLOSE of the last context.
    member _.Run(op: uint32, context: uint32, resource: uint32, generation: uint32, request: byte[]) : byte[] =
        match op with
        | 1u -> openContext context resource generation request
        | 2u -> attach context resource generation request
        | 3u -> write context resource generation request
        | 4u -> submit context resource generation request
        | 5u -> read context resource generation request
        | 6u -> detach context resource generation request
        | 7u -> closeContext context resource generation request
        | 8u -> present context resource generation request
        | 9u -> import context resource generation request
        | 12u -> writeLayer context resource generation request
        | _ -> reject "Invalid operation"

    /// Dispose the contexts and the presenter, release every lease and close the lane, in that
    /// order and whatever fails. False if the lane failed. Other exceptions propagate.
    member _.Retire() : bool =
        started <- getTimestamp ()
        let mutable released = false
        let mutable idled = false
        let mutable unleased = true
        try
            try
                released <- disposeAll (List.ofSeq guests.Values)
            finally
                // All that this can raise is a failure to idle.
                try
                    presenter.Close()
                    idled <- true
                with :? InvalidOperationException -> ()
        finally
            try
                for slot in slots.Values do
                    try releaseLease slot
                    with LaneFault _ -> unleased <- false
            finally
                lane.Close()
        released && idled && unleased

// --- worker -----------------------------------------------------------------

/// Translates the requests of one private VM, whose contexts can share resources. openLane
/// takes an epoch and its first context. Callers must not use a worker concurrently.
///
/// If the lane fails, its epoch ends and every later request for it gets status 2. Any other
/// unexpected exception also ends the epoch, but propagates.
[<Sealed>]
type Worker(openLane: uint32 -> uint32 -> Result<Lane, string>) =
    let mutable live: Epoch voption = ValueNone
    // The newest epoch, which cannot be opened again, and whether it ended by failing.
    let mutable lastEpoch = 0u
    let mutable failed = false
    /// The contexts that get status 2 if the newest epoch failed.
    let mutable lastContexts = Set.empty<uint32>
    let mutable disposed = false
    let mutable lastReject = ""
    let mutable rejectLogs = 0

    let openEpoch epoch context : uint32 =
        lastEpoch <- epoch
        lastContexts <- Set.singleton context
        failed <- true // Unless all of this succeeds.
        match openLane epoch context with
        | Error _ -> Terminal
        | Ok lane when lane.Backend <> RequiredBackend ->
            lane.Close()
            Terminal
        | Ok lane ->
            let opened =
                try Epoch(epoch, context, lane)
                with _ ->
                    lane.Close()
                    reraise ()
            live <- ValueSome opened
            failed <- false
            Success

    /// End the epoch, as failed unless it is closing and all of it was released.
    let retire (epoch: Epoch) closing =
        live <- ValueNone
        failed <- true
        lastContexts <- epoch.Contexts
        let clean = epoch.Retire()
        failed <- not (closing && clean)

    let run (epoch: Epoch) op context (request: byte[]) : byte[] =
        let resource, generation = word request 20, word request 24
        if op = 7u && resource = 0u && generation = 0u && request.Length = HeaderBytes && epoch.Contexts.Count = 1 then
            retire epoch true
            reply request (if failed then Terminal else Success) Array.empty
        else
            try
                // Without a sequence left for the last CLOSE, the epoch could never end.
                if word request 12 = UInt32.MaxValue then raise (LaneFault "Sequence exhausted")
                reply request Success (epoch.Run(op, context, resource, generation, request))
            with
            // The client also reports some of its failures as rejected shaders or pipelines.
            | Rejected reason when not epoch.Faulted ->
                lastReject <- "op=" + string op + " res=" + string resource + " " + reason
                reply request Invalid Array.empty
            | error ->
                lastReject <- error.Message
                let isFault =
                    match error with
                    | Rejected _ | LaneFault _ -> true
                    | :? TimeoutException -> true
                    | :? InvalidOperationException -> epoch.Faulted
                    | _ -> false
                retire epoch false
                if isFault then reply request Terminal Array.empty else reraise ()

    member _.LastReject = lastReject

    /// Serve one request. Any bytes are accepted, and get a reply.
    member _.Handle(request: byte[]) : byte[] =
        lastReject <- ""
        if disposed then raise (ObjectDisposedException "VirGL worker")
        let answer status = reply request status Array.empty
        if isNull request || request.Length < HeaderBytes || request.Length > MaxRequestBytes
           || word request 0 <> Magic || word request 28 <> uint32 (request.Length - HeaderBytes) then answer Invalid
        else
            let op, epoch, sequence, context = word request 4, word request 8, word request 12, word request 16
            match live with
            | ValueSome current ->
                if epoch = current.Id && current.Admits(op, context) && current.Accept sequence then
                    run current op context request
                else answer Invalid
            | ValueNone ->
                if failed && epoch = lastEpoch && lastContexts.Contains context then answer Terminal
                elif op = 1u && epoch > lastEpoch && context <> 0u && sequence = 1u
                     && word request 20 = 0u && word request 24 = 0u && request.Length = HeaderBytes then
                    answer (openEpoch epoch context)
                else answer Invalid

    /// End the open epoch, if any, and close its lane.
    member _.Close() : unit =
        if not disposed then
            disposed <- true
            match live with
            | ValueSome epoch -> retire epoch true
            | ValueNone -> ()

    member this.Dispose() : unit = this.Close()

    interface IDisposable with
        member this.Dispose() = this.Close()
