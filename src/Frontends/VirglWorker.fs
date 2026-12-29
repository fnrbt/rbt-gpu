module Rbt.Gpu.Frontends.VirglWorker

// Serves one VirGL guest context at a time from VGW1 request frames, through a Render lane.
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
//   5 READ     -                                          packed RGBA8
//   6 DETACH   -                                          -
//   7 CLOSE    -                                          -
//   8 PRESENT  -                                          lease, width, height
//
// An epoch starts with OPEN as sequence 1. Each frame that names the open epoch, its context
// and the next sequence consumes that sequence, even if its operation is then refused.

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.Diagnostics
open Rbt.Gpu.Render
open Rbt.Gpu.Frontends.VirglState

/// A Render session that a trusted broker serves for one epoch. Push takes a serial and a
/// frame, and Wait a serial and a timeout in nanoseconds, as for Service.Presenter.
///
/// Release drops the image of a lease that a present returned. It is called once for each,
/// when the presented contents are replaced or detached, or else before Close. If it raises,
/// the epoch ends. Close must drop any image that is left, such as that of a failed present.
[<NoEquality; NoComparison>]
type Lane =
    { Backend: uint32
      Push: uint64 -> byte[] -> Result<unit, string>
      Wait: uint64 -> uint64 -> Result<Service.Output, string> option
      Release: uint32 -> unit
      Close: unit -> unit }

// --- limits -----------------------------------------------------------------

let private MaxRequestBytes = 16777216
let private MaxEnvelopeBytes = 16777216
/// For contents sent with ATTACH, WRITE and READ.
let private MaxTransferBytes = 8388608UL
let private MaxStreamBytes = 262144
let private MaxLive = 64
let private MaxLiveBytes = 100663296UL
/// Resource IDs that one epoch can use, since the last generation of each is kept.
let private MaxIds = 65536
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
    BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan<byte>(bytes, at, 4))

let private put (bytes: byte[]) (at: int) (value: uint32) : unit =
    BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(bytes, at, 4), value)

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

[<ReferenceEquality>]
type private Slot =
    { Generation: uint32
      IsBuffer: bool
      IsRenderTarget: bool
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
type private Epoch(id: uint32, context: uint32, lane: Lane) =
    let mutable nextSequence = 2UL // OPEN was the first
    let mutable started = Stopwatch.GetTimestamp()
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
            let elapsed = Stopwatch.GetElapsedTime started
            let spent = uint64 elapsed.Ticks * 100UL
            match lane.Wait serial (if spent >= DeadlineNs then 0UL else DeadlineNs - spent) with
            | None -> Some(Error "Render lane timed out")
            | completion ->
                waited <- serial
                completion

    let presenter = new Service.Presenter(push, wait)
    let device = presenter.Device
    let guest = new Virgl.Context(device)
    let slots = Dictionary<uint32, Slot>()
    /// The last generation of every ID used so far.
    let generations = Dictionary<uint32, uint32>()
    let mutable liveBytes = 0UL

    let find id generation : Slot =
        match slots.TryGetValue id with
        | true, slot when slot.Generation = generation -> slot
        | _ -> reject "Unknown resource or generation"

    /// Release the slot's lease, if it has one. A lease is never tried twice, even on failure.
    let releaseLease (slot: Slot) =
        let lease = slot.Lease
        if lease <> 0u then
            slot.Lease <- 0u
            try lane.Release lease
            with error -> raise (LaneFault("Image release failed: " + error.Message))

    let requireEmpty (request: byte[]) = check (request.Length = HeaderBytes) "Unexpected payload"

    /// Whether to use a GPU copy of the texture. The image backend keeps at most 64
    /// textures, so there is no room for one while the guest has that many.
    let needsCopy (slot: Slot) =
        check (not slot.Uploaded || slots.Count < MaxLive || slots.Values |> Seq.exists (fun s -> s.IsBuffer))
            "No room for a copy of the texture"
        slot.Uploaded

    let attach id generation (request: byte[]) =
        check (id <> 0u && generation <> 0u && not (slots.ContainsKey id)) "Resource ID is zero or in use, or generation is zero"
        match generations.TryGetValue id with
        | true, last -> check (generation > last) "Generation did not increase"
        | _ -> check (generations.Count < MaxIds) "Too many resource IDs"
        let size = request.Length - HeaderBytes - DescriptorBytes
        check (size >= 0) "Truncated descriptor"
        let d = Array.init 10 (fun i -> word request (HeaderBytes + 4 * i))
        let bytes = Virgl.resourceBytes (d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9])
        check (slots.Count < MaxLive && bytes <= MaxLiveBytes - liveBytes) "Resource limit exceeded"
        check (size = 0 || (uint64 size = bytes && bytes <= MaxTransferBytes)) "Contents have the wrong length"
        let isBuffer = (d[0] = 0u)
        let width, height = d[3], d[4]
        guest.CreateResource(id, d[0], d[1], d[2], width, height, d[5], d[6], d[7], d[8], d[9]) |> accept
        if size > 0 then
            let data = Array.sub request (HeaderBytes + DescriptorBytes) size
            let stride = if isBuffer then width else width * 4u
            match guest.TransferWrite(id, 0u, 0u, 0u, 0u, width, height, 1u, stride, 0u, data) with
            | Ok() -> ()
            | Error reason ->
                guest.DestroyResource id |> accept
                device.WaitIdle()
                reject reason
        device.WaitIdle()
        // VIRGL_BIND_RENDER_TARGET is 2. A buffer's bind flags never include it.
        let slot: Slot =
            { Generation = generation; IsBuffer = isBuffer; IsRenderTarget = ((d[2] &&& 2u) <> 0u)
              Width = width; Height = height; Bytes = bytes; Uploaded = (size > 0); Lease = 0u }
        slots.Add(id, slot)
        generations[id] <- generation
        liveBytes <- liveBytes + bytes
        Array.empty<byte>

    let write id generation (request: byte[]) =
        let slot = find id generation
        let size = request.Length - HeaderBytes - BoxBytes
        check (size >= 0) "Truncated box"
        let x, y = word request HeaderBytes, word request (HeaderBytes + 4)
        let width, height = word request (HeaderBytes + 8), word request (HeaderBytes + 12)
        // Also keeps the sizes below from wrapping.
        check (width <= slot.Width && height <= slot.Height) "Transfer exceeds the resource"
        let stride = if slot.IsBuffer then width else width * 4u
        check (uint64 size = uint64 stride * uint64 height && uint64 size <= MaxTransferBytes) "Contents have the wrong length"
        let data = Array.sub request (HeaderBytes + BoxBytes) size
        guest.TransferWrite(id, 0u, x, y, 0u, width, height, 1u, stride, 0u, data) |> accept
        slot.Uploaded <- true
        device.WaitIdle()
        releaseLease slot
        Array.empty<byte>

    let submit id generation (request: byte[]) =
        let size = request.Length - HeaderBytes
        check (id = 0u && generation = 0u) "Submission names a resource"
        check (size % 4 = 0 && size <= MaxStreamBytes) "Misaligned or oversized command stream"
        let targets = guest.SubmitTracked(Array.init (size / 4) (fun i -> word request (HeaderBytes + 4 * i))) |> accept
        device.WaitIdle()
        targets
        |> Array.collect (fun target ->
            let slot = slots[target]
            slot.Uploaded <- false
            releaseLease slot
            [| target; slot.Generation |])
        |> ofWords

    let read id generation request =
        let slot = find id generation
        requireEmpty request
        check (not slot.IsBuffer && slot.Bytes <= MaxTransferBytes) "Resource is a buffer or too large to read"
        let pixels = (if needsCopy slot then guest.ReadbackCopy id else guest.Readback id) |> accept
        device.WaitIdle()
        pixels

    let detach id generation request =
        let slot = find id generation
        requireEmpty request
        guest.DestroyResource id |> accept
        device.WaitIdle()
        // The slot stays until its lease is gone, so that Retire finds it if this fails.
        releaseLease slot
        slots.Remove id |> ignore
        liveBytes <- liveBytes - slot.Bytes
        Array.empty<byte>

    let present id generation request =
        let slot = find id generation
        requireEmpty request
        check slot.IsRenderTarget "Only render targets can be presented"
        if slot.Lease = 0u then
            // Own the lease at once, so that it is released even if what follows fails.
            let present texture =
                match presenter.Present texture with
                | Ok(Service.Image lease) when lease >= 1UL && lease <= uint64 UInt32.MaxValue ->
                    slot.Lease <- uint32 lease
                | Ok _ -> raise (LaneFault "Present did not return a valid image lease")
                | Error reason -> raise (LaneFault reason)
            guest.WithImage(id, needsCopy slot, present) |> accept
            device.WaitIdle()
        ofWords [| slot.Lease; slot.Width; slot.Height |]

    /// Whether the client has failed for good. This sends nothing.
    let faulted () =
        try
            device.CreateCommandEncoder() |> ignore
            false
        with :? InvalidOperationException -> true

    member _.Id = id
    member _.Context = context
    member _.Faulted = faulted ()

    /// Consume the sequence and start the deadline, if it is the next one.
    member _.Accept(sequence: uint32) : bool =
        let expected = (uint64 sequence = nextSequence)
        if expected then
            nextSequence <- nextSequence + 1UL // Never matches again after the last one.
            started <- Stopwatch.GetTimestamp()
        expected

    member _.Run(op: uint32, resource: uint32, generation: uint32, request: byte[]) : byte[] =
        match op with
        | 2u -> attach resource generation request
        | 3u -> write resource generation request
        | 4u -> submit resource generation request
        | 5u -> read resource generation request
        | 6u -> detach resource generation request
        | 8u -> present resource generation request
        | _ -> reject "Invalid operation"

    /// Dispose the context and the presenter, release every lease and close the lane, in that
    /// order and whatever fails. False if the lane failed. Other exceptions propagate.
    member _.Retire() : bool =
        started <- Stopwatch.GetTimestamp()
        let mutable released = false
        let mutable idled = false
        let mutable unleased = true
        try
            try
                try
                    guest.Dispose()
                    released <- true
                with :? InvalidOperationException when faulted () -> ()
            finally
                // All that this can raise is a failure to idle.
                try
                    (presenter :> IDisposable).Dispose()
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

/// Translates the requests of one guest context at a time. openLane takes an epoch and a
/// context. Callers must not use a worker concurrently.
///
/// If the lane fails, its epoch ends and every later request for it gets status 2. Any other
/// unexpected exception also ends the epoch, but propagates.
[<Sealed>]
type Worker(openLane: uint32 -> uint32 -> Result<Lane, string>) =
    let mutable live: Epoch voption = ValueNone
    // The newest epoch, which cannot be opened again, and whether it ended by failing.
    let mutable lastEpoch = 0u
    let mutable lastContext = 0u
    let mutable failed = false
    let mutable disposed = false

    let openEpoch epoch context : uint32 =
        lastEpoch <- epoch
        lastContext <- context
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
        let clean = epoch.Retire()
        failed <- not (closing && clean)

    let run (epoch: Epoch) op (request: byte[]) : byte[] =
        let resource, generation = word request 20, word request 24
        if op = 7u && resource = 0u && generation = 0u && request.Length = HeaderBytes then
            retire epoch true
            reply request (if failed then Terminal else Success) Array.empty
        else
            try
                // Without a sequence left for CLOSE, the epoch could never end.
                if word request 12 = UInt32.MaxValue then raise (LaneFault "Sequence exhausted")
                reply request Success (epoch.Run(op, resource, generation, request))
            with
            // The client also reports some of its failures as rejected shaders or pipelines.
            | Rejected _ when not epoch.Faulted -> reply request Invalid Array.empty
            | error ->
                let isFault =
                    match error with
                    | Rejected _ | LaneFault _ -> true
                    | :? TimeoutException -> true
                    | :? InvalidOperationException -> epoch.Faulted
                    | _ -> false
                retire epoch false
                if isFault then reply request Terminal Array.empty else reraise ()

    /// Serve one request. Any bytes are accepted, and get a reply.
    member _.Handle(request: byte[]) : byte[] =
        if disposed then raise (ObjectDisposedException "VirGL worker")
        let answer status = reply request status Array.empty
        if isNull request || request.Length < HeaderBytes || request.Length > MaxRequestBytes
           || word request 0 <> Magic || word request 28 <> uint32 (request.Length - HeaderBytes) then answer Invalid
        else
            let op, epoch, sequence, context = word request 4, word request 8, word request 12, word request 16
            match live with
            | ValueSome current ->
                if epoch = current.Id && context = current.Context && current.Accept sequence then run current op request
                else answer Invalid
            | ValueNone ->
                if failed && epoch = lastEpoch && context = lastContext then answer Terminal
                elif op = 1u && epoch > lastEpoch && context <> 0u && sequence = 1u
                     && word request 20 = 0u && word request 24 = 0u && request.Length = HeaderBytes then
                    answer (openEpoch epoch context)
                else answer Invalid

    /// End the open epoch, if any, and close its lane.
    member _.Dispose() : unit =
        if not disposed then
            disposed <- true
            match live with
            | ValueSome epoch -> retire epoch true
            | ValueNone -> ()

    interface IDisposable with
        member this.Dispose() = this.Dispose()
