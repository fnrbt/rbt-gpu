module Rbt.Gpu.Render.Transport

// In-process ITransport: a bounded FIFO ring served by one background thread.
//
// Serials are contiguous from 1, so three counters describe the whole ring:
//
//     consumed <= completed <= accepted <= consumed + capacity
//
// A serial owns the same slot index in the request and completion arrays from
// Push until Wait consumes it. The worker therefore always has somewhere to put
// a completion and never blocks on the consumer, which is what lets Dispose
// drain a full ring that nobody is waiting on.

open System
open System.Diagnostics
open System.Runtime.CompilerServices
open System.Threading
open Rbt.Gpu.Render.Protocol

/// Largest ring capacity; each slot may retain a full batch or readback.
[<Literal>]
let MaxCapacity = 256

[<Literal>]
let private Disposed = "Render transport disposed"

let private failure (serial: uint64) (message: string) : Completion =
    { Serial = serial; Outcome = Error message }

/// Check the batch against the protocol caps and capture its grant list.
/// The outer array is copied before its entries are examined, so a caller
/// swapping entries concurrently cannot get an unchecked array past the caps.
let private captureGrants (batch: Batch) : Result<byte[][], string> =
    if isNull (box batch) then Error "Render batch is null"
    elif isNull batch.Commands then Error "Render batch commands are null"
    elif isNull batch.Grants then Error "Render batch grants are null"
    elif batch.Commands.Length > MaxCommandBytes then Error "Render batch commands exceed MaxCommandBytes"
    elif batch.Grants.Length > MaxGrants then Error "Render batch exceeds MaxGrants"
    else
        let grants = Array.copy batch.Grants
        if grants |> Array.exists (fun (grant: byte[]) -> isNull grant) then
            Error "Render batch contains a null grant"
        elif (grants |> Array.sumBy (fun (grant: byte[]) -> int64 grant.Length)) > int64 MaxGrantBytes then
            Error "Render batch grants exceed MaxGrantBytes"
        else
            Ok grants

/// Run the provider, turning every contract violation into an error completion
/// for the serial that is actually in flight.
let private invoke (execute: Batch -> Completion) (batch: Batch) : Completion =
    try
        let completion = execute batch
        if isNull (box completion) then
            failure batch.Serial "Render provider returned no completion"
        elif completion.Serial <> batch.Serial then
            failure
                batch.Serial
                ("Render provider completed serial " + string completion.Serial + " instead of " + string batch.Serial)
        else
            match completion.Outcome with
            | Ok(Some bytes) when isNull bytes -> failure batch.Serial "Render provider returned a null readback"
            | Ok(Some bytes) when bytes.Length > MaxGrantBytes ->
                failure batch.Serial "Render provider readback exceeds MaxGrantBytes"
            | Error message when isNull message -> failure batch.Serial "Render provider failed without a message"
            | _ -> completion
    with ex ->
        failure batch.Serial ("Render provider raised: " + ex.Message)

/// Milliseconds left of a nanosecond timeout, rounded up so a wait never ends
/// early and clamped to what Monitor.Wait accepts. Callers loop on the result.
let private remainingMilliseconds (started: int64) (timeout: uint64) : int =
    let elapsedTime = Stopwatch.GetElapsedTime(started)
    let elapsed = uint64 elapsedTime.Ticks * 100UL
    if elapsed >= timeout then
        0
    else
        let left = timeout - elapsed
        let whole = left / 1000000UL
        let rounded = if left % 1000000UL = 0UL then whole else whole + 1UL
        int (min rounded (uint64 Int32.MaxValue))

/// Bounded asynchronous transport for one producer and one consumer.
///
/// `execute` runs on a dedicated thread, one batch at a time in serial order.
/// It owns the batch it is given, and gives up the completion it returns.
///
/// Push snapshots the batch and never waits for space: a full ring returns
/// QueueFull. Capacity counts every accepted batch until Wait consumes it.
///
/// Wait accepts only the oldest unconsumed serial. None always means timeout;
/// any other serial, or a disposed ring, immediately yields an Error completion
/// and consumes nothing.
///
/// Dispose finishes all accepted work, then discards unconsumed completions. It
/// blocks for as long as `execute` does, except when called from `execute`
/// itself, where shutdown completes after the callback returns.
type Ring(capacity: int, execute: Batch -> Completion) =
    do
        if capacity < 1 || capacity > MaxCapacity then
            raise (ArgumentOutOfRangeException(nameof capacity, "Ring capacity must be 1 to " + string MaxCapacity))
        if isNull (box execute) then
            nullArg (nameof execute)

    // Everything mutable below is guarded by gate.
    let gate = obj ()
    let requests: Batch[] = Array.zeroCreate capacity
    let completions: Completion[] = Array.zeroCreate capacity
    // Last serial to reach each stage; 0 before the first.
    let mutable accepted = 0UL
    let mutable completed = 0UL
    let mutable consumed = 0UL
    let mutable waiters = 0
    let mutable stopping = false
    let mutable released = false

    let slot (serial: uint64) = int ((serial - 1UL) % uint64 capacity)

    // --- worker ---

    /// Block for the next request and take it out of the ring.
    /// ValueNone once the ring is stopping and fully drained.
    let takeRequest () : Batch voption =
        lock gate (fun () ->
            while completed = accepted && not stopping do
                Monitor.Wait(gate) |> ignore
            if completed = accepted then
                ValueNone
            else
                let index = slot (completed + 1UL)
                let batch = requests.[index]
                requests.[index] <- Unchecked.defaultof<Batch>
                ValueSome batch)

    let publish (completion: Completion) =
        lock gate (fun () ->
            completions.[slot completion.Serial] <- completion
            completed <- completion.Serial
            Monitor.PulseAll(gate))

    /// Kept as its own frame so an idle worker holds no finished batch or completion.
    [<MethodImpl(MethodImplOptions.NoInlining)>]
    let serveNext () : bool =
        match takeRequest () with
        | ValueNone -> false
        | ValueSome batch ->
            publish (invoke execute batch)
            true

    /// Let consumers already inside Wait collect their completion, then drop the rest.
    let release () =
        lock gate (fun () ->
            while waiters > 0 do
                Monitor.Wait(gate) |> ignore
            Array.Clear(completions)
            released <- true)

    let run () =
        while serveNext () do
            ()
        release ()

    let worker = Thread(ThreadStart(run), IsBackground = true, Name = "Rbt.Gpu.Render.Ring")

    do worker.Start()

    // --- producer (gate held) ---

    let admit (serial: uint64) : Result<unit, string> =
        if stopping then Error Disposed
        elif accepted = UInt64.MaxValue then Error "Render serials exhausted"
        elif serial <> accepted + 1UL then
            Error("Render batch serial " + string serial + " is not the expected " + string (accepted + 1UL))
        elif accepted - consumed >= uint64 capacity then Error QueueFull
        else Ok()

    // --- consumer (gate held) ---

    /// Block until the serial completes or the timeout passes.
    let awaitCompleted (serial: uint64) (started: int64) (timeout: uint64) =
        let mutable expired = false
        waiters <- waiters + 1
        try
            while completed < serial && not expired do
                if timeout = UInt64.MaxValue then
                    Monitor.Wait(gate) |> ignore
                else
                    let left = remainingMilliseconds started timeout
                    if left = 0 then expired <- true
                    else Monitor.Wait(gate, left) |> ignore
        finally
            waiters <- waiters - 1
            if stopping && waiters = 0 then
                Monitor.PulseAll(gate)

    let refuse (serial: uint64) (reason: string) : Completion option =
        Some(failure serial ("Render serial " + string serial + " " + reason))

    let consume (serial: uint64) : Completion =
        let index = slot serial
        let completion = completions.[index]
        completions.[index] <- Unchecked.defaultof<Completion>
        consumed <- serial
        completion

    interface IOwnedTransport with
        /// Zero-copy handoff for producers that already exclusively own the batch's
        /// Commands and Grants arrays (e.g. Render.Client). Skips deep Array.copy.
        member _.PushOwned(batch: Batch) : Result<unit, string> =
            match captureGrants batch with
            | Error message -> Error message
            | Ok grants ->
                let owned: Batch = { Serial = batch.Serial; Commands = batch.Commands; Grants = grants }
                lock gate (fun () ->
                    match admit owned.Serial with
                    | Error message -> Error message
                    | Ok() ->
                        requests.[slot owned.Serial] <- owned
                        accepted <- owned.Serial
                        Monitor.PulseAll(gate)
                        Ok())

    interface ITransport with
        member _.Push(batch: Batch) : Result<unit, string> =
            match captureGrants batch with
            | Error message -> Error message
            | Ok grants ->
                // Check admission before copying so a full ring is cheap to retry,
                // copy without holding up the worker, then check again to publish.
                match lock gate (fun () -> admit batch.Serial) with
                | Error message -> Error message
                | Ok() ->
                    // The outer array is already private; replace its entries in place.
                    for i in 0 .. grants.Length - 1 do
                        let grant = grants.[i]
                        grants.[i] <- if grant.Length = 0 then Array.empty else Array.copy grant
                    let snapshot: Batch =
                        { Serial = batch.Serial
                          Commands = Array.copy batch.Commands
                          Grants = grants }
                    lock gate (fun () ->
                        match admit snapshot.Serial with
                        | Error message -> Error message
                        | Ok() ->
                            requests.[slot snapshot.Serial] <- snapshot
                            accepted <- snapshot.Serial
                            Monitor.PulseAll(gate)
                            Ok())

        member _.Wait(serial: uint64, timeout: uint64) : Completion option =
            let started = Stopwatch.GetTimestamp()
            lock gate (fun () ->
                if released then
                    Some(failure serial Disposed)
                elif serial <= consumed then
                    refuse serial "was already consumed"
                elif serial > accepted then
                    refuse serial "was never accepted"
                elif serial - consumed <> 1UL then
                    refuse serial "is not the oldest outstanding serial"
                else
                    awaitCompleted serial started timeout
                    if completed < serial then
                        None
                    elif consumed >= serial then
                        // A second consumer broke the contract and got here first.
                        refuse serial "was already consumed"
                    else
                        Some(consume serial))

    interface IDisposable with
        member _.Dispose() =
            lock gate (fun () ->
                stopping <- true
                Monitor.PulseAll(gate))
            if not (obj.ReferenceEquals(Thread.CurrentThread, worker)) then
                worker.Join()
