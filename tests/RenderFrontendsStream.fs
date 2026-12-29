module RenderFrontendsStream

open System
open Rbt.Gpu.Device
open Rbt.Gpu.Render

let private ensure label condition = if not condition then failwith label

/// Commands on which the client must publish. Any other batch ending means that
/// ordinary calls are being sent one at a time.
let private publishes = function
    | Protocol.Command.Submit _ | Protocol.Command.ReadBuffer _ | Protocol.Command.WaitIdle -> true
    | _ -> false

/// Run fixture on a client streaming to device, then check how it was batched.
/// Takes ownership of device. The fixture may dispose the client it is given.
/// Fixtures must stay below the protocol's per-batch limits, which force extra splits.
let run (device: IGpuDevice) (fixture: IGpuDevice -> unit) : unit =
    let name = device.DeviceName
    let batches = ResizeArray<Protocol.Command array>()
    let stream () =
        use connection = new Provider.Connection(device)
        // Runs on the ring's worker, which is joined before batches is read.
        let execute (batch: Protocol.Batch) : Protocol.Completion =
            match Codec.decode batch.Commands with
            | Ok commands -> batches.Add commands
            | Error message -> failwithf "Client sent a malformed batch: %s" message
            connection.Execute batch
        use ring = new Transport.Ring(4, execute)
        use client = Client.create (ring :> Protocol.ITransport)
        fixture client
    stream ()

    let commands = batches |> Seq.sumBy Array.length
    let submits =
        batches |> Seq.sumBy (Array.filter (function Protocol.Command.Submit _ -> true | _ -> false) >> Array.length)
    ensure (sprintf "%s: fixture submitted no GPU work" name) (submits > 0)
    batches |> Seq.iteri (fun i batch ->
        ensure (sprintf "%s: batch %d is empty" name (i + 1)) (batch.Length > 0)
        let last = batch.[batch.Length - 1]
        ensure (sprintf "%s: batch %d was published early, by %A" name (i + 1) last) (publishes last))
    // Per-call RPC would need one batch per command.
    ensure (sprintf "%s: %d commands took %d batches" name commands batches.Count) (commands > 2 * batches.Count)
    printfn "%s streamed %d commands in %d batches (%d submits)" name commands batches.Count submits
