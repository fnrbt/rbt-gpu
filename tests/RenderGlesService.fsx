// Build src/Gles3, src/Software and src/Render (Debug) first, then:
// dotnet fsi tests/RenderGlesService.fsx
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#r "../src/Frontends/bin/Debug/net10.0/Rbt.Gpu.Frontends.dll"
#r "../src/Gles3/bin/Debug/net10.0/Rbt.Gpu.Gles3.dll"
#r "../src/Software/bin/Debug/net10.0/Rbt.Gpu.Software.dll"
#r "../src/Render/bin/Debug/net10.0/Rbt.Gpu.Render.dll"
// RenderFixture.fs needs the hardware backends, so native rendering uses ColorPassFixture.
#load "ColorPassFixture.fs" "RenderFrontends.fs"

open System.Collections.Generic
open Rbt.Gpu.Device
open Rbt.Gpu.Gles3
open Rbt.Gpu.Render

let ensure label condition = if not condition then failwith label

[<Literal>]
let Depth = 2

/// Bounded FIFO link to a session. A frame holds its slot until its completion is
/// consumed, and completions must be consumed in submission order.
type Link(session: Service.Session) =
    let completions = Queue<uint64 * Result<Service.Output, string>>()
    member val Refused = 0 with get, set
    member _.Pending = completions.Count
    member this.Push (serial: uint64) (frame: byte[]) : Result<unit, string> =
        if completions.Count = Depth then
            this.Refused <- this.Refused + 1
            Error Protocol.QueueFull
        else
            completions.Enqueue((serial, session.Submit(serial, frame, frame.Length)))
            Ok()
    member _.Wait (serial: uint64) (_: uint64) : Result<Service.Output, string> option =
        ensure (sprintf "Wait for %d with nothing in flight" serial) (completions.Count > 0)
        let expected, result = completions.Dequeue()
        ensure (sprintf "Waited for %d before %d" serial expected) (serial = expected)
        Some result

/// Run a client against its own software session. The client must be disposed by body.
let serve label (body: Link -> unit) =
    let device =
        match Rbt.Gpu.Software.SoftwareDevice.create () with
        | Ok device -> device
        | Error message -> failwith message
    use session = new Service.Session(device, Option.None)
    let link = Link session
    body link
    ensure (label + ": completions left behind") (link.Pending = 0)
    ensure (label + ": the queue never filled") (link.Refused > 0)
    printfn "PASS: %s" label

/// Both fixtures check their own pixels. Sharing a device also interleaves the two APIs.
let render (device: IGpuDevice) =
    ColorPassFixture.run device
    RenderFrontends.runGles device
    ColorPassFixture.run device

serve "native and GLES over FrameTransport" (fun link ->
    use client = Client.create (Service.FrameTransport(link.Push, link.Wait) :> Protocol.ITransport)
    render client
    // Each submission sends one frame without waiting, so the last finds the queue full.
    for _ in 0 .. Depth do client.Submit [||] |> ignore
    client.WaitIdle())

serve "native and GLES over Presenter" (fun link ->
    use presenter = new Service.Presenter(link.Push, link.Wait)
    let device = presenter.Device
    render device

    use gl = new Gles3Context.Gles3Context(device, 4, 2)
    let present label (bgra: byte[]) =
        // Together with Present's own two frames, this overfills the queue.
        device.Submit [||] |> ignore
        match presenter.Present gl.ColorBackbuffer with
        | Ok(Service.Bytes pixels) ->
            ensure (sprintf "%s: wrong pixels %A" label pixels) (pixels = Array.concat (Array.replicate 8 bgra))
        | other -> failwithf "%s: unexpected result %A" label other

    // The backbuffer is RGBA8; presented pixels are BGRA8.
    gl.ClearColor(1.f, 0.2f, 0.f, 1.f)
    gl.Clear GlConstants.GL_COLOR_BUFFER_BIT
    gl.Finish()
    present "GLES present" [| 0uy; 51uy; 255uy; 255uy |]

    // Render natively into the same texture, leaving the work for Present to order.
    let view =
        device.CreateTextureView(
            gl.ColorBackbuffer,
            { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
    let encoder = device.CreateCommandEncoder()
    let pass =
        encoder.BeginRenderPass
            { Label = "native clear"
              ColorAttachments =
                [| { View = view; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                     ClearValue = { R = 0.f; G = 1.f; B = 0.2f; A = 1.f } } |]
              DepthStencilAttachment = Option.None }
    pass.End()
    device.Submit [| encoder.Finish() |] |> ignore
    present "native present" [| 51uy; 255uy; 0uy; 255uy |]
    device.DestroyTextureView view)
