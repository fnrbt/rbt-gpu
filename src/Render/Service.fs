module Rbt.Gpu.Render.Service

// Render/1: one byte frame per Protocol.Batch, and the session that serves them.
//
// Frame format (everything little-endian):
//   [4] uint32 magic 0x31444e52
//   [4] uint32 command bytes
//   [4] uint32 grant count; bit 31 set if the present id has a high half
//   [4] uint32 client texture id to present, 0 for none (low half)
//   [4] uint32 high half of the present id, only if bit 31 above is set
//   [4] uint32 length, per grant
//   ... commands, then every grant payload, all contiguous
//   ... zero padding to a multiple of 4
//
// The encoding is canonical: a high half that is present must be nonzero, so ids
// below 2^32 always use the short header.
//
// The serial travels beside the frame. Frames obey the Protocol caps; a transport
// may impose smaller ones.

open System
open System.Buffers.Binary
open Rbt.Gpu.Device
open Rbt.Gpu.Render.Protocol

// Rbt.Gpu.Device.CullMode.None shadows Option.None: always qualify it.

[<Literal>]
let private Magic = 0x31444e52u

[<Literal>]
let private HeaderBytes = 16

/// Set on the grant count when the high half of the present id follows the header.
[<Literal>]
let private WidePresent = 0x80000000u

[<Literal>]
let private PresentTimeoutNs = 10000000000UL

/// Largest frame that encode64 produces and decode accepts.
let MaxFrameBytes = HeaderBytes + 4 + 4 * MaxGrants + MaxCommandBytes + MaxGrantBytes

let private padded (length: int) = (length + 3) &&& ~~~3

let private unwrap = function Ok value -> value | Error message -> invalidOp message

/// Encode a batch, presenting the client texture presentId unless it is zero.
let encode64 (batch: Batch) (presentId: uint64) : Result<byte[], string> =
    if isNull (box batch) || isNull batch.Commands || isNull batch.Grants then Error "Render frame: missing batch data"
    elif batch.Commands.Length > MaxCommandBytes then Error "Render frame: commands too large"
    elif batch.Grants.Length > MaxGrants then Error "Render frame: too many grants"
    elif batch.Grants |> Array.exists (fun (grant: byte[]) -> isNull grant) then Error "Render frame: missing grant"
    else
        let granted = batch.Grants |> Array.sumBy (fun (grant: byte[]) -> int64 grant.Length)
        if granted > int64 MaxGrantBytes then Error "Render frame: grants too large"
        else
            let high = uint32 (presentId >>> 32)
            let header = if high = 0u then HeaderBytes else HeaderBytes + 4
            let table = header + 4 * batch.Grants.Length
            let frame = Array.zeroCreate<byte> (padded (table + batch.Commands.Length + int granted))
            let put offset (value: uint32) =
                BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(frame, offset, 4), value)
            put 0 Magic
            put 4 (uint32 batch.Commands.Length)
            put 8 (uint32 batch.Grants.Length ||| (if high = 0u then 0u else WidePresent))
            put 12 (uint32 presentId)
            if high <> 0u then put HeaderBytes high
            Buffer.BlockCopy(batch.Commands, 0, frame, table, batch.Commands.Length)
            let mutable at = table + batch.Commands.Length
            for i in 0 .. batch.Grants.Length - 1 do
                let grant = batch.Grants.[i]
                put (header + 4 * i) (uint32 grant.Length)
                Buffer.BlockCopy(grant, 0, frame, at, grant.Length)
                at <- at + grant.Length
            Ok frame

/// encode64 for clients that allocate 32-bit ids.
let encode (batch: Batch) (presentId: uint32) : Result<byte[], string> = encode64 batch (uint64 presentId)

/// Decode the first length bytes of an untrusted frame. The batch owns its arrays,
/// so the caller may reuse the frame afterwards.
let decode (serial: uint64) (frame: byte[]) (length: int) : Result<struct (Batch * uint64), string> =
    let word offset = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan<byte>(frame, offset, 4))
    if isNull frame || length < HeaderBytes || length > frame.Length then Error "Render frame: invalid length"
    elif word 0 <> Magic then Error "Render frame: invalid magic"
    else
        let commandBytes = word 4
        let wide = (word 8 &&& WidePresent) <> 0u
        let grantCount = word 8 &&& ~~~WidePresent
        let header = if wide then HeaderBytes + 4 else HeaderBytes
        if commandBytes > uint32 MaxCommandBytes then Error "Render frame: commands too large"
        elif grantCount > uint32 MaxGrants then Error "Render frame: too many grants"
        elif length < header then Error "Render frame: truncated present id"
        elif wide && word HeaderBytes = 0u then Error "Render frame: redundant present id extension"
        else
            let high = if wide then word HeaderBytes else 0u
            let presentId = (uint64 high <<< 32) ||| uint64 (word 12)
            let table = header + 4 * int grantCount
            if table > length then Error "Render frame: truncated grant table"
            else
                let sizes = Array.init (int grantCount) (fun i -> word (header + 4 * i))
                let granted = sizes |> Array.sumBy uint64
                if granted > uint64 MaxGrantBytes then Error "Render frame: grants too large"
                else
                    let content = table + int commandBytes + int granted
                    if padded content <> length then Error "Render frame: length mismatch"
                    elif Seq.exists (fun i -> frame.[i] <> 0uy) (seq { content .. length - 1 }) then
                        Error "Render frame: nonzero padding"
                    else
                        let commands = Array.sub frame table (int commandBytes)
                        let mutable at = table + commands.Length
                        let grants = Array.zeroCreate<byte[]> sizes.Length
                        for i in 0 .. sizes.Length - 1 do
                            grants.[i] <- Array.sub frame at (int sizes.[i])
                            at <- at + grants.[i].Length
                        let batch: Batch = { Serial = serial; Commands = commands; Grants = grants }
                        Ok(struct (batch, presentId))

type Output =
    | Done
    /// A buffer readback, or tightly packed top-down BGRA8 pixels for a present
    /// from a session without an image exporter.
    | Bytes of byte[]
    /// The exporter's identifier for a presented image.
    | Image of uint64

/// Copy the base level of an idle texture into host memory as BGRA8.
let private readPixels (device: IGpuDevice) (texture: GpuTexture) (d: TextureDescriptor) : byte[] =
    let swapRedBlue =
        match d.Format with
        | BGRA8Unorm | BGRA8UnormSrgb -> false
        | RGBA8Unorm | RGBA8UnormSrgb -> true
        | _ -> invalidOp "Presented texture is not an 8-bit RGBA or BGRA format"
    if d.Dimension <> D2 then invalidOp "Presented texture is not 2D"
    if (d.Usage &&& TextureUsage.CopySrc) <> TextureUsage.CopySrc then invalidOp "Presented texture lacks CopySrc usage"
    let size = uint64 d.Width * uint64 d.Height * 4UL
    if size = 0UL || size > uint64 MaxGrantBytes then invalidOp "Presented texture has an invalid size"
    let staging = device.CreateBuffer { Size = size; Usage = BufferUsage.CopyDst; Label = "Render present" }
    let encoder = device.CreateCommandEncoder()
    encoder.CopyTextureToBuffer(texture, 0u, 0u, d.Width, d.Height, staging, 0UL, d.Width * 4u)
    let fence = device.Submit [| encoder.Finish() |]
    // On failure the GPU may still be writing to staging, and some backends free
    // memory immediately. Leave it to the session, which then idles and disposes the device.
    if not (device.WaitFence(fence, PresentTimeoutNs)) then raise (TimeoutException "Present copy timed out")
    let pixels = Array.zeroCreate<byte> (int size)
    device.ReadBuffer(staging, 0UL, pixels)
    device.DestroyBuffer staging
    if swapRedBlue then
        for i in 0 .. 4 .. pixels.Length - 4 do
            let red = pixels.[i]
            pixels.[i] <- pixels.[i + 2]
            pixels.[i + 2] <- red
    pixels

/// Serves one client. Owns the device, which is disposed with the session or on its
/// first failure; after that every submission is refused.
///
/// Submit and Dispose are mutually exclusive, so Dispose waits for a submission in
/// progress. exportImage runs inside that exclusion, on an idle device, with the
/// backend texture, its descriptor and the serial. The texture stays owned by the
/// client: an exporter that needs it after returning must take its own reference.
///
/// maxLiveBytes is the client's quota for live resources and recordings, from 1 to
/// 2 GiB, which is the default. It comes from the trusted host, never the client. An
/// invalid value raises ArgumentOutOfRangeException and leaves the device to the
/// caller. The quota excludes frames, and the staging copy made to present pixels.
///
/// decodeDxbc and decodeSpirV independently opt in to shader modules sent as DXBC and
/// little-endian SPIR-V, as for Provider.Connection.
type Session
    (
        device: IGpuDevice,
        exportImage: (GpuTexture -> TextureDescriptor -> uint64 -> Result<uint64, string>) option,
        ?decodeDxbc: (byte[] -> Result<Gpu.Ir.Kernel, string>),
        ?maxLiveBytes: uint64,
        ?decodeSpirV: (byte[] -> Result<Gpu.Ir.Kernel, string>)
    ) =
    let gate = obj ()
    let connection =
        new Provider.Connection(
            device, ?decodeDxbc = decodeDxbc, ?maxLiveBytes = maxLiveBytes, ?decodeSpirV = decodeSpirV)
    let mutable closed: string = null
    let mutable lastSerial = 0UL

    /// Never throws. A cleanup failure is appended to the closed reason and returned.
    /// If the connection closed itself, its error already includes any such failure
    /// and disposing it here does nothing.
    let close (reason: string) : exn option =
        if not (isNull closed) then Option.None
        else
            closed <- (if String.IsNullOrEmpty reason then "Unknown failure" else reason)
            try
                (connection :> IDisposable).Dispose()
                Option.None
            with error ->
                closed <- closed + "; " + error.Message
                Some error

    let run (serial: uint64) (frame: byte[]) (length: int) : struct (Output * uint32 * uint32) =
        // The nonzero check also stops the expected serial from wrapping.
        if serial = 0UL || serial <> lastSerial + 1UL then invalidOp "Unexpected frame serial"
        lastSerial <- serial
        let struct (batch, presentId) = unwrap (decode serial frame length)
        match unwrap (connection.ExecuteForPresent(batch, presentId)) with
        | Option.None, Option.None when presentId = 0UL -> struct (Done, 0u, 0u)
        | Some data, Option.None when presentId = 0UL -> struct (Bytes data, 0u, 0u)
        | Option.None, Some(texture, descriptor) when presentId <> 0UL ->
            match exportImage with
            | Some export -> struct (Image(unwrap (export texture descriptor serial)), 0u, 0u)
            | Option.None ->
                struct (Bytes(readPixels device texture descriptor), descriptor.Width, descriptor.Height)
        | _ -> invalidOp "Provider returned an inconsistent result"

    /// Run one frame to completion. Serials are contiguous from 1. Any error,
    /// including a malformed or out of order frame, closes the session.
    member this.Submit(serial: uint64, frame: byte[], length: int) : Result<Output, string> =
        match this.SubmitWithExtent(serial, frame, length) with
        | Ok(struct (output, _, _)) -> Ok output
        | Error message -> Error message

    /// Submit, with the width and height of the presented texture when the output is
    /// its pixels. Every other output, including a buffer readback, has extent 0, 0.
    member _.SubmitWithExtent(serial: uint64, frame: byte[], length: int)
        : Result<struct (Output * uint32 * uint32), string> =
        lock gate (fun () ->
            if not (isNull closed) then Error("Render session closed: " + closed)
            else
                try
                    let output = run serial frame length
                    // The exporter can re-enter Dispose on this thread.
                    if isNull closed then Ok output else Error("Render session closed: " + closed)
                with error ->
                    close error.Message |> ignore // closed includes any cleanup failure
                    Error closed)

    /// Whether device cleanup failed when the session closed, on its own or by
    /// Dispose. The device may then still hold resources. Never reset; false while
    /// the session is open.
    member _.CleanupFailed : bool = connection.CleanupFailed

    interface IDisposable with
        /// Raises if this call closes the session and device cleanup fails. The
        /// session is closed regardless, and disposing it again does nothing.
        member _.Dispose() = lock gate (fun () -> close "Disposed" |> Option.iter raise)

/// Adapts a frame transport to ITransport, for use with Client.create.
///
/// push sends a serial and an encoded frame that it then owns; it must return
/// QueueFull unchanged when the frame should be retried. wait takes a serial and a
/// timeout in nanoseconds, returning None on timeout. ITransport batches carry no
/// present id: use Presenter, or call encode directly, to present.
type FrameTransport
    (
        push: uint64 -> byte[] -> Result<unit, string>,
        wait: uint64 -> uint64 -> Result<Output, string> option
    ) =
    interface ITransport with
        member _.Push(batch: Batch) : Result<unit, string> =
            match encode batch 0u with
            | Ok frame -> push batch.Serial frame
            | Error message -> Error message

        member _.Wait(serial: uint64, timeout: uint64) : Completion option =
            match wait serial timeout with
            | Option.None -> Option.None
            | Some result ->
                let outcome =
                    match result with
                    | Ok Done -> Ok Option.None
                    | Ok(Bytes data) -> Ok(Some data)
                    | Ok(Image _) -> Error "Unexpected image completion"
                    | Error message -> Error message
                let completion: Completion = { Serial = serial; Outcome = outcome }
                Some completion

/// A Client device that can also present its own textures. push and wait are as for
/// FrameTransport and stay owned by the caller. Disposing disposes the device.
///
/// Like the device, a presenter needs external synchronization. The two share one
/// command stream, so presents and device operations run in call order.
type Presenter
    (
        push: uint64 -> byte[] -> Result<unit, string>,
        wait: uint64 -> uint64 -> Result<Output, string> option
    ) =
    // State of the Present call in progress; idle values otherwise.
    let mutable target = 0UL // texture for the next accepted batch to present
    let mutable presentSerial = 0UL // serial of the batch that presents it
    let mutable presented: Output option = Option.None

    /// Keep the present's output, which the client does not expect, and show the
    /// client a plain completion. Everything else passes through.
    let receive (serial: uint64) (timeout: uint64) : Result<Output, string> option =
        match wait serial timeout with
        | Some(Ok output) when presentSerial <> 0UL && serial = presentSerial ->
            match output with
            | Done -> Some(Error "Present completed without an image")
            | Bytes _ | Image _ ->
                presented <- Some output
                Some(Ok Done)
        | result -> result

    let frames = FrameTransport(push, receive) :> ITransport

    /// The target stays set until a push succeeds, because the client retries the
    /// same batch after QueueFull.
    let send (batch: Batch) : Result<unit, string> =
        if target = 0UL then frames.Push batch
        else
            match encode64 batch target |> Result.bind (push batch.Serial) with
            | Ok() ->
                presentSerial <- batch.Serial
                target <- 0UL
                Ok()
            | Error message -> Error message

    let device =
        Client.create
            { new ITransport with
                member _.Push(batch: Batch) = send batch
                member _.Wait(serial: uint64, timeout: uint64) = frames.Wait(serial, timeout) }

    member _.Device : IGpuDevice = device

    /// Present a texture of this device, after all earlier work, and wait for the
    /// result: pixels or an exported image, as described by Output.
    ///
    /// A foreign or destroyed texture is refused and leaves the device usable. Other
    /// errors, including a texture without the usages or format that presenting
    /// needs, come from the service and are terminal, as for any device operation.
    member _.Present(texture: GpuTexture) : Result<Output, string> =
        try
            try
                // Recording a use validates the handle; the encoder is then abandoned.
                device.CreateCommandEncoder().PrepareSampledTexture texture
                // An empty submission always flushes. With nothing left pending, WaitIdle
                // pushes exactly one batch, then drains every completion in order.
                device.Submit [||] |> ignore
                target <- texture.Id
                device.WaitIdle()
                match presented with
                | Some output -> Ok output
                | Option.None -> Error "Present was not completed"
            with :? InvalidOperationException as error -> Error error.Message // includes disposed
        finally
            target <- 0UL
            presentSerial <- 0UL
            presented <- Option.None

    interface IDisposable with
        member _.Dispose() = device.Dispose()
