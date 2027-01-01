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
#if !RBT
open System.Buffers.Binary
#endif
open Gpu.RbtCompat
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

#if !RBT
/// Encode a BatchView as zero-copy scatter-gather segments (header + commands + grants + padding).
/// Avoids allocating a monolithic frame array and avoids Buffer.BlockCopy on every grant payload.
let encodeViewSegments (batch: BatchView) (presentId: uint64) : Result<ReadOnlyMemory<byte>[], string> =
    if isNull batch.Grants then Error "Render frame: missing batch data"
    elif batch.Commands.Length > MaxCommandBytes then Error "Render frame: commands too large"
    elif batch.Grants.Length > MaxGrants then Error "Render frame: too many grants"
    else
        let mutable granted = 0L
        for i in 0 .. batch.Grants.Length - 1 do
            granted <- granted + int64 batch.Grants.[i].Length
        if granted > int64 MaxGrantBytes then Error "Render frame: grants too large"
        else
            let high = uint32 (presentId >>> 32)
            let header = if high = 0u then HeaderBytes else HeaderBytes + 4
            let table = header + 4 * batch.Grants.Length
            let hdrBuf = Array.zeroCreate<byte> table
            let put offset (value: uint32) =
                BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(hdrBuf, offset, 4), value)
            put 0 Magic
            put 4 (uint32 batch.Commands.Length)
            put 8 (uint32 batch.Grants.Length ||| (if high = 0u then 0u else WidePresent))
            put 12 (uint32 presentId)
            if high <> 0u then put HeaderBytes high
            for i in 0 .. batch.Grants.Length - 1 do
                put (header + 4 * i) (uint32 batch.Grants.[i].Length)
            let content = table + batch.Commands.Length + int granted
            let padBytes = padded content - content
            let segCount = 2 + batch.Grants.Length + (if padBytes > 0 then 1 else 0)
            let segs = Array.zeroCreate<ReadOnlyMemory<byte>> segCount
            segs.[0] <- ReadOnlyMemory<byte>(hdrBuf)
            segs.[1] <- batch.Commands
            for i in 0 .. batch.Grants.Length - 1 do
                segs.[2 + i] <- batch.Grants.[i]
            if padBytes > 0 then
                segs.[2 + batch.Grants.Length] <- ReadOnlyMemory<byte>(Array.zeroCreate<byte> padBytes)
            Ok segs

/// Encode a batch directly into a caller-provided destination span (zero allocation).
let encode64Into (batch: Batch) (presentId: uint64) (dst: Span<byte>) : Result<int, string> =
    if isNull (box batch) || isNull batch.Commands || isNull batch.Grants then Error "Render frame: missing batch data"
    elif batch.Commands.Length > MaxCommandBytes then Error "Render frame: commands too large"
    elif batch.Grants.Length > MaxGrants then Error "Render frame: too many grants"
    elif batch.Grants |> Array.exists (fun (grant: byte[]) -> isNull grant) then Error "Render frame: missing grant"
    else
        let mutable granted = 0L
        for i = 0 to batch.Grants.Length - 1 do
            granted <- granted + int64 batch.Grants.[i].Length
        if granted > int64 MaxGrantBytes then Error "Render frame: grants too large"
        else
            let high = uint32 (presentId >>> 32)
            let header = if high = 0u then HeaderBytes else HeaderBytes + 4
            let table = header + 4 * batch.Grants.Length
            let total = padded (table + batch.Commands.Length + int granted)
            if total > dst.Length then Error "Render frame: destination buffer too small"
            else
                BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(0, 4), Magic)
                BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(4, 4), uint32 batch.Commands.Length)
                BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(8, 4), uint32 batch.Grants.Length ||| (if high = 0u then 0u else WidePresent))
                BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(12, 4), uint32 presentId)
                if high <> 0u then BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(HeaderBytes, 4), high)
                batch.Commands.AsSpan().CopyTo(dst.Slice(table, batch.Commands.Length))
                let mutable at = table + batch.Commands.Length
                for i in 0 .. batch.Grants.Length - 1 do
                    let grant = batch.Grants.[i]
                    BinaryPrimitives.WriteUInt32LittleEndian(dst.Slice(header + 4 * i, 4), uint32 grant.Length)
                    grant.AsSpan().CopyTo(dst.Slice(at, grant.Length))
                    at <- at + grant.Length
                if at < total then dst.Slice(at, total - at).Clear()
                Ok total
#endif

/// Encode a batch, presenting the client texture presentId unless it is zero.
let encode64 (batch: Batch) (presentId: uint64) : Result<byte[], string> =
    if isNull (box batch) || isNull batch.Commands || isNull batch.Grants then Error "Render frame: missing batch data"
    elif batch.Commands.Length > MaxCommandBytes then Error "Render frame: commands too large"
    elif batch.Grants.Length > MaxGrants then Error "Render frame: too many grants"
    elif batch.Grants |> Array.exists (fun (grant: byte[]) -> isNull grant) then Error "Render frame: missing grant"
    else
        let mutable granted = 0L
        for i = 0 to batch.Grants.Length - 1 do
            granted <- granted + int64 batch.Grants.[i].Length
        if granted > int64 MaxGrantBytes then Error "Render frame: grants too large"
        else
            let high = uint32 (presentId >>> 32)
            let header = if high = 0u then HeaderBytes else HeaderBytes + 4
            let table = header + 4 * batch.Grants.Length
            let frame = Array.zeroCreate<byte> (padded (table + batch.Commands.Length + int granted))
            let put offset (value: uint32) =
                writeU32LE frame offset value
            put 0 Magic
            put 4 (uint32 batch.Commands.Length)
            put 8 (uint32 batch.Grants.Length ||| (if high = 0u then 0u else WidePresent))
            put 12 (uint32 presentId)
            if high <> 0u then put HeaderBytes high
            Array.blit batch.Commands 0 frame table batch.Commands.Length
            let mutable at = table + batch.Commands.Length
            for i in 0 .. batch.Grants.Length - 1 do
                let grant = batch.Grants.[i]
                put (header + 4 * i) (uint32 grant.Length)
                Array.blit grant 0 frame at grant.Length
                at <- at + grant.Length
            Ok frame

/// encode64 for clients that allocate 32-bit ids.
let encode (batch: Batch) (presentId: uint32) : Result<byte[], string> = encode64 batch (uint64 presentId)

#if !RBT
/// Zero-copy decode of the first frame.Length bytes into ReadOnlyMemory<byte> slices
/// directly over `frame` (0 Array.sub copies for commands and all grants!).
let decodeView (serial: uint64) (frame: ReadOnlyMemory<byte>) : Result<struct (BatchView * uint64), string> =
    let span = frame.Span
    let length = span.Length
    if length < HeaderBytes then Error "Render frame: invalid length"
    elif BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(0, 4)) <> Magic then Error "Render frame: invalid magic"
    else
        let commandBytes = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(4, 4))
        let w8 = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(8, 4))
        let wide = (w8 &&& WidePresent) <> 0u
        let grantCount = w8 &&& ~~~WidePresent
        let header = if wide then HeaderBytes + 4 else HeaderBytes
        if commandBytes > uint32 MaxCommandBytes then Error "Render frame: commands too large"
        elif grantCount > uint32 MaxGrants then Error "Render frame: too many grants"
        elif length < header then Error "Render frame: truncated present id"
        elif wide && BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(HeaderBytes, 4)) = 0u then Error "Render frame: redundant present id extension"
        else
            let high = if wide then BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(HeaderBytes, 4)) else 0u
            let presentId = (uint64 high <<< 32) ||| uint64 (BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(12, 4)))
            let table = header + 4 * int grantCount
            if table > length then Error "Render frame: truncated grant table"
            else
                let count = int grantCount
                let mutable granted = 0UL
                for i in 0 .. count - 1 do
                    granted <- granted + uint64 (BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(header + 4 * i, 4)))
                if granted > uint64 MaxGrantBytes then Error "Render frame: grants too large"
                else
                    let content = table + int commandBytes + int granted
                    if padded content <> length then Error "Render frame: length mismatch"
                    else
                        let mutable padOk = true
                        let mutable pi = content
                        while padOk && pi < length do
                            if span.[pi] <> 0uy then padOk <- false
                            pi <- pi + 1
                        if not padOk then Error "Render frame: nonzero padding"
                        else
                            let commands = frame.Slice(table, int commandBytes)
                            let mutable at = table + int commandBytes
                            let grants = Array.zeroCreate<ReadOnlyMemory<byte>> count
                            for i in 0 .. count - 1 do
                                let gLen = int (BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(header + 4 * i, 4)))
                                grants.[i] <- frame.Slice(at, gLen)
                                at <- at + gLen
                            let view: BatchView = { Serial = serial; Commands = commands; Grants = grants }
                            Ok(struct (view, presentId))
#endif

/// Decode the first length bytes of an untrusted frame. The batch owns its arrays,
/// so the caller may reuse the frame afterwards.
let decode (serial: uint64) (frame: byte[]) (length: int) : Result<struct (Batch * uint64), string> =
    let word offset = readU32LE frame offset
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
                let mutable granted = 0UL
                for i = 0 to sizes.Length - 1 do
                    granted <- granted + uint64 sizes.[i]
                if granted > uint64 MaxGrantBytes then Error "Render frame: grants too large"
                else
                    let content = table + int commandBytes + int granted
                    let mutable padNz = false
                    let mutable pi = content
                    while not padNz && pi < length do
                        if frame.[pi] <> 0uy then padNz <- true
                        pi <- pi + 1
                    if padded content <> length then Error "Render frame: length mismatch"
                    elif padNz then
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
                connection.Close()
                Option.None
            with error ->
                closed <- closed + "; " + error.Message
                Some error

#if !RBT
    let runViewCore (fused: bool) (view: BatchView) (presentId: uint64) : struct (Output * uint32 * uint32) =
        // The nonzero check also stops the expected serial from wrapping.
        if view.Serial = 0UL || view.Serial <> lastSerial + 1UL then invalidOp "Unexpected frame serial"
        lastSerial <- view.Serial
        let res =
            if fused then connection.ExecuteViewFusedForPresent(view, presentId)
            else connection.ExecuteViewForPresent(view, presentId)
        match unwrap res with
        | Option.None, Option.None when presentId = 0UL -> struct (Done, 0u, 0u)
        | Some data, Option.None when presentId = 0UL -> struct (Bytes data, 0u, 0u)
        | Option.None, Some(texture, descriptor) when presentId <> 0UL ->
            match exportImage with
            | Some export -> struct (Image(unwrap (export texture descriptor view.Serial)), 0u, 0u)
            | Option.None ->
                struct (Bytes(readPixels device texture descriptor), descriptor.Width, descriptor.Height)
        | _ -> invalidOp "Provider returned an inconsistent result"

    let runView (view: BatchView) (presentId: uint64) = runViewCore false view presentId

    let run (serial: uint64) (frame: byte[]) (length: int) : struct (Output * uint32 * uint32) =
        if isNull frame || length < 0 || length > frame.Length then invalidOp "Render frame: invalid length"
        let struct (view, presentId) = unwrap (decodeView serial (ReadOnlyMemory<byte>(frame, 0, length)))
        runViewCore false view presentId

    let runFused (serial: uint64) (frame: byte[]) (length: int) : struct (Output * uint32 * uint32) =
        if isNull frame || length < 0 || length > frame.Length then invalidOp "Render frame: invalid length"
        let struct (view, presentId) = unwrap (decodeView serial (ReadOnlyMemory<byte>(frame, 0, length)))
        runViewCore true view presentId

    /// Zero-copy slice handoff: executes a BatchView directly without wire encode/decode copies.
    member _.SubmitView(view: BatchView, presentId: uint64)
        : Result<struct (Output * uint32 * uint32), string> =
        lock gate (fun () ->
            if not (isNull closed) then Error("Render session closed: " + closed)
            else
                try
                    let output = runViewCore false view presentId
                    if isNull closed then Ok output else Error("Render session closed: " + closed)
                with error ->
                    close error.Message |> ignore
                    Error closed)

    /// Zero-copy single-pass fused slice handoff: streaming decode -> validate -> direct backend dispatch.
    member _.SubmitViewFused(view: BatchView, presentId: uint64)
        : Result<struct (Output * uint32 * uint32), string> =
        lock gate (fun () ->
            if not (isNull closed) then Error("Render session closed: " + closed)
            else
                try
                    let output = runViewCore true view presentId
                    if isNull closed then Ok output else Error("Render session closed: " + closed)
                with error ->
                    close error.Message |> ignore
                    Error closed)
#else
    let runCore (fused: bool) (serial: uint64) (frame: byte[]) (length: int) : struct (Output * uint32 * uint32) =
        if serial = 0UL || serial <> lastSerial + 1UL then invalidOp "Unexpected frame serial"
        lastSerial <- serial
        if isNull frame || length < HeaderBytes || length > frame.Length then invalidOp "Render frame: invalid length"
        let getU32 off = readU32LE frame off
        if getU32 0 <> Magic then invalidOp "Render frame: bad magic"
        let commandBytes = getU32 4
        let countWord = getU32 8
        let wide = (countWord &&& WidePresent) <> 0u
        let grantCount = int (countWord &&& ~~~WidePresent)
        let presentLow = getU32 12
        let header = if wide then HeaderBytes + 4 else HeaderBytes
        if length < header then invalidOp "Render frame: truncated header"
        let presentHigh = if wide then getU32 HeaderBytes else 0u
        if wide && presentHigh = 0u then invalidOp "Render frame: noncanonical present id"
        let presentId = uint64 presentLow ||| (uint64 presentHigh <<< 32)
        if commandBytes > uint32 MaxCommandBytes then invalidOp "Render frame: commands too large"
        if grantCount > MaxGrants then invalidOp "Render frame: too many grants"
        let table = header + 4 * grantCount
        if table > length then invalidOp "Render frame: truncated grant table"
        let gOffs = Array.zeroCreate<int> grantCount
        let gLens = Array.zeroCreate<int> grantCount
        let mutable cursor = table + int commandBytes
        let mutable granted = 0L
        for i = 0 to grantCount - 1 do
            let gl = int (getU32 (header + 4 * i))
            if gl < 0 then invalidOp "Render frame: negative grant"
            gOffs.[i] <- cursor
            gLens.[i] <- gl
            cursor <- cursor + gl
            granted <- granted + int64 gl
        if granted > int64 MaxGrantBytes then invalidOp "Render frame: grants too large"
        if padded cursor <> length then invalidOp "Render frame: length mismatch"
        let mutable pi = cursor
        while pi < length do
            if frame.[pi] <> 0uy then invalidOp "Render frame: nonzero padding"
            pi <- pi + 1
        let res =
            if fused then
                connection.ExecuteRawFusedForPresent(serial, frame, table, int commandBytes, gOffs, gLens, presentId)
            else
                let struct (batch, pid) = unwrap (decode serial frame length)
                connection.ExecuteForPresent(batch, pid)
        match unwrap res with
        | Option.None, Option.None when presentId = 0UL -> struct (Done, 0u, 0u)
        | Some data, Option.None when presentId = 0UL -> struct (Bytes data, 0u, 0u)
        | Option.None, Some(texture, descriptor) when presentId <> 0UL ->
            match exportImage with
            | Some export -> struct (Image(unwrap (export texture descriptor serial)), 0u, 0u)
            | Option.None ->
                struct (Bytes(readPixels device texture descriptor), descriptor.Width, descriptor.Height)
        | _ -> invalidOp "Provider returned an inconsistent result"

    let run (serial: uint64) (frame: byte[]) (length: int) = runCore true serial frame length
    let runFused (serial: uint64) (frame: byte[]) (length: int) = runCore true serial frame length

    member _.SetSliceTransferRbt(st: ISliceTransferRbt option) : unit =
        connection.SetSliceTransferRbt st
#endif

    /// Run one frame to completion via single-pass fused streaming execution.
    member _.SubmitFused(serial: uint64, frame: byte[], length: int) : Result<Output, string> =
        withLock gate (fun () ->
            if not (isNull closed) then Error("Render session closed: " + closed)
            else
                try
                    let struct (output, _, _) = runFused serial frame length
                    if isNull closed then Ok output else Error("Render session closed: " + closed)
                with error ->
                    close error.Message |> ignore
                    Error closed)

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
        withLock gate (fun () ->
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

    member _.Close() : unit = withLock gate (fun () -> close "Disposed" |> Option.iter raise)

    interface IDisposable with
        /// Raises if this call closes the session and device cleanup fails. The
        /// session is closed regardless, and disposing it again does nothing.
        member this.Dispose() = this.Close()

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

type private DelegateTransport
    (
        pushFn: Batch -> Result<unit, string>,
        waitFn: uint64 -> uint64 -> Completion option
    ) =
    interface ITransport with
        member _.Push(batch: Batch) = pushFn batch
        member _.Wait(serial: uint64, timeout: uint64) = waitFn serial timeout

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
            match encode64 batch target |> resultBind (push batch.Serial) with
            | Ok() ->
                presentSerial <- batch.Serial
                target <- 0UL
                Ok()
            | Error message -> Error message

    let device =
        Client.create
            (DelegateTransport(send, fun serial timeout -> frames.Wait(serial, timeout)))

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

    member internal _.Close() =
#if RBT
        device.WaitIdle()
#else
        device.Dispose()
#endif

    interface IDisposable with
        member this.Dispose() = this.Close()
