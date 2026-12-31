// dotnet fsi tests/RenderStream.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs" "../src/Core/ColorPass.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "ColorPassFixture.fs"
#load "../src/Render/Protocol.fs" "../src/Render/Codec.fs" "../src/Render/Client.fs" "../src/Render/Provider.fs" "../src/Render/Transport.fs"

open System
open System.Threading
open Rbt.Gpu
open Rbt.Gpu.Device
open Rbt.Gpu.Render

// Device.CullMode.None shadows Option.None, so options are always qualified here.
type Cmd = Protocol.Command

let second = 1_000_000_000UL
let gateLimit = TimeSpan.FromSeconds 10.
let ensure label condition = if not condition then failwith label
let unwrap label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

let software () = Software.SoftwareDevice.create () |> unwrap "software device"
let connect () = new Provider.Connection(software ())
let encode commands = Codec.encode commands |> unwrap "encode"
let batch serial commands grants : Protocol.Batch = { Serial=serial; Commands=encode commands; Grants=grants }

let buffer id : GpuBuffer = { Id=id }
let create id size =
    Cmd.CreateBuffer(buffer id, { Size=size; Usage=BufferUsage.CopySrc ||| BufferUsage.CopyDst; Label="stream" })

let expectBytes label serial (expected: byte[]) (completion: Protocol.Completion) =
    ensure (sprintf "%s: completion serial %d, expected %d" label completion.Serial serial) (completion.Serial = serial)
    match completion.Outcome with
    | Ok (Some bytes) when bytes = expected -> ()
    | outcome -> failwithf "%s: expected %A, got %A" label expected outcome

let expectError label (completion: Protocol.Completion) =
    match completion.Outcome with
    | Error _ -> ()
    | Ok _ -> failwithf "%s: accepted" label

/// Holds the ring's worker inside its callback until the test opens the gate.
let gated (provider: Provider.Connection) (entered: ManualResetEventSlim) (gate: ManualResetEventSlim) (b: Protocol.Batch) =
    entered.Set()
    if not (gate.Wait gateLimit) then failwith "Test gate was never released"
    provider.Execute b

// --- pixels -------------------------------------------------------------------

let frame index =
    let bits = BitConverter.SingleToUInt32Bits
    let color = 0xff000000u ||| (uint32 index * 0x00170b1du)
    let clear = [|1u; 20u; 3u; color; bits 1.f|]
    let triangle =
        [| yield! [|2u; 120u; 1u; 2u; 1u; 3u|]
           for x,y in [-1.f,1.f; -1.f,-0.5f; float32 index * 0.1f,1.f] do
               yield! Array.map bits [|x; y; 0.25f; 1.f; 1.f; float32 index / 8.f; 0.f; 1.f|] |]
    // Odd frames only clear, so stale triangles in the reused output are visible.
    let words = Array.concat [[|0x31444752u; 16u; 16u; 0u|]; clear; (if index % 2 = 0 then triangle else [||])]
    let bytes = Array.zeroCreate<byte> (words.Length * 4)
    words.[3] <- uint32 bytes.Length
    Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length)
    bytes

let rendering () =
    use direct = software ()
    use provider = connect ()
    use ring = new Transport.Ring(2, provider.Execute)
    use client = Client.create (ring :> Protocol.ITransport)
    ColorPassFixture.malformed client
    ColorPassFixture.run client
    let expected = Array.zeroCreate<byte> (16*16*4)
    let actual = Array.zeroCreate<byte> (16*16*4)
    for i in 0..7 do
        let bytes = frame i
        let previous = Array.copy expected
        ColorPass.render direct 16 16 bytes bytes.Length expected
        ColorPass.render client 16 16 bytes bytes.Length actual
        ensure (sprintf "Frame %d did not change" i) (expected <> previous)
        match Seq.tryFind (fun at -> expected.[at] <> actual.[at]) (seq { 0..expected.Length-1 }) with
        | Some at -> failwithf "Frame %d differs at byte %d: direct %d, stream %d" i at expected.[at] actual.[at]
        | Option.None -> ()
    printfn "PASS: direct and streamed pixels match"

// --- wire format --------------------------------------------------------------

let wire () =
    let label = "pass \u03c0"
    let good =
        encode [| create 1UL 16UL
                  Cmd.WriteBuffer(buffer 1UL, 4UL, 0)
                  Cmd.BeginEncoder
                  Cmd.BeginComputePass label
                  Cmd.EndComputePass
                  Cmd.DrawIndexed(3u, 1u, 0u, -7, 2u)
                  Cmd.Submit [|{ Id=5UL }|]
                  Cmd.ReadBuffer(buffer 1UL, 0UL, 16) |]
    ensure "Wrong wire header" (good.[0..11] = [|byte 'R'; byte 'G'; byte 'C'; byte 'S'; 1uy; 0uy; 0uy; 0uy; 8uy; 0uy; 0uy; 0uy|])
    let decoded = Codec.decode good |> unwrap "decode"
    ensure "Round trip changed the encoding" (encode decoded = good)
    match decoded.[3], decoded.[5] with
    | Cmd.BeginComputePass l, Cmd.DrawIndexed(3u, 1u, 0u, -7, 2u) when l = label -> ()
    | other -> failwithf "Round trip changed command arguments: %A" other

    let reject name bytes =
        match Codec.decode bytes with
        | Error _ -> ()
        | Ok _ -> failwithf "Malformed stream accepted: %s" name
    let patch offset (value: byte[]) (bytes: byte[]) =
        let bad = Array.copy bytes
        Buffer.BlockCopy(value, 0, bad, offset, value.Length)
        bad
    let int32At offset (value: int) = patch offset (BitConverter.GetBytes value)
    let uint16At offset (value: uint16) = patch offset (BitConverter.GetBytes value)
    for length in 0..good.Length-1 do reject (sprintf "truncated to %d" length) good.[0..length-1]
    reject "trailing byte" (Array.append good [|0uy|])
    reject "magic" (patch 0 [|0uy|] good)
    reject "version" (uint16At 4 2us good)
    reject "flags" (uint16At 6 1us good)
    for count in [-1; 0; 7; 9; Int32.MaxValue] do reject (sprintf "command count %d" count) (int32At 8 count good)
    reject "opcode" (uint16At 12 0xffffus good)
    // A Submit body starts with its array length, directly after the opcode.
    let submit = encode [| Cmd.Submit [|{ Id=5UL }|] |]
    for length in [-1; Int32.MaxValue] do reject (sprintf "array length %d" length) (int32At 14 length submit)
    reject "oversized stream" (patch 0 good (Array.zeroCreate (Protocol.MaxCommandBytes + 1)))
    // Any single corrupt byte may still decode, but must never throw.
    for offset in 0..good.Length-1 do
        for value in [0uy; 0x7fuy; 0xffuy] do Codec.decode (patch offset [|value|] good) |> ignore
    match Codec.encode (Array.create (Protocol.MaxCommands + 1) Cmd.WaitIdle) with
    | Error _ -> ()
    | Ok _ -> failwith "Too many commands encoded"

    // Hand-written streams of one command each, so a symmetric codec change cannot hide.
    let id = 0x0807060504030201UL
    let stream (body: byte list) =
        Array.ofList ([0x52uy; 0x47uy; 0x43uy; 0x53uy; 1uy; 0uy; 0uy; 0uy; 1uy; 0uy; 0uy; 0uy] @ body)
    let handle = [1uy; 2uy; 3uy; 4uy; 5uy; 6uy; 7uy; 8uy]
    let pin name command (expected: byte[]) =
        ensure (name + ": wrong encoding") (encode [|command|] = expected)
        let decoded = Codec.decode expected |> unwrap name
        ensure (name + ": round trip changed the encoding") (encode decoded = expected)
        for length in 0..expected.Length-1 do
            reject (sprintf "%s truncated to %d" name length) expected.[0..length-1]
        reject (name + " with a trailing byte") (Array.append expected [|0uy|])
        decoded

    for dimension, tag, layers in [TextureDimension.D2, 1uy, 1uy; TextureDimension.Cube, 3uy, 6uy] do
        let desc : TextureDescriptor =
            { Width=4u; Height=4u; DepthOrArrayLayers=uint32 layers; MipLevelCount=1u; Dimension=dimension
              Format=BGRA8Unorm; Usage=TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label="" }
        let expected =
            stream ([5uy; 0uy] @ handle
                    @ [4uy; 0uy; 0uy; 0uy; 4uy; 0uy; 0uy; 0uy; layers; 0uy; 0uy; 0uy; 1uy; 0uy; 0uy; 0uy]
                    @ [tag; 2uy; 6uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy])
        match pin (sprintf "CreateTexture %A" dimension) (Cmd.CreateTexture({ Id=id }, desc)) expected with
        | [|Cmd.CreateTexture(t, d)|] when t.Id = id && d = desc -> ()
        | other -> failwithf "CreateTexture %A decoded as %A" dimension other
        reject "unknown texture dimension" (patch 38 [|4uy|] expected)

    let legacy =
        stream ([7uy; 0uy] @ handle
                @ [0xffuy; 3uy; 0uy; 0uy; 0x14uy; 0x13uy; 0x12uy; 0x11uy
                   0x24uy; 0x23uy; 0x22uy; 0x21uy; 0x34uy; 0x33uy; 0x32uy; 0x31uy])
    match pin "WriteTexture" (Cmd.WriteTexture({ Id=id }, 1023, 0x11121314u, 0x21222324u, 0x31323334u)) legacy with
    | [|Cmd.WriteTexture(t, 1023, 0x11121314u, 0x21222324u, 0x31323334u)|] when t.Id = id -> ()
    | other -> failwithf "WriteTexture decoded as %A" other

    let layerWrite grant =
        Cmd.WriteTextureLayer({ Id=id }, 5u, grant, 0xf1f2f3f4f5f6f7f8UL,
                              0x11121314u, 0x21222324u, 0x31323334u, 0x41424344u, 0x51525354u)
    let layered =
        stream ([0x17uy; 0uy] @ handle                                              // +0 opcode, +2 id
                @ [5uy; 0uy; 0uy; 0uy; 0xffuy; 3uy; 0uy; 0uy]                       // +10 layer, +14 grant
                @ [0xf8uy; 0xf7uy; 0xf6uy; 0xf5uy; 0xf4uy; 0xf3uy; 0xf2uy; 0xf1uy]  // +18 offset
                @ [0x14uy; 0x13uy; 0x12uy; 0x11uy; 0x24uy; 0x23uy; 0x22uy; 0x21uy]  // +26 pitch, +30 x
                @ [0x34uy; 0x33uy; 0x32uy; 0x31uy; 0x44uy; 0x43uy; 0x42uy; 0x41uy]  // +34 y, +38 width
                @ [0x54uy; 0x53uy; 0x52uy; 0x51uy])                                 // +42 height
    ensure "Wrong WriteTextureLayer size" (layered.Length = 12 + 46)
    match pin "WriteTextureLayer" (layerWrite 1023) layered with
    | [|Cmd.WriteTextureLayer(t, 5u, 1023, 0xf1f2f3f4f5f6f7f8UL,
                              0x11121314u, 0x21222324u, 0x31323334u, 0x41424344u, 0x51525354u)|] when t.Id = id -> ()
    | other -> failwithf "WriteTextureLayer decoded as %A" other
    reject "zero layer write handle" (patch 14 (Array.zeroCreate 8) layered)
    for grant in [-1; Protocol.MaxGrants; Int32.MaxValue] do
        reject (sprintf "layer write grant %d" grant) (int32At (12 + 14) grant layered)
        match Codec.encode [|layerWrite grant|] with
        | Error _ -> ()
        | Ok _ -> failwithf "Layer write grant %d encoded" grant
    printfn "PASS: wire format"

// --- provider -----------------------------------------------------------------

let provider () =
    // Each case gets a fresh connection, so an earlier failure cannot mask it.
    let reject label (b: Protocol.Batch) =
        use connection = connect ()
        let completion = connection.Execute b
        ensure (label + ": wrong completion serial") (completion.Serial = b.Serial)
        expectError label completion
    let b = buffer 1UL
    let word = [|1uy; 2uy; 3uy; 4uy|]
    let read = Cmd.ReadBuffer(b, 0UL, 4)
    let idle = [| Cmd.WaitIdle |]
    let badOpcode = encode idle
    badOpcode.[12] <- 0xffuy
    badOpcode.[13] <- 0xffuy
    reject "bad opcode" { Serial=1UL; Commands=badOpcode; Grants=[||] }
    reject "first serial is not 1" (batch 2UL idle [||])
    reject "unknown buffer" (batch 1UL [| Cmd.DestroyBuffer(buffer 99UL) |] [||])
    reject "destroyed buffer" (batch 1UL [| create 1UL 4UL; Cmd.DestroyBuffer b; read |] [||])
    reject "unknown command buffer" (batch 1UL [| Cmd.Submit [|{ Id=99UL }|] |] [||])
    reject "missing grant" (batch 1UL [| create 1UL 4UL; Cmd.WriteBuffer(b, 0UL, 1) |] [|word|])
    reject "grant exceeds buffer" (batch 1UL [| create 1UL 4UL; Cmd.WriteBuffer(b, 4UL, 0) |] [|word|])
    reject "read exceeds buffer" (batch 1UL [| create 1UL 4UL; Cmd.ReadBuffer(b, 0UL, 8) |] [||])
    reject "readback is not last" (batch 1UL [| create 1UL 4UL; read; Cmd.WaitIdle |] [||])
    reject "two readbacks" (batch 1UL [| create 1UL 4UL; read; read |] [||])
    reject "draw outside a pass" (batch 1UL [| Cmd.Draw(3u, 1u, 0u, 0u) |] [||])
    reject "too many grants" (batch 1UL idle (Array.create (Protocol.MaxGrants + 1) [||]))
    let half = Array.zeroCreate<byte> (Protocol.MaxGrantBytes / 2 + 1)
    reject "aggregate grant bytes" (batch 1UL idle [|half; half|])

    // The same handle names different resources on different connections.
    use first = connect ()
    let other = [|9uy; 8uy; 7uy; 6uy|]
    let upload = [| create 1UL 4UL; Cmd.WriteBuffer(b, 0UL, 0); read |]
    first.Execute(batch 1UL upload [|word|]) |> expectBytes "first provider" 1UL word
    do
        use neighbour = connect ()
        neighbour.Execute(batch 1UL upload [|other|]) |> expectBytes "second provider" 1UL other
        first.Execute(batch 2UL [| create 2UL 4UL; read |] [||]) |> expectBytes "isolated contents" 2UL word
        neighbour.Execute(batch 2UL [| Cmd.ReadBuffer(buffer 2UL, 0UL, 4) |] [||]) |> expectError "handle from another provider"
    first.Execute(batch 3UL [| read |] [||]) |> expectBytes "survives neighbour failure and disposal" 3UL word
    first.Execute(batch 3UL [| read |] [||]) |> expectError "replayed serial"
    printfn "PASS: provider validation and isolation"

// --- ring ---------------------------------------------------------------------

// Batch n writes n to word (n-1)%4, then reads all four words. The contents
// therefore prove that every batch up to n ran exactly in order.
let make n =
    batch (uint64 n)
        [| if n = 1 then yield create 1UL 16UL
           yield Cmd.WriteBuffer(buffer 1UL, uint64 ((n-1) % 4 * 4), 0)
           yield Cmd.ReadBuffer(buffer 1UL, 0UL, 16) |]
        [| Array.create 4 (byte n) |]

let contents n =
    let words = Array.zeroCreate<byte> 16
    for i in 1..n do Array.fill words ((i-1) % 4 * 4) 4 (byte i)
    words

let await label (transport: Protocol.ITransport) serial =
    match transport.Wait(serial, 5UL * second) with
    | Some completion -> completion
    | Option.None -> failwithf "%s: serial %d timed out" label serial

/// Dispose must finish a full ring that nobody is waiting on.
let ringDrain () =
    let capacity = 3
    use connection = connect ()
    use entered = new ManualResetEventSlim(false)
    use gate = new ManualResetEventSlim(false)
    use ring = new Transport.Ring(capacity, (fun b -> gated connection entered gate b))
    let transport = ring :> Protocol.ITransport
    let dispose () = (ring :> IDisposable).Dispose()
    let next = make (capacity + 1)
    // A full ring reports QueueFull until disposal begins, then a permanent error.
    let refused () =
        match transport.Push next with
        | Error Protocol.QueueFull -> false
        | Error _ -> true
        | Ok () -> failwith "Full or disposed ring accepted a batch"
    let disposer = Thread(ThreadStart dispose, IsBackground = true)
    try
        for n in 1..capacity do transport.Push(make n) |> unwrap (sprintf "fill %d" n)
        ensure "Worker never started the full ring" (entered.Wait gateLimit)
        ensure "Ring is not full" (not (refused ()))
        disposer.Start()
        ensure "Dispose never began" (SpinWait.SpinUntil(Func<bool>(refused), gateLimit))
        ensure "Dispose returned before draining" disposer.IsAlive
    finally
        gate.Set()
    ensure "Dispose never joined the worker" (disposer.Join gateLimit)
    // The next serial is accepted only if every queued batch really executed.
    connection.Execute(batch next.Serial [| Cmd.ReadBuffer(buffer 1UL, 0UL, 16) |] [||])
    |> expectBytes "drained writes" next.Serial (contents capacity)
    ensure "Push after Dispose is retryable" (refused ())
    dispose ()
    ensure "Push after second Dispose is retryable" (refused ())

/// A malformed batch fails its own ring's completion and nothing else.
let ringFailure () =
    use brokenConnection = connect ()
    use healthyConnection = connect ()
    use brokenRing = new Transport.Ring(1, brokenConnection.Execute)
    use healthyRing = new Transport.Ring(1, healthyConnection.Execute)
    let broken = brokenRing :> Protocol.ITransport
    let healthy = healthyRing :> Protocol.ITransport
    let step n =
        healthy.Push(make n) |> unwrap (sprintf "healthy push %d" n)
        await "healthy ring" healthy (uint64 n) |> expectBytes "healthy ring" (uint64 n) (contents n)
    let malformed = batch 1UL [| Cmd.WaitIdle |] [||]
    malformed.Commands.[0] <- 0uy // magic
    step 1
    broken.Push malformed |> unwrap "malformed push"
    let completion = await "malformed batch" broken 1UL
    ensure "Malformed batch: wrong completion serial" (completion.Serial = 1UL)
    expectError "malformed batch" completion
    step 2

let ring () =
    use connection = connect ()
    use entered = new ManualResetEventSlim(false)
    use gate = new ManualResetEventSlim(false)
    use ring = new Transport.Ring(2, (fun b -> gated connection entered gate b))
    let transport = ring :> Protocol.ITransport
    let last = 9
    // Once published, a batch must be unaffected by the caller reusing its arrays.
    let publish (b: Protocol.Batch) =
        transport.Push b |> unwrap (sprintf "push %d" b.Serial)
        Array.fill b.Commands 0 b.Commands.Length 0xffuy
        Array.fill b.Grants.[0] 0 b.Grants.[0].Length 0xeeuy
        b.Grants.[0] <- [||]
    let consume n =
        await "ordered ring" transport (uint64 n) |> expectBytes (sprintf "batch %d" n) (uint64 n) (contents n)
    let third = make 3
    try
        publish (make 1)
        ensure "Worker never started batch 1" (entered.Wait gateLimit)
        publish (make 2)
        match transport.Push third with
        | Error Protocol.QueueFull -> ()
        | outcome -> failwithf "Push to a full ring: %A" outcome
        for timeout in [0UL; 1_000_000UL] do
            ensure "Blocked batch completed" (transport.Wait(1UL, timeout)).IsNone
    finally
        gate.Set()
    consume 1
    publish third // the rejected batch is intact and can be retried
    for n in 2..last do
        consume n
        if n + 2 <= last then publish (make (n + 2))
    ringDrain ()
    ringFailure ()
    printfn "PASS: ring capacity, order, timeout, immutability, drain and failure isolation"

// --- client -------------------------------------------------------------------

/// Submits past a capacity-one ring must drain and retry without an explicit wait.
let clientBackpressure () =
    use connection = connect ()
    use entered = new ManualResetEventSlim(false)
    use gate = new ManualResetEventSlim(false)
    use ring = new Transport.Ring(1, (fun b -> gated connection entered gate b))
    let inner = ring :> Protocol.ITransport
    // Batch 1 is held until the client has actually met QueueFull.
    let transport =
        { new Protocol.ITransport with
            member _.Push b =
                let outcome = inner.Push b
                match outcome with
                | Error Protocol.QueueFull -> gate.Set()
                | _ -> ()
                outcome
            member _.Wait(serial, timeout) = inner.Wait(serial, timeout) }
    use client = Client.create transport
    let count,size = 4,16
    let allocate label length =
        client.CreateBuffer { Size=uint64 length; Usage=BufferUsage.CopySrc ||| BufferUsage.CopyDst; Label=label }
    let source,target = allocate "source" size,allocate "target" (count * size)
    // Every submit reuses the source, so each copy must see only its own write.
    let chunk i = Array.init size (fun at -> byte (i * size + at + 1))
    let fences =
        [| for i in 0..count-1 do
               client.WriteBuffer(source, 0UL, chunk i)
               let encoder = client.CreateCommandEncoder()
               encoder.CopyBufferToBuffer(source, 0UL, target, uint64 (i * size), uint64 size)
               yield client.Submit [|encoder.Finish()|] |]
    ensure "Client never met a full queue" gate.IsSet
    let output = Array.zeroCreate<byte> (count * size)
    client.ReadBuffer(target, 0UL, output)
    ensure "Retried submits lost or reordered a copy" (output = Array.collect chunk [|0..count-1|])
    ensure "Fence handles do not increase"
        (fences |> Array.pairwise |> Array.forall (fun (earlier, later) -> earlier.Id < later.Id))
    for fence in fences do
        ensure (sprintf "Fence %d is not signalled" fence.Id) (client.WaitFence(fence, 0UL))

/// Fence handles are client-scoped: equal ordinals on two clients must not be confused.
let foreignFence (client: IGpuDevice) (fence: GpuFence) =
    use connection = connect ()
    use ring = new Transport.Ring(2, connection.Execute)
    use other = Client.create (ring :> Protocol.ITransport)
    // Like fence, this is its client's first submission.
    let foreign = other.Submit [|other.CreateCommandEncoder().Finish()|]
    ensure "Clients share a fence handle" (foreign.Id <> fence.Id)
    let reject label (device: IGpuDevice) (handle: GpuFence) =
        let rejected =
            try
                device.WaitFence(handle, 0UL) |> ignore
                false
            with :? InvalidOperationException -> true
        ensure (label + " accepted a foreign fence") rejected
    reject "Client" client foreign
    reject "Other client" other fence
    // Rejection must leave the device usable.
    ensure "Other client's own fence timed out" (other.WaitFence(foreign, 5UL * second))

let client () =
    use connection = connect ()
    use entered = new ManualResetEventSlim(false)
    use gate = new ManualResetEventSlim(false)
    let firstSerial = ref 0UL
    // Written before entered is set, so it is safe to read after entered.Wait.
    let execute (b: Protocol.Batch) =
        if not entered.IsSet then firstSerial.Value <- b.Serial
        gated connection entered gate b
    use ring = new Transport.Ring(2, execute)
    use client = Client.create (ring :> Protocol.ITransport)
    let input = Array.init 64 byte
    let expected = Array.copy input
    let allocate label =
        client.CreateBuffer { Size=64UL; Usage=BufferUsage.CopySrc ||| BufferUsage.CopyDst; Label=label }
    let source,target = allocate "source",allocate "target"
    client.WriteBuffer(source, 0UL, input)
    Array.fill input 0 input.Length 0xffuy // recorded, not yet published
    let encoder = client.CreateCommandEncoder()
    encoder.CopyBufferToBuffer(source, 0UL, target, 0UL, 64UL)
    let commands = encoder.Finish()
    let fence =
        try
            let fence = client.Submit [|commands|]
            ensure "Submit did not publish its batch" (entered.Wait gateLimit)
            ensure "First published batch serial is not 1" (firstSerial.Value = 1UL)
            ensure "Fence signalled before execution" (not (client.WaitFence(fence, 0UL)))
            // Both follow the submitted copy, so neither may affect the target.
            client.WriteBuffer(source, 0UL, input)
            client.DestroyBuffer source
            fence
        finally
            gate.Set()
    ensure "Fence timed out after release" (client.WaitFence(fence, 5UL * second))
    foreignFence client fence
    let output = Array.zeroCreate<byte> 64
    client.ReadBuffer(target, 0UL, output)
    ensure "Copy observed a later write or caller mutation" (output = expected)
    ensure "Retired fence is no longer signalled" (client.WaitFence(fence, 0UL))
    client.DestroyBuffer target
    client.WaitIdle()
    clientBackpressure ()
    printfn "PASS: deferred client ordering and backpressure"

wire ()
provider ()
ring ()
client ()
rendering ()
