// dotnet fsi tests/RenderService.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs" "../src/Core/ColorPass.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "ColorPassFixture.fs"
#load "../src/Render/Protocol.fs" "../src/Render/Codec.fs" "../src/Render/Client.fs" "../src/Render/Provider.fs" "../src/Render/Service.fs"

open System
open System.Collections.Generic
open System.Threading
open Rbt.Gpu
open Rbt.Gpu.Device
open Rbt.Gpu.Render

// Device.CullMode.None shadows Option.None, so options are always qualified here.
type Cmd = Protocol.Command

let limit = TimeSpan.FromSeconds 10.
let ensure label condition = if not condition then failwith label
let unwrap label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

let software () = Software.SoftwareDevice.create () |> unwrap "software device"
let session device = new Service.Session(device, Option.None)
let dispose (s: Service.Session) = (s :> IDisposable).Dispose()

let batch commands grants : Protocol.Batch =
    { Serial = 1UL; Commands = Codec.encode commands |> unwrap "commands"; Grants = grants }
let frame commands grants present = Service.encode (batch commands grants) present |> unwrap "frame"
let submit (s: Service.Session) serial (bytes: byte[]) = s.Submit(serial, bytes, bytes.Length)

let expect label (expected: Service.Output) (actual: Result<Service.Output, string>) =
    match actual with
    | Ok output when output = expected -> ()
    | _ -> failwithf "%s: expected %A, got %A" label expected actual
let refuse label (actual: Result<'a, string>) =
    match actual with
    | Error _ -> ()
    | Ok _ -> failwithf "%s: accepted" label
let isDisposed (device: IGpuDevice) =
    try
        device.WaitIdle()
        false
    with :? ObjectDisposedException -> true

let buffer id : GpuBuffer = { Id = id }
let texture id : GpuTexture = { Id = id }
let createBuffer id size =
    Cmd.CreateBuffer(buffer id, { Size = size; Usage = BufferUsage.CopySrc ||| BufferUsage.CopyDst; Label = "service" })
let read length = Cmd.ReadBuffer(buffer 1UL, 0UL, length)
let presentable = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc ||| TextureUsage.CopyDst
let createTexture id format usage =
    Cmd.CreateTexture(
        texture id,
        { Width = 3u; Height = 2u; DepthOrArrayLayers = 1u; MipLevelCount = 1u; Dimension = D2
          Format = format; Usage = usage; Label = "service" })
let idle = frame [| Cmd.WaitIdle |] [||] 0u

// --- envelope -----------------------------------------------------------------

let word (bytes: byte[]) offset = BitConverter.ToUInt32(bytes, offset)
let patch offset (value: uint32) (bytes: byte[]) =
    let copy = Array.copy bytes
    Buffer.BlockCopy(BitConverter.GetBytes value, 0, copy, offset, 4)
    copy

let grants = [| [| 1uy; 2uy; 3uy; 4uy |]; [||]; [| 5uy; 6uy; 7uy |] |]
let uploads =
    [| createBuffer 1UL 8UL
       Cmd.WriteBuffer(buffer 1UL, 0UL, 0)
       Cmd.WriteBuffer(buffer 1UL, 0UL, 1)
       Cmd.WriteBuffer(buffer 1UL, 4UL, 2)
       read 8 |]

let envelope () =
    let source = batch uploads grants
    let good = Service.encode source 7u |> unwrap "encode"
    let commandBytes = source.Commands.Length
    let content = 28 + commandBytes + 7
    ensure "Wrong header"
        ([ for at in 0 .. 4 .. 24 -> word good at ] = [ 0x31444e52u; uint32 commandBytes; 3u; 7u; 4u; 0u; 3u ])
    ensure "Wrong length" (good.Length = (content + 3) / 4 * 4)
    ensure "Payload is not contiguous"
        (good.[28 .. content - 1] = Array.concat [ source.Commands; [| 1uy .. 7uy |] ])

    // A frame may sit at the start of a larger reusable buffer.
    let ring = Array.append good [| 0xffuy; 0xffuy; 0xffuy; 0xffuy |]
    let struct (decoded, present) = Service.decode 9UL ring good.Length |> unwrap "decode"
    Array.fill ring 0 ring.Length 0xeeuy
    ensure "Round trip changed the batch"
        (decoded.Serial = 9UL && decoded.Commands = source.Commands && decoded.Grants = grants && present = 7UL)

    let reject label (bytes: byte[]) length = Service.decode 1UL bytes length |> refuse label
    for length in 0 .. good.Length - 1 do reject (sprintf "truncated to %d" length) good length
    reject "null" null 0
    reject "negative length" good (-1)
    reject "length past the array" good (good.Length + 4)
    reject "trailing word" (Array.append good (Array.zeroCreate 4)) (good.Length + 4)
    for offset, values in
        [ 0, [ 0u; 0x31444e53u ]
          4, [ 0u; uint32 commandBytes + 4u; uint32 Protocol.MaxCommandBytes + 1u; UInt32.MaxValue ]
          8, [ 0u; 2u; 4u; uint32 Protocol.MaxGrants + 1u; UInt32.MaxValue ]
          16, [ 0u; 8u; uint32 Protocol.MaxGrantBytes + 1u; UInt32.MaxValue ] ] do
        for value in values do
            reject (sprintf "word %d = %u" offset value) (patch offset value good) good.Length

    // The idle stream is 14 bytes, so its frame ends in two padding bytes.
    for at in 1 .. 2 do
        let dirty = Array.copy idle
        dirty.[dirty.Length - at] <- 1uy
        reject "nonzero padding" dirty dirty.Length

    let half = Array.zeroCreate<byte> (Protocol.MaxGrantBytes / 2 + 1)
    for label, bad in
        [ "too many grants", { source with Protocol.Grants = Array.create (Protocol.MaxGrants + 1) [||] }
          "aggregate grants", { source with Protocol.Grants = [| half; half |] }
          "null grant", { source with Protocol.Grants = [| null |] }
          "null grants", { source with Protocol.Grants = null }
          "null commands", { source with Protocol.Commands = null }
          "large commands", { source with Protocol.Commands = Array.zeroCreate (Protocol.MaxCommandBytes + 1) } ] do
        Service.encode bad 0u |> refuse label
    printfn "PASS: envelope"

let wideEnvelope () =
    let source = batch uploads grants
    let short = Service.encode source 7u |> unwrap "short"
    for id in [ 0u; 7u; UInt32.MaxValue ] do
        ensure "Small id is not canonical"
            (Service.encode64 source (uint64 id) = Service.encode source id)

    let id = 0x0000010000000007UL
    let good = Service.encode64 source id |> unwrap "encode64"
    let commandBytes = source.Commands.Length
    let content = 32 + commandBytes + 7
    let header = [ for at in 0 .. 4 .. 28 -> word good at ]
    ensure "Wrong wide header"
        (header = [ 0x31444e52u; uint32 commandBytes; 0x80000003u; 7u; 0x100u; 4u; 0u; 3u ])
    ensure "Wrong wide length" (good.Length = (content + 3) / 4 * 4)
    ensure "Wide payload differs" (good.[32 .. content - 1] = short.[28 .. content - 5])
    for id in [ id; 1UL <<< 32; UInt64.MaxValue ] do
        let bytes = Service.encode64 source id |> unwrap "encode64"
        let struct (decoded, present) = Service.decode 9UL bytes bytes.Length |> unwrap "wide decode"
        ensure "Wide round trip changed the batch"
            (decoded.Commands = source.Commands && decoded.Grants = grants && present = id)

    let reject label (bytes: byte[]) length = Service.decode 1UL bytes length |> refuse label
    for length in 0 .. good.Length - 1 do reject (sprintf "wide truncated to %d" length) good length
    reject "redundant high half" (patch 16 0u good) good.Length
    reject "wide flag cleared" (patch 8 3u good) good.Length
    reject "wide flag without a high half" (patch 8 0x80000003u short) short.Length
    reject "too many wide grants" (patch 8 (0x80000000u ||| uint32 (Protocol.MaxGrants + 1)) good) good.Length
    // The header ends exactly where the high half should start.
    reject "missing high half" (Array.sub (patch 8 0x80000000u idle) 0 16) 16

    let device = software ()
    use s = session device
    submit s 1UL (patch 16 0u good) |> refuse "redundant high half in a session"
    ensure "Malformed extension left the device alive" (isDisposed device)
    printfn "PASS: 64-bit present ids"

// --- sessions -----------------------------------------------------------------

let sessions () =
    use first = session (software ())
    use second = session (software ())
    submit first 1UL (frame uploads grants 0u) |> expect "multiple grants" (Service.Bytes [| 1uy; 2uy; 3uy; 4uy; 5uy; 6uy; 7uy; 0uy |])

    // The same client handle names a different resource in each session.
    let other = [| 9uy; 8uy; 7uy; 6uy |]
    let small = [| createBuffer 1UL 4UL; Cmd.WriteBuffer(buffer 1UL, 0UL, 0); read 4 |]
    submit second 1UL (frame small [| other |] 0u) |> expect "second session" (Service.Bytes other)
    submit first 2UL (frame [| read 4 |] [||] 0u) |> expect "isolated contents" (Service.Bytes [| 1uy .. 4uy |])
    submit second 2UL (frame [| createBuffer 2UL 4UL |] [||] 0u) |> expect "no output" Service.Done
    submit first 3UL (frame [| Cmd.DestroyBuffer(buffer 2UL) |] [||] 0u) |> refuse "handle from another session"
    submit second 3UL (frame [| read 4 |] [||] 0u) |> expect "survives a neighbour's failure" (Service.Bytes other)

    // Every failure is terminal and releases the device.
    let terminal label prepare serial (bytes: byte[]) =
        let device = software ()
        use s = session device
        for n in 1UL .. prepare do submit s n idle |> expect label Service.Done
        submit s serial bytes |> refuse label
        ensure (label + ": device is still alive") (isDisposed device)
        submit s (prepare + 1UL) idle |> refuse (label + ": session reopened")
    terminal "serial zero" 0UL 0UL idle
    terminal "first serial is not 1" 0UL 2UL idle
    terminal "skipped serial" 1UL 3UL idle
    terminal "replayed serial" 2UL 2UL idle
    terminal "malformed frame" 0UL 1UL (patch 0 0u idle)
    terminal "malformed commands" 0UL 1UL (patch 16 0u idle)
    terminal "unused grant" 0UL 1UL (frame [| Cmd.WaitIdle |] [| [| 1uy |] |] 0u)
    printfn "PASS: isolation, ordering and terminal failures"

// --- live memory quota --------------------------------------------------------

let limited limit =
    let device = software ()
    device, new Service.Session(device, Option.None, maxLiveBytes = limit)

/// What the provider charges for createBuffer: contents, descriptor and label.
let bufferCost size = size + 256UL + 2UL * uint64 "service".Length

let nearest compare : SamplerDescriptor =
    { AddressModeU = ClampToEdge; AddressModeV = ClampToEdge; AddressModeW = ClampToEdge
      MagFilter = Nearest; MinFilter = Nearest; MipmapFilter = Nearest
      MaxAnisotropy = 1.f; Compare = compare }

let overQuota label (actual: Result<Service.Output, string>) =
    match actual with
    | Error "Resource memory limit exceeded" -> ()
    | _ -> failwithf "%s: expected a quota error, got %A" label actual

let quotaRange () =
    for limit in [ 0UL; 2147483649UL; UInt64.MaxValue ] do
        use device = software ()
        let rejected =
            try
                dispose (new Service.Session(device, Option.None, maxLiveBytes = limit))
                false
            with :? ArgumentOutOfRangeException -> true
        ensure (sprintf "Quota %d was accepted" limit) rejected
        ensure "Rejected quota disposed the caller's device" (not (isDisposed device))
    for limit in [ 1UL; 2147483648UL ] do
        let _, s = limited limit
        use s = s
        submit s 1UL idle |> expect "quota at the edge of its range" Service.Done
    // Metadata alone is over the quota, so a careless subtraction would wrap.
    let device, s = limited 1UL
    use s = s
    submit s 1UL (frame [| createBuffer 1UL 4UL |] [||] 0u) |> overQuota "metadata over the whole quota"
    ensure "Quota failure left the device alive" (isDisposed device)

let quotaResources () =
    let create id = createBuffer id 1024UL
    let run (s: Service.Session) serial commands = submit s serial (frame commands [||] 0u)

    // Exactly two buffers fit, however they are spread over submissions.
    let device, s = limited (2UL * bufferCost 1024UL)
    use s = s
    run s 1UL [| create 1UL |] |> expect "first buffer" Service.Done
    run s 2UL [| create 2UL |] |> expect "quota filled exactly" Service.Done
    run s 3UL [| Cmd.DestroyBuffer(buffer 1UL); create 3UL |] |> expect "reuse in one batch" Service.Done
    run s 4UL [| Cmd.DestroyBuffer(buffer 2UL) |] |> expect "destroy" Service.Done
    run s 5UL [| create 4UL |] |> expect "reuse in a later batch" Service.Done
    run s 6UL [| Cmd.CreateSampler({ Id = 5UL }, nearest Option.None) |] |> overQuota "metadata over a full quota"
    ensure "Quota failure left the device alive" (isDisposed device)
    run s 7UL [| Cmd.WaitIdle |] |> refuse "session reopened after a quota failure"

    let _, short = limited (2UL * bufferCost 1024UL - 1UL)
    use short = short
    run short 1UL [| create 1UL |] |> expect "buffer below the quota" Service.Done
    run short 2UL [| create 2UL |] |> overQuota "one byte over across submissions"

    // The backend refuses this sampler, but planning accepts it. With enough quota the
    // backend's error surfaces; over quota, the batch must fail before reaching it.
    let batch = [| Cmd.CreateSampler({ Id = 1UL }, nearest (Some Less)); create 2UL |]
    use roomy = session (software ())
    match run roomy 1UL batch with
    | Error message when message.Contains "samplers are unsupported" -> ()
    | other -> failwithf "Expected a backend error, got %A" other
    let _, tight = limited 1024UL
    use tight = tight
    run tight 1UL batch |> overQuota "rejected before execution"

let quotaReferences () =
    let run (s: Service.Session) serial commands = submit s serial (frame commands [||] 0u)
    let view id : GpuTextureView = { Id = id }
    let pair id =
        [| createTexture id BGRA8Unorm presentable
           Cmd.CreateTextureView(
               view (id + 1UL), texture id,
               { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u }) |]
    // One 3x2 texture with its view.
    let quota = bufferCost 24UL + 256UL
    let retained () =
        let _, s = limited quota
        run s 1UL (pair 1UL) |> expect "texture and view" Service.Done
        run s 2UL [| Cmd.DestroyTexture(texture 1UL) |] |> expect "destroy viewed texture" Service.Done
        s
    use held = retained ()
    run held 3UL [| createTexture 3UL BGRA8Unorm presentable |] |> overQuota "view retains its texture"
    use freed = retained ()
    run freed 3UL [| Cmd.DestroyTextureView(view 2UL) |] |> expect "destroy view" Service.Done
    run freed 4UL (pair 3UL) |> expect "reuse after the last reference" Service.Done

let quotaRecordings () =
    let run (s: Service.Session) serial commands = submit s serial (frame commands [||] 0u)
    let commandBuffer id : GpuCommandBuffer = { Id = id }

    // Recordings that are never submitted accumulate until the quota stops them.
    let _, hoarder = limited 4096UL
    use hoarder = hoarder
    let mutable accepted = 0UL
    let mutable last = run hoarder 1UL [| Cmd.BeginEncoder; Cmd.Finish(commandBuffer 1UL) |]
    while (match last with Ok _ -> true | Error _ -> false) && accepted < 100UL do
        accepted <- accepted + 1UL
        let next = accepted + 1UL
        last <- run hoarder next [| Cmd.BeginEncoder; Cmd.Finish(commandBuffer next) |]
    last |> overQuota "unsubmitted recordings"
    ensure "Quota allowed no recordings" (accepted > 0UL)

    // Submitted ones are refunded.
    let _, steady = limited 4096UL
    use steady = steady
    for n in 1UL .. 100UL do
        run steady n [| Cmd.BeginEncoder; Cmd.Finish(commandBuffer n); Cmd.Submit [| commandBuffer n |] |]
        |> expect "submitted recording" Service.Done

    // A destroyed buffer stays charged while a recording still uses it.
    let recorded () =
        let _, s = limited 3000UL
        run s 1UL
            [| createBuffer 1UL 1024UL
               Cmd.BeginEncoder
               Cmd.CopyBufferToBuffer(buffer 1UL, 0UL, buffer 1UL, 512UL, 4UL)
               Cmd.Finish(commandBuffer 2UL) |]
        |> expect "record a copy" Service.Done
        run s 2UL [| Cmd.DestroyBuffer(buffer 1UL) |] |> expect "destroy recorded buffer" Service.Done
        s
    use held = recorded ()
    run held 3UL [| createBuffer 3UL 1024UL |] |> overQuota "recording retains its buffer"
    use freed = recorded ()
    run freed 3UL [| Cmd.Submit [| commandBuffer 2UL |] |] |> expect "submit recording" Service.Done
    run freed 4UL [| createBuffer 3UL 1024UL |] |> expect "reuse after completion" Service.Done

let quotaIsolation () =
    let quota = bufferCost 1024UL
    let firstDevice, first = limited quota
    use first = first
    let secondDevice, second = limited quota
    use second = second
    let data = [| 1uy; 2uy; 3uy; 4uy |]
    let fill = frame [| createBuffer 1UL 1024UL; Cmd.WriteBuffer(buffer 1UL, 0UL, 0) |] [| data |] 0u
    submit first 1UL fill |> expect "first session fills its quota" Service.Done
    submit second 1UL fill |> expect "second session has its own quota" Service.Done
    submit first 2UL (frame [| createBuffer 2UL 4UL |] [||] 0u) |> overQuota "first session over quota"
    ensure "Quota failure left its device alive" (isDisposed firstDevice)
    ensure "Quota failure disposed a neighbour" (not (isDisposed secondDevice))
    submit second 2UL (frame [| read 4 |] [||] 0u) |> expect "neighbour keeps its contents" (Service.Bytes data)
    submit second 3UL (frame [| Cmd.DestroyBuffer(buffer 1UL); createBuffer 2UL 1024UL |] [||] 0u)
    |> expect "neighbour reuses its quota" Service.Done

/// A matrix product is charged for the expansion a backend may retain, including the
/// operands of its splats, so sending it unexpanded cannot fit a smaller quota.
let quotaMatrix () =
    let vec4 = Gpu.Ir.Ty.Vec(Gpu.Ir.ScalarTy.F32, 4)
    let semantic: Gpu.Ir.Kernel =
        { Name = "m"; Stage = Gpu.Ir.Stage.Vertex; Inputs = [ { Index = 0; Ty = vec4; Name = "p" } ]
          Outputs = []; Uniforms = []; Buffers = []; Textures = []; NextId = 2; SharedBytes = 0
          Body =
            { Instrs =
                [ Gpu.Ir.Instr.LoadInput(0, vec4, 0)
                  Gpu.Ir.Instr.MatrixTimesVector(1, vec4, [ 0; 0; 0; 0 ], 0)
                  Gpu.Ir.Instr.StoreBuiltin(Gpu.Ir.Builtin.Position, 1)
                  Gpu.Ir.Instr.Return ] } }
    for label, kernel in [ "semantic", semantic; "lowered", Gpu.Ir.Lower.matrixProducts semantic ] do
        let create = frame [| Cmd.CreateShaderModule({ Id = 1UL }, { Source = IrKernel kernel; Label = "m" }) |] [||] 0u
        let _, tight = limited 4608UL
        use tight = tight
        submit tight 1UL create |> overQuota (label + " matrix over quota")
        let _, roomy = limited 8192UL
        use roomy = roomy
        submit roomy 1UL create |> expect (label + " matrix within quota") Service.Done

    // The largest permitted NextId leaves no room for the 14 ids of the expansion. The
    // backend would refuse the sampler, so this error also shows that nothing was executed.
    let exhausted = { semantic with NextId = 1048576 }
    let commands =
        [| Cmd.CreateSampler({ Id = 1UL }, nearest (Some Less))
           Cmd.CreateShaderModule({ Id = 2UL }, { Source = IrKernel exhausted; Label = "m" }) |]
    use full = session (software ())
    match submit full 1UL (frame commands [||] 0u) with
    | Error "Invalid shader value count" -> ()
    | other -> failwithf "Expected a value count error, got %A" other

let quotas () =
    quotaRange ()
    quotaResources ()
    quotaReferences ()
    quotaRecordings ()
    quotaIsolation ()
    quotaMatrix ()
    printfn "PASS: live memory quotas"

// --- cube textures ------------------------------------------------------------

let cubeDescriptor: TextureDescriptor =
    { Width = 4u; Height = 4u; DepthOrArrayLayers = 6u; MipLevelCount = 1u; Dimension = TextureDimension.Cube
      Format = BGRA8Unorm; Usage = TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label = "" }
let fullCube: TextureViewDescriptor =
    { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 6u }
let cubePair id =
    [| Cmd.CreateTexture(texture id, cubeDescriptor)
       Cmd.CreateTextureView({ Id = id + 1UL }, texture id, fullCube) |]

let cubePolicy () =
    let cube, flat = texture 2UL, texture 5UL
    let setup = cubePair 2UL
    // Two 8-byte rows, 11 bytes apart from byte 1, end exactly at byte 20.
    let region n = Array.init 20 (fun at -> byte (20 * n + at))
    let regions count = Array.init count region
    let write layer grant = Cmd.WriteTextureLayer(cube, layer, grant, 1UL, 11u, 1u, 1u, 2u, 2u)
    let writeBuffer grant = Cmd.WriteBuffer(buffer 4UL, 0UL, grant)
    let createFlat =
        Cmd.CreateTexture(flat, { cubeDescriptor with Dimension = D2; DepthOrArrayLayers = 1u })
    let faces = Array.append setup (Array.init 6 (fun face -> write (uint32 face) face))

    use s = session (software ())
    submit s 1UL (frame faces (regions 6) 0u) |> expect "six faces" Service.Done
    // Grant indices restart with each batch. The two regions share texel (2,2).
    let overlapping = [| write 0u 0; Cmd.WriteTextureLayer(cube, 0u, 1, 1UL, 11u, 2u, 2u, 2u, 2u) |]
    submit s 2UL (frame overlapping (regions 2) 0u) |> expect "overlapping updates" Service.Done
    let mixed =
        [| createBuffer 4UL 32UL; createFlat
           writeBuffer 0; write 5u 1; Cmd.WriteTexture(flat, 2, 8u, 2u, 2u); write 5u 3 |]
    submit s 3UL (frame mixed (regions 4) 0u) |> expect "layer and legacy writes" Service.Done

    // Planning accepts this sampler but the backend refuses it. As the first command, it
    // fails any batch that starts executing, so another error means nothing was executed.
    let attempt commands grants check =
        let device = software ()
        use s = session device
        let commands = Array.append [| Cmd.CreateSampler({ Id = 1UL }, nearest (Some Less)) |] commands
        check (submit s 1UL (frame commands grants 0u))
        ensure "Failed cube batch left the device alive" (isDisposed device)
    let reachedBackend (message: string) = message.Contains "samplers are unsupported"
    attempt faces (regions 6) (function
        | Error message when reachedBackend message -> ()
        | other -> failwithf "Valid cube batch: expected a backend error, got %A" other)
    let reject label commands grants =
        attempt commands grants (function
            | Error message when not (reachedBackend message) -> ()
            | other -> failwithf "%s: expected a planning error, got %A" label other)

    let sampled, copied = TextureUsage.TextureBinding, TextureUsage.CopyDst
    for label, bad in
        [ "not square", { cubeDescriptor with Height = 3u }
          "zero extent", { cubeDescriptor with Width = 0u; Height = 0u }
          "two mips", { cubeDescriptor with MipLevelCount = 2u }
          "no mips", { cubeDescriptor with MipLevelCount = 0u }
          "one layer", { cubeDescriptor with DepthOrArrayLayers = 1u }
          "five layers", { cubeDescriptor with DepthOrArrayLayers = 5u }
          "cube array", { cubeDescriptor with DepthOrArrayLayers = 12u }
          "sRGB", { cubeDescriptor with Format = BGRA8UnormSrgb }
          "one channel", { cubeDescriptor with Format = R8Unorm }
          "depth", { cubeDescriptor with Format = Depth32Float }
          "not sampled", { cubeDescriptor with Usage = copied }
          "not writable", { cubeDescriptor with Usage = sampled }
          "copy source", { cubeDescriptor with Usage = sampled ||| copied ||| TextureUsage.CopySrc }
          "render target", { cubeDescriptor with Usage = sampled ||| copied ||| TextureUsage.RenderAttachment } ] do
        reject ("cube texture: " + label) [| Cmd.CreateTexture(cube, bad) |] [||]

    for first, count in [ 0u, 1u; 0u, 5u; 1u, 5u; 5u, 1u; 0u, 7u ] do
        let view = { fullCube with BaseArrayLayer = first; ArrayLayerCount = count }
        reject (sprintf "cube view of %d layers from %d" count first)
            [| setup.[0]; Cmd.CreateTextureView({ Id = 3UL }, cube, view) |] [||]

    // Each case differs from the accepted write in one respect.
    let top = UInt32.MaxValue
    for label, layer, offset, pitch, (x, y, w, h) in
        [ "layer 6", 6u, 1UL, 11u, (1u, 1u, 2u, 2u)
          "largest layer", top, 1UL, 11u, (1u, 1u, 2u, 2u)
          "past the right edge", 0u, 1UL, 11u, (3u, 1u, 2u, 2u)
          "past the bottom edge", 0u, 1UL, 11u, (1u, 3u, 2u, 2u)
          "wrapping x", 0u, 1UL, 11u, (top, 1u, 2u, 2u)
          "wrapping y", 0u, 1UL, 11u, (1u, top, 2u, 2u)
          "no width", 0u, 1UL, 11u, (1u, 1u, 0u, 2u)
          "no height", 0u, 1UL, 11u, (1u, 1u, 2u, 0u)
          "pitch below the row", 0u, 1UL, 7u, (1u, 1u, 2u, 2u)
          "source one byte late", 0u, 2UL, 11u, (1u, 1u, 2u, 2u)
          "largest offset", 0u, UInt64.MaxValue, 11u, (1u, 1u, 2u, 2u)
          // Adding the 19 source bytes wraps this to zero.
          "wrapping offset", 0u, UInt64.MaxValue - 18UL, 11u, (1u, 1u, 2u, 2u)
          // Truncated to 32 bits, this would be the valid offset 1.
          "high offset bits", 0u, 0x100000001UL, 11u, (1u, 1u, 2u, 2u) ] do
        reject ("cube write: " + label)
            (Array.append setup [| Cmd.WriteTextureLayer(cube, layer, 0, offset, pitch, x, y, w, h) |]) (regions 1)
    reject "last row one byte short" (Array.append setup [| write 0u 0 |]) [| (region 0).[.. 18] |]
    reject "layer write to a 2D texture"
        [| createFlat; Cmd.WriteTextureLayer(flat, 0u, 0, 1UL, 11u, 1u, 1u, 2u, 2u) |] (regions 1)
    reject "layerless write to a cube"
        (Array.append setup [| Cmd.WriteTexture(cube, 0, 8u, 2u, 2u) |]) (regions 1)

    // Every write consumes exactly one grant, in order, whichever command it is.
    let target = Array.append setup [| createBuffer 4UL 32UL |]
    for label, writes, count in
        [ "adjacent repeat", [| write 0u 0; write 1u 0 |], 1
          "adjacent repeat with a spare grant", [| write 0u 0; write 1u 0 |], 2
          "nonadjacent repeat", [| write 0u 0; write 1u 1; write 2u 0 |], 2
          "skipped grant", [| write 0u 0; write 1u 2 |], 3
          "skipped first grant", [| write 0u 1 |], 2
          "missing grant", [| write 0u 0; write 1u 1 |], 1
          "unused grant", [| write 0u 0 |], 2
          "layer write repeats a buffer write", [| writeBuffer 0; write 0u 0 |], 1
          "buffer write repeats a layer write", [| write 0u 0; writeBuffer 0 |], 1
          "repeat across a buffer write", [| write 0u 0; writeBuffer 1; write 1u 0 |], 2 ] do
        reject ("cube grants: " + label) (Array.append target writes) (regions count)

let cubeQuota () =
    let run (s: Service.Session) serial commands = submit s serial (frame commands [||] 0u)
    // Six 4x4 faces of four-byte texels, then unlabelled texture and view metadata.
    let quota = 384UL + 256UL + 256UL
    let _, short = limited (quota - 1UL)
    use short = short
    run short 1UL (cubePair 1UL) |> overQuota "cube one byte over"
    let retained () =
        let _, s = limited quota
        run s 1UL (cubePair 1UL) |> expect "cube fills the quota" Service.Done
        run s 2UL [| Cmd.DestroyTexture(texture 1UL) |] |> expect "destroy viewed cube" Service.Done
        s
    use held = retained ()
    run held 3UL [| Cmd.CreateTexture(texture 3UL, cubeDescriptor) |] |> overQuota "view retains its cube"
    use freed = retained ()
    run freed 3UL [| Cmd.DestroyTextureView { Id = 2UL } |] |> expect "destroy cube view" Service.Done
    run freed 4UL (cubePair 3UL) |> expect "cube reuses the quota" Service.Done

let cubes () =
    cubePolicy ()
    cubeQuota ()
    printfn "PASS: cube upload policy and quota"

// --- persistent frames --------------------------------------------------------

type Ins = Gpu.Ir.Instr

/// One scene built up over ordered submissions on persistent 800x600 color and
/// depth targets. Each attachment is cleared by its first pass and never again, so
/// every later image depends on contents kept between calls.
let multiframe () =
    let width, height = 800, 600
    let red, green, blue = 0xffff0000u, 0xff00ff00u, 0xff0000ffu
    let yellow, magenta, background = 0xffffff00u, 0xffff00ffu, 0xff102030u
    let view id : GpuTextureView = { Id = id }
    let sampler: GpuSampler = { Id = 10UL }
    let vertexShader: GpuShaderModule = { Id = 11UL }
    let fragmentShader: GpuShaderModule = { Id = 12UL }
    let layout: GpuBindGroupLayout = { Id = 13UL }
    let group id : GpuBindGroup = { Id = id }
    let pipeline id : GpuRenderPipeline = { Id = id }
    // Handles 1 to 5 are resources and 6 to 9 are views of the four textures.
    let vertices = buffer 1UL
    let bands, color, depth, offscreen = texture 2UL, texture 3UL, texture 4UL, texture 5UL
    let bandsView, colorView, depthView, offscreenView = view 6UL, view 7UL, view 8UL, view 9UL
    let bandsGroup, offscreenGroup = group 14UL, group 15UL
    let scenePipeline, offscreenPipeline = pipeline 16UL, pipeline 17UL

    // --- shaders: pass position and uv through, then sample ---
    let vec n = Gpu.Ir.Ty.Vec(Gpu.Ir.ScalarTy.F32, n)
    let input index n name : Gpu.Ir.InputDecl = { Index = index; Ty = vec n; Name = name }
    let output n name : Gpu.Ir.OutputDecl = { Index = 0; Ty = vec n; Name = name }
    let kernel name stage inputs outputs textures instrs : Gpu.Ir.Kernel =
        { Name = name; Stage = stage; Inputs = inputs; Outputs = outputs; Uniforms = []; Buffers = []
          Textures = textures; Body = { Instrs = instrs }; NextId = 2; SharedBytes = 0 }
    let vertexKernel =
        kernel "quad" Gpu.Ir.Stage.Vertex [ input 0 4 "position"; input 1 2 "uv" ] [ output 2 "uv" ] []
            [ Ins.LoadInput(0, vec 4, 0); Ins.LoadInput(1, vec 2, 1)
              Ins.StoreBuiltin(Gpu.Ir.Builtin.Position, 0); Ins.StoreOutput(0, 1); Ins.Return ]
    let image: Gpu.Ir.TextureDecl = { Binding = 0; Name = "image" }
    let fragmentKernel =
        kernel "sample" Gpu.Ir.Stage.Fragment [ input 0 2 "uv" ] [ output 4 "color" ] [ image ]
            [ Ins.LoadInput(0, vec 2, 0); Ins.SampleTexture(1, vec 4, 0, 0); Ins.StoreOutput(0, 1); Ins.Return ]

    // --- vertex data: every quad lies past the first 64 KiB of the buffer ---
    let stride, firstQuad, vertexCount = 24, 2800, 3000
    let quads =
        // z, then u and v at the left/top and right/bottom edges of the viewport
        [| 0.25f, 0.625f, 0.625f, 0.5f, 0.5f // near, yellow band
           0.5f, 0.f, 0.5f, 0.5f, 0.5f // red then green, across the offscreen target
           0.75f, 0.f, 1.f, 0.f, 1.f // far, showing a whole texture
           0.1f, 0.875f, 0.875f, 0.5f, 0.5f // closest, magenta band
           0.5f, 0.125f, 0.125f, 0.5f, 0.5f |] // middle, red band
    let near, span, far, closest, middle = 0, 1, 2, 3, 4
    let vertexData = Array.zeroCreate<byte> (stride * vertexCount)
    let floats =
        [| for z, u0, u1, v0, v1 in quads do
               for right, bottom in [ false, false; true, false; true, true; false, false; true, true; false, true ] do
                   yield if right then 1.f else -1.f
                   yield if bottom then 1.f else -1.f
                   yield z
                   yield 1.f
                   yield if right then u1 else u0
                   yield if bottom then v1 else v0 |]
    ensure "Vertex data is too small to matter" (vertexData.Length > 65536 && stride * firstQuad > 65536)
    Buffer.BlockCopy(floats, 0, vertexData, stride * firstQuad, 4 * floats.Length)

    // Four vertical bands, uploaded as RGBA.
    let bandsWidth, bandsHeight = 160, 120
    let bandsData =
        [| for _ in 1 .. bandsHeight do
               for x in 0 .. bandsWidth - 1 do
                   yield!
                       match x / 40 with
                       | 0 -> [| 255uy; 0uy; 0uy; 255uy |]
                       | 1 -> [| 0uy; 255uy; 0uy; 255uy |]
                       | 2 -> [| 255uy; 255uy; 0uy; 255uy |]
                       | _ -> [| 255uy; 0uy; 255uy; 255uy |] |]

    // --- commands ---
    let createImage handle w h format usage =
        Cmd.CreateTexture(
            handle,
            { Width = uint32 w; Height = uint32 h; DepthOrArrayLayers = 1u; MipLevelCount = 1u; Dimension = D2
              Format = format; Usage = usage; Label = "frame" })
    let createView handle source =
        Cmd.CreateTextureView(
            handle, source,
            { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
    let createShader handle (k: Gpu.Ir.Kernel) =
        Cmd.CreateShaderModule(handle, { Source = IrKernel k; Label = k.Name })
    let createGroup handle source =
        Cmd.CreateBindGroup(
            handle,
            { Layout = layout; Label = "image"
              Entries = [| { Binding = 0u; Resource = CombinedImageSamplerBinding(source, sampler) } |] })
    let createPipeline handle (depthState: DepthStencilState option) =
        let vertexLayout: VertexBufferLayout =
            { ArrayStride = uint64 stride; StepMode = VertexStepMode.Vertex
              Attributes =
                [| { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u }
                   { Format = VertexFormat.Float32x2; Offset = 16UL; ShaderLocation = 1u } |] }
        let target: ColorTargetState = { Format = BGRA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All }
        let desc: RenderPipelineDescriptor =
            { BindGroupLayouts = [| layout |]
              VertexShader = vertexShader; VertexEntryPoint = "main"; VertexBuffers = [| vertexLayout |]
              FragmentShader = Some fragmentShader; FragmentEntryPoint = "main"; Targets = [| target |]
              Primitive = { Topology = TriangleList; FrontFace = CCW; CullMode = CullMode.None }
              DepthStencil = depthState; Label = "quad" }
        Cmd.CreateRenderPipeline(handle, desc)
    let sceneDepth: DepthStencilState = { Format = Depth32Float; DepthWriteEnabled = true; DepthCompare = Less }
    let layoutDesc: BindGroupLayoutDescriptor =
        { Entries = [| { Binding = 0u; Visibility = ShaderStage.Fragment; Type = CombinedImageSampler } |]
          Label = "image" }

    let setup =
        [| Cmd.CreateBuffer(
               vertices,
               { Size = uint64 vertexData.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vertices" })
           createImage bands bandsWidth bandsHeight RGBA8Unorm (TextureUsage.TextureBinding ||| TextureUsage.CopyDst)
           createImage color width height BGRA8Unorm (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc)
           createImage depth width height Depth32Float TextureUsage.RenderAttachment
           createImage offscreen 32 32 BGRA8Unorm (TextureUsage.RenderAttachment ||| TextureUsage.TextureBinding)
           createView bandsView bands
           createView colorView color
           createView depthView depth
           createView offscreenView offscreen
           Cmd.CreateSampler(sampler, nearest Option.None)
           createShader vertexShader vertexKernel
           createShader fragmentShader fragmentKernel
           Cmd.CreateBindGroupLayout(layout, layoutDesc)
           createGroup bandsGroup bandsView
           createGroup offscreenGroup offscreenView
           createPipeline scenePipeline (Some sceneDepth)
           createPipeline offscreenPipeline Option.None
           Cmd.WriteBuffer(vertices, 0UL, 0)
           Cmd.WriteTexture(bands, 1, uint32 (4 * bandsWidth), uint32 bandsWidth, uint32 bandsHeight) |]

    let attach target load (argb: uint32) : RenderPassColorAttachment =
        let channel shift = float32 ((argb >>> shift) &&& 255u) / 255.f
        { View = target; LoadOp = load; StoreOp = Store
          ClearValue = { R = channel 16; G = channel 8; B = channel 0; A = channel 24 } }
    // Each draw is a quad and the viewport it fills.
    let render id sampled (desc: RenderPassDescriptor) state bindings (draws: (int * (int * int * int * int)) list) =
        let commandBuffer: GpuCommandBuffer = { Id = id }
        [| yield Cmd.BeginEncoder
           yield Cmd.PrepareSampledTexture sampled
           yield Cmd.BeginRenderPass desc
           yield Cmd.SetRenderPipeline state
           yield Cmd.SetBindGroup(0u, bindings)
           yield Cmd.SetVertexBuffer(0u, vertices, 0UL)
           for quad, (x, y, w, h) in draws do
               yield Cmd.SetViewport(float32 x, float32 y, float32 w, float32 h, 0.f, 1.f)
               yield Cmd.Draw(6u, 1u, uint32 (firstQuad + 6 * quad), 0u)
           yield Cmd.EndRenderPass
           yield Cmd.Finish commandBuffer
           yield Cmd.Submit [| commandBuffer |] |]
    let scene id load sampled bindings draws =
        let depthAttachment: RenderPassDepthStencilAttachment =
            { View = depthView; DepthLoadOp = load; DepthStoreOp = Store; DepthClearValue = 1.f
              StencilLoadOp = Load; StencilStoreOp = Store; StencilClearValue = 0u }
        let desc: RenderPassDescriptor =
            { ColorAttachments = [| attach colorView load background |]
              DepthStencilAttachment = Some depthAttachment; Label = "scene" }
        render id sampled desc scenePipeline bindings draws

    // --- expected images ---
    let within (left, top, w, h) x y = x >= left && x < left + w && y >= top && y < top + h
    let nearArea, farArea = (100, 100, 16, 16), (92, 92, 32, 32)
    let closestArea, middleArea = (104, 104, 4, 4), (112, 108, 8, 8)
    let initial x y = if within nearArea x y then yellow else background
    let composed x y =
        if within nearArea x y || not (within farArea x y) then initial x y
        elif y - 92 >= 16 then blue
        elif x - 92 < 16 then red
        else green
    let final x y =
        if within closestArea x y then magenta
        elif within middleArea x y && not (within nearArea x y) then red
        else composed x y
    let check label (expected: int -> int -> uint32) (actual: Result<Service.Output, string>) =
        match actual with
        | Ok(Service.Bytes data) ->
            ensure (label + ": wrong image size") (data.Length = 4 * width * height)
            for y in 0 .. height - 1 do
                for x in 0 .. width - 1 do
                    let pixel = word data (4 * (y * width + x))
                    if pixel <> expected x y then
                        failwithf "%s (%d,%d): expected %08x, got %08x" label x y (expected x y) pixel
        | Ok output -> failwithf "%s: expected pixels, got %A" label output
        | Error message -> failwithf "%s: %s" label message

    // The scene keeps about 4.0 MB alive, so this 4 MiB quota has no room for a
    // second copy of either 800x600 attachment.
    let _, s = limited 4194304UL
    use s = s
    submit s 1UL (frame setup [| vertexData; bandsData |] 0u) |> expect "create and upload" Service.Done
    submit s 2UL (frame (scene 20UL Clear bands bandsGroup [ near, nearArea ]) [||] 3u)
    |> check "uploaded vertices and texture" initial

    // Red and green over the top half of the offscreen target; its clear shows below.
    let offscreenDesc: RenderPassDescriptor =
        { ColorAttachments = [| attach offscreenView Clear blue |]; DepthStencilAttachment = Option.None; Label = "offscreen" }
    submit s 3UL (frame (render 21UL bands offscreenDesc offscreenPipeline bandsGroup [ span, (0, 0, 32, 16) ]) [||] 0u)
    |> expect "render to texture" Service.Done
    // The far quad surrounds the near one, which only the loaded depth protects.
    submit s 4UL (frame (scene 22UL Load offscreen offscreenGroup [ far, farArea ]) [||] 3u)
    |> check "sampled render target behind loaded depth" composed

    // Not presented here. The middle quad passes over the far quad's depth but not the near one's.
    submit s 5UL (frame (scene 23UL Load bands bandsGroup [ closest, closestArea; middle, middleArea ]) [||] 0u)
    |> expect "draw without presenting" Service.Done
    let presentOnly = frame [||] [||] 3u
    submit s 6UL presentOnly |> check "present-only batch" final
    submit s 7UL presentOnly |> check "repeated present-only batch" final
    printfn "PASS: persistent 800x600 frames"

/// Packed D24S8 texels hold depth in the low 24 bits and stencil in the high byte.
let depthStencilClears () =
    let view: GpuTextureView = { Id = 2UL }
    let staging = buffer 3UL
    use s = session (software ())
    let setup =
        [| createTexture 1UL Depth24PlusStencil8 (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc)
           Cmd.CreateTextureView(
               view, texture 1UL,
               { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
           createBuffer 3UL 24UL |]
    submit s 1UL (frame setup [||] 0u) |> expect "create D24S8" Service.Done

    let check label serial (depthLoad, depth) (stencilLoad, stencil) texel =
        let attachment: RenderPassDepthStencilAttachment =
            { View = view; DepthLoadOp = depthLoad; DepthStoreOp = Store; DepthClearValue = depth
              StencilLoadOp = stencilLoad; StencilStoreOp = Store; StencilClearValue = stencil }
        let desc: RenderPassDescriptor =
            { ColorAttachments = [||]; DepthStencilAttachment = Some attachment; Label = label }
        let commandBuffer: GpuCommandBuffer = { Id = serial + 2UL }
        let commands =
            [| Cmd.BeginEncoder
               Cmd.BeginRenderPass desc
               Cmd.EndRenderPass
               Cmd.CopyTextureToBuffer(texture 1UL, 0u, 0u, 3u, 2u, staging, 0UL, 12u)
               Cmd.Finish commandBuffer
               Cmd.Submit [| commandBuffer |]
               Cmd.ReadBuffer(staging, 0UL, 24) |]
        submit s serial (frame commands [||] 0u)
        |> expect label (Service.Bytes(Array.concat (Array.create 6 texel)))

    // Loaded aspects carry a different clear value, which must be ignored.
    check "full D24S8 clear" 2UL (Clear, 1.f) (Clear, 0x5au) [| 0xffuy; 0xffuy; 0xffuy; 0x5auy |]
    check "depth-only clear" 3UL (Clear, 0.25f) (Load, 0x33u) [| 0uy; 0uy; 0x40uy; 0x5auy |]
    check "stencil-only clear" 4UL (Load, 1.f) (Clear, 0xa5u) [| 0uy; 0uy; 0x40uy; 0xa5uy |]
    printfn "PASS: D24S8 aspect clears"

// --- presentation -------------------------------------------------------------

// Rows are 12 bytes of pixels, uploaded with a 16 byte pitch.
let pixels = Array.init 24 (fun i -> byte (i + 1))
let pitched =
    Array.concat [ pixels.[0 .. 11]; Array.create 4 0xeeuy; pixels.[12 .. 23]; Array.create 4 0xeeuy ]
let paint format usage =
    [| createTexture 1UL format usage; Cmd.WriteTexture(texture 1UL, 0, 16u, 3u, 2u) |]
let present format usage = frame (paint format usage) [| pitched |] 1u

let softwarePresentation () =
    use s = session (software ())
    submit s 1UL (present BGRA8Unorm presentable) |> expect "BGRA present" (Service.Bytes pixels)
    // Presenting borrows the texture, so the client can keep drawing to it.
    let invert (bytes: byte[]) = bytes |> Array.map (fun b -> 255uy - b)
    submit s 2UL (frame [| Cmd.WriteTexture(texture 1UL, 0, 16u, 3u, 2u) |] [| invert pitched |] 1u)
    |> expect "second present" (Service.Bytes(invert pixels))
    submit s 3UL (frame [| Cmd.DestroyTexture(texture 1UL) |] [||] 0u) |> expect "destroy presented" Service.Done
    submit s 4UL (frame [| Cmd.WaitIdle |] [||] 1u) |> refuse "present of a destroyed texture"

    use swapped = session (software ())
    let bgra = pixels |> Array.chunkBySize 4 |> Array.collect (fun p -> [| p.[2]; p.[1]; p.[0]; p.[3] |])
    submit swapped 1UL (present RGBA8Unorm presentable) |> expect "RGBA present" (Service.Bytes bgra)

    let reject label bytes =
        let device = software ()
        use s = session device
        submit s 1UL bytes |> refuse label
        ensure (label + ": device is still alive") (isDisposed device)
    reject "unknown texture" (frame [| Cmd.WaitIdle |] [||] 1u)
    reject "presented buffer" (frame [| createBuffer 1UL 4UL |] [||] 1u)
    reject "missing CopySrc" (present BGRA8Unorm (TextureUsage.RenderAttachment ||| TextureUsage.CopyDst))
    reject "missing RenderAttachment" (present BGRA8Unorm (TextureUsage.CopySrc ||| TextureUsage.CopyDst))
    reject "unsupported format" (frame [| createTexture 1UL RGBA16Float presentable |] [||] 1u)
    reject "readback and present"
        (frame [| createTexture 2UL BGRA8Unorm presentable; createBuffer 3UL 4UL; Cmd.ReadBuffer(buffer 3UL, 0UL, 4) |] [||] 2u)
    printfn "PASS: software presentation"

/// Only presented pixels carry an extent, even when a readback has the same bytes.
let presentExtents () =
    let check label output width height (s: Service.Session) serial (bytes: byte[]) =
        match s.SubmitWithExtent(serial, bytes, bytes.Length) with
        | Ok(struct (actual, w, h)) when actual = output && w = width && h = height -> ()
        | actual -> failwithf "%s: got %A" label actual
    use s = session (software ())
    present BGRA8Unorm presentable |> check "present extent" (Service.Bytes pixels) 3u 2u s 1UL
    let readback =
        [| createBuffer 2UL 24UL
           Cmd.WriteBuffer(buffer 2UL, 0UL, 0)
           Cmd.ReadBuffer(buffer 2UL, 0UL, 24) |]
    frame readback [| pixels |] 0u |> check "same-sized readback" (Service.Bytes pixels) 0u 0u s 2UL
    idle |> check "no output" Service.Done 0u 0u s 3UL
    frame [| Cmd.WaitIdle |] [||] 1u |> check "repeated present" (Service.Bytes pixels) 3u 2u s 4UL
    s.SubmitWithExtent(4UL, idle, idle.Length) |> refuse "replayed serial with extent"

    use exporting = new Service.Session(software (), Some(fun _ _ serial -> Ok(100UL + serial)))
    present BGRA8Unorm presentable |> check "image extent" (Service.Image 101UL) 0u 0u exporting 1UL
    printfn "PASS: present extents"

let exportedPresentation () =
    let device = software ()
    let exported = ResizeArray<uint64 * byte[]>()
    // Copying through the device proves that the backend handle is live and idle.
    let export (source: GpuTexture) (d: TextureDescriptor) (serial: uint64) : Result<uint64, string> =
        ensure "Wrong exported descriptor" (d.Width = 3u && d.Height = 2u && d.Format = BGRA8Unorm)
        let staging = device.CreateBuffer { Size = 24UL; Usage = BufferUsage.CopyDst; Label = "export" }
        let encoder = device.CreateCommandEncoder()
        encoder.CopyTextureToBuffer(source, 0u, 0u, 3u, 2u, staging, 0UL, 12u)
        device.Submit [| encoder.Finish() |] |> ignore
        let data = Array.zeroCreate<byte> 24
        device.ReadBuffer(staging, 0UL, data)
        device.DestroyBuffer staging
        exported.Add((serial, data))
        Ok(100UL + serial)
    use s = new Service.Session(device, Some export)
    submit s 1UL (present BGRA8Unorm presentable) |> expect "first export" (Service.Image 101UL)
    submit s 2UL idle |> expect "frame without present" Service.Done
    submit s 3UL (frame [| Cmd.WaitIdle |] [||] 1u) |> expect "texture survives export" (Service.Image 103UL)
    ensure "Wrong exports" (List.ofSeq exported = [ 1UL, pixels; 3UL, pixels ])
    dispose s
    ensure "Dispose left the device alive" (isDisposed device)
    submit s 4UL idle |> refuse "submit after dispose"
    dispose s

    let failing label (export: GpuTexture -> TextureDescriptor -> uint64 -> Result<uint64, string>) =
        let device = software ()
        use s = new Service.Session(device, Some export)
        submit s 1UL (present BGRA8Unorm presentable) |> refuse label
        ensure (label + ": device is still alive") (isDisposed device)
        submit s 2UL idle |> refuse (label + ": session reopened")
    failing "failed export" (fun _ _ _ -> Error "no scanout")
    failing "raised export" (fun _ _ _ -> failwith "export raised")
    printfn "PASS: exported presentation and ownership"

/// A disconnect waits for the submission in progress and refuses later ones.
let disconnect () =
    let device = software ()
    use entered = new ManualResetEventSlim(false)
    use gate = new ManualResetEventSlim(false)
    let export _ _ serial =
        entered.Set()
        ensure "Export was never released" (gate.Wait limit)
        ensure "Device was disposed during export" (not (isDisposed device))
        Ok serial
    let s = new Service.Session(device, Some export)
    let results: Result<Service.Output, string>[] = [| Error "not run" |]
    let run () = results.[0] <- submit s 1UL (present BGRA8Unorm presentable)
    let submitter = Thread(ThreadStart run, IsBackground = true)
    let disposer = Thread(ThreadStart(fun () -> dispose s), IsBackground = true)
    try
        submitter.Start()
        ensure "Export never began" (entered.Wait limit)
        disposer.Start()
        ensure "Dispose did not wait for the pending frame" (not (disposer.Join 100))
    finally
        gate.Set()
    ensure "Pending frame never finished" (submitter.Join limit)
    ensure "Dispose never finished" (disposer.Join limit)
    results.[0] |> expect "pending frame" (Service.Image 1UL)
    ensure "Disconnect left the device alive" (isDisposed device)
    submit s 2UL idle |> refuse "submit after disconnect"
    printfn "PASS: disconnect with a pending frame"

// --- client over frames -------------------------------------------------------

let transport () =
    use s = session (software ())
    let completions = Dictionary<uint64, Result<Service.Output, string>>()
    let push serial bytes =
        // One slot, so the client must handle QueueFull passing through.
        if completions.Count > 0 then Error Protocol.QueueFull
        else
            completions.Add(serial, submit s serial bytes)
            Ok()
    let wait serial (_: uint64) =
        match completions.TryGetValue serial with
        | true, result ->
            completions.Clear()
            Some result
        | _ -> Option.None
    use client = Client.create (Service.FrameTransport(push, wait) :> Protocol.ITransport)
    ColorPassFixture.run client
    let b = client.CreateBuffer { Size = 4UL; Usage = BufferUsage.CopyDst; Label = "client" }
    client.WriteBuffer(b, 0UL, [| 4uy; 3uy; 2uy; 1uy |])
    let output = Array.zeroCreate<byte> 4
    client.ReadBuffer(b, 0UL, output)
    ensure "Client readback differs" (output = [| 4uy; 3uy; 2uy; 1uy |])

    let image = Service.FrameTransport((fun _ _ -> Ok()), (fun _ _ -> Some(Ok(Service.Image 1UL)))) :> Protocol.ITransport
    match image.Wait(1UL, 0UL) with
    | Some completion -> completion.Outcome |> refuse "unexpected image"
    | Option.None -> failwith "Image completion timed out"
    printfn "PASS: client over frame transport"

// --- native presenter ---------------------------------------------------------

/// One-slot transport to a session: a push is refused until the previous completion
/// is consumed. Accepted present ids and refused pushes are recorded.
type Loopback(target: Service.Session) =
    let mutable slot: (uint64 * Result<Service.Output, string>) option = Option.None
    member val Presents = ResizeArray<uint64>()
    member val Refused = 0 with get, set
    member this.Push (serial: uint64) (bytes: byte[]) : Result<unit, string> =
        if slot.IsSome then
            this.Refused <- this.Refused + 1
            Error Protocol.QueueFull
        else
            let struct (_, id) = Service.decode serial bytes bytes.Length |> unwrap "presenter frame"
            this.Presents.Add id
            slot <- Some(serial, submit target serial bytes)
            Ok()
    member _.Wait (serial: uint64) (_: uint64) : Result<Service.Output, string> option =
        match slot with
        | Some(expected, result) when expected = serial ->
            slot <- Option.None
            Some result
        | _ -> failwithf "Unexpected wait for serial %d" serial

let connect (s: Service.Session) =
    let link = Loopback s
    link, new Service.Presenter(link.Push, link.Wait)

let presenter () =
    use s = session (software ())
    let link, p = connect s
    use p = p
    let device = p.Device
    let describe usage : TextureDescriptor =
        { Width = 3u; Height = 2u; DepthOrArrayLayers = 1u; MipLevelCount = 1u; Dimension = D2
          Format = BGRA8Unorm; Usage = usage; Label = "native" }
    let t = device.CreateTexture(describe presentable)
    ensure "Client id fits in 32 bits" (t.Id > (1UL <<< 40))

    // Creation and upload are still pending here, so Present must flush them first.
    device.WriteTexture(t, pitched, 16u, 3u, 2u)
    p.Present t |> expect "native present" (Service.Bytes pixels)
    ensure "Wrong present frames" (List.ofSeq link.Presents = [ 0UL; t.Id ])
    ensure "QueueFull was not exercised" (link.Refused > 0)

    // Later operations stay ordered, and no present output leaks into them.
    let b = device.CreateBuffer { Size = 4UL; Usage = BufferUsage.CopyDst; Label = "native" }
    device.WriteBuffer(b, 0UL, [| 4uy; 3uy; 2uy; 1uy |])
    let output = Array.zeroCreate<byte> 4
    device.ReadBuffer(b, 0UL, output)
    ensure "Readback after present differs" (output = [| 4uy; 3uy; 2uy; 1uy |])
    let invert (bytes: byte[]) = bytes |> Array.map (fun v -> 255uy - v)
    device.WriteTexture(t, invert pitched, 16u, 3u, 2u)
    p.Present t |> expect "second native present" (Service.Bytes(invert pixels))
    p.Present t |> expect "repeated native present" (Service.Bytes(invert pixels))
    ColorPassFixture.run device

    // Fill the pending batch to its byte budget, so that Present's own flush splits.
    // Each command costs 64 bytes of the 4 MiB cap less 256.
    device.WaitIdle()
    link.Presents.Clear()
    let sampler: SamplerDescriptor =
        { AddressModeU = ClampToEdge; AddressModeV = ClampToEdge; AddressModeW = ClampToEdge
          MagFilter = Nearest; MinFilter = Nearest; MipmapFilter = Nearest
          MaxAnisotropy = 1.f; Compare = Option.None }
    for _ in 1 .. (Protocol.MaxCommandBytes - 256) / 128 do
        device.DestroySampler(device.CreateSampler sampler)
    ensure "Filler was flushed early" (link.Presents.Count = 0)
    p.Present t |> expect "present after a split flush" (Service.Bytes(invert pixels))
    ensure "Wrong split frames" (List.ofSeq link.Presents = [ 0UL; 0UL; t.Id ])

    // Misuse is refused locally and leaves the stream usable.
    link.Presents.Clear()
    use neighbour = session (software ())
    let _, other = connect neighbour
    use other = other
    let foreign = other.Device.CreateTexture(describe presentable)
    p.Present foreign |> refuse "foreign texture"
    p.Present(texture 1UL) |> refuse "unknown texture"
    let dead = device.CreateTexture(describe presentable)
    device.DestroyTexture dead
    p.Present dead |> refuse "destroyed texture"
    ensure "Refused present reached the transport" (link.Presents.Count = 0)
    p.Present t |> expect "present after misuse" (Service.Bytes(invert pixels))

    // Service failures are terminal for the presenter and its device.
    let hidden = device.CreateTexture(describe (TextureUsage.RenderAttachment ||| TextureUsage.CopyDst))
    p.Present hidden |> refuse "missing CopySrc"
    p.Present t |> refuse "present after a failure"

    // Images pass through, and only for the frame that presents.
    use exporting = new Service.Session(software (), Some(fun _ _ serial -> Ok(100UL + serial)))
    let _, images = connect exporting
    use images = images
    let shown = images.Device.CreateTexture(describe presentable)
    images.Present shown |> expect "native image" (Service.Image 102UL)
    images.Device.WaitIdle()
    images.Present shown |> expect "second native image" (Service.Image 105UL)

    let broken = new Service.Presenter((fun _ _ -> Ok()), (fun _ _ -> Some(Ok Service.Done)))
    let missing = broken.Device.CreateTexture(describe presentable)
    broken.Present missing |> refuse "present without output"
    (broken :> IDisposable).Dispose()
    broken.Present missing |> refuse "present after dispose"
    printfn "PASS: native presenter"

envelope ()
wideEnvelope ()
sessions ()
quotas ()
cubes ()
multiframe ()
depthStencilClears ()
softwarePresentation ()
presentExtents ()
exportedPresentation ()
disconnect ()
transport ()
presenter ()
