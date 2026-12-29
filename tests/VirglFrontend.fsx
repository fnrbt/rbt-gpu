// Replays Mesa captures through the VirGL frontend, Render and two devices: a pair of
// triangles, and a pair of windows composited over a background. The first of each pair is
// then turned into the second by changing its vertices or its texture in the live context.
// tests/VirglState.fsx covers resource, transfer and state edge cases.
// Build src/Frontends, src/Software and src/Render (Debug) first. Requires libvirglrenderer.so.1. No VM required.
// EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 dotnet fsi --exec tests/VirglFrontend.fsx
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#r "../src/Render/bin/Debug/net10.0/Rbt.Gpu.Render.dll"
#r "../src/Frontends/bin/Debug/net10.0/Rbt.Gpu.Frontends.dll"
#r "../src/Software/bin/Debug/net10.0/Rbt.Gpu.Software.dll"
#load "../src/Backends/Virgl.fs"
#load "../src/Backends/VirglDevice.fs"
#load "../src/Backends/VirglGpu1.fs"
#load "VirglFrontendHost.fsx"

open System
open System.Collections.Generic
open System.IO
open System.Text
open System.Text.Json
open System.Text.Json.Nodes
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Render

type Context = Rbt.Gpu.Frontends.Virgl.Context

let ensure label condition = if not condition then failwith label
let ok label = function Ok value -> value | Error message -> failwithf "%s: %s" label message
let rejected label (result: Result<unit, string>) = ensure (label + " was accepted") (Result.isError result)

// --- guest fixtures -------------------------------------------------------------

/// Numeric fields are in the argument order of the matching Context method.
type GuestEvent =
    | Create of uint32[]
    | Put of uint32[] * byte[]
    | Submit of uint32[]
    | Unref of uint32

/// Rgba is what glReadPixels returned: RGBA8, bottom row first.
type Fixture = { Name: string; Width: int; Target: uint32; Events: GuestEvent[]; Rgba: byte[] }

/// Size of every captured target.
let targetWidth, targetHeight = 32, 24

let readFixture name = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "virgl-input", name))

let parseFixture name (json: string) : Fixture =
    use document = JsonDocument.Parse json
    let hex (element: JsonElement) (field: string) = Convert.FromHexString(element.GetProperty(field).GetString())
    let numbers (element: JsonElement) (fields: string[]) =
        fields |> Array.map (fun field -> element.GetProperty(field).GetUInt32())
    let event (element: JsonElement) =
        match element.GetProperty("op").GetString() with
        | "create" ->
            Create(numbers element [| "handle"; "target"; "format"; "bind"; "width"; "height"; "depth"
                                      "array_size"; "last_level"; "nr_samples"; "flags" |])
        | "put" ->
            Put(numbers element [| "handle"; "level"; "x"; "y"; "z"; "width"; "height"; "depth"
                                   "stride"; "layer_stride" |], hex element "data")
        | "submit" ->
            let bytes = hex element "data"
            ensure (name + " has unaligned command bytes") (bytes.Length % 4 = 0)
            Submit(Array.init (bytes.Length / 4) (fun i -> BitConverter.ToUInt32(bytes, 4 * i)))
        | "unref" -> Unref(element.GetProperty("handle").GetUInt32())
        | op -> failwithf "Unknown fixture event %s" op
    let root = document.RootElement
    let width, height = root.GetProperty("width").GetInt32(), root.GetProperty("height").GetInt32()
    let rgba = hex root "rgba"
    ensure (name + " has the wrong output dimensions")
        (width = targetWidth && height = targetHeight && rgba.Length = 4 * width * height)
    { Name = name
      Width = width
      Target = root.GetProperty("target").GetUInt32()
      Events = [| for element in root.GetProperty("events").EnumerateArray() do yield event element |]
      Rgba = rgba }

let loadFixture name = parseFixture name (readFixture name)

let assertLoaderRejects name =
    let rejects (reason: string) (change: JsonNode -> unit) =
        let root = JsonNode.Parse(readFixture name)
        change root
        let message =
            try
                parseFixture name (root.ToJsonString()) |> ignore
                "accepted"
            with error -> error.Message
        ensure (sprintf "Loader: expected '%s', got '%s'" reason message) (message.Contains(reason, StringComparison.Ordinal))
    /// Drop the first bytes of a hexadecimal field.
    let shorten (node: JsonNode) (field: string) bytes =
        let hex: string = node.[field].GetValue<string>()
        node.[field] <- (JsonValue.Create(hex.Substring(2 * bytes)) :> JsonNode)
    rejects "unaligned command bytes" (fun root ->
        let submit = root.["events"].AsArray() |> Seq.find (fun event -> event.["op"].GetValue<string>() = "submit")
        shorten submit "data" 1)
    rejects "wrong output dimensions" (fun root -> shorten root "rgba" 4)
    rejects "wrong output dimensions" (fun root -> // The byte count is still right.
        root.["width"] <- (JsonValue.Create(targetHeight) :> JsonNode)
        root.["height"] <- (JsonValue.Create(targetWidth) :> JsonNode))

let streams (fixture: Fixture) = [ for event in fixture.Events do match event with Submit words -> yield words | _ -> () ]

/// Fields and data of the only transfer, which fills the vertex buffer.
let vertexPut (fixture: Fixture) =
    match fixture.Events |> Array.choose (function Put(fields, data) -> Some(fields, data) | _ -> Option.None) with
    | [| put |] -> put
    | puts -> failwithf "%s has %d transfers, expected 1" fixture.Name puts.Length

let attempt (ctx: Context) event : Result<unit, string> =
    match event with
    | Create f -> ctx.CreateResource(f.[0], f.[1], f.[2], f.[3], f.[4], f.[5], f.[6], f.[7], f.[8], f.[9], f.[10])
    | Put(f, data) -> ctx.TransferWrite(f.[0], f.[1], f.[2], f.[3], f.[4], f.[5], f.[6], f.[7], f.[8], f.[9], data)
    | Submit words -> ctx.Submit words
    | Unref handle -> ctx.DestroyResource handle

let apply (ctx: Context) event = attempt ctx event |> ok "Guest event"

/// Exact bytes in exact order: no channel, row or alpha normalization.
let assertPixels label (fixture: Fixture) (expected: byte[]) (actual: byte[]) =
    ensure (sprintf "%s: got %d bytes, expected %d" label actual.Length expected.Length) (actual.Length = expected.Length)
    let mutable wrong = 0
    let mutable first = 0
    for i in 0 .. expected.Length - 1 do
        if expected.[i] <> actual.[i] then
            if wrong = 0 then first <- i
            wrong <- wrong + 1
    if wrong > 0 then
        failwithf "%s: %d bytes differ, first at x=%d row=%d channel=%d: expected %d, got %d"
            label wrong (first / 4 % fixture.Width) (first / 4 / fixture.Width) (first % 4) expected.[first] actual.[first]

/// Read the fixture's target back and compare all of it.
let shows (ctx: Context) (fixture: Fixture) label expected =
    ctx.Readback fixture.Target |> ok label |> assertPixels label fixture expected

let red, green, blue = [| 255uy; 0uy; 0uy; 255uy |], [| 0uy; 255uy; 0uy; 255uy |], [| 0uy; 0uy; 255uy; 255uy |]

/// Pixels that are not background.
let covered (rgba: byte[]) = rgba |> Array.chunkBySize 4 |> Array.filter (fun pixel -> pixel <> blue) |> Array.length

/// The reference image with the pixels of every row reversed, colors unchanged.
let mirror (fixture: Fixture) : byte[] =
    fixture.Rgba
    |> Array.chunkBySize 4
    |> Array.chunkBySize fixture.Width
    |> Array.collect Array.rev
    |> Array.collect id

/// The second capture is the first one mirrored horizontally, with green for red.
let assertPair (first: Fixture) (second: Fixture) =
    let a, b = Array.chunkBySize 4 first.Rgba, Array.chunkBySize 4 second.Rgba
    ensure "First capture is not a red triangle on blue" (set a = set [ red; blue ])
    let mirrored =
        mirror first
        |> Array.chunkBySize 4
        |> Array.map (fun pixel -> if pixel = red then green else pixel)
    ensure "Second capture is not the first one mirrored in green" (first.Width = second.Width && b = mirrored)
    ensure "Mirroring does not change the coverage" (Array.exists2 (fun p q -> p = blue && q <> blue) a b)

// --- captured windows ---------------------------------------------------------------

/// A capture that paints Background over the whole target, then composites Overlay.
/// Both are 4x4 premultiplied RGBA8, tightly packed, bottom row first.
/// Upload is the index of the event that uploads Overlay.
type Window = { Fixture: Fixture; Background: byte[]; Overlay: byte[]; Upload: int }

/// Event index and texels of each upload to a 4x4 RGBA8 texture.
let texturePuts (fixture: Fixture) =
    let handles =
        set [ for event in fixture.Events do
                match event with
                | Create f when f.[1] = Pipe.Texture2D && f.[2] = Pipe.FmtR8G8B8A8Unorm && f.[4] = 4u && f.[5] = 4u ->
                    yield f.[0]
                | _ -> () ]
    [ for i in 0 .. fixture.Events.Length - 1 do
        match fixture.Events.[i] with
        | Put(f, data) when handles.Contains f.[0] ->
            ensure (fixture.Name + " uploads part of a texture") (f.[1..7] = [| 0u; 0u; 0u; 0u; 4u; 4u; 1u |])
            let stride = if f.[8] = 0u then 16 else int f.[8]
            yield i, Array.init 64 (fun at -> data.[at / 16 * stride + at % 16])
        | _ -> () ]

/// The expected image, computed from the textures alone. The window covers x=[4,28),
/// y=[6,18); column maps its texel columns from left to right to texture columns.
let composite blend (column: int -> int) (background: byte[]) (overlay: byte[]) : byte[] =
    [| for y in 0 .. targetHeight - 1 do
        for x in 0 .. targetWidth - 1 do
            let below = 4 * (y / 6 * 4 + x / 8)
            let inside = x >= 4 && x < 28 && y >= 6 && y < 18
            let above = if inside then 4 * ((y - 6) / 3 * 4 + column ((x - 4) / 6)) else 0
            for channel in 0 .. 3 do
                let under, over = int background.[below + channel], int overlay.[above + channel]
                if not inside then yield byte under
                elif not blend then yield byte over
                else
                    // Nearest integer to under * (255 - alpha) / 255; 255 is odd, so there are no ties.
                    let kept = 255 - int overlay.[above + 3]
                    yield byte (over + (2 * under * kept + 255) / 510) |]

/// The captures differ only in the bytes of one texture, which is the window.
let windowPair (first: Fixture) (second: Fixture) : Window * Window =
    ensure "Window captures have different targets or event counts"
        (first.Target = second.Target && first.Events.Length = second.Events.Length)
    let changed =
        match [ for i in 0 .. first.Events.Length - 1 do if first.Events.[i] <> second.Events.[i] then yield i ] with
        | [ i ] -> i
        | found -> failwithf "Window captures differ in %d events, expected 1" found.Length
    match first.Events.[changed], second.Events.[changed] with
    | Put(f, _), Put(g, _) when f = g -> ()
    | _ -> failwith "Window captures differ in more than uploaded bytes"
    let window (fixture: Fixture) =
        let background, overlay =
            match texturePuts fixture |> List.partition (fun (i, _) -> i <> changed) with
            | [ _, background ], [ _, overlay ] -> background, overlay
            | _ -> failwithf "%s does not upload one background and one window" fixture.Name
        ensure "Background is not opaque" (List.forall (fun i -> background.[i] = 255uy) [ 3 .. 4 .. 63 ])
        ensure "Window is not premultiplied" (List.forall (fun i -> overlay.[i] <= overlay.[i ||| 3]) [ 0 .. 63 ])
        ensure "Window does not have every alpha" (set [ for i in 3 .. 4 .. 63 -> overlay.[i] ] = set [ 0uy; 85uy; 170uy; 255uy ])
        let mirrored x = 3 - x
        composite true mirrored background overlay
        |> assertPixels (fixture.Name + ", computed against Mesa") fixture fixture.Rgba
        let flip (texels: byte[]) = texels |> Array.chunkBySize 16 |> Array.rev |> Array.concat
        for label, wrong in [ "a window that is not mirrored", composite true id background overlay
                              "a window that is not blended", composite false mirrored background overlay
                              "upside-down textures", composite true mirrored (flip background) (flip overlay) ] do
            ensure (sprintf "%s does not rule out %s" fixture.Name label) (wrong <> fixture.Rgba)
        { Fixture = fixture; Background = background; Overlay = overlay; Upload = changed }
    let pair = window first, window second
    ensure "Changing the window does not change the image" (first.Rgba <> second.Rgba)
    pair

// --- Render evidence --------------------------------------------------------------

/// A texture and sampler that a fragment shader samples together.
type Sampled = { Texture: uint64; Texels: byte[]; Sampler: SamplerDescriptor }

/// What one Render draw consumes: its pipeline, whose ID no other pipeline of the client
/// ever has, its fragment shader as canonical RGIR, the contents of every grant written to
/// its vertex buffers, what it samples, and how it blends.
type DrawInputs =
    { Pipeline: uint64; Fragment: byte[]; Grants: byte[][]; Samples: Sampled[]; Blend: BlendState option }

/// Runs on the ring's worker. Read Draws only after a synchronous client call.
type Trace() =
    let shaders = Dictionary<uint64, Gpu.Ir.Kernel>()
    let pipelines = Dictionary<uint64, RenderPipelineDescriptor>()
    let uploads = Dictionary<uint64, ResizeArray<byte[]>>()
    let vertexBuffers = Dictionary<uint32, uint64>()
    let buffers = Dictionary<uint64, byte[]>()
    /// Width and uploaded texels. Every texture in these captures is RGBA8.
    let textures = Dictionary<uint64, int * byte[]>()
    let views = Dictionary<uint64, uint64>()
    // Only the live ones of these three.
    let samplers = Dictionary<uint64, SamplerDescriptor>()
    let groups = Dictionary<uint64, BindGroupDescriptor>()
    let layouts = HashSet<uint64>()
    let boundGroups = Dictionary<uint32, uint64>()
    /// Textures prepared since the last pass ended. The client refuses to prepare inside one.
    let prepared = HashSet<uint64>()
    let mutable pipeline = 0UL
    let mutable work = 0
    let draws = ResizeArray<DrawInputs>()

    let grantsOf (buffer: uint64) =
        match uploads.TryGetValue buffer with
        | true, grants -> grants
        | _ ->
            let grants = ResizeArray<byte[]>()
            uploads.Add(buffer, grants)
            grants

    let writeTexels (source: byte[]) (offset: int) (pitch: uint32) (texture: GpuTexture) (x: uint32) (y: uint32) (w: uint32) (h: uint32) =
        let width, texels = textures.[texture.Id]
        let row = 4 * int w
        let pitch = if pitch = 0u then row else int pitch
        for line in 0 .. int h - 1 do
            Buffer.BlockCopy(source, offset + line * pitch, texels, 4 * ((int y + line) * width + int x), row)

    /// Combined bindings that the shader samples, from groups that match the pipeline.
    let samplesOf (p: RenderPipelineDescriptor) (kernel: Gpu.Ir.Kernel) : Sampled[] =
        let sampled =
            kernel.Body.Instrs |> List.choose (fun instruction ->
                match instruction with
                | Gpu.Ir.Instr.SampleTexture(_, _, binding, _) -> Some(uint32 binding)
                | _ -> Option.None)
        [| for slot in 0 .. p.BindGroupLayouts.Length - 1 do
            match boundGroups.TryGetValue(uint32 slot) with
            | true, group when groups.[group].Layout = p.BindGroupLayouts.[slot] ->
                for entry in groups.[group].Entries do
                    match entry.Resource with
                    | CombinedImageSamplerBinding(view, sampler) when List.contains entry.Binding sampled ->
                        let texture = views.[view.Id]
                        ensure (sprintf "Texture %d was not prepared before the pass that samples it" texture) (prepared.Contains texture)
                        yield { Texture = texture
                                Texels = Array.copy (snd textures.[texture])
                                Sampler = samplers.[sampler.Id] }
                    | _ -> ()
            | _ -> () |]

    let draw count instances =
        if count > 0u && instances > 0u then
            let p = pipelines.[pipeline]
            let fragment, samples =
                match p.FragmentShader with
                | Some shader ->
                    let kernel = shaders.[shader.Id]
                    Gpu.IrBinary.encode kernel, samplesOf p kernel
                | Option.None -> Array.empty, Array.empty
            let grants = [| for slot in 0 .. p.VertexBuffers.Length - 1 do yield! grantsOf vertexBuffers.[uint32 slot] |]
            draws.Add { Pipeline = pipeline; Fragment = fragment; Grants = grants; Samples = samples; Blend = p.Targets.[0].Blend }

    member _.Draws = draws
    /// Commands so far, except the WaitIdle that synchronizes with the worker.
    member _.Work = work

    /// Call once every context is disposed and the client is idle.
    member _.AssertReleased() =
        for kind, live in [ "sampler", samplers.Count; "bind group", groups.Count; "bind group layout", layouts.Count ] do
            ensure (sprintf "%d %s handle(s) outlived their context" live kind) (live = 0)

    member _.Record(batch: Protocol.Batch) =
        for command in Codec.decode batch.Commands |> ok "Render batch" do
            work <- work + (match command with Protocol.Command.WaitIdle -> 0 | _ -> 1)
            match command with
            | Protocol.Command.CreateShaderModule(shader, { Source = IrKernel kernel }) ->
                shaders.[shader.Id] <- kernel
            | Protocol.Command.CreateRenderPipeline(p, descriptor) -> pipelines.[p.Id] <- descriptor
            | Protocol.Command.CreateBuffer(buffer, descriptor) ->
                buffers.[buffer.Id] <- Array.zeroCreate (int descriptor.Size)
            | Protocol.Command.WriteBuffer(buffer, offset, grant) ->
                let data = batch.Grants.[grant]
                (grantsOf buffer.Id).Add data
                Buffer.BlockCopy(data, 0, buffers.[buffer.Id], int offset, data.Length)
            | Protocol.Command.CopyBufferToBuffer(source, sourceOffset, target, targetOffset, size) ->
                (grantsOf target.Id).AddRange(grantsOf source.Id)
                Buffer.BlockCopy(buffers.[source.Id], int sourceOffset, buffers.[target.Id], int targetOffset, int size)
            | Protocol.Command.CreateTexture(texture, descriptor) ->
                let width, height = int descriptor.Width, int descriptor.Height
                textures.[texture.Id] <- (width, Array.zeroCreate (4 * width * height))
            | Protocol.Command.WriteTexture(texture, grant, pitch, w, h) ->
                writeTexels batch.Grants.[grant] 0 pitch texture 0u 0u w h
            | Protocol.Command.CopyBufferToTexture(source, offset, pitch, texture, x, y, w, h) ->
                writeTexels buffers.[source.Id] (int offset) pitch texture x y w h
            | Protocol.Command.CreateTextureView(view, texture, _) -> views.[view.Id] <- texture.Id
            | Protocol.Command.CreateSampler(sampler, descriptor) -> samplers.Add(sampler.Id, descriptor)
            | Protocol.Command.DestroySampler sampler ->
                ensure "Destroyed a sampler that is not live" (samplers.Remove(sampler.Id))
            | Protocol.Command.CreateBindGroupLayout(layout, _) ->
                ensure "Created a bind group layout twice" (layouts.Add(layout.Id))
            | Protocol.Command.DestroyBindGroupLayout layout ->
                ensure "Destroyed a bind group layout that is not live" (layouts.Remove(layout.Id))
            | Protocol.Command.CreateBindGroup(group, descriptor) -> groups.Add(group.Id, descriptor)
            | Protocol.Command.DestroyBindGroup group ->
                ensure "Destroyed a bind group that is not live" (groups.Remove(group.Id))
            | Protocol.Command.PrepareSampledTexture texture -> prepared.Add(texture.Id) |> ignore
            | Protocol.Command.EndRenderPass -> prepared.Clear()
            | Protocol.Command.BeginRenderPass pass ->
                vertexBuffers.Clear()
                boundGroups.Clear()
                // Rendering replaces what was uploaded, so only later uploads count.
                for attachment in pass.ColorAttachments do
                    Array.Clear(snd textures.[views.[attachment.View.Id]])
            | Protocol.Command.SetBindGroup(slot, group) -> boundGroups.[slot] <- group.Id
            | Protocol.Command.SetRenderPipeline p -> pipeline <- p.Id
            | Protocol.Command.SetVertexBuffer(slot, buffer, _) -> vertexBuffers.[slot] <- buffer.Id
            | Protocol.Command.Draw(count, instances, _, _) -> draw count instances
            | Protocol.Command.DrawIndexed(count, instances, _, _, _) -> draw count instances
            | _ -> ()

// --- native evidence ----------------------------------------------------------------

let packets words = decodeAndValidateStream words |> ok "VirGL stream"

let hasDraw (words: uint32[]) =
    packets words |> List.exists (fun p ->
        p.Cmd = ContextCmd.DrawVbo && words.[p.Offset + 2] > 0u && words.[p.Offset + 5] > 0u)

/// Stage and TGSI text, without padding, of each shader a stream creates.
let shadersIn (words: uint32[]) =
    packets words
    |> List.filter (fun p -> p.Cmd = ContextCmd.CreateObject && p.ObjType = ObjectType.Shader)
    |> List.map (fun p ->
        let text = Array.zeroCreate<byte> (4 * (p.PayloadLen - 5))
        Buffer.BlockCopy(words, 4 * (p.Offset + 6), text, 0, text.Length)
        words.[p.Offset + 2], Encoding.ASCII.GetString(text).Split('\000').[0])

let bothStages = set [ Pipe.ShaderVertex; Pipe.ShaderFragment ]
let stagesOf shaders = shaders |> List.map fst |> Set.ofList

/// Only shader bodies tell a passthrough apart: a recompiled stream can legitimately
/// contain the same DRAW_VBO, and other packets, as the guest's.
let passedThrough (guest: uint32[] list) (backend: uint32[] list) =
    let guestShaders = List.collect shadersIn guest
    backend |> List.collect shadersIn |> List.filter (fun shader -> List.contains shader guestShaders) |> stagesOf

let assertTranslated (fixture: Fixture) (observed: ResizeArray<uint32[] * byte[]>) =
    let guest = streams fixture
    ensure "Guest never draws" (List.exists hasDraw guest)
    // The check must catch both raw guest shaders, or passing it means nothing.
    ensure "Passthrough check misses a raw guest shader" (passedThrough guest guest = bothStages)
    ensure "Backend received a raw guest shader" (passedThrough guest (observed |> Seq.map fst |> List.ofSeq)).IsEmpty

/// Check the submissions observed since the last call, of which the last draw must have
/// produced the expected image. Returns a summary.
let assertNative (fixture: Fixture) (observed: ResizeArray<uint32[] * byte[]>) label (expected: byte[]) =
    assertTranslated fixture observed
    let draws = observed |> Seq.filter (fun (words, _) -> hasDraw words) |> Array.ofSeq
    observed.Clear()
    match Array.tryLast draws with
    | Option.None -> failwithf "%s: no native submission draws" label
    | Some(words, pixels) ->
        ensure "Native draw lacks its own vertex or fragment shader" (stagesOf (shadersIn words) = bothStages)
        assertPixels (label + ", raw native readback") fixture expected pixels
        sprintf "; native: %d drawing submission(s), 0 of %d bytes differ" draws.Length pixels.Length

// --- rejected streams -----------------------------------------------------------------

let encode (build: VirglCommandBuffer -> unit) =
    let commands = VirglCommandBuffer()
    build commands
    commands.ToArray()

/// Malformed, malformed, and well-formed but unsupported.
let invalidSuffixes =
    [ "CLEAR without its payload", [| virglCmd0 ContextCmd.Clear 0 8 |]
      "unknown opcode", [| virglCmd0 0xFF 0 0 |]
      "compute dispatch", encode (fun c -> c.LaunchGrid(1u, 1u, 1u, 1u, 1u, 1u)) ]

/// Neither a guest stream nor a clear of the finished image may have any effect if
/// something invalid follows it.
let assertAtomic (client: IGpuDevice) (fixture: Fixture) =
    use ctx = new Context(client)
    let shows = shows ctx fixture
    for event in fixture.Events do
        match event with
        | Submit words ->
            for label, suffix in invalidSuffixes do
                ctx.Submit(Array.append words suffix) |> rejected ("Guest stream with " + label)
        | _ -> ()
        apply ctx event // Fails if a rejected copy left objects behind.
    shows "After rejected guest streams" fixture.Rgba

    let surface = 0x7FFF0001u
    let paintWhite =
        encode (fun c ->
            c.CreateSurface(surface, fixture.Target, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u)
            c.SetFramebufferState(0u, [| surface |])
            c.Clear(Pipe.ClearColor0, 1.f, 1.f, 1.f, 1.f, 1.0, 0u))
    for label, suffix in invalidSuffixes do
        ctx.Submit(Array.append paintWhite suffix) |> rejected ("Clear with " + label)
        shows ("After clear with " + label) fixture.Rgba
    // Only the suffixes were at fault, and the clear is visible when it does run.
    ctx.Submit paintWhite |> ok "Clear alone"
    shows "After clear alone" (Array.create fixture.Rgba.Length 255uy)

/// The wanted packets of the capture in order, verbatim and with their headers.
let capturedPackets (fixture: Fixture) (wanted: DecodedCommand -> bool) : uint32[] list =
    [ for words in streams fixture do
        for p in packets words do
            if wanted p then yield words.[p.Offset .. p.Offset + p.PayloadLen] ]

/// The only packet of this kind in the capture.
let capturedPacket (fixture: Fixture) command =
    match capturedPackets fixture (fun p -> p.Cmd = command) with
    | [ packet ] -> packet
    | found -> failwithf "%s has %d packets of command %d, expected 1" fixture.Name found.Length command

/// The same stream, but the last MOV, which is the fragment shader's, is a DDX.
let withUnsupportedOpcode (words: uint32[]) =
    let bytes = Array.zeroCreate<byte> (4 * words.Length)
    Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length)
    let at = Encoding.Latin1.GetString(bytes).LastIndexOf(" MOV ", StringComparison.Ordinal)
    ensure "Guest stream has no MOV" (at >= 0)
    Encoding.ASCII.GetBytes(" DDX ").CopyTo(bytes, at)
    let changed = Array.zeroCreate<uint32> words.Length
    Buffer.BlockCopy(bytes, 0, changed, 0, bytes.Length)
    let expected =
        shadersIn words |> List.map (fun (stage, text) ->
            stage, (if stage = Pipe.ShaderFragment then text.Replace(" MOV ", " DDX ") else text))
    ensure "DDX is not the only change to the guest's shaders" (shadersIn changed = expected && expected <> shadersIn words)
    changed

/// The event must be refused for this reason, without any Render command.
let assertRefused (ctx: Context) (work: unit -> int) (label: string) (reason: string) event =
    let before = work ()
    match attempt ctx event with
    | Error message when message.Contains(reason, StringComparison.Ordinal) -> ()
    | result -> failwithf "%s: expected Error containing '%s', got %A" label reason result
    ensure (label + " reached Render") (work () = before)

/// Before a guest event is applied, its unsupported variant must be refused.
/// The event itself then reuses the same resource, sub-context and object IDs.
let assertRefusedVariant (ctx: Context) (work: unit -> int) (fixture: Fixture) event =
    let refused = assertRefused ctx work
    match event with
    | Create f when f.[1] = Pipe.Buffer ->
        refused "4 MiB + 1 byte vertex buffer" "too large" (Create(Array.updateAt 4 4194305u f))
    | Create f ->
        refused "4097x1 texture" "too large" (Create(f |> Array.updateAt 4 4097u |> Array.updateAt 5 1u))
    | Submit words ->
        // Any reason will do: the unchanged stream is accepted right after this.
        refused "guest stream with DDX" "" (Submit(withUnsupportedOpcode words))
        // Draws if the refused stream left its sub-context current with bindings.
        ctx.Submit(capturedPacket fixture ContextCmd.DrawVbo) |> rejected "Draw after guest stream with DDX"
    | _ -> ()

// --- live vertex buffer -----------------------------------------------------------------

/// Change only the vertex buffer of a context that has just drawn the fixture. Every draw
/// is the captured CLEAR and DRAW_VBO alone, so it uses the shaders and bindings left behind.
/// draws counts the Render draws so far; observe checks and reports the image of a new one.
let assertLiveVertices (ctx: Context) (draws: unit -> int) (observe: string -> byte[] -> unit)
                       (fixture: Fixture) (other: Fixture) =
    let clear = capturedPacket fixture ContextCmd.Clear
    let draw = capturedPacket fixture ContextCmd.DrawVbo
    let fields, original = vertexPut fixture
    let mirrored = mirror fixture
    let redraw label expected =
        let before = draws ()
        ctx.Submit(Array.append clear draw) |> ok label
        observe label expected
        ensure (label + ": expected exactly one Render draw") (draws () = before + 1)
    /// The image is the mirrored one whenever something is refused.
    let refused label (action: unit -> Result<unit, string>) =
        let before = draws ()
        match action () with
        | Ok() -> failwithf "%s was accepted" label
        | Error reason ->
            shows ctx fixture ("After " + label) mirrored
            ensure (label + " reached Render as a draw") (draws () = before)
            printfn "  refused %s (%s), image unchanged" label reason

    let upload = Array.copy (snd (vertexPut other))
    apply ctx (Put(fields, upload))
    Array.fill upload 0 upload.Length 0uy // The transfer must have taken a snapshot.
    redraw "replaced vertices" mirrored

    // Any byte this wrote would distort the next draw. Clearing first proves that one ran.
    refused "transfer one byte past the end" (fun () ->
        attempt ctx (Put(Array.updateAt 2 (fields.[2] + 1u) fields, original)))
    ctx.Submit clear |> ok "Captured clear"
    shows ctx fixture "Captured clear" (Array.init mirrored.Length (fun i -> blue.[i % 4]))
    redraw "vertices after refused transfer" mirrored

    // Word 1 is the first vertex. The clear would erase the triangle if it ran.
    for label, first in [ "clear and draw past the vertex buffer", 1u
                          "clear and draw past uint32", UInt32.MaxValue ] do
        refused label (fun () -> ctx.Submit(Array.append clear (Array.updateAt 1 first draw)))

    // The same ID, size and original contents, but not the buffer that was bound.
    let handle = fields.[0]
    let create = fixture.Events |> Array.find (function Create f -> f.[0] = handle | _ -> false)
    for event in [ Unref handle; create; Put(fields, original) ] do apply ctx event
    refused "clear and draw with a stale vertex binding" (fun () -> ctx.Submit(Array.append clear draw))
    ctx.Submit(capturedPacket fixture ContextCmd.SetVertexBuffers) |> ok "Captured vertex binding"
    redraw "recreated and rebound vertices" fixture.Rgba

// --- composited window --------------------------------------------------------------------

/// Replay a window capture into a fresh ctx and check what its two draws consumed. ctx is
/// left as the guest left it, so a caller can go on to change it and observe again.
/// draws takes the Render draws since its last call; observe checks and reports an image.
let assertWindow (ctx: Context) (draws: unit -> DrawInputs[]) (observe: string -> byte[] -> unit) (window: Window) : DrawInputs[] =
    for event in window.Fixture.Events do apply ctx event
    observe "captured window" window.Fixture.Rgba
    match draws () with
    | [| below; above |] as drawn ->
        for label, draw, texels in [ "Background", below, window.Background; "Window", above, window.Overlay ] do
            ensure (label + " draw has no granted vertex input") (draw.Grants.Length > 0)
            match draw.Samples with
            | [| sampled |] -> ensure (label + " draw does not sample the captured upload") (sampled.Texels = texels)
            | samples -> failwithf "%s draw samples %d bound textures, expected 1" label samples.Length
        ensure "Both draws sample the same texture" (below.Samples.[0].Texture <> above.Samples.[0].Texture)
        let over: BlendComponent =
            { SrcFactor = BlendFactor.One; DstFactor = BlendFactor.OneMinusSrcAlpha; Operation = BlendOperation.Add }
        let premultiplied: BlendState = { Color = over; Alpha = over }
        ensure "Background draw blends" below.Blend.IsNone
        ensure "Window draw does not blend premultiplied alpha" (above.Blend = Some premultiplied)
        drawn
    | drawn -> failwithf "%s made %d Render draws, expected 2" window.Fixture.Name drawn.Length

/// For the background draw and then the window draw: the captured packets that bind its
/// view, sampler and blend state, and its DRAW_VBO. Shaders and vertices stay bound.
let windowDraws (fixture: Fixture) =
    let headers =
        [ virglCmd0 ContextCmd.SetSamplerViews 0 3
          virglCmd0 ContextCmd.BindSamplerStates 0 3
          virglCmd0 ContextCmd.BindObject ObjectType.Blend 1
          virglCmd0 ContextCmd.DrawVbo 0 12 ]
    let found = capturedPackets fixture (fun p -> List.contains (virglCmd0 p.Cmd p.ObjType p.PayloadLen) headers)
    ensure (fixture.Name + " does not bind a view, a sampler and a blend state before each of two draws")
        (List.map Array.head found = headers @ headers)
    List.splitAt headers.Length found

/// Change only the window texture of a context that has just drawn window, whose draws were
/// captured. The background covers the whole target, so redrawing it removes the old window.
/// work counts Render commands; draws and observe are as for assertWindow.
let assertLiveTexture (ctx: Context) (work: unit -> int) (draws: unit -> DrawInputs[]) (observe: string -> byte[] -> unit)
                      (window: Window) (other: Window) (captured: DrawInputs[]) =
    let fixture = window.Fixture
    let fields, original, replacement =
        match fixture.Events.[window.Upload], other.Fixture.Events.[other.Upload] with
        | Put(fields, original), Put(_, replacement) -> fields, original, replacement
        | _ -> failwith "Window upload is not a transfer"
    let texture = fields.[0]
    let below, above = windowDraws fixture
    let backgroundOnly = composite true id window.Background (Array.zeroCreate 64)

    let creates = capturedPackets fixture (fun p -> p.Cmd = ContextCmd.CreateObject)
    let unusedHandle = 1u + (creates |> List.map (fun packet -> packet.[1]) |> List.max)
    let windowView =
        creates |> List.find (fun packet ->
            packet.[0] = virglCmd0 ContextCmd.CreateObject ObjectType.SamplerView 6 && packet.[2] = texture)
    let createView resource = windowView |> Array.updateAt 1 unusedHandle |> Array.updateAt 2 resource
    /// The window draw, but sampling the view with the unused handle.
    let aboveUnused = Array.updateAt 3 unusedHandle (List.head above) :: List.tail above

    /// Submit one draw, which must match a captured one in all but its texels and, if the
    /// texture was recreated, the identity of that texture.
    let draw label packets (like: DrawInputs) texels recreated expected =
        ctx.Submit(Array.concat packets) |> ok label
        observe label expected
        match draws () with
        | [| drawn |] ->
            ensure (label + ": pipeline, shaders, vertices or blending are not the captured ones")
                ({ drawn with Samples = like.Samples } = like)
            match drawn.Samples with
            | [| sampled |] ->
                let before = like.Samples.[0]
                ensure (label + ": sampler is not the captured one") (sampled.Sampler = before.Sampler)
                ensure (label + ": sampled texels are not the latest upload") (sampled.Texels = texels)
                ensure (label + ": sampled the wrong texture object") ((sampled.Texture <> before.Texture) = recreated)
            | samples -> failwithf "%s: sampled %d bound textures, expected 1" label samples.Length
        | drawn -> failwithf "%s: made %d Render draws, expected 1" label drawn.Length
    let drawBackground label packets = draw label packets captured.[0] window.Background false backgroundOnly
    /// The image must still be the expected one after the refusal.
    let refused label reason expected event =
        assertRefused ctx work label reason event
        shows ctx fixture ("After refused " + label) expected
        printfn "  refused %s (%s), image unchanged" label reason

    let upload = Array.copy replacement
    apply ctx (Put(fields, upload))
    Array.fill upload 0 upload.Length 0uy // The transfer must have taken a snapshot.
    drawBackground "background after replacing the window texture" below
    draw "replaced window texture" above captured.[1] other.Overlay false other.Fixture.Rgba

    // The original texels, so that any this wrote would show in the next window draw.
    refused "transfer past the right edge" "exceeds the resource" other.Fixture.Rgba
        (Put(Array.updateAt 2 1u fields, original))
    drawBackground "background after refused transfer" below

    // The view and its binding are valid, and only the draw is not. None of them may last:
    // the next draw binds nothing, and the unused handle is still free further down.
    refused "window draw that samples its own target" "samples its own color buffer" backgroundOnly
        (Submit(Array.concat (createView fixture.Target :: aboveUnused)))
    drawBackground "background with the bindings from before refused feedback" [ List.last below ]
    draw "replaced window texture after refusals" above captured.[1] other.Overlay false other.Fixture.Rgba

    // The same ID, size and original texels, but not the texture that the view is of.
    let create = fixture.Events |> Array.find (function Create f -> f.[0] = texture | _ -> false)
    for event in [ Unref texture; create; Put(fields, original) ] do apply ctx event
    refused "window draw with a stale view binding" "unbound object" other.Fixture.Rgba (Submit(List.last above))
    refused "rebinding the stale view" "destroyed resource" other.Fixture.Rgba (Submit(List.head above))
    drawBackground "background after recreating the window texture" (createView texture :: below)
    draw "recreated window texture through a fresh view" aboveUnused captured.[1] window.Overlay true fixture.Rgba

/// Both captures drew in the same way, except for the texels of the window.
let assertSameDraws (first: DrawInputs[]) (second: DrawInputs[]) =
    Array.iter2 (fun (a: DrawInputs) (b: DrawInputs) ->
        ensure "Window captures drew with different fragment RGIR" (a.Fragment = b.Fragment)
        ensure "Window captures drew with different vertex grants" (a.Grants = b.Grants)
        ensure "Window captures drew with different samplers" (a.Samples.[0].Sampler = b.Samples.[0].Sampler)) first second
    ensure "Window captures sampled the same background and window"
        (first.[0].Samples.[0].Texels = second.[0].Samples.[0].Texels
         && first.[1].Samples.[0].Texels <> second.[1].Samples.[0].Texels)

// --- cases ------------------------------------------------------------------------------

/// Owns device. Runs body with a Render client for it and the trace of that client.
/// Body must dispose its contexts, which must release their sampling objects.
let withClient (device: IGpuDevice) (body: IGpuDevice -> Trace -> 'T) : 'T =
    let trace = Trace()
    use connection = new Provider.Connection(device)
    let execute (batch: Protocol.Batch) =
        trace.Record batch
        connection.Execute batch
    use ring = new Transport.Ring(4, execute)
    use client = Client.create (ring :> Protocol.ITransport)
    let result = body client trace
    client.WaitIdle()
    trace.AssertReleased()
    result

/// Check the image Render returns, then have inspect check how the device made it.
let observeWith name (inspect: string -> byte[] -> string) (client: IGpuDevice) (ctx: Context) (fixture: Fixture)
                label (expected: byte[]) =
    shows ctx fixture label expected
    client.WaitIdle() // The worker is done with the trace, and with anything inspect reads.
    let native = inspect label expected
    printfn "%s %s, %s: 0 of %d bytes differ%s" name fixture.Name label expected.Length native

/// Owns device. Calls inspect after each draw it reports, first when nothing but the
/// capture has run. With another fixture, also tests replacing the vertices by its own.
/// The result describes only the captured draws.
let runTriangle (other: Fixture option) (fixture: Fixture) name device inspect : DrawInputs[] =
    withClient device (fun client trace ->
        let captured () =
            use ctx = new Context(client)
            let observe = observeWith name inspect client ctx fixture
            let work () =
                client.WaitIdle()
                trace.Work
            for event in fixture.Events do
                assertRefusedVariant ctx work fixture event
                apply ctx event
            observe "captured draw" fixture.Rgba
            let drawn = trace.Draws.ToArray()
            ensure "Render stream never draws" (drawn.Length > 0)
            for draw in drawn do
                ensure "Render draw has no fragment shader" (draw.Fragment.Length > 0)
                ensure "Render draw has no granted vertex input" (draw.Grants.Length > 0)
            let draws () =
                client.WaitIdle()
                trace.Draws.Count
            other |> Option.iter (assertLiveVertices ctx draws observe fixture)
            drawn
        let drawn = captured ()
        assertAtomic client fixture
        drawn)

/// Owns device. With another window, also tests replacing the window texture by its own.
/// The result describes only the captured draws.
let runWindow (other: Window option) (window: Window) name device inspect : DrawInputs[] =
    withClient device (fun client trace ->
        use ctx = new Context(client)
        let observe = observeWith name inspect client ctx window.Fixture
        let work () =
            client.WaitIdle()
            trace.Work
        let draws () =
            client.WaitIdle()
            let drawn = trace.Draws.ToArray()
            trace.Draws.Clear()
            drawn
        let captured = assertWindow ctx draws observe window
        other |> Option.iter (fun other -> assertLiveTexture ctx work draws observe window other captured)
        captured)

/// Each of these gives a case a new device, and the check of what that device did.
let software (_: Fixture) case =
    case "Software" (Rbt.Gpu.Software.SoftwareDevice.create () |> ok "Software device") (fun (_: string) (_: byte[]) -> "")

let virgl (fixture: Fixture) case =
    let observed = ResizeArray<uint32[] * byte[]>()
    let device = VirglFrontendHost.device (fun words pixels -> observed.Add((words, pixels)))
    let drawn = case "VirGL" device (assertNative fixture observed)
    assertTranslated fixture observed // Whatever ran after the last inspected draw.
    drawn

let describe (fixture: Fixture) detail =
    printfn "Fixture %s: %dx%d RGBA8, %s, %d stream words"
        fixture.Name fixture.Width (fixture.Rgba.Length / 4 / fixture.Width) detail (streams fixture |> List.sumBy Array.length)

assertLoaderRejects "triangle.json"
let triangle, alternate = loadFixture "triangle.json", loadFixture "triangle-alt.json"
assertPair triangle alternate
for fixture in [ triangle; alternate ] do
    describe fixture (sprintf "%d pixels covered, %d vertex bytes" (covered fixture.Rgba) (snd (vertexPut fixture)).Length)

/// Loaded by the window cases, so that a bad or missing capture fails them, not the triangles.
let windows =
    lazy (
        let first, second = windowPair (loadFixture "window.json") (loadFixture "window-alt.json")
        for window in [ first; second ] do describe window.Fixture "composited window"
        first, second)

let triangleCase render =
    let first: DrawInputs = render triangle (runTriangle (Some alternate) triangle) |> Array.last
    let second: DrawInputs = render alternate (runTriangle Option.None alternate) |> Array.last
    ensure "Captures drew with the same vertex grants" (first.Grants <> second.Grants)
    ensure "Captures drew with the same fragment RGIR" (first.Fragment <> second.Fragment)

let windowCase render =
    let first, second = windows.Force()
    assertSameDraws (render first.Fixture (runWindow (Some second) first)) (render second.Fixture (runWindow Option.None second))

// Every case runs, so one failure cannot hide another.
let failures =
    [ "Software triangles", (fun () -> triangleCase software)
      "Software windows", (fun () -> windowCase software)
      "VirGL triangles", (fun () -> triangleCase virgl)
      "VirGL windows", (fun () -> windowCase virgl) ]
    |> List.filter (fun (name, check) ->
        try
            check ()
            printfn "PASS: %s" name
            false
        with error ->
            eprintfn "FAIL: %s: %O" name error
            true)

if not failures.IsEmpty then exit 1
