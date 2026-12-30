// Replays the uniform, uniform-high, eight, mixed, combined and stencil captures through the production
// VirGL frontend and Render, on real hardware through libvirglrenderer. Every byte must match Mesa's image, both
// from Render and in the raw native readback. All but stencil, which SoftwareDevice does not
// support, also run there.
// Build src/VirglWorker and src/Software (Debug) first. VirglHost.fsx, from the rbt-os checkout next
// to this one, supplies the VirGL backend, which must come from this checkout. No VM required.
// EGL_PLATFORM=surfaceless VIRGL_REQUIRE_RENDERER=NVIDIA dotnet fsi --exec tests/VirglFrontendCaptures.fsx
// With --define:VIRGL_BROKER_PROBE before --exec, it also checks that the OS broker's built-in
// qualification probe, in that same rbt-os checkout, still matches combined.json.
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#r "../src/Render/bin/Debug/net10.0/Rbt.Gpu.Render.dll"
#r "../src/Software/bin/Debug/net10.0/Rbt.Gpu.Software.dll"
#r "../src/VirglWorker/bin/Debug/net10.0/Rbt.Gpu.VirglWorker.dll"
#load "../../rbt-os/scripts/VirglHost.fsx"
#load "VirglFrontendFixtures.fsx"
#if VIRGL_BROKER_PROBE
#load "../../rbt-os/user/virgl-worker/probe.fs"
#endif

open System
open System.Collections.Generic
open System.Runtime.InteropServices
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Render
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1
open VirglFrontendFixtures

// --- streams ------------------------------------------------------------------------

/// The front side of an enabled stencil test.
type StencilFace = { Func: uint32; Fail: uint32; Writes: uint32; Reference: uint32 }

/// What one DRAW_VBO uses, in a guest or a native stream. Resources are IDs, or zero.
type BoundDraw =
    { First: uint32
      Count: uint32
      /// Stage and TGSI text.
      Shaders: (uint32 * string) list
      /// Resources by stage and slot.
      Views: Map<uint32 * uint32, uint32>
      /// Contents of the constant buffers by stage and slot.
      Constants: Map<uint32 * uint32, byte[]>
      /// Resources by stage and slot, of the constant buffers that are not inline.
      UniformBuffers: Map<uint32 * uint32, uint32>
      Color: uint32
      Depth: uint32
      VertexBuffers: uint32 list
      Stencil: StencilFace option }

/// Every draw of a stream that starts without state. uploaded gives the contents of a buffer.
let drawsIn (uploaded: uint32 -> byte[]) (words: uint32[]) : BoundDraw list =
    let objects = Dictionary<uint32, uint32[]>()
    let shaders = Dictionary<uint32, uint32>()
    let views = Dictionary<uint32 * uint32, uint32>()
    let constants = Dictionary<uint32 * uint32, byte[]>()
    let uniformBuffers = Dictionary<uint32 * uint32, uint32>()
    let draws = ResizeArray<BoundDraw>()
    let mutable color, depth = 0u, 0u
    let mutable vertexBuffers : uint32 list = []
    let mutable dsa, reference = 0u, 0u
    /// Of a surface or sampler view.
    let resourceOf handle = if handle = 0u then 0u else objects.[handle].[2]
    let faceOf handle reference : StencilFace option =
        let word = if handle = 0u then 0u else objects.[handle].[3]
        if word &&& 1u = 0u then Option.None
        else
            Some { Func = (word >>> 1) &&& 7u; Fail = (word >>> 4) &&& 7u
                   Writes = (word >>> 21) &&& 0xFFu; Reference = reference }
    for p in packets words do
        let packet = words.[p.Offset .. p.Offset + p.PayloadLen]
        if p.Cmd = ContextCmd.CreateObject then objects.[packet.[1]] <- packet
        elif p.Cmd = ContextCmd.BindObject && p.ObjType = ObjectType.Dsa then dsa <- packet.[1]
        elif p.Cmd = ContextCmd.SetStencilRef then reference <- packet.[1] &&& 0xFFu
        elif p.Cmd = ContextCmd.BindShader then shaders.[packet.[2]] <- packet.[1]
        elif p.Cmd = ContextCmd.SetFramebufferState then
            depth <- resourceOf packet.[2]
            color <- if packet.[1] = 0u then 0u else resourceOf packet.[3]
        elif p.Cmd = ContextCmd.SetVertexBuffers then
            vertexBuffers <- [ for i in 3 .. 3 .. p.PayloadLen do if packet.[i] <> 0u then yield packet.[i] ]
        elif p.Cmd = ContextCmd.SetSamplerViews then
            for i in 3 .. p.PayloadLen do views.[(packet.[1], packet.[2] + uint32 (i - 3))] <- resourceOf packet.[i]
        elif p.Cmd = ContextCmd.SetConstantBuffer then
            constants.[(packet.[1], packet.[2])] <-
                packet.[3..] |> Array.collect (fun (word: uint32) -> BitConverter.GetBytes word)
            uniformBuffers.Remove((packet.[1], packet.[2])) |> ignore
        elif p.Cmd = ContextCmd.SetUniformBuffer then
            uniformBuffers.[(packet.[1], packet.[2])] <- packet.[5]
            constants.[(packet.[1], packet.[2])] <-
                Array.sub (uploaded packet.[5]) (int packet.[3]) (int packet.[4])
        elif p.Cmd = ContextCmd.DrawVbo then
            draws.Add
                { First = packet.[1]; Count = packet.[2]
                  Shaders = [ for entry in shaders do if entry.Value <> 0u then yield! shadersIn objects.[entry.Value] ]
                  Views = Map.ofList [ for entry in views do if entry.Value <> 0u then yield entry.Key, entry.Value ]
                  Constants = Map.ofList [ for entry in constants -> entry.Key, entry.Value ]
                  UniformBuffers = Map.ofList [ for entry in uniformBuffers -> entry.Key, entry.Value ]
                  Color = color; Depth = depth; VertexBuffers = vertexBuffers
                  Stencil = faceOf dsa reference }
    List.ofSeq draws

// --- native host --------------------------------------------------------------------

/// One native submission that succeeded. Readback is empty unless pixels were read.
type Submission =
    { Descriptors: uint32[]; Words: uint32[]; Uploads: byte[][]; ReadbackIndex: int; Readback: byte[] }
    member s.Resources = [ for i in 0 .. s.Uploads.Length - 1 -> s.Descriptors.[9 * i] ]
    /// The nine words of a resource's descriptor, and what was uploaded to it.
    member s.Resource(id: uint32) =
        match List.tryFindIndex (fun resource -> resource = id) s.Resources with
        | Some i -> s.Descriptors.[9 * i .. 9 * i + 8], s.Uploads.[i]
        | Option.None -> failwithf "Native submission has no resource %d" id

let mutable renderer = ""

/// Requires the current GL context, which has just executed a submission, to be the hardware asked for.
let checkRenderer () =
    let name = Marshal.PtrToStringAnsi(VirglHost.glGetString(0x1F01u): nativeint)
    ensure "No GL_RENDERER after a native submission" (not (String.IsNullOrWhiteSpace name))
    let contains (part: string) = name.Contains(part, StringComparison.OrdinalIgnoreCase)
    [ "llvmpipe"; "softpipe"; "lavapipe"; "swrast"; "OpenSWR"; "SwiftShader"; "Software Rasterizer" ]
    |> List.tryFind contains
    |> Option.iter (fun _ -> failwithf "Software renderer refused: %s" name)
    let required = Environment.GetEnvironmentVariable "VIRGL_REQUIRE_RENDERER"
    if not (contains (required.Trim())) then failwithf "Renderer '%s' does not match VIRGL_REQUIRE_RENDERER='%s'" name required
    if name <> renderer then
        renderer <- name
        printfn "RENDERER %s" name

type Native =
    /// Accepts a delegate or a function, just as Gpu1Transport's constructor does.
    static member Submit(submit: Gpu1Submit) = submit
    static member SubmitImage(submit: Gpu1SubmitImage) = submit

let nativeSubmit = Native.Submit(VirglHost.submit)
let nativeSubmitImage = Native.SubmitImage(VirglHost.submitImage)

/// Runs the provider on the calling thread, the only one on which the GL context is current.
type Direct(connection: Provider.Connection) =
    let completions = Queue<Protocol.Completion>()
    interface Protocol.ITransport with
        member _.Push batch =
            completions.Enqueue(connection.Execute batch)
            Ok()
        member _.Wait(_, _) = Some(completions.Dequeue())

/// Owns device. Nothing runs on it anymore once this returns.
let withClient (device: IGpuDevice) (body: IGpuDevice -> unit) : unit =
    use connection = new Provider.Connection(device)
    use client = Client.create (Direct connection :> Protocol.ITransport)
    body client

/// Runs body on a new device that keeps textures on the GPU, within a renderer of its own.
let virgl (body: IGpuDevice -> ResizeArray<Submission> -> unit) : unit =
    ensure "VIRGL_REQUIRE_RENDERER must name the expected hardware renderer"
        (not (String.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable "VIRGL_REQUIRE_RENDERER")))
    let observed = ResizeArray<Submission>()
    // Copies, because buffers and readbacks can change after the call.
    let observe descriptors words uploads index readback =
        checkRenderer ()
        observed.Add
            { Descriptors = descriptors; Words = words; Uploads = Array.map Array.copy uploads
              ReadbackIndex = index; Readback = Array.copy readback }
    VirglHost.withRenderer (fun () ->
        let submit =
            Gpu1SubmitImage(fun descriptors words uploads imageIndex ->
                let status = nativeSubmitImage.Invoke(descriptors, words, uploads, imageIndex)
                if status >= 0 then observe descriptors words uploads (-1) Array.empty
                status)
        let read =
            Gpu1Submit(fun descriptors words uploads readbackIndex readback ->
                nativeSubmit.Invoke(descriptors, words, uploads, readbackIndex, readback)
                observe descriptors words uploads readbackIndex readback)
        let transport = Gpu1Transport(submit, read, VirglHost.releaseTexture, true)
        withClient (new VirglDevice(transport) :> IGpuDevice) (fun client -> body client observed))

// --- captures -----------------------------------------------------------------------

type NativeDraw = { Draw: BoundDraw; In: Submission }

/// A capture whose inputs and image were checked without rendering anything.
type Case =
    { Fixture: Fixture
      Draws: BoundDraw list
      /// Checks what the native draws read, given every submission.
      CheckInputs: NativeDraw list -> ResizeArray<Submission> -> unit }

let solid (pixel: byte[]) = Array.init (4 * targetWidth * targetHeight) (fun i -> pixel.[i % 4])

let load name drawCount : Fixture * BoundDraw list =
    let fixture = loadFixture name
    match streams fixture with
    | [ words ] ->
        let draws = drawsIn (fun buffer -> failwithf "%s has constants in buffer %d" name buffer) words
        ensure (sprintf "%s has %d draws, expected %d" name draws.Length drawCount) (draws.Length = drawCount)
        ensure (name + " draws to something other than its target") (draws |> List.forall (fun d -> d.Color = fixture.Target))
        fixture, draws
    | found -> failwithf "%s has %d submissions, expected 1" name found.Length

/// What a stage's constant buffer holds for a draw. The slot must be bound.
let constantsAt label (slot: uint32) (stage: uint32) (draw: BoundDraw) : byte[] =
    match draw.Constants.TryFind((stage, slot)) with
    | Some bytes -> bytes
    | Option.None -> failwithf "%s draw has no constants in stage %d, slot %d" label stage slot

/// Opaque red on the left half, then opaque green on the right, in two draws colored by constants.
/// check gets a label, the slot that holds the guest's constants, and the draws. The guest uses
/// slot 0, which the backend keeps for its own viewport correction, so natively it is slot 1.
let halves name (check: string -> uint32 -> BoundDraw list -> unit) : Case =
    let fixture, draws = load name 2
    check "Guest" 0u draws
    let expected =
        Array.init (targetWidth * targetHeight) (fun i -> if i % targetWidth < targetWidth / 2 then red else green)
        |> Array.concat
    assertPixels (name + " against computed halves") fixture expected fixture.Rgba
    { Fixture = fixture; Draws = draws
      CheckInputs = fun native _ -> check "Native" 1u (native |> List.map (fun n -> n.Draw)) }

/// The color is one fragment constant.
let uniform () : Case =
    halves "uniform.json" (fun label slot draws ->
        let tints =
            draws |> List.map (fun draw ->
                ensure (label + " fragment shader does not read constants")
                    (draw.Shaders |> List.exists (fun (stage, text) -> stage = Pipe.ShaderFragment && text.Contains("CONST[")))
                let constants = constantsAt label slot Pipe.ShaderFragment draw
                ensure (sprintf "%s draw has %d constant bytes" label constants.Length) (constants.Length >= 16)
                List.init 4 (fun i -> BitConverter.ToSingle(constants, 4 * i)))
        ensure (sprintf "%s constants are %A, expected red, then green" label tints)
            (tints = [ [ 1.f; 0.f; 0.f; 1.f ]; [ 0.f; 1.f; 0.f; 1.f ] ]))

/// Each stage's shader declares 256 registers and reads the last. That has the value given by
/// stage, and all others are zero.
let checkLastRegisters label (slot: uint32) (registers: (uint32 * float32[]) list) (draw: BoundDraw) =
    // Mesa leaves out the dimension of slot 0.
    let file = if slot = 0u then "CONST" else sprintf "CONST[%d]" slot
    for stage, value in registers do
        let where = sprintf "%s, stage %d" label stage
        let text =
            match draw.Shaders |> List.filter (fun (s, _) -> s = stage) with
            | [ _, text ] -> text
            | found -> failwithf "%s has %d shaders, expected 1" where found.Length
        ensure (sprintf "%s does not declare 256 registers:\n%s" where text) (text.Contains("DCL " + file + "[0..255]"))
        ensure (sprintf "%s does not read register 255:\n%s" where text) (text.Contains(file + "[255]"))
        if stage = Pipe.ShaderFragment then
            ensure (sprintf "%s has no perspective input:\n%s" where text) (text.Contains "PERSPECTIVE")
        let constants = constantsAt label slot stage draw
        ensure (sprintf "%s has %d constant bytes, expected 4096" where constants.Length) (constants.Length = 4096)
        let actual = Array.init 4 (fun i -> BitConverter.ToSingle(constants, 16 * 255 + 4 * i))
        ensure (sprintf "%s register 255 is %A, expected %A" where actual value) (actual = value)
        ensure (where + " has a nonzero register below 255")
            (constants |> Array.take (16 * 255) |> Array.forall (fun b -> b = 0uy))

/// The color is the product of register 255 of 256 in each stage, the vertex stage's through a
/// perspective varying. Both registers change between the draws, so each draw needs both updates.
let uniformHigh () : Case =
    /// Register 255 by stage, for each draw. All others are zero.
    let last : (uint32 * float32[]) list list =
        [ [ Pipe.ShaderVertex, [| 1.f; 0.f; 1.f; 1.f |]; Pipe.ShaderFragment, [| 1.f; 1.f; 0.f; 1.f |] ]
          [ Pipe.ShaderVertex, [| 1.f; 1.f; 0.f; 1.f |]; Pipe.ShaderFragment, [| 0.f; 1.f; 1.f; 1.f |] ] ]
    halves "uniform-high.json" (fun label slot draws ->
        for number, (draw, registers) in List.indexed (List.zip draws last) do
            checkLastRegisters (sprintf "%s draw %d" label number) slot registers draw)

/// One draw over the whole target that adds up a 1x1 texture for each of 8 fragment units, and
/// of vertexUnits vertex units. If registers is not empty, it gives each stage's register 255
/// of 256, which scales that stage's sum by zero or one in each channel.
let sum name vertexUnits (registers: (uint32 * float32[]) list) (color: byte[]) : Case =
    let fixture, draws = load name 1
    let units = [ Pipe.ShaderFragment, 8; Pipe.ShaderVertex, vertexUnits ]
    /// The texels a stage samples, by slot.
    let sampled label (texels: Map<uint32, byte[]>) (draw: BoundDraw) stage =
        [ for entry in draw.Views do
            if fst entry.Key = stage then
                match texels.TryFind entry.Value with
                | Some texel -> yield texel
                | Option.None -> failwithf "%s samples resource %d, which has no uploaded texel" label entry.Value ]
    let resources (draw: BoundDraw) = [ for entry in draw.Views -> entry.Value ]
    let isTexture handle =
        fixture.Events |> Array.exists (function
            | Create f -> f.[0] = handle && f.[1..5] = [| Pipe.Texture2D; Pipe.FmtR8G8B8A8Unorm; f.[3]; 1u; 1u |]
            | _ -> false)
    let guestTexels =
        Map.ofList [ for event in fixture.Events do
                        match event with
                        | Put(f, data) when isTexture f.[0] -> yield f.[0], data
                        | _ -> () ]
    let guest = List.head draws
    let guestSampled = units |> List.map (fun (stage, _) -> sampled "Guest" guestTexels guest stage)
    for (stage, count), texels in List.zip units guestSampled do
        ensure (sprintf "%s samples %d textures in stage %d, expected %d" name texels.Length stage count) (texels.Length = count)
    let all = List.concat guestSampled
    ensure (name + " samples a texture twice") ((List.distinct (resources guest)).Length = all.Length)
    // So no texture can be missing, or stand in for another, without changing the inputs or the sum.
    ensure (name + " has equal or empty texels") ((List.distinct all).Length = all.Length && all |> List.forall (fun t -> t.[0] > 0uy))
    checkLastRegisters "Guest draw" 0u registers guest
    let scales =
        units |> List.map (fun (stage, _) ->
            match List.tryFind (fun (s, _) -> s = stage) registers with
            | Some(_, scale) -> scale
            | Option.None -> Array.create 4 1.f)
    let total =
        Array.init 4 (fun channel ->
            List.zip scales guestSampled
            |> List.sumBy (fun (scale, texels) ->
                int scale.[channel] * (texels |> List.sumBy (fun (texel: byte[]) -> int texel.[channel]))))
    ensure (sprintf "%s texels add up to %A, expected %A" name total color) (total = Array.map int color)
    assertPixels (name + " against the computed sum") fixture (solid color) fixture.Rgba

    let checkInputs (native: NativeDraw list) (observed: ResizeArray<Submission>) =
        // Textures persist on the GPU: a staging texture, uploaded with the submission, is copied into each.
        let texels =
            Map.ofList [ for s in observed do
                            for p in packets s.Words do
                                if p.Cmd = ContextCmd.ResourceCopyRegion then
                                    let _, data = s.Resource(s.Words.[p.Offset + 6])
                                    if data.Length = 4 then yield s.Words.[p.Offset + 1], data ]
        let { Draw = draw; In = submission } = List.head native
        for (stage, _), expected in List.zip units guestSampled do
            let actual = sampled "Native draw" texels draw stage
            ensure (sprintf "Native stage %d samples %A, expected %A" stage actual expected) (List.sort actual = List.sort expected)
        // Slot 0 is the backend's own, so natively the guest's constants are in slot 1.
        checkLastRegisters "Native draw" 1u registers draw
        let uniformSlots = [ for entry in draw.UniformBuffers -> entry.Key ]
        ensure (sprintf "Native draw has uniform buffers at (stage, slot) %A" uniformSlots)
            (List.sort uniformSlots = List.sort [ for stage, _ in registers -> stage, 1u ])
        // The frontend packs the constants of both stages into one buffer, bound as two ranges.
        let uniformBuffers = List.distinct [ for entry in draw.UniformBuffers -> entry.Value ]
        let uniformCount = if registers.IsEmpty then 0 else 1
        ensure (sprintf "Native draw binds uniform buffers %A, expected %d distinct" uniformBuffers uniformCount)
            (uniformBuffers.Length = uniformCount)
        // The driver binds an interleaved vertex buffer once per vertex element, so its ID repeats.
        // Apart from the uniform buffer, nothing else may.
        let vertexBuffer =
            match List.distinct draw.VertexBuffers with
            | [ buffer ] -> buffer
            | found -> failwithf "Native draw binds vertex buffers %A, expected 1 distinct" found
        let bound = draw.Color :: vertexBuffer :: uniformBuffers @ resources draw
        let expectedCount = all.Length + 2 + uniformCount
        ensure (sprintf "Native draw binds %A, expected %d distinct resources" bound expectedCount)
            (bound.Length = expectedCount && (List.distinct bound).Length = bound.Length)
        ensure (sprintf "Native draw has descriptors %A for resources %A" submission.Resources bound)
            (List.sort submission.Resources = List.sort bound)
        printfn "  %d native descriptors, %d fragment and %d vertex textures, %d uniform buffers"
            bound.Length 8 vertexUnits uniformCount
    { Fixture = fixture; Draws = draws; CheckInputs = checkInputs }

let eight () = sum "eight.json" 0 [] [| 0x24uy; 0x64uy; 0x08uy; 0xFFuy |]
let mixed () = sum "mixed.json" 8 [] [| 0x88uy; 0x88uy; 0x10uy; 0xFFuy |]

/// Mixed and uniform-high in one draw. The vertex sum loses its green and the fragment sum its
/// red, so constants that are lost or swapped between the stages change the color.
let combined () =
    let registers =
        [ Pipe.ShaderVertex, [| 1.f; 0.f; 1.f; 1.f |]
          Pipe.ShaderFragment, [| 0.f; 1.f; 1.f; 1.f |] ]
    sum "combined.json" 8 registers [| 0x64uy; 0x64uy; 0x10uy; 0xFFuy |]

/// The driver's key for the persistent D24S8 storage that a native draw is attached to.
let stencilKey (native: NativeDraw) : uint32 =
    let descriptor, upload = native.In.Resource native.Draw.Depth
    ensure "Native depth attachment is not D24S8" (descriptor.[2] = 5u) // Gpu/1 format code
    ensure "Native depth attachment is not persistent" (int descriptor.[7] < 0 && upload.Length = 0)
    descriptor.[7]

/// A triangle that only marks stencil, then red over the whole target where it is marked.
let stencil () : Case =
    let fixture, draws = load "stencil.json" 2
    let faces : StencilFace option list =
        [ Some { Func = Pipe.FuncNever; Fail = Pipe.StencilReplace; Writes = 0x0Fu; Reference = 0xA5u }
          Some { Func = Pipe.FuncEqual; Fail = Pipe.StencilKeep; Writes = 0u; Reference = 5u } ]
    let checkFaces label (draws: BoundDraw list) =
        let actual = draws |> List.map (fun draw -> draw.Stencil)
        ensure (sprintf "%s stencil state is %A, expected %A" label actual faces) (actual = faces)
    checkFaces "Guest" draws
    match fixture.Events |> Array.choose (function Create f when f.[2] = Pipe.FmtS8UintZ24Unorm -> Some f | _ -> Option.None) with
    | [| f |] ->
        ensure "stencil.json does not have a 32x24 depth-stencil target"
            (f.[1] = Pipe.Texture2D && f.[3] = Pipe.BindDepthStencil && f.[4..5] = [| uint32 targetWidth; uint32 targetHeight |])
        ensure "stencil.json draws without its D24S8 target" (draws |> List.forall (fun draw -> draw.Depth = f.[0]))
    | found -> failwithf "stencil.json has %d D24S8 resources, expected 1" found.Length
    assertPixels "stencil.json against triangle.json" fixture (loadFixture "triangle.json").Rgba fixture.Rgba
    let pixels = Array.chunkBySize 4 fixture.Rgba
    let count color = pixels |> Array.filter (fun pixel -> pixel = color) |> Array.length
    ensure (sprintf "stencil.json has %d red and %d blue pixels, expected 210 and 558" (count red) (count blue))
        (count red = 210 && count blue = 558)
    let checkInputs (native: NativeDraw list) _ =
        checkFaces "Native" (native |> List.map (fun n -> n.Draw))
        ensure "Native draws use different D24S8 storage" ((native |> List.map stencilKey |> List.distinct).Length = 1)
    { Fixture = fixture; Draws = draws; CheckInputs = checkInputs }

// --- replay ------------------------------------------------------------------------

/// The last pixels read natively must be the whole of this color target, and match exactly.
let assertReadback label (fixture: Fixture) (expected: byte[]) (color: uint32) (observed: ResizeArray<Submission>) =
    match observed |> Seq.tryFindBack (fun s -> s.Readback.Length > 0) with
    | Option.None -> failwithf "%s: nothing was read back natively" label
    | Some s ->
        let width, height = s.Descriptors.[9 * s.ReadbackIndex + 4], s.Descriptors.[9 * s.ReadbackIndex + 5]
        ensure (sprintf "%s: native readback is %dx%d" label width height) (width = uint32 targetWidth && height = uint32 targetHeight)
        ensure (label + ": native readback is not of the color target") (List.contains color s.Resources)
        assertPixels (label + ", raw native readback") fixture expected s.Readback

/// Exactly the captured draws ran natively, each with two recompiled shaders and the captured
/// inputs, and left the captured image.
let assertNative (case: Case) (observed: ResizeArray<Submission>) : NativeDraw list =
    assertTranslated case.Fixture (ResizeArray(observed |> Seq.map (fun s -> s.Words, s.Readback)))
    let native =
        [ for s in observed do
            for draw in drawsIn (fun buffer -> snd (s.Resource buffer)) s.Words do yield { Draw = draw; In = s } ]
    ensure (sprintf "%d native draws, expected %d" native.Length case.Draws.Length) (native.Length = case.Draws.Length)
    for { Draw = draw }, guest in List.zip native case.Draws do
        // assertTranslated ruled out the guest's own shaders.
        ensure "Native draw lacks its own vertex or fragment shader" (stagesOf draw.Shaders = bothStages)
        ensure (sprintf "Native draw has vertices %d+%d, expected %d+%d" draw.First draw.Count guest.First guest.Count)
            (draw.First = guest.First && draw.Count = guest.Count)
    case.CheckInputs native observed
    assertReadback "Final image" case.Fixture case.Fixture.Rgba (List.last native).Draw.Color observed
    printfn "  %s: %d native draws in %d submissions, 0 of %d raw bytes differ"
        case.Fixture.Name native.Length observed.Count case.Fixture.Rgba.Length
    native

/// Neither feature is on by default. SoftwareDevice has no descriptor limit, but no stencil either.
let softwareProfile : Rbt.Gpu.Frontends.Virgl.Profile = { Stencil = false; ExtendedDescriptors = true }
let hardwareProfile : Rbt.Gpu.Frontends.Virgl.Profile = { Stencil = true; ExtendedDescriptors = true }

let replay profile (case: Case) (client: IGpuDevice) =
    use ctx = new Context(client, profile)
    for event in case.Fixture.Events do apply ctx event
    shows ctx case.Fixture "Render readback" case.Fixture.Rgba

let software (case: Case) =
    withClient (Rbt.Gpu.Software.SoftwareDevice.create () |> ok "Software device") (replay softwareProfile case)

let hardware (case: Case) =
    virgl (fun client observed ->
        replay hardwareProfile case client
        assertNative case observed |> ignore)

/// The stream cut after its first draw, with a readback in between, so that the second draw
/// depends on stencil that an earlier submission left on the GPU.
let splitStencil () =
    let case = stencil ()
    let fixture = case.Fixture
    virgl (fun client observed ->
        use ctx = new Context(client, hardwareProfile)
        for event in fixture.Events do
            match event with
            | Submit words ->
                let first = packets words |> List.find (fun p -> p.Cmd = ContextCmd.DrawVbo)
                let marking, filling = Array.splitAt (first.Offset + first.PayloadLen + 1) words
                ctx.Submit marking |> ok "Stream up to the first draw"
                shows ctx fixture "After the first draw" (solid blue)
                let target = observed |> Seq.collect (fun s -> drawsIn (fun b -> snd (s.Resource b)) s.Words) |> Seq.last
                assertReadback "After the first draw" fixture (solid blue) target.Color observed
                ctx.Submit filling |> ok "Stream after the first draw"
            | _ -> apply ctx event
        shows ctx fixture "After the second draw" fixture.Rgba
        // Among other things, this checks that both draws use the same persistent storage.
        let native = assertNative case observed
        let isFirst (s: Submission) = obj.ReferenceEquals(s, native.[0].In)
        ensure "Both draws ran in one native submission" (not (isFirst native.[1].In))
        for s in observed |> Seq.skipWhile (isFirst >> not) |> Seq.skip 1 do
            for p in packets s.Words do
                ensure "Stencil was cleared again after the first draw"
                    (p.Cmd <> ContextCmd.Clear || s.Words.[p.Offset + 1] &&& Pipe.ClearStencil = 0u))

#if VIRGL_BROKER_PROBE
/// The OS broker's built-in probe must be exactly combined.json, as unframed VGW1 requests and
/// the image they must produce. src/Frontends/VirglWorker.fs describes the requests.
let brokerProbe () =
    let fixture = loadFixture "combined.json"
    let ofWords (words: uint32[]) = words |> Array.collect (fun word -> BitConverter.GetBytes word)
    let expected =
        [| yield 1u, 0u, Array.empty // OPEN
           for event in fixture.Events do
               match event with
               | Create f -> yield 2u, f.[0], ofWords f.[1..]
               | Put(f, data) ->
                   // WRITE has no fields for these, so it can only stand for a packed 2D transfer.
                   ensure (sprintf "combined.json has a put that WRITE cannot express: %A" f)
                       (f.[1] = 0u && f.[4] = 0u && f.[7] = 1u && f.[9] = 0u && int (f.[8] * f.[6]) = data.Length)
                   yield 3u, f.[0], Array.append (ofWords [| f.[2]; f.[3]; f.[5]; f.[6] |]) data
               | Submit words -> yield 4u, 0u, ofWords words
               | Unref handle -> failwithf "combined.json unexpectedly destroys resource %d" handle
           yield 5u, fixture.Target, Array.empty // READ
           yield 7u, 0u, Array.empty |] // CLOSE
        |> Array.mapi (fun i (op, id, payload: byte[]) ->
            // The probe uses epoch 1 and context 1, and each resource's ID as its generation.
            let header = [| 0x31574756u; op; 1u; uint32 (i + 1); 1u; id; id; uint32 payload.Length |]
            Array.append (ofWords header) payload)
    let actual = VirglProbe.requests ()
    ensure (sprintf "combined.json makes %d requests and the broker probe has %d, expected 39" expected.Length actual.Length)
        (expected.Length = 39 && actual.Length = 39)
    for i in 0 .. expected.Length - 1 do
        if actual.[i] <> expected.[i] then
            let same = Seq.zip actual.[i] expected.[i] |> Seq.takeWhile (fun (a, e) -> a = e) |> Seq.length
            failwithf "Broker probe request %d differs from combined.json at byte %d: %d bytes, expected %d"
                (i + 1) same actual.[i].Length expected.[i].Length
    assertPixels "Broker probe image against combined.json" fixture fixture.Rgba (VirglProbe.expected ())
#endif

// Every case runs, on a device of its own, so one failure cannot hide another.
let cases =
    [ "Software uniform", (uniform >> software)
      "Software uniform-high", (uniformHigh >> software)
      "Software eight", (eight >> software)
      "Software mixed", (mixed >> software)
      "Software combined", (combined >> software)
      "VirGL uniform", (uniform >> hardware)
      "VirGL uniform-high", (uniformHigh >> hardware)
      "VirGL eight", (eight >> hardware)
      "VirGL mixed", (mixed >> hardware)
      "VirGL combined", (combined >> hardware)
      "VirGL stencil", (stencil >> hardware)
      "VirGL stencil across submissions", splitStencil
#if VIRGL_BROKER_PROBE
      "Broker probe matches combined.json", brokerProbe
#endif
    ]

let failures =
    cases |> List.filter (fun (name, check) ->
        try
            check ()
            printfn "PASS: %s" name
            false
        with error ->
            eprintfn "FAIL: %s: %O" name error
            true)

printfn "%d of %d cases passed" (cases.Length - failures.Length) cases.Length
if not failures.IsEmpty then exit 1
