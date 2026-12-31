// Stencil state and references on the VirGL wire. Expected words are literals worked out
// from virgl_protocol.h and p_defines.h. No binaries, driver, renderer or VM required.
// dotnet fsi --exec tests/VirglStencilEncoding.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "../src/Core/IrBinary.fs"
#load "../src/Core/Device.fs"
#load "../src/Backends/Virgl.fs"
#load "../src/Backends/VirglDevice.fs"

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl

exception TestFailed of string
let check label ok = if not ok then raise (TestFailed label)
let same label expected actual =
    if expected <> actual then raise (TestFailed(sprintf "%s: expected %A, got %A" label expected actual))
let rejects label action =
    let rejected =
        try
            action ()
            false
        with :? InvalidOperationException -> true
    check (label + " was accepted") rejected
let test name body =
    body ()
    printfn "PASS %s" name

let decode words =
    match decodeAndValidateStream words with
    | Ok packets -> packets
    | Error e -> raise (TestFailed e)
let packetsWhere predicate (words: uint32[]) =
    decode words
    |> List.filter predicate
    |> List.map (fun p -> words.[p.Offset .. p.Offset + p.PayloadLen])
let packetsOf cmd words = packetsWhere (fun p -> p.Cmd = cmd) words
let dsaPackets words =
    packetsWhere (fun p -> p.Cmd = ContextCmd.CreateObject && p.ObjType = ObjectType.Dsa) words

/// The reference word in effect at each draw of a stream run in a fresh context.
let drawRefs (words: uint32[]) =
    let seen = List<uint32 option>()
    let mutable current : uint32 option = Option.None
    for p in decode words do
        if p.Cmd = ContextCmd.SetStencilRef then current <- Some words.[p.Offset + 1]
        elif p.Cmd = ContextCmd.DrawVbo then seen.Add current
    List.ofSeq seen

let face compare fail depthFail pass read write : StencilFaceState =
    { Compare = compare; FailOp = fail; DepthFailOp = depthFail; PassOp = pass; ReadMask = read; WriteMask = write }
let keep = StencilOperation.Keep
/// Encodes to 1: enabled, never passes, keeps everything, both masks zero.
let neutral = face CompareFunction.Never keep keep keep 0uy 0uy

// Every field of the two sides differs.
let mixed : StencilState =
    { Front = face CompareFunction.Less StencilOperation.Replace StencilOperation.Invert StencilOperation.IncrementWrap 0xA5uy 0x3Cuy
      Back = face CompareFunction.NotEqual StencilOperation.DecrementClamp StencilOperation.DecrementWrap StencilOperation.Zero 0x0Fuy 0xF0uy }
let mixedFront, mixedBack = 0x0794BEA3u, 0x1E01F8CBu

// --- Encoder --------------------------------------------------------------------

test "DSA without stencil is unchanged" (fun () ->
    let cb = VirglCommandBuffer()
    cb.CreateDsa(9u, true, true, CompareFunction.Less)
    same "words" [| 0x00050301u; 9u; 7u; 0u; 0u; 0u |] (cb.ToArray()))

test "DSA packs both sides independently" (fun () ->
    let cb = VirglCommandBuffer()
    cb.CreateDsa(9u, true, true, CompareFunction.LessEqual, mixed)
    same "words" [| 0x00050301u; 9u; 0xFu; mixedFront; mixedBack; 0u |] (cb.ToArray()))

test "Every compare function, operation and mask has its own bits" (fun () ->
    let expect label word side =
        let encode (state: StencilState) =
            let cb = VirglCommandBuffer()
            cb.CreateDsa(1u, false, false, CompareFunction.Never, state)
            (cb.ToArray()).[2..]
        same (label + " front") [| 0u; word; 1u; 0u |] (encode { Front = side; Back = neutral })
        same (label + " back") [| 0u; 1u; word; 0u |] (encode { Front = neutral; Back = side })
        same (label + " both") [| 0u; word; word; 0u |] (encode { Front = side; Back = side })

    for compare, word in [
        CompareFunction.Never, 0x1u
        CompareFunction.Less, 0x3u
        CompareFunction.Equal, 0x5u
        CompareFunction.LessEqual, 0x7u
        CompareFunction.Greater, 0x9u
        CompareFunction.NotEqual, 0xBu
        CompareFunction.GreaterEqual, 0xDu
        CompareFunction.Always, 0xFu ] do
        expect (string compare) word (face compare keep keep keep 0uy 0uy)

    // Operation, then the word with it as the fail, pass and depth-fail operation.
    for op, fail, pass, depthFail in [
        StencilOperation.Keep, 0x01u, 0x001u, 0x0001u
        StencilOperation.Zero, 0x11u, 0x081u, 0x0401u
        StencilOperation.Replace, 0x21u, 0x101u, 0x0801u
        StencilOperation.IncrementClamp, 0x31u, 0x181u, 0x0C01u
        StencilOperation.DecrementClamp, 0x41u, 0x201u, 0x1001u
        StencilOperation.IncrementWrap, 0x51u, 0x281u, 0x1401u
        StencilOperation.DecrementWrap, 0x61u, 0x301u, 0x1801u
        StencilOperation.Invert, 0x71u, 0x381u, 0x1C01u ] do
        expect (string op + " fail") fail (face CompareFunction.Never op keep keep 0uy 0uy)
        expect (string op + " pass") pass (face CompareFunction.Never keep keep op 0uy 0uy)
        expect (string op + " depth fail") depthFail (face CompareFunction.Never keep op keep 0uy 0uy)

    expect "read mask" 0x001FE001u (face CompareFunction.Never keep keep keep 0xFFuy 0uy)
    expect "write mask" 0x1FE00001u (face CompareFunction.Never keep keep keep 0uy 0xFFuy))

// --- Device ---------------------------------------------------------------------

/// Records submissions. Nothing is executed.
type Recorder() =
    let streams = List<uint32[]>()
    member _.Streams = streams
    interface IVirglTransport with
        member _.DeviceName = "recorder"
        member _.CreateResource(_, _) = ()
        member _.DestroyResource _ = ()
        member _.UploadResource(_, _, _, _, _, _, _, _, _, _) = ()
        member _.DownloadResource(_, _, _, _, _, _, _, _, _, _) = ()
        member _.Submit3d words =
            streams.Add words
            uint64 streams.Count
        member _.WaitFence(_, _) = true

let vec4 = Vec(F32, 4)
/// Passes input 0 to output 0, and to the position in a vertex shader.
let passThrough stage : Kernel =
    let b = Builder()
    let value = b.Fresh()
    b.Emit(Instr.LoadInput(value, vec4, 0))
    if stage = Stage.Vertex then b.Emit(Instr.StoreBuiltin(Builtin.Position, value))
    b.Emit(Instr.StoreOutput(0, value))
    b.Emit Instr.Return
    { Name = "main"; Stage = stage
      Inputs = [ { Index = 0; Ty = vec4; Name = "a" } ]
      Outputs = [ { Index = 0; Ty = vec4; Name = "b" } ]
      Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId }

type Scene() =
    let transport = Recorder()
    let dev = new VirglDevice(transport) :> IGpuDevice
    let shader stage =
        match dev.CreateShaderModule { Source = IrKernel(passThrough stage); Label = "" } with
        | Ok m -> m
        | Error e -> raise (TestFailed e)
    let vs = shader Stage.Vertex
    let fs = shader Stage.Fragment
    let vertices = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Vertex; Label = "" }
    let view format viewFormat =
        let texture =
            dev.CreateTexture {
                Width = 16u; Height = 16u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                Dimension = TextureDimension.D2; Format = format
                Usage = TextureUsage.RenderAttachment; Label = "" }
        dev.CreateTextureView(texture, {
            Format = viewFormat; BaseMipLevel = 0u; MipLevelCount = 1u
            BaseArrayLayer = 0u; ArrayLayerCount = 1u })
    let color = view TextureFormat.RGBA8Unorm Option.None
    let depthStencil = view TextureFormat.Depth24PlusStencil8 Option.None
    let describe (depthFormat: TextureFormat option) : RenderPipelineDescriptor =
        let depthState format : DepthStencilState =
            { Format = format; DepthWriteEnabled = true; DepthCompare = CompareFunction.LessEqual }
        { BindGroupLayouts = [||]
          VertexShader = vs; VertexEntryPoint = "main"
          VertexBuffers =
            [| { ArrayStride = 16UL; StepMode = VertexStepMode.Vertex
                 Attributes = [| { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u } |] } |]
          FragmentShader = Some fs; FragmentEntryPoint = "main"
          Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
          Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
          DepthStencil = Option.map depthState depthFormat
          Label = "" }

    member _.Device = dev
    member _.Streams = transport.Streams
    member _.DepthStencil = depthStencil
    member _.View(format, viewFormat) = view format viewFormat
    member _.TryStencil depthFormat = (dev :?> IStencilDevice).CreateStencilRenderPipeline(describe depthFormat, mixed)
    member this.Stencil() =
        match this.TryStencil(Some TextureFormat.Depth24PlusStencil8) with
        | Ok p -> p
        | Error e -> raise (TestFailed e)
    member _.Plain() =
        match dev.CreateRenderPipeline(describe (Some TextureFormat.Depth24PlusStencil8)) with
        | Ok p -> p
        | Error e -> raise (TestFailed e)
    /// Begin a pass that clears color, depth and stencil (to 0x80).
    member _.Begin(enc: IGpuCommandEncoder, depth: GpuTextureView option) =
        let attach view : RenderPassDepthStencilAttachment =
            { View = view
              DepthLoadOp = LoadOp.Clear; DepthStoreOp = StoreOp.Store; DepthClearValue = 1.0f
              StencilLoadOp = LoadOp.Clear; StencilStoreOp = StoreOp.Store; StencilClearValue = 0x80u }
        let pass =
            enc.BeginRenderPass {
                ColorAttachments =
                    [| { View = color; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                         ClearValue = { R = 0.0f; G = 0.0f; B = 0.0f; A = 1.0f } } |]
                DepthStencilAttachment = Option.map attach depth
                Label = "" }
        pass.SetVertexBuffer(0u, vertices, 0UL)
        pass
    interface IDisposable with
        member _.Dispose() = dev.Dispose()

let setRefs (pass: IGpuRenderPass) front back = (pass :?> IStencilRenderPass).SetStencilReferences(front, back)
let draw (pass: IGpuRenderPass) = pass.Draw(3u, 1u, 0u, 0u)

test "Only stencil pipelines carry stencil words" (fun () ->
    use scene = new Scene()
    scene.Stencil() |> ignore
    scene.Plain() |> ignore
    scene.Device.WaitIdle()
    let dsa = Seq.exactlyOne scene.Streams |> dsaPackets |> List.map (fun p -> p.[2..])
    same "DSA words" [ [| 0xFu; mixedFront; mixedBack; 0u |]; [| 0xFu; 0u; 0u; 0u |] ] dsa)

test "References are per side and per pass" (fun () ->
    use scene = new Scene()
    let stencil, plain = scene.Stencil(), scene.Plain()
    let enc = scene.Device.CreateCommandEncoder()
    let inPass body =
        let pass = scene.Begin(enc, Some scene.DepthStencil)
        body pass
        pass.End()
    inPass (fun pass ->
        pass.SetPipeline stencil
        setRefs pass 0x12uy 0x34uy
        draw pass)
    inPass (fun pass -> // back to the default
        pass.SetPipeline stencil
        draw pass
        draw pass)
    inPass (fun pass -> // set before the pipeline, and kept when it is set again
        pass.SetStencilReference 0x56u
        pass.SetPipeline stencil
        draw pass
        pass.SetPipeline stencil
        draw pass)
    inPass (fun pass -> // no stencil, so no reference commands
        pass.SetPipeline plain
        draw pass)
    scene.Device.Submit [| enc.Finish() |] |> ignore

    let enc = scene.Device.CreateCommandEncoder()
    let pass = scene.Begin(enc, Some scene.DepthStencil)
    pass.SetPipeline stencil
    draw pass
    pass.End()
    scene.Device.Submit [| enc.Finish() |] |> ignore

    let first, second = scene.Streams.[0], scene.Streams.[1]
    same "reference packets"
         [ [| 0x0001000Du; 0x3412u |]; [| 0x0001000Du; 0u |]; [| 0x0001000Du; 0x5656u |] ]
         (packetsOf ContextCmd.SetStencilRef first)
    same "references at draws"
         [ Some 0x3412u; Some 0u; Some 0u; Some 0x5656u; Some 0x5656u; Some 0x5656u ]
         (drawRefs first)
    same "references after another submission" [ Some 0u ] (drawRefs second)
    for clear in packetsOf ContextCmd.Clear first do
        same "cleared buffers" 7u clear.[1]
        same "stencil clear value" 0x80u clear.[8])

test "Invalid stencil targets are rejected without side effects" (fun () ->
    use scene = new Scene()
    let stencil = scene.Stencil()
    scene.Device.WaitIdle()
    let submitted = scene.Streams.Count
    for format in [ Option.None; Some TextureFormat.Depth24Plus; Some TextureFormat.Depth32Float ] do
        match scene.TryStencil format with
        | Error _ -> ()
        | Ok _ -> raise (TestFailed(sprintf "a stencil pipeline for %A was accepted" format))

    let enc = scene.Device.CreateCommandEncoder()
    for label, depth in [
        "no attachment", Option.None
        "depth-only attachment", Some(scene.View(TextureFormat.Depth32Float, Option.None))
        "stencil view of a depth-only texture",
            Some(scene.View(TextureFormat.Depth24Plus, Some TextureFormat.Depth24PlusStencil8)) ] do
        let pass = scene.Begin(enc, depth)
        rejects label (fun () -> pass.SetPipeline stencil)
    // This would submit any object commands that were left pending.
    scene.Device.WaitIdle()
    same "submissions" submitted scene.Streams.Count)

test "Splitting a pass keeps its stencil state and references" (fun () ->
    use scene = new Scene()
    let stencil = scene.Stencil()
    let enc = scene.Device.CreateCommandEncoder()
    let pass = scene.Begin(enc, Some scene.DepthStencil)
    pass.SetPipeline stencil
    draw pass
    draw pass
    setRefs pass 0xA1uy 0x5Euy
    draw pass
    draw pass
    pass.SetStencilReference 0x77u
    draw pass
    pass.End()
    scene.Device.Submit [| enc.Finish() |] |> ignore

    let words = Seq.exactlyOne scene.Streams
    // Room for the first draw and the clear before it, so every draw gets its own part.
    let budget =
        decode words
        |> List.find (fun p -> p.Cmd = ContextCmd.DrawVbo)
        |> fun p -> p.Offset + p.PayloadLen + 1
    let parts = DrawBudget.split budget words |> List.ofArray
    same "references in fresh contexts"
         [ [ Some 0u ]; [ Some 0u ]; [ Some 0x5EA1u ]; [ Some 0x5EA1u ]; [ Some 0x7777u ] ]
         (List.map drawRefs parts)
    for part in parts do
        let dsa = List.exactlyOne (dsaPackets part)
        same "DSA words" [| 0xFu; mixedFront; mixedBack; 0u |] dsa.[2..]
        check "DSA is bound" (packetsOf ContextCmd.BindObject part |> List.contains [| 0x00010302u; dsa.[1] |]))
