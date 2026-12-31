// dotnet fsi tests/RenderStencil.fsx
// Opt-in stencil commands: wire format, and refusal by a backend without stencil.
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "../src/Render/Protocol.fs" "../src/Render/Codec.fs" "../src/Render/Client.fs" "../src/Render/Provider.fs" "../src/Render/Transport.fs"

open System
open Gpu.Ir
open Rbt.Gpu
open Rbt.Gpu.Device
open Rbt.Gpu.Render

// Device.CullMode.None shadows Option.None, so options are always qualified here.
type Cmd = Protocol.Command
type Op = StencilOperation

let ensure label condition = if not condition then failwith label
let unwrap label = function Ok value -> value | Error message -> failwithf "%s: %s" label message
let expectMessage label (parts: string list) (message: string) =
    for part in parts do
        ensure (sprintf "%s: '%s' does not mention '%s'" label message part) (message.Contains(part, StringComparison.OrdinalIgnoreCase))
let software () = Software.SoftwareDevice.create () |> unwrap "software device"
let encode commands = Codec.encode commands |> unwrap "encode"

// --- shared scene: the left half of a 4x4 depth target, drawn at depth 0.25 ---

let vec4 = Vec(F32, 4)
let position: InputDecl = { Index=0; Ty=vec4; Name="position" }
let vertex: Kernel =
    { Name="main"; Stage=Stage.Vertex; Inputs=[position]; Outputs=[]; Textures=[]; Uniforms=[]; Buffers=[]; SharedBytes=0; NextId=1
      Body={ Instrs=[Instr.LoadInput(0,vec4,0); Instr.StoreBuiltin(Builtin.Position,0); Instr.Return] } }
let fragment: Kernel =
    { vertex with Stage=Stage.Fragment; Inputs=[]; Outputs=[{ Index=0; Ty=vec4; Name="color" }]
                  Body={ Instrs=[Instr.Const(0,vec4,CVec [CF32 1.f; CF32 1.f; CF32 1.f; CF32 1.f]); Instr.StoreOutput(0,0); Instr.Return] } }
let vertices: byte[] =
    [| for x, y in [-1.f,-1.f; -1.f,1.f; 0.f,-1.f; 0.f,1.f] do
           for v in [x; y; 0.25f; 1.f] do yield! BitConverter.GetBytes(v: float32) |]
let descriptor (shader: GpuShaderModule) format : RenderPipelineDescriptor =
    { BindGroupLayouts=[||]; VertexShader=shader; VertexEntryPoint="main"; FragmentShader=Option.None; FragmentEntryPoint="main"
      VertexBuffers=[|{ ArrayStride=16UL; StepMode=VertexStepMode.Vertex; Attributes=[|{ Format=Float32x4; Offset=0UL; ShaderLocation=0u }|] }|]
      Targets=[||]; Primitive={ Topology=TriangleStrip; FrontFace=CCW; CullMode=CullMode.None }
      DepthStencil=Some { Format=format; DepthWriteEnabled=true; DepthCompare=Less }; Label="depth" }
let image format : TextureDescriptor =
    { Width=4u; Height=4u; DepthOrArrayLayers=1u; MipLevelCount=1u; Dimension=D2; Format=format
      Usage=TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label="depth" }
let whole: TextureViewDescriptor =
    { Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u }
let passOn view : RenderPassDescriptor =
    { ColorAttachments=[||]; Label="depth"
      DepthStencilAttachment=Some { View=view; DepthLoadOp=Clear; DepthStoreOp=Store; DepthClearValue=1.f
                                    StencilLoadOp=Clear; StencilStoreOp=Store; StencilClearValue=0x5au } }
let storage usage : BufferDescriptor = { Size=64UL; Usage=usage ||| BufferUsage.CopyDst; Label="depth" }
/// Packed D24S8: ordinary depth writes keep the cleared stencil byte.
let expected: byte[] =
    [| for _ in 1..4 do
           for texel in [0x5a400000u; 0x5a400000u; 0x5affffffu; 0x5affffffu] do yield! BitConverter.GetBytes(texel: uint32) |]

// Every field differs from its neighbours and from the other face.
let state: StencilState =
    { Front={ Compare=Less; FailOp=Op.Replace; DepthFailOp=Op.IncrementClamp; PassOp=Op.DecrementClamp; ReadMask=0x0fuy; WriteMask=0xa0uy }
      Back={ Compare=GreaterEqual; FailOp=Op.Invert; DepthFailOp=Op.IncrementWrap; PassOp=Op.DecrementWrap; ReadMask=0xf0uy; WriteMask=0x05uy } }
let extension = [| 1uy; 2uy; 3uy; 4uy; 0x0fuy; 0xa0uy; 6uy; 5uy; 6uy; 7uy; 0xf0uy; 0x05uy |]

// --- wire format, from handcrafted packets --------------------------------------

let wire () =
    let i32 (v: int) = BitConverter.GetBytes v
    let u64 (v: uint64) = BitConverter.GetBytes v
    let text (s: string) = Array.append (i32 s.Length) (Text.Encoding.ASCII.GetBytes s)
    let packet (tag: uint16) body = Array.concat [ "RGCS"B; [|1uy; 0uy; 0uy; 0uy|]; i32 1; BitConverter.GetBytes tag; body ]
    // Pipeline 6, shader 5, one float32x4 vertex buffer, triangle strip, D24S8 with depth write and Less.
    let legacy =
        Array.concat [ u64 6UL; i32 0; u64 5UL; text "main"; i32 1; u64 16UL; [|0uy|]; i32 1; [|3uy|]; u64 0UL; i32 0
                       [|0uy|]; text "main"; i32 0; [|4uy; 0uy; 0uy|]; [|1uy; 11uy; 1uy; 1uy|]; text "depth" ]
    let stencil bytes = packet 0x0016us (Array.append legacy bytes)
    let decode bytes = match Codec.decode bytes with Ok [|c|] -> c | other -> failwithf "Expected one command: %A" other
    let reject label part bytes =
        match Codec.decode bytes with
        | Error message -> expectMessage label [part] message
        | Ok _ -> failwithf "%s: accepted" label
    let desc = descriptor { Id=5UL } Depth24PlusStencil8

    match decode (packet 0x0012us legacy) with
    | Cmd.CreateRenderPipeline(h, d) when h.Id = 6UL && d = desc -> ()
    | other -> failwithf "Legacy pipeline: %A" other
    match decode (stencil extension) with
    | Cmd.CreateStencilRenderPipeline(h, d, s) when h.Id = 6UL && d = desc && s = state -> ()
    | other -> failwithf "Stencil pipeline: %A" other
    ensure "Legacy pipeline encoding" (encode [| Cmd.CreateRenderPipeline({ Id=6UL }, desc) |] = packet 0x0012us legacy)
    ensure "Stencil pipeline encoding" (encode [| Cmd.CreateStencilRenderPipeline({ Id=6UL }, desc, state) |] = stencil extension)

    let compares = [| Never; Less; Equal; LessEqual; Greater; NotEqual; GreaterEqual; Always |]
    let operations = [| Op.Keep; Op.Zero; Op.Replace; Op.IncrementClamp; Op.DecrementClamp; Op.Invert; Op.IncrementWrap; Op.DecrementWrap |]
    let patch at value = stencil (Array.mapi (fun i old -> if i = at then value else old) extension)
    for start, face in [0, (fun (s: StencilState) -> s.Front); 6, (fun (s: StencilState) -> s.Back)] do
        let check at tag (matches: StencilFaceState -> bool) =
            let bytes = patch (start + at) (byte tag)
            let command = decode bytes
            match command with
            | Cmd.CreateStencilRenderPipeline(_, _, s) when matches (face s) -> ()
            | other -> failwithf "Extension byte %d = %d: %A" (start + at) tag other
            ensure "Patched pipeline changed when re-encoded" (encode [|command|] = bytes)
        for tag in 0..7 do
            check 0 tag (fun f -> f.Compare = compares.[tag])
            check 1 tag (fun f -> f.FailOp = operations.[tag])
            check 2 tag (fun f -> f.DepthFailOp = operations.[tag])
            check 3 tag (fun f -> f.PassOp = operations.[tag])
        for at, part in [0, "compare"; 1, "stencil operation"; 2, "stencil operation"; 3, "stencil operation"] do
            for value in [8uy; 0xffuy] do reject (sprintf "extension byte %d = %d" (start + at) value) part (patch (start + at) value)
    for length in 0..extension.Length-1 do reject (sprintf "extension cut to %d" length) "truncated" (stencil extension.[0..length-1])
    reject "long extension" "trailing" (stencil (Array.append extension [|0uy|]))
    reject "extension on the legacy tag" "trailing" (packet 0x0012us (Array.append legacy extension))

    let split = packet 0x020Dus [|0x12uy; 0xa5uy|]
    match decode split, decode (packet 0x0209us [|0xa5uy; 1uy; 0uy; 0uy|]) with
    | Cmd.SetStencilReferences(0x12uy, 0xa5uy), Cmd.SetStencilReference 0x1a5u -> ()
    | other -> failwithf "Stencil references: %A" other
    ensure "Split reference encoding" (encode [| Cmd.SetStencilReferences(0x12uy, 0xa5uy) |] = split)
    for length in 0..1 do reject "short references" "truncated" (packet 0x020Dus (Array.zeroCreate length))
    printfn "PASS: stencil wire format"

// --- provider over the real software device ---------------------------------------

let provider () =
    let scene format pipelineCommand references =
        let target, view, vb, staging = ({ Id=1UL }: GpuTexture), ({ Id=2UL }: GpuTextureView), ({ Id=3UL }: GpuBuffer), ({ Id=4UL }: GpuBuffer)
        let shader, pipeline, commands = ({ Id=5UL }: GpuShaderModule), ({ Id=6UL }: GpuRenderPipeline), ({ Id=7UL }: GpuCommandBuffer)
        [| Cmd.CreateTexture(target, image format); Cmd.CreateTextureView(view, target, whole)
           Cmd.CreateBuffer(vb, storage BufferUsage.Vertex); Cmd.CreateBuffer(staging, storage BufferUsage.None); Cmd.WriteBuffer(vb, 0UL, 0)
           Cmd.CreateShaderModule(shader, { Source=IrKernel vertex; Label="depth" }); pipelineCommand pipeline (descriptor shader format)
           Cmd.BeginEncoder; Cmd.BeginRenderPass(passOn view); Cmd.SetRenderPipeline pipeline; Cmd.SetVertexBuffer(0u, vb, 0UL)
           references; Cmd.Draw(4u, 1u, 0u, 0u); Cmd.EndRenderPass
           Cmd.CopyTextureToBuffer(target, 0u, 0u, 4u, 4u, staging, 0UL, 16u); Cmd.Finish commands; Cmd.Submit [|commands|]; Cmd.ReadBuffer(staging, 0UL, 64) |]
    let run grants commands =
        use connection = new Provider.Connection(software ())
        (connection.Execute { Serial=1UL; Commands=encode commands; Grants=grants }).Outcome
    let accept label grants commands = run grants commands |> unwrap label
    let refuse label parts grants commands =
        match run grants commands with
        | Error message -> expectMessage label parts message
        | Ok _ -> failwithf "%s: silently accepted" label
    let ordinary p d = Cmd.CreateRenderPipeline(p, d)
    let stencil p d = Cmd.CreateStencilRenderPipeline(p, d, state)
    let scalar, split = Cmd.SetStencilReference 0xa5u, Cmd.SetStencilReferences(0x12uy, 0xa5uy)
    let d24s8, data = Depth24PlusStencil8, [|vertices|]
    // Each refused stream differs from an accepted one only in its stencil command.
    ensure "Depth-only stream pixels" (accept "depth-only stream" data (scene d24s8 ordinary scalar) = Some expected)
    refuse "unsupported pipeline" ["support"; "stencil"] data (scene d24s8 stencil scalar)
    refuse "unsupported references" ["support"; "stencil"] data (scene d24s8 ordinary split)
    refuse "unsupported equal references" ["support"; "stencil"] data (scene d24s8 ordinary (Cmd.SetStencilReferences(0uy, 0uy)))
    for format in [Depth24Plus; Depth32Float] do
        accept "stencil-less format" data (scene format ordinary scalar) |> ignore
        refuse "pipeline format" ["Depth24PlusStencil8"] data (scene format stencil scalar)
        refuse "reference attachment format" ["Depth24PlusStencil8"] data (scene format ordinary split)
    scene d24s8 ordinary scalar
    |> Array.collect (function Cmd.EndRenderPass -> [|Cmd.EndRenderPass; split|] | command -> [|command|])
    |> refuse "references after the pass" ["pass"] data
    let colorOnly create =
        let vs, fs = ({ Id=1UL }: GpuShaderModule), ({ Id=2UL }: GpuShaderModule)
        let target: ColorTargetState = { Format=BGRA8Unorm; Blend=Option.None; WriteMask=ColorWriteMask.All }
        [| Cmd.CreateShaderModule(vs, { Source=IrKernel vertex; Label="" }); Cmd.CreateShaderModule(fs, { Source=IrKernel fragment; Label="" })
           create ({ Id=3UL }: GpuRenderPipeline) { descriptor vs d24s8 with FragmentShader=Some fs; Targets=[|target|]; DepthStencil=Option.None } |]
    accept "color-only pipeline" [||] (colorOnly ordinary) |> ignore
    refuse "pipeline without depth-stencil" ["Depth24PlusStencil8"] [||] (colorOnly stencil)
    printfn "PASS: provider refuses unsupported and invalid stencil"

// --- client through the real ring and provider --------------------------------------

let split (pass: IGpuRenderPass) =
    match box pass with
    | :? IStencilRenderPass as p -> p.SetStencilReferences(0x12uy, 0xa5uy)
    | _ -> failwith "Client pass lacks IStencilRenderPass"
let stencil (device: IGpuDevice) desc =
    match box device with
    | :? IStencilDevice as d -> d.CreateStencilRenderPipeline(desc, state)
    | _ -> failwith "Client lacks IStencilDevice"
let need = function Ok value -> value | Error message -> invalidOp message

let render (device: IGpuDevice) format (create: RenderPipelineDescriptor -> Result<GpuRenderPipeline, string>) configure =
    let target = device.CreateTexture(image format)
    let view = device.CreateTextureView(target, whole)
    let vb, staging = device.CreateBuffer(storage BufferUsage.Vertex), device.CreateBuffer(storage BufferUsage.None)
    device.WriteBuffer(vb, 0UL, vertices)
    let shader: GpuShaderModule = device.CreateShaderModule { Source=IrKernel vertex; Label="depth" } |> need
    let pipeline = create (descriptor shader format) |> need
    let encoder = device.CreateCommandEncoder()
    let pass = encoder.BeginRenderPass(passOn view)
    pass.SetPipeline pipeline
    pass.SetVertexBuffer(0u, vb, 0UL)
    configure pass pipeline
    pass.Draw(4u, 1u, 0u, 0u)
    pass.End()
    encoder.CopyTextureToBuffer(target, 0u, 0u, 4u, 4u, staging, 0UL, 16u)
    device.Submit [|encoder.Finish()|] |> ignore
    let output = Array.zeroCreate<byte> 64
    device.ReadBuffer(staging, 0UL, output)
    output

/// Runs a client on its own connection, keeping a copy of every pushed command stream.
let session (test: IGpuDevice -> ResizeArray<byte[]> -> unit) =
    use connection = new Provider.Connection(software ())
    use ring = new Transport.Ring(2, connection.Execute)
    let inner = ring :> Protocol.ITransport
    let pushed = ResizeArray<byte[]>()
    let transport =
        { new Protocol.ITransport with
            member _.Push b =
                pushed.Add(Array.copy b.Commands)
                inner.Push b
            member _.Wait(serial, timeout) = inner.Wait(serial, timeout) }
    use client = Client.create transport
    test client pushed

let client () =
    let refuse label parts (action: unit -> unit) =
        let message =
            try
                action ()
                Option.None
            with :? InvalidOperationException as e -> Some e.Message
        match message with
        | Some text -> expectMessage label parts text
        | Option.None -> failwithf "%s: silently accepted" label
    let d24s8 = Depth24PlusStencil8
    let untouched (_: IGpuRenderPass) (_: GpuRenderPipeline) = ()

    // Client-side misuse is refused locally and leaves ordinary rendering unchanged.
    session (fun device _ ->
        let ended = ref Unchecked.defaultof<IGpuRenderPass>
        let ordinary () =
            let output =
                render device d24s8 device.CreateRenderPipeline (fun pass _ ->
                    pass.SetStencilReference 0xa5u
                    ended.Value <- pass)
            ensure "Depth-only client pixels" (output = expected)
        ordinary ()
        refuse "references on an ended pass" ["pass"] (fun () -> split ended.Value)
        for format in [Depth24Plus; Depth32Float] do
            refuse "client pipeline format" ["Depth24PlusStencil8"] (fun () -> render device format (stencil device) untouched |> ignore)
        let orphan (desc: RenderPipelineDescriptor) =
            device.DestroyShaderModule desc.VertexShader
            stencil device desc
        refuse "destroyed shader" ["destroyed"] (fun () -> render device d24s8 orphan untouched |> ignore)
        ordinary ())

    // The client cannot know the backend, so these reach the provider, which must refuse them.
    session (fun device pushed ->
        refuse "unsupported client pipeline" ["support"; "stencil"] (fun () ->
            render device d24s8 (stencil device) (fun pass _ -> split pass) |> ignore)
        let sent = pushed.ToArray() |> Array.collect (Codec.decode >> unwrap "client stream")
        ensure "Client changed the stencil state"
            (sent |> Array.exists (function Cmd.CreateStencilRenderPipeline(_, d, s) -> s = state && d = descriptor d.VertexShader d24s8 | _ -> false))
        ensure "Client changed the references"
            (sent |> Array.exists (function Cmd.SetStencilReferences(0x12uy, 0xa5uy) -> true | _ -> false)))
    session (fun device _ ->
        refuse "unsupported client references" ["support"; "stencil"] (fun () ->
            render device d24s8 device.CreateRenderPipeline (fun pass _ -> split pass) |> ignore))
    session (fun device _ ->
        refuse "destroyed stencil pipeline" ["destroyed"] (fun () ->
            render device d24s8 (stencil device) (fun _ pipeline -> device.DestroyRenderPipeline pipeline) |> ignore)
        // Its creation is still queued: even an unused stencil pipeline is refused.
        refuse "unused stencil pipeline" ["support"; "stencil"] device.WaitIdle)
    printfn "PASS: client stencil boundary"

wire ()
provider ()
client ()
