// DrawBudget.split: every part, run in a fresh context, draws what the original would.
// Requires Rbt.Gpu.Core (Debug). No driver, renderer or VM required.
// dotnet fsi --exec tests/VirglDrawBudget.fsx
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#load "../src/Backends/Virgl.fs"
#load "../src/Backends/VirglDevice.fs"
#load "../src/Backends/VirglGpu1.fs"

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1

exception TestFailed of string
let check label ok = if not ok then raise (TestFailed label)
let same label expected actual =
    if expected <> actual then raise (TestFailed(sprintf "%s: expected %A, got %A" label expected actual))
let rejects label budget words =
    let rejected =
        try
            DrawBudget.split budget words |> ignore
            false
        with :? InvalidOperationException -> true
    check (label + " was accepted") rejected
let test name body =
    body ()
    printfn "PASS %s" name

let nativeBudget = 16376

// --- Observing streams --------------------------------------------------------

let decode words =
    match decodeAndValidateStream words with
    | Ok packets -> packets
    | Error e -> raise (TestFailed e)
let packetsOf cmd (words: uint32[]) =
    decode words
    |> List.filter (fun p -> p.Cmd = cmd)
    |> List.map (fun p -> words.[p.Offset .. p.Offset + p.PayloadLen])
/// The stream length up to and including each draw.
let drawEnds words =
    decode words
    |> List.filter (fun p -> p.Cmd = ContextCmd.DrawVbo)
    |> List.map (fun p -> p.Offset + p.PayloadLen + 1)

/// Run a stream in a fresh context. Returns each clear and draw with all the state it
/// can see, in which every object is resolved to the packet that created it.
let simulate (words: uint32[]) =
    let objects = Dictionary<uint32, uint32[]>()
    let state = Dictionary<int * uint32 * uint32, uint32[][]>()
    let events = List<uint32[] * ((int * uint32 * uint32) * uint32[][]) list>()
    for p in decode words do
        let packet = words.[p.Offset .. p.Offset + p.PayloadLen]
        let resolve handle =
            if handle = 0u then Array.empty
            else
                match objects.TryGetValue handle with
                | true, created -> created
                | _ -> raise (TestFailed(sprintf "object %d does not exist" handle))
        let set a b handles = state.[(p.Cmd, a, b)] <- Array.append [| packet |] (Array.map resolve handles)
        let cmd = p.Cmd
        if cmd = ContextCmd.CreateObject then objects.Add(packet.[1], packet)
        elif cmd = ContextCmd.BindObject then set (uint32 p.ObjType) 0u [| packet.[1] |]
        elif cmd = ContextCmd.BindShader then set packet.[2] 0u [| packet.[1] |]
        elif cmd = ContextCmd.SetFramebufferState then set 0u 0u packet.[2..]
        elif cmd = ContextCmd.SetSamplerViews || cmd = ContextCmd.BindSamplerStates then set packet.[1] 0u packet.[3..]
        elif cmd = ContextCmd.SetUniformBuffer || cmd = ContextCmd.SetConstantBuffer then set packet.[1] packet.[2] Array.empty
        elif cmd = ContextCmd.Clear || cmd = ContextCmd.DrawVbo then
            let indexed = cmd = ContextCmd.DrawVbo && packet.[4] = 1u
            let visible =
                state
                |> Seq.map (fun entry -> entry.Key, entry.Value)
                |> Seq.filter (fun ((c, _, _), _) -> indexed || c <> ContextCmd.SetIndexBuffer)
                |> Seq.sortBy fst
                |> List.ofSeq
            events.Add((packet, visible))
        else
            if cmd = ContextCmd.SetViewportState then
                check "rasterizer is bound before the viewport"
                      (state.ContainsKey((ContextCmd.BindObject, uint32 ObjectType.Rasterizer, 0u)))
            set 0u 0u Array.empty
    List.ofSeq events

/// Split, and check that the parts fit and are equivalent to the original.
let split label budget words =
    let parts = DrawBudget.split budget words
    for part in parts do check (label + " part fits") (part.Length <= budget)
    check (label + " clears and draws are unchanged") (List.collect simulate (List.ofArray parts) = simulate words)
    for part in Array.skip 1 parts do same (label + " later clears") 0 (packetsOf ContextCmd.Clear part).Length
    parts

// --- Building streams ---------------------------------------------------------

let vec4 = Vec(F32, 4)
let tgsi (kernel: Kernel) =
    match emitTgsiForDevice kernel with
    | Ok(struct (shader, _, _)) -> shader.Text
    | Error e -> raise (TestFailed e)

/// Moves vertices by a uniform and adds up their color `adds` times.
let vertexShader adds =
    let b = Builder()
    let pos, col, origin, moved = b.Fresh(), b.Fresh(), b.Fresh(), b.Fresh()
    b.Emit(Instr.LoadInput(pos, vec4, 0))
    b.Emit(Instr.LoadInput(col, vec4, 1))
    b.Emit(Instr.LoadUniform(origin, vec4, 0, 0))
    b.Emit(Instr.Bin(moved, vec4, BinOp.Add, pos, origin))
    b.Emit(Instr.StoreBuiltin(Builtin.Position, moved))
    let mutable sum = col
    for _ in 1 .. adds do
        let next = b.Fresh()
        b.Emit(Instr.Bin(next, vec4, BinOp.Add, sum, col))
        sum <- next
    b.Emit(Instr.StoreOutput(0, sum))
    b.Emit Instr.Return
    let kernel : Kernel = {
        Name = "vs"; Stage = Stage.Vertex
        Inputs = [ { Index = 0; Ty = vec4; Name = "pos" }; { Index = 1; Ty = vec4; Name = "col" } ]
        Outputs = [ { Index = 0; Ty = vec4; Name = "vCol" } ]
        Uniforms = [ { Set = 0; Binding = 0; Ty = vec4; Name = "origin" } ]
        Buffers = []; Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }
    tgsi kernel

/// Samples a texture, tints it with a uniform and writes it to both targets.
let fragmentShader =
    let b = Builder()
    let col, x, y, uv, texel, tint, out = b.Fresh(), b.Fresh(), b.Fresh(), b.Fresh(), b.Fresh(), b.Fresh(), b.Fresh()
    b.Emit(Instr.LoadInput(col, vec4, 0))
    b.Emit(Instr.Extract(x, Scalar F32, col, 0))
    b.Emit(Instr.Extract(y, Scalar F32, col, 1))
    b.Emit(Instr.Compose(uv, Vec(F32, 2), [ x; y ]))
    b.Emit(Instr.SampleTexture(texel, vec4, 2, uv))
    b.Emit(Instr.LoadUniform(tint, vec4, 0, 1))
    b.Emit(Instr.Bin(out, vec4, BinOp.Mul, texel, tint))
    b.Emit(Instr.StoreOutput(0, out))
    b.Emit(Instr.StoreOutput(1, out))
    b.Emit Instr.Return
    let kernel : Kernel = {
        Name = "fs"; Stage = Stage.Fragment
        Inputs = [ { Index = 0; Ty = vec4; Name = "vCol" } ]
        Outputs = [ { Index = 0; Ty = vec4; Name = "out0" }; { Index = 1; Ty = vec4; Name = "out1" } ]
        Uniforms = [ { Set = 0; Binding = 1; Ty = vec4; Name = "tint" } ]
        Buffers = []; Textures = [ { Binding = 2; Name = "tex" } ]; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }
    tgsi kernel

let stream (steps: (VirglCommandBuffer -> unit) list) =
    let cb = VirglCommandBuffer()
    for step in steps do step cb
    cb.ToArray()

// Resources: targets 1 and 2, depth 3, textures 4 and 5, buffers 6 (uniform), 7 (vertex), 8 (index).
let colorA, colorB, depth = 11u, 12u, 13u
let blend, raster, dsa, elements, vs, fs, view, sampler = 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u

let bindPipeline (cb: VirglCommandBuffer) =
    cb.BindObject(ObjectType.Blend, blend)
    cb.BindObject(ObjectType.Rasterizer, raster)
    cb.SetViewportState(0u, 80.0f, 60.0f, 1.0f, 80.0f, 60.0f, 0.0f)
    cb.BindObject(ObjectType.Dsa, dsa)
    cb.BindObject(ObjectType.VertexElements, elements)
    cb.BindShader(vs, Pipe.ShaderVertex)
    cb.BindShader(fs, Pipe.ShaderFragment)

/// Everything before the first draw's own bindings, in the order VirglDevice sends it.
let start clears vertexText (cb: VirglCommandBuffer) =
    cb.CreateShader(vs, Pipe.ShaderVertex, vertexText, 0u)
    cb.CreateShader(fs, Pipe.ShaderFragment, fragmentShader, 0u)
    cb.CreateSamplerState(sampler, 0u, 0u, 0u, 0u, 0u, 0u, 1u, Option.None)
    cb.CreateBlend(blend, ColorWriteMask.All, Option.None)
    cb.CreateRasterizer(raster, true, CullMode.None, true, true)
    cb.CreateDsa(dsa, true, true, CompareFunction.Less)
    cb.CreateVertexElements(elements, [| (0u, 0u, 0u, Pipe.FmtR32G32B32A32Float); (16u, 0u, 0u, Pipe.FmtR32G32B32A32Float) |])
    cb.CreateSurface(colorA, 1u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u)
    cb.CreateSurface(colorB, 2u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u)
    cb.CreateSurface(depth, 3u, Pipe.FmtZ32Float, 0u, 0u, 0u)
    if clears then
        cb.SetScissorState(0u, 0u, 0u, 160u, 120u)
        for target, red in [ colorA, 0.25f; colorB, 0.75f ] do
            cb.SetFramebufferState(0u, [| target |])
            cb.Clear(Pipe.ClearColor0, red, 0.0f, 0.0f, 1.0f, 1.0, 0u)
    cb.SetFramebufferState(depth, [| colorA; colorB |])
    cb.SetScissorState(0u, 0u, 0u, 160u, 120u)
    if clears then cb.Clear(Pipe.ClearDepth, 0.0f, 0.0f, 0.0f, 0.0f, 1.0, 0u)
    bindPipeline cb
    cb.SetViewportCorrection(1.0f, 0.5f, 0.0f, 0.25f)
    cb.CreateSamplerView(view, 4u, Pipe.FmtR8G8B8A8Unorm, Pipe.Texture2D, 0u, 0u, 0u, 0u, Pipe.SwizzleIdentityRgba)

let bindDraw i viewHandle (cb: VirglCommandBuffer) =
    cb.SetUniformBuffer(Pipe.ShaderVertex, 1u, 256u * i, 16u, 6u)
    // Some draws inherit the fragment uniform.
    if i % 3u <> 2u then cb.SetUniformBuffer(Pipe.ShaderFragment, 1u, 256u * i + 16u, 16u, 6u)
    cb.SetSamplerViews(Pipe.ShaderFragment, 0u, [| viewHandle |])
    cb.BindSamplerStates(Pipe.ShaderFragment, 0u, [| sampler |])
    cb.SetVertexBuffers [| (32u, 96u * i, 7u) |]
let setIndex i (cb: VirglCommandBuffer) = cb.SetIndexBuffer(Some(8u, 2u, 6u * i))
// The bias and first vertex identify a draw.
let drawIndexed i (cb: VirglCommandBuffer) =
    cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, true, 1u, int i, 0u, 0u, UInt32.MaxValue)
let drawPlain i (cb: VirglCommandBuffer) =
    cb.DrawVbo(i, 3u, Pipe.PrimTriangles, false, 1u, 0, 0u, i, i + 2u)

/// An indexed draw. Some set the pipeline again or change the scissor.
let indexedDraw i (cb: VirglCommandBuffer) =
    if i % 16u = 4u then bindPipeline cb
    if i % 8u = 3u then cb.SetScissorState(0u, i, i, i + 32u, i + 16u)
    bindDraw i view cb
    setIndex i cb
    drawIndexed i cb

let smallVs = vertexShader 1
let scene clears vertexText count =
    stream (start clears vertexText :: [ for i in 0u .. count - 1u -> indexedDraw i ])

// --- Tests --------------------------------------------------------------------

test "64 draws with a large shader split within the native budget" (fun () ->
    let largeVs = Seq.initInfinite (fun i -> vertexShader (200 + 50 * i)) |> Seq.find (fun text -> text.Length >= 4 * 14000)
    let words = scene true largeVs 64u
    check "stream exceeds the budget" (words.Length > nativeBudget)
    let parts = split "native" nativeBudget words
    check "stream was split" (parts.Length > 1)
    same "first part" (Array.truncate parts.[0].Length words) parts.[0]
    let shaders part = packetsOf ContextCmd.CreateObject part |> List.filter (fun p -> (p.[0] >>> 8) &&& 255u = uint32 ObjectType.Shader)
    let draws = parts |> List.ofArray |> List.collect (packetsOf ContextCmd.DrawVbo)
    same "draw order" [ 0u .. 63u ] (draws |> List.map (fun d -> d.[6]))
    same "clears" 3 (packetsOf ContextCmd.Clear parts.[0]).Length
    for part in parts do
        check "shaders are complete" (shaders part = shaders words)
        check "viewport correction" (packetsOf ContextCmd.SetConstantBuffer part = packetsOf ContextCmd.SetConstantBuffer words)

    // The first draw needs the most, as it comes with the clears.
    let first = List.head (drawEnds words)
    split "smallest budget" first words |> ignore
    rejects "a first draw over the budget" (first - 1) words)

test "Parts are filled to exactly the budget" (fun () ->
    let words = scene true smallVs 6u
    same "whole stream" [| words |] (split "whole" words.Length words)
    same "one word less" 2 (split "one word less" (words.Length - 1) words).Length
    let ends = drawEnds words
    same "first part" ends.[2] (split "three draws" ends.[2] words).[0].Length
    for budget in ends.[0] .. words.Length do split "every budget" budget words |> ignore)

test "State set or changed between draws carries over" (fun () ->
    let otherView = 29u
    let steps = [
        start true smallVs
        indexedDraw 0u
        fun cb ->
            cb.SetBlendColor(0.1f, 0.2f, 0.3f, 0.4f)
            cb.SetStencilRef(3u, 5u)
            bindDraw 1u view cb
            drawPlain 1u cb
        fun cb ->
            cb.SetViewportState(0u, 40.0f, 30.0f, 0.5f, 50.0f, 40.0f, 0.25f)
            cb.SetViewportCorrection(0.75f, 1.0f, 0.125f, 0.0f)
            cb.CreateSamplerView(otherView, 5u, Pipe.FmtR8G8B8A8Unorm, Pipe.Texture2D, 0u, 0u, 0u, 0u, Pipe.SwizzleIdentityRgba)
            bindDraw 2u otherView cb
            drawPlain 2u cb
        drawPlain 3u
        drawIndexed 4u // with the index buffer of draw 0
        fun cb ->
            cb.SetStencilRef(7u, 7u)
            setIndex 9u cb
            drawPlain 5u cb
        drawIndexed 6u ]
    let words = stream steps
    for budget in List.head (drawEnds words) .. words.Length do split "mixed" budget words |> ignore)

test "A stale index buffer does not count against other draws" (fun () ->
    // Many uniforms make the second draw larger than the first with its clears.
    let manyUniforms (cb: VirglCommandBuffer) =
        for slot in 2u .. 21u do cb.SetUniformBuffer(Pipe.ShaderVertex, slot, 0u, 16u, 6u)
    let steps = [ start true smallVs; indexedDraw 0u; manyUniforms; drawPlain 1u ]
    let words = stream steps
    let indexBuffers part = (packetsOf ContextCmd.SetIndexBuffer part).Length
    let parts = split "stale" (words.Length - 1) words
    same "index buffers" [| 1; 0 |] (Array.map indexBuffers parts)
    let exact = parts.[1].Length
    same "exact budget" parts (split "exact" exact words)
    rejects "a later draw over the budget" (exact - 1) words

    // An indexed draw that inherits it needs four more words.
    let inherited = stream (steps @ [ drawIndexed 2u ])
    rejects "an inherited index buffer over the budget" exact inherited
    let parts = split "inherited" (exact + 4) inherited
    same "inherited index buffers" [| 1; 0; 1 |] (Array.map indexBuffers parts))

test "At most 64 parts" (fun () ->
    // Without clears every draw needs a whole part of the same size.
    let words = scene false smallVs 64u
    let budget = List.head (drawEnds words)
    same "parts" 64 (split "64 draws" budget words).Length
    rejects "65 parts" budget (scene false smallVs 65u))

test "Unsupported streams are rejected" (fun () ->
    let valid = scene true smallVs 2u
    let budget = 100000
    split "valid" budget valid |> ignore
    rejects "truncated stream" budget (Array.truncate (valid.Length - 1) valid)
    rejects "empty stream" budget Array.empty
    rejects "stream without draws" budget (stream [ start true smallVs ])
    rejects "zero budget" 0 valid
    let extras : (string * (VirglCommandBuffer -> unit)) list = [
        "clear after a draw", fun cb -> cb.Clear(Pipe.ClearDepth, 0.0f, 0.0f, 0.0f, 0.0f, 1.0, 0u)
        "changed framebuffer", fun cb -> cb.SetFramebufferState(depth, [| colorA |])
        "changed pipeline state", fun cb ->
            cb.CreateBlend(30u, ColorWriteMask.Red, Option.None)
            cb.BindObject(ObjectType.Blend, 30u)
        "changed shader", fun cb -> cb.BindShader(0u, Pipe.ShaderFragment)
        "unknown object", fun cb -> cb.SetSamplerViews(Pipe.ShaderFragment, 0u, [| 99u |])
        "object of another type", fun cb -> cb.SetSamplerViews(Pipe.ShaderFragment, 0u, [| sampler |])
        "reused handle", fun cb -> cb.CreateDsa(dsa, false, false, CompareFunction.Always)
        "sampler views from slot 1", fun cb -> cb.SetSamplerViews(Pipe.ShaderFragment, 1u, [| view |])
        "sampler states from slot 1", fun cb -> cb.BindSamplerStates(Pipe.ShaderFragment, 1u, [| sampler |])
        "shorter sampler list", fun cb -> cb.BindSamplerStates(Pipe.ShaderFragment, 0u, Array.empty)
        "second viewport", fun cb -> cb.SetViewportState(1u, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f)
        "fragment constants", fun cb -> cb.SetConstantBuffer(Pipe.ShaderFragment, 0u, Array.zeroCreate<byte> 16)
        "unbound index buffer", fun cb ->
            cb.SetIndexBuffer Option.None
            drawIndexed 2u cb
        "destroyed object", fun cb -> cb.DestroyObject(ObjectType.SamplerView, view)
        "inline write", fun cb -> cb.ResourceInlineWrite(7u, 0u, 0u, 4u, 0u, 0u, 0u, 0u, 4u, 1u, 1u, Array.zeroCreate<byte> 4)
        "region copy", fun cb -> cb.ResourceCopyRegion(1u, 0u, 0u, 0u, 0u, 2u, 0u, 0u, 0u, 0u, 1u, 1u, 1u)
        "compute", fun cb -> cb.LaunchGrid(1u, 1u, 1u, 1u, 1u, 1u) ]
    for label, extra in extras do rejects label budget (Array.append valid (stream [ extra ])))

/// With `leases`, the vertex buffer is marked as geometry.
let testTransport name leases = test name (fun () ->
    let calls = List<uint32[] * uint32[]>()
    let keys = HashSet<int>()
    let submit = Gpu1SubmitImage(fun descriptors commands _ _ ->
        calls.Add((Array.copy descriptors, Array.copy commands))
        for d in Array.chunkBySize 9 descriptors do
            if int d.[7] < 0 then keys.Add(-(int d.[7])) |> ignore
        0)
    let release = Gpu1ReleaseTexture(fun key -> if keys.Remove(int key) then 0 else -3)
    let transport =
        if leases then
            let read = Gpu1Submit(fun _ _ _ _ _ -> raise (TestFailed "unexpected readback"))
            Gpu1Transport(submit, read, release, true) :> IVirglTransport
        else Gpu1Transport(submit, release) :> IVirglTransport
    let create id target format bind width height =
        let desc : VirglResourceDesc =
            { Target = target; Format = format; Bind = bind; Width = width; Height = height
              Depth = 1u; ArraySize = 1u; LastLevel = 0u; NrSamples = 0u; Flags = 0u }
        transport.CreateResource(id, desc)
    let upload id width height stride =
        transport.UploadResource(id, 0u, 0u, 0u, 0u, width, height, 1u, stride, Array.zeroCreate<byte> (int (stride * height)))

    let largeVs = Seq.initInfinite (fun i -> vertexShader (200 + 50 * i)) |> Seq.find (fun text -> text.Length >= 4 * 14000)
    let clear (cb: VirglCommandBuffer) = cb.Clear(Pipe.ClearColor0 ||| Pipe.ClearDepth, 0.25f, 0.0f, 0.0f, 1.0f, 1.0, 0u)
    let words = stream (start false largeVs :: clear :: [ for i in 0u .. 63u -> indexedDraw i ])
    let creates = packetsOf ContextCmd.CreateObject words |> Array.concat
    let raw =
        decode words
        |> List.filter (fun p -> p.Cmd <> ContextCmd.CreateObject)
        |> List.map (fun p -> words.[p.Offset .. p.Offset + p.PayloadLen])
        |> Array.concat
    check "only the expanded stream exceeds the budget" (raw.Length < nativeBudget && words.Length > nativeBudget)

    try
        for id in [ 1u; 2u ] do create id Pipe.Texture2D Pipe.FmtR8G8B8A8Unorm Pipe.BindRenderTarget 160u 120u
        create 3u Pipe.Texture2D Pipe.FmtZ32Float Pipe.BindDepthStencil 160u 120u
        create 4u Pipe.Texture2D Pipe.FmtR8G8B8A8Unorm Pipe.BindSamplerView 4u 4u
        upload 4u 4u 4u 16u
        for id, bind in [ 6u, Pipe.BindConstantBuffer; 7u, Pipe.BindVertexBuffer; 8u, Pipe.BindIndexBuffer ] do
            create id Pipe.Buffer Pipe.FmtR8Unorm bind 32768u 1u
            if leases && id = 7u then (transport :?> IVirglGeometryTransport).MarkGeometry id
            upload id 32768u 1u 32768u
        transport.Submit3d creates |> ignore
        same "sends for object creation" 0 calls.Count

        // The texture is still dirty, so even its refresh must wait for the split.
        let error =
            try
                transport.Submit3d(Array.append raw (stream [ clear ])) |> ignore
                "accepted"
            with :? InvalidOperationException as e -> e.Message
        check ("clear after a draw: " + error) (error.Contains "clear after a draw")
        same "sends for a rejected stream" 0 calls.Count

        let fence = transport.Submit3d raw
        check "fence is signaled" (transport.WaitFence(fence, 0UL))
        let sent = calls |> Seq.map snd |> List.ofSeq
        for commands in sent do check "native part fits" (commands.Length <= nativeBudget)
        same "texture refresh goes first" 1 (packetsOf ContextCmd.ResourceCopyRegion sent.Head).Length
        let parts = calls |> Seq.skip 1 |> List.ofSeq
        check "stream was split" (parts.Length > 1)
        for descriptors, commands in parts do
            check "every part draws" (not (packetsOf ContextCmd.DrawVbo commands).IsEmpty)
            if not leases then same "parts share resources" (fst parts.Head) descriptors
        if leases then
            let described = parts |> List.map (fst >> Array.chunkBySize 9)
            let lease = described |> List.map (Array.find (fun d -> d.[0] = 7u))
            check "vertex buffer is leased" (int lease.Head.[7] < 0)
            for d in lease do same "every part has the same lease" lease.Head.[..7] d.[..7]
            same "lease uploads" (32768u :: List.replicate (parts.Length - 1) 0u) (lease |> List.map (fun d -> d.[8]))
            for part in described do
                same "parts share resources" (described.Head |> Array.map (Array.truncate 7)) (part |> Array.map (Array.truncate 7))
                let mutable offset = 0u
                for d in part do
                    if int d.[7] >= 0 then same "packed upload offset" offset d.[7]
                    offset <- offset + d.[8]
        same "clears" 1 (sent |> List.collect (packetsOf ContextCmd.Clear)).Length
        same "draw order" [ 0u .. 63u ] (sent |> List.collect (packetsOf ContextCmd.DrawVbo) |> List.map (fun d -> d.[6]))
        check "clears and draws see the original state" (List.collect simulate sent = simulate words)
        same "persistent textures and leases" (if leases then 5 else 4) keys.Count
    finally
        for id in [ 1u; 2u; 3u; 4u; 6u; 7u; 8u ] do transport.DestroyResource id
    same "unreleased textures and leases" 0 keys.Count)

testTransport "Gpu1Transport splits a small stream that cached shaders expand over the budget" false
testTransport "Parts of a split stream share a geometry lease that is uploaded once" true
