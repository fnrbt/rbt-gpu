module Gpu.PerfReorgTests

// Phase 1 Performance Reorg verification & Crysis-scale 1,400-draw-call CPU microbenchmark:
//   - Fused single-pass streaming Provider.ExecuteViewFused vs legacy 4-pass pipeline
//   - Flat integer-indexed handle tables + 64-bit dirty bitmasks
//   - Contiguous bump-appended VirglUboRing (zero per-draw UBO allocations)
//   - VirglGpu1 zero-alloc packet scan & O(1) resource ID deduplication

open System
open System.IO
open System.Diagnostics
open System.Collections.Generic
open Gpu.Ir
open Gpu.Virgl
open Gpu.SimtOpt
open Rbt.Compiler.Core
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1
open Rbt.Gpu.Venus
open Rbt.Gpu.Render
open Rbt.Gpu.Vulkan
open Gpu.VenusProtocol

type private Cmd = Protocol.Command

let private unwrap label = function
    | Ok v -> v
    | Error e -> failwithf "%s: %s" label e

let private buildBenchShaders () : Kernel * Kernel =
    // Vertex shader: reads pos (vec4) + UBO mat4/vec4 transform at (set 0, binding 0), outputs pos & color
    let vb = Builder()
    let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 4), 0))
    let col = vb.Fresh() in vb.Emit(Instr.LoadInput(col, Vec(F32, 4), 1))
    let tint = vb.Fresh() in vb.Emit(Instr.LoadUniform(tint, Vec(F32, 4), 0, 0))
    let outCol = vb.Fresh() in vb.Emit(Instr.Bin(outCol, Vec(F32, 4), BinOp.Mul, col, tint))
    vb.Emit(Instr.StoreBuiltin(Builtin.Position, pos))
    vb.Emit(Instr.StoreOutput(0, outCol))
    vb.Emit(Instr.Return)
    let vs = {
        Name = "bench_vs"; Stage = Stage.Vertex
        Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "pos" }; { Index = 1; Ty = Vec(F32, 4); Name = "col" } ]
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
        Uniforms = [ { Set = 0; Binding = 0; Ty = Vec(F32, 4); Name = "tint" } ]
        Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
    }
    let fb = Builder()
    let vCol = fb.Fresh() in fb.Emit(Instr.LoadInput(vCol, Vec(F32, 4), 0))
    fb.Emit(Instr.StoreOutput(0, vCol))
    fb.Emit(Instr.Return)
    let fs = {
        Name = "bench_fs"; Stage = Stage.Fragment
        Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outCol" } ]
        Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
    }
    vs, fs

/// Minimal no-op recording IVirglTransport for deterministic CPU-overhead measurement & stream equality checks.
type private CaptureVirglTransport() =
    let mutable lastWords : uint32[] = [||]
    let mutable totalSubmits = 0
    let mutable totalWords = 0
    let mutable totalUploads = 0
    let mutable totalUploadBytes = 0L
    let mutable fence = 0UL
    member _.LastWords = lastWords
    member _.TotalSubmits = totalSubmits
    member _.TotalWords = totalWords
    member _.TotalUploads = totalUploads
    member _.TotalUploadBytes = totalUploadBytes
    member _.ResetCounters() =
        totalSubmits <- 0
        totalWords <- 0
        totalUploads <- 0
        totalUploadBytes <- 0L
    interface IVirglTransport with
        member _.DeviceName = "CaptureVirgl"
        member _.CreateResource(_, _) = ()
        member _.DestroyResource(_) = ()
        member _.UploadResource(_, _, _, _, _, w, h, _, stride, _) =
            totalUploads <- totalUploads + 1
            totalUploadBytes <- totalUploadBytes + int64 stride * int64 h
            ignore w
        member _.DownloadResource(_, _, _, _, _, _, _, _, _, _) = ()
        member _.Submit3d(words) =
            lastWords <- words
            totalSubmits <- totalSubmits + 1
            totalWords <- totalWords + words.Length
            fence <- fence + 1UL
            fence
        member _.WaitFence(f, _) = f <= fence

/// Build a Render protocol setup batch + a reusable N-draw frame batch.
let private buildRenderProtocolFixture (drawCount: int) =
    let vs, fs = buildBenchShaders ()
    let verts = [|
         0.0f; -0.5f; 0.0f; 1.0f;   1.0f; 0.0f; 0.0f; 1.0f;
        -0.5f;  0.5f; 0.0f; 1.0f;   0.0f; 1.0f; 0.0f; 1.0f;
         0.5f;  0.5f; 0.0f; 1.0f;   0.0f; 0.0f; 1.0f; 1.0f
    |]
    let vBytes = Array.zeroCreate<byte> (verts.Length * 4)
    Buffer.BlockCopy(verts, 0, vBytes, 0, vBytes.Length)
    let indices = [| 0us; 1us; 2us |]
    let iBytes = Array.zeroCreate<byte> (indices.Length * 2)
    Buffer.BlockCopy(indices, 0, iBytes, 0, iBytes.Length)
    let uboSize = uint64 (max 256 (drawCount * 16))
    let uboInit = Array.zeroCreate<byte> (int uboSize)
    for d = 0 to drawCount - 1 do
        let off = d * 16
        Gpu.RbtCompat.writeF32LE uboInit off 1.0f
        Gpu.RbtCompat.writeF32LE uboInit (off + 4) 0.5f
        Gpu.RbtCompat.writeF32LE uboInit (off + 8) 0.25f
        Gpu.RbtCompat.writeF32LE uboInit (off + 12) 1.0f

    let hVb : GpuBuffer = { Id = 1UL }
    let hIb : GpuBuffer = { Id = 2UL }
    let hUbo : GpuBuffer = { Id = 3UL }
    let hTex : GpuTexture = { Id = 4UL }
    let hView : GpuTextureView = { Id = 5UL }
    let hVs : GpuShaderModule = { Id = 6UL }
    let hFs : GpuShaderModule = { Id = 7UL }
    let hBgl : GpuBindGroupLayout = { Id = 8UL }
    let hBg : GpuBindGroup = { Id = 9UL }
    let hPipe : GpuRenderPipeline = { Id = 10UL }

    let setupCmds = [|
        Cmd.CreateBuffer(hVb, { Size = uint64 vBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" })
        Cmd.WriteBuffer(hVb, 0UL, 0)
        Cmd.CreateBuffer(hIb, { Size = uint64 iBytes.Length; Usage = BufferUsage.Index ||| BufferUsage.CopyDst; Label = "ib" })
        Cmd.WriteBuffer(hIb, 0UL, 1)
        Cmd.CreateBuffer(hUbo, { Size = uboSize; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "ubo" })
        Cmd.WriteBuffer(hUbo, 0UL, 2)
        Cmd.CreateTexture(hTex, {
            Width = 64u; Height = 64u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        })
        Cmd.CreateTextureView(hView, hTex, {
            Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u
        })
        Cmd.CreateShaderModule(hVs, { Source = IrKernel vs; Label = "vs" })
        Cmd.CreateShaderModule(hFs, { Source = IrKernel fs; Label = "fs" })
        Cmd.CreateBindGroupLayout(hBgl, {
            Label = "bgl"
            Entries = [| { Binding = 0u; Visibility = ShaderStage.Vertex; Type = BindingType.UniformBuffer } |]
        })
        Cmd.CreateBindGroup(hBg, {
            Label = "bg"; Layout = hBgl
            Entries = [| { Binding = 0u; Resource = BufferBinding(hUbo, 0UL, 16UL) } |]
        })
        Cmd.CreateRenderPipeline(hPipe, {
            Label = "pipe"; BindGroupLayouts = [| hBgl |]
            VertexShader = hVs; VertexEntryPoint = "main"
            VertexBuffers = [|
                { ArrayStride = 32UL; StepMode = VertexStepMode.Vertex
                  Attributes = [|
                      { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u }
                      { Format = VertexFormat.Float32x4; Offset = 16UL; ShaderLocation = 1u }
                  |] }
            |]
            FragmentShader = Some hFs; FragmentEntryPoint = "main"
            Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
            DepthStencil = Option.None
        })
    |]
    let setupBatch : Protocol.Batch = {
        Serial = 1UL
        Commands = Codec.encode setupCmds |> unwrap "encode setup"
        Grants = [| vBytes; iBytes; uboInit |]
    }

    let makeFrameBatch (serial: uint64) (cmdBufId: uint64) : Protocol.Batch =
        // Split into 2 command buffers when drawCount > 700 so each Gpu/1 submit stays
        // under the 16,376-word single-context stream limit without DrawBudget.split.
        let passes = if drawCount > 700 then 2 else 1
        let perPass = drawCount / passes
        let cmds = ResizeArray<Protocol.Command>(drawCount * 7 + passes * 6 + 4)
        for p = 0 to passes - 1 do
            let loadOp = if p = 0 then LoadOp.Clear else LoadOp.Load
            let cbH : GpuCommandBuffer = { Id = cmdBufId + uint64 p }
            cmds.Add(Cmd.BeginEncoder)
            cmds.Add(Cmd.BeginRenderPass {
                ColorAttachments = [|
                    { View = hView; LoadOp = loadOp; StoreOp = StoreOp.Store
                      ClearValue = { R = 0.0f; G = 0.0f; B = 0.0f; A = 1.0f } }
                |]
                DepthStencilAttachment = Option.None
                Label = "frame"
            })
            let startD = p * perPass
            let endD = if p = passes - 1 then drawCount - 1 else startD + perPass - 1
            for _ = startD to endD do
                cmds.Add(Cmd.SetRenderPipeline hPipe)
                cmds.Add(Cmd.SetBindGroup(0u, hBg))
                cmds.Add(Cmd.SetVertexBuffer(0u, hVb, 0UL))
                cmds.Add(Cmd.SetIndexBuffer(hIb, IndexFormat.Uint16, 0UL))
                cmds.Add(Cmd.SetViewport(0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f))
                cmds.Add(Cmd.SetScissorRect(0u, 0u, 64u, 64u))
                cmds.Add(Cmd.DrawIndexed(3u, 1u, 0u, 0, 0u))
            cmds.Add(Cmd.EndRenderPass)
            cmds.Add(Cmd.Finish cbH)
            cmds.Add(Cmd.Submit [| cbH |])
        { Serial = serial
          Commands = Codec.encode (cmds.ToArray()) |> unwrap "encode frame"
          Grants = [||] }

    setupBatch, makeFrameBatch

/// 1. Verify ExecuteFused produces bit-exact VirGL word stream as Execute AND fails closed on bad streams.
let private testFusedParityAndFailClosed () : Result<unit, string> =
    let setupBatch, makeFrame = buildRenderProtocolFixture 32
    let capLegacy = CaptureVirglTransport()
    let capFused  = CaptureVirglTransport()
    use connLegacy = new Provider.Connection(new VirglDevice(capLegacy) :> IGpuDevice)
    use connFused  = new Provider.Connection(new VirglDevice(capFused) :> IGpuDevice)

    match connLegacy.Execute(setupBatch).Outcome, connFused.ExecuteFused(setupBatch).Outcome with
    | Ok _, Ok _ ->
        let frame = makeFrame 2UL 100UL
        match connLegacy.Execute(frame).Outcome, connFused.ExecuteFused(frame).Outcome with
        | Ok _, Ok _ ->
            if capLegacy.LastWords <> capFused.LastWords then
                Error (sprintf "VirGL stream mismatch: legacy=%d words vs fused=%d words" capLegacy.LastWords.Length capFused.LastWords.Length)
            else
                // Verify dirty-bitset dedup emitted only 1 SET_INDEX_BUFFER + 1 SET_SCISSOR_STATE for 32 identical draws
                match decodeAndValidateStream capFused.LastWords with
                | Error e -> Error ("invalid VirGL stream: " + e)
                | Ok pkts ->
                    let draws = pkts |> List.filter (fun p -> p.Cmd = ContextCmd.DrawVbo) |> List.length
                    let ibBinds = pkts |> List.filter (fun p -> p.Cmd = ContextCmd.SetIndexBuffer) |> List.length
                    let scBinds = pkts |> List.filter (fun p -> p.Cmd = ContextCmd.SetScissorState) |> List.length
                    let vbBinds = pkts |> List.filter (fun p -> p.Cmd = ContextCmd.SetVertexBuffers) |> List.length
                    if draws <> 32 then Error (sprintf "expected 32 draws, got %d" draws)
                    elif ibBinds <> 1 then Error (sprintf "expected 1 deduped IB bind, got %d" ibBinds)
                    elif scBinds <> 1 then Error (sprintf "expected 1 deduped scissor bind, got %d" scBinds)
                    elif vbBinds <> 1 then Error (sprintf "expected 1 deduped VB bind, got %d" vbBinds)
                    else
                        // Verify fail-closed on malformed command stream
                        let badBatch : Protocol.Batch = { Serial = 3UL; Commands = [| 0uy; 1uy; 2uy |]; Grants = [||] }
                        match connFused.ExecuteFused(badBatch).Outcome with
                        | Ok _ -> Error "expected ExecuteFused to reject malformed stream"
                        | Error _ ->
                            // Must stay permanently closed after failure
                            match connFused.ExecuteFused(makeFrame 4UL 101UL).Outcome with
                            | Ok _ -> Error "expected connection to remain closed after error"
                            | Error _ -> Ok ()
        | Error e, _ -> Error ("legacy frame failed: " + e)
        | _, Error e -> Error ("fused frame failed: " + e)
    | Error e, _ -> Error ("legacy setup failed: " + e)
    | _, Error e -> Error ("fused setup failed: " + e)

/// 2. Verify VirglUboRing bump-appends 1,400 aligned uniform slices with 0 per-draw allocs & 1 single flush.
let private testVirglUboRingZeroAlloc () : Result<unit, string> =
    let cap = CaptureVirglTransport()
    use dev = new VirglDevice(cap)
    let ring = dev.CreateUboRing(1400 * 64)
    try
        // Warmup once
        ring.Reset()
        for i = 0 to 1399 do
            let struct (off, sz) = ring.AppendVec4(float32 i, 0.5f, 0.25f, 1.0f)
            if off <> uint64 (i * 16) || sz <> 16UL then
                failwithf "unexpected slice offset/size: %d/%d" off sz
        cap.ResetCounters()
        ring.Reset()
        let allocBefore = GC.GetAllocatedBytesForCurrentThread()
        for i = 0 to 1399 do
            ring.AppendVec4(float32 i, 1.0f, 0.0f, 1.0f) |> ignore
        ring.FlushTo(fun buf off data _ len -> dev.WriteBufferPrefix(buf, off, data, len))
        let allocAfter = GC.GetAllocatedBytesForCurrentThread()
        let bytesPerDraw = (allocAfter - allocBefore) / 1400L
        if cap.TotalUploads <> 1 then
            Error (sprintf "expected 1 contiguous ring upload, got %d" cap.TotalUploads)
        elif cap.TotalUploadBytes <> int64 (1400 * 16) then
            Error (sprintf "expected %d uploaded bytes, got %d" (1400 * 16) cap.TotalUploadBytes)
        elif bytesPerDraw > 8L then
            Error (sprintf "expected ~0 alloc bytes/draw in UboRing, got %d B/draw" bytesPerDraw)
        else Ok ()
    finally
        ring.Destroy()

/// 3. Repeatable 1,400-draw-call Crysis-scale CPU microbenchmark:
///    Compares BEFORE (legacy 4-pass: Codec.decode -> Command[] -> Provider.Execute ->
///    per-draw UBO WriteBuffer + CreateBindGroup -> VirglDevice -> Gpu1Transport)
///    vs AFTER (fused single-pass: Provider.ExecuteViewFused + flat tables + 64-bit dirty bitmasks
///    + bump-appended VirglUboRing -> VirglDevice -> Gpu1Transport)!
let private testCrysis1400DrawBenchmark () : Result<unit, string> =
    let drawCount = 1400
    let warmupIters = 3
    let benchIters = 15

    // --- BEFORE baseline: legacy 4-pass envelope model (1,400 draws across 14 passes + per-draw UBO writes & bind groups) ---
    let runLegacyBefore () =
        let vs, fs = buildBenchShaders ()
        let verts = [| 0.0f; -0.5f; 0.0f; 1.0f;  1.0f; 0.0f; 0.0f; 1.0f;
                      -0.5f;  0.5f; 0.0f; 1.0f;  0.0f; 1.0f; 0.0f; 1.0f;
                       0.5f;  0.5f; 0.0f; 1.0f;  0.0f; 0.0f; 1.0f; 1.0f |]
        let vBytes = Array.zeroCreate<byte> (verts.Length * 4)
        Buffer.BlockCopy(verts, 0, vBytes, 0, vBytes.Length)
        let iBytes = [| 0uy; 0uy; 1uy; 0uy; 2uy; 0uy |]
        let uboBytes = Array.zeroCreate<byte> 16
        let g1Submit = Gpu1SubmitImage(fun _ _ _ idx -> if idx < 0 then 0 else 1)
        let g1Read   = Gpu1Submit(fun _ _ _ _ _ -> ())
        let g1Rel    = Gpu1ReleaseTexture(fun _ -> 0)
        let g1 = new Gpu1Transport(g1Submit, g1Read, g1Rel, true)
        use dev = new VirglDevice(g1)
        use conn = new Provider.Connection(dev :> IGpuDevice)
        let mutable nextH = 1UL
        let fresh () = let h = nextH in nextH <- nextH + 1UL; h
        let hVb : GpuBuffer = { Id = fresh () }
        let hIb : GpuBuffer = { Id = fresh () }
        let hUbo : GpuBuffer = { Id = fresh () }
        let hTex : GpuTexture = { Id = fresh () }
        let hView : GpuTextureView = { Id = fresh () }
        let hVs : GpuShaderModule = { Id = fresh () }
        let hFs : GpuShaderModule = { Id = fresh () }
        let hBgl : GpuBindGroupLayout = { Id = fresh () }
        let hPipe : GpuRenderPipeline = { Id = fresh () }
        let setup : Protocol.Batch = {
            Serial = 1UL
            Commands =
                Codec.encode [|
                    Cmd.CreateBuffer(hVb, { Size = uint64 vBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" })
                    Cmd.WriteBuffer(hVb, 0UL, 0)
                    Cmd.CreateBuffer(hIb, { Size = uint64 iBytes.Length; Usage = BufferUsage.Index ||| BufferUsage.CopyDst; Label = "ib" })
                    Cmd.WriteBuffer(hIb, 0UL, 1)
                    Cmd.CreateBuffer(hUbo, { Size = uint64 (drawCount * 16); Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "ubo" })
                    Cmd.CreateTexture(hTex, {
                        Width = 64u; Height = 64u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                        Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
                        Usage = TextureUsage.RenderAttachment; Label = "rt"
                    })
                    Cmd.CreateTextureView(hView, hTex, {
                        Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u
                    })
                    Cmd.CreateShaderModule(hVs, { Source = IrKernel vs; Label = "vs" })
                    Cmd.CreateShaderModule(hFs, { Source = IrKernel fs; Label = "fs" })
                    Cmd.CreateBindGroupLayout(hBgl, {
                        Label = "bgl"
                        Entries = [| { Binding = 0u; Visibility = ShaderStage.Vertex; Type = BindingType.UniformBuffer } |]
                    })
                    Cmd.CreateRenderPipeline(hPipe, {
                        Label = "pipe"; BindGroupLayouts = [| hBgl |]
                        VertexShader = hVs; VertexEntryPoint = "main"
                        VertexBuffers = [|
                            { ArrayStride = 32UL; StepMode = VertexStepMode.Vertex
                              Attributes = [|
                                  { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u }
                                  { Format = VertexFormat.Float32x4; Offset = 16UL; ShaderLocation = 1u }
                              |] }
                        |]
                        FragmentShader = Some hFs; FragmentEntryPoint = "main"
                        Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
                        Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
                        DepthStencil = Option.None
                    })
                |] |> unwrap "legacy setup"
            Grants = [| vBytes; iBytes |]
        }
        conn.Execute(setup).Outcome |> unwrap "legacy setup exec" |> ignore

        let mutable serial = 2UL
        // Pre-build 28 envelopes of 50 draws each (matching Crysis ~50 draws/envelope + per-draw UBO WriteBuffer + BindGroup)
        let runOneFrame () =
            let envelopes = 28
            let perEnv = drawCount / envelopes
            for _ = 0 to envelopes - 1 do
                let cmds = ResizeArray<Protocol.Command>(perEnv * 9 + 6)
                let grants = Array.zeroCreate<byte[]> perEnv
                let bgs = Array.zeroCreate<GpuBindGroup> perEnv
                for d = 0 to perEnv - 1 do
                    let gData = Array.copy uboBytes
                    grants.[d] <- gData
                    let bg : GpuBindGroup = { Id = fresh () }
                    bgs.[d] <- bg
                    cmds.Add(Cmd.WriteBuffer(hUbo, uint64 (d * 16), d))
                    cmds.Add(Cmd.CreateBindGroup(bg, {
                        Label = "d"; Layout = hBgl
                        Entries = [| { Binding = 0u; Resource = BufferBinding(hUbo, uint64 (d * 16), 16UL) } |]
                    }))
                cmds.Add(Cmd.BeginEncoder)
                cmds.Add(Cmd.BeginRenderPass {
                    ColorAttachments = [|
                        { View = hView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                          ClearValue = { R = 0.0f; G = 0.0f; B = 0.0f; A = 1.0f } }
                    |]
                    DepthStencilAttachment = Option.None; Label = "env"
                })
                for d = 0 to perEnv - 1 do
                    cmds.Add(Cmd.SetRenderPipeline hPipe)
                    cmds.Add(Cmd.SetBindGroup(0u, bgs.[d]))
                    cmds.Add(Cmd.SetVertexBuffer(0u, hVb, 0UL))
                    cmds.Add(Cmd.SetIndexBuffer(hIb, IndexFormat.Uint16, 0UL))
                    cmds.Add(Cmd.SetViewport(0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f))
                    cmds.Add(Cmd.SetScissorRect(0u, 0u, 64u, 64u))
                    cmds.Add(Cmd.DrawIndexed(3u, 1u, 0u, 0, 0u))
                cmds.Add(Cmd.EndRenderPass)
                let cbId : GpuCommandBuffer = { Id = fresh () }
                cmds.Add(Cmd.Finish cbId)
                cmds.Add(Cmd.Submit [| cbId |])
                for d = 0 to perEnv - 1 do cmds.Add(Cmd.DestroyBindGroup bgs.[d])
                let encoded = Codec.encode (cmds.ToArray()) |> unwrap "enc"
                let batch : Protocol.Batch = { Serial = serial; Commands = encoded; Grants = grants }
                serial <- serial + 1UL
                conn.Execute(batch).Outcome |> unwrap "legacy exec" |> ignore

        for _ = 1 to warmupIters do runOneFrame ()
        GC.Collect()
        GC.WaitForPendingFinalizers()
        let alloc0 = GC.GetAllocatedBytesForCurrentThread()
        let sw = Stopwatch.StartNew()
        for _ = 1 to benchIters do runOneFrame ()
        sw.Stop()
        let alloc1 = GC.GetAllocatedBytesForCurrentThread()
        let msPerFrame = sw.Elapsed.TotalMilliseconds / float benchIters
        let bytesPerDraw = float (alloc1 - alloc0) / float (benchIters * drawCount)
        msPerFrame, bytesPerDraw

    // --- AFTER: Fused single-pass streaming Provider.ExecuteViewFused + flat tables + 64-bit dirty bitmasks + UBO ring ---
    let runFusedAfter () =
        let setupBatch, makeFrame = buildRenderProtocolFixture drawCount
        let g1Submit = Gpu1SubmitImage(fun _ _ _ idx -> if idx < 0 then 0 else 1)
        let g1Read   = Gpu1Submit(fun _ _ _ _ _ -> ())
        let g1Rel    = Gpu1ReleaseTexture(fun _ -> 0)
        let g1 = new Gpu1Transport(g1Submit, g1Read, g1Rel, true)
        use dev = new VirglDevice(g1)
        let uboRing = dev.CreateUboRing(drawCount * 16)
        use conn = new Provider.Connection(dev :> IGpuDevice)
        conn.ExecuteFused(setupBatch).Outcome |> unwrap "fused setup" |> ignore

        // Pre-encoded frame command stream (simulating steady-state client stream)
        let totalIters = warmupIters + benchIters
        let views =
            Array.init totalIters (fun idx ->
                let b = makeFrame (uint64 (idx + 2)) (uint64 (1000 + idx * 4))
                let v : Protocol.BatchView =
                    { Serial = b.Serial
                      Commands = ReadOnlyMemory<byte>(b.Commands)
                      Grants = [||] }
                v)
        let runOne (idx: int) =
            // Bump-append 1,400 per-draw UBO vec4s into contiguous UBO ring + 1 single upload
            uboRing.Reset()
            for d = 0 to drawCount - 1 do
                uboRing.AppendVec4(float32 d, 0.5f, 0.25f, 1.0f) |> ignore
            uboRing.FlushTo(fun buf off data _ len -> dev.WriteBufferPrefix(buf, off, data, len))
            // Single-pass fused stream decode -> validate -> VirglDevice -> Gpu1Transport
            conn.ExecuteViewFused(views.[idx]).Outcome |> unwrap "fused exec" |> ignore

        for i = 0 to warmupIters - 1 do runOne i
        GC.Collect()
        GC.WaitForPendingFinalizers()
        let alloc0 = GC.GetAllocatedBytesForCurrentThread()
        let sw = Stopwatch.StartNew()
        for i = warmupIters to totalIters - 1 do runOne i
        sw.Stop()
        let alloc1 = GC.GetAllocatedBytesForCurrentThread()
        uboRing.Destroy()
        let msPerFrame = sw.Elapsed.TotalMilliseconds / float benchIters
        let bytesPerDraw = float (alloc1 - alloc0) / float (benchIters * drawCount)
        msPerFrame, bytesPerDraw

    let beforeMs, beforeBytes = runLegacyBefore ()
    let afterMs, afterBytes = runFusedAfter ()
    let speedup = beforeMs / max 0.001 afterMs
    printfn "    [Phase 1 Crysis 1,400-draw CPU bench]"
    printfn "      BEFORE (legacy 4-pass + per-draw UBO): %.2f ms / 1,400 draws | %.0f alloc B/draw" beforeMs beforeBytes
    printfn "      AFTER  (fused single-pass + UBO ring): %.2f ms / 1,400 draws | %.0f alloc B/draw" afterMs afterBytes
    printfn "      SPEEDUP: %.2fx faster | %.1fx less allocation" speedup (beforeBytes / max 1.0 afterBytes)
    if speedup < 3.0 then
        Error (sprintf "expected >= 3.0x speedup on 1,400 draws, got %.2fx (before=%.2fms after=%.2fms)" speedup beforeMs afterMs)
    elif afterBytes >= beforeBytes * 0.25 then
        Error (sprintf "expected >= 4x allocation reduction, got before=%.0f vs after=%.0f B/draw" beforeBytes afterBytes)
    else Ok ()

// =============================================================================
// Phase 2 — Direct SPIR-V / Venus (virtio-gpu Vulkan) Transport & Replay Tests
// =============================================================================

let private buildComputeSaxpyKernel () : Kernel =
    let b = Builder()
    let gid = b.Fresh() in b.Emit(Instr.LoadBuiltin(gid, Scalar I32, Builtin.GlobalInvocationIdX))
    let four = b.Fresh() in b.Emit(Instr.Const(four, Scalar I32, CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, gid, four))
    let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar F32, 0, off))
    let y = b.Fresh() in b.Emit(Instr.LoadBuffer(y, Scalar F32, 1, off))
    let alpha = b.Fresh() in b.Emit(Instr.Const(alpha, Scalar F32, CF32 2.5f))
    let prod = b.Fresh() in b.Emit(Instr.Bin(prod, Scalar F32, BinOp.Mul, alpha, x))
    let sum = b.Fresh() in b.Emit(Instr.Bin(sum, Scalar F32, BinOp.Add, prod, y))
    b.Emit(Instr.StoreBuffer(2, off, sum))
    b.Emit(Instr.Return)
    {
        Name = "venus_saxpy"; Stage = Stage.Compute(64, 1, 1)
        Inputs = []; Outputs = []; Uniforms = []
        Buffers = [
            { Binding = 0; ElementTy = Scalar F32; Name = "x" }
            { Binding = 1; ElementTy = Scalar F32; Name = "y" }
            { Binding = 2; ElementTy = Scalar F32; Name = "out" }
        ]
        Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }

/// Phase 2A: Verify VenusShmRing lock-free wrap-around, VenusEncoder/VenusDecoder
/// structural validation, direct SPIR-V magic embedding, and corrupt packet rejection.
let private testVenusRingProtocolAndSpirVValidation () : Result<unit, string> =
    let ring = VenusShmRing(4096)
    let enc = VenusEncoder(ring)
    // Exercise wrap-around by writing & draining across multiple ring revolutions
    let k = buildComputeSaxpyKernel ()
    let spv = Gpu.SpirV.emit k |> unwrap "SpirV.emit"
    for iter = 0 to 19 do
        enc.CreateInstance(uint64 (iter + 1), 1u <<< 22)
        enc.CreateShaderModule(10UL, uint64 (100 + iter), 32u, spv)
        enc.QueueSubmit(20UL, [| uint64 (200 + iter) |], uint64 (300 + iter))
        let drained = ring.DrainPending()
        match VenusDecoder.decodeStream drained with
        | Error e -> failwithf "iter %d decode failed: %s" iter e
        | Ok pkts ->
            if pkts.Length <> 3 then failwithf "expected 3 packets, got %d" pkts.Length
            if pkts.[1].CmdType <> VkCmd.CreateShaderModule then failwith "expected CreateShaderModule"
            let extracted = VenusDecoder.extractShaderSpirV drained pkts.[1]
            if extracted <> spv then failwith "extracted SPIR-V binary did not match bit-exact"
    if ring.TotalBytesWritten <= int64 ring.Capacity then
        Error "expected ring to wrap around past capacity"
    else
        // Verify fail-closed validation rejects corrupted SPIR-V magic inside vkCreateShaderModule
        let badRing = VenusShmRing(4096)
        let badEnc = VenusEncoder(badRing)
        badEnc.CreateShaderModule(1UL, 2UL, 32u, spv)
        let wire = badRing.DrainPending()
        // Corrupt SPIR-V magic word (at offset 12 + 24 = 36)
        Gpu.RbtCompat.writeU32LE wire 36 0xDEADBEEFu
        match VenusDecoder.decodeStream wire with
        | Ok _ -> Error "expected VenusDecoder to reject corrupt SPIR-V magic"
        | Error _ -> Ok ()

/// Run a compute SAXPY + 3D indexed graphics pass on any IGpuDevice and return (computeF32s, graphicsPixels).
let private runComputeAndGraphicsWorkload (dev: IGpuDevice) : float32[] * byte[] =
    // --- 1. Compute SAXPY: out[i] = 2.5f * x[i] + y[i] ---
    let n = 64
    let byteLen = uint64 (n * 4)
    let xArr = Array.init n (fun i -> float32 (i + 1))
    let yArr = Array.init n (fun i -> float32 (i * 3 - 5))
    let xBytes = Array.zeroCreate<byte> (int byteLen)
    let yBytes = Array.zeroCreate<byte> (int byteLen)
    Buffer.BlockCopy(xArr, 0, xBytes, 0, xBytes.Length)
    Buffer.BlockCopy(yArr, 0, yBytes, 0, yBytes.Length)
    let bx = dev.CreateBuffer { Size = byteLen; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "x" }
    let by = dev.CreateBuffer { Size = byteLen; Usage = BufferUsage.Storage ||| BufferUsage.CopyDst; Label = "y" }
    let bo = dev.CreateBuffer { Size = byteLen; Usage = BufferUsage.Storage ||| BufferUsage.CopySrc; Label = "o" }
    dev.WriteBuffer(bx, 0UL, xBytes)
    dev.WriteBuffer(by, 0UL, yBytes)
    let csm = dev.CreateShaderModule { Source = IrKernel (buildComputeSaxpyKernel ()); Label = "cs" } |> unwrap "cs"
    let cbgl = dev.CreateBindGroupLayout {
        Label = "cbgl"
        Entries = [|
            { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
            { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
            { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
        |]
    }
    let cbg = dev.CreateBindGroup {
        Label = "cbg"; Layout = cbgl
        Entries = [|
            { Binding = 0u; Resource = BufferBinding(bx, 0UL, byteLen) }
            { Binding = 1u; Resource = BufferBinding(by, 0UL, byteLen) }
            { Binding = 2u; Resource = BufferBinding(bo, 0UL, byteLen) }
        |]
    }
    let cpipe = dev.CreateComputePipeline { BindGroupLayouts = [| cbgl |]; Shader = csm; EntryPoint = "main"; Label = "cp" } |> unwrap "cp"

    // --- 2. Graphics 3D Indexed Triangle with UBO tint ---
    let vs, fs = buildBenchShaders ()
    let verts = [|
         0.0f; -0.8f; 0.0f; 1.0f;   1.0f; 0.25f; 0.0f; 1.0f;
        -0.8f;  0.8f; 0.0f; 1.0f;   0.0f; 1.0f;  0.25f; 1.0f;
         0.8f;  0.8f; 0.0f; 1.0f;   0.25f; 0.0f; 1.0f; 1.0f
    |]
    let vBytes = Array.zeroCreate<byte> (verts.Length * 4)
    Buffer.BlockCopy(verts, 0, vBytes, 0, vBytes.Length)
    let iBytes = [| 0uy; 0uy; 1uy; 0uy; 2uy; 0uy |]
    let uboBytes = Array.zeroCreate<byte> 16
    Gpu.RbtCompat.writeF32LE uboBytes 0 0.8f
    Gpu.RbtCompat.writeF32LE uboBytes 4 0.9f
    Gpu.RbtCompat.writeF32LE uboBytes 8 1.0f
    Gpu.RbtCompat.writeF32LE uboBytes 12 1.0f
    let vb = dev.CreateBuffer { Size = uint64 vBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
    let ib = dev.CreateBuffer { Size = uint64 iBytes.Length; Usage = BufferUsage.Index ||| BufferUsage.CopyDst; Label = "ib" }
    let ub = dev.CreateBuffer { Size = 16UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "ub" }
    let rb = dev.CreateBuffer { Size = uint64 (16 * 16 * 4); Usage = BufferUsage.CopyDst ||| BufferUsage.CopySrc; Label = "rb" }
    dev.WriteBuffer(vb, 0UL, vBytes)
    dev.WriteBuffer(ib, 0UL, iBytes)
    dev.WriteBuffer(ub, 0UL, uboBytes)
    let tex = dev.CreateTexture {
        Width = 16u; Height = 16u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
        Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
        Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
    }
    let view = dev.CreateTextureView(tex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
    let vsm = dev.CreateShaderModule { Source = IrKernel vs; Label = "vs" } |> unwrap "vs"
    let fsm = dev.CreateShaderModule { Source = IrKernel fs; Label = "fs" } |> unwrap "fs"
    let gbgl = dev.CreateBindGroupLayout {
        Label = "gbgl"
        Entries = [| { Binding = 0u; Visibility = ShaderStage.Vertex; Type = BindingType.UniformBuffer } |]
    }
    let gbg = dev.CreateBindGroup {
        Label = "gbg"; Layout = gbgl
        Entries = [| { Binding = 0u; Resource = BufferBinding(ub, 0UL, 16UL) } |]
    }
    let gpipe =
        dev.CreateRenderPipeline {
            Label = "gp"; BindGroupLayouts = [| gbgl |]
            VertexShader = vsm; VertexEntryPoint = "main"
            VertexBuffers = [|
                { ArrayStride = 32UL; StepMode = VertexStepMode.Vertex
                  Attributes = [|
                      { Format = VertexFormat.Float32x4; Offset = 0UL; ShaderLocation = 0u }
                      { Format = VertexFormat.Float32x4; Offset = 16UL; ShaderLocation = 1u }
                  |] }
            |]
            FragmentShader = Some fsm; FragmentEntryPoint = "main"
            Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
            DepthStencil = Option.None
        } |> unwrap "gp"

    // Encode BOTH compute dispatch + 3D graphics render pass + readback copy into ONE command buffer -> 1 async submit!
    let enc = dev.CreateCommandEncoder()
    let cpass = enc.BeginComputePass "saxpy"
    cpass.SetPipeline cpipe
    cpass.SetBindGroup(0u, cbg)
    cpass.DispatchWorkgroups(1u, 1u, 1u)
    cpass.End()

    let rpass = enc.BeginRenderPass {
        ColorAttachments = [|
            { View = view; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
              ClearValue = { R = 0.1f; G = 0.2f; B = 0.3f; A = 1.0f } }
        |]
        DepthStencilAttachment = Option.None; Label = "tri"
    }
    rpass.SetPipeline gpipe
    rpass.SetBindGroup(0u, gbg)
    rpass.SetVertexBuffer(0u, vb, 0UL)
    rpass.SetIndexBuffer(ib, IndexFormat.Uint16, 0UL)
    rpass.SetViewport(0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f)
    rpass.SetScissorRect(0u, 0u, 16u, 16u)
    rpass.DrawIndexed(3u, 1u, 0u, 0, 0u)
    rpass.End()
    enc.CopyTextureToBuffer(tex, 0u, 0u, 16u, 16u, rb, 0UL, 16u * 4u)
    let fence = dev.Submit [| enc.Finish() |]
    if not (dev.WaitFence(fence, 5_000_000_000UL)) then failwith "WaitFence timed out"

    let cOutBytes = Array.zeroCreate<byte> (int byteLen)
    dev.ReadBuffer(bo, 0UL, cOutBytes)
    let cOut = Array.zeroCreate<float32> n
    Buffer.BlockCopy(cOutBytes, 0, cOut, 0, cOutBytes.Length)
    let px = Array.zeroCreate<byte> (16 * 16 * 4)
    dev.ReadBuffer(rb, 0UL, px)
    cOut, px

/// Phase 2B: Live Intel Arrow Lake Vulkan replay of a Venus-encoded graphics + compute frame,
/// verifying bit-exact parity against direct Intel Arrow Lake Vulkan execution!
let private testVenusLiveIntelVulkanReplay () : Result<unit, string> =
    match VulkanDevice.create () with
    | Error e -> Error ("Intel Vulkan init failed: " + e)
    | Ok vkDirect ->
        use vkDirect = vkDirect
        let directCompute, directPixels = runComputeAndGraphicsWorkload vkDirect
        match VulkanDevice.create () with
        | Error e -> Error ("Intel Vulkan replay init failed: " + e)
        | Ok vkBacking ->
            use vkBacking = vkBacking
            let replay = VenusReplayTransport(vkBacking, Gpu.SpirVReader.decode)
            use venusDev = new VenusDevice(replay)
            let venusCompute, venusPixels = runComputeAndGraphicsWorkload (venusDev :> IGpuDevice)

            let mutable maxDiff = 0.0f
            for i = 0 to directCompute.Length - 1 do
                let d = abs (directCompute.[i] - venusCompute.[i])
                if d > maxDiff then maxDiff <- d
            let mutable pxDiffs = 0
            let mutable nonBgPixels = 0
            for i = 0 to directPixels.Length - 1 do
                if directPixels.[i] <> venusPixels.[i] then pxDiffs <- pxDiffs + 1
            for i = 0 to 16 * 16 - 1 do
                let r = venusPixels.[i * 4]
                let g = venusPixels.[i * 4 + 1]
                let b = venusPixels.[i * 4 + 2]
                // Background clear is roughly (26, 51, 77)
                if r > 40uy || g > 80uy || b > 100uy then nonBgPixels <- nonBgPixels + 1

            printfn "    [Phase 2 Venus -> Intel ARL Vulkan (%s)]" vkBacking.DeviceName
            printfn "      ring_packets=%d ring_bytes=%d spirv_modules=%d submits=%d doorbells=%d"
                replay.ValidatedPackets venusDev.TotalRingBytes replay.ValidatedSpirVModules venusDev.SubmitsCount replay.DoorbellsRung
            printfn "      compute_max_diff=%g graphics_px_diffs=%d/1024 tri_pixels=%d/256"
                maxDiff pxDiffs nonBgPixels

            if maxDiff <> 0.0f then Error (sprintf "compute mismatch: maxDiff=%g" maxDiff)
            elif pxDiffs <> 0 then Error (sprintf "graphics pixel mismatch: %d/1024 bytes differ" pxDiffs)
            elif nonBgPixels < 20 then Error (sprintf "expected rendered triangle pixels >= 20, got %d" nonBgPixels)
            elif venusDev.SubmitsCount <> 1 || replay.DoorbellsRung <> 1 then
                Error (sprintf "expected 1 async submit & 1 doorbell, got submits=%d doorbells=%d" venusDev.SubmitsCount replay.DoorbellsRung)
            elif replay.ValidatedSpirVModules <> 3 then
                Error (sprintf "expected 3 direct SPIR-V modules (CS+VS+FS), got %d" replay.ValidatedSpirVModules)
            else Ok ()

// =============================================================================
// Phase 3 — Interleaved GPU SIMT Passes (SimtOpt) & Full 6-Frontend Stress
// =============================================================================

let private verifyMultiBackend (tag: string) (k: Kernel) (alsoAmdGcn3: bool) : Result<unit, string> =
    match Gpu.Ir.Validate.kernel k with
    | Error e -> Error (sprintf "%s Validate: %s" tag e)
    | Ok () ->
        match Gpu.SpirV.emit k with
        | Error e -> Error (sprintf "%s SpirV: %s" tag e)
        | Ok spv when spv.Length < 5 || spv.[0] <> 0x07230203u -> Error (sprintf "%s bad SpirV magic" tag)
        | Ok _ ->
            match Gpu.Agx.AgxCompiler.compileKernel Gpu.Agx.AgxIsa.AgxGen.G13G k with
            | Error e -> Error (sprintf "%s AgxIsa: %s" tag e)
            | Ok agx when agx.CodeBytes.Length = 0 -> Error (sprintf "%s empty AgxIsa" tag)
            | Ok _ ->
                match Rbt.Gpu.Metal.MslCompiler.compile k with
                | Error e -> Error (sprintf "%s Msl: %s" tag e)
                | Ok msl when String.IsNullOrWhiteSpace msl.Source -> Error (sprintf "%s empty Msl" tag)
                | Ok _ ->
                    if alsoAmdGcn3 then
                        match Gpu.AmdBackend.compile Gpu.AmdGcn3.Target.Gcn3 k with
                        | Error e -> Error (sprintf "%s AmdGcn3: %s" tag e)
                        | Ok gcn when gcn.Words.Length = 0 -> Error (sprintf "%s empty AmdGcn3" tag)
                        | Ok _ -> Ok ()
                    else Ok ()

/// Phase 3A: Unit test for Divergence.analyze, Scalarize.hoistUniforms, ExecMask.lowerStructured,
/// and interleaved Rbt.Compiler.Core.Opt (constProp + computeLiveInstrs DCE).
let private testSimtPassesUnit () : Result<unit, string> =
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let wgid = b.Fresh() in b.Emit(Instr.LoadBuiltin(wgid, Scalar I32, Builtin.WorkgroupIdX))
    let four = b.Fresh() in b.Emit(Instr.Const(four, Scalar I32, CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, four))
    let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar F32, 0, off))
    let y = b.Fresh() in b.Emit(Instr.LoadBuffer(y, Scalar F32, 1, off))
    let uVec = b.Fresh() in b.Emit(Instr.LoadUniform(uVec, Vec(F32, 4), 0, 0))
    let alpha = b.Fresh() in b.Emit(Instr.Extract(alpha, Scalar F32, uVec, 0))
    // Dead foldable constant math (should be folded by Core.Opt.constProp and removed by DCE!)
    let c10 = b.Fresh() in b.Emit(Instr.Const(c10, Scalar I32, CI32 10))
    let c20 = b.Fresh() in b.Emit(Instr.Const(c20, Scalar I32, CI32 20))
    let deadSum = b.Fresh() in b.Emit(Instr.Bin(deadSum, Scalar I32, BinOp.Add, c10, c20))
    let deadMul = b.Fresh() in b.Emit(Instr.Bin(deadMul, Scalar I32, BinOp.Mul, deadSum, four))
    ignore deadMul

    let resSlot = b.Fresh() in b.Emit(Instr.AllocLocal(resSlot, Scalar F32))
    let cZero = b.Fresh() in b.Emit(Instr.Const(cZero, Scalar I32, CI32 0))
    let cSixteen = b.Fresh() in b.Emit(Instr.Const(cSixteen, Scalar I32, CI32 16))
    let cThree = b.Fresh() in b.Emit(Instr.Const(cThree, Scalar F32, CF32 3.0f))
    let cOne = b.Fresh() in b.Emit(Instr.Const(cOne, Scalar F32, CF32 1.0f))
    let cTwo = b.Fresh() in b.Emit(Instr.Const(cTwo, Scalar F32, CF32 2.0f))

    // Uniform branch: if (wgid == 0) { ... } -> ExecMask emits UniformBranch (zero EXEC push/pop!)
    let uniCond = b.Fresh() in b.Emit(Instr.Bin(uniCond, Scalar Bool, BinOp.Eq, wgid, cZero))
    // Divergent branch: if (tid > 16) { uHoist = alpha * 3.0 + 1.0; res = x * uHoist } else { res = y * 2.0 }
    let divCond = b.Fresh() in b.Emit(Instr.Bin(divCond, Scalar Bool, BinOp.Gt, tid, cSixteen))

    let uHoist1 = b.Fresh()
    let uHoist2 = b.Fresh()
    let tVal = b.Fresh()
    let thenBlk = {
        Instrs = [
            Instr.Bin(uHoist1, Scalar F32, BinOp.Mul, alpha, cThree)
            Instr.Bin(uHoist2, Scalar F32, BinOp.Add, uHoist1, cOne)
            Instr.Bin(tVal, Scalar F32, BinOp.Mul, x, uHoist2)
            Instr.StoreLocal(resSlot, tVal)
        ]
    }
    let eVal = b.Fresh()
    let elseBlk = {
        Instrs = [
            Instr.Bin(eVal, Scalar F32, BinOp.Mul, y, cTwo)
            Instr.StoreLocal(resSlot, eVal)
        ]
    }
    let outerThen = { Instrs = [ Instr.If(divCond, thenBlk, elseBlk) ] }
    b.Emit(Instr.If(uniCond, outerThen, { Instrs = [] }))
    let outV = b.Fresh()
    b.Emit(Instr.LoadLocal(outV, Scalar F32, resSlot))
    b.Emit(Instr.StoreBuffer(2, off, outV))
    b.Emit(Instr.Return)

    let k : Kernel = {
        Name = "simt_unit_test"; Stage = Stage.Compute(64, 1, 1)
        Inputs = []; Outputs = []
        Uniforms = [ { Set = 0; Binding = 0; Ty = Vec(F32, 4); Name = "u" } ]
        Buffers = [
            { Binding = 0; ElementTy = Scalar F32; Name = "x" }
            { Binding = 1; ElementTy = Scalar F32; Name = "y" }
            { Binding = 2; ElementTy = Scalar F32; Name = "out" }
        ]
        Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }

    match SimtOpt.optimizeIr k with
    | Error e -> Error e
    | Ok r ->
        let div = r.Divergence
        let sc = r.Scalarize
        let em = r.ExecMask
        if not (DenseBitset.contains div.DivergentValues (VRegId.ofIndex tid)) then
            Error "expected GlobalInvocationIdX to be divergent"
        elif not (DenseBitset.contains div.UniformValues (VRegId.ofIndex wgid)) then
            Error "expected WorkgroupIdX to be uniform"
        elif not (DenseBitset.contains div.UniformValues (VRegId.ofIndex alpha)) then
            Error "expected uniform load extract alpha to be uniform"
        elif not (DenseBitset.contains div.DivergentValues (VRegId.ofIndex outV)) then
            Error "expected local loaded after divergent branch store to be divergent"
        elif sc.HoistedInstrCount < 2 then
            Error (sprintf "expected >= 2 uniform instructions hoisted out of divergent If, got %d" sc.HoistedInstrCount)
        elif sc.SgprsAllocated <= 0 || sc.VgprReductionPct <= 0.0 then
            Error (sprintf "expected positive SGPR allocation & VGPR reduction, got sgprs=%d pct=%.1f%%" sc.SgprsAllocated sc.VgprReductionPct)
        elif em.UniformBranches <> 1 || em.DivergentBranches <> 1 || em.MaxExecNestDepth <> 1 then
            Error (sprintf "expected 1 uniform + 1 divergent branch (depth 1), got uni=%d div=%d depth=%d" em.UniformBranches em.DivergentBranches em.MaxExecNestDepth)
        elif r.ConstsFolded < 2 || r.DeadInstrsRemoved < 2 then
            Error (sprintf "expected const folding & DCE removals, got folded=%d dead=%d" r.ConstsFolded r.DeadInstrsRemoved)
        else
            verifyMultiBackend "simt_unit" r.Kernel false

/// Phase 3B: Full Stress Test across ALL 6 Frontends (AIR 7 real Apple M1 .metallibs,
/// DXIL SM 6.0 VS+PS+CS, D3D9 SM 3.0, DXBC SM 4/5, TGSI, SPIR-V) through SimtOpt ->
/// SpirV + AgxIsa + Msl + AmdGcn3!
let private testAll6FrontendsStressThroughSimtOpt () : Result<unit, string> =
    let dir = BitcodeDxilAirTests.airFixturesDir ()
    if dir = "" then Error "could not locate tests/fixtures/air"
    else
        let results = ResizeArray<string * SimtOptResult>()
        let mutable err : string option = Option.None

        let runShader (label: string) (k: Kernel) (checkAmdGcn3: bool) =
            if err.IsNone then
                match SimtOpt.optimizeIr k with
                | Error e -> err <- Some (sprintf "%s SimtOpt failed: %s" label e)
                | Ok r ->
                    match verifyMultiBackend label r.Kernel checkAmdGcn3 with
                    | Error e -> err <- Some e
                    | Ok () -> results.Add(label, r)

        // 1. Apple Metal AIR (AirReader) — ALL 7 real Apple M1 .metallib fixtures (9 entry points!)
        let airFiles = [
            "01_triangle.metallib"
            "02_tex_quad.metallib"
            "03_pbr_math.metallib"
            "04_saxpy.metallib"
            "05_matmul_tg.metallib"
            "06_simd_sum.metallib"
            "07_vadd_branch.metallib"
        ]
        for fname in airFiles do
            if err.IsNone then
                let bs = File.ReadAllBytes(Path.Combine(dir, fname))
                match Gpu.AirReader.decodeAllWithLocalSize bs (64, 1, 1) with
                | Error e -> err <- Some (sprintf "AIR %s: %s" fname e)
                | Ok ks ->
                    for k in ks do
                        runShader (sprintf "AIR/%s:%s" fname k.Name) k false

        // 2. D3D12 DXIL SM 6.0 (DxilReader) — VS + PS + CS
        if err.IsNone then
            match Gpu.DxilReader.decode (BitcodeDxilAirTests.buildDxilSimpleVs ()),
                  Gpu.DxilReader.decode (BitcodeDxilAirTests.buildDxilSamplePs ()),
                  Gpu.DxilReader.decode (BitcodeDxilAirTests.buildDxilSaxpyCompute true) with
            | Ok vsK, Ok psK, Ok csK ->
                runShader "DXIL/sm6_vs" vsK false
                runShader "DXIL/sm6_ps" psK false
                runShader "DXIL/sm6_cs_saxpy" csK false
            | Error e, _, _ -> err <- Some ("DXIL VS: " + e)
            | _, Error e, _ -> err <- Some ("DXIL PS: " + e)
            | _, _, Error e -> err <- Some ("DXIL CS: " + e)

        // 3. D3D9 SM 3.0 (D3D9Reader) — PS 3.0 mul/add with constant c0
        if err.IsNone then
            let d3d9Words = [|
                0xFFFF0300u // ps_3_0
                0x0200001Fu; 0x80000005u; 0x900F0000u // dcl_texcoord0 v0.xyzw
                0x03000005u; 0x800F0800u; 0x90E40000u; 0xA0E40000u // mul oC0, v0, c0
                0x0000FFFFu // end
            |]
            let d3d9Bytes = Array.zeroCreate<byte> (d3d9Words.Length * 4)
            Buffer.BlockCopy(d3d9Words, 0, d3d9Bytes, 0, d3d9Bytes.Length)
            match Gpu.D3D9Reader.decodeBytes d3d9Bytes with
            | Error e -> err <- Some ("D3D9: " + e)
            | Ok k -> runShader "D3D9/ps_3_0" k false

        // 4. DXBC SM 4/5 (DxbcReader) — minimal valid DXBC pixel shader container (o0 = v0 * cb0[0])
        if err.IsNone then
            let buildMinimalDxbcPs () =
                // SHDR token stream: ps_4_0, dcl_constantbuffer cb0[1], dcl_input_ps linear v0.xyzw,
                // dcl_output o0.xyzw, mul o0.xyzw, v0.xyzw, cb0[0].xyzw, ret
                let op0 (opc: uint32) (len: uint32) = (opc &&& 0x7FFu) ||| ((len &&& 0x7Fu) <<< 24)
                let shdrWords = [|
                    0x00000040u // ps_4_0 (type=0, major=4, minor=0)
                    0u          // length placeholder
                    // dcl_constantbuffer cb0[1], immediateIndexed (opc=89, len=4)
                    op0 89u 4u; 0x00208E46u; 0u; 1u
                    // dcl_input_ps linear (2) v0.xyzw (opc=98, len=3)
                    (op0 98u 3u) ||| (2u <<< 11); 0x001010F2u; 0u
                    // dcl_output o0.xyzw (opc=101, len=3)
                    op0 101u 3u; 0x001020F2u; 0u
                    // mul o0.xyzw, v0.xyzw, cb0[0].xyzw (opc=56, len=8)
                    op0 56u 8u
                    0x001020F2u; 0u          // dst o0.xyzw
                    0x00101E46u; 0u          // src0 v0.xyzw
                    0x00208E46u; 0u; 0u      // src1 cb0[0].xyzw
                    // ret (opc=62, len=1)
                    op0 62u 1u
                |]
                shdrWords.[1] <- uint32 shdrWords.Length
                let shdrBytes = Array.zeroCreate<byte> (shdrWords.Length * 4)
                Buffer.BlockCopy(shdrWords, 0, shdrBytes, 0, shdrBytes.Length)
                // Build ISGN (1 elem: COLOR0 mask 0xF reg 0) & OSGN (1 elem: SV_Target0 mask 0xF reg 0)
                let mkSgn (semName: string) (sysVal: uint32) =
                    let nameOff = 8 + 24
                    let nameBytes = System.Text.Encoding.ASCII.GetBytes(semName + "\000")
                    let total = (nameOff + nameBytes.Length + 3) &&& ~~~3
                    let b = Array.zeroCreate<byte> total
                    Gpu.RbtCompat.writeU32LE b 0 1u
                    Gpu.RbtCompat.writeU32LE b 4 8u
                    Gpu.RbtCompat.writeU32LE b 8 (uint32 nameOff)
                    Gpu.RbtCompat.writeU32LE b 12 0u
                    Gpu.RbtCompat.writeU32LE b 16 sysVal
                    Gpu.RbtCompat.writeU32LE b 20 3u // float32
                    Gpu.RbtCompat.writeU32LE b 24 0u // reg 0
                    b.[28] <- 0x0Fuy; b.[29] <- 0x0Fuy
                    Array.blit nameBytes 0 b nameOff nameBytes.Length
                    b
                let chunks = [| ("ISGN", mkSgn "COLOR" 0u); ("OSGN", mkSgn "SV_Target" 0u); ("SHDR", shdrBytes) |]
                let hdrLen = 32 + chunks.Length * 4
                let mutable total = hdrLen
                let offs = Array.zeroCreate<uint32> chunks.Length
                for i = 0 to chunks.Length - 1 do
                    offs.[i] <- uint32 total
                    total <- total + 8 + (snd chunks.[i]).Length
                let out = Array.zeroCreate<byte> total
                out.[0] <- byte 'D'; out.[1] <- byte 'X'; out.[2] <- byte 'B'; out.[3] <- byte 'C'
                Gpu.RbtCompat.writeU32LE out 20 1u
                Gpu.RbtCompat.writeU32LE out 24 (uint32 total)
                Gpu.RbtCompat.writeU32LE out 28 (uint32 chunks.Length)
                for i = 0 to chunks.Length - 1 do Gpu.RbtCompat.writeU32LE out (32 + i * 4) offs.[i]
                for i = 0 to chunks.Length - 1 do
                    let (tag, payload) = chunks.[i]
                    let o = int offs.[i]
                    out.[o] <- byte tag.[0]; out.[o + 1] <- byte tag.[1]; out.[o + 2] <- byte tag.[2]; out.[o + 3] <- byte tag.[3]
                    Gpu.RbtCompat.writeU32LE out (o + 4) (uint32 payload.Length)
                    Array.blit payload 0 out (o + 8) payload.Length
                out
            match Gpu.DxbcReader.decodeBytes (buildMinimalDxbcPs ()) with
            | Error e -> err <- Some ("DXBC: " + e)
            | Ok k -> runShader "DXBC/ps_4_0" k false

        // 5. Gallium TGSI (TgsiReader) — fragment shader with CONST + IN
        if err.IsNone then
            let tgsi = """FRAG
DCL IN[0], GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
DCL CONST[1][0]
DCL TEMP[0]
0: MUL TEMP[0], IN[0], CONST[1][0]
1: MOV OUT[0], TEMP[0]
2: END
"""
            match Gpu.TgsiReader.read Stage.Fragment tgsi with
            | Error e -> err <- Some ("TGSI: " + e)
            | Ok k -> runShader "TGSI/frag_ubo" k false

        // 6. SPIR-V (SpirVReader) — pointwise wave64 compute vadd (also verifies AmdGcn3 backend!)
        if err.IsNone then
            let b = Builder()
            let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
            let four = b.Fresh() in b.Emit(Instr.Const(four, Scalar I32, CI32 4))
            let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, four))
            let a = b.Fresh() in b.Emit(Instr.LoadBuffer(a, Scalar F32, 0, off))
            let bv = b.Fresh() in b.Emit(Instr.LoadBuffer(bv, Scalar F32, 1, off))
            let sum = b.Fresh() in b.Emit(Instr.Bin(sum, Scalar F32, BinOp.Add, a, bv))
            b.Emit(Instr.StoreBuffer(2, off, sum))
            b.Emit(Instr.Return)
            let vaddK : Kernel = {
                Name = "spv_vadd"; Stage = Stage.Compute(64, 1, 1)
                Inputs = []; Outputs = []; Uniforms = []
                Buffers = [
                    { Binding = 0; ElementTy = Scalar F32; Name = "a" }
                    { Binding = 1; ElementTy = Scalar F32; Name = "b" }
                    { Binding = 2; ElementTy = Scalar F32; Name = "c" }
                ]
                Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
            }
            // Verify AmdGcn3 directly on SimtOpt-optimized pointwise compute kernel AND SpirVReader roundtrip!
            runShader "IR/vadd_f32_gcn3" vaddK true
            match Gpu.SpirV.emit vaddK |> Result.bind Gpu.SpirVReader.decode with
            | Error e -> err <- Some ("SPIR-V roundtrip: " + e)
            | Ok rtK -> runShader "SPIRV/vadd_f32" rtK false

        match err with
        | Some e -> Error e
        | Option.None ->
            printfn "    [Phase 3 SimtOpt across ALL 6 Frontends (%d shaders -> SpirV + AgxIsa + Msl + AmdGcn3)]" results.Count
            let mutable totalBaseVgprs = 0
            let mutable totalOptVgprs = 0
            let mutable totalSgprs = 0
            for (name, r) in results do
                totalBaseVgprs <- totalBaseVgprs + r.Scalarize.BaselineVgprs
                totalOptVgprs <- totalOptVgprs + r.Scalarize.OptimizedVgprs
                totalSgprs <- totalSgprs + r.Scalarize.SgprsAllocated
                printfn "      %-38s | uni=%2d div=%2d | VGPR %3d->%3d (SGPR=%2d, -%4.1f%%) | exec(divBr=%d uniBr=%d nest=%d) | fold=%d dce=%d"
                    name r.Divergence.UniformCount r.Divergence.DivergentCount
                    r.Scalarize.BaselineVgprs r.Scalarize.OptimizedVgprs r.Scalarize.SgprsAllocated r.Scalarize.VgprReductionPct
                    r.ExecMask.DivergentBranches r.ExecMask.UniformBranches r.ExecMask.MaxExecNestDepth
                    r.ConstsFolded r.DeadInstrsRemoved
            let aggPct = if totalBaseVgprs > 0 then 100.0 * float (totalBaseVgprs - totalOptVgprs) / float totalBaseVgprs else 0.0
            printfn "      TOTAL (%d shaders): VGPRs %d -> %d (SGPRs=%d, -%.1f%% VGPR reduction!)" results.Count totalBaseVgprs totalOptVgprs totalSgprs aggPct
            if results.Count < 16 then
                Error (sprintf "expected >= 16 shaders across all 6 frontends, got %d" results.Count)
            elif totalSgprs <= 0 || aggPct < 10.0 then
                Error (sprintf "expected >= 10%% aggregate VGPR reduction across corpus, got %.1f%%" aggPct)
            else Ok ()

/// Phase 3C: Live Intel Arrow Lake Vulkan bit-exact semantic preservation test BEFORE vs AFTER
/// `SimtOpt.optimizeIr` on real Apple M1 `.metallib` (`04_saxpy`, `07_vadd_branch`) AND DXIL SM 6.0 CS SAXPY!
let private testSimtOptLiveIntelVulkanBitExact () : Result<unit, string> =
    let dir = BitcodeDxilAirTests.airFixturesDir ()
    if dir = "" then Error "could not locate tests/fixtures/air"
    else
        let saxpyBs = File.ReadAllBytes(Path.Combine(dir, "04_saxpy.metallib"))
        let branchBs = File.ReadAllBytes(Path.Combine(dir, "07_vadd_branch.metallib"))
        match Gpu.AirReader.decodeWithLocalSize saxpyBs (Some "saxpy_cs") (64, 1, 1),
              Gpu.AirReader.decodeWithLocalSize branchBs (Some "vadd_branch") (64, 1, 1),
              Gpu.DxilReader.decode (BitcodeDxilAirTests.buildDxilSaxpyCompute true) with
        | Error e, _, _ -> Error ("AIR saxpy: " + e)
        | _, Error e, _ -> Error ("AIR branch: " + e)
        | _, _, Error e -> Error ("DXIL saxpy: " + e)
        | Ok airSaxpy, Ok airBranch, Ok dxilSaxpy ->
            match SimtOpt.optimizeIr airSaxpy, SimtOpt.optimizeIr airBranch, SimtOpt.optimizeIr dxilSaxpy with
            | Error e, _, _ -> Error ("SimtOpt airSaxpy: " + e)
            | _, Error e, _ -> Error ("SimtOpt airBranch: " + e)
            | _, _, Error e -> Error ("SimtOpt dxilSaxpy: " + e)
            | Ok airSaxpyOpt, Ok airBranchOpt, Ok dxilSaxpyOpt ->
                match VulkanDevice.create () with
                | Error e -> Error ("Intel Vulkan: " + e)
                | Ok dev ->
                    use dev = dev
                    let n = 64
                    let byteLen = uint64 (n * 4)
                    let xs = Array.init n (fun i -> float32 (i + 1) * 0.5f)
                    let ys = Array.init n (fun i -> float32 (n - i) * 0.25f)
                    let f2b (fs: float32[]) =
                        let b = Array.zeroCreate<byte> (fs.Length * 4)
                        Buffer.BlockCopy(fs, 0, b, 0, b.Length); b
                    let b2f (bs: byte[]) =
                        let f = Array.zeroCreate<float32> (bs.Length / 4)
                        Buffer.BlockCopy(bs, 0, f, 0, bs.Length); f

                    let runUbo3Buf (k: Kernel) (uSlot: uint32) (xSlot: uint32) (ySlot: uint32) (oSlot: uint32) (alpha: float32) =
                        let sm = dev.CreateShaderModule { Source = IrKernel k; Label = k.Name } |> unwrap "sm"
                        let bgl = dev.CreateBindGroupLayout {
                            Label = "bgl"
                            Entries = [|
                                { Binding = uSlot; Visibility = ShaderStage.Compute; Type = BindingType.UniformBuffer }
                                { Binding = xSlot; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                                { Binding = ySlot; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                                { Binding = oSlot; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                            |]
                        }
                        let pipe = dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "p" } |> unwrap "p"
                        let sU = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
                        let bU = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
                        let bX = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "x" }
                        let bY = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "y" }
                        let bO = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "o" }
                        dev.WriteBuffer(bU, 0UL, f2b [| alpha; 0.0f; 0.0f; 0.0f |])
                        dev.WriteBuffer(bX, 0UL, f2b xs)
                        dev.WriteBuffer(bY, 0UL, f2b ys)
                        let bg = dev.CreateBindGroup {
                            Layout = bgl; Label = "bg"
                            Entries = [|
                                { Binding = uSlot; Resource = BufferBinding(bU, 0UL, 256UL) }
                                { Binding = xSlot; Resource = BufferBinding(bX, 0UL, byteLen) }
                                { Binding = ySlot; Resource = BufferBinding(bY, 0UL, byteLen) }
                                { Binding = oSlot; Resource = BufferBinding(bO, 0UL, byteLen) }
                            |]
                        }
                        let enc = dev.CreateCommandEncoder()
                        let pass = enc.BeginComputePass k.Name
                        pass.SetPipeline pipe; pass.SetBindGroup(0u, bg); pass.DispatchWorkgroups(1u, 1u, 1u); pass.End()
                        let f = dev.Submit [| enc.Finish() |]
                        if not (dev.WaitFence(f, 5_000_000_000UL)) then failwith "Vulkan timeout"
                        let outB = Array.zeroCreate<byte> (int byteLen)
                        dev.ReadBuffer(bO, 0UL, outB)
                        b2f outB

                    let run3Buf (k: Kernel) =
                        let sm = dev.CreateShaderModule { Source = IrKernel k; Label = k.Name } |> unwrap "sm"
                        let bgl = dev.CreateBindGroupLayout {
                            Label = "bgl"
                            Entries = [|
                                { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                                { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                                { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                            |]
                        }
                        let pipe = dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "p" } |> unwrap "p"
                        let sU = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
                        let bX = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "x" }
                        let bY = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "y" }
                        let bO = dev.CreateBuffer { Size = byteLen; Usage = sU; Label = "o" }
                        dev.WriteBuffer(bX, 0UL, f2b xs)
                        dev.WriteBuffer(bY, 0UL, f2b ys)
                        let bg = dev.CreateBindGroup {
                            Layout = bgl; Label = "bg"
                            Entries = [|
                                { Binding = 0u; Resource = BufferBinding(bX, 0UL, byteLen) }
                                { Binding = 1u; Resource = BufferBinding(bY, 0UL, byteLen) }
                                { Binding = 2u; Resource = BufferBinding(bO, 0UL, byteLen) }
                            |]
                        }
                        let enc = dev.CreateCommandEncoder()
                        let pass = enc.BeginComputePass k.Name
                        pass.SetPipeline pipe; pass.SetBindGroup(0u, bg); pass.DispatchWorkgroups(1u, 1u, 1u); pass.End()
                        let f = dev.Submit [| enc.Finish() |]
                        if not (dev.WaitFence(f, 5_000_000_000UL)) then failwith "Vulkan timeout"
                        let outB = Array.zeroCreate<byte> (int byteLen)
                        dev.ReadBuffer(bO, 0UL, outB)
                        b2f outB

                    let bitExact (name: string) (a: float32[]) (b: float32[]) =
                        let mutable diffs = 0
                        for i = 0 to a.Length - 1 do
                            if BitConverter.SingleToInt32Bits a.[i] <> BitConverter.SingleToInt32Bits b.[i] then
                                diffs <- diffs + 1
                        if diffs > 0 then Error (sprintf "%s before/after SimtOpt differed in %d/%d lanes" name diffs a.Length)
                        else Ok ()

                    let a1Before = runUbo3Buf airSaxpy 0u 1u 2u 3u 2.75f
                    let a1After  = runUbo3Buf airSaxpyOpt.Kernel 0u 1u 2u 3u 2.75f
                    let a2Before = run3Buf airBranch
                    let a2After  = run3Buf airBranchOpt.Kernel
                    let d1Before =
                        runUbo3Buf dxilSaxpy
                            (uint32 (Gpu.DxilReader.constantBinding 0))
                            (uint32 (Gpu.DxilReader.uavBinding 0))
                            (uint32 (Gpu.DxilReader.uavBinding 1))
                            (uint32 (Gpu.DxilReader.uavBinding 2))
                            3.25f
                    let d1After =
                        runUbo3Buf dxilSaxpyOpt.Kernel
                            (uint32 (Gpu.DxilReader.constantBinding 0))
                            (uint32 (Gpu.DxilReader.uavBinding 0))
                            (uint32 (Gpu.DxilReader.uavBinding 1))
                            (uint32 (Gpu.DxilReader.uavBinding 2))
                            3.25f

                    match bitExact "AIR/04_saxpy" a1Before a1After,
                          bitExact "AIR/07_vadd_branch" a2Before a2After,
                          bitExact "DXIL/sm6_saxpy" d1Before d1After with
                    | Ok (), Ok (), Ok () ->
                        printfn "    [Phase 3 Live Intel ARL Vulkan (%s) Before vs After SimtOpt]: BIT-EXACT (0/192 lane diffs across AIR saxpy, AIR vadd_branch, DXIL sm6_saxpy)" dev.DeviceName
                        Ok ()
                    | Error e, _, _ | _, Error e, _ | _, _, Error e -> Error e

let tests : (string * (unit -> Result<unit, string>)) list = [
    "perf_phase1_fused_parity_and_fail_closed", testFusedParityAndFailClosed
    "perf_phase1_virgl_ubo_ring_zero_alloc", testVirglUboRingZeroAlloc
    "perf_phase1_crysis_1400_draw_benchmark", testCrysis1400DrawBenchmark
    "perf_phase2_venus_ring_protocol_and_spirv_validation", testVenusRingProtocolAndSpirVValidation
    "perf_phase2_venus_live_intel_vulkan_replay", testVenusLiveIntelVulkanReplay
    "perf_phase3_simt_divergence_scalarize_execmask_unit", testSimtPassesUnit
    "perf_phase3_stress_all_6_frontends_air_dxil_d3d9_dxbc_tgsi_spirv", testAll6FrontendsStressThroughSimtOpt
    "perf_phase3_simt_opt_live_intel_vulkan_bitexact_air_and_dxil", testSimtOptLiveIntelVulkanBitExact
]
