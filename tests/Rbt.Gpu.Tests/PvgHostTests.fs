module Gpu.PvgHostTests

// Phase 4 — Pure-F# ParavirtualizedGraphics Host (`PvgHost.fs`) + `PVGT` v1
// Binary Trace Replay Verification LIVE on Intel Arrow Lake Vulkan + Apple M1/M2 AGX!
//
// Embeds REAL Apple M1 `.metallib` fixtures (`01_triangle.metallib`, `04_saxpy.metallib`,
// `07_vadd_branch.metallib`, `03_pbr_math.metallib`) AND raw extracted LLVM bitcode
// (`0x0B17C0DE` / `BC\xC0\xDE`) into `PVGT` v1 binary traces matching `os/pvg_mmio.fs`
// byte-for-byte, and verifies:
//   1. Compute SAXPY + branch shaders execute BIT-EXACT (0 lane diffs) into IOSurfaces
//      on LIVE Intel Arrow Lake Vulkan.
//   2. Graphics triangle shader renders BIT-EXACT pixels (0 byte diffs) into IOSurface
//      textures (RGBA8Unorm & BGRA8Unorm) on LIVE Intel Arrow Lake Vulkan.
//   3. `03_pbr_math.metallib` + every shader in every trace lowers cleanly through
//      `AirReader` -> `SimtOpt.optimizeIr` -> BOTH `SpirV` AND bare-metal `AgxIsa`!
//   4. Live `PvgFrontend` callback invocation matches offline `PVGT` v1 replay bit-exact!

open System
open System.IO
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.PvgHost
open Gpu.Agx.AgxIsa
open Rbt.Gpu.Device
open Rbt.Gpu.Vulkan

let private unwrap label = function
    | Ok v -> v
    | Error e -> failwithf "%s: %s" label e

let private floatsToBytes (fs: float32[]) : byte[] =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    for i = 0 to fs.Length - 1 do writeF32LE bs (i * 4) fs.[i]
    bs

let private bytesToFloats (bs: byte[]) : float32[] =
    Array.init (bs.Length / 4) (fun i -> readF32LE bs (i * 4))

let private loadAirFixture (name: string) : byte[] =
    let dir = BitcodeDxilAirTests.airFixturesDir ()
    if String.IsNullOrEmpty dir then failwith "could not locate tests/fixtures/air"
    File.ReadAllBytes(Path.Combine(dir, name))

/// Extract both the Darwin-wrapped (0x0B17C0DE) slice and inner raw LLVM bitcode (BC\xC0\xDE)
/// from a real Apple M1 `.metallib` file.
let private extractBitcodeSlices (mtlb: byte[]) : byte[] * byte[] =
    let funcs = Gpu.AirReader.listFunctions mtlb |> unwrap "listFunctions"
    let f0 = funcs.[0]
    let wrapped = Array.sub mtlb f0.BitcodeOffset f0.BitcodeSize
    if readU32LE wrapped 0 = MAGIC_LLVM_WRAPPER then
        let innerOff = int (readU32LE wrapped 8)
        let innerSz = int (readU32LE wrapped 12)
        let rawBc = Array.sub wrapped innerOff innerSz
        wrapped, rawBc
    else
        wrapped, wrapped

// =============================================================================
// Test 1: PVGT v1 Binary Trace Codec Byte-Exact Match with os/pvg_mmio.fs +
//         Fail-Closed Validation + IOSurface / TaskMem Lifecycle
// =============================================================================

let private testPvgTraceCodecAndLifecycle () : Result<unit, string> =
    let tb = PvgTraceBuilder()
    tb.DeviceReset()
    tb.CreateIoSurface
        { SurfaceId = 10u; Width = 32u; Height = 16u; BytesPerRow = 128u
          Format = Bgra8Unorm; BackingIpa = 0x80001000UL; BackingBytes = 2048UL }
    tb.MapTaskMemory
        { TaskId = 1u; MapId = 7u; GuestIpa = 0x90000000UL; GuestVa = 0x100000000UL
          Length = 4096UL; Flags = 3u }
    tb.UploadSurfaceBytes(10u, 0u, [| 0x11uy; 0x22uy; 0x33uy; 0x44uy |])
    tb.CreateContext(1u, 0u)
    tb.Present(10u, 0u, 0xCAFEBABEUL)
    tb.SignalFence(777UL)
    tb.UnmapTaskMemory(1u, 7u)
    tb.DestroyContext(1u)
    tb.DestroyIoSurface(10u)

    let blob = tb.ToBytes()
    // Verify exact 24-byte PVGT v1 file header matching os/pvg_mmio.fs
    if blob.Length < TRACE_HEADER_SIZE then Error "PVGT blob too short"
    elif readU32LE blob 0 <> TRACE_MAGIC then Error "PVGT magic mismatch"
    elif readU16LE blob 4 <> TRACE_VERSION then Error "PVGT version mismatch"
    elif readU16LE blob 6 <> uint16 TRACE_HEADER_SIZE then Error "PVGT header size mismatch"
    elif readU64LE blob 16 <> uint64 (blob.Length - TRACE_HEADER_SIZE) then Error "PVGT payloadBytes mismatch"
    else
        match PvgTraceCodec.decode blob with
        | TraceErr e -> Error (sprintf "PVGT decode failed: %A" e)
        | TraceOk events ->
            if uint32 events.Length <> readU32LE blob 12 then
                Error (sprintf "event count mismatch: hdr=%u decoded=%d" (readU32LE blob 12) events.Length)
            else
                // Re-encode must be byte-for-byte identical
                let reEncoded = PvgTraceCodec.encode events
                if reEncoded <> blob then Error "PVGT encode/decode round-trip not byte-exact"
                else
                    // Verify fail-closed errors
                    let badMagic = Array.copy blob
                    writeU32LE badMagic 0 0xDEADBEEFu
                    let badVer = Array.copy blob
                    writeU16LE badVer 4 99us
                    let trunc = Array.sub blob 0 10
                    match PvgTraceCodec.decode badMagic, PvgTraceCodec.decode badVer, PvgTraceCodec.decode trunc with
                    | TraceErr (TraceBadMagic _), TraceErr (TraceUnsupportedVersion 99us), TraceErr TraceTruncatedHeader ->
                        // Replay lifecycle onto headless PvgHost
                        use host = new PvgHost(AgxTarget G13G)
                        match host.ReplayTrace blob with
                        | TraceErr e -> Error (sprintf "replay failed: %A" e)
                        | TraceOk rep ->
                            if rep.FrontendFailures <> 0 then
                                Error (sprintf "unexpected frontend failures=%d lastErr=%A" rep.FrontendFailures host.LastError)
                            elif host.Stats.SurfacesCreated <> 1 || host.Stats.SurfacesDestroyed <> 1 || host.Stats.ActiveSurfaces <> 0 then
                                Error "IOSurface create/destroy accounting mismatch"
                            elif host.Stats.TaskMemsMapped <> 1 || host.Stats.TaskMemsUnmapped <> 1 || host.Stats.ActiveTaskMems <> 0 then
                                Error "TaskMem map/unmap accounting mismatch"
                            elif host.Stats.LastCompletedFence <> 777UL || host.Stats.LastPresentSyncToken <> 0xCAFEBABEUL then
                                Error "Fence/Present telemetry mismatch"
                            else Ok ()
                    | _ -> Error "expected fail-closed PVGT errors on corrupt streams"

// =============================================================================
// Test 2: LIVE Intel Arrow Lake Vulkan Compute PVGT v1 Trace Replay
//         (04_saxpy.metallib + 07_vadd_branch.metallib + raw BC\xC0\xDE bitcode)
//         -> AirReader -> SimtOpt -> SpirV (LIVE Vulkan) + AgxIsa (M1 G13G)!
// =============================================================================

let private testPvgLiveIntelVulkanComputeBitExact () : Result<unit, string> =
    let saxpyMtlb = loadAirFixture "04_saxpy.metallib"
    let branchMtlb = loadAirFixture "07_vadd_branch.metallib"
    let saxpyWrapped, saxpyRawBc = extractBitcodeSlices saxpyMtlb
    if readU32LE saxpyRawBc 0 <> MAGIC_LLVM_BITCODE then
        Error (sprintf "expected extracted raw LLVM bitcode magic 0x%08x, got 0x%08x" MAGIC_LLVM_BITCODE (readU32LE saxpyRawBc 0))
    else
        let n = 64
        let byteLen = uint64 (n * 4)
        let alpha = 2.75f
        let xs = Array.init n (fun i -> float32 (i + 1) * 0.5f)
        let ys = Array.init n (fun i -> float32 (n - i) * 0.25f)
        let uboBytes = floatsToBytes [| alpha; 0.0f; 0.0f; 0.0f |]
        let xBytes = floatsToBytes xs
        let yBytes = floatsToBytes ys

        // Build self-contained PVGT v1 binary trace
        let tb = PvgTraceBuilder()
        tb.DeviceReset()
        tb.CreateContext(1u, 0u)

        let mkBufSurf (sid: uint32) (ipa: uint64) (sz: uint64) : PvgIoSurfaceInfo =
            { SurfaceId = sid; Width = uint32 (sz / 4UL); Height = 1u; BytesPerRow = uint32 sz
              Format = Rgba8Unorm; BackingIpa = ipa; BackingBytes = sz }

        // IOSurfaces: 1=UBO, 2=X, 3=Y, 4=O_saxpy_mtlb, 5=O_branch_mtlb, 6=O_saxpy_rawbc, 7=O_saxpy_wrapped, 8=O_copy
        tb.CreateIoSurface(mkBufSurf 1u 0x80000000UL 256UL)
        tb.CreateIoSurface(mkBufSurf 2u 0x80010000UL byteLen)
        tb.CreateIoSurface(mkBufSurf 3u 0x80020000UL byteLen)
        tb.CreateIoSurface(mkBufSurf 4u 0x80030000UL byteLen)
        tb.CreateIoSurface(mkBufSurf 5u 0x80040000UL byteLen)
        tb.CreateIoSurface(mkBufSurf 6u 0x80050000UL byteLen)
        tb.CreateIoSurface(mkBufSurf 7u 0x80060000UL byteLen)
        tb.CreateIoSurface(mkBufSurf 8u 0x80070000UL byteLen)

        tb.UploadSurfaceBytes(1u, 0u, uboBytes)
        tb.UploadSurfaceBytes(2u, 0u, xBytes)
        tb.UploadSurfaceBytes(3u, 0u, yBytes)

        // Upload real Apple M1 .metallib (MTLB) + raw LLVM bitcode (BC\xC0\xDE) + Darwin wrapper (0x0B17C0DE)!
        tb.SubmitShaderLibrary(101u, saxpyMtlb)
        tb.SubmitShaderLibrary(102u, branchMtlb)
        tb.SubmitShaderLibrary(103u, saxpyRawBc)
        tb.SubmitShaderLibrary(104u, saxpyWrapped)

        // Create compute pipelines
        tb.CreateComputePipeline(201u, 101u, (64u, 1u, 1u))
        tb.CreateComputePipeline(202u, 102u, (64u, 1u, 1u))
        tb.CreateComputePipeline(203u, 103u, (64u, 1u, 1u))
        tb.CreateComputePipeline(204u, 104u, (64u, 1u, 1u))

        // Dispatch all 4 compute workloads into their IOSurfaces
        let saxpyBindings (outSid: uint32) =
            [| { Binding = 0u; SurfaceId = 1u; AccessKind = PVG_BIND_UNIFORM }
               { Binding = 1u; SurfaceId = 2u; AccessKind = PVG_BIND_STORAGE_RO }
               { Binding = 2u; SurfaceId = 3u; AccessKind = PVG_BIND_STORAGE_RO }
               { Binding = 3u; SurfaceId = outSid; AccessKind = PVG_BIND_STORAGE_RW } |]
        let branchBindings =
            [| { Binding = 0u; SurfaceId = 2u; AccessKind = PVG_BIND_STORAGE_RO }
               { Binding = 1u; SurfaceId = 3u; AccessKind = PVG_BIND_STORAGE_RO }
               { Binding = 2u; SurfaceId = 5u; AccessKind = PVG_BIND_STORAGE_RW } |]

        tb.SubmitCompute(1u, 201u, 1u, 1u, 1u, saxpyBindings 4u)
        tb.SubmitCompute(1u, 202u, 1u, 1u, 1u, branchBindings)
        tb.SubmitCompute(1u, 203u, 1u, 1u, 1u, saxpyBindings 6u)
        tb.SubmitCompute(1u, 204u, 1u, 1u, 1u, saxpyBindings 7u)

        // Copy compute output IOSurface 4 -> IOSurface 8
        tb.CopySurface(4u, 8u, 0u, 0u, uint32 byteLen)
        tb.SignalFence(0x00000001_00000042UL)

        let traceBytes = tb.ToBytes()

        match VulkanDevice.create () with
        | Error e -> Error ("Intel Vulkan init failed: " + e)
        | Ok vkDev ->
            use vkDev = vkDev
            let mutable signaledFence = 0UL
            use host = new PvgHost(DualTarget(Some vkDev, G13G), (64, 1, 1), fun fid -> signaledFence <- fid)
            match host.ReplayTrace traceBytes with
            | TraceErr e -> Error (sprintf "PVGT compute replay failed: %A" e)
            | TraceOk rep ->
                if rep.FrontendFailures <> 0 then
                    Error (sprintf "PVGT compute replay had %d failures: %A" rep.FrontendFailures host.LastError)
                elif signaledFence <> 0x00000001_00000042UL then
                    Error (sprintf "expected fence 0x100000042, got 0x%x" signaledFence)
                else
                    // Verify bit-exact IEEE-754 parity on ALL 64 lanes for SAXPY (MTLB, raw BC, wrapper) + copy + branch!
                    let outSaxpy = bytesToFloats (host.ReadSurfaceBytes 4u).Value
                    let outBranch = bytesToFloats (host.ReadSurfaceBytes 5u).Value
                    let outRawBc = bytesToFloats (host.ReadSurfaceBytes 6u).Value
                    let outWrap = bytesToFloats (host.ReadSurfaceBytes 7u).Value
                    let outCopy = bytesToFloats (host.ReadSurfaceBytes 8u).Value

                    let mutable saxpyBitDiffs = 0
                    let mutable rawBcBitDiffs = 0
                    let mutable wrapBitDiffs = 0
                    let mutable copyBitDiffs = 0
                    let mutable branchBitDiffs = 0
                    for i = 0 to n - 1 do
                        let expSaxpy = alpha * xs.[i] + ys.[i]
                        let expSaxpyBits = BitConverter.SingleToInt32Bits expSaxpy
                        if BitConverter.SingleToInt32Bits outSaxpy.[i] <> expSaxpyBits then saxpyBitDiffs <- saxpyBitDiffs + 1
                        if BitConverter.SingleToInt32Bits outRawBc.[i] <> expSaxpyBits then rawBcBitDiffs <- rawBcBitDiffs + 1
                        if BitConverter.SingleToInt32Bits outWrap.[i] <> expSaxpyBits then wrapBitDiffs <- wrapBitDiffs + 1
                        if BitConverter.SingleToInt32Bits outCopy.[i] <> expSaxpyBits then copyBitDiffs <- copyBitDiffs + 1

                        let x, y = xs.[i], ys.[i]
                        let expBranch = if x > y then x * 2.0f + y else y * 3.0f - x
                        if BitConverter.SingleToInt32Bits outBranch.[i] <> BitConverter.SingleToInt32Bits expBranch then
                            branchBitDiffs <- branchBitDiffs + 1

                    // Verify EVERY shader lowered to BOTH SpirV AND Apple M1 AgxIsa (G13G)
                    let compiled = host.GetAllCompiledKernels()
                    let mutable agxOkCount = 0
                    let mutable spvOkCount = 0
                    let mutable totalAgxBytes = 0
                    for ck in compiled do
                        match ck.SpirVWords with Some w when w.Length > 5 -> spvOkCount <- spvOkCount + 1 | _ -> ()
                        match ck.AgxShader with
                        | Some a when a.CodeBytes.Length > 0 ->
                            agxOkCount <- agxOkCount + 1
                            totalAgxBytes <- totalAgxBytes + a.CodeBytes.Length
                        | _ -> ()

                    printfn "    [Phase 4 PVGT Compute Replay -> Intel ARL Vulkan (%s) + Apple M1 AGX]" vkDev.DeviceName
                    printfn "      trace_bytes=%d events=%d shaders=%d dispatches=%d spirv=%d agx=%d (%dB M1 ISA)"
                        traceBytes.Length rep.TotalEvents rep.ShadersReplayed host.Stats.ComputeDispatches spvOkCount agxOkCount totalAgxBytes
                    printfn "      bit_diffs: saxpy_mtlb=%d/64 saxpy_rawbc=%d/64 saxpy_wrap=%d/64 copy=%d/64 branch_mtlb=%d/64"
                        saxpyBitDiffs rawBcBitDiffs wrapBitDiffs copyBitDiffs branchBitDiffs

                    if saxpyBitDiffs <> 0 || rawBcBitDiffs <> 0 || wrapBitDiffs <> 0 || copyBitDiffs <> 0 || branchBitDiffs <> 0 then
                        Error (sprintf "compute bit diffs: saxpy=%d rawbc=%d wrap=%d copy=%d branch=%d"
                            saxpyBitDiffs rawBcBitDiffs wrapBitDiffs copyBitDiffs branchBitDiffs)
                    elif agxOkCount <> 4 || spvOkCount <> 4 then
                        Error (sprintf "expected 4 SpirV + 4 AgxIsa compiled kernels, got spv=%d agx=%d" spvOkCount agxOkCount)
                    else Ok ()

// =============================================================================
// Test 3: LIVE Intel Arrow Lake Vulkan Graphics Triangle + PBR Math PVGT Replay
//         (01_triangle.metallib + 03_pbr_math.metallib)
//         -> AirReader -> SimtOpt -> SpirV (LIVE Vulkan) + AgxIsa (M1 G13G)!
//         Verifies BIT-EXACT pixel parity vs direct Intel Vulkan oracle!
// =============================================================================

let private renderTriangleDirectOracle (dev: IGpuDevice) (triMtlb: byte[]) (vertsBytes: byte[]) (w: uint32) (h: uint32) (fmt: TextureFormat) : byte[] =
    let ks = Gpu.AirReader.parseMetallib triMtlb |> unwrap "oracle parseMetallib"
    let vs = ks |> List.find (fun k -> k.Stage = Stage.Vertex)
    let fs = ks |> List.find (fun k -> k.Stage = Stage.Fragment)
    let vsm = dev.CreateShaderModule { Source = IrKernel vs; Label = "oracle_vs" } |> unwrap "oracle vs"
    let fsm = dev.CreateShaderModule { Source = IrKernel fs; Label = "oracle_fs" } |> unwrap "oracle fs"
    let vb = dev.CreateBuffer { Size = uint64 vertsBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "oracle_vb" }
    dev.WriteBuffer(vb, 0UL, vertsBytes)
    let tex = dev.CreateTexture {
        Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
        Dimension = TextureDimension.D2; Format = fmt
        Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "oracle_rt"
    }
    let view = dev.CreateTextureView(tex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
    let pipe =
        dev.CreateRenderPipeline {
            BindGroupLayouts = [||]
            VertexShader = vsm; VertexEntryPoint = "main"
            VertexBuffers = [|
                { ArrayStride = 20UL; StepMode = VertexStepMode.Vertex
                  Attributes = [|
                      { Format = VertexFormat.Float32x2; Offset = 0UL; ShaderLocation = 0u }
                      { Format = VertexFormat.Float32x3; Offset = 8UL; ShaderLocation = 1u }
                  |] }
            |]
            FragmentShader = Some fsm; FragmentEntryPoint = "main"
            Targets = [| { Format = fmt; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
            DepthStencil = Option.None; Label = "oracle_pipe"
        } |> unwrap "oracle pipe"
    let stride = w * 4u
    let rb = dev.CreateBuffer { Size = uint64 (stride * h); Usage = BufferUsage.CopyDst ||| BufferUsage.CopySrc; Label = "oracle_rb" }
    let enc = dev.CreateCommandEncoder()
    let pass = enc.BeginRenderPass {
        ColorAttachments = [|
            { View = view; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
              ClearValue = { R = 0.05f; G = 0.1f; B = 0.2f; A = 1.0f } }
        |]
        DepthStencilAttachment = Option.None; Label = "oracle_tri"
    }
    pass.SetPipeline pipe
    pass.SetVertexBuffer(0u, vb, 0UL)
    pass.SetViewport(0.0f, 0.0f, float32 w, float32 h, 0.0f, 1.0f)
    pass.SetScissorRect(0u, 0u, w, h)
    pass.Draw(3u, 1u, 0u, 0u)
    pass.End()
    enc.CopyTextureToBuffer(tex, 0u, 0u, w, h, rb, 0UL, stride)
    let f = dev.Submit [| enc.Finish() |]
    if not (dev.WaitFence(f, 5_000_000_000UL)) then failwith "oracle Vulkan timeout"
    let out = Array.zeroCreate<byte> (int (stride * h))
    dev.ReadBuffer(rb, 0UL, out)
    out

let private testPvgLiveIntelVulkanGraphicsTriangleAndPbr () : Result<unit, string> =
    let triMtlb = loadAirFixture "01_triangle.metallib"
    let pbrMtlb = loadAirFixture "03_pbr_math.metallib"
    let w, h = 64u, 64u
    let stride = w * 4u
    let imgBytes = uint64 (stride * h)

    // Interleaved vertex data matching 01_triangle.metallib `tri_vs`:
    //   location 0: float2 pos
    //   location 1: float3 col
    let verts = [|
         0.0f; -0.75f;   1.0f; 0.0f; 0.0f;
        -0.75f; 0.75f;   0.0f; 1.0f; 0.0f;
         0.75f; 0.75f;   0.0f; 0.0f; 1.0f
    |]
    let vertsBytes = floatsToBytes verts

    // Build self-contained PVGT v1 binary trace embedding 01_triangle.metallib + 03_pbr_math.metallib
    let tb = PvgTraceBuilder()
    tb.DeviceReset()
    tb.CreateContext(1u, 0u)
    // Surface 10: vertex buffer; Surface 11: RGBA8Unorm RT; Surface 12: BGRA8Unorm RT; Surface 13: copy dst
    tb.CreateIoSurface
        { SurfaceId = 10u; Width = 15u; Height = 1u; BytesPerRow = uint32 vertsBytes.Length
          Format = Rgba8Unorm; BackingIpa = 0x81000000UL; BackingBytes = uint64 vertsBytes.Length }
    tb.CreateIoSurface
        { SurfaceId = 11u; Width = w; Height = h; BytesPerRow = stride
          Format = Rgba8Unorm; BackingIpa = 0x81100000UL; BackingBytes = imgBytes }
    tb.CreateIoSurface
        { SurfaceId = 12u; Width = w; Height = h; BytesPerRow = stride
          Format = Bgra8Unorm; BackingIpa = 0x81200000UL; BackingBytes = imgBytes }
    tb.CreateIoSurface
        { SurfaceId = 13u; Width = w; Height = h; BytesPerRow = stride
          Format = Rgba8Unorm; BackingIpa = 0x81300000UL; BackingBytes = imgBytes }

    tb.UploadSurfaceBytes(10u, 0u, vertsBytes)
    tb.SubmitShaderLibrary(301u, triMtlb)
    tb.SubmitShaderLibrary(302u, pbrMtlb)
    tb.CreateGraphicsPipeline(401u, 301u, 301u)

    // Render into RGBA8Unorm IOSurface 11 AND BGRA8Unorm IOSurface 12
    tb.SubmitRenderPass(1u, 11u, 401u, 3u, 1u, 10u, 0.05f, 0.1f, 0.2f, 1.0f)
    tb.SubmitRenderPass(1u, 12u, 401u, 3u, 1u, 10u, 0.05f, 0.1f, 0.2f, 1.0f)
    tb.CopySurface(11u, 13u, 0u, 0u, uint32 imgBytes)
    tb.Present(11u, 0u, 1001UL)
    tb.SignalFence(2002UL)

    let traceBytes = tb.ToBytes()

    match VulkanDevice.create () with
    | Error e -> Error ("Intel Vulkan init failed: " + e)
    | Ok vkDev ->
        use vkDev = vkDev
        let oracleRgba = renderTriangleDirectOracle vkDev triMtlb vertsBytes w h TextureFormat.RGBA8Unorm
        let oracleBgra = renderTriangleDirectOracle vkDev triMtlb vertsBytes w h TextureFormat.BGRA8Unorm

        use host = new PvgHost(DualTarget(Some vkDev, G13G))
        match host.ReplayTrace traceBytes with
        | TraceErr e -> Error (sprintf "PVGT graphics replay failed: %A" e)
        | TraceOk rep ->
            if rep.FrontendFailures <> 0 then
                Error (sprintf "PVGT graphics replay failures=%d lastErr=%A" rep.FrontendFailures host.LastError)
            else
                let gotRgba = (host.ReadSurfaceBytes 11u).Value
                let gotBgra = (host.ReadSurfaceBytes 12u).Value
                let gotCopy = (host.ReadSurfaceBytes 13u).Value

                let mutable rgbaDiffs = 0
                let mutable bgraDiffs = 0
                let mutable copyDiffs = 0
                for i = 0 to int imgBytes - 1 do
                    if gotRgba.[i] <> oracleRgba.[i] then rgbaDiffs <- rgbaDiffs + 1
                    if gotBgra.[i] <> oracleBgra.[i] then bgraDiffs <- bgraDiffs + 1
                    if gotCopy.[i] <> oracleRgba.[i] then copyDiffs <- copyDiffs + 1

                let mutable triPixels = 0
                for p = 0 to int (w * h) - 1 do
                    let r = gotRgba.[p * 4]
                    let g = gotRgba.[p * 4 + 1]
                    let b = gotRgba.[p * 4 + 2]
                    if r > 35uy || g > 45uy || b > 70uy then triPixels <- triPixels + 1

                // Verify all 3 graphics shaders (tri_vs, tri_fs, pbr_fs) compiled to BOTH SpirV AND Apple M1 AgxIsa!
                let compiled = host.GetAllCompiledKernels()
                let mutable spvCount = 0
                let mutable agxCount = 0
                let mutable pbrAgxBytes = 0
                for ck in compiled do
                    match ck.SpirVWords with Some sw when sw.Length > 5 -> spvCount <- spvCount + 1 | _ -> ()
                    match ck.AgxShader with
                    | Some a when a.CodeBytes.Length > 0 ->
                        agxCount <- agxCount + 1
                        if ck.Name = "pbr_fs" then pbrAgxBytes <- a.CodeBytes.Length
                    | _ -> ()

                printfn "    [Phase 4 PVGT Graphics Replay -> Intel ARL Vulkan (%s) + Apple M1 AGX]" vkDev.DeviceName
                printfn "      trace_bytes=%d events=%d render_passes=%d tri_pixels=%d/4096 pbr_fs_agx=%dB"
                    traceBytes.Length rep.TotalEvents host.Stats.RenderPassesExecuted triPixels pbrAgxBytes
                printfn "      pixel_diffs: rgba8=%d/%d bgra8=%d/%d copy=%d/%d | spirv=%d agx=%d"
                    rgbaDiffs imgBytes bgraDiffs imgBytes copyDiffs imgBytes spvCount agxCount

                if rgbaDiffs <> 0 || bgraDiffs <> 0 || copyDiffs <> 0 then
                    Error (sprintf "graphics pixel diffs: rgba=%d bgra=%d copy=%d" rgbaDiffs bgraDiffs copyDiffs)
                elif triPixels < 500 then
                    Error (sprintf "expected >= 500 rendered triangle pixels, got %d" triPixels)
                elif spvCount <> 3 || agxCount <> 3 || pbrAgxBytes = 0 then
                    Error (sprintf "expected 3 SpirV + 3 AgxIsa kernels (tri_vs, tri_fs, pbr_fs), got spv=%d agx=%d pbr=%dB" spvCount agxCount pbrAgxBytes)
                elif host.Stats.PresentsCompleted <> 1 || host.Stats.LastCompletedFence <> 2002UL then
                    Error "present/fence count mismatch"
                else Ok ()

// =============================================================================
// Test 4: Live PvgFrontend Callback Parity vs Offline PVGT Replay +
//         Apple Silicon M1 (G13G) & M2 (G14G) AgxIsa Full Corpus Verification
// =============================================================================

let private testLiveCallbacksParityAndAgxM1M2 () : Result<unit, string> =
    let saxpyMtlb = loadAirFixture "04_saxpy.metallib"
    let branchMtlb = loadAirFixture "07_vadd_branch.metallib"
    let triMtlb = loadAirFixture "01_triangle.metallib"
    let pbrMtlb = loadAirFixture "03_pbr_math.metallib"

    // 4a. Verify pure AgxTarget on BOTH M1 (G13G) and M2 (G14G) compiles all 4 real Apple .metallibs (5 kernels)
    let verifyAgxGen (gen: AgxGen) =
        use agxHost = new PvgHost(AgxTarget gen)
        let fe = agxHost.AsFrontend()
        fe.OnDeviceReset ()
        let ok1 = fe.OnShaderBlob 1u AppleAirMetallib triMtlb
        let ok2 = fe.OnShaderBlob 2u AppleAirMetallib saxpyMtlb
        let ok3 = fe.OnShaderBlob 3u AppleAirMetallib branchMtlb
        let ok4 = fe.OnShaderBlob 4u AppleAirMetallib pbrMtlb
        if not (ok1 && ok2 && ok3 && ok4) then
            Error (sprintf "AgxTarget %A failed to compile metallib: %A" gen agxHost.LastError)
        else
            let ks = agxHost.GetAllCompiledKernels()
            if ks.Length <> 5 || agxHost.Stats.AgxShadersCompiled <> 5 then
                Error (sprintf "AgxTarget %A expected 5 compiled AGX shaders, got %d" gen agxHost.Stats.AgxShadersCompiled)
            else Ok ()

    match verifyAgxGen G13G, verifyAgxGen G14G with
    | Error e, _ | _, Error e -> Error e
    | Ok (), Ok () ->
        // 4b. Drive PvgHost.AsFrontend() live callbacks directly (simulating live os/pvg_mmio.fs doorbell!)
        //     and verify bit-exact parity with offline PVGT v1 trace replay on Intel Arrow Lake Vulkan!
        match VulkanDevice.create () with
        | Error e -> Error ("Intel Vulkan init failed: " + e)
        | Ok vkDev ->
            use vkDev = vkDev
            let n = 64
            let byteLen = uint64 (n * 4)
            let xBytes = floatsToBytes (Array.init n (fun i -> float32 (i * 2 - 40) * 0.25f))
            let yBytes = floatsToBytes (Array.init n (fun i -> float32 (20 - i) * 0.5f))
            let bindings =
                [| { Binding = 0u; SurfaceId = 1u; AccessKind = PVG_BIND_STORAGE_RO }
                   { Binding = 1u; SurfaceId = 2u; AccessKind = PVG_BIND_STORAGE_RO }
                   { Binding = 2u; SurfaceId = 3u; AccessKind = PVG_BIND_STORAGE_RW } |]

            // Run via LIVE callbacks
            use liveHost = new PvgHost(SpirVTarget (Some vkDev))
            let fe = liveHost.AsFrontend()
            fe.OnDeviceReset ()
            let mkSurf sid ipa : PvgIoSurfaceInfo =
                { SurfaceId = sid; Width = uint32 n; Height = 1u; BytesPerRow = uint32 byteLen
                  Format = Rgba8Unorm; BackingIpa = ipa; BackingBytes = byteLen }
            if not (fe.OnCreateIoSurface (mkSurf 1u 0x70000000UL))
               || not (fe.OnCreateIoSurface (mkSurf 2u 0x70010000UL))
               || not (fe.OnCreateIoSurface (mkSurf 3u 0x70020000UL)) then
                Error "live callback OnCreateIoSurface failed"
            elif not (liveHost.WriteSurfaceBytes(1u, 0, xBytes)) || not (liveHost.WriteSurfaceBytes(2u, 0, yBytes)) then
                Error "live callback WriteSurfaceBytes failed"
            elif not (fe.OnShaderBlob 10u AppleAirMetallib branchMtlb) then
                Error (sprintf "live callback OnShaderBlob failed: %A" liveHost.LastError)
            else
                let pipePay = encodeCreatePipelinePayload 10u 0u PVG_PIPE_COMPUTE (Some (64u, 1u, 1u))
                let compPay = encodeSubmitComputePayload 1u 1u 1u bindings
                let st1 = fe.OnCommand 1u (CmdCreateContext (1u, 0u)) [||]
                let st2 = fe.OnCommand 2u (CmdCreatePipeline (20u, 10u, 0u)) pipePay
                let st3 = fe.OnCommand 3u (CmdSubmitCompute (1u, 20u, 1u, 1u, 1u)) compPay
                fe.OnFenceCompleted 99UL
                if st1 <> COMP_OK || st2 <> COMP_OK || st3 <> COMP_OK then
                    Error (sprintf "live callback command failed: st=(%u,%u,%u) err=%A" st1 st2 st3 liveHost.LastError)
                else
                    // Run identical sequence via offline PVGT binary trace
                    let tb = PvgTraceBuilder()
                    tb.DeviceReset()
                    tb.CreateIoSurface(mkSurf 1u 0x70000000UL)
                    tb.CreateIoSurface(mkSurf 2u 0x70010000UL)
                    tb.CreateIoSurface(mkSurf 3u 0x70020000UL)
                    tb.UploadSurfaceBytes(1u, 0u, xBytes)
                    tb.UploadSurfaceBytes(2u, 0u, yBytes)
                    tb.SubmitShaderLibrary(10u, branchMtlb)
                    tb.CreateContext(1u, 0u)
                    tb.CreateComputePipeline(20u, 10u, (64u, 1u, 1u))
                    tb.SubmitCompute(1u, 20u, 1u, 1u, 1u, bindings)
                    tb.SignalFence(99UL)
                    use replayHost = new PvgHost(SpirVTarget (Some vkDev))
                    match replayHost.ReplayTrace (tb.ToBytes()) with
                    | TraceErr e -> Error (sprintf "replay parity failed: %A" e)
                    | TraceOk rep when rep.FrontendFailures <> 0 -> Error "replay parity had failures"
                    | TraceOk _ ->
                        let liveOut = (liveHost.ReadSurfaceBytes 3u).Value
                        let replayOut = (replayHost.ReadSurfaceBytes 3u).Value
                        if liveOut <> replayOut then Error "live callback vs PVGT replay output mismatch"
                        else Ok ()

let tests : (string * (unit -> Result<unit, string>)) list = [
    "pvg_phase4_trace_codec_byte_exact_and_lifecycle", testPvgTraceCodecAndLifecycle
    "pvg_phase4_live_intel_vulkan_compute_saxpy_branch_bitexact", testPvgLiveIntelVulkanComputeBitExact
    "pvg_phase4_live_intel_vulkan_graphics_triangle_pbr_bitexact", testPvgLiveIntelVulkanGraphicsTriangleAndPbr
    "pvg_phase4_live_callbacks_parity_and_agx_m1_m2", testLiveCallbacksParityAndAgxM1M2
]
