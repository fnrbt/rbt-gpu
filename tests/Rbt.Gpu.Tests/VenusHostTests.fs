module Gpu.VenusHostTests

// Live Intel Arrow Lake Vulkan verification of `Rbt.Gpu.Frontends.VenusHost`:
//   1. Compute SAXPY over raw Venus ring commands (`vkCreateShaderModule` SPIR-V
//      -> `Gpu.Ir` -> Intel ARL Vulkan) with `RESOURCE_BLOB` import & export (bit-exact).
//   2. 3D indexed graphics pipeline over raw Venus ring commands with
//      `vkCreateGraphicsPipelines`, `vkCmdDrawIndexed`, `vkCmdCopyImageToBuffer`
//      into exported `RESOURCE_BLOB`, and `vkQueueSubmit` fence completion (bit-exact
//      against direct Intel ARL Vulkan).
//   3. Fail-closed wire/handle/SPIR-V/blob validation.

open System
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.VenusProtocol
open Rbt.Gpu.Device
open Rbt.Gpu.Frontends.VenusHost
open Rbt.Gpu.Vulkan

let private unwrap label = function
    | Ok v -> v
    | Error e -> failwithf "%s: %s" label e

let private buildComputeSaxpy () : Kernel =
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
        Name = "venus_host_saxpy"; Stage = Stage.Compute(64, 1, 1)
        Inputs = []; Outputs = []; Uniforms = []
        Buffers = [
            { Binding = 0; ElementTy = Scalar F32; Name = "x" }
            { Binding = 1; ElementTy = Scalar F32; Name = "y" }
            { Binding = 2; ElementTy = Scalar F32; Name = "out" }
        ]
        Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }

let private buildGraphicsShaders () : Kernel * Kernel =
    let vb = Builder()
    let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 4), 0))
    let col = vb.Fresh() in vb.Emit(Instr.LoadInput(col, Vec(F32, 4), 1))
    let tint = vb.Fresh() in vb.Emit(Instr.LoadUniform(tint, Vec(F32, 4), 0, 0))
    let outCol = vb.Fresh() in vb.Emit(Instr.Bin(outCol, Vec(F32, 4), BinOp.Mul, col, tint))
    vb.Emit(Instr.StoreBuiltin(Builtin.Position, pos))
    vb.Emit(Instr.StoreOutput(0, outCol))
    vb.Emit(Instr.Return)
    let vs = {
        Name = "venus_host_vs"; Stage = Stage.Vertex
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
        Name = "venus_host_fs"; Stage = Stage.Fragment
        Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outCol" } ]
        Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
    }
    vs, fs

/// 1. Live Intel Arrow Lake Vulkan: Compute SAXPY encoded into VenusShmRing with
///    RESOURCE_BLOB import (x, y) & export (out) + explicit fence completion.
let private testVenusHostLiveIntelComputeBlob () : Result<unit, string> =
    match VulkanDevice.create () with
    | Error e -> Error ("Intel ARL Vulkan init failed: " + e)
    | Ok vkDev ->
        use vkDev = vkDev
        use host = new VenusHostContext(vkDev)
        let ring = VenusShmRing(65536)
        let enc = VenusEncoder(ring)

        let n = 64
        let byteLen = n * 4
        let xBytes = Array.zeroCreate<byte> byteLen
        let yBytes = Array.zeroCreate<byte> byteLen
        let outBytes = Array.zeroCreate<byte> byteLen
        for i = 0 to n - 1 do
            writeF32LE xBytes (i * 4) (float32 (i + 1))
            writeF32LE yBytes (i * 4) (float32 (i * 2 - 7))

        // Import three host RESOURCE_BLOBs (x=res 101, y=res 102, out=res 103)
        host.ImportBlobBytes(1001UL, 101u, xBytes) |> ignore
        host.ImportBlobBytes(1002UL, 102u, yBytes) |> ignore
        host.ImportBlobBytes(1003UL, 103u, outBytes) |> ignore

        let mutable fenceNotified = 0UL
        host.OnFenceSignaled(fun fid -> fenceNotified <- fid)

        let csSpv = Gpu.SpirV.emit (buildComputeSaxpy ()) |> unwrap "emit compute SPIR-V"

        // Encode raw Venus ring stream
        enc.CreateInstance(1UL, 1u <<< 22)
        enc.CreateDevice(2UL, 3UL, 0u)
        enc.GetDeviceQueue(3UL, 0u, 0u, 4UL)
        enc.CreateCommandPool(3UL, 5UL, 0u)
        enc.CreateDescriptorPool(3UL, 6UL, 64u)

        // Buffers + RESOURCE_BLOB memory bindings
        let usageIn = 0x20u ||| 0x3u  // STORAGE | TRANSFER
        let usageOut = 0x20u ||| 0x3u
        enc.CreateBuffer(3UL, 10UL, uint64 byteLen, usageIn)
        enc.AllocateMemoryBlob(3UL, 20UL, uint64 byteLen, 0u, 1001UL, 101u)
        enc.BindBufferMemory(3UL, 10UL, 20UL, 0UL)

        enc.CreateBuffer(3UL, 11UL, uint64 byteLen, usageIn)
        enc.AllocateMemoryBlob(3UL, 21UL, uint64 byteLen, 0u, 1002UL, 102u)
        enc.BindBufferMemory(3UL, 11UL, 21UL, 0UL)

        enc.CreateBuffer(3UL, 12UL, uint64 byteLen, usageOut)
        enc.AllocateMemoryBlob(3UL, 22UL, uint64 byteLen, 0u, 1003UL, 103u)
        enc.BindBufferMemory(3UL, 12UL, 22UL, 0UL)

        // Direct SPIR-V shader module -> compute pipeline
        enc.CreateShaderModule(3UL, 30UL, 32u, csSpv)
        enc.CreateDescriptorSetLayout(3UL, 31UL, [|
            { Binding = 0u; DescriptorType = 7u; StageFlags = 32u }
            { Binding = 1u; DescriptorType = 7u; StageFlags = 32u }
            { Binding = 2u; DescriptorType = 7u; StageFlags = 32u }
        |])
        enc.CreatePipelineLayout(3UL, 32UL, [| 31UL |])
        enc.AllocateDescriptorSet(3UL, 6UL, 31UL, 33UL)
        enc.UpdateDescriptorSets(3UL, [|
            { DstSet = 33UL; Binding = 0u; DescriptorType = 7u; ResourceId = 10UL; SamplerId = 0UL; Offset = 0UL; Range = uint64 byteLen }
            { DstSet = 33UL; Binding = 1u; DescriptorType = 7u; ResourceId = 11UL; SamplerId = 0UL; Offset = 0UL; Range = uint64 byteLen }
            { DstSet = 33UL; Binding = 2u; DescriptorType = 7u; ResourceId = 12UL; SamplerId = 0UL; Offset = 0UL; Range = uint64 byteLen }
        |])
        enc.CreateComputePipeline(3UL, 34UL, 32UL, 30UL)

        // Command buffer + fence + submit
        enc.AllocateCommandBuffer(3UL, 5UL, 40UL)
        enc.BeginCommandBuffer(40UL, 1u)
        enc.CmdBindPipeline(40UL, 1u, 34UL)
        enc.CmdBindDescriptorSet(40UL, 1u, 32UL, 0u, 33UL)
        enc.CmdDispatch(40UL, 1u, 1u, 1u)
        enc.EndCommandBuffer(40UL)
        enc.CreateFence(3UL, 50UL, 0u)
        enc.QueueSubmit(4UL, [| 40UL |], 50UL)
        enc.WaitForFences(3UL, [| 50UL |], true, 5_000_000_000UL)

        match host.DrainRing ring with
        | Error e -> Error ("VenusHost compute drain failed: " + e)
        | Ok report ->
            if report.SubmitsExecuted <> 1 then Error (sprintf "expected 1 submit, got %d" report.SubmitsExecuted)
            elif not (host.IsFenceSignaled 50UL) || fenceNotified <> 50UL then Error "fence 50 was not signaled"
            else
                match host.ExportMemoryBlob 22UL with
                | Error e -> Error ("ExportMemoryBlob failed: " + e)
                | Ok exportedBlob ->
                    let readBack = Array.zeroCreate<byte> byteLen
                    if not (exportedBlob.Read 0UL readBack 0 byteLen) then
                        Error "exported blob read failed"
                    else
                        let mutable diffs = 0
                        for i = 0 to n - 1 do
                            let got = readF32LE readBack (i * 4)
                            let exp = 2.5f * float32 (i + 1) + float32 (i * 2 - 7)
                            if got <> exp then diffs <- diffs + 1
                        printfn "    [VenusHost -> Intel ARL Vulkan (%s) Compute+RESOURCE_BLOB]: pkts=%d spv=%d diffs=%d/%d fence=%d"
                            vkDev.DeviceName report.PacketsProcessed host.Stats.SpirVModulesDecoded diffs n fenceNotified
                        if diffs <> 0 then Error (sprintf "compute RESOURCE_BLOB had %d/%d lane diffs" diffs n)
                        elif host.Stats.SpirVModulesDecoded <> 1 then Error "expected 1 SPIR-V module decoded"
                        else Ok ()

/// 2. Live Intel Arrow Lake Vulkan: 3D indexed graphics pipeline executed via VenusHost
///    with RESOURCE_BLOB import (VB/IB/UBO) & export (readback pixels), bit-exact vs direct Vulkan!
let private testVenusHostLiveIntelGraphicsBlob () : Result<unit, string> =
    let vs, fs = buildGraphicsShaders ()
    let verts = [|
         0.0f; -0.8f; 0.0f; 1.0f;   1.0f; 0.25f; 0.0f; 1.0f;
        -0.8f;  0.8f; 0.0f; 1.0f;   0.0f; 1.0f;  0.25f; 1.0f;
         0.8f;  0.8f; 0.0f; 1.0f;   0.25f; 0.0f; 1.0f; 1.0f
    |]
    let vBytes = Array.zeroCreate<byte> (verts.Length * 4)
    Buffer.BlockCopy(verts, 0, vBytes, 0, vBytes.Length)
    let iBytes = [| 0uy; 0uy; 1uy; 0uy; 2uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy |]
    let uboBytes = Array.zeroCreate<byte> 16
    writeF32LE uboBytes 0 0.75f
    writeF32LE uboBytes 4 0.85f
    writeF32LE uboBytes 8 0.95f
    writeF32LE uboBytes 12 1.0f

    let renderDirect (dev: IGpuDevice) : byte[] =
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
        let bgl = dev.CreateBindGroupLayout {
            Label = "bgl"
            Entries = [| { Binding = 0u; Visibility = ShaderStage.Vertex; Type = BindingType.UniformBuffer } |]
        }
        let bg = dev.CreateBindGroup {
            Label = "bg"; Layout = bgl
            Entries = [| { Binding = 0u; Resource = BufferBinding(ub, 0UL, 16UL) } |]
        }
        let pipe =
            dev.CreateRenderPipeline {
                Label = "gp"; BindGroupLayouts = [| bgl |]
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
        let enc = dev.CreateCommandEncoder()
        let rp = enc.BeginRenderPass {
            ColorAttachments = [|
                { View = view; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                  ClearValue = { R = 0.1f; G = 0.15f; B = 0.25f; A = 1.0f } }
            |]
            DepthStencilAttachment = Option.None; Label = "rp"
        }
        rp.SetPipeline pipe
        rp.SetBindGroup(0u, bg)
        rp.SetVertexBuffer(0u, vb, 0UL)
        rp.SetIndexBuffer(ib, IndexFormat.Uint16, 0UL)
        rp.SetViewport(0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f)
        rp.SetScissorRect(0u, 0u, 16u, 16u)
        rp.DrawIndexed(3u, 1u, 0u, 0, 0u)
        rp.End()
        enc.CopyTextureToBuffer(tex, 0u, 0u, 16u, 16u, rb, 0UL, 16u * 4u)
        let f = dev.Submit [| enc.Finish() |]
        dev.WaitFence(f, 5_000_000_000UL) |> ignore
        let px = Array.zeroCreate<byte> (16 * 16 * 4)
        dev.ReadBuffer(rb, 0UL, px)
        px

    match VulkanDevice.create (), VulkanDevice.create () with
    | Error e, _ | _, Error e -> Error ("Intel ARL Vulkan init failed: " + e)
    | Ok vkDirect, Ok vkHost ->
        use vkDirect = vkDirect
        use vkHost = vkHost
        let expectedPx = renderDirect vkDirect

        use host = new VenusHostContext(vkHost)
        let ring = VenusShmRing(65536)
        let enc = VenusEncoder(ring)

        let rbBytes = Array.zeroCreate<byte> (16 * 16 * 4)
        host.ImportBlobBytes(2001UL, 201u, vBytes) |> ignore
        host.ImportBlobBytes(2002UL, 202u, iBytes) |> ignore
        host.ImportBlobBytes(2003UL, 203u, uboBytes) |> ignore
        host.ImportBlobBytes(2004UL, 204u, rbBytes) |> ignore

        let vsSpv = Gpu.SpirV.emit vs |> unwrap "vs spv"
        let fsSpv = Gpu.SpirV.emit fs |> unwrap "fs spv"

        enc.CreateInstance(1UL, 1u <<< 22)
        enc.CreateDevice(2UL, 3UL, 0u)
        enc.GetDeviceQueue(3UL, 0u, 0u, 4UL)
        enc.CreateCommandPool(3UL, 5UL, 0u)
        enc.CreateDescriptorPool(3UL, 6UL, 64u)

        // Buffers + RESOURCE_BLOB bindings
        enc.CreateBuffer(3UL, 10UL, uint64 vBytes.Length, 0x80u ||| 0x3u) // VERTEX
        enc.AllocateMemoryBlob(3UL, 20UL, uint64 vBytes.Length, 0u, 2001UL, 201u)
        enc.BindBufferMemory(3UL, 10UL, 20UL, 0UL)

        enc.CreateBuffer(3UL, 11UL, uint64 iBytes.Length, 0x40u ||| 0x3u) // INDEX
        enc.AllocateMemoryBlob(3UL, 21UL, uint64 iBytes.Length, 0u, 2002UL, 202u)
        enc.BindBufferMemory(3UL, 11UL, 21UL, 0UL)

        enc.CreateBuffer(3UL, 12UL, 16UL, 0x10u ||| 0x3u) // UNIFORM
        enc.AllocateMemoryBlob(3UL, 22UL, 16UL, 0u, 2003UL, 203u)
        enc.BindBufferMemory(3UL, 12UL, 22UL, 0UL)

        enc.CreateBuffer(3UL, 13UL, uint64 rbBytes.Length, 0x3u) // TRANSFER readback
        enc.AllocateMemoryBlob(3UL, 23UL, uint64 rbBytes.Length, 0u, 2004UL, 204u)
        enc.BindBufferMemory(3UL, 13UL, 23UL, 0UL)

        // Render target image + view
        enc.CreateImage(3UL, 14UL, 1u, 37u, 16u, 16u, 1u, 1u, 1u, 0x13u, 0u)
        enc.AllocateMemory(3UL, 24UL, uint64 (16 * 16 * 4), 1u)
        enc.BindImageMemory(3UL, 14UL, 24UL, 0UL)
        enc.CreateImageView(3UL, 15UL, 14UL, 1u, 37u, 0u, 1u, 0u, 1u)

        // Direct SPIR-V VS + FS -> graphics pipeline
        enc.CreateShaderModule(3UL, 30UL, 1u, vsSpv)
        enc.CreateShaderModule(3UL, 31UL, 16u, fsSpv)
        enc.CreateDescriptorSetLayout(3UL, 32UL, [| { Binding = 0u; DescriptorType = 6u; StageFlags = 1u } |])
        enc.CreatePipelineLayout(3UL, 33UL, [| 32UL |])
        enc.AllocateDescriptorSet(3UL, 6UL, 32UL, 34UL)
        enc.UpdateDescriptorSets(3UL, [|
            { DstSet = 34UL; Binding = 0u; DescriptorType = 6u; ResourceId = 12UL; SamplerId = 0UL; Offset = 0UL; Range = 16UL }
        |])
        enc.CreateGraphicsPipeline(
            3UL, 35UL, 33UL, 30UL, 31UL,
            3u, 0u, 0u, 0u, 0u, 7u, 0u,
            [| { Binding = 0u; Stride = 32u; InputRate = 0u } |],
            [| { Location = 0u; Binding = 0u; Format = 109u; Offset = 0u }
               { Location = 1u; Binding = 0u; Format = 109u; Offset = 16u } |],
            [| 37u |], [| 0xFu |])

        // Command buffer: render pass + drawIndexed + copyImageToBuffer + submit w/ fence
        enc.AllocateCommandBuffer(3UL, 5UL, 40UL)
        enc.BeginCommandBuffer(40UL, 1u)
        enc.CmdBeginRenderPass(
            40UL, 16u, 16u,
            [| 15UL |], [| 1u |], [| 0u |], [| { R = 0.1f; G = 0.15f; B = 0.25f; A = 1.0f } |],
            0UL, 0u, 1u, 1.0f, 0u)
        enc.CmdBindPipeline(40UL, 0u, 35UL)
        enc.CmdBindDescriptorSet(40UL, 0u, 33UL, 0u, 34UL)
        enc.CmdBindVertexBuffer(40UL, 0u, 10UL, 0UL)
        enc.CmdBindIndexBuffer(40UL, 11UL, 0UL, 0u)
        enc.CmdSetViewport(40UL, 0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f)
        enc.CmdSetScissor(40UL, 0u, 0u, 16u, 16u)
        enc.CmdDrawIndexed(40UL, 3u, 1u, 0u, 0, 0u)
        enc.CmdEndRenderPass(40UL)
        enc.CmdCopyImageToBuffer(40UL, 14UL, 0u, 0u, 16u, 16u, 13UL, 0UL, 16u * 4u)
        enc.EndCommandBuffer(40UL)
        enc.CreateFence(3UL, 60UL, 0u)
        enc.QueueSubmit(4UL, [| 40UL |], 60UL)

        match host.DrainRing ring with
        | Error e -> Error ("VenusHost 3D graphics drain failed: " + e)
        | Ok report ->
            if not (host.IsFenceSignaled 60UL) then Error "graphics fence 60 not signaled"
            else
                // Coherent writeback into exported RESOURCE_BLOB `rbBytes`!
                let mutable diffs = 0
                let mutable nonBg = 0
                for i = 0 to expectedPx.Length - 1 do
                    if expectedPx.[i] <> rbBytes.[i] then diffs <- diffs + 1
                for i = 0 to 16 * 16 - 1 do
                    if rbBytes.[i * 4] > 40uy || rbBytes.[i * 4 + 1] > 60uy || rbBytes.[i * 4 + 2] > 90uy then
                        nonBg <- nonBg + 1
                printfn "    [VenusHost -> Intel ARL Vulkan (%s) 3D Graphics+RESOURCE_BLOB]: pkts=%d spv=%d draws=%d diffs=%d/%d tri_px=%d/256"
                    vkHost.DeviceName report.PacketsProcessed host.Stats.SpirVModulesDecoded host.Stats.DrawsExecuted diffs expectedPx.Length nonBg
                if diffs <> 0 then Error (sprintf "3D graphics pixel mismatch: %d/%d bytes differ" diffs expectedPx.Length)
                elif nonBg < 20 then Error (sprintf "expected >= 20 triangle pixels, got %d" nonBg)
                elif host.Stats.SpirVModulesDecoded <> 2 then Error "expected 2 SPIR-V modules (VS+FS)"
                else Ok ()

/// 3. Fail-closed validation: corrupt SPIR-V magic, unknown RESOURCE_BLOB, draw outside render pass.
let private testVenusHostFailClosed () : Result<unit, string> =
    match Rbt.Gpu.Software.SoftwareDevice.create () with
    | Error e -> Error ("SoftwareDevice init failed: " + e)
    | Ok sw ->
        use host = new VenusHostContext(sw)
        // A. Unknown RESOURCE_BLOB id rejected
        let r1 = VenusShmRing(4096)
        let e1 = VenusEncoder(r1)
        e1.AllocateMemoryBlob(3UL, 20UL, 256UL, 0u, 9999UL, 999u)
        match host.DrainRing r1 with
        | Ok _ -> Error "expected unknown RESOURCE_BLOB import to fail"
        | Error _ ->
            // B. Corrupt SPIR-V magic rejected
            let spv = Gpu.SpirV.emit (buildComputeSaxpy ()) |> unwrap "spv"
            let r2 = VenusShmRing(4096)
            let e2 = VenusEncoder(r2)
            e2.CreateShaderModule(3UL, 30UL, 32u, spv)
            let wire = r2.DrainPending()
            writeU32LE wire 36 0xBAD0C0DEu
            match host.ExecuteStream wire with
            | Ok _ -> Error "expected corrupt SPIR-V magic to fail"
            | Error _ ->
                // C. Draw outside render pass rejected
                let r3 = VenusShmRing(4096)
                let e3 = VenusEncoder(r3)
                e3.BeginCommandBuffer(99UL, 1u)
                e3.CmdDraw(99UL, 3u, 1u, 0u, 0u)
                match host.DrainRing r3 with
                | Ok _ -> Error "expected CmdDraw outside render pass to fail"
                | Error _ -> Ok ()

let tests : (string * (unit -> Result<unit, string>)) list = [
    "venus_host_live_intel_compute_resource_blob_bitexact", testVenusHostLiveIntelComputeBlob
    "venus_host_live_intel_3d_graphics_resource_blob_bitexact", testVenusHostLiveIntelGraphicsBlob
    "venus_host_fail_closed_validation", testVenusHostFailClosed
]
