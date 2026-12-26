module Gpu.VulkanTests

open System
open Gpu.Ir
open Rbt.Gpu.Device
open Rbt.Gpu.Vulkan

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private intsToBytes (xs: int32[]) =
    let bs = Array.zeroCreate<byte> (xs.Length * 4)
    Buffer.BlockCopy(xs, 0, bs, 0, bs.Length)
    bs

let private bytesToInts (bs: byte[]) =
    let out = Array.zeroCreate<int32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

let private bytesToFloats (bs: byte[]) =
    let out = Array.zeroCreate<float32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

let private withDevice (f: IGpuDevice -> Result<unit, string>) : Result<unit, string> =
    match VulkanDevice.create () with
    | Error e -> Error e
    | Ok dev ->
        try f dev
        finally dev.Dispose()

// --- 1. Compute vadd (F# Quotation -> Ir -> SpirV -> Vulkan) ----------------

let private testVulkanComputeVadd () =
    withDevice (fun dev ->
        let n = 64
        let q =
            <@ fun (a: Quotation.Buf<int32>)
                   (b: Quotation.Buf<int32>)
                   (c: Quotation.Buf<int32>) ->
                  let i = Quotation.workitemX ()
                  c.[i] <- a.[i] + b.[i] @>
        let k = Quotation.Compile.kernel "vadd" (n, 1, 1) q.Raw |> Optimize.cse
        match dev.CreateShaderModule { Source = IrKernel k; Label = "vadd" } with
        | Error e -> Error (sprintf "shader: %s" e)
        | Ok sm ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "vadd_bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
            |]
        }
        match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "vadd_pipe" } with
        | Error e -> Error (sprintf "pipeline: %s" e)
        | Ok pipe ->
        let byteLen = uint64 (n * 4)
        let usage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
        let bufA = dev.CreateBuffer { Size = byteLen; Usage = usage; Label = "a" }
        let bufB = dev.CreateBuffer { Size = byteLen; Usage = usage; Label = "b" }
        let bufC = dev.CreateBuffer { Size = byteLen; Usage = usage; Label = "c" }
        let a = Array.init n (fun i -> i * 3 + 1)
        let b = Array.init n (fun i -> 100 - i)
        dev.WriteBuffer(bufA, 0UL, intsToBytes a)
        dev.WriteBuffer(bufB, 0UL, intsToBytes b)
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "vadd_bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(bufA, 0UL, byteLen) }
                { Binding = 1u; Resource = BufferBinding(bufB, 0UL, byteLen) }
                { Binding = 2u; Resource = BufferBinding(bufC, 0UL, byteLen) }
            |]
        }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass("vadd")
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.DispatchWorkgroups(1u, 1u, 1u)
        pass.End()
        let fence = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
        else
        let outBytes = Array.zeroCreate<byte> (n * 4)
        dev.ReadBuffer(bufC, 0UL, outBytes)
        let got = bytesToInts outBytes
        let mutable err = Option.None
        for i in 0 .. n - 1 do
            let exp = a.[i] + b.[i]
            if err.IsNone && got.[i] <> exp then
                err <- Some (sprintf "vadd[%d]: expected %d got %d (dev=%s)" i exp got.[i] dev.DeviceName)
        match err with Some e -> Error e | Option.None -> Ok ())

// --- 2. Compute saxpy f32 with UBO (IrBinary round-tripped!) ----------------

let private testVulkanComputeSaxpyUbo () =
    withDevice (fun dev ->
        let n = 64
        let b = Builder()
        let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
        let four = b.Fresh() in b.Emit(Instr.Const(four, Scalar I32, CI32 4))
        let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, four))
        let uOff = b.Fresh() in b.Emit(Instr.Const(uOff, Scalar I32, CI32 0))
        let alpha = b.Fresh() in b.Emit(Instr.LoadUniformOffset(alpha, Scalar F32, 0, 0, uOff))
        let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar F32, 1, off))
        let y = b.Fresh() in b.Emit(Instr.LoadBuffer(y, Scalar F32, 2, off))
        let ax = b.Fresh() in b.Emit(Instr.Bin(ax, Scalar F32, BinOp.Mul, alpha, x))
        let r = b.Fresh() in b.Emit(Instr.Bin(r, Scalar F32, BinOp.Add, ax, y))
        b.Emit(Instr.StoreBuffer(3, off, r))
        b.Emit(Instr.Return)
        let k : Kernel = {
            Name = "saxpy_ubo"; Stage = Compute (n, 1, 1)
            Inputs = []; Outputs = []
            Uniforms = [ { Set = 0; Binding = 0; Ty = Scalar F32; Name = "alpha" } ]
            Buffers = [
                { Binding = 1; ElementTy = Scalar F32; Name = "x" }
                { Binding = 2; ElementTy = Scalar F32; Name = "y" }
                { Binding = 3; ElementTy = Scalar F32; Name = "out" } ]
            Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
        }
        let irBytes = Gpu.IrBinary.encode k
        match dev.CreateShaderModule { Source = IrBytes irBytes; Label = "saxpy_ubo" } with
        | Error e -> Error (sprintf "shader: %s" e)
        | Ok sm ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "saxpy_bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.UniformBuffer }
                { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 3u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
            |]
        }
        match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "saxpy_pipe" } with
        | Error e -> Error (sprintf "pipeline: %s" e)
        | Ok pipe ->
        let byteLen = uint64 (n * 4)
        let sUsage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
        let bufU = dev.CreateBuffer { Size = 4096UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
        let bufX = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "x" }
        let bufY = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "y" }
        let bufO = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "o" }
        let a = 2.5f
        let xs = Array.init n (fun i -> float32 i * 0.5f)
        let ys = Array.init n (fun i -> float32 (n - i) * 0.25f)
        dev.WriteBuffer(bufU, 0UL, floatsToBytes [| a; 0.0f; 0.0f; 0.0f |])
        dev.WriteBuffer(bufX, 0UL, floatsToBytes xs)
        dev.WriteBuffer(bufY, 0UL, floatsToBytes ys)
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "saxpy_bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(bufU, 0UL, 4096UL) }
                { Binding = 1u; Resource = BufferBinding(bufX, 0UL, byteLen) }
                { Binding = 2u; Resource = BufferBinding(bufY, 0UL, byteLen) }
                { Binding = 3u; Resource = BufferBinding(bufO, 0UL, byteLen) }
            |]
        }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass("saxpy")
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.DispatchWorkgroups(1u, 1u, 1u)
        pass.End()
        let fence = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
        else
        let outBytes = Array.zeroCreate<byte> (n * 4)
        dev.ReadBuffer(bufO, 0UL, outBytes)
        let got = bytesToFloats outBytes
        let mutable err = Option.None
        for i in 0 .. n - 1 do
            let exp = a * xs.[i] + ys.[i]
            if err.IsNone && abs (got.[i] - exp) > 1e-4f then
                err <- Some (sprintf "saxpy[%d]: expected %g got %g" i exp got.[i])
        match err with Some e -> Error e | Option.None -> Ok ())

// --- 3. Graphics: interpolated RGB triangle ---------------------------------

let private testVulkanRgbTriangle () =
    withDevice (fun dev ->
        let w, h = 128u, 128u
        // Vertex shader: loc0 vec2 pos, loc1 vec3 color -> gl_Position, out loc0 vec3 color
        let vb = Builder()
        let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 2), 0))
        let col = vb.Fresh() in vb.Emit(Instr.LoadInput(col, Vec(F32, 3), 1))
        let px = vb.Fresh() in vb.Emit(Instr.Extract(px, Scalar F32, pos, 0))
        let py = vb.Fresh() in vb.Emit(Instr.Extract(py, Scalar F32, pos, 1))
        let z0 = vb.Fresh() in vb.Emit(Instr.Const(z0, Scalar F32, CF32 0.0f))
        let w1 = vb.Fresh() in vb.Emit(Instr.Const(w1, Scalar F32, CF32 1.0f))
        let p4 = vb.Fresh() in vb.Emit(Instr.Compose(p4, Vec(F32, 4), [ px; py; z0; w1 ]))
        vb.Emit(Instr.StoreBuiltin(Builtin.Position, p4))
        vb.Emit(Instr.StoreOutput(0, col))
        vb.Emit(Instr.Return)
        let vsK : Kernel = {
            Name = "tri_vs"; Stage = Stage.Vertex
            Inputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "pos" }; { Index = 1; Ty = Vec(F32, 3); Name = "col" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 3); Name = "vCol" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
        }
        // Fragment shader: in loc0 vec3 color -> out loc0 vec4 color
        let fb = Builder()
        let ic = fb.Fresh() in fb.Emit(Instr.LoadInput(ic, Vec(F32, 3), 0))
        let cr = fb.Fresh() in fb.Emit(Instr.Extract(cr, Scalar F32, ic, 0))
        let cg = fb.Fresh() in fb.Emit(Instr.Extract(cg, Scalar F32, ic, 1))
        let cb = fb.Fresh() in fb.Emit(Instr.Extract(cb, Scalar F32, ic, 2))
        let ca = fb.Fresh() in fb.Emit(Instr.Const(ca, Scalar F32, CF32 1.0f))
        let o4 = fb.Fresh() in fb.Emit(Instr.Compose(o4, Vec(F32, 4), [ cr; cg; cb; ca ]))
        fb.Emit(Instr.StoreOutput(0, o4))
        fb.Emit(Instr.Return)
        let fsK : Kernel = {
            Name = "tri_fs"; Stage = Fragment
            Inputs = [ { Index = 0; Ty = Vec(F32, 3); Name = "vCol" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outColor" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
        }
        match dev.CreateShaderModule { Source = IrKernel vsK; Label = "vs" },
              dev.CreateShaderModule { Source = IrKernel fsK; Label = "fs" } with
        | Error e, _ | _, Error e -> Error (sprintf "shader: %s" e)
        | Ok vs, Ok fs ->
        match dev.CreateRenderPipeline {
            Label = "tri_pipe"
            BindGroupLayouts = [||]
            VertexShader = vs; VertexEntryPoint = "main"
            FragmentShader = Some fs; FragmentEntryPoint = "main"
            VertexBuffers = [| {
                ArrayStride = 20UL; StepMode = VertexStepMode.Vertex
                Attributes = [|
                    { Format = VertexFormat.Float32x2; Offset = 0UL; ShaderLocation = 0u }
                    { Format = VertexFormat.Float32x3; Offset = 8UL; ShaderLocation = 1u }
                |]
            } |]
            Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
            DepthStencil = Option.None
        } with
        | Error e -> Error (sprintf "pipeline: %s" e)
        | Ok pipe ->
        let verts = [|
            // top (red) - Vulkan Y points down, so y=-0.8 is near top
             0.0f; -0.8f;  1.0f; 0.0f; 0.0f;
            // bottom-left (green)
            -0.8f;  0.8f;  0.0f; 1.0f; 0.0f;
            // bottom-right (blue)
             0.8f;  0.8f;  0.0f; 0.0f; 1.0f
        |]
        let vBytes = floatsToBytes verts
        let vBuf = dev.CreateBuffer { Size = uint64 vBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vbuf" }
        dev.WriteBuffer(vBuf, 0UL, vBytes)
        let colorTex = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        }
        let colorView = dev.CreateTextureView(colorTex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let readBuf = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }

        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label = "tri"
            ColorAttachments = [| { View = colorView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.1f; G = 0.1f; B = 0.2f; A = 1.0f } } |]
            DepthStencilAttachment = Option.None
        }
        pass.SetPipeline pipe
        pass.SetVertexBuffer(0u, vBuf, 0UL)
        pass.Draw(3u, 1u, 0u, 0u)
        pass.End()
        enc.CopyTextureToBuffer(colorTex, 0u, 0u, w, h, readBuf, 0UL, w * 4u)
        let fence = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
        else
        let pixels = Array.zeroCreate<byte> (int (w * h * 4u))
        dev.ReadBuffer(readBuf, 0UL, pixels)
        let px x y =
            let idx = (y * int w + x) * 4
            int pixels.[idx], int pixels.[idx + 1], int pixels.[idx + 2], int pixels.[idx + 3]
        let (cr, cg, cb, ca) = px 2 2
        if abs (cr - 26) > 3 || abs (cg - 26) > 3 || abs (cb - 51) > 3 || ca <> 255 then
            Error (sprintf "clear pixel (2,2) mismatch: got (%d,%d,%d,%d)" cr cg cb ca)
        else
        let (mr, mg, mb, ma) = px 64 78
        if ma <> 255 || mr < 50 || mg < 50 || mb < 50 then
            Error (sprintf "center pixel (64,78) expected blended RGB, got (%d,%d,%d,%d)" mr mg mb ma)
        else
        let (tr, tg, tb, _) = px 64 24
        let (lr, lg, lb, _) = px 24 106
        let (rr, rg, rb, _) = px 104 106
        if not (tr > tg && tr > tb) then Error (sprintf "top vertex expected red-dominant, got (%d,%d,%d)" tr tg tb)
        elif not (lg > lr && lg > lb) then Error (sprintf "left vertex expected green-dominant, got (%d,%d,%d)" lr lg lb)
        elif not (rb > rr && rb > rg) then Error (sprintf "right vertex expected blue-dominant, got (%d,%d,%d)" rr rg rb)
        else Ok ())

// --- 4. Graphics: textured + UBO tint + depth-tested overlapping quads ------

let private testVulkanTexturedUboDepth () =
    withDevice (fun dev ->
        let w, h = 128u, 128u
        // Vertex: loc0 vec3 pos, loc1 vec2 uv, loc2 f32 useTex
        let vb = Builder()
        let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 3), 0))
        let uv = vb.Fresh() in vb.Emit(Instr.LoadInput(uv, Vec(F32, 2), 1))
        let useTex = vb.Fresh() in vb.Emit(Instr.LoadInput(useTex, Scalar F32, 2))
        let px = vb.Fresh() in vb.Emit(Instr.Extract(px, Scalar F32, pos, 0))
        let py = vb.Fresh() in vb.Emit(Instr.Extract(py, Scalar F32, pos, 1))
        let pz = vb.Fresh() in vb.Emit(Instr.Extract(pz, Scalar F32, pos, 2))
        let w1 = vb.Fresh() in vb.Emit(Instr.Const(w1, Scalar F32, CF32 1.0f))
        let p4 = vb.Fresh() in vb.Emit(Instr.Compose(p4, Vec(F32, 4), [ px; py; pz; w1 ]))
        vb.Emit(Instr.StoreBuiltin(Builtin.Position, p4))
        vb.Emit(Instr.StoreOutput(0, uv))
        vb.Emit(Instr.StoreOutput(1, useTex))
        vb.Emit(Instr.Return)
        let vsK : Kernel = {
            Name = "quad_vs"; Stage = Stage.Vertex
            Inputs = [
                { Index = 0; Ty = Vec(F32, 3); Name = "pos" }
                { Index = 1; Ty = Vec(F32, 2); Name = "uv" }
                { Index = 2; Ty = Scalar F32; Name = "useTex" } ]
            Outputs = [
                { Index = 0; Ty = Vec(F32, 2); Name = "vUv" }
                { Index = 1; Ty = Scalar F32; Name = "vUseTex" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
        }
        // Fragment: sample tex[1] * ubo[0] if useTex > 0.5 else solid red
        let fb = Builder()
        let fuv = fb.Fresh() in fb.Emit(Instr.LoadInput(fuv, Vec(F32, 2), 0))
        let fUse = fb.Fresh() in fb.Emit(Instr.LoadInput(fUse, Scalar F32, 1))
        let tint = fb.Fresh() in fb.Emit(Instr.LoadUniform(tint, Vec(F32, 4), 0, 0))
        let sample = fb.Fresh() in fb.Emit(Instr.SampleTexture(sample, Vec(F32, 4), 1, fuv))
        let tinted = fb.Fresh() in fb.Emit(Instr.Bin(tinted, Vec(F32, 4), BinOp.Mul, sample, tint))
        let red = fb.Fresh() in fb.Emit(Instr.Const(red, Vec(F32, 4), CVec [ CF32 1.0f; CF32 0.0f; CF32 0.0f; CF32 1.0f ]))
        let half = fb.Fresh() in fb.Emit(Instr.Const(half, Scalar F32, CF32 0.5f))
        let cond = fb.Fresh() in fb.Emit(Instr.Bin(cond, Scalar Bool, BinOp.Gt, fUse, half))
        let outCol = fb.Fresh() in fb.Emit(Instr.Select(outCol, Vec(F32, 4), cond, tinted, red))
        fb.Emit(Instr.StoreOutput(0, outCol))
        fb.Emit(Instr.Return)
        let fsK : Kernel = {
            Name = "quad_fs"; Stage = Fragment
            Inputs = [
                { Index = 0; Ty = Vec(F32, 2); Name = "vUv" }
                { Index = 1; Ty = Scalar F32; Name = "vUseTex" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outColor" } ]
            Uniforms = [ { Set = 0; Binding = 0; Ty = Vec(F32, 4); Name = "tint" } ]
            Buffers = []
            Textures = [ { Binding = 1; Name = "checker" } ]
            SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
        }
        match dev.CreateShaderModule { Source = IrKernel vsK; Label = "vs" },
              dev.CreateShaderModule { Source = IrKernel fsK; Label = "fs" } with
        | Error e, _ | _, Error e -> Error (sprintf "shader: %s" e)
        | Ok vs, Ok fs ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "quad_bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Fragment; Type = BindingType.UniformBuffer }
                { Binding = 1u; Visibility = ShaderStage.Fragment; Type = BindingType.CombinedImageSampler }
            |]
        }
        match dev.CreateRenderPipeline {
            Label = "quad_pipe"
            BindGroupLayouts = [| bgl |]
            VertexShader = vs; VertexEntryPoint = "main"
            FragmentShader = Some fs; FragmentEntryPoint = "main"
            VertexBuffers = [| {
                ArrayStride = 24UL; StepMode = VertexStepMode.Vertex
                Attributes = [|
                    { Format = VertexFormat.Float32x3; Offset = 0UL; ShaderLocation = 0u }
                    { Format = VertexFormat.Float32x2; Offset = 12UL; ShaderLocation = 1u }
                    { Format = VertexFormat.Float32; Offset = 20UL; ShaderLocation = 2u }
                |]
            } |]
            Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
            DepthStencil = Some { Format = TextureFormat.Depth32Float; DepthWriteEnabled = true; DepthCompare = CompareFunction.Less }
        } with
        | Error e -> Error (sprintf "pipeline: %s" e)
        | Ok pipe ->
        // 4x4 checkerboard texture: alternating white (255,255,255,255) and blue (0,0,255,255)
        let texData = Array.zeroCreate<byte> (4 * 4 * 4)
        for y in 0 .. 3 do
            for x in 0 .. 3 do
                let idx = (y * 4 + x) * 4
                if (x + y) % 2 = 0 then
                    texData.[idx] <- 255uy; texData.[idx + 1] <- 255uy; texData.[idx + 2] <- 255uy; texData.[idx + 3] <- 255uy
                else
                    texData.[idx] <- 0uy; texData.[idx + 1] <- 0uy; texData.[idx + 2] <- 255uy; texData.[idx + 3] <- 255uy
        let tex = dev.CreateTexture {
            Width = 4u; Height = 4u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label = "checker"
        }
        dev.WriteTexture(tex, texData, 16u, 4u, 4u)
        let texView = dev.CreateTextureView(tex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let sampler = dev.CreateSampler {
            AddressModeU = AddressMode.ClampToEdge; AddressModeV = AddressMode.ClampToEdge; AddressModeW = AddressMode.ClampToEdge
            MagFilter = FilterMode.Nearest; MinFilter = FilterMode.Nearest; MipmapFilter = FilterMode.Nearest
            MaxAnisotropy = 1.0f; Compare = Option.None
        }
        let ubo = dev.CreateBuffer { Size = 4096UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "ubo" }
        dev.WriteBuffer(ubo, 0UL, floatsToBytes [| 1.0f; 0.5f; 0.5f; 1.0f |])
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "quad_bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(ubo, 0UL, 4096UL) }
                { Binding = 1u; Resource = CombinedImageSamplerBinding(texView, sampler) }
            |]
        }
        let quad x0 y0 x1 y1 z useT = [|
            x0; y0; z; 0.0f; 0.0f; useT
            x1; y0; z; 1.0f; 0.0f; useT
            x1; y1; z; 1.0f; 1.0f; useT
            x0; y0; z; 0.0f; 0.0f; useT
            x1; y1; z; 1.0f; 1.0f; useT
            x0; y1; z; 0.0f; 1.0f; useT
        |]
        // Near quad (left-center, z=0.2, textured) & Far quad (right-center, z=0.8, solid red)
        let verts = Array.append (quad -0.7f -0.6f 0.2f 0.6f 0.2f 1.0f) (quad -0.2f -0.6f 0.7f 0.6f 0.8f 0.0f)
        let vBytes = floatsToBytes verts
        let vBuf = dev.CreateBuffer { Size = uint64 vBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vbuf" }
        dev.WriteBuffer(vBuf, 0UL, vBytes)

        let colorTex = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        }
        let colorView = dev.CreateTextureView(colorTex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let depthTex = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.Depth32Float
            Usage = TextureUsage.RenderAttachment; Label = "depth"
        }
        let depthView = dev.CreateTextureView(depthTex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let readBuf = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }

        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label = "quads"
            ColorAttachments = [| { View = colorView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.0f; G = 0.2f; B = 0.0f; A = 1.0f } } |]
            DepthStencilAttachment = Some { View = depthView; DepthLoadOp = LoadOp.Clear; DepthStoreOp = StoreOp.Store; DepthClearValue = 1.0f; StencilLoadOp = LoadOp.Load; StencilStoreOp = StoreOp.Discard; StencilClearValue = 0u }
        }
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.SetVertexBuffer(0u, vBuf, 0UL)
        pass.Draw(12u, 1u, 0u, 0u)
        pass.End()
        enc.CopyTextureToBuffer(colorTex, 0u, 0u, w, h, readBuf, 0UL, w * 4u)
        let fence = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
        else
        let pixels = Array.zeroCreate<byte> (int (w * h * 4u))
        dev.ReadBuffer(readBuf, 0UL, pixels)
        let px x y =
            let idx = (y * int w + x) * 4
            int pixels.[idx], int pixels.[idx + 1], int pixels.[idx + 2], int pixels.[idx + 3]
        // Clear corner
        let (br, bgc, bb, ba) = px 2 2
        if abs (br - 0) > 2 || abs (bgc - 51) > 3 || abs (bb - 0) > 2 || ba <> 255 then
            Error (sprintf "bg mismatch: (%d,%d,%d,%d)" br bgc bb ba)
        else
        // Right non-overlapping far quad (x=96, y=64): solid red (255,0,0,255)
        let (fr, fg, fb, fa) = px 96 64
        if fr < 250 || fg > 5 || fb > 5 || fa <> 255 then
            Error (sprintf "far quad expected red (255,0,0,255), got (%d,%d,%d,%d)" fr fg fb fa)
        else
        // Overlap region (x=64, y=64): must be tinted white or tinted blue (depth test beat far red quad!)
        let (or_, og, ob, oa) = px 64 64
        let isTintedWhite p = let (r, g, b, _) = p in r > 240 && abs (g - 128) < 10 && abs (b - 128) < 10
        let isTintedBlue p = let (r, g, b, _) = p in r < 10 && g < 10 && abs (b - 128) < 10
        if oa <> 255 || not (isTintedWhite (or_, og, ob, oa) || isTintedBlue (or_, og, ob, oa)) then
            Error (sprintf "overlap (64,64) failed depth test: got (%d,%d,%d,%d)" or_ og ob oa)
        else
        // Verify BOTH checkerboard colors appear in the near quad region
        let mutable sawWhite = false
        let mutable sawBlue = false
        for y in 40 .. 88 do
            for x in 28 .. 68 do
                let p = px x y
                if isTintedWhite p then sawWhite <- true
                if isTintedBlue p then sawBlue <- true
        if not sawWhite || not sawBlue then
            Error (sprintf "checkerboard missing color (sawWhite=%b sawBlue=%b)" sawWhite sawBlue)
        else Ok ())

let tests : (string * (unit -> Result<unit, string>)) list = [
    "vulkan_compute_vadd_i32", testVulkanComputeVadd
    "vulkan_compute_saxpy_f32_ubo", testVulkanComputeSaxpyUbo
    "vulkan_render_rgb_triangle", testVulkanRgbTriangle
    "vulkan_render_textured_ubo_depth_quads", testVulkanTexturedUboDepth
]
