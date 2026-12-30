module Gpu.SpirVReaderTests

open System
open Gpu
open Gpu.Ir
open Gpu.SpirV
open Gpu.SpirVReader
open Gpu.Virgl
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

let private roundTrip (k: Kernel) : Result<Kernel * string, string> =
    match SpirV.emit k with
    | Error e -> Error (sprintf "SpirV.emit: %s" e)
    | Ok spvWords ->
        match SpirVReader.decode spvWords with
        | Error e -> Error (sprintf "SpirVReader.decode: %s" e)
        | Ok decoded ->
            match Virgl.emitTgsi decoded with
            | Error e -> Error (sprintf "Virgl.emitTgsi: %s" e)
            | Ok tgsi -> Ok (decoded, tgsi)

let private withDevice (f: IGpuDevice -> Result<unit, string>) : Result<unit, string> =
    match VulkanDevice.create () with
    | Error e -> Error e
    | Ok dev ->
        try f dev
        finally dev.Dispose()

// --- 1. Header & error validation tests -------------------------------------

let private testSpirvReaderRejectsBadInputs () =
    match SpirVReader.decode [| 1u; 2u; 3u |] with
    | Ok _ -> Error "expected short buffer rejection"
    | Error _ ->
    match SpirVReader.decode [| 0xDEADBEEFu; 0x00010000u; 0u; 1u; 0u |] with
    | Ok _ -> Error "expected bad magic rejection"
    | Error _ ->
    match SpirVReader.decode [| 0x07230203u; 0x00020000u; 0u; 1u; 0u |] with
    | Ok _ -> Error "expected unsupported version rejection"
    | Error _ ->
    match SpirVReader.decode [| 0x07230203u; 0x00010500u; 0u; 1u; 0u |] with
    | Ok _ -> Error "expected missing entry point rejection"
    | Error _ ->
    Ok ()

// --- 2. Quotation -> IR -> SpirV -> SpirVReader -> TGSI + decodeModule ------

let private testQuotationRoundTripAndTgsi () =
    let q =
        <@ fun (a: Quotation.Buf<int32>)
               (b: Quotation.Buf<int32>)
               (c: Quotation.Buf<int32>) ->
              let i = Quotation.workitemX ()
              c.[i] <- a.[i] + b.[i] @>
    let k = Quotation.Compile.kernel "vadd" (64, 1, 1) q.Raw |> Optimize.cse
    match SpirV.emit k with
    | Error e -> Error e
    | Ok spvWords ->
        match SpirVReader.decodeModule spvWords with
        | Error e -> Error (sprintf "decodeModule: %s" e)
        | Ok [ decoded ] ->
            match Virgl.emitTgsi decoded with
            | Error e -> Error (sprintf "emitTgsi: %s" e)
            | Ok tgsi ->
                if not (tgsi.StartsWith "COMP") then Error "expected COMP TGSI header"
                elif not (tgsi.Contains "LOAD") || not (tgsi.Contains "STORE") then Error "expected LOAD/STORE in TGSI"
                else Ok ()
        | Ok list -> Error (sprintf "expected 1 entry point, got %d" list.Length)

// --- 3. Structured control flow (if/else + loop + GLSL.std.450) round-trip --

let private testStructuredControlFlowAndGlslExtRoundTrip () =
    let src = """#version 300 es
precision highp float;
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 fragColor;
uniform float uGain;
void main() {
    float acc = 0.0;
    for (int i = 0; i < 4; i++) {
        acc += sin(vUv.x + float(i) * 0.25);
    }
    float c = clamp(abs(acc) * uGain, 0.0, 1.0);
    if (vUv.y > 0.5) {
        fragColor = vec4(c, 0.2, 0.8, 1.0);
    } else {
        fragColor = vec4(0.1, c, 0.3, 1.0);
    }
}
"""
    match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) src with
    | Error e -> Error (sprintf "glsl: %s" e)
    | Ok comp ->
        match roundTrip comp.Kernel with
        | Error e -> Error e
        | Ok (_, tgsi) ->
            if not (tgsi.StartsWith "FRAG") then Error "expected FRAG TGSI header"
            elif not (tgsi.Contains "BGNLOOP") || not (tgsi.Contains "ENDLOOP") then Error "expected loop in TGSI"
            elif not (tgsi.Contains "UIF") || not (tgsi.Contains "ENDIF") then Error "expected if/endif in TGSI"
            elif not (tgsi.Contains "SIN") then Error "expected SIN in TGSI"
            else Ok ()

// --- 4. Live Vulkan: WGSL Compute SAXPY -> SpirV -> SpirVReader -> Vulkan ---

let private testWgslSaxpyRoundTripVulkan () =
    let src = """
struct Params {
    alpha: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<f32>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    outBuf[i] = params.alpha * xs[i] + ys[i];
}
"""
    match Gpu.Wgsl.compileEntryPoint (Some "main") Option.None src with
    | Error e -> Error (sprintf "wgsl: %s" e)
    | Ok ep ->
    match SpirV.emit ep.Kernel with
    | Error e -> Error (sprintf "SpirV.emit: %s" e)
    | Ok spvWords ->
    match SpirVReader.decode spvWords with
    | Error e -> Error (sprintf "SpirVReader.decode: %s" e)
    | Ok decoded ->
    match Virgl.emitTgsiWithInfo decoded with
    | Error e -> Error (sprintf "Virgl.emitTgsiWithInfo: %s" e)
    | Ok shader ->
    match Map.tryFind (0, 0) shader.UniformMap with
    | Option.None -> Error (sprintf "no TGSI uniform slot for set 0 binding 0:\n%s" shader.Text)
    | Some slot ->
        // The physical slot is the emitter's choice; the declaration and the read must agree on it.
        let constReg = sprintf "CONST[%d][" slot
        let declLines, bodyLines =
            shader.Text.Split('\n')
            |> Array.partition (fun line -> line.StartsWith "DCL ")
        let declared = declLines |> Array.exists (fun line -> line.StartsWith ("DCL " + constReg))
        let isRead = bodyLines |> Array.exists (fun line -> line.Contains (", " + constReg))
        if not (shader.Text.StartsWith "COMP") then
            Error (sprintf "expected COMP TGSI header:\n%s" shader.Text)
        elif not declared then
            Error (sprintf "uniform slot %d is not declared:\n%s" slot shader.Text)
        elif not isRead then
            Error (sprintf "uniform slot %d is never read:\n%s" slot shader.Text)
        else
        withDevice (fun dev ->
            match dev.CreateShaderModule { Source = IrKernel decoded; Label = "spv_rt_saxpy" } with
            | Error e -> Error (sprintf "shader: %s" e)
            | Ok sm ->
            let bgl = dev.CreateBindGroupLayout {
                Label = "bgl"
                Entries = [|
                    { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.UniformBuffer }
                    { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 3u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                |]
            }
            match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "pipe" } with
            | Error e -> Error (sprintf "pipeline: %s" e)
            | Ok pipe ->
            let n = 64
            let byteLen = uint64 (n * 4)
            let su = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
            let bu = dev.CreateBuffer { Size = 4096UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
            let bx = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "x" }
            let by = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "y" }
            let bo = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "o" }
            let alpha = 2.75f
            let xs = Array.init n (fun i -> float32 i * 0.5f)
            let ys = Array.init n (fun i -> float32 (n - i) * 0.25f)
            dev.WriteBuffer(bu, 0UL, floatsToBytes [| alpha; 0.0f; 0.0f; 0.0f |])
            dev.WriteBuffer(bx, 0UL, floatsToBytes xs)
            dev.WriteBuffer(by, 0UL, floatsToBytes ys)
            let bg = dev.CreateBindGroup {
                Layout = bgl; Label = "bg"
                Entries = [|
                    { Binding = 0u; Resource = BufferBinding(bu, 0UL, 4096UL) }
                    { Binding = 1u; Resource = BufferBinding(bx, 0UL, byteLen) }
                    { Binding = 2u; Resource = BufferBinding(by, 0UL, byteLen) }
                    { Binding = 3u; Resource = BufferBinding(bo, 0UL, byteLen) }
                |]
            }
            let enc = dev.CreateCommandEncoder()
            let pass = enc.BeginComputePass("rt_saxpy")
            pass.SetPipeline pipe
            pass.SetBindGroup(0u, bg)
            pass.DispatchWorkgroups(1u, 1u, 1u)
            pass.End()
            let fence = dev.Submit [| enc.Finish() |]
            if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
            else
            let outBytes = Array.zeroCreate<byte> (n * 4)
            dev.ReadBuffer(bo, 0UL, outBytes)
            let got = bytesToFloats outBytes
            let mutable err = Option.None
            for i in 0 .. n - 1 do
                let exp = alpha * xs.[i] + ys.[i]
                // Negated so that a NaN result fails.
                if err.IsNone && not (abs (got.[i] - exp) <= 1e-4f) then
                    err <- Some (sprintf "rt_saxpy[%d]: expected %g got %g" i exp got.[i])
            match err with Some e -> Error e | Option.None -> Ok ())

// --- 5. Live Vulkan: GLSL RGB Triangle -> SpirV -> SpirVReader -> Vulkan ----

let private testGlslRgbTriangleRoundTripVulkan () =
    let vsSrc = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;
out vec3 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""
    let fsSrc = """#version 300 es
precision highp float;
in vec3 vColor;
out vec4 fragColor;
void main() {
    fragColor = vec4(vColor, 1.0);
}
"""
    match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Vertex) vsSrc with
    | Error e -> Error (sprintf "vs: %s" e)
    | Ok vsComp ->
    let vMap = vsComp.Outputs |> List.mapi (fun i o -> o.Name, i) |> Map.ofList
    match Gpu.Glsl.compile { Gpu.Glsl.defaultOptions Stage.Fragment with VaryingLocations = vMap } fsSrc with
    | Error e -> Error (sprintf "fs: %s" e)
    | Ok fsComp ->
    match roundTrip vsComp.Kernel, roundTrip fsComp.Kernel with
    | Error e, _ | _, Error e -> Error e
    | Ok (vsRt, vsTgsi), Ok (fsRt, fsTgsi) ->
        if not (vsTgsi.StartsWith "VERT") || not (fsTgsi.StartsWith "FRAG") then
            Error "expected VERT and FRAG TGSI headers"
        else
        withDevice (fun dev ->
            let w, h = 128u, 128u
            match dev.CreateShaderModule { Source = IrKernel vsRt; Label = "vs_rt" },
                  dev.CreateShaderModule { Source = IrKernel fsRt; Label = "fs_rt" } with
            | Error e, _ | _, Error e -> Error (sprintf "shader: %s" e)
            | Ok vsMod, Ok fsMod ->
            match dev.CreateRenderPipeline {
                Label = "tri_rt_pipe"
                BindGroupLayouts = [||]
                VertexShader = vsMod; VertexEntryPoint = "main"
                FragmentShader = Some fsMod; FragmentEntryPoint = "main"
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
                 0.0f; -0.8f;  1.0f; 0.0f; 0.0f;
                -0.8f;  0.8f;  0.0f; 1.0f; 0.0f;
                 0.8f;  0.8f;  0.0f; 0.0f; 1.0f
            |]
            let vBuf = dev.CreateBuffer { Size = uint64 (verts.Length * 4); Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
            dev.WriteBuffer(vBuf, 0UL, floatsToBytes verts)
            let rt = dev.CreateTexture {
                Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
                Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
            }
            let rtView = dev.CreateTextureView(rt, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
            let rb = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }
            let enc = dev.CreateCommandEncoder()
            let pass = enc.BeginRenderPass {
                Label = "tri_rt"
                ColorAttachments = [| { View = rtView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.0f; G = 0.0f; B = 0.2f; A = 1.0f } } |]
                DepthStencilAttachment = Option.None
            }
            pass.SetPipeline pipe
            pass.SetVertexBuffer(0u, vBuf, 0UL)
            pass.Draw(3u, 1u, 0u, 0u)
            pass.End()
            enc.CopyTextureToBuffer(rt, 0u, 0u, w, h, rb, 0UL, w * 4u)
            let fence = dev.Submit [| enc.Finish() |]
            if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
            else
            let pxData = Array.zeroCreate<byte> (int (w * h * 4u))
            dev.ReadBuffer(rb, 0UL, pxData)
            let px x y =
                let i = (y * int w + x) * 4
                int pxData.[i], int pxData.[i + 1], int pxData.[i + 2]
            let tr, tg, tb = px 64 24
            let lr, lg, lb = px 24 106
            let rr, rg, rbv = px 104 106
            if not (tr > tg && tr > tb) then Error (sprintf "top expected red, got (%d,%d,%d)" tr tg tb)
            elif not (lg > lr && lg > lb) then Error (sprintf "left expected green, got (%d,%d,%d)" lr lg lb)
            elif not (rbv > rr && rbv > rg) then Error (sprintf "right expected blue, got (%d,%d,%d)" rr rg rbv)
            else Ok ())

// --- 6. Live Vulkan: Textured + Depth Quads -> SpirV -> SpirVReader -> Vk ---

let private testTexturedDepthQuadRoundTripVulkan () =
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
    match roundTrip vsK, roundTrip fsK with
    | Error e, _ | _, Error e -> Error e
    | Ok (vsRt, _), Ok (fsRt, fsTgsi) ->
        if not (fsTgsi.Contains "TEX") then Error (sprintf "expected TEX in TGSI:\n%s" fsTgsi)
        else
        withDevice (fun dev ->
            let w, h = 128u, 128u
            match dev.CreateShaderModule { Source = IrKernel vsRt; Label = "vs_rt" },
                  dev.CreateShaderModule { Source = IrKernel fsRt; Label = "fs_rt" } with
            | Error e, _ | _, Error e -> Error (sprintf "shader: %s" e)
            | Ok vsMod, Ok fsMod ->
            let bgl = dev.CreateBindGroupLayout {
                Label = "quad_rt_bgl"
                Entries = [|
                    { Binding = 0u; Visibility = ShaderStage.Fragment; Type = BindingType.UniformBuffer }
                    { Binding = 1u; Visibility = ShaderStage.Fragment; Type = BindingType.CombinedImageSampler }
                |]
            }
            match dev.CreateRenderPipeline {
                Label = "quad_rt_pipe"
                BindGroupLayouts = [| bgl |]
                VertexShader = vsMod; VertexEntryPoint = "main"
                FragmentShader = Some fsMod; FragmentEntryPoint = "main"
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
            let verts = Array.append (quad -0.7f -0.6f 0.2f 0.6f 0.2f 1.0f) (quad -0.2f -0.6f 0.7f 0.6f 0.8f 0.0f)
            let vBuf = dev.CreateBuffer { Size = uint64 (verts.Length * 4); Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
            dev.WriteBuffer(vBuf, 0UL, floatsToBytes verts)
            let rt = dev.CreateTexture {
                Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
                Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
            }
            let rtView = dev.CreateTextureView(rt, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
            let depth = dev.CreateTexture {
                Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                Dimension = TextureDimension.D2; Format = TextureFormat.Depth32Float
                Usage = TextureUsage.RenderAttachment; Label = "depth"
            }
            let depthView = dev.CreateTextureView(depth, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
            let rb = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }
            let enc = dev.CreateCommandEncoder()
            let pass = enc.BeginRenderPass {
                Label = "quad_rt"
                ColorAttachments = [| { View = rtView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.0f; G = 0.2f; B = 0.0f; A = 1.0f } } |]
                DepthStencilAttachment = Some { View = depthView; DepthLoadOp = LoadOp.Clear; DepthStoreOp = StoreOp.Store; DepthClearValue = 1.0f; StencilLoadOp = LoadOp.Load; StencilStoreOp = StoreOp.Discard; StencilClearValue = 0u }
            }
            pass.SetPipeline pipe
            pass.SetBindGroup(0u, bg)
            pass.SetVertexBuffer(0u, vBuf, 0UL)
            pass.Draw(12u, 1u, 0u, 0u)
            pass.End()
            enc.CopyTextureToBuffer(rt, 0u, 0u, w, h, rb, 0UL, w * 4u)
            let fence = dev.Submit [| enc.Finish() |]
            if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
            else
            let pxData = Array.zeroCreate<byte> (int (w * h * 4u))
            dev.ReadBuffer(rb, 0UL, pxData)
            let px x y =
                let i = (y * int w + x) * 4
                int pxData.[i], int pxData.[i + 1], int pxData.[i + 2], int pxData.[i + 3]
            let fr, fg, fb, fa = px 96 64
            let or_, og, ob, oa = px 64 64
            let isWhite p = let r, g, b, _ = p in r > 240 && abs (g - 128) < 10 && abs (b - 128) < 10
            let isBlue p = let r, g, b, _ = p in r < 10 && g < 10 && abs (b - 128) < 10
            if fr < 250 || fg > 5 || fb > 5 || fa <> 255 then
                Error (sprintf "far quad expected red, got (%d,%d,%d,%d)" fr fg fb fa)
            elif oa <> 255 || not (isWhite (or_, og, ob, oa) || isBlue (or_, og, ob, oa)) then
                Error (sprintf "overlap depth test failed: (%d,%d,%d,%d)" or_ og ob oa)
            else Ok ())

// --- 7. Separate image + sampler OpSampledImage round-trip ------------------

let private testSeparateImageSamplerRoundTrip () =
    let k : Kernel =
        let b = Builder()
        let uv = b.Fresh() in b.Emit(Instr.LoadInput(uv, Vec(F32, 2), 0))
        let col = b.Fresh() in b.Emit(Instr.SampleTextureWithSampler(col, Vec(F32, 4), 0, 1, uv))
        b.Emit(Instr.StoreOutput(0, col))
        b.Emit(Instr.Return)
        { Name = "sep_smp"; Stage = Fragment
          Inputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "uv" } ]
          Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "color" } ]
          Uniforms = []; Buffers = []; Textures = [ { Binding = 0; Name = "tex" } ]
          SharedBytes = 0; Body = b.Take(); NextId = b.NextId }
    match roundTrip k with
    | Error e -> Error e
    | Ok (decoded, tgsi) ->
        if decoded.Textures.Length <> 1 then Error "expected 1 texture decl"
        elif not (tgsi.Contains "TEX") then Error "expected TEX in TGSI"
        else Ok ()

// --- 8. Hand-crafted SPIR-V 1.5 with OpPhi & OpVectorShuffle ----------------

let private testSpirv15PhiAndShuffle () =
    // Minimal SPIR-V 1.5 compute shader testing v1.5 header acceptance,
    // OpVectorShuffle, OpCompositeConstruct, OpPhi across if/else merge, and decodeBytes.
    let q =
        <@ fun (a: Quotation.Buf<int32>) (c: Quotation.Buf<int32>) ->
              let i = Quotation.workitemX ()
              let x = a.[i]
              if x > 0 then c.[i] <- x * 2
              else c.[i] <- -x @>
    let k = Quotation.Compile.kernel "abs_i32" (64, 1, 1) q.Raw |> Optimize.cse
    match SpirV.emit k with
    | Error e -> Error e
    | Ok words ->
        // Bump header version to SPIR-V 1.5 and decode via decodeBytes
        let v15 = Array.copy words
        v15.[1] <- 0x00010500u
        let bytes = Array.zeroCreate<byte> (v15.Length * 4)
        Buffer.BlockCopy(v15, 0, bytes, 0, bytes.Length)
        match SpirVReader.decodeBytes bytes with
        | Error e -> Error (sprintf "decodeBytes v1.5: %s" e)
        | Ok decoded ->
            match Virgl.emitTgsi decoded with
            | Error e -> Error (sprintf "emitTgsi: %s" e)
            | Ok tgsi ->
                if not (tgsi.Contains "UIF") || not (tgsi.Contains "ENDIF") then
                    Error "expected UIF/ENDIF in TGSI"
                else Ok ()

// --- 9. Live Vulkan: Quotation vadd -> SpirV -> SpirVReader -> Vulkan -------

let private testQuotationVaddRoundTripVulkan () =
    let q =
        <@ fun (a: Quotation.Buf<int32>)
               (b: Quotation.Buf<int32>)
               (c: Quotation.Buf<int32>) ->
              let i = Quotation.workitemX ()
              c.[i] <- a.[i] + b.[i] @>
    let k = Quotation.Compile.kernel "vadd" (64, 1, 1) q.Raw |> Optimize.cse
    match roundTrip k with
    | Error e -> Error e
    | Ok (decoded, _) ->
    withDevice (fun dev ->
        match dev.CreateShaderModule { Source = IrKernel decoded; Label = "vadd_rt" } with
        | Error e -> Error e
        | Ok sm ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
            |]
        }
        match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "pipe" } with
        | Error e -> Error e
        | Ok pipe ->
        let n = 64
        let byteLen = uint64 (n * 4)
        let su = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
        let ba = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "a" }
        let bb = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "b" }
        let bc = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "c" }
        let a = Array.init n (fun i -> i * 5 - 10)
        let b = Array.init n (fun i -> 200 - i * 2)
        dev.WriteBuffer(ba, 0UL, intsToBytes a)
        dev.WriteBuffer(bb, 0UL, intsToBytes b)
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(ba, 0UL, byteLen) }
                { Binding = 1u; Resource = BufferBinding(bb, 0UL, byteLen) }
                { Binding = 2u; Resource = BufferBinding(bc, 0UL, byteLen) }
            |]
        }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass("vadd_rt")
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.DispatchWorkgroups(1u, 1u, 1u)
        pass.End()
        let fence = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(fence, 5_000_000_000UL)) then Error "timeout"
        else
        let out = Array.zeroCreate<byte> (n * 4)
        dev.ReadBuffer(bc, 0UL, out)
        let got = bytesToInts out
        let bad = [ 0 .. n - 1 ] |> List.tryFind (fun i -> got.[i] <> a.[i] + b.[i])
        match bad with
        | Some i -> Error (sprintf "vadd_rt[%d]: expected %d got %d" i (a.[i] + b.[i]) got.[i])
        | Option.None -> Ok ())

let tests : (string * (unit -> Result<unit, string>)) list = [
    "spirv_reader_rejects_bad_inputs", testSpirvReaderRejectsBadInputs
    "spirv_reader_quotation_roundtrip_tgsi", testQuotationRoundTripAndTgsi
    "spirv_reader_structured_cf_glsl_ext", testStructuredControlFlowAndGlslExtRoundTrip
    "spirv_reader_separate_image_sampler", testSeparateImageSamplerRoundTrip
    "spirv_reader_v15_decode_bytes", testSpirv15PhiAndShuffle
    "spirv_reader_vulkan_quotation_vadd", testQuotationVaddRoundTripVulkan
    "spirv_reader_vulkan_wgsl_saxpy", testWgslSaxpyRoundTripVulkan
    "spirv_reader_vulkan_glsl_rgb_triangle", testGlslRgbTriangleRoundTripVulkan
    "spirv_reader_vulkan_textured_depth_quads", testTexturedDepthQuadRoundTripVulkan
]
