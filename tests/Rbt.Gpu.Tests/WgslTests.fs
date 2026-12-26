module Gpu.WgslTests

open System
open Gpu.Ir
open Gpu.Wgsl
open Rbt.Gpu.Device
open Rbt.Gpu.Vulkan

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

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

// --- 1. WGSL Compute: saxpy with UBO + storage buffers ----------------------

let private testWgslComputeSaxpy () =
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
    match compileEntryPoint (Some "main") Option.None src with
    | Error e -> Error e
    | Ok ep ->
    withDevice (fun dev ->
        match dev.CreateShaderModule { Source = IrKernel ep.Kernel; Label = "wgsl_saxpy" } with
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
        let bu = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
        let bx = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "x" }
        let by = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "y" }
        let bo = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "o" }
        let a = 3.25f
        let xs = Array.init n (fun i -> float32 i * 0.5f)
        let ys = Array.init n (fun i -> float32 (n - i))
        dev.WriteBuffer(bu, 0UL, floatsToBytes [| a; 0.0f; 0.0f; 0.0f |])
        dev.WriteBuffer(bx, 0UL, floatsToBytes xs)
        dev.WriteBuffer(by, 0UL, floatsToBytes ys)
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(bu, 0UL, 256UL) }
                { Binding = 1u; Resource = BufferBinding(bx, 0UL, byteLen) }
                { Binding = 2u; Resource = BufferBinding(by, 0UL, byteLen) }
                { Binding = 3u; Resource = BufferBinding(bo, 0UL, byteLen) }
            |]
        }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass("wgsl_saxpy")
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.DispatchWorkgroups(1u, 1u, 1u)
        pass.End()
        let f = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(f, 5_000_000_000UL)) then Error "timeout"
        else
        let outBs = Array.zeroCreate<byte> (n * 4)
        dev.ReadBuffer(bo, 0UL, outBs)
        let got = bytesToFloats outBs
        let mutable err = Option.None
        for i in 0 .. n - 1 do
            let exp = a * xs.[i] + ys.[i]
            if err.IsNone && abs (got.[i] - exp) > 1e-4f then
                err <- Some (sprintf "wgsl saxpy[%d]: expected %g got %g" i exp got.[i])
        match err with Some e -> Error e | Option.None -> Ok ())

// --- 2. WGSL Render: RGB triangle (struct stage I/O) ------------------------

let private testWgslRgbTriangle () =
    let src = """
struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec3<f32>,
};
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};
@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(in.pos.x, in.pos.y, 0.0, 1.0);
    out.color = in.color;
    return out;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"""
    match compileModule src with
    | Error e -> Error e
    | Ok m ->
    let vsEp = m.EntryPoints |> List.find (fun e -> e.Name = "vs_main")
    let fsEp = m.EntryPoints |> List.find (fun e -> e.Name = "fs_main")
    withDevice (fun dev ->
        match dev.CreateShaderModule { Source = IrKernel vsEp.Kernel; Label = "vs" },
              dev.CreateShaderModule { Source = IrKernel fsEp.Kernel; Label = "fs" } with
        | Error e, _ | _, Error e -> Error (sprintf "shader: %s" e)
        | Ok vs, Ok fs ->
        match dev.CreateRenderPipeline {
            Label = "wgsl_tri"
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
        let w, h = 128u, 128u
        let verts = [|
             0.0f; -0.8f;  1.0f; 0.0f; 0.0f;
            -0.8f;  0.8f;  0.0f; 1.0f; 0.0f;
             0.8f;  0.8f;  0.0f; 0.0f; 1.0f
        |]
        let vbs = floatsToBytes verts
        let vb = dev.CreateBuffer { Size = uint64 vbs.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
        dev.WriteBuffer(vb, 0UL, vbs)
        let rt = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        }
        let rtv = dev.CreateTextureView(rt, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let rb = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label = "tri"
            ColorAttachments = [| { View = rtv; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.05f; G = 0.05f; B = 0.1f; A = 1.0f } } |]
            DepthStencilAttachment = Option.None
        }
        pass.SetPipeline pipe
        pass.SetVertexBuffer(0u, vb, 0UL)
        pass.Draw(3u, 1u, 0u, 0u)
        pass.End()
        enc.CopyTextureToBuffer(rt, 0u, 0u, w, h, rb, 0UL, w * 4u)
        let f = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(f, 5_000_000_000UL)) then Error "timeout"
        else
        let px = Array.zeroCreate<byte> (int (w * h * 4u))
        dev.ReadBuffer(rb, 0UL, px)
        let at x y = let i = (y * int w + x) * 4 in int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        let (tr, tg, tb, _) = at 64 24
        let (lr, lg, lb, _) = at 24 106
        let (rr, rg, rb_, _) = at 104 106
        if not (tr > tg && tr > tb) then Error (sprintf "top expected red, got (%d,%d,%d)" tr tg tb)
        elif not (lg > lr && lg > lb) then Error (sprintf "left expected green, got (%d,%d,%d)" lr lg lb)
        elif not (rb_ > rr && rb_ > rg) then Error (sprintf "right expected blue, got (%d,%d,%d)" rr rg rb_)
        else Ok ())

// --- 3. WGSL Render: separate texture_2d + sampler + mat4 UBO + depth -------

let private testWgslTexturedUboDepth () =
    let src = """
struct Scene {
    mvp: mat4x4<f32>,
    tint: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) useTex: f32,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) useTex: f32) -> VsOut {
    var out: VsOut;
    out.pos = scene.mvp * vec4<f32>(pos, 1.0);
    out.uv = uv;
    out.useTex = useTex;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(tex, smp, in.uv) * scene.tint;
    let solid = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    return select(solid, sampled, in.useTex > 0.5);
}
"""
    match compileModule src with
    | Error e -> Error e
    | Ok m ->
    let vsEp = m.EntryPoints |> List.find (fun e -> e.Name = "vs_main")
    let fsEp = m.EntryPoints |> List.find (fun e -> e.Name = "fs_main")
    withDevice (fun dev ->
        match dev.CreateShaderModule { Source = IrKernel vsEp.Kernel; Label = "vs" },
              dev.CreateShaderModule { Source = IrKernel fsEp.Kernel; Label = "fs" } with
        | Error e, _ | _, Error e -> Error (sprintf "shader: %s" e)
        | Ok vs, Ok fs ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Vertex ||| ShaderStage.Fragment; Type = BindingType.UniformBuffer }
                { Binding = 1u; Visibility = ShaderStage.Fragment; Type = BindingType.SampledTexture }
                { Binding = 2u; Visibility = ShaderStage.Fragment; Type = BindingType.Sampler }
            |]
        }
        match dev.CreateRenderPipeline {
            Label = "wgsl_quads"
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
        let w, h = 128u, 128u
        let texData = Array.zeroCreate<byte> (4 * 4 * 4)
        for y in 0 .. 3 do
            for x in 0 .. 3 do
                let i = (y * 4 + x) * 4
                if (x + y) % 2 = 0 then
                    texData.[i] <- 255uy; texData.[i + 1] <- 255uy; texData.[i + 2] <- 255uy; texData.[i + 3] <- 255uy
                else
                    texData.[i] <- 0uy; texData.[i + 1] <- 0uy; texData.[i + 2] <- 255uy; texData.[i + 3] <- 255uy
        let tex = dev.CreateTexture {
            Width = 4u; Height = 4u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label = "checker"
        }
        dev.WriteTexture(tex, texData, 16u, 4u, 4u)
        let tv = dev.CreateTextureView(tex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let smp = dev.CreateSampler {
            AddressModeU = AddressMode.ClampToEdge; AddressModeV = AddressMode.ClampToEdge; AddressModeW = AddressMode.ClampToEdge
            MagFilter = FilterMode.Nearest; MinFilter = FilterMode.Nearest; MipmapFilter = FilterMode.Nearest
            MaxAnisotropy = 1.0f; Compare = Option.None
        }
        let ubo = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "ubo" }
        dev.WriteBuffer(ubo, 0UL, floatsToBytes [|
            1.0f; 0.0f; 0.0f; 0.0f;
            0.0f; 1.0f; 0.0f; 0.0f;
            0.0f; 0.0f; 1.0f; 0.0f;
            0.0f; 0.0f; 0.0f; 1.0f;
            1.0f; 0.5f; 0.5f; 1.0f
        |])
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(ubo, 0UL, 256UL) }
                { Binding = 1u; Resource = TextureViewBinding tv }
                { Binding = 2u; Resource = SamplerBinding smp }
            |]
        }
        let quad x0 y0 x1 y1 z useT = [|
            x0; y0; z; 0.0f; 0.0f; useT;
            x1; y0; z; 1.0f; 0.0f; useT;
            x1; y1; z; 1.0f; 1.0f; useT;
            x0; y0; z; 0.0f; 0.0f; useT;
            x1; y1; z; 1.0f; 1.0f; useT;
            x0; y1; z; 0.0f; 1.0f; useT
        |]
        let verts = Array.append (quad -0.7f -0.6f 0.2f 0.6f 0.2f 1.0f) (quad -0.2f -0.6f 0.7f 0.6f 0.8f 0.0f)
        let vbs = floatsToBytes verts
        let vb = dev.CreateBuffer { Size = uint64 vbs.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
        dev.WriteBuffer(vb, 0UL, vbs)
        let rt = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        }
        let rtv = dev.CreateTextureView(rt, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let dt = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.Depth32Float
            Usage = TextureUsage.RenderAttachment; Label = "dt"
        }
        let dtv = dev.CreateTextureView(dt, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let rb = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label = "quads"
            ColorAttachments = [| { View = rtv; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.0f; G = 0.2f; B = 0.0f; A = 1.0f } } |]
            DepthStencilAttachment = Some { View = dtv; DepthLoadOp = LoadOp.Clear; DepthStoreOp = StoreOp.Store; DepthClearValue = 1.0f; StencilLoadOp = LoadOp.Load; StencilStoreOp = StoreOp.Discard; StencilClearValue = 0u }
        }
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.SetVertexBuffer(0u, vb, 0UL)
        pass.Draw(12u, 1u, 0u, 0u)
        pass.End()
        enc.CopyTextureToBuffer(rt, 0u, 0u, w, h, rb, 0UL, w * 4u)
        let f = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(f, 5_000_000_000UL)) then Error "timeout"
        else
        let px = Array.zeroCreate<byte> (int (w * h * 4u))
        dev.ReadBuffer(rb, 0UL, px)
        let at x y = let i = (y * int w + x) * 4 in int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        let (fr, fg, fb, fa) = at 96 64
        let (or_, og, ob, oa) = at 64 64
        let isW p = let (r, g, b, _) = p in r > 240 && abs (g - 128) < 10 && abs (b - 128) < 10
        let isB p = let (r, g, b, _) = p in r < 10 && g < 10 && abs (b - 128) < 10
        if fr < 250 || fg > 5 || fb > 5 || fa <> 255 then
            Error (sprintf "far quad expected red, got (%d,%d,%d,%d)" fr fg fb fa)
        elif oa <> 255 || not (isW (or_, og, ob, oa) || isB (or_, og, ob, oa)) then
            Error (sprintf "overlap depth test failed: (%d,%d,%d,%d)" or_ og ob oa)
        else Ok ())

let tests : (string * (unit -> Result<unit, string>)) list = [
    "wgsl_compute_saxpy_ubo_storage", testWgslComputeSaxpy
    "wgsl_render_rgb_triangle", testWgslRgbTriangle
    "wgsl_render_textured_ubo_depth", testWgslTexturedUboDepth
]
