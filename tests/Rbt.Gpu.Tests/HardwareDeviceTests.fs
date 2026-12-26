module Gpu.HardwareDeviceTests

open System
open Gpu.Ir
open Rbt.Gpu.Device
open Rbt.Gpu.Hardware

let private intsToBytes (xs: int32[]) =
    let bs = Array.zeroCreate<byte> (xs.Length * 4)
    Buffer.BlockCopy(xs, 0, bs, 0, bs.Length)
    bs

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private bytesToInts (bs: byte[]) =
    let out = Array.zeroCreate<int32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

let private bytesToFloats (bs: byte[]) =
    let out = Array.zeroCreate<float32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

// --- 1. IntelGen12Device (via Gen12Emu): IR vadd i32 ------------------------

let private testIntelDeviceIrVadd () : Result<unit, string> =
    let k = IrKernels.pointwiseBinaryI32 BinOp.Add 64
    use dev = new IntelGen12Device(Gen12EmuTransport(true)) :> IGpuDevice
    match dev.CreateShaderModule { Source = IrKernel k; Label = "vadd" } with
    | Error e -> Error (sprintf "shader: %s" e)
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
    | Error e -> Error (sprintf "pipe: %s" e)
    | Ok pipe ->
    let n = 64
    let byteLen = uint64 (n * 4)
    let su = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
    let ba = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "a" }
    let bb = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "b" }
    let bc = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "c" }
    let a = Array.init n (fun i -> i * 5 + 3)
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
    let pass = enc.BeginComputePass("vadd")
    pass.SetPipeline pipe
    pass.SetBindGroup(0u, bg)
    pass.DispatchWorkgroups(1u, 1u, 1u)
    pass.End()
    let f = dev.Submit [| enc.Finish() |]
    dev.WaitFence(f, UInt64.MaxValue) |> ignore
    let outBs = Array.zeroCreate<byte> (n * 4)
    dev.ReadBuffer(bc, 0UL, outBs)
    let got = bytesToInts outBs
    let mutable err = Option.None
    for i in 0 .. n - 1 do
        let exp = a.[i] + b.[i]
        if err.IsNone && got.[i] <> exp then
            err <- Some (sprintf "intel vadd[%d]: expected %d got %d" i exp got.[i])
    match err with Some e -> Error e | Option.None -> Ok ()

// --- 2. IntelGen12Device (via Gen12Emu): WGSL saxpy with UBO ----------------

let private testIntelDeviceWgslSaxpyUbo () : Result<unit, string> =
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
    use dev = new IntelGen12Device(Gen12EmuTransport(true)) :> IGpuDevice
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
    | Error e -> Error (sprintf "pipe: %s" e)
    | Ok pipe ->
    let n = 64
    let byteLen = uint64 (n * 4)
    let su = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
    let bu = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
    let bx = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "x" }
    let by = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "y" }
    let bo = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "o" }
    let alpha = 3.5f
    let xs = Array.init n (fun i -> float32 i * 0.25f)
    let ys = Array.init n (fun i -> float32 (n - i) * 0.5f)
    dev.WriteBuffer(bu, 0UL, floatsToBytes [| alpha; 0.0f; 0.0f; 0.0f |])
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
    dev.WaitFence(f, UInt64.MaxValue) |> ignore
    let outBs = Array.zeroCreate<byte> (n * 4)
    dev.ReadBuffer(bo, 0UL, outBs)
    let got = bytesToFloats outBs
    let mutable err = Option.None
    for i in 0 .. n - 1 do
        let exp = alpha * xs.[i] + ys.[i]
        if err.IsNone && abs (got.[i] - exp) > 1e-4f then
            err <- Some (sprintf "intel wgsl saxpy[%d]: expected %g got %g" i exp got.[i])
    match err with Some e -> Error e | Option.None -> Ok ()

// --- 3. AmdGcn3Device (via AmdEmu): IR vadd f32 -----------------------------

let private testAmdDeviceIrVaddF32 () : Result<unit, string> =
    let k = IrKernels.pointwiseBinary F32 BinOp.Add 64
    use dev = new AmdGcn3Device(AmdEmuTransport()) :> IGpuDevice
    match dev.CreateShaderModule { Source = IrKernel k; Label = "vadd_f32" } with
    | Error e -> Error (sprintf "shader: %s" e)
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
    | Error e -> Error (sprintf "pipe: %s" e)
    | Ok pipe ->
    let n = 64
    let byteLen = uint64 (n * 4)
    let su = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
    let ba = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "a" }
    let bb = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "b" }
    let bc = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "c" }
    let a = Array.init n (fun i -> float32 i * 1.25f + 0.5f)
    let b = Array.init n (fun i -> float32 (n - i) * -0.5f + 4.0f)
    dev.WriteBuffer(ba, 0UL, floatsToBytes a)
    dev.WriteBuffer(bb, 0UL, floatsToBytes b)
    let bg = dev.CreateBindGroup {
        Layout = bgl; Label = "bg"
        Entries = [|
            { Binding = 0u; Resource = BufferBinding(ba, 0UL, byteLen) }
            { Binding = 1u; Resource = BufferBinding(bb, 0UL, byteLen) }
            { Binding = 2u; Resource = BufferBinding(bc, 0UL, byteLen) }
        |]
    }
    let enc = dev.CreateCommandEncoder()
    let pass = enc.BeginComputePass("vadd_f32")
    pass.SetPipeline pipe
    pass.SetBindGroup(0u, bg)
    pass.DispatchWorkgroups(1u, 1u, 1u)
    pass.End()
    let f = dev.Submit [| enc.Finish() |]
    dev.WaitFence(f, UInt64.MaxValue) |> ignore
    let outBs = Array.zeroCreate<byte> (n * 4)
    dev.ReadBuffer(bc, 0UL, outBs)
    let got = bytesToFloats outBs
    let mutable err = Option.None
    for i in 0 .. n - 1 do
        let exp = a.[i] + b.[i]
        if err.IsNone && abs (got.[i] - exp) > 1e-5f then
            err <- Some (sprintf "amd vadd_f32[%d]: expected %g got %g" i exp got.[i])
    match err with Some e -> Error e | Option.None -> Ok ()

// --- 4. AmdGcn3Device (via AmdEmu): WGSL pointwise mul i32 ------------------

let private testAmdDeviceWgslMulI32 () : Result<unit, string> =
    let src = """
@group(0) @binding(0) var<storage, read> a: array<i32>;
@group(0) @binding(1) var<storage, read> b: array<i32>;
@group(0) @binding(2) var<storage, read_write> c: array<i32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    c[lid.x] = a[lid.x] * b[lid.x];
}
"""
    match Gpu.Wgsl.compileEntryPoint (Some "main") Option.None src with
    | Error e -> Error (sprintf "wgsl: %s" e)
    | Ok ep ->
    use dev = new AmdGcn3Device(AmdEmuTransport()) :> IGpuDevice
    match dev.CreateShaderModule { Source = IrKernel ep.Kernel; Label = "wgsl_mul" } with
    | Error e -> Error (sprintf "shader: %s" e)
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
    | Error e -> Error (sprintf "pipe: %s" e)
    | Ok pipe ->
    let n = 64
    let byteLen = uint64 (n * 4)
    let su = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
    let ba = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "a" }
    let bb = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "b" }
    let bc = dev.CreateBuffer { Size = byteLen; Usage = su; Label = "c" }
    let a = Array.init n (fun i -> i + 2)
    let b = Array.init n (fun i -> i * 3 + 7)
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
    let pass = enc.BeginComputePass("wgsl_mul")
    pass.SetPipeline pipe
    pass.SetBindGroup(0u, bg)
    pass.DispatchWorkgroups(1u, 1u, 1u)
    pass.End()
    let f = dev.Submit [| enc.Finish() |]
    dev.WaitFence(f, UInt64.MaxValue) |> ignore
    let outBs = Array.zeroCreate<byte> (n * 4)
    dev.ReadBuffer(bc, 0UL, outBs)
    let got = bytesToInts outBs
    let mutable err = Option.None
    for i in 0 .. n - 1 do
        let exp = a.[i] * b.[i]
        if err.IsNone && got.[i] <> exp then
            err <- Some (sprintf "amd wgsl mul[%d]: expected %d got %d" i exp got.[i])
    match err with Some e -> Error e | Option.None -> Ok ()

let tests : (string * (unit -> Result<unit, string>)) list = [
    "hw_intel_gen12_ir_vadd_i32", testIntelDeviceIrVadd
    "hw_intel_gen12_wgsl_saxpy_ubo", testIntelDeviceWgslSaxpyUbo
    "hw_amd_gcn3_ir_vadd_f32", testAmdDeviceIrVaddF32
    "hw_amd_gcn3_wgsl_mul_i32", testAmdDeviceWgslMulI32
]
