// Build src/Gles3, src/Software, src/Render and src/Backends (Debug) first, then:
// dotnet fsi tests/RenderFrontends.fsx
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#r "../src/Frontends/bin/Debug/net10.0/Rbt.Gpu.Frontends.dll"
#r "../src/Gles3/bin/Debug/net10.0/Rbt.Gpu.Gles3.dll"
#r "../src/Software/bin/Debug/net10.0/Rbt.Gpu.Software.dll"
#r "../src/Render/bin/Debug/net10.0/Rbt.Gpu.Render.dll"
#r "../src/Intel/bin/Debug/net10.0/Rbt.Gpu.Intel.dll"
#r "../src/Backends/bin/Debug/net10.0/Rbt.Gpu.Backends.dll"
#load "RenderFixture.fs" "RenderFrontendsStream.fs" "RenderFrontends.fs"

open System
open Gpu.Ir
open Rbt.Gpu.Device
open Rbt.Gpu.Hardware

let ok = function Ok value -> value | Error message -> failwith message

// --- native compute -------------------------------------------------------------

let groupSize,groups = 64,3
let count = groupSize * groups

/// output[i] = a[i] + b[i], with i the global invocation ID. The GCN compiler
/// accepts only this pointwise shape: 64x1x1, bindings 0 and 1 into 2.
let kernel : Kernel =
    let i32 = Scalar I32
    { Name="vadd"; Stage=Stage.Compute(groupSize,1,1); Inputs=[]; Outputs=[]; Uniforms=[]; Textures=[]
      Buffers=[{Binding=0;ElementTy=i32;Name="a"}; {Binding=1;ElementTy=i32;Name="b"}; {Binding=2;ElementTy=i32;Name="output"}]
      SharedBytes=0; NextId=6
      Body={ Instrs=[Instr.LoadBuiltin(0,i32,Builtin.GlobalInvocationIdX)
                     Instr.Const(1,i32,CI32 4)
                     Instr.Bin(2,i32,BinOp.Mul,0,1)
                     Instr.LoadBuffer(3,i32,0,2)
                     Instr.LoadBuffer(4,i32,1,2)
                     Instr.Bin(5,i32,BinOp.Add,3,4)
                     Instr.StoreBuffer(2,2,5)
                     Instr.Return] } }

let compute (d: IGpuDevice) =
    let shader = d.CreateShaderModule {Source=IrKernel kernel; Label=kernel.Name} |> ok
    let layout =
        d.CreateBindGroupLayout
            {Label="compute"; Entries=[|{Binding=0u;Visibility=ShaderStage.Compute;Type=StorageBuffer true}
                                        {Binding=1u;Visibility=ShaderStage.Compute;Type=StorageBuffer true}
                                        {Binding=2u;Visibility=ShaderStage.Compute;Type=StorageBuffer false}|]}
    let pipeline = d.CreateComputePipeline {BindGroupLayouts=[|layout|]; Shader=shader; EntryPoint="main"; Label="compute"} |> ok
    let size = count * 4
    let buffer label usage = d.CreateBuffer {Size=uint64 size; Usage=usage; Label=label}
    let upload label (values: int[]) =
        let bytes = Array.zeroCreate<byte> size
        Buffer.BlockCopy(values, 0, bytes, 0, size)
        let target = buffer label (BufferUsage.Storage ||| BufferUsage.CopyDst)
        d.WriteBuffer(target, 0UL, bytes)
        target
    let left = Array.init count (fun i -> i * 7919 - 500000)
    let right = Array.init count (fun i -> i * i + 1)
    let a,b = upload "a" left,upload "b" right
    let output = buffer "output" (BufferUsage.Storage ||| BufferUsage.CopySrc)
    let readback = buffer "readback" BufferUsage.CopyDst
    let group =
        d.CreateBindGroup
            {Layout=layout; Label="compute"; Entries=[|{Binding=0u;Resource=BufferBinding(a,0UL,uint64 size)}
                                                       {Binding=1u;Resource=BufferBinding(b,0UL,uint64 size)}
                                                       {Binding=2u;Resource=BufferBinding(output,0UL,uint64 size)}|]}
    let encoder = d.CreateCommandEncoder()
    let pass = encoder.BeginComputePass "compute"
    pass.SetPipeline pipeline
    pass.SetBindGroup(0u, group)
    pass.DispatchWorkgroups(uint32 groups, 1u, 1u)
    pass.End()
    encoder.CopyBufferToBuffer(output, 0UL, readback, 0UL, uint64 size)
    let fence = d.Submit [|encoder.Finish()|]
    if not (d.WaitFence(fence, 5_000_000_000UL)) then failwith "compute timed out"
    let result = Array.zeroCreate<byte> size
    d.ReadBuffer(readback, 0UL, result)
    for i in 0..count-1 do
        let actual,expected = BitConverter.ToInt32(result, i*4),left.[i]+right.[i]
        if actual <> expected then failwithf "compute[%d] = %d, expected %d" i actual expected

// --- devices --------------------------------------------------------------------

let gcn target () = new AmdGcnDevice(target, AmdEmuTransport()) :> IGpuDevice

let renderers : (string * (unit -> IGpuDevice)) list =
    [ "Software", fun () -> Rbt.Gpu.Software.SoftwareDevice.create () |> ok
      "Intel Gen8", fun () -> new IntelGen8Device(Gen8EmuTransport()) :> IGpuDevice
      "Intel Gen9", fun () -> new IntelGen9Device(Gen9EmuTransport()) :> IGpuDevice
      "Intel Gen11", fun () -> new IntelGen11Device(Gen11EmuTransport()) :> IGpuDevice
      "Intel Gen12", fun () -> new IntelGen12Device(Gen12EmuTransport(true)) :> IGpuDevice
      "Intel Xe-HPG", fun () -> new IntelXeHpgDevice(XeHpgEmuTransport()) :> IGpuDevice ]

/// AmdGcnDevice rejects graphics.
let computeOnly : (string * (unit -> IGpuDevice)) list =
    [ "AMD GCN3", gcn Gpu.AmdGcn3.Target.Gcn3
      "AMD GCN4", gcn Gpu.AmdGcn3.Target.Gcn4
      "AMD GCN5", gcn Gpu.AmdGcn3.Target.Gcn5 ]

// Every case gets a fresh device. All cases run, so one failure cannot hide another.
let failures = ResizeArray<string>()
let check name label (create: unit -> IGpuDevice) (fixture: IGpuDevice -> unit) =
    try
        RenderFrontendsStream.run (create ()) fixture
        printfn "PASS: %s %s" name label
    with error ->
        failures.Add(name + " " + label)
        eprintfn "FAIL: %s %s: %O" name label error

for name,create in renderers do
    check name "GLES" create RenderFrontends.runGles
    check name "native render" create RenderFixture.run
for name,create in renderers @ computeOnly do
    check name "native compute" create compute

if failures.Count > 0 then
    eprintfn "%d failed: %s" failures.Count (String.Join(", ", failures))
    exit 1
