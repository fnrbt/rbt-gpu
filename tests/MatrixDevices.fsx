// dotnet fsi tests/MatrixDevices.fsx [--rdna]     (--rdna needs LLVM 21.1 with the AMDGPU target)
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "../src/Intel/IntelCompat.fs" "../src/Intel/Gen12Types.fs" "../src/Intel/Gen12Tables.fs" "../src/Intel/Gen12Decode.fs"
#load "../src/Intel/Gen9Encode.fs" "../src/Intel/Gen12Print.fs" "../src/Intel/Gen12Encode.fs" "../src/Intel/Gen12Swsb.fs"
#load "../src/Intel/Gen12Math.fs" "../src/Intel/Gen12Emu.fs" "../src/Intel/LegacyEu.fs"
#load "../src/Intel/Gen12Payload.fs" "../src/Intel/Gen12Package.fs" "../src/Backends/IntelBackend.fs"
#load "../src/Backends/AmdGcn3.fs" "../src/Backends/AmdEmu.fs" "../src/Backends/AmdBackend.fs" "../src/Backends/Rdna.fs" "../src/Backends/Nvidia.fs"
#load "../src/Backends/ComputeRaster.fs" "../src/Backends/ShaderRaster.fs" "../src/Backends/HardwareRender.fs" "../src/Backends/HardwareDevices.fs"
#load "../src/Backends/Virgl.fs"

open System
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Hardware
open Gpu.Ir

let ok = function Ok v -> v | Error e -> failwith e
let equal what expected actual =
    if expected <> actual then failwithf "%s: expected %A, got %A" what expected actual

let u,i,f,v2,v3 = Scalar U32,Scalar I32,Scalar F32,Vec(F32,2),Vec(F32,3)

let build stage buffers emit : Kernel =
    let b = Builder()
    let value make =
        let id = b.Fresh()
        b.Emit(make id)
        id
    emit b value
    { Name="main"; Stage=stage; Inputs=[]; Outputs=[]; Uniforms=[]; Textures=[]; SharedBytes=0
      Buffers=buffers; Body=b.Take(); NextId=b.NextId }

// Binding 3 holds a 32-byte header (three vec2 columns, then a and c), then one
// record per lane (vec3 weights, then d). Binding 9 receives 16 bytes per lane:
// the product, then (a*a + c) + d. The last word is never written.
let kernel =
    let buffers : BufferDecl list = [{ Name="out"; Binding=9; ElementTy=u }; { Name="in"; Binding=3; ElementTy=u }]
    build (Compute(2,1,1)) buffers (fun b value ->
        let constant n = value (fun id -> Instr.Const(id,u,CU32 n))
        let bin t op x y = value (fun id -> Instr.Bin(id,t,op,x,y))
        let load t offset = value (fun id -> Instr.LoadBuffer(id,t,3,offset))
        let lane = value (fun id -> Instr.LoadBuiltin(id,u,Builtin.GlobalInvocationIdX))
        let output = bin u BinOp.Mul lane (constant 16u)
        let columns = [for offset in [0u;8u;16u] -> load v2 (constant offset)]
        let a = load f (constant 24u)
        let c = load f (constant 28u)
        let record = bin u BinOp.Add output (constant 32u)
        let weights = load v3 record
        let d = load f (bin u BinOp.Add record (constant 12u))
        let square = bin f BinOp.Mul a a
        let product = value (fun id -> Instr.MatrixTimesVector(id,v2,columns,weights))
        let partial = bin f BinOp.Add square c
        let sum = bin f BinOp.Add partial d
        b.Emit(Instr.StoreBuffer(9,output,product))
        b.Emit(Instr.StoreBuffer(9,bin u BinOp.Add output (constant 8u),sum))
        b.Emit Instr.Return)

let replaceProduct make (k:Kernel) =
    let replace = function
        | Instr.MatrixTimesVector(id,t,columns,weights) -> make (id,t,columns,weights)
        | other -> other
    { k with Body={ Instrs=List.map replace k.Body.Instrs } }

let pipeline (device:IGpuDevice) (k:Kernel) =
    let layout =
        device.CreateBindGroupLayout {
            Label=""
            Entries=[|for b in k.Buffers ->
                        { Binding=uint32 b.Binding; Visibility=ShaderStage.Compute; Type=StorageBuffer(b.Name <> "out") }|] }
    device.CreateShaderModule { Source=IrBytes(Gpu.IrBinary.encode k); Label="" }
    |> Result.bind (fun shader ->
        device.CreateComputePipeline { BindGroupLayouts=[|layout|]; Shader=shader; EntryPoint="main"; Label="" })
    |> Result.map (fun p -> layout,p)

// --- execution ---------------------------------------------------------------

// a*a = 1 + 2^-11 + 2^-24 rounds to -c, so the ordered sum is exactly d.
// Fusing the multiply adds 2^-24; adding c+d first loses bits of d.
let input =
    let tiny = MathF.ScaleB(1f,-25)
    [| 1.5f; -2f;   -3f; 0.5f;   4f; 7f;   1f+MathF.ScaleB(1f,-12); -(1f+MathF.ScaleB(1f,-11))
       2f; -1f; 0.5f; tiny
       -4f; 3f; 0.25f; -tiny
       0.5f; -6f; -2f; 3f*tiny
       -1f; -2f; 3f; -3f*tiny |]
    |> Array.collect BitConverter.GetBytes

let untouched = 0xcafef00du
let expected =
    [| for x,y,sum in [8f,-1f,0x33000000u; -14f,11.25f,0xb3000000u; 10.75f,-18f,0x33c00000u; 16.5f,22f,0xb3c00000u] do
           yield! [|BitConverter.SingleToUInt32Bits x; BitConverter.SingleToUInt32Bits y; sum; untouched|] |]

let execute (device:IGpuDevice) =
    use d = device
    let layout,compute = pipeline d kernel |> ok
    let upload (bytes:byte[]) =
        let b = d.CreateBuffer { Size=uint64 bytes.Length; Usage=BufferUsage.Storage ||| BufferUsage.CopyDst; Label="" }
        d.WriteBuffer(b,0UL,bytes)
        b
    let source = upload input
    let target = Array.create expected.Length untouched |> Array.collect BitConverter.GetBytes |> upload
    let group =
        d.CreateBindGroup {
            Layout=layout; Label=""
            Entries=[|{ Binding=3u; Resource=BufferBinding(source,0UL,uint64 input.Length) }
                      { Binding=9u; Resource=BufferBinding(target,0UL,uint64 (4*expected.Length)) }|] }
    let encoder = d.CreateCommandEncoder()
    let pass = encoder.BeginComputePass ""
    pass.SetPipeline compute
    pass.SetBindGroup(0u,group)
    pass.DispatchWorkgroups(2u,1u,1u)
    pass.End()
    let fence = d.Submit [|encoder.Finish()|]
    if not (d.WaitFence(fence,5_000_000_000UL)) then failwithf "%s timeout" d.DeviceName
    let bytes = Array.zeroCreate (4*expected.Length)
    d.ReadBuffer(target,0UL,bytes)
    equal d.DeviceName expected (Array.init expected.Length (fun n -> BitConverter.ToUInt32(bytes,4*n)))
    printfn "%s: 2x3 products and ordered arithmetic matched on 4 lanes" d.DeviceName

execute (SoftwareDevice.create () |> ok)
execute (new IntelGen12Device(Gen12EmuTransport(true)))

// --- limits and validation ---------------------------------------------------

let softwareModule source =
    use d = SoftwareDevice.create () |> ok
    d.CreateShaderModule { Source=source; Label="" } |> Result.map ignore

// The last permitted NextId is fine by itself, but leaves no room for lowering.
let full = { kernel with NextId=1_000_000 }
let withoutProduct = full |> replaceProduct (fun (id,t,_,_) -> Instr.Const(id,t,CVec [CF32 0f;CF32 0f]))
softwareModule (IrBytes(Gpu.IrBinary.encode withoutProduct)) |> ok
equal "lowering past the register limit" true (softwareModule (IrBytes(Gpu.IrBinary.encode full)) |> Result.isError)

let compilers : (string * (Kernel -> Result<unit,string>)) list =
    [ "Software",(fun k -> softwareModule (IrKernel k))
      "Intel",(Gpu.IntelBackend.compileKernel >> Result.map ignore)
      "Virgl",(Gpu.Virgl.emitTgsiWithInfo >> Result.map ignore)
      "NVIDIA",(Gpu.Nvidia.compile Gpu.Nvidia.Sm80 >> Result.map ignore)
      "RDNA",(Gpu.Rdna.compile Gpu.Rdna.Gfx1030 >> Result.map ignore) ]

let malformed =
    [ "two columns, three weights",(fun (id,t,columns,weights) -> Instr.MatrixTimesVector(id,t,List.take 2 columns,weights))
      "one column",(fun (id,t,columns,weights) -> Instr.MatrixTimesVector(id,t,List.take 1 columns,weights))
      "two-row columns, three-row result",(fun (id,_,columns,weights) -> Instr.MatrixTimesVector(id,v3,columns,weights))
      "integer result",(fun (id,_,columns,weights) -> Instr.MatrixTimesVector(id,Vec(I32,2),columns,weights))
      "mismatched column",(fun (id,t,columns,weights) -> Instr.MatrixTimesVector(id,t,List.take 2 columns @ [weights],weights)) ]

for shape,make in malformed do
    let bad = replaceProduct make kernel
    let reason = match Validate.kernel bad with Error e -> e | Ok () -> failwithf "IR accepted %s" shape
    for name,compile in compilers do
        match compile bad with
        // Require the IR diagnosis: a missing LLVM must not count as a rejection.
        | Error e when e.Contains reason -> ()
        | other -> failwithf "%s, %s: expected rejection for %A, got %A" name shape reason other

// --- binding contracts -------------------------------------------------------

let nvidia = Gpu.Nvidia.compile Gpu.Nvidia.Sm80 kernel |> ok
equal "NVIDIA parameters" [Gpu.Nvidia.Storage 3; Gpu.Nvidia.Storage 9] nvidia.Resources
equal "NVIDIA block size" (2,1,1) nvidia.LocalSize

// Mapping only: executing the shader needs a VirGL host.
let virgl = Gpu.Virgl.emitTgsiWithInfo kernel |> ok
equal "Virgl buffer slots" (Map.ofList [3,0; 9,1]) virgl.BufferMap
equal "Virgl stage" (Compute(2,1,1)) virgl.Stage

if Array.contains "--rdna" fsi.CommandLineArgs then
    let rdna = Gpu.Rdna.compile Gpu.Rdna.Gfx1030 kernel |> ok
    equal "RDNA arguments" [|Gpu.Rdna.Storage 3; Gpu.Rdna.Storage 9|] rdna.Arguments
    equal "RDNA group size" (2,1,1) rdna.LocalSize
    printfn "RDNA: compiled for %A" rdna.Target
else printfn "RDNA: valid compile skipped (pass --rdna)"

// --- legacy GCN --------------------------------------------------------------

// GCN accepts only out[i] = x[i] op y[i]. The two kernels differ in what they store.
let pointwise storeProduct =
    let buffers : BufferDecl list = [for name,binding in ["x",0; "y",1; "out",2] -> { Name=name; Binding=binding; ElementTy=f }]
    build (Compute(64,1,1)) buffers (fun b value ->
        let lane = value (fun id -> Instr.LoadBuiltin(id,i,Builtin.WorkitemIdX))
        let four = value (fun id -> Instr.Const(id,i,CI32 4))
        let offset = value (fun id -> Instr.Bin(id,i,BinOp.Mul,lane,four))
        let x = value (fun id -> Instr.LoadBuffer(id,f,0,offset))
        let y = value (fun id -> Instr.LoadBuffer(id,f,1,offset))
        let result =
            if storeProduct then
                let xy = value (fun id -> Instr.Compose(id,v2,[x;y]))
                let yx = value (fun id -> Instr.Compose(id,v2,[y;x]))
                let product = value (fun id -> Instr.MatrixTimesVector(id,v2,[xy;yx],xy))
                value (fun id -> Instr.Extract(id,f,product,1))
            else value (fun id -> Instr.Bin(id,f,BinOp.Add,x,y))
        b.Emit(Instr.StoreBuffer(2,offset,result))
        b.Emit Instr.Return)

let gcn () =
    use d = new AmdGcnDevice(Gpu.AmdGcn3.Target.Gcn3,AmdEmuTransport()) :> IGpuDevice
    pipeline d (pointwise false) |> ok |> ignore
    let live = pointwise true
    equal "GCN product is valid IR" (Ok ()) (Validate.kernel live)
    equal "GCN rejects a live product" true (pipeline d live |> Result.isError)
gcn ()

printfn "Matrix products: limits, invalid shapes and backend contracts passed"
