// VIRGL_REQUIRE_RENDERER=<part of the GPU's GL_RENDERER> dotnet fsi tests/MatrixDevicesVirgl.fsx
// Every MatrixTimesVector shape, rendered by libvirglrenderer and read back exactly.
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Backends/Virgl.fs" "../src/Backends/VirglDevice.fs" "../src/Backends/VirglGpu1.fs" "VirglFrontendHost.fsx"

open System
open Gpu.Ir
open Rbt.Gpu.Device

let ok = function Ok x -> x | Error e -> failwith e
let vec4 = Vec(F32,4)

// Products over the first 2, 3 or 4 columns are all integers in 1..254, distinct
// between rows and different from the transposed product.
let columns =
    [| [|   9f;   14f; 21f;    27f |]
       [|   5f;   -3f;  7f;    -6f |]
       [| -11.5f; 6.5f; 13f; -20.5f |]
       [|  -3f;    4f;  2f;     5f |] |]
let directWeights = [| 8f; -4f;  2f; -8f |]
let nestedWeights = [| 6f;  4f; -2f; 12f |]
/// Fills every input lane outside the tested shape.
let poison = 99f
/// Bytes for color channels beyond the last row, by channel.
let pad = [| 0uy; 0uy; 17uy; 34uy |]

let expected rows cols (weights:single[]) =
    Array.init 4 (fun r ->
        if r >= rows then pad[r]
        else
            let mutable sum = 0f
            for c in 0..cols-1 do sum <- sum + columns[c][r] * weights[c]
            if sum <> MathF.Round sum || sum < 1f || sum > 254f then failwithf "bad fixture: row %d is %g" r sum
            byte sum)

let kernel name stage inputs outputs body nextId =
    { Name=name; Stage=stage; Uniforms=[]; Buffers=[]; Textures=[]; SharedBytes=0; NextId=nextId; Body=body
      Inputs=[for i in 0..inputs-1 -> ({Index=i;Ty=vec4;Name=sprintf "in%d" i}:InputDecl)]
      Outputs=[for i in 0..outputs-1 -> ({Index=i;Ty=vec4;Name=sprintf "out%d" i}:OutputDecl)] }

/// Position, then four columns and two weight vectors passed through as varyings 0..5.
let vertexKernel =
    let b = Builder()
    for i in 0..6 do
        let v = b.Fresh()
        b.Emit(Instr.LoadInput(v,vec4,i))
        b.Emit(if i = 0 then Instr.StoreBuiltin(Builtin.Position,v) else Instr.StoreOutput(i-1,v))
    kernel "matrix_vs" Stage.Vertex 7 6 (b.Take()) b.NextId

/// Computes one product at the top level and one inside if/loop/if, then shows either.
/// The direct product stays live across the nested one.
let fragmentKernel rows cols showNested =
    let b = Builder()
    let def make =
        let v = b.Fresh()
        b.Emit(make v)
        v
    let f32 x = def (fun v -> Instr.Const(v,Scalar F32,CF32 x))
    let ty = Vec(F32,rows)
    // Loads narrower than the varying leave poison in the unused register lanes.
    let cs = [for c in 0..cols-1 -> def (fun v -> Instr.LoadInput(v,ty,c))]
    let weights slot = def (fun v -> Instr.LoadInput(v,Vec(F32,cols),slot))
    let w0,w1 = weights 4,weights 5
    let direct = def (fun v -> Instr.MatrixTimesVector(v,ty,cs,w0))
    let slot = def (fun v -> Instr.AllocLocal(v,ty))
    b.Emit(Instr.StoreLocal(slot,direct))
    let zero = f32 0f
    let first = def (fun v -> Instr.Extract(v,Scalar F32,w1,0))
    let positive = def (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Gt,first,zero))
    let before = b.Take().Instrs

    let nested = def (fun v -> Instr.MatrixTimesVector(v,ty,cs,w1))
    b.Emit(Instr.StoreLocal(slot,nested))
    b.Emit Instr.Break
    let inner = Instr.If(positive,b.Take(),{Instrs=[]})
    // Reached only if the inner Break fails to leave the loop.
    let loop = Instr.Loop {Instrs=[inner; Instr.StoreLocal(slot,direct); Instr.Break]}
    b.Emit(Instr.If(positive,{Instrs=[loop]},{Instrs=[]}))

    let local = def (fun v -> Instr.LoadLocal(v,ty,slot))
    let scale = def (fun v -> Instr.Const(v,ty,CVec(List.replicate rows (CF32 255f))))
    let shown = if showNested then local else direct
    let scaled = def (fun v -> Instr.Bin(v,ty,BinOp.Div,shown,scale))
    let lanes =
        [for r in 0..3 ->
            if r < rows then def (fun v -> Instr.Extract(v,Scalar F32,scaled,r))
            else f32 (single (pad[r]) / 255f)]
    let color = def (fun v -> Instr.Compose(v,vec4,lanes))
    b.Emit(Instr.StoreOutput(0,color))
    kernel "matrix_fs" Stage.Fragment 6 1 {Instrs=before @ b.Take().Instrs} b.NextId

let vertices rows cols =
    let keep n (lanes:single[]) = Array.init 4 (fun i -> if i < n then lanes[i] else poison)
    let varyings =
        [|for c in 0..3 do yield! keep (if c < cols then rows else 0) (columns[c])
          yield! keep cols directWeights
          yield! keep cols nestedWeights|]
    [|for x,y in [-1f,-1f; 3f,-1f; -1f,3f] do
          yield! [|x;y;0f;1f|]
          yield! varyings|]

let draw (d:IGpuDevice) rows cols showNested =
    let shader k = d.CreateShaderModule { Source=IrBytes(Gpu.IrBinary.encode k); Label=k.Name } |> ok
    let pipeline = d.CreateRenderPipeline {
        Label="matrix"; VertexShader=shader vertexKernel; VertexEntryPoint="main"
        FragmentShader=Some (shader (fragmentKernel rows cols showNested)); FragmentEntryPoint="main"
        BindGroupLayouts=[||]; DepthStencil=Option.None
        Primitive={Topology=TriangleList;FrontFace=CCW;CullMode=CullMode.None}
        Targets=[|{Format=RGBA8Unorm;WriteMask=ColorWriteMask.All;Blend=Option.None}|]
        VertexBuffers=[|{ArrayStride=112UL;StepMode=VertexStepMode.Vertex;Attributes=[|
                            for i in 0..6 -> {Format=Float32x4;Offset=uint64 (16*i);ShaderLocation=uint32 i}|]}|] } |> ok
    let data = vertices rows cols |> Array.collect BitConverter.GetBytes
    let vertexBuffer = d.CreateBuffer { Size=uint64 data.Length; Usage=BufferUsage.Vertex ||| BufferUsage.CopyDst; Label="vertices" }
    d.WriteBuffer(vertexBuffer,0UL,data)
    let target = d.CreateTexture { Width=4u; Height=4u; DepthOrArrayLayers=1u; MipLevelCount=1u; Dimension=D2
                                   Format=RGBA8Unorm; Usage=TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label="color" }
    let view = d.CreateTextureView(target,{ Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
    let readback = d.CreateBuffer { Size=64UL; Usage=BufferUsage.CopyDst; Label="readback" }
    let enc = d.CreateCommandEncoder()
    let pass = enc.BeginRenderPass {
        Label="matrix"; DepthStencilAttachment=Option.None
        ColorAttachments=[|{View=view;LoadOp=Clear;StoreOp=Store;ClearValue={R=1f;G=0f;B=1f;A=0f}}|] }
    pass.SetPipeline pipeline
    pass.SetVertexBuffer(0u,vertexBuffer,0UL)
    pass.Draw(3u,1u,0u,0u)
    pass.End()
    enc.CopyTextureToBuffer(target,0u,0u,4u,4u,readback,0UL,16u)
    if not (d.WaitFence(d.Submit [|enc.Finish()|],5_000_000_000UL)) then failwith "VirGL timeout"
    let pixels = Array.zeroCreate<byte> 64
    d.ReadBuffer(readback,0UL,pixels)
    pixels

let mutable submissions = 0

let run () =
    use d = VirglFrontendHost.device (fun _ _ -> submissions <- submissions + 1)
    for rows in 2..4 do
        for cols in 2..4 do
            for showNested in [false;true] do
                let label = sprintf "%d rows x %d columns, %s" rows cols (if showNested then "nested" else "direct")
                let wanted = expected rows cols (if showNested then nestedWeights else directWeights)
                let previous = submissions
                let pixels = draw d rows cols showNested
                if submissions = previous then failwithf "%s: nothing reached virglrenderer" label
                pixels |> Array.chunkBySize 4 |> Array.iteri (fun i actual ->
                    if actual <> wanted then failwithf "%s pixel (%d,%d): expected %A got %A" label (i%4) (i/4) wanted actual)
    printfn "VirGL MatrixTimesVector: 9 shapes, direct and nested, matched exactly"

run ()
