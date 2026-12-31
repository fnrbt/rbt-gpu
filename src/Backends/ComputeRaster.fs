/// Offscreen triangle rendering on compute-only devices, separate from IGpuRenderPass.
module Rbt.Gpu.ComputeRaster

open System
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Device

/// Homogeneous clip coordinates and linear RGBA. Positions need not be pre-clipped.
[<Struct>]
type Vertex = { X: single; Y: single; Z: single; W: single; Color: Color4 }

[<Literal>]
let private groupSize = 64
[<Literal>]
let private vertexBytes = 32
[<Literal>]
let private pixelBytes = 20

/// One invocation owns a pixel for the whole triangle list; no inter-thread
/// barriers or depth atomics. Bindings: 0 = alternating vec4 position/color,
/// 1 = interleaved scalar f32 R,G,B,A,depth. Dispatch ceil(width*height/64),1,1.
let kernel width height vertexCount =
    if width <= 0 || height <= 0 || int64 width * int64 height > int64 (maxArrayLength / pixelBytes) then
        invalidArg "width" "Raster dimensions must be positive and fit the readback buffer"
    if vertexCount < 0 || vertexCount % 3 <> 0 || vertexCount > maxArrayLength / vertexBytes then
        invalidArg "vertexCount" "Expected a triangle list fitting one vertex buffer"
    let mutable nextId = 0
    let mutable code = ResizeArray<Instr>()
    let block f =
        let parent = code
        code <- ResizeArray()
        f ()
        let result = { Instrs = List.ofSeq code }
        code <- parent
        result
    let emit make =
        let id = nextId
        nextId <- id + 1
        code.Add(make id)
        id
    let branch condition f = code.Add(Instr.If(condition, block f, { Instrs = [] }))
    let i, s, v4 = Scalar I32, Scalar F32, Vec(F32, 4)
    let intVal n = emit (fun v -> Instr.Const(v, i, CI32 n))
    let floatVal x = emit (fun v -> Instr.Const(v, s, CF32 x))
    let bin t op x y = emit (fun v -> Instr.Bin(v, t, op, x, y))
    let cmp = bin (Scalar Bool)
    let both = cmp BinOp.And
    let either = cmp BinOp.Or
    let add = bin s BinOp.Add
    let sub = bin s BinOp.Sub
    let mul = bin s BinOp.Mul
    let divide = bin s BinOp.Div
    let offset x n = bin i BinOp.Add x (intVal n)
    let extract vec n = emit (fun v -> Instr.Extract(v, s, vec, n))
    let load4 off = emit (fun v -> Instr.LoadBuffer(v, v4, 0, off))
    let local t = emit (fun v -> Instr.AllocLocal(v, t))
    let read t slot = emit (fun v -> Instr.LoadLocal(v, t, slot))
    let store slot value = code.Add(Instr.StoreLocal(slot, value))

    let cursor, depth, color = local i, local s, local v4
    let id = emit (fun v -> Instr.LoadBuiltin(v, i, Builtin.GlobalInvocationIdX))
    branch (cmp BinOp.Lt id (intVal (width * height))) (fun () ->
        let zero, one = floatVal 0.f, floatVal 1.f
        store depth one
        store color (emit (fun v -> Instr.Compose(v, v4, [zero; zero; zero; zero])))
        if vertexCount > 0 then
            let w = intVal width
            let row = bin i BinOp.Div id w
            let col = bin i BinOp.Sub id (bin i BinOp.Mul row w)
            let ndc pos size =
                let coord = emit (fun v -> Instr.Un(v, s, UnOp.IToF, pos))
                mul (add coord (floatVal 0.5f)) (floatVal (2.f / single size))
            let x = sub (ndc col width) one
            let y = sub one (ndc row height)
            store cursor (intVal 0)
            let triangle () =
                let start = read i cursor
                branch (cmp BinOp.Ge start (intVal (vertexCount * vertexBytes))) (fun () -> code.Add Instr.Break)
                let position off =
                    let p = load4 off
                    extract p 0, extract p 1, extract p 2, extract p 3
                let a = position start
                let b = position (offset start vertexBytes)
                let c = position (offset start (2 * vertexBytes))
                // Homogeneous edge planes: cross((X,Y,W)j, (X,Y,W)k).
                // No per-vertex divide; eye-plane crossings retain the visible part.
                let edge (u,v,_,w) (p,q,_,r) =
                    sub (mul v r) (mul w q), sub (mul w p) (mul u r), sub (mul u q) (mul v p)
                let eval (u,v,w) p q r = add (add (mul u p) (mul v q)) (mul w r)
                let bc = edge b c
                let ax,ay,az,aw = a
                let _,_,bz,_ = b
                let _,_,cz,_ = c
                let det = eval bc ax ay aw
                let sign = emit (fun v -> Instr.Select(v, s, cmp BinOp.Lt det zero, floatVal -1.f, one))
                let weight ((u,v,_) as plane) =
                    let e = mul sign (eval plane x y one)
                    // Top-left tie break in Y-up coordinates, for either winding.
                    let dx,negDy = mul sign v, mul sign u
                    let inclusive = either (cmp BinOp.Gt negDy zero) (both (cmp BinOp.Eq negDy zero) (cmp BinOp.Lt dx zero))
                    e, either (cmp BinOp.Gt e zero) (both (cmp BinOp.Eq e zero) inclusive)
                let wa,insideA = weight bc
                let wb,insideB = weight (edge c a)
                let wc,insideC = weight (edge a b)
                let area = mul sign det
                let inside = both (both insideA insideB) (both insideC (cmp BinOp.Gt area zero))
                branch inside (fun () ->
                    // The clip-space weights sum to 1 after normalization. Their
                    // weighted W before normalization is area, so Z/W uses area.
                    let z = divide (eval (wa,wb,wc) az bz cz) area
                    branch (both (cmp BinOp.Ge z zero) (cmp BinOp.Lt z (read s depth))) (fun () ->
                        store depth z
                        let inv = divide one (add (add wa wb) wc)
                        let weighted n weight =
                            let scale = mul weight inv
                            let rgba = load4 (offset start (n * vertexBytes + 16))
                            let broadcast = emit (fun v -> Instr.Compose(v, v4, [scale; scale; scale; scale]))
                            bin v4 BinOp.Mul rgba broadcast
                        let sum = bin v4 BinOp.Add (weighted 0 wa) (weighted 1 wb)
                        store color (bin v4 BinOp.Add sum (weighted 2 wc))))
                store cursor (offset start (3 * vertexBytes))
            code.Add(Instr.Loop(block triangle))
        let pixel = bin i BinOp.Mul id (intVal pixelBytes)
        let rgba = read v4 color
        for channel = 0 to 3 do
            code.Add(Instr.StoreBuffer(1, offset pixel (channel * 4), extract rgba channel))
        code.Add(Instr.StoreBuffer(1, offset pixel 16, read s depth)))
    code.Add Instr.Return
    { Name = "main"; Stage = Compute(groupSize, 1, 1); Inputs = []; Outputs = []; Uniforms = []; Textures = []
      Buffers = [ { Binding = 0; Name = "vertices"; ElementTy = v4 }
                  { Binding = 1; Name = "pixels"; ElementTy = s } ]
      SharedBytes = 0; NextId = nextId; Body = { Instrs = List.ofSeq code } }

let private require = function Ok handle -> handle | Error message -> invalidOp message

/// Synchronous, two-sided, single-sample triangle list. WebGPU clip volume
/// (-W <= X,Y <= W, 0 <= Z <= W), +Y up, pixel centers, top-left fill,
/// perspective-correct linear RGBA, strict less depth. Clears to transparent
/// black and depth 1. No blending, texture sampling, or programmable stages.
/// Returns top-down rows of 20-byte pixels: native float32 R,G,B,A,depth.
/// Requires storage buffers, 64-wide workgroups and sufficient device limits.
let render (device: IGpuDevice) width height (vertices: Vertex[]) =
    let program = kernel width height vertices.Length
    let size = width * height * pixelBytes
    let inputSize = max vertexBytes (vertices.Length * vertexBytes)
    let mutable shaderOpt : GpuShaderModule option = Option.None
    let mutable layoutOpt : GpuBindGroupLayout option = Option.None
    let mutable pipelineOpt : GpuComputePipeline option = Option.None
    let mutable inputOpt : GpuBuffer option = Option.None
    let mutable outputOpt : GpuBuffer option = Option.None
    let mutable groupOpt : GpuBindGroup option = Option.None
    try
        let shader = device.CreateShaderModule { Source = IrKernel program; Label = "triangle raster" } |> require
        shaderOpt <- Some shader
        let binding n readOnly = { Binding = n; Visibility = ShaderStage.Compute; Type = StorageBuffer readOnly }
        let layout = device.CreateBindGroupLayout { Label = "triangle raster"; Entries = [| binding 0u true; binding 1u false |] }
        layoutOpt <- Some layout
        let pipeline = device.CreateComputePipeline {
            Label = "triangle raster"; Shader = shader; EntryPoint = program.Name; BindGroupLayouts = [|layout|] } |> require
        pipelineOpt <- Some pipeline
        let buffer label bytes usage = device.CreateBuffer { Label = label; Size = uint64 bytes; Usage = BufferUsage.Storage ||| usage }
        let input = buffer "vertices" inputSize BufferUsage.CopyDst
        inputOpt <- Some input
        let output = buffer "pixels" size BufferUsage.CopySrc
        outputOpt <- Some output
        if vertices.Length > 0 then
            let bytes = Array.zeroCreate<byte> inputSize
            for n = 0 to vertices.Length - 1 do
                let v = vertices[n]
                let p = n * 32
                writeF32LE bytes p v.X
                writeF32LE bytes (p + 4) v.Y
                writeF32LE bytes (p + 8) v.Z
                writeF32LE bytes (p + 12) v.W
                writeF32LE bytes (p + 16) v.Color.R
                writeF32LE bytes (p + 20) v.Color.G
                writeF32LE bytes (p + 24) v.Color.B
                writeF32LE bytes (p + 28) v.Color.A
            device.WriteBuffer(input, 0UL, bytes)
        let entry n buf bytes = { Binding = n; Resource = BufferBinding(buf, 0UL, uint64 bytes) }
        let group = device.CreateBindGroup {
            Label = "triangle raster"; Layout = layout; Entries = [| entry 0u input inputSize; entry 1u output size |] }
        groupOpt <- Some group
        let encoder = device.CreateCommandEncoder()
        let pass = encoder.BeginComputePass "triangle raster"
        pass.SetPipeline pipeline
        pass.SetBindGroup(0u, group)
        pass.DispatchWorkgroups(uint32 ((width * height + groupSize - 1) / groupSize), 1u, 1u)
        pass.End()
        let fence = device.Submit [| encoder.Finish() |]
        if not (device.WaitFence(fence, UInt64.MaxValue)) then
            device.WaitIdle()
            invalidOp "Triangle raster did not complete"
        let result = Array.zeroCreate<byte> size
        device.ReadBuffer(output, 0UL, result)
        result
    finally
        groupOpt |> Option.iter device.DestroyBindGroup
        outputOpt |> Option.iter device.DestroyBuffer
        inputOpt |> Option.iter device.DestroyBuffer
        pipelineOpt |> Option.iter device.DestroyComputePipeline
        layoutOpt |> Option.iter device.DestroyBindGroupLayout
        shaderOpt |> Option.iter device.DestroyShaderModule
