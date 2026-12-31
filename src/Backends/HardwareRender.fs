module internal Rbt.Gpu.HardwareRender

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Device

let require condition message = if not condition then invalidOp message

let colorFormat = function RGBA8Unorm | BGRA8Unorm -> true | _ -> false

let packedColor format (color: Color4) =
    let channel value = uint32 (mathFRound (mathFClamp value 0.f 1.f * 255.f))
    let r,b = if format = BGRA8Unorm then color.B,color.R else color.R,color.B
    channel r ||| (channel color.G <<< 8) ||| (channel b <<< 16) ||| (channel color.A <<< 24)

let private attribute = function
    | Float32 -> Scalar F32,4 | Float32x2 -> Vec(F32,2),8 | Float32x3 -> Vec(F32,3),12 | Float32x4 -> Vec(F32,4),16
    | Unorm8x4 -> Vec(F32,4),4
    | VertexFormat.Int32 -> Scalar I32,4 | Int32x2 -> Vec(I32,2),8 | Int32x3 -> Vec(I32,3),12 | Int32x4 -> Vec(I32,4),16
    | VertexFormat.Uint32 -> Scalar U32,4 | Uint32x2 -> Vec(U32,2),8 | Uint32x3 -> Vec(U32,3),12 | Uint32x4 -> Vec(U32,4),16

let validateLayout (layouts: BindGroupLayoutEntry[][]) entry (shader: Kernel) =
    require (String.IsNullOrEmpty entry || entry = "main" || entry = shader.Name) "Unknown shader entry point"
    let stage = match shader.Stage with Stage.Vertex -> ShaderStage.Vertex | Fragment -> ShaderStage.Fragment | Compute _ -> ShaderStage.Compute
    let lookup s b =
        require (s >= 0 && s < layouts.Length && b >= 0) "Invalid descriptor set or binding"
        match layouts[s] |> Array.tryFind (fun e -> e.Binding = uint32 b) with
        | Some e when e.Visibility &&& stage <> ShaderStage.None -> e.Type
        | _ -> invalidOp "Missing or invisible shader binding"
    let check b t = require (lookup 0 b = t) "Binding type mismatch"
    let rec validate (block: Block) =
        for i in block.Instrs do
            match i with
            | Instr.If(_,yes,no) -> validate yes; validate no
            | Instr.Loop body -> validate body
            | Instr.LoadUniform(_,_,s,b) | Instr.LoadUniformOffset(_,_,s,b,_) -> require (lookup s b = UniformBuffer) "Expected uniform buffer"
            | Instr.LoadBuffer(_,_,b,_) ->
                require (stage = ShaderStage.Compute) "Storage buffer reads require compute"
                match lookup 0 b with StorageBuffer _ -> () | _ -> invalidOp "Expected storage buffer"
            | Instr.StoreBuffer(b,_,_) | Instr.AtomicBuffer(_,_,_,b,_,_) ->
                require (stage = ShaderStage.Compute) "Storage buffer writes require compute"
                check b (StorageBuffer false)
            | Instr.LoadImage _ | Instr.StoreImage _ -> invalidOp "Storage images are unsupported"
            | Instr.SampleTexture(_,_,b,_) | Instr.SampleTextureLod(_,_,b,_,_) -> check b CombinedImageSampler
            | Instr.SampleTextureWithSampler(_,_,b,s,_) | Instr.SampleTextureLodWithSampler(_,_,b,s,_,_) -> check b SampledTexture; check s Sampler
            | Instr.SampleCubeWithSampler _ -> invalidOp "Cube textures are unsupported"
            | Instr.TextureSize(_,_,b,_) | Instr.TexelFetch(_,_,b,_,_) ->
                match lookup 0 b with SampledTexture | CombinedImageSampler -> () | _ -> invalidOp "Expected sampled texture"
            | _ -> ()
    validate shader.Body

let renderDescriptor (desc: RenderPipelineDescriptor) layouts (vs: Kernel) (ps: Kernel option) =
    require (vs.Stage = Stage.Vertex) "Expected vertex shader"
    validateLayout layouts desc.VertexEntryPoint vs
    require (desc.Primitive.Topology = TriangleList || desc.Primitive.Topology = TriangleStrip) "Expected triangle list or strip"
    require (desc.Targets.Length <= 1 && (desc.Targets.Length > 0 || desc.DepthStencil.IsSome)) "Expected one color or depth target"
    for t in desc.Targets do require (colorFormat t.Format && uint32 t.WriteMask <= 15u) "Invalid color target"
    desc.DepthStencil |> Option.iter (fun d -> require (d.Format = Depth32Float) "Expected Depth32Float target")
    // DXBC input registers are often float4 even for float2/float3 attributes.
    // ShaderRaster fills missing components with (0,0,0,1) before use.
    let scalarType = function Scalar t | Vec(t, (2 | 3 | 4)) -> t | _ -> invalidOp "Invalid vertex input type"
    let attrs = Dictionary<uint32,Ty>()
    let buffers = desc.VertexBuffers |> Array.map (fun b ->
        require (b.ArrayStride <= uint64 Int32.MaxValue && b.ArrayStride % 4UL = 0UL) "Invalid vertex stride"
        for a in b.Attributes do
            let ty,size = attribute a.Format
            require (a.ShaderLocation <= uint32 Int32.MaxValue && a.Offset <= uint64 (Int32.MaxValue-size) && a.Offset % 4UL = 0UL && dictTryAdd attrs a.ShaderLocation ty) "Invalid vertex attribute"
        { b with Attributes = Array.copy b.Attributes })
    for i in vs.Inputs do
        match attrs.TryGetValue(uint32 i.Index) with
        | true,t when scalarType i.Ty = scalarType t -> ()
        | _ -> invalidOp "Missing or incompatible vertex input"
    match ps with
    | Some f ->
        require (f.Stage = Fragment) "Expected fragment shader"
        validateLayout layouts desc.FragmentEntryPoint f
        for i in f.Inputs do
            require (vs.Outputs |> List.exists (fun o -> o.Index = i.Index && o.Ty = i.Ty)) "Mismatched vertex/fragment interface"
        for o in f.Outputs do
            let color = match o.Ty with Scalar F32 | Vec(F32,(2 | 3 | 4)) -> true | _ -> false
            require (o.Index = 0 && desc.Targets.Length = 1 && color) "Invalid fragment target"
    | Option.None -> require (desc.Targets.Length = 0) "Color pipeline requires fragment shader"
    { desc with VertexBuffers = buffers; Targets = Array.copy desc.Targets; BindGroupLayouts = Array.copy desc.BindGroupLayouts }

let region (t: TextureDescriptor) x y w h =
    require (x <= t.Width && w <= t.Width-x && y <= t.Height && h <= t.Height-y) "Texture region out of range"
    uint64 (y*t.Width+x)*4UL, uint64 t.Width*4UL

let transferRange size offset pitch rowBytes rows =
    let stride = if pitch = 0UL then rowBytes else pitch
    require (stride >= rowBytes && offset <= size) "Invalid transfer offset or pitch"
    if rows > 0u && rowBytes > 0UL then
        require (rowBytes <= size-offset && uint64 (rows-1u) <= (size-offset-rowBytes)/stride) "Transfer out of range"
    stride

// Each invocation copies one aligned dword. The base pointers include the
// region origin; independent pitches preserve both source and destination padding.
let copyKernel (rowBytes: int) rows srcPitch dstPitch =
    let ty = Scalar I32
    let b = Builder()
    let emit make = let value = b.Fresh() in b.Emit(make value); value
    let constant n = emit (fun v -> Instr.Const(v,ty,CI32 n))
    let bin op a c = emit (fun v -> Instr.Bin(v,ty,op,a,c))
    let id = emit (fun v -> Instr.LoadBuiltin(v,ty,Builtin.GlobalInvocationIdX))
    let count = constant (rowBytes/4 * rows)
    let valid = emit (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Lt,id,count))
    let prefix = b.Take()
    let offset = bin BinOp.Mul id (constant 4)
    let padded = rows > 1 && (srcPitch <> rowBytes || dstPitch <> rowBytes)
    let row = if padded then bin BinOp.Div id (constant (rowBytes/4)) else id
    let address pitch =
        if not padded || pitch = rowBytes then offset
        else bin BinOp.Add offset (bin BinOp.Mul row (constant (pitch-rowBytes)))
    let src = address srcPitch
    let data = emit (fun v -> Instr.LoadBuffer(v,ty,0,src))
    b.Emit(Instr.StoreBuffer(1,address dstPitch,data))
    let copy = b.Take()
    { Name = "copy"; Stage = Compute(64,1,1); Inputs = []; Outputs = []; Uniforms = []; Textures = []
      Buffers = [ { Binding = 0; Name = "src"; ElementTy = ty }; { Binding = 1; Name = "dst"; ElementTy = ty } ]
      SharedBytes = 0; NextId = b.NextId; Body = { Instrs = prefix.Instrs @ [Instr.If(valid,copy,{ Instrs = [] }); Instr.Return] } }
