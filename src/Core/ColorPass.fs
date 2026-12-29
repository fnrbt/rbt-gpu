module Rbt.Gpu.ColorPass

open System
open System.Buffers.Binary
open System.Collections.Generic
open Gpu.Ir
open Rbt.Gpu.Device

let private word (bytes: byte[]) offset = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset, 4))
let private singleAt bytes offset = BitConverter.Int32BitsToSingle(word bytes offset)

// Validate the entire frame before touching the device. In particular, bound
// record sizes by subtraction before checking vertex counts or taking spans.
let private validate width height (bytes: byte[]) length (bgra: byte[]) =
    if width < 1 || width > 1024 then invalidArg "width" "Invalid target width"
    if height < 1 || height > 1024 then invalidArg "height" "Invalid target height"
    if isNull bgra || bgra.Length <> width * height * 4 then invalidArg "bgra" "Expected a tightly packed BGRA target"
    if isNull bytes || length < 36 || length > 32768 || length > bytes.Length then invalidArg "length" "Invalid frame length"
    if word bytes 0 <> 0x31444752 || word bytes 4 <> width || word bytes 8 <> height || word bytes 12 <> length then
        invalidArg "bytes" "Invalid RGD1 header"
    let mutable offset = 16
    let mutable count = 0
    let mutable draws = false
    while offset < length do
        if count >= 64 || length - offset < 8 then invalidArg "bytes" "Too many records or truncated record header"
        let size = word bytes (offset + 4)
        if size < 8 || size > length - offset then invalidArg "bytes" "Invalid record size"
        match word bytes offset with
        | 1 when size = 20 ->
            let flags = word bytes (offset + 8)
            let z = singleAt bytes (offset + 16)
            if flags < 1 || flags > 3 || (count = 0 && flags <> 3) || not (z >= 0.f && z <= 1.f) then
                invalidArg "bytes" "Invalid clear or missing initial color/depth clear"
        | 2 when count > 0 && size >= 24 ->
            let cull = word bytes (offset + 8)
            let depth = word bytes (offset + 12)
            let write = word bytes (offset + 16)
            let n = word bytes (offset + 20)
            if cull < 1 || cull > 3 || depth < 0 || depth > 8 || write < 0 || write > 1 then
                invalidArg "bytes" "Invalid draw state"
            if n <= 0 || n % 3 <> 0 || (size - 24) % 32 <> 0 || n <> (size - 24) / 32 then
                invalidArg "bytes" "Invalid triangle list"
            for i in offset + 24 .. 4 .. offset + size - 4 do
                if not (Single.IsFinite(singleAt bytes i)) then invalidArg "bytes" "Non-finite vertex component"
            draws <- true
        | _ -> invalidArg "bytes" "Invalid RGD1 record or missing initial clear"
        offset <- offset + size
        count <- count + 1
    draws

let private vec4 = Vec(F32,4)
let private input index name : InputDecl = { Index=index; Ty=vec4; Name=name }
let private vertex : Kernel =
    { Name="main"; Stage=Stage.Vertex; Inputs=[input 0 "position"; input 1 "color"]
      Outputs=[{ Index=0; Ty=vec4; Name="color" }]; Textures=[]; Uniforms=[]; Buffers=[]; SharedBytes=0; NextId=4
      // RGD1 has +Y up. IGpuDevice uses a positive-height viewport with row zero at the top.
      Body={ Instrs=[Instr.LoadInput(0,vec4,0); Instr.LoadInput(1,vec4,1)
                     Instr.Const(2,vec4,CVec [CF32 1.f; CF32 -1.f; CF32 1.f; CF32 1.f])
                     Instr.Bin(3,vec4,BinOp.Mul,0,2); Instr.StoreBuiltin(Builtin.Position,3)
                     Instr.StoreOutput(0,1); Instr.Return] } }
let private fragment : Kernel =
    { vertex with Stage=Stage.Fragment; Inputs=[input 0 "color"]; NextId=1
                  Body={ Instrs=[Instr.LoadInput(0,vec4,0); Instr.StoreOutput(0,0); Instr.Return] } }

let private comparisons = [|Always; Never; Less; Equal; LessEqual; Greater; NotEqual; GreaterEqual; Always|]
let private layout =
    [| { ArrayStride=32UL; StepMode=VertexStepMode.Vertex
         Attributes=[|{ Format=Float32x4; Offset=0UL; ShaderLocation=0u }; { Format=Float32x4; Offset=16UL; ShaderLocation=1u }|] } |]
let private targets = [|{ Format=BGRA8Unorm; Blend=Option.None; WriteMask=ColorWriteMask.All }|]
let private unwrap = function Ok value -> value | Error message -> invalidOp message

/// Execute one self-contained little-endian RGD1 frame, returning top-down BGRA8 pixels.
let render (device: IGpuDevice) (width: int) (height: int) (bytes: byte[]) (length: int) (bgra: byte[]) : unit =
    let draws = validate width height bytes length bgra
    let w,h = uint32 width,uint32 height
    let releases = Stack<unit -> unit>()
    let own destroy handle = releases.Push(fun () -> destroy handle); handle
    let attachment format usage =
        let tex = device.CreateTexture { Width=w; Height=h; DepthOrArrayLayers=1u; MipLevelCount=1u; Dimension=D2
                                         Format=format; Usage=TextureUsage.RenderAttachment ||| usage; Label="RGD1" }
                  |> own device.DestroyTexture
        let view = device.CreateTextureView(tex, { Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
                   |> own device.DestroyTextureView
        tex,view
    let buffer size usage =
        device.CreateBuffer { Size=uint64 size; Usage=usage ||| BufferUsage.CopyDst; Label="RGD1" } |> own device.DestroyBuffer
    let shader kernel = device.CreateShaderModule { Source=IrKernel kernel; Label="RGD1" } |> unwrap |> own device.DestroyShaderModule
    try
        let color,cv = attachment BGRA8Unorm TextureUsage.CopySrc
        let _,dv = attachment Depth32Float TextureUsage.None
        let pixels = buffer bgra.Length BufferUsage.None
        let draw =
            if not draws then ValueNone else
            // Bind offsets into a single upload: Gpu/1 limits resources per submission.
            let vb = buffer length BufferUsage.Vertex
            device.WriteBuffer(vb,0UL,if length = bytes.Length then bytes else bytes.[0..length-1])
            let vs,fs = shader vertex,shader fragment
            let pipelines = Dictionary<int,GpuRenderPipeline>()
            let pipeline cull depth write =
                let key = (cull * 9 + depth) * 2 + write
                match pipelines.TryGetValue key with
                | true,p -> p
                | _ ->
                    let mode = match cull with 2 -> Back | 3 -> Front | _ -> CullMode.None
                    let p = device.CreateRenderPipeline {
                                Label="RGD1"; BindGroupLayouts=[||]; VertexShader=vs; FragmentShader=Some fs
                                VertexEntryPoint="main"; FragmentEntryPoint="main"; VertexBuffers=layout; Targets=targets
                                Primitive={ Topology=TriangleList; FrontFace=CCW; CullMode=mode }
                                DepthStencil=Some { Format=Depth32Float; DepthCompare=comparisons.[depth]; DepthWriteEnabled=write=1 } }
                            |> unwrap |> own device.DestroyRenderPipeline
                    pipelines.Add(key,p)
                    p
            ValueSome(struct(vb,pipeline))
        let enc = device.CreateCommandEncoder()
        let mutable offset = 16
        while offset < length do
            let flags = word bytes (offset + 8)
            let colorWord = word bytes (offset + 12)
            let channel shift = float32 ((colorWord >>> shift) &&& 255) / 255.f
            let clear = { R=channel 16; G=channel 8; B=channel 0; A=channel 24 }
            let load bit = if flags &&& bit <> 0 then Clear else Load
            let pass = enc.BeginRenderPass {
                Label="RGD1"; ColorAttachments=[|{ View=cv; LoadOp=load 1; StoreOp=Store; ClearValue=clear }|]
                DepthStencilAttachment=Some { View=dv; DepthLoadOp=load 2; DepthStoreOp=Store; DepthClearValue=singleAt bytes (offset + 16)
                                              StencilLoadOp=Load; StencilStoreOp=Discard; StencilClearValue=0u } }
            offset <- offset + 20
            while offset < length && word bytes offset = 2 do
                let struct(vb,pipeline) = draw.Value
                let depth = word bytes (offset + 12)
                let write = if depth = 0 then 0 else word bytes (offset + 16)
                pass.SetPipeline(pipeline (word bytes (offset + 8)) depth write)
                pass.SetVertexBuffer(0u,vb,uint64 (offset + 24))
                pass.Draw(uint32 (word bytes (offset + 20)),1u,0u,0u)
                offset <- offset + word bytes (offset + 4)
            pass.End()
        enc.CopyTextureToBuffer(color,0u,0u,w,h,pixels,0UL,w*4u)
        let fence = device.Submit [|enc.Finish()|]
        if not (device.WaitFence(fence,5_000_000_000UL)) then invalidOp "RGD1 submission timed out"
        device.ReadBuffer(pixels,0UL,bgra)
    finally
        while releases.Count > 0 do releases.Pop()()
