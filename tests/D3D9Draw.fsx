// Shared by the D3D9 device tests. The including script must first reference
// (or load) Rbt.Gpu.Core and load D3D9Fixtures.fsx.
open System
open Rbt.Gpu.Device

let private unwrap label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

// Set 0 bindings of the pixel shaders' s0 texture, s0 sampler and packed float constants.
let private textureBinding = 8u
let private samplerBinding = 136u
let private constantBinding = 153u

let private size = 16

/// Draw a full-screen quad with each VS/PS pair and check every pixel: textured and
/// tinted by the compiled pairs, banded by the predicated one. The caller owns dev.
let run (decode: byte[] -> Result<Gpu.Ir.Kernel, string>) (dev: IGpuDevice) =
    let texture format usage width height =
        let tex = dev.CreateTexture { Label="d3d9"; Width=width; Height=height; DepthOrArrayLayers=1u; MipLevelCount=1u
                                      Dimension=TextureDimension.D2; Format=format; Usage=usage }
        tex, dev.CreateTextureView(tex, { Format=Option.None; BaseMipLevel=0u; MipLevelCount=1u; BaseArrayLayer=0u; ArrayLayerCount=1u })
    let buffer usage (values: float32[]) =
        let bytes = Array.zeroCreate<byte> (values.Length*4)
        Buffer.BlockCopy(values,0,bytes,0,bytes.Length)
        let buf = dev.CreateBuffer { Label="d3d9"; Size=uint64 bytes.Length; Usage=usage ||| BufferUsage.CopyDst }
        dev.WriteBuffer(buf,0UL,bytes)
        buf

    // Every channel differs between texels and in the tint, so swapped
    // components, a missing sample and a missing multiply all change the result.
    let texels = [|[|255uy;64uy;128uy;255uy|]; [|0uy;255uy;192uy;128uy|]|]
    let tint = [|0.5f;1.f;0.25f;0.75f|]
    let expected = texels |> Array.map (Array.map2 (fun (scale: float32) (texel: byte) -> float32 texel*scale) tint)

    let source, sourceView = texture RGBA8Unorm (TextureUsage.TextureBinding ||| TextureUsage.CopyDst) 2u 1u
    dev.WriteTexture(source,Array.concat texels,8u,2u,1u)
    let sampler = dev.CreateSampler { AddressModeU=AddressMode.ClampToEdge; AddressModeV=AddressMode.ClampToEdge; AddressModeW=AddressMode.ClampToEdge
                                      MinFilter=FilterMode.Nearest; MagFilter=FilterMode.Nearest; MipmapFilter=FilterMode.Nearest; MaxAnisotropy=1.f; Compare=Option.None }
    let constants = buffer BufferUsage.Uniform tint
    // float4 position (v0), float4 TEXCOORD0 (v1). The colors vary only along x,
    // so the result does not depend on which way up the target is stored.
    let corner x y = [|x; y; 0.5f; 1.f; (x+1.f)/2.f; (y+1.f)/2.f; 0.f; 1.f|]
    let vertices =
        [|-1.f,-1.f; 1.f,-1.f; 1.f,1.f; -1.f,-1.f; 1.f,1.f; -1.f,1.f|]
        |> Array.collect (fun (x,y) -> corner x y)
        |> buffer BufferUsage.Vertex
    let layout = dev.CreateBindGroupLayout { Label="d3d9"; Entries=[| for binding,ty in [textureBinding,SampledTexture; samplerBinding,Sampler; constantBinding,UniformBuffer] ->
                                                                          { Binding=binding; Type=ty; Visibility=ShaderStage.Fragment } |] }
    let bindGroup view state =
        dev.CreateBindGroup { Label="d3d9"; Layout=layout
                              Entries=[|{ Binding=textureBinding; Resource=TextureViewBinding view }
                                        { Binding=samplerBinding; Resource=SamplerBinding state }
                                        { Binding=constantBinding; Resource=BufferBinding(constants,0UL,16UL) }|] }

    let renderWith group name vsBlob psBlob =
        let shader stage blob =
            let label = sprintf "%s %s" name stage
            let kernel = decode blob |> unwrap (label + " decode")
            dev.CreateShaderModule { Label=label; Source=IrKernel kernel } |> unwrap (label + " module")
        let vs = shader "vertex" vsBlob
        let ps = shader "pixel" psBlob
        let pipeline =
            dev.CreateRenderPipeline {
                Label=name; VertexShader=vs; FragmentShader=Some ps; VertexEntryPoint="main"; FragmentEntryPoint="main"; BindGroupLayouts=[|layout|]
                VertexBuffers=[|{ ArrayStride=32UL; StepMode=VertexStepMode.Vertex
                                  Attributes=[|{ ShaderLocation=0u; Format=VertexFormat.Float32x4; Offset=0UL }
                                               { ShaderLocation=1u; Format=VertexFormat.Float32x4; Offset=16UL }|] }|]
                Targets=[|{ Format=RGBA8Unorm; WriteMask=ColorWriteMask.All; Blend=Option.None }|]
                Primitive={ Topology=TriangleList; FrontFace=FrontFace.CCW; CullMode=CullMode.None }
                DepthStencil=Option.None } |> unwrap (name + " pipeline")
        // Fresh outputs, so one pair cannot pass on another's pixels.
        let color, target = texture RGBA8Unorm (TextureUsage.RenderAttachment ||| TextureUsage.CopySrc) (uint32 size) (uint32 size)
        let readback = dev.CreateBuffer { Label="d3d9 pixels"; Size=uint64 (size*size*4); Usage=BufferUsage.CopyDst }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label=name; DepthStencilAttachment=Option.None
            ColorAttachments=[|{ View=target; LoadOp=LoadOp.Clear; StoreOp=StoreOp.Store; ClearValue={ R=0.f; G=0.f; B=1.f; A=1.f } }|] }
        pass.SetPipeline pipeline
        pass.SetBindGroup(0u,group)
        pass.SetVertexBuffer(0u,vertices,0UL)
        pass.Draw(6u,1u,0u,0u)
        pass.End()
        enc.CopyTextureToBuffer(color,0u,0u,uint32 size,uint32 size,readback,0UL,uint32 (size*4))
        let fence = dev.Submit [|enc.Finish()|]
        if not (dev.WaitFence(fence,1000000000UL)) then failwithf "%s: fence timeout" name
        let pixels = Array.zeroCreate<byte> (size*size*4)
        dev.ReadBuffer(readback,0UL,pixels)
        pixels
    let render = renderWith (bindGroup sourceView sampler)

    let draw name vsBlob psBlob =
        let pixels: byte[] = render name vsBlob psBlob
        for y = 0 to size-1 do
            for x = 0 to size-1 do
                let want = expected.[if x < size/2 then 0 else 1]
                let off = (size*y+x)*4
                for c = 0 to 3 do
                    if abs (float32 pixels.[off+c]-want.[c]) > 1.f then
                        failwithf "%s at (%d,%d): expected %A, got %A" name x y want pixels.[off..off+3]
        printfn "PASS: %s %s sampled texture times c0" dev.DeviceName name

    draw "vs_2_0/ps_2_0" D3D9Fixtures.vs2 D3D9Fixtures.ps2
    draw "vs_3_0/ps_3_0" D3D9Fixtures.vs3 D3D9Fixtures.ps3

    // Worked out by hand from the assembly. Every constant is a multiple of 1/255 and
    // the bands change midway between pixel centers, so the match has to be exact.
    let predicated = "vs_3_0/ps_3_0 predication"
    let pixels: byte[] = render predicated D3D9Fixtures.vsPredicated D3D9Fixtures.psPredicated
    for y = 0 to size-1 do
        for x = 0 to size-1 do
            let want =
                if x < 4 then [|51uy;153uy;0uy;102uy|]      // !p0.x, p0.y: r0.yz swapped
                elif x < 12 then [|255uy;0uy;153uy;102uy|]  // p0.x, p0.y
                else [|255uy;102uy;153uy;255uy|]            // p0.x, !p0.y: r0.y and oC0.w kept
            let off = (size*y+x)*4
            if pixels.[off..off+3] <> want then
                failwithf "%s at (%d,%d): expected %A, got %A" predicated x y want pixels.[off..off+3]
    printfn "PASS: %s %s masked writes" dev.DeviceName predicated

    /// Opaque green on the left half, opaque red on the right.
    let drawSplit name what vsBlob psBlob =
        let pixels: byte[] = render name vsBlob psBlob
        for y = 0 to size-1 do
            for x = 0 to size-1 do
                let want = if x < size/2 then [|0uy;255uy;0uy;255uy|] else [|255uy;0uy;0uy;255uy|]
                let off = (size*y+x)*4
                if pixels.[off..off+3] <> want then
                    failwithf "%s at (%d,%d): expected %A, got %A" name x y want pixels.[off..off+3]
        printfn "PASS: %s %s %s" dev.DeviceName name what

    // The vertex shader's if/else sets TEXCOORD0.z to 1 at the right corners and 0 at
    // the left ones, so it interpolates to u and the pixel shader splits at x = 8.
    drawSplit "vs_3_0/ps_3_0 Wine predicate" "if/else and predicated colors" D3D9Fixtures.vsWinePredicate D3D9Fixtures.psWinePredicate
    // The vertex subroutine writes TEXCOORD0. Where u <= 0.5, a conditional and a nested
    // call replace red by green.
    drawSplit "vs_3_0/ps_3_0 Wine call" "call, callnz and nested call" D3D9Fixtures.vsWineCall D3D9Fixtures.psWineCall
    // One register carries TEXCOORD0.xy = (u, 1) and TEXCOORD1.zw = (1, 0), which the
    // pixel shader declares in the opposite order. Every color channel comes from them.
    drawSplit "vs_3_0/ps_3_0 Wine packed varyings" "two semantics per register" D3D9Fixtures.vsWinePacked D3D9Fixtures.psWinePacked

    // Opaque black and white texels at u = 0.375: point minification gives black, and
    // linear magnification a quarter of white. Each channel shows the filter of one LOD.
    let edge, edgeView = texture RGBA8Unorm (TextureUsage.TextureBinding ||| TextureUsage.CopyDst) 2u 1u
    dev.WriteTexture(edge,[|0uy;0uy;0uy;255uy; 255uy;255uy;255uy;255uy|],8u,2u,1u)
    let minMag = dev.CreateSampler { AddressModeU=AddressMode.ClampToEdge; AddressModeV=AddressMode.ClampToEdge; AddressModeW=AddressMode.ClampToEdge
                                     MinFilter=FilterMode.Nearest; MagFilter=FilterMode.Linear; MipmapFilter=FilterMode.Nearest; MaxAnisotropy=1.f; Compare=Option.None }
    let filtered = renderWith (bindGroup edgeView minMag)
    let minified, magnified = 0uy, 64uy
    let drawFiltered name left right psBlob =
        let pixels: byte[] = filtered name D3D9Fixtures.vs3 psBlob
        for y = 0 to size-1 do
            for x = 0 to size-1 do
                let want: byte[] = if x < size/2 then left else right
                let off = (size*y+x)*4
                if pixels.[off..off+3] <> want then
                    failwithf "%s at (%d,%d): expected %A, got %A" name x y want pixels.[off..off+3]
        printfn "PASS: %s %s filter selection" dev.DeviceName name

    let alternating = [|magnified; minified; magnified; minified|]
    drawFiltered "ps_3_0 texldd" alternating alternating D3D9Fixtures.psTexldd
    drawFiltered "ps_3_0 texldd in branches" [|minified; magnified; magnified; minified|] [|magnified; minified; minified; magnified|] D3D9Fixtures.psTexlddFlow
    drawFiltered "ps_3_0 texldb" alternating alternating D3D9Fixtures.psTexldb
    drawFiltered "ps_3_0 predicated texldb" alternating [|magnified; minified; magnified; 255uy|] D3D9Fixtures.psTexldbPredicated
