#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "CubeSample.fs"

open System
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Gpu.Ir
open CubeSample

let rejected label f =
    let accepted = try f (); true with :? InvalidOperationException -> false
    if accepted then failwithf "Expected validation failure: %s" label

let testSample () =
    use gpu = SoftwareDevice.create () |> ok
    CubeSample.run gpu
    for cubeAt2D in [true;false] do
        rejected (sprintf "drawMismatch %b" cubeAt2D) (fun () -> CubeSample.drawMismatch gpu cubeAt2D)

let testValidation format =
    use gpu = SoftwareDevice.create () |> ok
    let scene = Scene(gpu,format)
    let layers,cube,flat = scene.Layers,scene.Cube,scene.Flat
    let cubeView,flatView = scene.CubeView,scene.FlatView
    let face = uint32 updatedFace
    // Rejected writes carry bytes that no texel holds, so the next render exposes any mutation.
    let junk n = Array.create n 0xEEuy

    // The first write to this cube fails: two 8-byte rows at pitch 13 need 21 bytes.
    rejected "truncated first write" (fun () -> layers.WriteTextureLayer(cube,face,junk 20,0UL,13u,2u,1u,2u,2u))
    scene.Render ignore |> equal (expected unwritten)

    scene.WriteOriginal()
    scene.Render ignore |> equal (expected original)
    scene.WriteUpdate()

    // Texture dimensions and cube samplers are checked against the shader at draw.
    let pass = scene.BeginPass()
    draw pass scene.Group
    for label,group in [
        "D2 view sampled as cube",scene.Bind flatView samplerDesc flatView
        "cube view sampled as D2",scene.Bind cubeView samplerDesc cubeView
        "linear mag",scene.Bind cubeView { samplerDesc with MagFilter=Linear } flatView
        "linear min",scene.Bind cubeView { samplerDesc with MinFilter=Linear } flatView
        "repeat W",scene.Bind cubeView { samplerDesc with AddressModeW=Repeat } flatView ] do
        rejected label (fun () -> draw pass group)

    let cubeDesc = cubeDesc format
    let badTextures : TextureDescriptor list = [
        { cubeDesc with Width=8u }
        { cubeDesc with Width=0u;Height=0u }
        { cubeDesc with DepthOrArrayLayers=1u }
        { cubeDesc with DepthOrArrayLayers=12u }
        { cubeDesc with MipLevelCount=2u }
        { cubeDesc with Format=R8Unorm }
        { cubeDesc with Usage=cubeDesc.Usage ||| TextureUsage.RenderAttachment }
        // Too large for one array; the second's byte size is also 0 modulo 2^64.
        { cubeDesc with Width=0x8000u;Height=0x8000u }
        { cubeDesc with Width=0x80000000u;Height=0x80000000u } ]
    for desc in badTextures do rejected (sprintf "%A" desc) (fun () -> gpu.CreateTexture desc |> ignore)
    let badViews : TextureViewDescriptor list = [
        { cubeViewDesc with ArrayLayerCount=1u }
        { cubeViewDesc with ArrayLayerCount=5u }
        { cubeViewDesc with BaseArrayLayer=1u;ArrayLayerCount=5u }
        { cubeViewDesc with BaseArrayLayer=1u }
        { cubeViewDesc with BaseMipLevel=1u } ]
    for desc in badViews do rejected (sprintf "%A" desc) (fun () -> gpu.CreateTextureView(cube,desc) |> ignore)

    for n in [64;384] do rejected "flat write to cube" (fun () -> gpu.WriteTexture(cube,junk n,16u,4u,4u))
    rejected "layer write to D2" (fun () -> layers.WriteTextureLayer(flat,0u,junk 16,0UL,8u,0u,0u,2u,2u))
    for label,layer,length,offset,pitch,(x,y,width,height) in [
        "layer 6",6u,64,0UL,16u,(0u,0u,4u,4u)
        "layer max",UInt32.MaxValue,64,0UL,16u,(0u,0u,4u,4u)
        "zero pitch",face,64,0UL,0u,(0u,0u,4u,4u)
        "short pitch",face,64,0UL,15u,(0u,0u,4u,4u)
        "pitch*2 wraps uint32",face,64,0UL,0x80000000u,(0u,0u,4u,3u)
        "truncated data",face,63,0UL,16u,(0u,0u,4u,4u)
        "offset truncates data",face,64,1UL,16u,(0u,0u,4u,4u)
        "offset wraps uint32",face,64,0x100000000UL,16u,(0u,0u,4u,4u)
        "offset+size wraps uint64",face,64,UInt64.MaxValue-63UL,16u,(0u,0u,4u,4u)
        "zero width",face,64,0UL,16u,(0u,0u,0u,4u)
        "zero height",face,64,0UL,16u,(0u,0u,4u,0u)
        "right edge",face,64,0UL,16u,(1u,0u,4u,4u)
        "bottom edge",face,64,0UL,16u,(0u,1u,4u,4u)
        "x+width wraps",face,64,0UL,16u,(UInt32.MaxValue,0u,2u,1u)
        "y+height wraps",face,64,0UL,16u,(0u,UInt32.MaxValue,1u,2u) ] do
        rejected label (fun () -> layers.WriteTextureLayer(cube,layer,junk length,offset,pitch,x,y,width,height))
    scene.Render ignore |> equal (expected updated)

    // Cube samples are fragment-only, take a vec3, and cannot share a binding with D2 samples.
    let sampleCube stage directionTy lanes extra =
        { kernel stage 4 ([Instr.Const(0,directionTy,CVec (List.replicate lanes (CF32 1f))); Instr.SampleCubeWithSampler(1,vec4,0,1,0)] @ extra) with
            Textures=[{Binding=0;Name="cube"}] }
    let compiles k = Result.isOk (compile gpu k)
    equal true (compiles (sampleCube Fragment vec3 3 []))
    equal false (compiles (sampleCube (Compute(1,1,1)) vec3 3 []))
    equal false (compiles (sampleCube Fragment vec2 2 []))
    equal false (compiles (sampleCube Fragment vec3 3 [
        Instr.Const(2,vec2,CVec [CF32 0f;CF32 0f]); Instr.SampleTextureWithSampler(3,vec4,0,1,2) ]))

equal (Ok fragmentIr) (Gpu.IrBinary.decode (Gpu.IrBinary.encode fragmentIr))
testSample ()
for format in [RGBA8Unorm;BGRA8Unorm] do testValidation format
