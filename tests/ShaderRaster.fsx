// dotnet fsi tests/ShaderRaster.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/Device.fs"
#load "../src/Backends/ShaderRaster.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open Gpu.Ir
open Gpu.ShaderRaster
open Rbt.Gpu.Device
open Rbt.Gpu.Software

let private vec2,vec4 = Vec(F32,2),Vec(F32,4)
let private uv : OutputDecl = { Index=0; Ty=vec2; Name="uv" }
let private vs =
    { Name="vs"; Stage=Stage.Vertex; NextId=4; SharedBytes=0; Buffers=[]; Textures=[]
      Inputs=[{ Index=0; Ty=vec4; Name="position" };{ Index=1; Ty=vec2; Name="uv" }]
      Outputs=[uv]; Uniforms=[{ Set=0; Binding=3; Ty=vec4; Name="transform" }]
      Body={ Instrs=[Instr.LoadInput(0,vec4,0); Instr.LoadInput(1,vec2,1); Instr.LoadUniform(2,vec4,0,3)
                     Instr.Bin(3,vec4,BinOp.Mul,0,2); Instr.StoreBuiltin(Builtin.Position,3); Instr.StoreOutput(0,1); Instr.Return] } }
let private fs =
    { Name="ps"; Stage=Fragment; NextId=4; SharedBytes=0; Buffers=[]; Uniforms=[]
      Inputs=[{ Index=0; Ty=vec2; Name="uv" }]; Outputs=[{ Index=0; Ty=vec4; Name="color" }]
      Textures=[{ Binding=4; Name="tex" }]
      Body={ Instrs=[Instr.LoadInput(0,vec2,0); Instr.SampleTextureWithSampler(1,vec4,4,5,0)
                     Instr.Const(2,vec4,CVec [CF32 1.f;CF32 1.f;CF32 1.f;CF32 0.5f])
                     Instr.Bin(3,vec4,BinOp.Mul,1,2); Instr.StoreOutput(0,3); Instr.Return] } }
let private blend =
    { Color={ SrcFactor=SrcAlpha; DstFactor=OneMinusSrcAlpha; Operation=Add }
      Alpha={ SrcFactor=One; DstFactor=Zero; Operation=Add } }
let private pipeline =
    { Label="indexed"; VertexShader={ Id=1UL }; FragmentShader=Some { Id=2UL }
      VertexEntryPoint="vs"; FragmentEntryPoint="ps"; BindGroupLayouts=[||]
      VertexBuffers=[|{ ArrayStride=24UL; StepMode=VertexStepMode.Vertex
                        Attributes=[|{ Offset=0UL; ShaderLocation=0u; Format=Float32x4 }
                                     { Offset=16UL; ShaderLocation=1u; Format=Float32x2 }|] }|]
      Primitive={ Topology=TriangleList; FrontFace=CW; CullMode=Back }
      Targets=[|{ Format=BGRA8Unorm; Blend=Some blend; WriteMask=ColorWriteMask.All }|]
      DepthStencil=Some { Format=Depth32Float; DepthWriteEnabled=true; DepthCompare=Less } }
let private sampler =
    { AddressModeU=ClampToEdge; AddressModeV=ClampToEdge; AddressModeW=ClampToEdge
      MinFilter=Nearest; MagFilter=Nearest; MipmapFilter=Nearest; MaxAnisotropy=1.f; Compare=Option.None }
let private draw =
    { Pipeline=pipeline; VS=vs; PS=Some fs; Width=2; Height=2; Viewport=(0.f,0.f,2.f,2.f,0.f,1.f)
      Scissor=(0,0,2,2); BlendConstant=Unchecked.defaultof<Color4>; Vertices=[|2,0,72|]
      Index=Some(3,2,IndexFormat.Uint16); Uniforms=Map [ (0,3),(4,4,16) ]
      Textures=Map [4,{ Binding=5; Offset=0; Width=2; Height=2; Format=RGBA8Unorm }]; Samplers=Map [5,sampler]
      Count=6; Instances=1; First=0; BaseVertex= -1; FirstInstance=0 }
let private floats (xs:single[]) = xs |> Array.collect BitConverter.GetBytes
let private color = Array.create 20 0x5auy
let private depth = floats [|1.f;1.f;1.f;0.125f|]
let private bindings = Memory.Bindings()
let private bind n (bytes:byte[]) = bindings[struct(0,n)] <- Memory.Storage { Bytes=bytes; Start=0; Size=bytes.Length }
let private run kernel = Execution.dispatch (Shader.compile kernel) bindings 1 1 1
let private expect label expected (bytes:byte[]) =
    let actual = Array.init (bytes.Length/4) (fun n -> BitConverter.ToUInt32(bytes,n*4))
    if actual<>expected then failwithf "%s: expected %A, got %A" label expected actual
bind 0 color
bind 1 depth
bind 2 (floats [| -1.f; -1.f; 0.5f;1.f; 0.f;0.f;
                   3.f; -1.f; 0.5f;1.f; 2.f;0.f;
                  -1.f;  3.f; 0.5f;1.f; 0.f;2.f |])
bind 3 [|255uy;255uy; 1uy;0uy; 2uy;0uy; 3uy;0uy; 1uy;0uy; 2uy;0uy; 3uy;0uy; 0uy;0uy|]
bind 4 (floats [|0.f;1.f;1.f;0.5f;1.f|])
bind 5 [|255uy;0uy;0uy;255uy; 0uy;255uy;0uy;255uy; 0uy;0uy;255uy;255uy; 255uy;255uy;255uy;255uy|]
run (clearKernel 4 0xff000000u)
run (drawKernel draw)
// The second triangle has equal depth; blending twice would give 192 rather than 128.
expect "texture, blend, indexed depth and tail" [|0x80800000u;0x80008000u;0x80000080u;0xff000000u;0x5a5a5a5au|] color
expect "transformed z" [|0x3e800000u;0x3e800000u;0x3e800000u;0x3e000000u|] depth
let private linear = { sampler with MinFilter=Linear; MagFilter=Linear }
let private noDepth = { pipeline with DepthStencil=Option.None; Targets=[|{ pipeline.Targets[0] with Blend=Option.None }|] }
// At the center of the image a bilinear sample is the average of the four texels.
run (drawKernel { draw with Pipeline=noDepth; Count=3; Viewport=(0.f,0.f,1.f,1.f,0.f,1.f); Scissor=(0,0,1,1); Samplers=Map [5,linear] })
expect "linear and scissor" [|0x80808080u;0x80008000u;0x80000080u;0xff000000u;0x5a5a5a5au|] color
// Keep the projected positions but double W at vertex 1. At x=.75,
// u=.75/2/(1-.375/2) < .5: nearest must pick red, not green.
bind 2 (floats [| -1.f; -1.f; 0.5f;1.f; 0.f;0.f;
                   6.f; -2.f; 1.f;2.f; 2.f;0.f;
                  -1.f;  3.f; 0.5f;1.f; 0.f;2.f |])
run (drawKernel { draw with Pipeline=noDepth; Count=3; Scissor=(1,0,1,1) })
expect "perspective" [|0x80808080u;0x80ff0000u;0x80000080u;0xff000000u;0x5a5a5a5au|] color
// Discard suppresses both color and depth. An early return in the other
// branch exits only the fragment stage; it still commits its outputs.
let private conditional =
    { fs with Inputs=[]; Textures=[]; NextId=6
              Body={ Instrs=[
                  Instr.LoadBuiltin(0,vec4,Builtin.FragCoord)
                  Instr.Extract(1,Scalar F32,0,0)
                  Instr.Const(2,Scalar F32,CF32 1.f)
                  Instr.Bin(3,Scalar Bool,BinOp.Lt,1,2)
                  Instr.If(3,{ Instrs=[Instr.Discard] },{ Instrs=[] })
                  Instr.Const(4,vec4,CVec [CF32 0.f;CF32 1.f;CF32 1.f;CF32 1.f])
                  Instr.Const(5,Scalar F32,CF32 0.0625f)
                  Instr.StoreBuiltin(Builtin.FragDepth,5)
                  Instr.Loop { Instrs=[Instr.StoreOutput(0,4);Instr.Return] }
                  Instr.StoreOutput(0,0)
                  Instr.Return; Instr.Return ] } }
let private dynamicVS =
    { vs with NextId=5
              Body={ Instrs=[
                  Instr.LoadInput(0,vec4,0); Instr.LoadInput(1,vec2,1)
                  Instr.Const(4,Scalar U32,CU32 0u)
                  Instr.LoadUniformOffset(2,vec4,0,3,4)
                  Instr.Bin(3,vec4,BinOp.Mul,0,2); Instr.StoreBuiltin(Builtin.Position,3)
                  Instr.StoreOutput(0,1); Instr.Return ] } }
run (drawKernel { draw with VS=dynamicVS; PS=Some conditional; Count=3 })
expect "discard and nested return" [|0x80808080u;0xff00ffffu;0x80000080u;0xff00ffffu;0x5a5a5a5au|] color
expect "fragment depth" [|0x3e800000u;0x3d800000u;0x3e800000u;0x3d800000u|] depth
printfn "Programmable compute raster pixels matched"
