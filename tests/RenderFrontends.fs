module RenderFrontends

open System
open Rbt.Gpu.Device
open Rbt.Gpu.Gles3.GlConstants
open Rbt.Gpu.Gles3.Gles3Context

let private size = 8

let private vertexSource = """#version 300 es
layout(location = 0) in vec4 aPos;
void main() {
    gl_Position = aPos;
}
"""

let private fragmentSource = """#version 300 es
precision highp float;
out vec4 fragColor;
uniform vec4 uTint;
void main() {
    fragColor = uTint;
}
"""

let private readTexture (dev:IGpuDevice) (texture:GpuTexture) =
    let pitch = size*4
    let pixels = Array.zeroCreate<byte> (pitch*size)
    let buffer = dev.CreateBuffer {Size=uint64 pixels.Length;Usage=BufferUsage.CopyDst;Label="shared-readback"}
    try
        let enc = dev.CreateCommandEncoder()
        enc.CopyTextureToBuffer(texture,0u,0u,uint32 size,uint32 size,buffer,0UL,uint32 pitch)
        let fence = dev.Submit [|enc.Finish()|]
        if not (dev.WaitFence(fence,5_000_000_000UL)) then failwith "shared target readback timed out"
        dev.ReadBuffer(buffer,0UL,pixels)
        pixels
    finally
        dev.DestroyBuffer buffer

/// Draws with GLES, then copies the context's borrowed color backbuffer natively on `dev`.
/// The caller owns `dev`; the backend must execute commands, not just record them.
let runGles (dev:IGpuDevice) =
    use gl = new Gles3Context(dev,size,size)
    let shader kind source =
        let id = gl.CreateShader kind
        gl.ShaderSource(id,source)
        gl.CompileShader id
        if not (gl.GetShaderCompileStatus id) then failwithf "GLSL compile: %s" (gl.GetShaderInfoLog id)
        id
    let program = gl.CreateProgram()
    gl.AttachShader(program,shader GL_VERTEX_SHADER vertexSource)
    gl.AttachShader(program,shader GL_FRAGMENT_SHADER fragmentSource)
    gl.LinkProgram program
    if not (gl.GetProgramLinkStatus program) then failwithf "GLSL link: %s" (gl.GetProgramInfoLog program)
    gl.UseProgram program
    let tint = gl.GetUniformLocation(program,"uTint")
    if tint < 0 then failwith "uTint is not active"
    gl.Uniform4f(tint,1.f,0.5f,0.25f,1.f)

    // Clip-space triangle covering the lower left half of the GL image.
    let vertices = [| -1.f; -1.f; 0.f; 1.f; 1.f; -1.f; 0.f; 1.f; -1.f; 1.f; 0.f; 1.f |]
    let bytes = Array.zeroCreate<byte> (vertices.Length*4)
    Buffer.BlockCopy(vertices,0,bytes,0,bytes.Length)
    gl.BindBuffer(GL_ARRAY_BUFFER,gl.CreateBuffer())
    gl.BufferData(GL_ARRAY_BUFFER,uint64 bytes.Length,Some bytes,GL_STATIC_DRAW)
    gl.EnableVertexAttribArray 0u
    gl.VertexAttribPointer(0u,4,GL_FLOAT,false,16,0UL)

    gl.Viewport(0,0,size,size)
    gl.ClearColor(0.f,0.f,1.f,1.f)
    gl.Clear(GL_COLOR_BUFFER_BIT ||| GL_DEPTH_BUFFER_BIT)
    gl.DrawArrays(GL_TRIANGLES,0,3)
    gl.Finish()
    // Pipeline creation failures are only reported through the program log.
    let log = gl.GetProgramInfoLog program
    if log <> "" then failwithf "GLES draw: %s" log
    let error = gl.GetError()
    if error <> GL_NO_ERROR then failwithf "GLES error 0x%x" error

    let pixels = readTexture dev gl.ColorBackbuffer
    for y in 0..size-1 do
        for x in 0..size-1 do
            if x+y <> size-1 then // don't rely on the edge tie convention
                // Row zero is the bottom of the GL image.
                let expected = if x+y < size-1 then [|255;128;64;255|] else [|0;0;255;255|]
                let offset = (y*size+x)*4
                let actual = Array.init 4 (fun c -> int pixels[offset+c])
                if Array.exists2 (fun a e -> abs (a-e) > 1) actual expected then
                    failwithf "%s GLES (%d,%d): got %A, expected %A" dev.DeviceName x y actual expected
    printfn "%s GLES shared-target triangle passed" dev.DeviceName
