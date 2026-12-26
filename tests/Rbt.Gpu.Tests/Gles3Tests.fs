module Gpu.Gles3Tests

open System
open Gpu.Ir
open Gpu.Glsl
open Rbt.Gpu.Device
open Rbt.Gpu.Vulkan
open Rbt.Gpu.Gles3.GlConstants
open Rbt.Gpu.Gles3.Gles3Context

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private ushortsToBytes (xs: uint16[]) =
    let bs = Array.zeroCreate<byte> (xs.Length * 2)
    Buffer.BlockCopy(xs, 0, bs, 0, bs.Length)
    bs

let private withGl (w: int) (h: int) (f: Gles3Context -> Result<unit, string>) : Result<unit, string> =
    match VulkanDevice.create () with
    | Error e -> Error e
    | Ok dev ->
        try
            use gl = new Gles3Context(dev, w, h)
            f gl
        finally
            dev.Dispose()

let private linkProgram (gl: Gles3Context) (vsSrc: string) (fsSrc: string) : Result<uint32, string> =
    let vs = gl.CreateShader GL_VERTEX_SHADER
    gl.ShaderSource(vs, vsSrc)
    gl.CompileShader vs
    if not (gl.GetShaderCompileStatus vs) then
        Error (sprintf "VS compile: %s" (gl.GetShaderInfoLog vs))
    else
    let fs = gl.CreateShader GL_FRAGMENT_SHADER
    gl.ShaderSource(fs, fsSrc)
    gl.CompileShader fs
    if not (gl.GetShaderCompileStatus fs) then
        Error (sprintf "FS compile: %s" (gl.GetShaderInfoLog fs))
    else
    let prog = gl.CreateProgram()
    gl.AttachShader(prog, vs)
    gl.AttachShader(prog, fs)
    gl.LinkProgram prog
    if not (gl.GetProgramLinkStatus prog) then
        Error (sprintf "link: %s" (gl.GetProgramInfoLog prog))
    else Ok prog

// --- 1. GLSL ES 3.00 compiler feature test ----------------------------------

let private testGlslEs300Features () : Result<unit, string> =
    let src = """#version 300 es
precision highp float;
#define SCALE(x) ((x) * 2.0)
#ifdef GL_ES
  #define HAS_ES 1
#else
  #define HAS_ES 0
#endif

struct Light {
    vec3 dir;
    float intensity;
};

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 fragColor;

layout(std140) uniform Scene {
    mat4 mvp;
    vec4 tint;
} scene;

uniform sampler2D uTex;
uniform float uTime;

vec3 shade(inout vec3 c, Light l) {
    float ndl = max(dot(normalize(l.dir), vec3(0.0, 0.0, 1.0)), 0.0);
    c = mix(c, c * (ndl * l.intensity + 0.25), 0.5);
    return clamp(c, 0.0, 1.0);
}

void main() {
    vec4 t = texture(uTex, vUv);
    vec3 col = t.rgb * scene.tint.rgb;
    float acc = 0.0;
    for (int i = 0; i < 3; i++) {
        acc += SCALE(0.1);
    }
    int mode = HAS_ES;
    switch (mode) {
        case 1:
            col += vec3(acc * 0.01);
            break;
        default:
            break;
    }
    Light l = Light(vec3(0.2, 0.3, 1.0), 1.2);
    col = shade(col, l);
    mat2 m2 = mat2(1.0, 0.0, 0.0, 1.0);
    mat2 inv2 = inverse(transpose(m2));
    vec2 s2 = inv2 * vUv;
    col.xy = mix(col.xy, s2, smoothstep(0.0, 1.0, uTime));
    fragColor = vec4(col, t.a);
}
"""
    match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) src with
    | Error e -> Error e
    | Ok c ->
        if c.UniformBlocks.Length <> 1 then Error "expected 1 uniform block"
        elif c.Samplers.Length <> 1 then Error "expected 1 sampler"
        elif c.DefaultUboBytes < 4 then Error "expected default UBO for uTime"
        else
            match Gpu.SpirV.emit c.Kernel with
            | Error e -> Error (sprintf "SpirV emit failed: %s" e)
            | Ok words when words.Length < 10 -> Error "SPIR-V suspiciously small"
            | Ok _ -> Ok ()

// --- 2. Clear + ReadPixels --------------------------------------------------

let private testGles3Clear () =
    withGl 64 64 (fun gl ->
        gl.ClearColor(0.25f, 0.5f, 0.75f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        let px = Array.zeroCreate<byte> (64 * 64 * 4)
        gl.ReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let r, g, b, a = int px.[0], int px.[1], int px.[2], int px.[3]
        if abs (r - 64) > 2 || abs (g - 128) > 2 || abs (b - 191) > 2 || a <> 255 then
            Error (sprintf "clear mismatch: (%d,%d,%d,%d)" r g b a)
        else Ok ())

// --- 3. GLSL ES 1.00 RGB Triangle + PresentRgbaTopDown ----------------------

let private testGles3Es100Triangle () =
    withGl 128 128 (fun gl ->
        let vs = """
attribute vec2 aPos;
attribute vec3 aColor;
varying vec3 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""
        let fs = """
precision mediump float;
varying vec3 vColor;
void main() {
    gl_FragColor = vec4(vColor, 1.0);
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        // OpenGL coords: y=+0.8 is TOP (red), y=-0.8 is BOTTOM (green left, blue right)
        let verts = [|
             0.0f;  0.8f;  1.0f; 0.0f; 0.0f;
            -0.8f; -0.8f;  0.0f; 1.0f; 0.0f;
             0.8f; -0.8f;  0.0f; 0.0f; 1.0f
        |]
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (verts.Length * 4), Some (floatsToBytes verts), GL_STATIC_DRAW)
        let posLoc = uint32 (gl.GetAttribLocation(prog, "aPos"))
        let colLoc = uint32 (gl.GetAttribLocation(prog, "aColor"))
        gl.EnableVertexAttribArray posLoc
        gl.VertexAttribPointer(posLoc, 2, GL_FLOAT, false, 20, 0UL)
        gl.EnableVertexAttribArray colLoc
        gl.VertexAttribPointer(colLoc, 3, GL_FLOAT, false, 20, 8UL)

        gl.ClearColor(0.1f, 0.1f, 0.2f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.DrawArrays(GL_TRIANGLES, 0, 3)

        // OpenGL bottom-up ReadPixels: y=104 is near TOP (red)
        let glPx = Array.zeroCreate<byte> (128 * 128 * 4)
        gl.ReadPixels(0, 0, 128, 128, GL_RGBA, GL_UNSIGNED_BYTE, glPx)
        let at (buf: byte[]) x y =
            let i = (y * 128 + x) * 4
            int buf.[i], int buf.[i + 1], int buf.[i + 2], int buf.[i + 3]
        let (tr, tg, tb, _) = at glPx 64 104
        if not (tr > tg && tr > tb) then
            Error (sprintf "GL bottom-up top (64,104) expected red, got (%d,%d,%d)" tr tg tb)
        else
        // PresentRgbaTopDown: y=24 is near TOP (red)
        let tdPx = Array.zeroCreate<byte> (128 * 128 * 4)
        gl.PresentRgbaTopDown tdPx
        let (pr, pg, pb, _) = at tdPx 64 24
        if not (pr > pg && pr > pb) then
            Error (sprintf "TopDown top (64,24) expected red, got (%d,%d,%d)" pr pg pb)
        else
        let (lr, lg, lb, _) = at tdPx 24 106
        if not (lg > lr && lg > lb) then
            Error (sprintf "TopDown bottom-left (24,106) expected green, got (%d,%d,%d)" lr lg lb)
        else Ok ())

// --- 4. GLSL ES 3.00 mat4 UBO + Texture + Depth + Indexed -------------------

let private testGles3Es300Mat4UboTexDepth () =
    withGl 128 128 (fun gl ->
        let vs = """#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
layout(location = 2) in float aUseTex;
out vec2 vUv;
out float vUseTex;
layout(std140) uniform Transform {
    mat4 mvp;
    vec4 tint;
};
void main() {
    vUv = aUv;
    vUseTex = aUseTex;
    gl_Position = mvp * vec4(aPos, 1.0);
}
"""
        let fs = """#version 300 es
precision highp float;
in vec2 vUv;
in float vUseTex;
out vec4 fragColor;
layout(std140) uniform Transform {
    mat4 mvp;
    vec4 tint;
};
uniform sampler2D uTex;
void main() {
    vec4 texCol = texture(uTex, vUv) * tint;
    vec4 solid = vec4(1.0, 0.0, 0.0, 1.0);
    fragColor = vUseTex > 0.5 ? texCol : solid;
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        // Bind Transform UBO (identity mat4 + tint vec4(1,0.5,0.5,1))
        let uboData = floatsToBytes [|
            1.0f; 0.0f; 0.0f; 0.0f;
            0.0f; 1.0f; 0.0f; 0.0f;
            0.0f; 0.0f; 1.0f; 0.0f;
            0.0f; 0.0f; 0.0f; 1.0f;
            1.0f; 0.5f; 0.5f; 1.0f
        |]
        let ubo = gl.CreateBuffer()
        gl.BindBuffer(GL_UNIFORM_BUFFER, ubo)
        gl.BufferData(GL_UNIFORM_BUFFER, uint64 uboData.Length, Some uboData, GL_STATIC_DRAW)
        let blkIdx = gl.GetUniformBlockIndex(prog, "Transform")
        gl.UniformBlockBinding(prog, blkIdx, 0u)
        gl.BindBufferBase(GL_UNIFORM_BUFFER, 0u, ubo)

        // 4x4 checkerboard texture
        let texData = Array.zeroCreate<byte> (4 * 4 * 4)
        for y in 0 .. 3 do
            for x in 0 .. 3 do
                let i = (y * 4 + x) * 4
                if (x + y) % 2 = 0 then
                    texData.[i] <- 255uy; texData.[i + 1] <- 255uy; texData.[i + 2] <- 255uy; texData.[i + 3] <- 255uy
                else
                    texData.[i] <- 0uy; texData.[i + 1] <- 0uy; texData.[i + 2] <- 255uy; texData.[i + 3] <- 255uy
        let tex = gl.CreateTexture()
        gl.ActiveTexture GL_TEXTURE0
        gl.BindTexture(GL_TEXTURE_2D, tex)
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, Some texData)
        gl.Uniform1i(gl.GetUniformLocation(prog, "uTex"), 0)

        let verts = [|
            // Near quad (z = -0.5, NDC -> depth ~ 0.25)
            -0.7f; -0.6f; -0.5f;  0.0f; 0.0f; 1.0f;
             0.2f; -0.6f; -0.5f;  1.0f; 0.0f; 1.0f;
             0.2f;  0.6f; -0.5f;  1.0f; 1.0f; 1.0f;
            -0.7f;  0.6f; -0.5f;  0.0f; 1.0f; 1.0f;
            // Far quad (z = 0.5, NDC -> depth ~ 0.75)
            -0.2f; -0.6f;  0.5f;  0.0f; 0.0f; 0.0f;
             0.7f; -0.6f;  0.5f;  1.0f; 0.0f; 0.0f;
             0.7f;  0.6f;  0.5f;  1.0f; 1.0f; 0.0f;
            -0.2f;  0.6f;  0.5f;  0.0f; 1.0f; 0.0f
        |]
        let idxs = [| 0us; 1us; 2us; 0us; 2us; 3us; 4us; 5us; 6us; 4us; 6us; 7us |]
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (verts.Length * 4), Some (floatsToBytes verts), GL_STATIC_DRAW)
        let ebo = gl.CreateBuffer()
        gl.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        gl.BufferData(GL_ELEMENT_ARRAY_BUFFER, uint64 (idxs.Length * 2), Some (ushortsToBytes idxs), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 0u
        gl.VertexAttribPointer(0u, 3, GL_FLOAT, false, 24, 0UL)
        gl.EnableVertexAttribArray 1u
        gl.VertexAttribPointer(1u, 2, GL_FLOAT, false, 24, 12UL)
        gl.EnableVertexAttribArray 2u
        gl.VertexAttribPointer(2u, 1, GL_FLOAT, false, 24, 20UL)

        gl.Enable GL_DEPTH_TEST
        gl.DepthFunc GL_LESS
        gl.ClearColor(0.0f, 0.2f, 0.0f, 1.0f)
        gl.ClearDepth 1.0f
        gl.Clear (GL_COLOR_BUFFER_BIT ||| GL_DEPTH_BUFFER_BIT)
        gl.DrawElements(GL_TRIANGLES, 12, GL_UNSIGNED_SHORT, 0UL)

        let px = Array.zeroCreate<byte> (128 * 128 * 4)
        gl.ReadPixels(0, 0, 128, 128, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let at x y =
            let i = (y * 128 + x) * 4
            int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        let (fr, fg, fb, fa) = at 96 64
        let (or_, og, ob, oa) = at 64 64
        let isWhite p = let (r, g, b, _) = p in r > 240 && abs (g - 128) < 10 && abs (b - 128) < 10
        let isBlue p = let (r, g, b, _) = p in r < 10 && g < 10 && abs (b - 128) < 10
        if fr < 250 || fg > 5 || fb > 5 || fa <> 255 then
            Error (sprintf "far quad mismatch: (%d,%d,%d,%d)" fr fg fb fa)
        elif oa <> 255 || not (isWhite (or_, og, ob, oa) || isBlue (or_, og, ob, oa)) then
            Error (sprintf "overlap depth test failed: (%d,%d,%d,%d)" or_ og ob oa)
        else Ok ())

// --- 5. FBO render-to-texture -----------------------------------------------

let private testGles3FboRenderToTexture () =
    withGl 64 64 (fun gl ->
        // Render solid cyan to offscreen FBO texture, then sample onto backbuffer
        let fboTex = gl.CreateTexture()
        gl.BindTexture(GL_TEXTURE_2D, fboTex)
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, Option.None)
        let fbo = gl.CreateFramebuffer()
        gl.BindFramebuffer(GL_FRAMEBUFFER, fbo)
        gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fboTex, 0)
        gl.Viewport(0, 0, 32, 32)
        gl.ClearColor(0.0f, 1.0f, 1.0f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT

        // Bind backbuffer and sample fboTex
        gl.BindFramebuffer(GL_FRAMEBUFFER, 0u)
        gl.Viewport(0, 0, 64, 64)
        let vs = """#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""
        let fs = """#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSrc;
void main() {
    fragColor = texture(uSrc, vUv);
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        gl.ActiveTexture GL_TEXTURE0
        gl.BindTexture(GL_TEXTURE_2D, fboTex)
        gl.Uniform1i(gl.GetUniformLocation(prog, "uSrc"), 0)
        let quad = [| -1.0f; -1.0f;  1.0f; -1.0f;  1.0f; 1.0f;  -1.0f; -1.0f;  1.0f; 1.0f;  -1.0f; 1.0f |]
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (quad.Length * 4), Some (floatsToBytes quad), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 0u
        gl.VertexAttribPointer(0u, 2, GL_FLOAT, false, 8, 0UL)
        gl.ClearColor(0.0f, 0.0f, 0.0f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.DrawArrays(GL_TRIANGLES, 0, 6)
        let px = Array.zeroCreate<byte> (64 * 64 * 4)
        gl.ReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let i = (32 * 64 + 32) * 4
        let r, g, b, a = int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        if r > 5 || g < 250 || b < 250 || a <> 255 then
            Error (sprintf "FBO sample expected cyan (0,255,255,255), got (%d,%d,%d,%d)" r g b a)
        else Ok ())

// --- 6. Instanced draw ------------------------------------------------------

let private testGles3InstancedDraw () =
    withGl 64 64 (fun gl ->
        let vs = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aInstColor;
out vec3 vColor;
void main() {
    float xShift = float(gl_InstanceID) * 1.0 - 0.5;
    vColor = aInstColor;
    gl_Position = vec4(aPos.x * 0.4 + xShift, aPos.y * 0.8, 0.0, 1.0);
}
"""
        let fs = """#version 300 es
precision highp float;
in vec3 vColor;
out vec4 fragColor;
void main() {
    fragColor = vec4(vColor, 1.0);
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        let quad = [| -1.0f; -1.0f;  1.0f; -1.0f;  1.0f; 1.0f;  -1.0f; -1.0f;  1.0f; 1.0f;  -1.0f; 1.0f |]
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (quad.Length * 4), Some (floatsToBytes quad), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 0u
        gl.VertexAttribPointer(0u, 2, GL_FLOAT, false, 8, 0UL)

        let colors = [| 1.0f; 0.0f; 0.0f;  0.0f; 1.0f; 0.0f |]
        let cbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, cbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (colors.Length * 4), Some (floatsToBytes colors), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 1u
        gl.VertexAttribPointer(1u, 3, GL_FLOAT, false, 12, 0UL)
        gl.VertexAttribDivisor(1u, 1u)

        gl.ClearColor(0.0f, 0.0f, 0.0f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.DrawArraysInstanced(GL_TRIANGLES, 0, 6, 2)
        let px = Array.zeroCreate<byte> (64 * 64 * 4)
        gl.ReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let at x y =
            let i = (y * 64 + x) * 4
            int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        let (lr, lg, lb, _) = at 16 32
        let (rr, rg, rb, _) = at 48 32
        if lr < 250 || lg > 5 || lb > 5 then Error (sprintf "instance 0 expected red, got (%d,%d,%d)" lr lg lb)
        elif rg < 250 || rr > 5 || rb > 5 then Error (sprintf "instance 1 expected green, got (%d,%d,%d)" rr rg rb)
        else Ok ())

// --- 7. TexStorage2D + GenerateMipmap + BlitFramebuffer ---------------------

let private testGles3TexStorageAndBlit () =
    withGl 64 64 (fun gl ->
        // Create source FBO backed by immutable TexStorage2D texture
        let srcTex = gl.CreateTexture()
        gl.ActiveTexture GL_TEXTURE0
        gl.BindTexture(GL_TEXTURE_2D, srcTex)
        gl.TexStorage2D(GL_TEXTURE_2D, 4, GL_RGBA8, 32, 32)
        if gl.GetError() <> GL_NO_ERROR then Error "TexStorage2D failed" else
        let srcPixels = Array.zeroCreate<byte> (32 * 32 * 4)
        for i in 0 .. 32 * 32 - 1 do
            srcPixels.[i * 4] <- 255uy
            srcPixels.[i * 4 + 1] <- 128uy
            srcPixels.[i * 4 + 2] <- 0uy
            srcPixels.[i * 4 + 3] <- 255uy
        gl.TexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, srcPixels)
        gl.GenerateMipmap GL_TEXTURE_2D

        let srcFbo = gl.CreateFramebuffer()
        gl.BindFramebuffer(GL_FRAMEBUFFER, srcFbo)
        gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, srcTex, 0)

        // Blit scaled (32x32 -> 64x64) into default backbuffer
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, srcFbo)
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0u)
        gl.ClearColor(0.0f, 0.0f, 0.0f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.BlitFramebuffer(0, 0, 32, 32, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_LINEAR)
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, 0u)
        let px = Array.zeroCreate<byte> (64 * 64 * 4)
        gl.ReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let i = (32 * 64 + 32) * 4
        if px.[i] < 250uy || abs (int px.[i + 1] - 128) > 3 || px.[i + 2] > 5uy || px.[i + 3] <> 255uy then
            Error (sprintf "blit scaled mismatch: (%d,%d,%d,%d)" px.[i] px.[i + 1] px.[i + 2] px.[i + 3])
        else
            // Also test exact full-size blit from backbuffer -> dstFbo
            let dstTex = gl.CreateTexture()
            gl.BindTexture(GL_TEXTURE_2D, dstTex)
            gl.TexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 64, 64)
            let dstFbo = gl.CreateFramebuffer()
            gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, dstFbo)
            gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dstTex, 0)
            gl.BindFramebuffer(GL_READ_FRAMEBUFFER, 0u)
            gl.BlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST)
            gl.BindFramebuffer(GL_READ_FRAMEBUFFER, dstFbo)
            let dpx = Array.zeroCreate<byte> (64 * 64 * 4)
            gl.ReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, dpx)
            if dpx.[i] < 250uy || abs (int dpx.[i + 1] - 128) > 3 then
                Error (sprintf "blit exact mismatch: (%d,%d,%d,%d)" dpx.[i] dpx.[i + 1] dpx.[i + 2] dpx.[i + 3])
            else Ok ())

// --- 8. Uniform*fv / Uniform*iv / Uniform*uiv / Matrix*fv + Reflection ------

let private testGles3UniformsAndReflection () =
    withGl 64 64 (fun gl ->
        let vs = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aTag;
uniform mat2 uM2;
uniform mat3 uM3;
void main() {
    vec2 p = uM2 * aPos + (uM3 * vec3(0.0, 0.0, 0.0)).xy;
    gl_Position = vec4(p + aTag.xy * 0.0, 0.0, 1.0);
}
"""
        let fs = """#version 300 es
precision highp float;
uniform vec2 uV2;
uniform vec3 uV3;
uniform ivec4 uIv4;
uniform uvec2 uUv2;
uniform int uI1;
uniform ivec2 uIv2;
uniform ivec3 uIv3;
uniform uint uU1;
uniform uvec3 uUv3;
uniform uvec4 uUv4;
out vec4 fragColor;
void main() {
    float r = uV2.x + float(uIv4.x) * 0.0 + float(uUv2.x) * 0.0 + float(uI1 + uIv2.x + uIv3.x) * 0.0 + float(uU1 + uUv3.x + uUv4.x) * 0.0;
    fragColor = vec4(r, uV3.y, uV3.z, 1.0);
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        let numAttribs = gl.GetProgramiv(prog, GL_ACTIVE_ATTRIBUTES)
        let numUniforms = gl.GetProgramiv(prog, GL_ACTIVE_UNIFORMS)
        if gl.GetProgramiv(prog, GL_LINK_STATUS) <> 1 then Error "expected GL_LINK_STATUS = 1"
        elif gl.GetProgramiv(prog, GL_ATTACHED_SHADERS) <> 2 then Error "expected 2 attached shaders"
        elif numAttribs <> 2 then Error (sprintf "expected 2 active attributes, got %d" numAttribs)
        elif numUniforms < 10 then Error (sprintf "expected >= 10 active uniforms, got %d" numUniforms)
        else
        let attribs = [ for i in 0 .. numAttribs - 1 -> gl.GetActiveAttrib(prog, i) ]
        let uniforms = [ for i in 0 .. numUniforms - 1 -> gl.GetActiveUniform(prog, i) ]
        let hasAttrib n t = attribs |> List.exists (function Some a -> a.Name = n && a.GlType = t | Option.None -> false)
        let hasUni n t = uniforms |> List.exists (function Some u -> u.Name = n && u.GlType = t | Option.None -> false)
        if not (hasAttrib "aPos" GL_FLOAT_VEC2) || not (hasAttrib "aTag" GL_FLOAT_VEC3) then
            Error (sprintf "unexpected active attributes: %A" attribs)
        elif not (hasUni "uM2" GL_FLOAT_MAT2) || not (hasUni "uM3" GL_FLOAT_MAT3)
             || not (hasUni "uV2" GL_FLOAT_VEC2) || not (hasUni "uV3" GL_FLOAT_VEC3)
             || not (hasUni "uIv4" GL_INT_VEC4) || not (hasUni "uUv2" GL_UNSIGNED_INT_VEC2) then
            Error (sprintf "unexpected active uniforms: %A" uniforms)
        else
        // Exercise all new uniform setters and verify rendered output uses uV2/uV3/uM2/uM3
        gl.UniformMatrix2fv(gl.GetUniformLocation(prog, "uM2"), false, [| 1.0f; 0.0f; 0.0f; 1.0f |])
        gl.UniformMatrix3fv(gl.GetUniformLocation(prog, "uM3"), true, [| 1.0f; 0.0f; 0.0f;  0.0f; 1.0f; 0.0f;  0.0f; 0.0f; 1.0f |])
        gl.Uniform2fv(gl.GetUniformLocation(prog, "uV2"), [| 1.0f; 0.0f |])
        gl.Uniform3fv(gl.GetUniformLocation(prog, "uV3"), [| 0.0f; 0.5f; 0.25f |])
        gl.Uniform1iv(gl.GetUniformLocation(prog, "uI1"), [| 1 |])
        gl.Uniform2iv(gl.GetUniformLocation(prog, "uIv2"), [| 1; 2 |])
        gl.Uniform3iv(gl.GetUniformLocation(prog, "uIv3"), [| 1; 2; 3 |])
        gl.Uniform4iv(gl.GetUniformLocation(prog, "uIv4"), [| 1; 2; 3; 4 |])
        gl.Uniform1uiv(gl.GetUniformLocation(prog, "uU1"), [| 1u |])
        gl.Uniform2uiv(gl.GetUniformLocation(prog, "uUv2"), [| 1u; 2u |])
        gl.Uniform3uiv(gl.GetUniformLocation(prog, "uUv3"), [| 1u; 2u; 3u |])
        gl.Uniform4uiv(gl.GetUniformLocation(prog, "uUv4"), [| 1u; 2u; 3u; 4u |])

        let quad = [|
            -1.0f; -1.0f; 0.0f; 0.0f; 0.0f;
             1.0f; -1.0f; 0.0f; 0.0f; 0.0f;
             1.0f;  1.0f; 0.0f; 0.0f; 0.0f;
            -1.0f; -1.0f; 0.0f; 0.0f; 0.0f;
             1.0f;  1.0f; 0.0f; 0.0f; 0.0f;
            -1.0f;  1.0f; 0.0f; 0.0f; 0.0f
        |]
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (quad.Length * 4), Some (floatsToBytes quad), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 0u
        gl.VertexAttribPointer(0u, 2, GL_FLOAT, false, 20, 0UL)
        gl.EnableVertexAttribArray 1u
        gl.VertexAttribPointer(1u, 3, GL_FLOAT, false, 20, 8UL)

        gl.ClearBufferfv(GL_COLOR, 0, [| 0.0f; 0.0f; 0.0f; 1.0f |])
        gl.DepthRangef(0.0f, 1.0f)
        gl.PolygonOffset(1.0f, 1.0f)
        gl.Enable GL_POLYGON_OFFSET_FILL
        gl.Enable GL_STENCIL_TEST
        gl.StencilFunc(GL_ALWAYS, 1, 0xFFu)
        gl.StencilOp(GL_KEEP, GL_KEEP, GL_REPLACE)
        gl.StencilMask 0xFFu
        gl.DrawArrays(GL_TRIANGLES, 0, 6)
        gl.Disable GL_STENCIL_TEST
        gl.Disable GL_POLYGON_OFFSET_FILL

        let px = Array.zeroCreate<byte> (64 * 64 * 4)
        gl.ReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let i = (32 * 64 + 32) * 4
        let r, g, b, a = int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        if r < 250 || abs (g - 128) > 3 || abs (b - 64) > 3 || a <> 255 then
            Error (sprintf "uniform draw mismatch: (%d,%d,%d,%d)" r g b a)
        else Ok ())

// --- 9. ClearBufferfv / iv / uiv / fi ---------------------------------------

let private testGles3ClearBuffers () =
    withGl 32 32 (fun gl ->
        gl.ClearColor(0.1f, 0.2f, 0.3f, 1.0f)
        gl.ClearBufferfv(GL_COLOR, 0, [| 0.5f; 0.25f; 0.75f; 1.0f |])
        gl.ClearBufferfv(GL_DEPTH, 0, [| 0.5f |])
        gl.ClearBufferiv(GL_STENCIL, 0, [| 3 |])
        gl.ClearBufferuiv(GL_STENCIL, 0, [| 7u |])
        gl.ClearBufferfi(GL_DEPTH_STENCIL, 0, 0.8f, 2)
        let px = Array.zeroCreate<byte> (32 * 32 * 4)
        gl.ReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let r, g, b, a = int px.[0], int px.[1], int px.[2], int px.[3]
        if abs (r - 128) > 3 || abs (g - 64) > 3 || abs (b - 191) > 3 || a <> 255 then
            Error (sprintf "ClearBufferfv color mismatch: (%d,%d,%d,%d)" r g b a)
        else
        // Persistent ClearColor must remain untouched by ClearBufferfv
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.ReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let r2, g2, b2, _ = int px.[0], int px.[1], int px.[2], int px.[3]
        if abs (r2 - 26) > 3 || abs (g2 - 51) > 3 || abs (b2 - 77) > 3 then
            Error (sprintf "persistent ClearColor was clobbered: (%d,%d,%d)" r2 g2 b2)
        elif gl.GetError() <> GL_NO_ERROR then
            Error "unexpected GL error after ClearBuffer*"
        else Ok ())

// --- 10. Nested inout struct parameters with shadowed names ----------------

let private testGles3InOutShadowedStruct () =
    withGl 32 32 (fun gl ->
        let vs = """#version 300 es
in vec2 aPos;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""
        let fs = """#version 300 es
precision mediump float;
struct Material {
    vec4 Base;
};
out vec4 FragColor;
void setProps(inout Material material, vec4 c) {
    material.Base = c;
}
void setupMat(inout Material material) {
    setProps(material, vec4(1.0, 0.25, 0.5, 1.0));
}
void main() {
    Material material;
    material.Base = vec4(0.0, 0.0, 0.0, 1.0);
    setupMat(material);
    FragColor = material.Base;
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        let quad = [|
            -1.0f; -1.0f;
             1.0f; -1.0f;
             1.0f;  1.0f;
            -1.0f; -1.0f;
             1.0f;  1.0f;
            -1.0f;  1.0f
        |]
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (quad.Length * 4), Some (floatsToBytes quad), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 0u
        gl.VertexAttribPointer(0u, 2, GL_FLOAT, false, 8, 0UL)
        gl.ClearColor(0.0f, 0.0f, 0.0f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.DrawArrays(GL_TRIANGLES, 0, 6)
        let px = Array.zeroCreate<byte> (32 * 32 * 4)
        gl.ReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let i = (16 * 32 + 16) * 4
        let r, g, b, a = int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        if r < 250 || abs (g - 64) > 3 || abs (b - 128) > 3 || a <> 255 then
            Error (sprintf "inout shadowed struct mismatch: (%d,%d,%d,%d)" r g b a)
        elif gl.GetError() <> GL_NO_ERROR then
            Error "unexpected GL error after inout shadowed struct draw"
        else Ok ())

// --- 11. GL_TRIANGLE_FAN triangulation (non-indexed & indexed) --------------

let private testGles3TriangleFanQuad () =
    withGl 32 32 (fun gl ->
        let vs = """#version 300 es
in vec2 aPos;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""
        let fs = """#version 300 es
precision mediump float;
out vec4 FragColor;
void main() {
    FragColor = vec4(0.0, 1.0, 0.0, 1.0);
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        let quad = [| -1.0f; -1.0f;  1.0f; -1.0f;  1.0f; 1.0f;  -1.0f; 1.0f |]
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (quad.Length * 4), Some (floatsToBytes quad), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 0u
        gl.VertexAttribPointer(0u, 2, GL_FLOAT, false, 8, 0UL)

        let checkAllGreen label =
            let px = Array.zeroCreate<byte> (32 * 32 * 4)
            gl.ReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, px)
            let pts = [ (4, 4); (27, 4); (27, 27); (4, 27) ]
            pts |> List.tryPick (fun (x, y) ->
                let i = (y * 32 + x) * 4
                let r, g, b, a = int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
                if r > 3 || g < 250 || b > 3 || a <> 255 then
                    Some (sprintf "%s pixel (%d,%d) mismatch: (%d,%d,%d,%d)" label x y r g b a)
                else Option.None)

        gl.ClearColor(0.0f, 0.0f, 0.0f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.DrawArrays(GL_TRIANGLE_FAN, 0, 4)
        match checkAllGreen "DrawArrays" with
        | Some e -> Error e
        | Option.None ->
        let idx = [| 0us; 1us; 2us; 3us |]
        let ibBytes = Array.zeroCreate<byte> (idx.Length * 2)
        Buffer.BlockCopy(idx, 0, ibBytes, 0, ibBytes.Length)
        let ibo = gl.CreateBuffer()
        gl.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo)
        gl.BufferData(GL_ELEMENT_ARRAY_BUFFER, uint64 ibBytes.Length, Some ibBytes, GL_STATIC_DRAW)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.DrawElements(GL_TRIANGLE_FAN, 4, GL_UNSIGNED_SHORT, 0UL)
        match checkAllGreen "DrawElements" with
        | Some e -> Error e
        | Option.None ->
        if gl.GetError() <> GL_NO_ERROR then Error "unexpected GL error after GL_TRIANGLE_FAN"
        else Ok ())

// --- 12. Disabled vertex attribute via VertexAttrib4f -----------------------

let private testGles3DisabledVertexAttrib4f () =
    withGl 32 32 (fun gl ->
        let vs = """#version 300 es
in vec2 aPos;
in vec4 aColor;
out vec4 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""
        let fs = """#version 300 es
precision mediump float;
in vec4 vColor;
out vec4 FragColor;
void main() {
    FragColor = vColor;
}
"""
        match linkProgram gl vs fs with
        | Error e -> Error e
        | Ok prog ->
        gl.UseProgram prog
        let quad = [| -1.0f; -1.0f;  1.0f; -1.0f;  1.0f; 1.0f;  -1.0f; 1.0f |]
        let vbo = gl.CreateBuffer()
        gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
        gl.BufferData(GL_ARRAY_BUFFER, uint64 (quad.Length * 4), Some (floatsToBytes quad), GL_STATIC_DRAW)
        gl.EnableVertexAttribArray 0u
        gl.VertexAttribPointer(0u, 2, GL_FLOAT, false, 8, 0UL)
        gl.DisableVertexAttribArray 1u
        gl.VertexAttrib4f(1u, 0.25f, 0.75f, 1.0f, 1.0f)

        gl.ClearColor(0.0f, 0.0f, 0.0f, 1.0f)
        gl.Clear GL_COLOR_BUFFER_BIT
        gl.DrawArrays(GL_TRIANGLE_FAN, 0, 4)
        let px = Array.zeroCreate<byte> (32 * 32 * 4)
        gl.ReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, px)
        let i = (16 * 32 + 16) * 4
        let r, g, b, a = int px.[i], int px.[i + 1], int px.[i + 2], int px.[i + 3]
        if abs (r - 64) > 3 || abs (g - 191) > 3 || b < 250 || a <> 255 then
            Error (sprintf "disabled attrib4f mismatch: (%d,%d,%d,%d)" r g b a)
        elif gl.GetError() <> GL_NO_ERROR then
            Error "unexpected GL error after disabled attrib4f draw"
        else Ok ())

let tests : (string * (unit -> Result<unit, string>)) list = [
    "glsl_es300_compile_features", testGlslEs300Features
    "gles3_clear_and_readpixels", testGles3Clear
    "gles3_glsl_es100_rgb_triangle", testGles3Es100Triangle
    "gles3_glsl_es300_mat4_ubo_texture_depth", testGles3Es300Mat4UboTexDepth
    "gles3_fbo_render_to_texture", testGles3FboRenderToTexture
    "gles3_instanced_draw", testGles3InstancedDraw
    "gles3_texstorage_and_blit_framebuffer", testGles3TexStorageAndBlit
    "gles3_uniforms_state_and_reflection", testGles3UniformsAndReflection
    "gles3_clear_buffers", testGles3ClearBuffers
    "gles3_inout_shadowed_struct", testGles3InOutShadowedStruct
    "gles3_triangle_fan_quad", testGles3TriangleFanQuad
    "gles3_disabled_vertex_attrib_4f", testGles3DisabledVertexAttrib4f
]
