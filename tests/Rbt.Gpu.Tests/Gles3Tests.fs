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

let tests : (string * (unit -> Result<unit, string>)) list = [
    "glsl_es300_compile_features", testGlslEs300Features
    "gles3_clear_and_readpixels", testGles3Clear
    "gles3_glsl_es100_rgb_triangle", testGles3Es100Triangle
    "gles3_glsl_es300_mat4_ubo_texture_depth", testGles3Es300Mat4UboTexDepth
    "gles3_fbo_render_to_texture", testGles3FboRenderToTexture
    "gles3_instanced_draw", testGles3InstancedDraw
]
