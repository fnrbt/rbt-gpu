module Gpu.VirglTests

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.Gles3.GlConstants
open Rbt.Gpu.Gles3.Gles3Context

// --- Recording & validating in-memory VirGL transport -----------------------

type private RecordedVirglTransport() =
    let resources = Dictionary<uint32, VirglResourceDesc * byte[]>()
    let streams = List<uint32[]>()
    let decoded = List<DecodedCommand>()
    let createdObjects = HashSet<int * uint32>()
    let destroyedObjects = List<int * uint32>()
    let mutable nextFence = 1UL
    let mutable lastErr : string option = Option.None

    member _.Resources = resources
    member _.Streams = streams
    member _.Decoded = decoded
    member _.CreatedObjects = createdObjects
    member _.DestroyedObjects = destroyedObjects
    member _.LastError = lastErr

    member _.HasCmd (cmd: int) =
        decoded |> Seq.exists (fun d -> d.Cmd = cmd)

    member _.HasCreateObj (objType: int) =
        decoded |> Seq.exists (fun d -> d.Cmd = ContextCmd.CreateObject && d.ObjType = objType)

    member _.ExtractShaderTexts () : string list =
        let out = List<string>()
        for words in streams do
            match decodeAndValidateStream words with
            | Error _ -> ()
            | Ok cmds ->
                for c in cmds do
                    if c.Cmd = ContextCmd.CreateObject && c.ObjType = ObjectType.Shader then
                        let textLen = int (words.[c.Offset + 3] &&& 0x7FFFFFFFu)
                        let nBytes = max 0 (textLen - 1)
                        let bs = Array.zeroCreate<byte> nBytes
                        for i in 0 .. nBytes - 1 do
                            let w = words.[c.Offset + 6 + (i >>> 2)]
                            bs.[i] <- byte ((w >>> ((i &&& 3) <<< 3)) &&& 0xFFu)
                        out.Add(Text.Encoding.ASCII.GetString bs)
        List.ofSeq out

    interface IVirglTransport with
        member _.DeviceName = "MockVirgl"

        member _.CreateResource(resId, desc) =
            let bpp =
                match desc.Format with
                | f when f = Pipe.FmtR8Unorm -> 1
                | f when f = Pipe.FmtR16G16B16A16Float -> 8
                | f when f = Pipe.FmtR32G32B32A32Float -> 16
                | _ -> 4
            let sz =
                if desc.Target = Pipe.Buffer then int desc.Width
                else int (max 1u desc.Width) * int (max 1u desc.Height) * bpp
            resources.[resId] <- (desc, Array.zeroCreate<byte> (max 16 sz))

        member _.DestroyResource(resId) =
            resources.Remove resId |> ignore

        member _.UploadResource(resId, _level, x, y, _z, w, h, _d, stride, data) =
            match resources.TryGetValue resId with
            | true, (desc, buf) ->
                if desc.Target = Pipe.Buffer then
                    let n = min data.Length (buf.Length - int x)
                    if n > 0 then Buffer.BlockCopy(data, 0, buf, int x, n)
                else
                    let rowBytes = int stride
                    for row in 0 .. int h - 1 do
                        let dstOff = (int y + row) * int desc.Width * 4 + int x * 4
                        let srcOff = row * rowBytes
                        if srcOff >= 0 && dstOff >= 0 && srcOff + rowBytes <= data.Length && dstOff + rowBytes <= buf.Length then
                            Buffer.BlockCopy(data, srcOff, buf, dstOff, rowBytes)
            | _ -> ()

        member _.DownloadResource(resId, _level, x, y, _z, w, h, _d, stride, dst) =
            match resources.TryGetValue resId with
            | true, (desc, buf) ->
                if desc.Target = Pipe.Buffer then
                    let n = min dst.Length (buf.Length - int x)
                    if n > 0 then Buffer.BlockCopy(buf, int x, dst, 0, n)
                else
                    let rowBytes = int stride
                    for row in 0 .. int h - 1 do
                        let srcOff = (int y + row) * int desc.Width * 4 + int x * 4
                        let dstOff = row * rowBytes
                        if srcOff >= 0 && dstOff >= 0 && srcOff + rowBytes <= buf.Length && dstOff + rowBytes <= dst.Length then
                            Buffer.BlockCopy(buf, srcOff, dst, dstOff, rowBytes)
            | _ -> ()

        member _.Submit3d(words) =
            streams.Add words
            match decodeAndValidateStream words with
            | Error e ->
                lastErr <- Some e
                failwithf "invalid VirGL3D SUBMIT_3D stream: %s" e
            | Ok cmds ->
                for c in cmds do
                    decoded.Add c
                    if c.Cmd = ContextCmd.CreateObject then
                        createdObjects.Add(c.ObjType, words.[c.Offset + 1]) |> ignore
                    elif c.Cmd = ContextCmd.DestroyObject then
                        destroyedObjects.Add(c.ObjType, words.[c.Offset + 1])
            let f = nextFence in nextFence <- nextFence + 1UL
            f

        member _.WaitFence(_fence, _timeoutNs) = true

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private ushortsToBytes (xs: uint16[]) =
    let bs = Array.zeroCreate<byte> (xs.Length * 2)
    Buffer.BlockCopy(xs, 0, bs, 0, bs.Length)
    bs

// --- 1. TGSI emission: Quotation compute kernel -----------------------------

let private testTgsiQuotationCompute () : Result<unit, string> =
    let q =
        <@ fun (a: Quotation.Buf<int32>)
               (b: Quotation.Buf<int32>)
               (c: Quotation.Buf<int32>) ->
              let i = Quotation.workitemX ()
              c.[i] <- a.[i] + b.[i] @>
    let k = Quotation.Compile.kernel "vadd" (64, 1, 1) q.Raw
    match emitTgsi k with
    | Error e -> Error e
    | Ok text ->
        if not (text.StartsWith("COMP\n")) then Error "expected COMP header"
        elif not (text.Contains("PROPERTY CS_FIXED_BLOCK_WIDTH 64")) then Error "missing block width"
        elif not (text.Contains("DCL SV[0], THREAD_ID")) then Error "missing THREAD_ID SV"
        elif not (text.Contains("DCL BUFFER[0]")) then Error "missing BUFFER[0]"
        elif not (text.Contains("DCL BUFFER[2]")) then Error "missing BUFFER[2]"
        elif not (text.Contains("LOAD ")) || not (text.Contains("STORE ")) then Error "missing LOAD/STORE"
        elif not (text.Contains("UADD ")) then Error "missing UADD"
        elif not (text.Contains("END\n")) then Error "missing END"
        else Ok ()

// --- 2. TGSI emission: Quotation with control flow (if/else) ----------------

let private testTgsiQuotationControlFlow () : Result<unit, string> =
    let q =
        <@ fun (a: Quotation.Buf<int32>)
               (c: Quotation.Buf<int32>) ->
              let i = Quotation.workitemX ()
              let x = a.[i]
              if x > 0 then c.[i] <- x * 2
              else c.[i] <- -x @>
    let k = Quotation.Compile.kernel "abs_like" (64, 1, 1) q.Raw
    match emitTgsi k with
    | Error e -> Error e
    | Ok text ->
        if not (text.Contains("UIF ")) || not (text.Contains("ELSE")) || not (text.Contains("ENDIF")) then
            Error (sprintf "missing control flow ops:\n%s" text)
        else Ok ()

// --- 3. TGSI emission: GLSL ES 1.00 VS + FS ---------------------------------

let private testTgsiGlslEs100 () : Result<unit, string> =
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
    match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Vertex) vs,
          Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) fs with
    | Error e, _ | _, Error e -> Error e
    | Ok vsC, Ok fsC ->
    match emitTgsi vsC.Kernel, emitTgsi fsC.Kernel with
    | Error e, _ | _, Error e -> Error e
    | Ok vsT, Ok fsT ->
        if not (vsT.StartsWith("VERT\n")) then Error "VS missing VERT header"
        elif not (vsT.Contains("POSITION")) then Error "VS missing POSITION output"
        elif not (vsT.Contains("GENERIC[0]")) then Error "VS missing GENERIC[0]"
        elif not (fsT.StartsWith("FRAG\n")) then Error "FS missing FRAG header"
        elif not (fsT.Contains("COLOR")) then Error "FS missing COLOR output"
        elif not (fsT.Contains("END\n")) then Error "FS missing END"
        else Ok ()

// --- 4. TGSI emission: GLSL ES 3.00 mat4 UBO + texture + depth --------------

let private testTgsiGlslEs300UboMat4TexDepth () : Result<unit, string> =
    let vs = """#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
out vec2 vUv;
layout(std140) uniform Scene {
    mat4 mvp;
    vec4 tint;
};
void main() {
    vUv = aUv;
    gl_Position = mvp * vec4(aPos, 1.0);
}
"""
    let fs = """#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
layout(std140) uniform Scene {
    mat4 mvp;
    vec4 tint;
};
uniform sampler2D uTex;
void main() {
    vec4 t = texture(uTex, vUv) * tint;
    gl_FragDepth = vUv.y;
    fragColor = t;
}
"""
    match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Vertex) vs,
          Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) fs with
    | Error e, _ | _, Error e -> Error e
    | Ok vsC, Ok fsC ->
    match emitTgsiWithInfo vsC.Kernel, emitTgsiWithInfo fsC.Kernel with
    | Error e, _ | _, Error e -> Error e
    | Ok vsT, Ok fsT ->
        if not (vsT.Text.Contains("DCL CONST[1][")) then Error "VS missing uniform buffer"
        elif not (fsT.Text.Contains("DCL SAMP[0]")) then Error "FS missing SAMP[0]"
        elif not (fsT.Text.Contains("DCL SVIEW[0], 2D, FLOAT")) then Error "FS missing SVIEW[0]"
        elif not (fsT.Text.Contains("TEX ")) then Error "FS missing TEX"
        elif not (fsT.Text.Contains(".z, POSITION")) then Error "FS missing fragment depth output"
        elif not (fsT.Text.Contains("PROPERTY FS_DEPTH_LAYOUT 1")) then Error "FS missing depth layout property"
        else Ok ()

// --- 5. TGSI emission: WGSL mat4 UBO + textureSample + select ---------------

let private testTgsiWgslTexturedUbo () : Result<unit, string> =
    let src = """
struct Scene {
    mvp: mat4x4<f32>,
    tint: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    var out: VsOut;
    out.pos = scene.mvp * vec4<f32>(pos, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(tex, smp, in.uv) * scene.tint;
    let solid = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    return select(solid, sampled, in.uv.x > 0.5);
}
"""
    match Gpu.Wgsl.compileModule src with
    | Error e -> Error e
    | Ok m ->
    let vsEp = m.EntryPoints |> List.find (fun e -> e.Name = "vs_main")
    let fsEp = m.EntryPoints |> List.find (fun e -> e.Name = "fs_main")
    match emitTgsi vsEp.Kernel, emitTgsi fsEp.Kernel with
    | Error e, _ | _, Error e -> Error e
    | Ok vsT, Ok fsT ->
        if not (vsT.StartsWith("VERT\n")) || not (vsT.Contains("CONST[1]")) then Error "WGSL VS TGSI invalid"
        elif not (fsT.StartsWith("FRAG\n")) || not (fsT.Contains("TEX ")) || not (fsT.Contains("UCMP ")) then
            Error (sprintf "WGSL FS TGSI invalid:\n%s" fsT)
        else Ok ()

// --- 6. VirglDevice.buildSampleSceneWords() packet validation ---------------

let private testVirglSampleSceneWords () : Result<unit, string> =
    let words = VirglDevice.buildSampleSceneWords ()
    match decodeAndValidateStream words with
    | Error e -> Error e
    | Ok cmds ->
        let has cmd = cmds |> List.exists (fun c -> c.Cmd = cmd)
        let hasObj obj = cmds |> List.exists (fun c -> c.Cmd = ContextCmd.CreateObject && c.ObjType = obj)
        if not (hasObj ObjectType.Surface) then Error "missing CREATE SURFACE"
        elif not (hasObj ObjectType.Blend) then Error "missing CREATE BLEND"
        elif not (hasObj ObjectType.Dsa) then Error "missing CREATE DSA"
        elif not (hasObj ObjectType.Rasterizer) then Error "missing CREATE RASTERIZER"
        elif not (hasObj ObjectType.VertexElements) then Error "missing CREATE VERTEX_ELEMENTS"
        elif not (hasObj ObjectType.Shader) then Error "missing CREATE SHADER"
        elif not (has ContextCmd.SetFramebufferState) then Error "missing SET_FRAMEBUFFER_STATE"
        elif not (has ContextCmd.SetViewportState) then Error "missing SET_VIEWPORT_STATE"
        elif not (has ContextCmd.Clear) then Error "missing CLEAR"
        elif not (has ContextCmd.ResourceInlineWrite) then Error "missing RESOURCE_INLINE_WRITE"
        elif not (has ContextCmd.SetVertexBuffers) then Error "missing SET_VERTEX_BUFFERS"
        elif not (has ContextCmd.BindShader) then Error "missing BIND_SHADER"
        elif not (has ContextCmd.SetScissorState) then Error "missing SET_SCISSOR_STATE"
        elif not (has ContextCmd.DrawVbo) then Error "missing DRAW_VBO"
        else Ok ()

// --- 7. VirglCommandBuffer covers all protocol opcodes ----------------------

let private testVirglAllOpcodesValidate () : Result<unit, string> =
    let cb = VirglCommandBuffer()
    cb.CreateBlend(1u, ColorWriteMask.All, Option.None)
    cb.CreateRasterizer(2u, true, CullMode.Back, true, true)
    cb.CreateDsa(3u, true, true, CompareFunction.Less)
    cb.CreateShader(4u, Pipe.ShaderVertex, "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\n0: MOV OUT[0], IN[0]\n1: END\n", 0u)
    cb.CreateVertexElements(5u, [| (0u, 0u, 0u, Pipe.FmtR32G32B32A32Float) |])
    cb.CreateSamplerView(6u, 10u, Pipe.FmtR8G8B8A8Unorm, Pipe.Texture2D, 0u, 0u, 0u, 0u, Pipe.SwizzleIdentityRgba)
    cb.CreateSamplerState(7u, Pipe.WrapClampToEdge, Pipe.WrapClampToEdge, Pipe.WrapClampToEdge, Pipe.FilterNearest, Pipe.FilterNearest, Pipe.MipFilterNone, 1u, Option.None)
    cb.CreateSurface(8u, 11u, Pipe.FmtB8G8R8A8Unorm, 0u, 0u, 0u)
    cb.BindObject(ObjectType.Blend, 1u)
    cb.BindObject(ObjectType.Rasterizer, 2u)
    cb.BindObject(ObjectType.Dsa, 3u)
    cb.BindObject(ObjectType.VertexElements, 5u)
    cb.SetViewportState(0u, 80.0f, 60.0f, 0.5f, 80.0f, 60.0f, 0.5f)
    cb.SetFramebufferState(0u, [| 8u |])
    cb.SetVertexBuffers [| (16u, 0u, 12u) |]
    cb.SetIndexBuffer(Some (13u, 2u, 0u))
    cb.SetConstantBuffer(Pipe.ShaderVertex, 0u, floatsToBytes [| 1.0f; 0.0f; 0.0f; 1.0f |])
    cb.SetUniformBuffer(Pipe.ShaderFragment, 1u, 0u, 64u, 14u)
    cb.SetSamplerViews(Pipe.ShaderFragment, 0u, [| 6u |])
    cb.BindSamplerStates(Pipe.ShaderFragment, 0u, [| 7u |])
    cb.SetScissorState(0u, 0u, 0u, 160u, 120u)
    cb.SetBlendColor(1.0f, 1.0f, 1.0f, 1.0f)
    cb.SetStencilRef(1u, 1u)
    cb.BindShader(4u, Pipe.ShaderVertex)
    cb.Clear(Pipe.ClearColor0 ||| Pipe.ClearDepth, 0.0f, 0.0f, 0.0f, 1.0f, 1.0, 0u)
    cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, true, 1u, 0, 0u, 0u, 2u)
    cb.ResourceInlineWrite(12u, 0u, 0u, 16u, 0u, 0u, 0u, 0u, 16u, 1u, 1u, [| 1uy; 2uy; 3uy; 4uy |])
    cb.Blit(0xFu, Pipe.FilterNearest, false, 0u, 0u, 16u, 16u, 11u, 0u, Pipe.FmtB8G8R8A8Unorm, 0u, 0u, 0u, 16u, 16u, 1u, 10u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 16u, 16u, 1u)
    cb.DestroyObject(ObjectType.Blend, 1u)
    match decodeAndValidateStream (cb.ToArray()) with
    | Error e -> Error e
    | Ok cmds when cmds.Length <> 29 -> Error (sprintf "expected 29 commands, got %d" cmds.Length)
    | Ok _ -> Ok ()

// --- 8. Gles3Context running end-to-end on VirglDevice ----------------------

let private testGles3OnVirglDevice () : Result<unit, string> =
    let transport = RecordedVirglTransport()
    use dev = new VirglDevice(transport) :> IGpuDevice
    use gl = new Gles3Context(dev, 128, 128)

    let vs = """#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
out vec2 vUv;
layout(std140) uniform Transform {
    mat4 mvp;
    vec4 tint;
};
void main() {
    vUv = aUv;
    gl_Position = mvp * vec4(aPos, 1.0);
}
"""
    let fs = """#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
layout(std140) uniform Transform {
    mat4 mvp;
    vec4 tint;
};
uniform sampler2D uTex;
void main() {
    fragColor = texture(uTex, vUv) * tint;
}
"""
    let vsId = gl.CreateShader GL_VERTEX_SHADER
    gl.ShaderSource(vsId, vs); gl.CompileShader vsId
    if not (gl.GetShaderCompileStatus vsId) then Error (gl.GetShaderInfoLog vsId)
    else
    let fsId = gl.CreateShader GL_FRAGMENT_SHADER
    gl.ShaderSource(fsId, fs); gl.CompileShader fsId
    if not (gl.GetShaderCompileStatus fsId) then Error (gl.GetShaderInfoLog fsId)
    else
    let prog = gl.CreateProgram()
    gl.AttachShader(prog, vsId); gl.AttachShader(prog, fsId)
    gl.LinkProgram prog
    if not (gl.GetProgramLinkStatus prog) then Error (gl.GetProgramInfoLog prog)
    else
    gl.UseProgram prog
    let ubo = gl.CreateBuffer()
    gl.BindBuffer(GL_UNIFORM_BUFFER, ubo)
    gl.BufferData(GL_UNIFORM_BUFFER, 80UL, Some (floatsToBytes [|
        1.0f; 0.0f; 0.0f; 0.0f;
        0.0f; 1.0f; 0.0f; 0.0f;
        0.0f; 0.0f; 1.0f; 0.0f;
        0.0f; 0.0f; 0.0f; 1.0f;
        1.0f; 0.5f; 0.5f; 1.0f
    |]), GL_STATIC_DRAW)
    let blkIdx = gl.GetUniformBlockIndex(prog, "Transform")
    gl.UniformBlockBinding(prog, blkIdx, 0u)
    gl.BindBufferBase(GL_UNIFORM_BUFFER, 0u, ubo)

    let texData = Array.init (4 * 4 * 4) (fun i -> if i % 4 = 3 then 255uy else 180uy)
    let tex = gl.CreateTexture()
    gl.ActiveTexture GL_TEXTURE0
    gl.BindTexture(GL_TEXTURE_2D, tex)
    gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, Some texData)
    gl.Uniform1i(gl.GetUniformLocation(prog, "uTex"), 0)

    let verts = [|
        -0.5f; -0.5f; 0.0f;  0.0f; 0.0f;
         0.5f; -0.5f; 0.0f;  1.0f; 0.0f;
         0.5f;  0.5f; 0.0f;  1.0f; 1.0f;
        -0.5f;  0.5f; 0.0f;  0.0f; 1.0f
    |]
    let idxs = [| 0us; 1us; 2us; 0us; 2us; 3us |]
    let vbo = gl.CreateBuffer()
    gl.BindBuffer(GL_ARRAY_BUFFER, vbo)
    gl.BufferData(GL_ARRAY_BUFFER, uint64 (verts.Length * 4), Some (floatsToBytes verts), GL_STATIC_DRAW)
    let ebo = gl.CreateBuffer()
    gl.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
    gl.BufferData(GL_ELEMENT_ARRAY_BUFFER, uint64 (idxs.Length * 2), Some (ushortsToBytes idxs), GL_STATIC_DRAW)
    gl.EnableVertexAttribArray 0u
    gl.VertexAttribPointer(0u, 3, GL_FLOAT, false, 20, 0UL)
    gl.EnableVertexAttribArray 1u
    gl.VertexAttribPointer(1u, 2, GL_FLOAT, false, 20, 12UL)

    gl.Enable GL_DEPTH_TEST
    gl.DepthFunc GL_LESS
    gl.ClearColor(0.0f, 0.2f, 0.4f, 1.0f)
    gl.ClearDepth 1.0f
    gl.Clear (GL_COLOR_BUFFER_BIT ||| GL_DEPTH_BUFFER_BIT)
    gl.DrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0UL)

    let px = Array.zeroCreate<byte> (128 * 128 * 4)
    gl.ReadPixels(0, 0, 128, 128, GL_RGBA, GL_UNSIGNED_BYTE, px)

    if transport.LastError.IsSome then Error transport.LastError.Value
    elif not (transport.HasCreateObj ObjectType.Shader) then Error "missing shader creation"
    elif not (transport.HasCreateObj ObjectType.SamplerView) then Error "missing sampler view creation"
    elif not (transport.HasCreateObj ObjectType.SamplerState) then Error "missing sampler state creation"
    elif not (transport.HasCreateObj ObjectType.Surface) then Error "missing surface creation"
    elif not (transport.HasCmd ContextCmd.SetFramebufferState) then Error "missing SET_FRAMEBUFFER_STATE"
    elif not (transport.HasCmd ContextCmd.SetConstantBuffer) && not (transport.HasCmd ContextCmd.SetUniformBuffer) then
        Error "missing UBO/constant buffer bind"
    elif not (transport.HasCmd ContextCmd.SetSamplerViews) then Error "missing SET_SAMPLER_VIEWS"
    elif not (transport.HasCmd ContextCmd.BindSamplerStates) then Error "missing BIND_SAMPLER_STATES"
    elif not (transport.HasCmd ContextCmd.SetIndexBuffer) then Error "missing SET_INDEX_BUFFER"
    elif not (transport.HasCmd ContextCmd.SetVertexBuffers) then Error "missing SET_VERTEX_BUFFERS"
    elif not (transport.HasCmd ContextCmd.Clear) then Error "missing CLEAR"
    elif not (transport.HasCmd ContextCmd.DrawVbo) then Error "missing DRAW_VBO"
    else
        let texts = transport.ExtractShaderTexts ()
        if texts.Length < 2 then Error (sprintf "expected >=2 shader TGSI texts, got %d" texts.Length)
        else
        // Dispose should flush destroyed objects cleanly
        gl.DeleteProgram prog
        dev.WaitIdle()
        if transport.DestroyedObjects.Count = 0 then Error "expected DESTROY_OBJECT commands after DeleteProgram + WaitIdle"
        else Ok ()

let private testTextureSubresources () =
    let transport = RecordedVirglTransport()
    use dev = new VirglDevice(transport) :> IGpuDevice
    let tex = dev.CreateTexture {
        Width = 16u; Height = 8u; DepthOrArrayLayers = 3u; MipLevelCount = 3u
        Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
        Usage = TextureUsage.RenderAttachment; Label = "array" }
    let desc, _ = transport.Resources.Values |> Seq.exactlyOne
    let enc = dev.CreateCommandEncoder()
    let clear level layer =
        let view = dev.CreateTextureView(tex, {
            Format = Option.None; BaseMipLevel = level; MipLevelCount = 1u
            BaseArrayLayer = layer; ArrayLayerCount = 1u })
        let pass = enc.BeginRenderPass {
            Label = "layer"; DepthStencilAttachment = Option.None
            ColorAttachments = [| { View = view; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                                    ClearValue = { R = 0.5f; G = 0.0f; B = 0.0f; A = 1.0f } } |] }
        pass.End()
    clear 0u 1u
    clear 2u 2u
    dev.Submit [| enc.Finish() |] |> ignore
    let words = transport.Streams |> Seq.exactlyOne
    let surfaces =
        [ for c in transport.Decoded do
              if c.Cmd = ContextCmd.CreateObject && c.ObjType = ObjectType.Surface then
                  yield words.[c.Offset + 1], words.[c.Offset + 4], words.[c.Offset + 5] ]
    let scissors =
        [ for c in transport.Decoded do
              if c.Cmd = ContextCmd.SetScissorState then yield words.[c.Offset + 3] ]
    dev.DestroyTexture tex
    if desc.Target <> Pipe.Texture2DArray || desc.ArraySize <> 3u || desc.Depth <> 1u then
        Error "wrong Gallium target for 2D array"
    elif scissors <> [0x00080010u; 0x00020004u] then Error "render extent did not follow mip"
    else
        match surfaces with
        | [(a, 0u, 0x00010001u); (b, 2u, 0x00020002u)] when a <> b ->
            if transport.DestroyedObjects.Contains((ObjectType.Surface, a)) &&
               transport.DestroyedObjects.Contains((ObjectType.Surface, b)) && transport.Resources.Count = 0 then Ok ()
            else Error "texture release did not retire both views"
        | _ -> Error (sprintf "aliased texture surfaces: %A" surfaces)

let private testPaddedTextureCopies () =
    let transport = RecordedVirglTransport()
    use dev = new VirglDevice(transport) :> IGpuDevice
    let tex = dev.CreateTexture {
        Width = 4u; Height = 2u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
        Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
        Usage = TextureUsage.CopySrc ||| TextureUsage.CopyDst; Label = "texture" }
    let src = dev.CreateBuffer { Size = 24UL; Usage = BufferUsage.CopySrc; Label = "src" }
    let dst = dev.CreateBuffer { Size = 24UL; Usage = BufferUsage.CopyDst; Label = "dst" }
    let data = Array.init 24 byte
    dev.WriteBuffer(src, 0UL, data)
    dev.WriteBuffer(dst, 0UL, Array.create 24 0xffuy)
    let enc = dev.CreateCommandEncoder()
    enc.CopyBufferToTexture(src, 4UL, 12u, tex, 1u, 0u, 2u, 2u)
    enc.CopyTextureToBuffer(tex, 1u, 0u, 2u, 2u, dst, 4UL, 12u)
    dev.Submit [|enc.Finish()|] |> ignore
    let actual = Array.zeroCreate<byte> 24
    dev.ReadBuffer(dst, 0UL, actual)
    let expected = Array.init 24 (fun i -> if i % 12 < 4 then 0xffuy else data.[i])
    if actual = expected then Ok () else Error (sprintf "padded texture copy: %A" actual)

let tests : (string * (unit -> Result<unit, string>)) list = [
    "virgl_tgsi_quotation_compute", testTgsiQuotationCompute
    "virgl_tgsi_quotation_control_flow", testTgsiQuotationControlFlow
    "virgl_tgsi_glsl_es100", testTgsiGlslEs100
    "virgl_tgsi_glsl_es300_ubo_mat4_tex_depth", testTgsiGlslEs300UboMat4TexDepth
    "virgl_tgsi_wgsl_textured_ubo", testTgsiWgslTexturedUbo
    "virgl_sample_scene_words_valid", testVirglSampleSceneWords
    "virgl_all_opcodes_validate", testVirglAllOpcodesValidate
    "virgl_gles3_end_to_end", testGles3OnVirglDevice
    "virgl_texture_subresources", testTextureSubresources
    "virgl_padded_texture_copies", testPaddedTextureCopies
]
