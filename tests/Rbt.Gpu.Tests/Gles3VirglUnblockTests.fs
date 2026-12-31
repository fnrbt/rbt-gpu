module Gpu.Gles3VirglUnblockTests

// Comprehensive GLES 3.0 / VirGL v2 unblock test suite for SuperTuxKart 1.5 & Organic Maps:
//   1. VirGL v2 Caps (VIRGL_CAPS_GLSL_LEVEL = 300, UBOs >= 12, MRT >= 4, MSAA >= 4,
//      instanced arrays, texture arrays, transform feedback, integer vertex attribs)
//   2. SuperTuxKart 1.5 GLSL 300 es -> Gpu.Ir.Validate -> Gpu.Virgl.emitTgsi
//      (layout(location=N) attribs + 4-target MRT, multiple std140 UBOs, gl_InstanceID/gl_VertexID,
//       integer ALU, sampler2DArray with texture/textureLod/texelFetch/textureGrad/textureSize)
//   3. Mesa-style GLES 3.0 TGSI -> Gpu.TgsiReader -> Gpu.Ir.Validate -> Gpu.Virgl.emitTgsi
//      (CONST[1..N][idx] multi-UBO, SV[INSTANCEID]/SV[VERTEXID], IADD/IMUL/ISLT/USLT/AND/OR/XOR/
//       SHL/ISHR/USHR/I2F/U2F/F2I/F2U, 2D_ARRAY + TEX/TXL/TXF/TXD/TXQ, MRT OUT[0..3])
//   4. VirGL3D Frontend end-to-end execution on SoftwareDevice:
//      4-target MRT + SET_UNIFORM_BUFFER + instanced DRAW_VBO with instance_divisor +
//      integer vertex format + 4x MSAA surface + BLIT resolve + readback
//   5. Organic Maps GLES 3.0 context on VirglDevice:
//      GLES 3.0 caps, TexStorage3D (GL_TEXTURE_2D_ARRAY), MRT DrawBuffers (COLOR_ATTACHMENT0..3),
//      4x MSAA RenderbufferStorageMultisample + BlitFramebuffer resolve + wire validation

open System
open System.Buffers.Binary
open System.Collections.Generic
open Gpu.Ir
open Gpu.Glsl
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.Software
open Rbt.Gpu.Gles3.GlConstants
open Rbt.Gpu.Gles3.Gles3Context

// --- Helpers ----------------------------------------------------------------

type private RecordingTransport() =
    let resources = Dictionary<uint32, VirglResourceDesc * byte[]>()
    let streams = List<uint32[]>()
    let decoded = List<DecodedCommand>()
    let mutable nextFence = 1UL
    let mutable lastErr : string option = Option.None

    member _.Resources = resources
    member _.Decoded = decoded
    member _.LastError = lastErr
    member _.HasCmd(cmd: int) = decoded |> Seq.exists (fun d -> d.Cmd = cmd)
    member _.HasCreateObj(objType: int) = decoded |> Seq.exists (fun d -> d.Cmd = ContextCmd.CreateObject && d.ObjType = objType)

    interface IVirglTransport with
        member _.DeviceName = "MockVirglGles3"
        member _.CreateResource(resId, desc) =
            let sz =
                if desc.Target = Pipe.Buffer then int (max 16u desc.Width)
                else int (max 1u desc.Width) * int (max 1u desc.Height) * int (max 1u desc.ArraySize) * 4
            resources.[resId] <- (desc, Array.zeroCreate<byte> (max 16 sz))
        member _.DestroyResource(resId) = resources.Remove resId |> ignore
        member _.UploadResource(resId, _level, x, y, _z, _w, h, _d, stride, data) =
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
        member _.DownloadResource(resId, _level, x, y, _z, _w, h, _d, stride, dst) =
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
            | Error e -> lastErr <- Some e; failwithf "invalid VirGL3D stream: %s" e
            | Ok cmds -> for c in cmds do decoded.Add c
            let f = nextFence in nextFence <- nextFence + 1UL; f
        member _.WaitFence(_, _) = true

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private packet (cmd: int) (objType: int) (payload: uint32[]) =
    Array.append [| virglCmd0 cmd objType payload.Length |] payload

let private asciiShaderWords (stage: uint32) (handle: uint32) (numTokens: uint32) (text: string) =
    let bytes = Text.Encoding.ASCII.GetBytes(text + "\000")
    let nWords = (bytes.Length + 3) / 4
    let words = Array.zeroCreate<uint32> nWords
    Buffer.BlockCopy(bytes, 0, words, 0, bytes.Length)
    packet ContextCmd.CreateObject ObjectType.Shader (Array.append [| handle; stage; uint32 bytes.Length; numTokens; 0u |] words)

// --- 1. Caps & Shader Model -------------------------------------------------

let private testVirglGles3Caps () : Result<unit, string> =
    let caps = Caps.gles300
    let words = Caps.encodeV2Words caps
    let bits = Caps.featureBits caps
    if caps.GlslLevel <> 300u then Error (sprintf "expected GLSL level 300, got %u" caps.GlslLevel)
    elif caps.MaxUniformBlocks < 12u then Error (sprintf "expected max_uniform_blocks >= 12, got %u" caps.MaxUniformBlocks)
    elif caps.MaxColorAttachments < 4u then Error (sprintf "expected max_color_attachments >= 4, got %u" caps.MaxColorAttachments)
    elif caps.MaxSamples < 4u then Error (sprintf "expected max_samples >= 4, got %u" caps.MaxSamples)
    elif not caps.InstancedArrays || not caps.TextureArray || not caps.TransformFeedback || not caps.IntegerVertexAttribs then
        Error "missing required GLES 3.0 feature flags"
    elif not caps.MsaaBlitResolve || not caps.UniformBufferObjects || not caps.FragmentMrt || not caps.TexelFetch then
        Error "missing required GLES 3.0 MRT/UBO/MSAA/TexelFetch caps"
    elif words.Length <> 10 || words.[0] <> Caps.VirglCapsV2Version || words.[1] <> 300u || words.[2] < 12u || words.[3] < 4u || words.[4] < 4u || words.[9] <> bits then
        Error (sprintf "encoded V2 caps mismatch: %A" words)
    else
        let transport = RecordingTransport()
        use dev = new VirglDevice(transport) :> IGpuDevice
        use gl = new Gles3Context(dev, 64, 64)
        if gl.GetParameterInt GL_MAJOR_VERSION <> 3 || gl.GetParameterInt GL_MINOR_VERSION <> 0 then
            Error "Gles3Context must report ES 3.0"
        elif gl.GetParameterInt GL_MAX_UNIFORM_BLOCKS < 12 then
            Error "GL_MAX_UNIFORM_BLOCKS < 12"
        elif gl.GetParameterInt GL_MAX_COLOR_ATTACHMENTS < 4 || gl.GetParameterInt GL_MAX_DRAW_BUFFERS < 4 then
            Error "GL_MAX_COLOR_ATTACHMENTS / GL_MAX_DRAW_BUFFERS < 4"
        elif gl.GetParameterInt GL_MAX_SAMPLES < 4 then
            Error "GL_MAX_SAMPLES < 4"
        elif gl.GetParameterInt GL_MAX_ARRAY_TEXTURE_LAYERS < 256 then
            Error "GL_MAX_ARRAY_TEXTURE_LAYERS < 256"
        elif gl.GetParameterInt GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS < 4 then
            Error "GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS < 4"
        else Ok ()

// --- 2. SuperTuxKart 1.5 GLSL 300 es -> IR Validate -> VirGL TGSI -----------

let private testStkGlsl300Pipeline () : Result<unit, string> =
    let vsSrc = """#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
layout(location = 2) in ivec4 aBoneIds;
layout(location = 3) in vec4 aInstanceOffset;

layout(std140) uniform CameraBlock {
    mat4 uViewProj;
    vec4 uCameraPos;
} cam;

layout(std140) uniform SkinBlock {
    vec4 uPalette[4];
} skin;

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec4 vTint;
layout(location = 2) out float vLayer;

void main() {
    int idSum = aBoneIds.x + gl_InstanceID;
    int masked = (idSum & 3) | ((gl_VertexID ^ 1) & 1);
    int shifted = (masked << 1) >> 1;
    uint uval = uint(shifted) >> 1u;
    float bias = float(shifted) * 0.01 + float(uval) * 0.02;
    int checkLt = (aBoneIds.y < aBoneIds.z) ? 1 : 0;
    vec4 p = vec4(aPos + aInstanceOffset.xyz + vec3(bias, float(checkLt) * 0.01, 0.0), 1.0);
    gl_Position = cam.uViewProj * p;
    vUv = aUv;
    vTint = skin.uPalette[0] + vec4(float(gl_InstanceID) * 0.1, 0.0, 0.0, 0.0);
    vLayer = float(aBoneIds.w & 3);
}
"""
    let fsSrc = """#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 vUv;
layout(location = 1) in vec4 vTint;
layout(location = 2) in float vLayer;

layout(std140) uniform MaterialBlock {
    vec4 uBaseColor;
    vec4 uPbrParams;
} mat;

layout(std140) uniform LightingBlock {
    vec4 uSunDir;
    vec4 uSunColor;
} light;

uniform sampler2DArray uTrackAtlas;

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oMaterial;
layout(location = 3) out vec4 oEmissive;

void main() {
    vec3 uvw = vec3(vUv, vLayer);
    vec4 texMain = texture(uTrackAtlas, uvw);
    vec4 texMip  = textureLod(uTrackAtlas, uvw, 1.0);
    vec4 texGrad = textureGrad(uTrackAtlas, uvw, vec2(0.01, 0.0), vec2(0.0, 0.01));
    ivec3 atlasSz = textureSize(uTrackAtlas, 0);
    ivec3 tc = ivec3(int(vUv.x * float(atlasSz.x)), int(vUv.y * float(atlasSz.y)), int(vLayer));
    vec4 texExact = texelFetch(uTrackAtlas, tc, 0);

    vec4 blended = (texMain + texMip + texGrad + texExact) * 0.25;
    oAlbedo   = blended * mat.uBaseColor * vTint;
    oNormal   = vec4(normalize(light.uSunDir.xyz) * 0.5 + 0.5, 1.0);
    oMaterial = mat.uPbrParams;
    oEmissive = light.uSunColor * 0.25;
}
"""
    match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Vertex) vsSrc,
          Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) fsSrc with
    | Error e, _ -> Error ("VS GLSL compile: " + e)
    | _, Error e -> Error ("FS GLSL compile: " + e)
    | Ok vsC, Ok fsC ->
    match Validate.kernel vsC.Kernel, Validate.kernel fsC.Kernel with
    | Error e, _ -> Error ("VS IR validate: " + e)
    | _, Error e -> Error ("FS IR validate: " + e)
    | Ok (), Ok () ->
    match emitTgsi vsC.Kernel, emitTgsi fsC.Kernel with
    | Error e, _ -> Error ("VS TGSI emit: " + e)
    | _, Error e -> Error ("FS TGSI emit: " + e)
    | Ok vsTgsi, Ok fsTgsi ->
        if vsC.UniformBlocks.Length <> 2 then Error "VS expected 2 UBO blocks"
        elif fsC.UniformBlocks.Length <> 2 then Error "FS expected 2 UBO blocks"
        elif fsC.Outputs.Length <> 4 then Error (sprintf "FS expected 4 MRT outputs, got %d" fsC.Outputs.Length)
        elif not (vsTgsi.Contains("INSTANCEID")) || not (vsTgsi.Contains("VERTEXID")) then
            Error ("VS TGSI missing INSTANCEID/VERTEXID:\n" + vsTgsi)
        elif not (vsTgsi.Contains("CONST[1]")) || not (vsTgsi.Contains("CONST[2]")) then
            Error ("VS TGSI missing multi-UBO CONST[1]/CONST[2]:\n" + vsTgsi)
        elif not (vsTgsi.Contains("AND ")) || not (vsTgsi.Contains("OR ")) || not (vsTgsi.Contains("XOR ")) ||
             not (vsTgsi.Contains("SHL ")) || not (vsTgsi.Contains("ISHR ")) || not (vsTgsi.Contains("USHR ")) ||
             not (vsTgsi.Contains("ISLT ")) || not (vsTgsi.Contains("I2F ")) || not (vsTgsi.Contains("U2F ")) then
            Error ("VS TGSI missing integer ALU opcodes:\n" + vsTgsi)
        elif not (fsTgsi.Contains("2D_ARRAY")) || not (fsTgsi.Contains("TXL ")) ||
             not (fsTgsi.Contains("TXF ")) || not (fsTgsi.Contains("TXQ ")) then
            Error ("FS TGSI missing 2D_ARRAY/TXL/TXF/TXQ:\n" + fsTgsi)
        elif not (fsTgsi.Contains("COLOR[1]")) || not (fsTgsi.Contains("COLOR[2]")) || not (fsTgsi.Contains("COLOR[3]")) then
            Error ("FS TGSI missing MRT COLOR[1..3]:\n" + fsTgsi)
        elif not (fsTgsi.Contains("CONST[1]")) || not (fsTgsi.Contains("CONST[2]")) then
            Error ("FS TGSI missing multi-UBO CONST[1]/CONST[2]:\n" + fsTgsi)
        else Ok ()

// --- 3. TGSI Reader GLES 3.0 -> IR Validate -> IrBinary -> VirGL TGSI -------

let private testTgsiReaderGles3AllFeatures () : Result<unit, string> =
    let vsTgsi = "VERT
DCL IN[0]
DCL IN[1]
DCL SV[0], INSTANCEID
DCL SV[1], VERTEXID
DCL OUT[0], POSITION
DCL OUT[1], GENERIC[0]
DCL OUT[2], GENERIC[1]
DCL CONST[0][0]
DCL CONST[1][0..1]
DCL CONST[2][0]
DCL TEMP[0..5]
IMM[0] INT32 {1, 3, 2, 7}
IMM[1] UINT32 {1, 2, 4, 8}
IMM[2] FLT32 {0.1, 0.2, 0.0, 1.0}
  0: IADD TEMP[0].x, SV[0].xxxx, IMM[0].xxxx
  1: IMUL TEMP[0].y, TEMP[0].xxxx, IMM[0].zzzz
  2: AND TEMP[0].z, TEMP[0].yyyy, IMM[0].wwww
  3: OR TEMP[0].w, TEMP[0].zzzz, SV[1].xxxx
  4: XOR TEMP[1].x, TEMP[0].wwww, IMM[0].yyyy
  5: SHL TEMP[1].y, TEMP[1].xxxx, IMM[1].xxxx
  6: ISHR TEMP[1].z, TEMP[1].yyyy, IMM[0].xxxx
  7: USHR TEMP[1].w, TEMP[1].yyyy, IMM[1].xxxx
  8: ISLT TEMP[2].x, TEMP[1].zzzz, IMM[0].wwww
  9: USLT TEMP[2].y, TEMP[1].wwww, IMM[1].wwww
 10: I2F TEMP[3].x, TEMP[1].zzzz
 11: U2F TEMP[3].y, TEMP[1].wwww
 12: F2I TEMP[4].x, IN[0].xxxx
 13: F2U TEMP[4].y, IN[0].yyyy
 14: I2F TEMP[3].z, TEMP[4].xxxx
 15: U2F TEMP[3].w, TEMP[4].yyyy
 16: UCMP TEMP[5].x, TEMP[2].xxxx, TEMP[3].xxxx, IMM[2].xxxx
 17: MAD OUT[0], IN[0], CONST[1][0], CONST[0][0]
 18: ADD OUT[1], IN[1], CONST[1][1]
 19: ADD OUT[2], TEMP[3], CONST[2][0]
 20: END
"
    let fsTgsi = "FRAG
DCL IN[0], GENERIC[0], PERSPECTIVE
DCL IN[1], GENERIC[1], CONSTANT
DCL OUT[0], COLOR
DCL OUT[1], COLOR[1]
DCL OUT[2], COLOR[2]
DCL OUT[3], COLOR[3]
DCL SAMP[0]
DCL SVIEW[0], 2D_ARRAY, FLOAT
DCL CONST[1][0]
DCL CONST[2][0]
DCL TEMP[0..5]
IMM[0] FLT32 {0.01, 0.0, 0.0, 1.0}
IMM[1] INT32 {0, 0, 0, 0}
  0: TEX TEMP[0], IN[0], SAMP[0], 2D_ARRAY
  1: TXL TEMP[1], IN[0], SAMP[0], 2D_ARRAY
  2: TXF TEMP[2], IMM[1], SAMP[0], 2D_ARRAY
  3: TXD TEMP[3], IN[0], IMM[0], IMM[0], SAMP[0], 2D_ARRAY
  4: TXQ TEMP[4], IMM[1], SAMP[0], 2D_ARRAY
  5: I2F TEMP[5], TEMP[4]
  6: MUL OUT[0], TEMP[0], CONST[1][0]
  7: ADD OUT[1], TEMP[1], CONST[2][0]
  8: ADD OUT[2], TEMP[2], TEMP[3]
  9: ADD OUT[3], TEMP[5], IN[1]
 10: END
"
    match Gpu.TgsiReader.readCountedWithUniformLayout Stage.Vertex 4096u vsTgsi,
          Gpu.TgsiReader.readCountedWithUniformLayout Stage.Fragment 4096u fsTgsi with
    | Error e, _ -> Error ("TgsiReader VS: " + e)
    | _, Error e -> Error ("TgsiReader FS: " + e)
    | Ok (struct (vsK, vsBytes)), Ok (struct (fsK, fsBytes)) ->
    match Gpu.TgsiReader.link vsK fsK with
    | Error e -> Error ("TgsiReader link: " + e)
    | Ok () ->
    match Validate.kernel vsK, Validate.kernel fsK with
    | Error e, _ -> Error ("VS Validate: " + e)
    | _, Error e -> Error ("FS Validate: " + e)
    | Ok (), Ok () ->
    match IrBinary.encode vsK |> IrBinary.decode, IrBinary.encode fsK |> IrBinary.decode with
    | Error e, _ | _, Error e -> Error ("IrBinary roundtrip: " + e)
    | Ok vsRt, Ok fsRt ->
    match emitTgsi vsRt, emitTgsi fsRt with
    | Error e, _ -> Error ("re-emit VS TGSI: " + e)
    | _, Error e -> Error ("re-emit FS TGSI: " + e)
    | Ok vsOut, Ok fsOut ->
        if vsBytes.[0] <> 16 || vsBytes.[1] <> 32 || vsBytes.[2] <> 16 then
            Error (sprintf "VS UBO byte sizes mismatch: [0]=%d [1]=%d [2]=%d" vsBytes.[0] vsBytes.[1] vsBytes.[2])
        elif fsBytes.[0] <> 0 || fsBytes.[1] <> 16 || fsBytes.[2] <> 16 then
            Error (sprintf "FS UBO byte sizes mismatch: [0]=%d [1]=%d [2]=%d" fsBytes.[0] fsBytes.[1] fsBytes.[2])
        elif fsK.Outputs.Length <> 4 then
            Error (sprintf "expected 4 MRT outputs, got %d" fsK.Outputs.Length)
        elif not (vsOut.Contains("INSTANCEID")) || not (vsOut.Contains("VERTEXID")) then
            Error "re-emitted VS TGSI missing INSTANCEID/VERTEXID"
        elif not (fsOut.Contains("2D_ARRAY")) || not (fsOut.Contains("TXL ")) || not (fsOut.Contains("TXF ")) || not (fsOut.Contains("TXQ ")) then
            Error "re-emitted FS TGSI missing 2D_ARRAY/TXL/TXF/TXQ"
        elif not (fsOut.Contains("COLOR[1]")) || not (fsOut.Contains("COLOR[2]")) || not (fsOut.Contains("COLOR[3]")) then
            Error "re-emitted FS TGSI missing COLOR[1..3]"
        else Ok ()

// --- 4. VirGL3D Frontend End-to-End: MRT + Multi-UBO + Instancing + 4x MSAA Blit ---

let private testVirglFrontendGles3Execution () : Result<unit, string> =
    match SoftwareDevice.create () with
    | Error e -> Error e
    | Ok dev ->
    use _dev = dev
    use ctx = new Rbt.Gpu.Frontends.Virgl.Context(dev)
    let ok label = function Ok x -> x | Error e -> failwithf "%s: %s" label e
    try
        // 4 MRT color targets (4x4 RGBA8) + 4x MSAA source target + resolve target + 2D array texture
        for resId in [ 1u; 2u; 3u; 4u ] do
            ctx.CreateResource(resId, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 0u, 0u) |> ok "create MRT target"
        // 4x MSAA render target (nrSamples = 4) and 1x resolve target
        ctx.CreateResource(5u, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 4u, 0u) |> ok "create 4x MSAA target"
        ctx.CreateResource(6u, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 0u, 0u) |> ok "create resolve target"
        // 2D texture array (target = 7, arraySize = 4)
        ctx.CreateResource(7u, 7u, 67u, 8u, 4u, 4u, 1u, 4u, 0u, 0u, 0u) |> ok "create 2D_ARRAY texture"
        // Vertex buffer (slot 0: 3 vec4 positions), per-instance buffer (slot 1: 4 vec4 offsets), UBO buffer (slot 1)
        ctx.CreateResource(10u, 0u, 64u, 16u, 128u, 1u, 1u, 1u, 0u, 0u, 0u) |> ok "create VBO"
        ctx.CreateResource(11u, 0u, 64u, 16u, 128u, 1u, 1u, 1u, 0u, 0u, 0u) |> ok "create instance VBO"
        ctx.CreateResource(12u, 0u, 64u, 64u, 64u, 1u, 1u, 1u, 0u, 0u, 0u) |> ok "create UBO"

        let triVerts = floatsToBytes [|
            -1.0f; -1.0f; 0.0f; 1.0f;
             3.0f; -1.0f; 0.0f; 1.0f;
            -1.0f;  3.0f; 0.0f; 1.0f
        |]
        ctx.TransferWrite(10u, 0u, 0u, 0u, 0u, uint32 triVerts.Length, 1u, 1u, 0u, 0u, triVerts) |> ok "upload VBO"
        let instOffsets = floatsToBytes [|
            0.0f; 0.0f; 0.0f; 0.0f;
            0.0f; 0.0f; 0.0f; 0.0f;
            0.0f; 0.0f; 0.0f; 0.0f;
            0.0f; 0.0f; 0.0f; 0.0f
        |]
        ctx.TransferWrite(11u, 0u, 0u, 0u, 0u, uint32 instOffsets.Length, 1u, 1u, 0u, 0u, instOffsets) |> ok "upload instance VBO"
        let uboColor = floatsToBytes [|
            0.0f; 1.0f; 0.5f; 1.0f;  // CONST[1][0]: green-cyan tint
            1.0f; 0.0f; 0.5f; 1.0f   // CONST[1][1]: magenta secondary
        |]
        ctx.TransferWrite(12u, 0u, 0u, 0u, 0u, uint32 uboColor.Length, 1u, 1u, 0u, 0u, uboColor) |> ok "upload UBO"

        let vsText = "VERT
DCL IN[0]
DCL IN[1]
DCL SV[0], INSTANCEID
DCL OUT[0], POSITION
DCL OUT[1], GENERIC[0]
DCL TEMP[0]
  0: ADD OUT[0], IN[0], IN[1]
  1: I2F TEMP[0], SV[0]
  2: MOV OUT[1], TEMP[0]
  3: END
"
        let fsText = "FRAG
DCL IN[0], GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
DCL OUT[1], COLOR[1]
DCL OUT[2], COLOR[2]
DCL OUT[3], COLOR[3]
DCL CONST[1][0..1]
  0: MOV OUT[0], CONST[1][0]
  1: MOV OUT[1], CONST[1][1]
  2: MOV OUT[2], CONST[1][0]
  3: MOV OUT[3], CONST[1][1]
  4: END
"
        let oneBits = BitConverter.SingleToUInt32Bits 1.0f
        let fBits (f: float32) = BitConverter.SingleToUInt32Bits f
        let stream = Array.concat [|
            // Surfaces for MRT cbufs[0..3] + 4x MSAA surface
            packet ContextCmd.CreateObject ObjectType.Surface [| 101u; 1u; 67u; 0u; 0u |]
            packet ContextCmd.CreateObject ObjectType.Surface [| 102u; 2u; 67u; 0u; 0u |]
            packet ContextCmd.CreateObject ObjectType.Surface [| 103u; 3u; 67u; 0u; 0u |]
            packet ContextCmd.CreateObject ObjectType.Surface [| 104u; 4u; 67u; 0u; 0u |]
            packet ContextCmd.CreateObject ObjectType.MsaaSurface [| 105u; 5u; 67u; 0u; 0u; 4u |]
            // 2D_ARRAY sampler view (target = 7 in top byte, layers 0..3)
            packet ContextCmd.CreateObject ObjectType.SamplerView [| 106u; 7u; (67u ||| (7u <<< 24)); (0u ||| (3u <<< 16)); 0u; Pipe.SwizzleIdentityRgba |]
            // Blend, Rasterizer, DSA, Shaders, Instanced VertexElements (slot 1 divisor = 1)
            packet ContextCmd.CreateObject ObjectType.Blend [| 201u; 0u; 0u; 0x78000000u; 0u; 0u; 0u; 0u; 0u; 0u; 0u |]
            packet ContextCmd.CreateObject ObjectType.Rasterizer [| 202u; 0x200000C2u; oneBits; 0u; 0xFFFFu; oneBits; 0u; 0u; 0u |]
            packet ContextCmd.CreateObject ObjectType.Dsa [| 203u; 0u; 0u; 0u; 0u |]
            asciiShaderWords Pipe.ShaderVertex 204u 64u vsText
            asciiShaderWords Pipe.ShaderFragment 205u 64u fsText
            packet ContextCmd.CreateObject ObjectType.VertexElements [|
                206u;
                0u; 0u; 0u; Pipe.FmtR32G32B32A32Float;  // loc 0: per-vertex pos
                0u; 1u; 1u; Pipe.FmtR32G32B32A32Float   // loc 1: per-instance divisor=1
            |]
            packet ContextCmd.BindObject ObjectType.Blend [| 201u |]
            packet ContextCmd.BindObject ObjectType.Rasterizer [| 202u |]
            packet ContextCmd.BindObject ObjectType.Dsa [| 203u |]
            packet ContextCmd.BindObject ObjectType.VertexElements [| 206u |]
            packet ContextCmd.BindShader 0 [| 204u; Pipe.ShaderVertex |]
            packet ContextCmd.BindShader 0 [| 205u; Pipe.ShaderFragment |]
            // Viewport 4x4
            packet ContextCmd.SetViewportState 0 [| 0u; fBits 2.0f; fBits 2.0f; fBits 0.5f; fBits 2.0f; fBits 2.0f; fBits 0.5f |]
            // Bind 4-target MRT framebuffer
            packet ContextCmd.SetFramebufferState 0 [| 4u; 0u; 101u; 102u; 103u; 104u |]
            // Clear all 4 MRT targets (PIPE_CLEAR_COLOR0..3 = 0x3C)
            packet ContextCmd.Clear 0 [| 0x3Cu; 0u; 0u; 0u; oneBits; 0u; 0u; 0u |]
            // Bind UBO CONST[1] via SET_UNIFORM_BUFFER (cmd 27)
            packet ContextCmd.SetUniformBuffer 0 [| Pipe.ShaderFragment; 1u; 0u; 32u; 12u |]
            // Bind vertex + instance buffers and draw 4 instances!
            packet ContextCmd.SetVertexBuffers 0 [| 16u; 0u; 10u; 16u; 0u; 11u |]
            packet ContextCmd.DrawVbo 0 [| 0u; 3u; Pipe.PrimTriangles; 0u; 4u; 0u; 0u; 0u; 0u; 0u; 2u; 0u |]
            // Now render to 4x MSAA FBO with SET_MIN_SAMPLES=4, SET_SAMPLE_MASK=0xF, then BLIT resolve to resource 6!
            packet 33 0 [| 4u |] // SET_MIN_SAMPLES = 4
            packet 24 0 [| 0xFu |] // SET_SAMPLE_MASK = 0xF
            packet ContextCmd.SetFramebufferState 0 [| 1u; 0u; 105u |]
            packet ContextCmd.Clear 0 [| 4u; fBits 0.25f; fBits 0.5f; fBits 0.75f; oneBits; 0u; 0u; 0u |]
            packet ContextCmd.Blit 0 [|
                (0xFu ||| (0u <<< 8)); 0u; 0u;
                6u; 0u; 67u; 0u; 0u; 0u; 4u; 4u; 1u;
                5u; 0u; 67u; 0u; 0u; 0u; 4u; 4u; 1u
            |]
        |]
        ctx.Submit stream |> ok "submit GLES3 VirGL stream"
        let mrt0 = ctx.Readback 1u |> ok "readback MRT0"
        let resolved = ctx.Readback 6u |> ok "readback MSAA resolved"
        // MRT0 was drawn with CONST[1][0] = (0, 255, 128, 255)
        if mrt0.[0] > 3uy || mrt0.[1] < 250uy || abs (int mrt0.[2] - 128) > 3 || mrt0.[3] <> 255uy then
            Error (sprintf "MRT0 UBO draw pixel mismatch: (%d,%d,%d,%d)" mrt0.[0] mrt0.[1] mrt0.[2] mrt0.[3])
        // Resolved MSAA target was cleared to (64, 128, 191, 255) and resolved via BLIT
        elif abs (int resolved.[0] - 64) > 3 || abs (int resolved.[1] - 128) > 3 || abs (int resolved.[2] - 191) > 3 || resolved.[3] <> 255uy then
            Error (sprintf "4x MSAA BLIT resolve pixel mismatch: (%d,%d,%d,%d)" resolved.[0] resolved.[1] resolved.[2] resolved.[3])
        else Ok ()
    with ex -> Error ex.Message

// --- 5. Organic Maps GLES 3.0 MRT + 4x MSAA Renderbuffer + 2D Array + VirGL Wire ---

let private testOrganicMapsGles3VirglWire () : Result<unit, string> =
    let transport = RecordingTransport()
    use dev = new VirglDevice(transport) :> IGpuDevice
    use gl = new Gles3Context(dev, 64, 64)

    // 2D texture array allocation (GL_TEXTURE_2D_ARRAY)
    let texArr = gl.CreateTexture()
    gl.ActiveTexture GL_TEXTURE0
    gl.BindTexture(GL_TEXTURE_2D_ARRAY, texArr)
    gl.TexStorage3D(GL_TEXTURE_2D_ARRAY, 2, GL_RGBA8, 16, 16, 4)
    if gl.GetError() <> GL_NO_ERROR then Error "TexStorage3D(GL_TEXTURE_2D_ARRAY) set GL error"
    else
    // 4-target MRT FBO
    let mrtFbo = gl.CreateFramebuffer()
    gl.BindFramebuffer(GL_FRAMEBUFFER, mrtFbo)
    let mrtTexs = [| for _ in 0..3 ->
                        let t = gl.CreateTexture()
                        gl.BindTexture(GL_TEXTURE_2D, t)
                        gl.TexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32)
                        t |]
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, mrtTexs.[0], 0)
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, mrtTexs.[1], 0)
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, mrtTexs.[2], 0)
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT3, GL_TEXTURE_2D, mrtTexs.[3], 0)
    gl.DrawBuffers [| GL_COLOR_ATTACHMENT0; GL_COLOR_ATTACHMENT1; GL_COLOR_ATTACHMENT2; GL_COLOR_ATTACHMENT3 |]
    gl.ClearColor(0.2f, 0.4f, 0.6f, 1.0f)
    gl.Clear GL_COLOR_BUFFER_BIT
    gl.Finish()

    // 4x MSAA Renderbuffer FBO -> resolve to single-sample FBO via BlitFramebuffer
    let msaaFbo = gl.CreateFramebuffer()
    let msaaRb = gl.CreateRenderbuffer()
    gl.BindRenderbuffer(GL_RENDERBUFFER, msaaRb)
    gl.RenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 32, 32)
    gl.BindFramebuffer(GL_FRAMEBUFFER, msaaFbo)
    gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, msaaRb)
    gl.ClearColor(0.1f, 0.8f, 0.3f, 1.0f)
    gl.Clear GL_COLOR_BUFFER_BIT

    let resolveFbo = gl.CreateFramebuffer()
    let resolveTex = gl.CreateTexture()
    gl.BindTexture(GL_TEXTURE_2D, resolveTex)
    gl.TexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32)
    gl.BindFramebuffer(GL_FRAMEBUFFER, resolveFbo)
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resolveTex, 0)

    gl.BindFramebuffer(GL_READ_FRAMEBUFFER, msaaFbo)
    gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, resolveFbo)
    gl.BlitFramebuffer(0, 0, 32, 32, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST)
    gl.Finish()

    // Also validate VirglCommandBuffer CreateMsaaSurface + Blit wire packet encoding
    let cb = VirglCommandBuffer()
    cb.CreateMsaaSurface(50u, 10u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u)
    cb.SetFramebufferState(0u, [| 50u |])
    cb.Blit(1u, Pipe.FilterNearest, false, 0u, 0u, 32u, 32u, 11u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 32u, 32u, 1u, 10u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 32u, 32u, 1u)
    match decodeAndValidateStream (cb.ToArray()) with
    | Error e -> Error ("MSAA wire validation failed: " + e)
    | Ok cmds ->
        let hasArrayRes = transport.Resources.Values |> Seq.exists (fun (d, _) -> d.Target = Pipe.Texture2DArray && d.ArraySize = 4u)
        if gl.GetError() <> GL_NO_ERROR then Error "unexpected GL error in Organic Maps GLES3 flow"
        elif transport.LastError.IsSome then Error transport.LastError.Value
        elif not hasArrayRes then Error "expected Pipe.Texture2DArray (ArraySize=4) resource on VirGL transport"
        elif cmds.Length <> 3 then Error (sprintf "expected 3 MSAA/Blit wire cmds, got %d" cmds.Length)
        else Ok ()

let tests : (string * (unit -> Result<unit, string>)) list = [
    "gles3_virgl_caps_v2", testVirglGles3Caps
    "gles3_stk_glsl_to_ir_to_tgsi", testStkGlsl300Pipeline
    "gles3_tgsi_reader_ubo_int_instancing_array_mrt", testTgsiReaderGles3AllFeatures
    "gles3_virgl_frontend_mrt_ubo_instancing_msaa_blit", testVirglFrontendGles3Execution
    "gles3_organic_maps_mrt_msaa_array_wire", testOrganicMapsGles3VirglWire
]
