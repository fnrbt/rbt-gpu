module Gpu.Virgl

// Gallium TGSI shader emitter and VirGL3D wire command-stream encoder.
//
// Wire opcodes, object types, bitfields, and Gallium enums match
// virglrenderer's src/virgl_protocol.h, src/virgl_hw.h, and
// src/gallium/include/pipe/p_defines.h. Pure F#, zero native P/Invokes.

open System
open System.Collections.Generic
open System.Text
open Gpu.Ir
open Rbt.Gpu.Device

// --- VirGL object types (virgl_protocol.h: enum virgl_object_type) ---------

[<RequireQualifiedAccess>]
module ObjectType =
    let Null            = 0
    let Blend           = 1
    let Rasterizer      = 2
    let Dsa             = 3
    let Shader          = 4
    let VertexElements  = 5
    let SamplerView     = 6
    let SamplerState    = 7
    let Surface         = 8
    let Query           = 9
    let StreamoutTarget = 10
    let MsaaSurface     = 11
    let MaxObjects      = 12

// --- VirGL context commands (virgl_protocol.h: enum virgl_context_cmd) ------

[<RequireQualifiedAccess>]
module ContextCmd =
    let Nop                 = 0
    let CreateObject        = 1
    let BindObject          = 2
    let DestroyObject       = 3
    let SetViewportState    = 4
    let SetFramebufferState = 5
    let SetVertexBuffers    = 6
    let Clear               = 7
    let DrawVbo             = 8
    let ResourceInlineWrite = 9
    let SetSamplerViews     = 10
    let SetIndexBuffer      = 11
    let SetConstantBuffer   = 12
    let SetStencilRef       = 13
    let SetBlendColor       = 14
    let SetScissorState     = 15
    let Blit                = 16
    let ResourceCopyRegion  = 17
    let BindSamplerStates   = 18
    let SetUniformBuffer    = 27
    let BindShader          = 31
    let SetShaderBuffers    = 34
    let LaunchGrid          = 37
    let EndTransfers        = 44
    let MaxCommands         = 66

// --- Gallium / virgl_hw.h constants -----------------------------------------

[<RequireQualifiedAccess>]
module Pipe =
    // enum pipe_shader_type
    let ShaderVertex   = 0u
    let ShaderFragment = 1u
    let ShaderGeometry = 2u
    let ShaderCompute  = 5u

    // enum pipe_texture_target
    let Buffer    = 0u
    let Texture1D = 1u
    let Texture2D = 2u
    let Texture3D = 3u
    let TextureCube = 4u
    let Texture1DArray = 6u
    let Texture2DArray = 7u

    // PIPE_CLEAR_*
    let ClearDepth   = 1u
    let ClearStencil = 2u
    let ClearColor0  = 4u

    // PIPE_PRIM_*
    let PrimPoints        = 0u
    let PrimLines         = 1u
    let PrimLineStrip     = 3u
    let PrimTriangles     = 4u
    let PrimTriangleStrip = 5u

    // PIPE_FUNC_*
    let FuncNever    = 0u
    let FuncLess     = 1u
    let FuncEqual    = 2u
    let FuncLequal   = 3u
    let FuncGreater  = 4u
    let FuncNotEqual = 5u
    let FuncGequal   = 6u
    let FuncAlways   = 7u

    // PIPE_STENCIL_OP_*
    let StencilKeep           = 0u
    let StencilZero           = 1u
    let StencilReplace        = 2u
    let StencilIncrementClamp = 3u
    let StencilDecrementClamp = 4u
    let StencilIncrementWrap  = 5u
    let StencilDecrementWrap  = 6u
    let StencilInvert         = 7u

    // PIPE_FACE_*
    let FaceNone  = 0u
    let FaceFront = 1u
    let FaceBack  = 2u

    // PIPE_POLYGON_MODE_*
    let PolygonFill = 0u

    // PIPE_BLEND_*
    let BlendAdd             = 0u
    let BlendSubtract        = 1u
    let BlendReverseSubtract = 2u
    let BlendMin             = 3u
    let BlendMax             = 4u

    // PIPE_BLENDFACTOR_*
    let BlendOne              = 1u
    let BlendSrcColor         = 2u
    let BlendSrcAlpha         = 3u
    let BlendDstAlpha         = 4u
    let BlendDstColor         = 5u
    let BlendConstColor       = 7u
    let BlendZero             = 0x11u
    let BlendInvSrcColor      = 0x12u
    let BlendInvSrcAlpha      = 0x13u
    let BlendInvDstAlpha      = 0x14u
    let BlendInvDstColor      = 0x15u
    let BlendInvConstColor    = 0x17u

    // PIPE_TEX_WRAP_*
    let WrapRepeat              = 0u
    let WrapClamp               = 1u
    let WrapClampToEdge         = 2u
    let WrapClampToBorder       = 3u
    let WrapMirrorRepeat        = 4u
    let WrapMirrorClamp         = 5u
    let WrapMirrorClampToEdge   = 6u
    let WrapMirrorClampToBorder = 7u

    // PIPE_TEX_FILTER_* / PIPE_TEX_MIPFILTER_*
    let FilterNearest    = 0u
    let FilterLinear     = 1u
    let MipFilterNearest = 0u
    let MipFilterLinear  = 1u
    let MipFilterNone    = 2u

    // PIPE_SWIZZLE_X/Y/Z/W identity packed
    let SwizzleIdentityRgba = (0u) ||| (1u <<< 3) ||| (2u <<< 6) ||| (3u <<< 9)

    // VIRGL_BIND_*
    let BindDepthStencil   = 1u <<< 0
    let BindRenderTarget   = 1u <<< 1
    let BindSamplerView    = 1u <<< 3
    let BindVertexBuffer   = 1u <<< 4
    let BindIndexBuffer    = 1u <<< 5
    let BindConstantBuffer = 1u <<< 6
    let BindShaderBuffer   = 1u <<< 14

    // VIRGL_FORMAT_* (subset matching Rbt.Gpu.Device formats)
    let FmtNone            = 0u
    let FmtB8G8R8A8Unorm   = 1u
    let FmtZ16Unorm        = 16u
    let FmtZ32Float        = 18u
    // Stencil in the low 8 bits (GL_UNSIGNED_INT_24_8). virglrenderer does not
    // support the opposite packing, Z24_UNORM_S8_UINT (19).
    let FmtS8UintZ24Unorm  = 20u
    let FmtZ24X8Unorm      = 21u
    let FmtR32Float        = 28u
    let FmtR32G32Float     = 29u
    let FmtR32G32B32Float  = 30u
    let FmtR32G32B32A32Float = 31u
    let FmtR8Unorm         = 64u
    let FmtR8G8Unorm       = 65u
    let FmtR8G8B8A8Unorm   = 67u
    let FmtR16G16B16A16Float = 94u
    let FmtB8G8R8A8Srgb    = 100u
    let FmtR8G8B8A8Srgb    = 104u
    let FmtR32Uint         = 193u
    let FmtR32G32Uint      = 194u
    let FmtR32G32B32Uint   = 195u
    let FmtR32G32B32A32Uint = 196u
    let FmtR32Sint         = 197u
    let FmtR32G32Sint      = 198u
    let FmtR32G32B32Sint   = 199u
    let FmtR32G32B32A32Sint = 200u

    let MaxColorBufs = 8
    let Cmd0MaxDwords = 65532

// --- VirGL v1/v2 GLES 3.0 Capabilities (virgl_hw.h) -------------------------

/// Advertised VirGL v1/v2 capability profile for Mesa virgl / Waydroid guests.
/// Unblocks GLES 3.0 / GL 3.3 apps (SuperTuxKart 1.5, Organic Maps).
type VirglCaps = {
    /// VIRGL_CAPS_GLSL_LEVEL: 300 = OpenGL ES 3.0 / GL 3.3 shader model.
    GlslLevel: uint32
    MaxUniformBlocks: uint32
    MaxColorAttachments: uint32
    MaxSamples: uint32
    MaxTextureArrayLayers: uint32
    MaxStreamoutBuffers: uint32
    MaxVertexAttribs: uint32
    MaxTexture2DSize: uint32
    InstancedArrays: bool
    TextureArray: bool
    TransformFeedback: bool
    IntegerVertexAttribs: bool
    UniformBufferObjects: bool
    FragmentMrt: bool
    TexelFetch: bool
    MsaaBlitResolve: bool
    ExplicitAttribLocation: bool
}

[<RequireQualifiedAccess>]
module Caps =
    [<Literal>]
    let VirglCapsGlslLevelEs300 = 300u
    [<Literal>]
    let VirglCapsV1Version = 1u
    [<Literal>]
    let VirglCapsV2Version = 2u

    // Feature bitmask flags matching virgl_caps_bool_set1 / v2 capability bits
    [<Literal>]
    let CapInstancedArrays     = 1u <<< 0
    [<Literal>]
    let CapTextureArray        = 1u <<< 1
    [<Literal>]
    let CapTransformFeedback   = 1u <<< 2
    [<Literal>]
    let CapIntVertexAttribs    = 1u <<< 3
    [<Literal>]
    let CapUniformBufferObject = 1u <<< 4
    [<Literal>]
    let CapFragmentMrt         = 1u <<< 5
    [<Literal>]
    let CapTexelFetch          = 1u <<< 6
    [<Literal>]
    let CapMsaaBlitResolve     = 1u <<< 7
    [<Literal>]
    let CapExplicitAttribLoc   = 1u <<< 8

    /// Default GLES 3.0 / VirGL v2 capability profile for rbt-gpu.
    let gles300 : VirglCaps = {
        GlslLevel              = VirglCapsGlslLevelEs300
        MaxUniformBlocks       = 12u
        MaxColorAttachments    = 4u
        MaxSamples             = 4u
        MaxTextureArrayLayers  = 256u
        MaxStreamoutBuffers    = 4u
        MaxVertexAttribs       = 16u
        MaxTexture2DSize       = 4096u
        InstancedArrays        = true
        TextureArray           = true
        TransformFeedback      = true
        IntegerVertexAttribs   = true
        UniformBufferObjects   = true
        FragmentMrt            = true
        TexelFetch             = true
        MsaaBlitResolve        = true
        ExplicitAttribLocation = true
    }

    let featureBits (c: VirglCaps) : uint32 =
        (if c.InstancedArrays then CapInstancedArrays else 0u)
        ||| (if c.TextureArray then CapTextureArray else 0u)
        ||| (if c.TransformFeedback then CapTransformFeedback else 0u)
        ||| (if c.IntegerVertexAttribs then CapIntVertexAttribs else 0u)
        ||| (if c.UniformBufferObjects then CapUniformBufferObject else 0u)
        ||| (if c.FragmentMrt then CapFragmentMrt else 0u)
        ||| (if c.TexelFetch then CapTexelFetch else 0u)
        ||| (if c.MsaaBlitResolve then CapMsaaBlitResolve else 0u)
        ||| (if c.ExplicitAttribLocation then CapExplicitAttribLoc else 0u)

    /// Encode VirGL v2 caps header words for virtio-gpu GET_CAPSET response.
    /// Word layout: [0]=max_version, [1]=glsl_level, [2]=max_uniform_blocks,
    /// [3]=max_color_attachments, [4]=max_samples, [5]=max_texture_array_layers,
    /// [6]=max_streamout_buffers, [7]=max_vertex_attribs, [8]=max_texture_2d_size,
    /// [9]=feature_bits.
    let encodeV2Words (c: VirglCaps) : uint32[] =
        [| VirglCapsV2Version
           c.GlslLevel
           c.MaxUniformBlocks
           c.MaxColorAttachments
           c.MaxSamples
           c.MaxTextureArrayLayers
           c.MaxStreamoutBuffers
           c.MaxVertexAttribs
           c.MaxTexture2DSize
           featureBits c |]

let virglCmd0 (cmd: int) (objType: int) (lenWords: int) : uint32 =
    (uint32 cmd &&& 0xFFu)
    ||| ((uint32 objType &&& 0xFFu) <<< 8)
    ||| ((uint32 lenWords &&& 0xFFFFu) <<< 16)

let textureFormatToVirgl (fmt: TextureFormat) : uint32 =
    match fmt with
    | RGBA8Unorm          -> Pipe.FmtR8G8B8A8Unorm
    | RGBA8UnormSrgb      -> Pipe.FmtR8G8B8A8Srgb
    | BGRA8Unorm          -> Pipe.FmtB8G8R8A8Unorm
    | BGRA8UnormSrgb      -> Pipe.FmtB8G8R8A8Srgb
    | R8Unorm             -> Pipe.FmtR8Unorm
    | RG8Unorm            -> Pipe.FmtR8G8Unorm
    | RGBA16Float         -> Pipe.FmtR16G16B16A16Float
    | RGBA32Float         -> Pipe.FmtR32G32B32A32Float
    | Depth16Unorm        -> Pipe.FmtZ16Unorm
    | Depth24Plus         -> Pipe.FmtZ24X8Unorm
    | Depth32Float        -> Pipe.FmtZ32Float
    | Depth24PlusStencil8 -> Pipe.FmtS8UintZ24Unorm

let isDepthFormat (fmt: TextureFormat) : bool =
    match fmt with
    | Depth16Unorm | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> true
    | _ -> false

let vertexFormatToVirgl (fmt: VertexFormat) : uint32 =
    match fmt with
    | VertexFormat.Float32   -> Pipe.FmtR32Float
    | VertexFormat.Float32x2 -> Pipe.FmtR32G32Float
    | VertexFormat.Float32x3 -> Pipe.FmtR32G32B32Float
    | VertexFormat.Float32x4 -> Pipe.FmtR32G32B32A32Float
    | VertexFormat.Int32     -> Pipe.FmtR32Sint
    | VertexFormat.Int32x2   -> Pipe.FmtR32G32Sint
    | VertexFormat.Int32x3   -> Pipe.FmtR32G32B32Sint
    | VertexFormat.Int32x4   -> Pipe.FmtR32G32B32A32Sint
    | VertexFormat.Uint32    -> Pipe.FmtR32Uint
    | VertexFormat.Uint32x2  -> Pipe.FmtR32G32Uint
    | VertexFormat.Uint32x3  -> Pipe.FmtR32G32B32Uint
    | VertexFormat.Uint32x4  -> Pipe.FmtR32G32B32A32Uint
    | VertexFormat.Unorm8x4  -> Pipe.FmtR8G8B8A8Unorm

let compareToPipe (c: CompareFunction) : uint32 =
    match c with
    | CompareFunction.Never        -> Pipe.FuncNever
    | CompareFunction.Less         -> Pipe.FuncLess
    | CompareFunction.Equal        -> Pipe.FuncEqual
    | CompareFunction.LessEqual    -> Pipe.FuncLequal
    | CompareFunction.Greater      -> Pipe.FuncGreater
    | CompareFunction.NotEqual     -> Pipe.FuncNotEqual
    | CompareFunction.GreaterEqual -> Pipe.FuncGequal
    | CompareFunction.Always       -> Pipe.FuncAlways

let stencilOperationToPipe (op: StencilOperation) : uint32 =
    match op with
    | StencilOperation.Keep           -> Pipe.StencilKeep
    | StencilOperation.Zero           -> Pipe.StencilZero
    | StencilOperation.Replace        -> Pipe.StencilReplace
    | StencilOperation.IncrementClamp -> Pipe.StencilIncrementClamp
    | StencilOperation.DecrementClamp -> Pipe.StencilDecrementClamp
    | StencilOperation.Invert         -> Pipe.StencilInvert
    | StencilOperation.IncrementWrap  -> Pipe.StencilIncrementWrap
    | StencilOperation.DecrementWrap  -> Pipe.StencilDecrementWrap

let blendFactorToPipe (f: BlendFactor) : uint32 =
    match f with
    | BlendFactor.Zero             -> Pipe.BlendZero
    | BlendFactor.One              -> Pipe.BlendOne
    | BlendFactor.Src              -> Pipe.BlendSrcColor
    | BlendFactor.OneMinusSrc      -> Pipe.BlendInvSrcColor
    | BlendFactor.SrcAlpha         -> Pipe.BlendSrcAlpha
    | BlendFactor.OneMinusSrcAlpha -> Pipe.BlendInvSrcAlpha
    | BlendFactor.Dst              -> Pipe.BlendDstColor
    | BlendFactor.OneMinusDst      -> Pipe.BlendInvDstColor
    | BlendFactor.DstAlpha         -> Pipe.BlendDstAlpha
    | BlendFactor.OneMinusDstAlpha -> Pipe.BlendInvDstAlpha
    | BlendFactor.Constant         -> Pipe.BlendConstColor
    | BlendFactor.OneMinusConstant -> Pipe.BlendInvConstColor

let blendOpToPipe (op: BlendOperation) : uint32 =
    match op with
    | BlendOperation.Add             -> Pipe.BlendAdd
    | BlendOperation.Subtract        -> Pipe.BlendSubtract
    | BlendOperation.ReverseSubtract -> Pipe.BlendReverseSubtract
    | BlendOperation.Min             -> Pipe.BlendMin
    | BlendOperation.Max             -> Pipe.BlendMax

let addressModeToPipe (m: AddressMode) : uint32 =
    match m with
    | AddressMode.Repeat       -> Pipe.WrapRepeat
    | AddressMode.ClampToEdge  -> Pipe.WrapClampToEdge
    | AddressMode.MirrorRepeat -> Pipe.WrapMirrorRepeat

let filterModeToPipe (m: FilterMode) : uint32 =
    match m with
    | FilterMode.Nearest -> Pipe.FilterNearest
    | FilterMode.Linear  -> Pipe.FilterLinear

let topologyToPipe (t: PrimitiveTopology) : uint32 =
    match t with
    | PrimitiveTopology.PointList     -> Pipe.PrimPoints
    | PrimitiveTopology.LineList      -> Pipe.PrimLines
    | PrimitiveTopology.LineStrip     -> Pipe.PrimLineStrip
    | PrimitiveTopology.TriangleList  -> Pipe.PrimTriangles
    | PrimitiveTopology.TriangleStrip -> Pipe.PrimTriangleStrip

// --- VirGL3D command-stream encoder -----------------------------------------

let private f32Bits (f: float32) : uint32 = Gpu.RbtCompat.singleToUInt32Bits f

let private packBytesToWords (data: byte[]) : uint32[] =
    let nWords = (data.Length + 3) / 4
    let words = Array.zeroCreate<uint32> nWords
    let mutable i = 0
    while i < data.Length do
        let wi = i >>> 2
        let shift = (i &&& 3) <<< 3
        words.[wi] <- words.[wi] ||| (uint32 data.[i] <<< shift)
        i <- i + 1
    words

/// One enabled side of VIRGL_OBJECT_DSA (S1 is front, S2 is back).
let private stencilFaceWord (face: StencilFaceState) : uint32 =
    1u
    ||| (compareToPipe face.Compare <<< 1)
    ||| (stencilOperationToPipe face.FailOp <<< 4)
    ||| (stencilOperationToPipe face.PassOp <<< 7)
    ||| (stencilOperationToPipe face.DepthFailOp <<< 10)
    ||| (uint32 face.ReadMask <<< 13)
    ||| (uint32 face.WriteMask <<< 21)

type VirglCommandBuffer(initialCapacity: int) =
    let buf = List<uint32>(initialCapacity)

    new() = VirglCommandBuffer(64)

    member _.Emit(word: uint32) = buf.Add word
    member _.EmitRange(words: uint32[]) = buf.AddRange words
    member _.Count = buf.Count
    member _.ClearBuffer() = buf.Clear()
    member _.ToArray() = buf.ToArray()

    member this.Cmd0(cmd: int, objType: int, lenWords: int) =
        buf.Add(virglCmd0 cmd objType lenWords)

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_BLEND (size = 11). Without
    /// independent_blend, the state and mask in rt[0] apply to every color target.
    member this.CreateBlend(handle: uint32, colorMask: ColorWriteMask, blend: BlendState option) =
        this.Cmd0(ContextCmd.CreateObject, ObjectType.Blend, Pipe.MaxColorBufs + 3)
        buf.Add handle
        buf.Add 0u // S0 (independent_blend = 0)
        buf.Add 0u // S1 (logicop = 0)
        let maskBits = (uint32 colorMask &&& 0xFu) <<< 27
        let rt0 =
            match blend with
            | Option.None -> maskBits
            | Some bs ->
                1u
                ||| ((blendOpToPipe bs.Color.Operation &&& 0x7u) <<< 1)
                ||| ((blendFactorToPipe bs.Color.SrcFactor &&& 0x1Fu) <<< 4)
                ||| ((blendFactorToPipe bs.Color.DstFactor &&& 0x1Fu) <<< 9)
                ||| ((blendOpToPipe bs.Alpha.Operation &&& 0x7u) <<< 14)
                ||| ((blendFactorToPipe bs.Alpha.SrcFactor &&& 0x1Fu) <<< 17)
                ||| ((blendFactorToPipe bs.Alpha.DstFactor &&& 0x1Fu) <<< 22)
                ||| maskBits
        buf.Add rt0
        for _ in 1 .. Pipe.MaxColorBufs - 1 do buf.Add 0u

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_RASTERIZER (size = 9)
    member this.CreateRasterizer(handle: uint32, frontCcw: bool, cullMode: CullMode, scissorEnable: bool, clipHalfZ: bool,
                                 ?bottomEdgeRule: bool, ?offsetUnits: float32, ?offsetScale: float32, ?offsetClamp: float32) =
        let cullBits =
            match cullMode with
            | CullMode.None  -> Pipe.FaceNone
            | CullMode.Front -> Pipe.FaceFront
            | CullMode.Back  -> Pipe.FaceBack
        let bottomEdge = defaultArg bottomEdgeRule false
        let units = defaultArg offsetUnits 0.0f
        let scale = defaultArg offsetScale 0.0f
        let clamp = defaultArg offsetClamp 0.0f
        let offsetTri = units <> 0.0f || scale <> 0.0f
        let s0 =
            (1u <<< 1) // depth_clip
            ||| (if clipHalfZ then 1u <<< 2 else 0u)
            ||| (1u <<< 4) // flatshade_first: first vertex provokes; flatshade stays off
            ||| ((cullBits &&& 0x3u) <<< 8)
            ||| (Pipe.PolygonFill <<< 10)
            ||| (Pipe.PolygonFill <<< 12)
            ||| (if scissorEnable then 1u <<< 14 else 0u)
            ||| (if frontCcw then 1u <<< 15 else 0u)
            ||| (if offsetTri then 1u <<< 20 else 0u) // offset_tri
            ||| (1u <<< 29) // half_pixel_center
            ||| (if bottomEdge then 1u <<< 30 else 0u) // bottom_edge_rule
        this.Cmd0(ContextCmd.CreateObject, ObjectType.Rasterizer, 9)
        buf.Add handle
        buf.Add s0
        buf.Add(f32Bits 1.0f)  // point_size
        buf.Add 0u             // sprite_coord_enable
        buf.Add 0u             // S3
        buf.Add(f32Bits 1.0f)  // line_width
        buf.Add(f32Bits units) // offset_units
        buf.Add(f32Bits scale) // offset_scale
        buf.Add(f32Bits clamp) // offset_clamp

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_DSA (size = 5). With `stencil`, both
    /// sides are enabled even if equal, as their references are set separately.
    member this.CreateDsa(handle: uint32, depthEnable: bool, depthWrite: bool, depthFunc: CompareFunction,
                          ?stencil: StencilState) =
        let front, back =
            match stencil with
            | Option.None -> 0u, 0u
            | Some s -> stencilFaceWord s.Front, stencilFaceWord s.Back
        let s0 =
            (if depthEnable then 1u else 0u)
            ||| (if depthWrite then 1u <<< 1 else 0u)
            ||| ((compareToPipe depthFunc &&& 0x7u) <<< 2)
        this.Cmd0(ContextCmd.CreateObject, ObjectType.Dsa, 5)
        buf.Add handle
        buf.Add s0
        buf.Add front
        buf.Add back
        buf.Add 0u // alpha_ref

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_SHADER (size = 5 + textWords, chunked if large)
    member this.CreateShader(handle: uint32, pipeShaderType: uint32, tgsiText: string, reqLocalMem: uint32) =
        let totalLen = tgsiText.Length + 1
        let words = Array.zeroCreate<uint32> ((totalLen + 3) / 4)
        let bytes = Array.zeroCreate<byte> (words.Length * 4)
        for ci = 0 to tgsiText.Length - 1 do bytes.[ci] <- byte (int tgsiText.[ci] &&& 0x7F)
        for wi = 0 to words.Length - 1 do words.[wi] <- Gpu.RbtCompat.readU32LE bytes (wi * 4)
        let maxChunkBytes = (Pipe.Cmd0MaxDwords - 6) * 4
        let lineCount =
            let mutable c = 1
            for ch in tgsiText do if ch = '\n' then c <- c + 1
            c
        // Instructions can carry a destination, three sources, indirect
        // addresses, dimensions and a texture token in addition to the opcode.
        let numTokens = uint32 (max 300 (lineCount * 12))
        let mutable off = 0
        while off < totalLen do
            let chunkLen = min maxChunkBytes (totalLen - off)
            let chunkWords = (chunkLen + 3) / 4
            let offsetField =
                if off = 0 then uint32 totalLen
                else (uint32 off) ||| 0x80000000u // VIRGL_OBJ_SHADER_OFFSET_CONT
            this.Cmd0(ContextCmd.CreateObject, ObjectType.Shader, 5 + chunkWords)
            buf.Add handle
            buf.Add pipeShaderType
            buf.Add offsetField
            buf.Add numTokens
            buf.Add(if pipeShaderType = Pipe.ShaderCompute then reqLocalMem else 0u)
            for i = off / 4 to off / 4 + chunkWords - 1 do buf.Add words.[i]
            off <- off + chunkLen

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_VERTEX_ELEMENTS (size = 1 + 4 * n)
    /// Each entry is (srcOffset, instanceDivisor, vertexBufferIndex, virglFormat).
    member this.CreateVertexElements(handle: uint32, elements: (uint32 * uint32 * uint32 * uint32)[]) =
        this.Cmd0(ContextCmd.CreateObject, ObjectType.VertexElements, 1 + elements.Length * 4)
        buf.Add handle
        for (srcOff, divisor, vbIdx, fmt) in elements do
            buf.Add srcOff
            buf.Add divisor
            buf.Add vbIdx
            buf.Add fmt

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_SAMPLER_VIEW (size = 6)
    member this.CreateSamplerView(handle: uint32, resHandle: uint32, virglFormat: uint32, target: uint32,
                                  firstLayer: uint32, lastLayer: uint32, firstLevel: uint32, lastLevel: uint32,
                                  swizzlePacked: uint32) =
        this.Cmd0(ContextCmd.CreateObject, ObjectType.SamplerView, 6)
        buf.Add handle
        buf.Add resHandle
        buf.Add((virglFormat &&& 0xFFFFFFu) ||| ((target &&& 0xFFu) <<< 24))
        buf.Add((firstLayer &&& 0xFFFFu) ||| ((lastLayer &&& 0xFFFFu) <<< 16))
        buf.Add((firstLevel &&& 0xFFu) ||| ((lastLevel &&& 0xFFu) <<< 8))
        buf.Add swizzlePacked

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_SAMPLER_STATE (size = 9)
    member this.CreateSamplerState(handle: uint32, wrapS: uint32, wrapT: uint32, wrapR: uint32,
                                   minFilter: uint32, magFilter: uint32, mipFilter: uint32,
                                   maxAnisotropy: uint32, compareOpt: CompareFunction option,
                                   ?lodBias: float32, ?minLod: float32, ?maxLod: float32, ?borderColor: Color4) =
        let cmpMode, cmpFunc =
            match compareOpt with
            | Option.None -> 0u, 0u
            | Some cf -> 1u, compareToPipe cf
        let s0 =
            (wrapS &&& 0x7u)
            ||| ((wrapT &&& 0x7u) <<< 3)
            ||| ((wrapR &&& 0x7u) <<< 6)
            ||| ((minFilter &&& 0x1u) <<< 9)
            ||| ((mipFilter &&& 0x3u) <<< 11)
            ||| ((magFilter &&& 0x1u) <<< 13)
            ||| ((cmpMode &&& 0x1u) <<< 15)
            ||| ((cmpFunc &&& 0x7u) <<< 16)
            ||| ((min 31u maxAnisotropy) <<< 20)
        let bias = defaultArg lodBias 0.0f
        let lo = defaultArg minLod 0.0f
        let hi = defaultArg maxLod 1000.0f
        let bc = defaultArg borderColor { R = 0.0f; G = 0.0f; B = 0.0f; A = 0.0f }
        this.Cmd0(ContextCmd.CreateObject, ObjectType.SamplerState, 9)
        buf.Add handle
        buf.Add s0
        buf.Add(f32Bits bias) // lod_bias
        buf.Add(f32Bits lo)   // min_lod
        buf.Add(f32Bits hi)   // max_lod
        buf.Add(f32Bits bc.R); buf.Add(f32Bits bc.G); buf.Add(f32Bits bc.B); buf.Add(f32Bits bc.A) // border_color

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_SURFACE (size = 5)
    member this.CreateSurface(handle: uint32, resHandle: uint32, virglFormat: uint32,
                              level: uint32, firstLayer: uint32, lastLayer: uint32) =
        this.Cmd0(ContextCmd.CreateObject, ObjectType.Surface, 5)
        buf.Add handle
        buf.Add resHandle
        buf.Add virglFormat
        buf.Add level
        buf.Add((firstLayer &&& 0xFFFFu) ||| ((lastLayer &&& 0xFFFFu) <<< 16))

    /// VIRGL_CCMD_CREATE_OBJECT / VIRGL_OBJECT_MSAA_SURFACE (size = 6)
    member this.CreateMsaaSurface(handle: uint32, resHandle: uint32, virglFormat: uint32,
                                  level: uint32, firstLayer: uint32, lastLayer: uint32, nrSamples: uint32) =
        this.Cmd0(ContextCmd.CreateObject, ObjectType.MsaaSurface, 6)
        buf.Add handle
        buf.Add resHandle
        buf.Add virglFormat
        buf.Add level
        buf.Add((firstLayer &&& 0xFFFFu) ||| ((lastLayer &&& 0xFFFFu) <<< 16))
        buf.Add nrSamples

    /// VIRGL_CCMD_BIND_OBJECT (size = 1)
    member this.BindObject(objType: int, handle: uint32) =
        this.Cmd0(ContextCmd.BindObject, objType, 1)
        buf.Add handle

    /// VIRGL_CCMD_DESTROY_OBJECT (size = 1)
    member this.DestroyObject(objType: int, handle: uint32) =
        this.Cmd0(ContextCmd.DestroyObject, objType, 1)
        buf.Add handle

    /// VIRGL_CCMD_SET_VIEWPORT_STATE (size = 7 for 1 viewport)
    member this.SetViewportState(startSlot: uint32, scaleX: float32, scaleY: float32, scaleZ: float32,
                                 transX: float32, transY: float32, transZ: float32) =
        this.Cmd0(ContextCmd.SetViewportState, 0, 7)
        buf.Add startSlot
        buf.Add(f32Bits scaleX)
        buf.Add(f32Bits scaleY)
        buf.Add(f32Bits scaleZ)
        buf.Add(f32Bits transX)
        buf.Add(f32Bits transY)
        buf.Add(f32Bits transZ)

    /// VIRGL_CCMD_SET_FRAMEBUFFER_STATE (size = 2 + nr_cbufs)
    member this.SetFramebufferState(zsurfHandle: uint32, cbufHandles: uint32[]) =
        this.Cmd0(ContextCmd.SetFramebufferState, 0, 2 + cbufHandles.Length)
        buf.Add(uint32 cbufHandles.Length)
        buf.Add zsurfHandle
        for h in cbufHandles do buf.Add h

    /// VIRGL_CCMD_SET_VERTEX_BUFFERS (size = 3 * n)
    /// Each entry is (stride, offset, resHandle).
    member this.SetVertexBuffers(buffers: (uint32 * uint32 * uint32)[]) =
        this.Cmd0(ContextCmd.SetVertexBuffers, 0, buffers.Length * 3)
        for (stride, offset, resHandle) in buffers do
            buf.Add stride
            buf.Add offset
            buf.Add resHandle

    /// Zero-alloc variant of SetVertexBuffers reading from caller-owned flat arrays.
    member this.SetVertexBuffersFlat(count: int, strides: uint32[], offsets: uint32[], resHandles: uint32[]) =
        this.Cmd0(ContextCmd.SetVertexBuffers, 0, count * 3)
        let mutable i = 0
        while i < count do
            buf.Add strides.[i]
            buf.Add offsets.[i]
            buf.Add resHandles.[i]
            i <- i + 1

    /// VIRGL_CCMD_SET_INDEX_BUFFER (size = 1 to unbind, 3 to bind)
    member this.SetIndexBuffer(ib: (uint32 * uint32 * uint32) option) =
        match ib with
        | Option.None ->
            this.Cmd0(ContextCmd.SetIndexBuffer, 0, 1)
            buf.Add 0u
        | Some (resHandle, indexSize, offset) ->
            this.Cmd0(ContextCmd.SetIndexBuffer, 0, 3)
            buf.Add resHandle
            buf.Add indexSize
            buf.Add offset

    /// Zero-alloc variant of SetIndexBuffer for bound index buffers.
    member this.SetIndexBufferDirect(resHandle: uint32, indexSize: uint32, offset: uint32) =
        this.Cmd0(ContextCmd.SetIndexBuffer, 0, 3)
        buf.Add resHandle
        buf.Add indexSize
        buf.Add offset

    /// VIRGL_CCMD_SET_CONSTANT_BUFFER (size = 2 + dataWords)
    member this.SetConstantBuffer(shaderType: uint32, index: uint32, data: byte[]) =
        let words = packBytesToWords data
        this.Cmd0(ContextCmd.SetConstantBuffer, 0, 2 + words.Length)
        buf.Add shaderType
        buf.Add index
        buf.AddRange words

    /// Upload the inline vertex constant read by emitTgsiForDevice shaders.
    member internal this.SetViewportCorrection(scaleX: float32, scaleY: float32, offsetX: float32, offsetY: float32) =
        this.Cmd0(ContextCmd.SetConstantBuffer, 0, 6)
        buf.Add Pipe.ShaderVertex
        buf.Add 0u
        buf.Add(f32Bits scaleX)
        buf.Add(f32Bits scaleY)
        buf.Add(f32Bits offsetX)
        buf.Add(f32Bits offsetY)

    /// VIRGL_CCMD_SET_UNIFORM_BUFFER (size = 5)
    member this.SetUniformBuffer(shaderType: uint32, index: uint32, offset: uint32, length: uint32, resHandle: uint32) =
        this.Cmd0(ContextCmd.SetUniformBuffer, 0, 5)
        buf.Add shaderType
        buf.Add index
        buf.Add offset
        buf.Add length
        buf.Add resHandle

    /// VIRGL_CCMD_SET_SAMPLER_VIEWS (size = 2 + n)
    member this.SetSamplerViews(shaderType: uint32, startSlot: uint32, viewHandles: uint32[]) =
        this.Cmd0(ContextCmd.SetSamplerViews, 0, 2 + viewHandles.Length)
        buf.Add shaderType
        buf.Add startSlot
        buf.AddRange viewHandles

    /// Zero-alloc variant of SetSamplerViews reading first `count` handles from caller scratch.
    member this.SetSamplerViewsSlice(shaderType: uint32, startSlot: uint32, viewHandles: uint32[], count: int) =
        this.Cmd0(ContextCmd.SetSamplerViews, 0, 2 + count)
        buf.Add shaderType
        buf.Add startSlot
        let mutable i = 0
        while i < count do
            buf.Add viewHandles.[i]
            i <- i + 1

    /// VIRGL_CCMD_BIND_SAMPLER_STATES (size = 2 + n)
    member this.BindSamplerStates(shaderType: uint32, startSlot: uint32, samplerHandles: uint32[]) =
        this.Cmd0(ContextCmd.BindSamplerStates, 0, 2 + samplerHandles.Length)
        buf.Add shaderType
        buf.Add startSlot
        buf.AddRange samplerHandles

    /// Zero-alloc variant of BindSamplerStates reading first `count` handles from caller scratch.
    member this.BindSamplerStatesSlice(shaderType: uint32, startSlot: uint32, samplerHandles: uint32[], count: int) =
        this.Cmd0(ContextCmd.BindSamplerStates, 0, 2 + count)
        buf.Add shaderType
        buf.Add startSlot
        let mutable i = 0
        while i < count do
            buf.Add samplerHandles.[i]
            i <- i + 1

    /// VIRGL_CCMD_SET_SCISSOR_STATE (size = 3 for 1 scissor)
    member this.SetScissorState(startSlot: uint32, minX: uint32, minY: uint32, maxX: uint32, maxY: uint32) =
        this.Cmd0(ContextCmd.SetScissorState, 0, 3)
        buf.Add startSlot
        buf.Add((minX &&& 0xFFFFu) ||| ((minY &&& 0xFFFFu) <<< 16))
        buf.Add((maxX &&& 0xFFFFu) ||| ((maxY &&& 0xFFFFu) <<< 16))

    /// VIRGL_CCMD_SET_BLEND_COLOR (size = 4)
    member this.SetBlendColor(r: float32, g: float32, b: float32, a: float32) =
        this.Cmd0(ContextCmd.SetBlendColor, 0, 4)
        buf.Add(f32Bits r); buf.Add(f32Bits g); buf.Add(f32Bits b); buf.Add(f32Bits a)

    /// VIRGL_CCMD_SET_STENCIL_REF (size = 1)
    member this.SetStencilRef(frontRef: uint32, backRef: uint32) =
        this.Cmd0(ContextCmd.SetStencilRef, 0, 1)
        buf.Add((frontRef &&& 0xFFu) ||| ((backRef &&& 0xFFu) <<< 8))

    /// VIRGL_CCMD_BIND_SHADER (size = 2)
    member this.BindShader(handle: uint32, shaderType: uint32) =
        this.Cmd0(ContextCmd.BindShader, 0, 2)
        buf.Add handle
        buf.Add shaderType

    /// VIRGL_CCMD_CLEAR (size = 8)
    member this.Clear(buffers: uint32, r: float32, g: float32, b: float32, a: float32, depth: float, stencil: uint32) =
        let depthBits = uint64 (BitConverter.DoubleToInt64Bits depth)
        this.Cmd0(ContextCmd.Clear, 0, 8)
        buf.Add buffers
        buf.Add(f32Bits r); buf.Add(f32Bits g); buf.Add(f32Bits b); buf.Add(f32Bits a)
        buf.Add(uint32 (depthBits &&& 0xFFFFFFFFUL))
        buf.Add(uint32 (depthBits >>> 32))
        buf.Add stencil

    /// VIRGL_CCMD_DRAW_VBO (size = 12)
    member this.DrawVbo(start: uint32, count: uint32, mode: uint32, indexed: bool,
                        instanceCount: uint32, indexBias: int32, startInstance: uint32,
                        minIndex: uint32, maxIndex: uint32) =
        this.Cmd0(ContextCmd.DrawVbo, 0, 12)
        buf.Add start
        buf.Add count
        buf.Add mode
        buf.Add(if indexed then 1u else 0u)
        buf.Add instanceCount
        buf.Add(uint32 indexBias)
        buf.Add startInstance
        buf.Add 0u // primitive_restart
        buf.Add 0u // restart_index
        buf.Add minIndex
        buf.Add maxIndex
        buf.Add 0u // count_from_so

    /// VIRGL_CCMD_RESOURCE_INLINE_WRITE (size = 11 + dataWords)
    member this.ResourceInlineWrite(resHandle: uint32, level: uint32, usage: uint32,
                                    stride: uint32, layerStride: uint32,
                                    x: uint32, y: uint32, z: uint32,
                                    w: uint32, h: uint32, d: uint32, data: byte[]) =
        let words = packBytesToWords data
        this.Cmd0(ContextCmd.ResourceInlineWrite, 0, 11 + words.Length)
        buf.Add resHandle
        buf.Add level
        buf.Add usage
        buf.Add stride
        buf.Add layerStride
        buf.Add x; buf.Add y; buf.Add z
        buf.Add w; buf.Add h; buf.Add d
        buf.AddRange words

    /// VIRGL_CCMD_BLIT (size = 21)
    member this.Blit(mask: uint32, filter: uint32, scissorEnable: bool,
                     scMinX: uint32, scMinY: uint32, scMaxX: uint32, scMaxY: uint32,
                     dstRes: uint32, dstLevel: uint32, dstFmt: uint32,
                     dstX: uint32, dstY: uint32, dstZ: uint32, dstW: uint32, dstH: uint32, dstD: uint32,
                     srcRes: uint32, srcLevel: uint32, srcFmt: uint32,
                     srcX: uint32, srcY: uint32, srcZ: uint32, srcW: uint32, srcH: uint32, srcD: uint32) =
        let s0 = (mask &&& 0xFFu) ||| ((filter &&& 0x3u) <<< 8) ||| (if scissorEnable then 1u <<< 10 else 0u)
        this.Cmd0(ContextCmd.Blit, 0, 21)
        buf.Add s0
        buf.Add((scMinX &&& 0xFFFFu) ||| ((scMinY &&& 0xFFFFu) <<< 16))
        buf.Add((scMaxX &&& 0xFFFFu) ||| ((scMaxY &&& 0xFFFFu) <<< 16))
        buf.Add dstRes; buf.Add dstLevel; buf.Add dstFmt
        buf.Add dstX; buf.Add dstY; buf.Add dstZ; buf.Add dstW; buf.Add dstH; buf.Add dstD
        buf.Add srcRes; buf.Add srcLevel; buf.Add srcFmt
        buf.Add srcX; buf.Add srcY; buf.Add srcZ; buf.Add srcW; buf.Add srcH; buf.Add srcD

    /// VIRGL_CCMD_RESOURCE_COPY_REGION (size = 13)
    member this.ResourceCopyRegion(dstRes: uint32, dstLevel: uint32, dstX: uint32, dstY: uint32, dstZ: uint32,
                                   srcRes: uint32, srcLevel: uint32, srcX: uint32, srcY: uint32, srcZ: uint32,
                                   srcW: uint32, srcH: uint32, srcD: uint32) =
        this.Cmd0(ContextCmd.ResourceCopyRegion, 0, 13)
        buf.Add dstRes; buf.Add dstLevel; buf.Add dstX; buf.Add dstY; buf.Add dstZ
        buf.Add srcRes; buf.Add srcLevel; buf.Add srcX; buf.Add srcY; buf.Add srcZ
        buf.Add srcW; buf.Add srcH; buf.Add srcD

    /// VIRGL_CCMD_SET_SHADER_BUFFERS (size = 2 + 3 * n)
    /// Each entry is (offset, length, resHandle).
    member this.SetShaderBuffers(shaderType: uint32, startSlot: uint32, buffers: (uint32 * uint32 * uint32)[]) =
        this.Cmd0(ContextCmd.SetShaderBuffers, 0, 2 + buffers.Length * 3)
        buf.Add shaderType
        buf.Add startSlot
        for (off, len, h) in buffers do
            buf.Add off; buf.Add len; buf.Add h

    /// VIRGL_CCMD_LAUNCH_GRID (size = 8)
    member this.LaunchGrid(blockX: uint32, blockY: uint32, blockZ: uint32,
                           gridX: uint32, gridY: uint32, gridZ: uint32) =
        this.Cmd0(ContextCmd.LaunchGrid, 0, 8)
        buf.Add blockX; buf.Add blockY; buf.Add blockZ
        buf.Add gridX; buf.Add gridY; buf.Add gridZ
        buf.Add 0u; buf.Add 0u

type DecodedCommand = {
    Offset: int
    Cmd: int
    ObjType: int
    PayloadLen: int
}

/// Zero-alloc stream validator: validates every VirGL3D SUBMIT_3D packet header
/// and word count in-place without allocating DecodedCommand records or linked lists.
let validateStreamOnly (words: uint32[]) : Result<int, string> =
    let mutable off = 0
    let mutable count = 0
    let mutable err = Option.None
    while off < words.Length && err.IsNone do
        let hdr = words.[off]
        let cmd = int (hdr &&& 0xFFu)
        let objType = int ((hdr >>> 8) &&& 0xFFu)
        let len = int ((hdr >>> 16) &&& 0xFFFFu)
        if cmd >= ContextCmd.MaxCommands then
            err <- Some ("offset " + string off + ": invalid cmd " + string cmd)
        elif off + 1 + len > words.Length then
            err <- Some ("offset " + string off + ": cmd " + string cmd + " payload length " + string len + " overruns stream length " + string words.Length)
        else
            let checkExact expected name =
                if len <> expected then
                    err <- Some ("offset " + string off + ": " + name + " expected len " + string expected + ", got " + string len)
            match cmd with
            | c when c = ContextCmd.CreateObject ->
                if len < 1 then err <- Some ("offset " + string off + ": CREATE_OBJECT len < 1")
                elif objType = ObjectType.Null || objType >= ObjectType.MaxObjects then
                    err <- Some ("offset " + string off + ": CREATE_OBJECT invalid objType " + string objType)
                elif words.[off + 1] = 0u then
                    err <- Some ("offset " + string off + ": CREATE_OBJECT handle 0")
                elif objType = ObjectType.Blend then checkExact 11 "CREATE_BLEND"
                elif objType = ObjectType.Rasterizer then checkExact 9 "CREATE_RASTERIZER"
                elif objType = ObjectType.Dsa then checkExact 5 "CREATE_DSA"
                elif objType = ObjectType.Surface then checkExact 5 "CREATE_SURFACE"
                elif objType = ObjectType.MsaaSurface then checkExact 6 "CREATE_MSAA_SURFACE"
                elif objType = ObjectType.SamplerView then checkExact 6 "CREATE_SAMPLER_VIEW"
                elif objType = ObjectType.SamplerState then checkExact 9 "CREATE_SAMPLER_STATE"
                elif objType = ObjectType.Shader && len < 5 then
                    err <- Some ("offset " + string off + ": CREATE_SHADER len " + string len + " < 5")
                elif objType = ObjectType.VertexElements && (len < 1 || (len - 1) % 4 <> 0) then
                    err <- Some ("offset " + string off + ": CREATE_VERTEX_ELEMENTS bad len " + string len)
            | c when c = ContextCmd.BindObject -> checkExact 1 "BIND_OBJECT"
            | c when c = ContextCmd.DestroyObject -> checkExact 1 "DESTROY_OBJECT"
            | c when c = ContextCmd.SetViewportState ->
                if len < 1 || (len - 1) % 6 <> 0 then
                    err <- Some ("offset " + string off + ": SET_VIEWPORT_STATE bad len " + string len)
            | c when c = ContextCmd.SetFramebufferState ->
                if len < 2 || len <> 2 + int words.[off + 1] then
                    err <- Some ("offset " + string off + ": SET_FRAMEBUFFER_STATE bad len " + string len)
            | c when c = ContextCmd.SetVertexBuffers ->
                if len % 3 <> 0 then
                    err <- Some ("offset " + string off + ": SET_VERTEX_BUFFERS bad len " + string len)
            | c when c = ContextCmd.Clear -> checkExact 8 "CLEAR"
            | c when c = ContextCmd.DrawVbo ->
                if len <> 12 && len <> 14 && len <> 20 then
                    err <- Some ("offset " + string off + ": DRAW_VBO bad len " + string len)
            | c when c = ContextCmd.ResourceInlineWrite ->
                if len < 11 then
                    err <- Some ("offset " + string off + ": RESOURCE_INLINE_WRITE len " + string len + " < 11")
            | c when c = ContextCmd.SetSamplerViews ->
                if len < 2 then err <- Some ("offset " + string off + ": SET_SAMPLER_VIEWS len " + string len + " < 2")
            | c when c = ContextCmd.SetIndexBuffer ->
                if len <> 1 && len <> 3 then
                    err <- Some ("offset " + string off + ": SET_INDEX_BUFFER bad len " + string len)
            | c when c = ContextCmd.SetConstantBuffer ->
                if len < 2 then err <- Some ("offset " + string off + ": SET_CONSTANT_BUFFER len " + string len + " < 2")
            | c when c = ContextCmd.SetStencilRef -> checkExact 1 "SET_STENCIL_REF"
            | c when c = ContextCmd.SetBlendColor -> checkExact 4 "SET_BLEND_COLOR"
            | c when c = ContextCmd.SetScissorState ->
                if len < 1 || (len - 1) % 2 <> 0 then
                    err <- Some ("offset " + string off + ": SET_SCISSOR_STATE bad len " + string len)
            | c when c = ContextCmd.Blit -> checkExact 21 "BLIT"
            | c when c = ContextCmd.ResourceCopyRegion -> checkExact 13 "RESOURCE_COPY_REGION"
            | c when c = ContextCmd.BindSamplerStates ->
                if len < 2 then err <- Some ("offset " + string off + ": BIND_SAMPLER_STATES len " + string len + " < 2")
            | c when c = ContextCmd.SetUniformBuffer -> checkExact 5 "SET_UNIFORM_BUFFER"
            | c when c = ContextCmd.BindShader -> checkExact 2 "BIND_SHADER"
            | c when c = ContextCmd.SetShaderBuffers ->
                if len < 2 || (len - 2) % 3 <> 0 then
                    err <- Some ("offset " + string off + ": SET_SHADER_BUFFERS bad len " + string len)
            | c when c = ContextCmd.LaunchGrid -> checkExact 8 "LAUNCH_GRID"
            | _ -> ()
            count <- count + 1
            off <- off + 1 + len
    match err with
    | Some e -> Error e
    | Option.None -> Ok count

/// Validate every command packet header and word count in a VirGL3D SUBMIT_3D stream.
let decodeAndValidateStream (words: uint32[]) : Result<DecodedCommand list, string> =
    let cmds = List<DecodedCommand>()
    let mutable off = 0
    let mutable err = Option.None
    while off < words.Length && err.IsNone do
        let hdr = words.[off]
        let cmd = int (hdr &&& 0xFFu)
        let objType = int ((hdr >>> 8) &&& 0xFFu)
        let len = int ((hdr >>> 16) &&& 0xFFFFu)
        if cmd >= ContextCmd.MaxCommands then
            err <- Some ("offset " + string off + ": invalid cmd " + string cmd)
        elif off + 1 + len > words.Length then
            err <- Some ("offset " + string off + ": cmd " + string cmd + " payload length " + string len + " overruns stream length " + string words.Length)
        else
            let checkExact expected name =
                if len <> expected then
                    err <- Some ("offset " + string off + ": " + name + " expected len " + string expected + ", got " + string len)
            match cmd with
            | c when c = ContextCmd.CreateObject ->
                if len < 1 then err <- Some ("offset " + string off + ": CREATE_OBJECT len < 1")
                elif objType = ObjectType.Null || objType >= ObjectType.MaxObjects then
                    err <- Some ("offset " + string off + ": CREATE_OBJECT invalid objType " + string objType)
                elif words.[off + 1] = 0u then
                    err <- Some ("offset " + string off + ": CREATE_OBJECT handle 0")
                elif objType = ObjectType.Blend then checkExact 11 "CREATE_BLEND"
                elif objType = ObjectType.Rasterizer then checkExact 9 "CREATE_RASTERIZER"
                elif objType = ObjectType.Dsa then checkExact 5 "CREATE_DSA"
                elif objType = ObjectType.Surface then checkExact 5 "CREATE_SURFACE"
                elif objType = ObjectType.MsaaSurface then checkExact 6 "CREATE_MSAA_SURFACE"
                elif objType = ObjectType.SamplerView then checkExact 6 "CREATE_SAMPLER_VIEW"
                elif objType = ObjectType.SamplerState then checkExact 9 "CREATE_SAMPLER_STATE"
                elif objType = ObjectType.Shader && len < 5 then
                    err <- Some ("offset " + string off + ": CREATE_SHADER len " + string len + " < 5")
                elif objType = ObjectType.VertexElements && (len < 1 || (len - 1) % 4 <> 0) then
                    err <- Some ("offset " + string off + ": CREATE_VERTEX_ELEMENTS bad len " + string len)
            | c when c = ContextCmd.BindObject -> checkExact 1 "BIND_OBJECT"
            | c when c = ContextCmd.DestroyObject -> checkExact 1 "DESTROY_OBJECT"
            | c when c = ContextCmd.SetViewportState ->
                if len < 1 || (len - 1) % 6 <> 0 then
                    err <- Some ("offset " + string off + ": SET_VIEWPORT_STATE bad len " + string len)
            | c when c = ContextCmd.SetFramebufferState ->
                if len < 2 || len <> 2 + int words.[off + 1] then
                    err <- Some ("offset " + string off + ": SET_FRAMEBUFFER_STATE bad len " + string len)
            | c when c = ContextCmd.SetVertexBuffers ->
                if len % 3 <> 0 then
                    err <- Some ("offset " + string off + ": SET_VERTEX_BUFFERS bad len " + string len)
            | c when c = ContextCmd.Clear -> checkExact 8 "CLEAR"
            | c when c = ContextCmd.DrawVbo ->
                if len <> 12 && len <> 14 && len <> 20 then
                    err <- Some ("offset " + string off + ": DRAW_VBO bad len " + string len)
            | c when c = ContextCmd.ResourceInlineWrite ->
                if len < 11 then
                    err <- Some ("offset " + string off + ": RESOURCE_INLINE_WRITE len " + string len + " < 11")
            | c when c = ContextCmd.SetSamplerViews ->
                if len < 2 then err <- Some ("offset " + string off + ": SET_SAMPLER_VIEWS len " + string len + " < 2")
            | c when c = ContextCmd.SetIndexBuffer ->
                if len <> 1 && len <> 3 then
                    err <- Some ("offset " + string off + ": SET_INDEX_BUFFER bad len " + string len)
            | c when c = ContextCmd.SetConstantBuffer ->
                if len < 2 then err <- Some ("offset " + string off + ": SET_CONSTANT_BUFFER len " + string len + " < 2")
            | c when c = ContextCmd.SetStencilRef -> checkExact 1 "SET_STENCIL_REF"
            | c when c = ContextCmd.SetBlendColor -> checkExact 4 "SET_BLEND_COLOR"
            | c when c = ContextCmd.SetScissorState ->
                if len < 1 || (len - 1) % 2 <> 0 then
                    err <- Some ("offset " + string off + ": SET_SCISSOR_STATE bad len " + string len)
            | c when c = ContextCmd.Blit -> checkExact 21 "BLIT"
            | c when c = ContextCmd.ResourceCopyRegion -> checkExact 13 "RESOURCE_COPY_REGION"
            | c when c = ContextCmd.BindSamplerStates ->
                if len < 2 then err <- Some ("offset " + string off + ": BIND_SAMPLER_STATES len " + string len + " < 2")
            | c when c = ContextCmd.SetUniformBuffer -> checkExact 5 "SET_UNIFORM_BUFFER"
            | c when c = ContextCmd.BindShader -> checkExact 2 "BIND_SHADER"
            | c when c = ContextCmd.SetShaderBuffers ->
                if len < 2 || (len - 2) % 3 <> 0 then
                    err <- Some ("offset " + string off + ": SET_SHADER_BUFFERS bad len " + string len)
            | c when c = ContextCmd.LaunchGrid -> checkExact 8 "LAUNCH_GRID"
            | _ -> ()
            cmds.Add { Offset = off; Cmd = cmd; ObjType = objType; PayloadLen = len }
            off <- off + 1 + len
    match err with
    | Some e -> Error e
    | Option.None -> Ok (List.ofSeq cmds)

// --- TGSI text emitter ------------------------------------------------------

type TgsiShader = {
    Text: string
    Stage: Stage
    PipeShaderType: uint32
    /// Maps (set, irBinding) -> TGSI CONST[slot] index.
    UniformMap: Map<int * int, int>
    /// TGSI combines a texture and sampler into one hardware slot.
    TextureMap: Map<int * int, int>
    /// Maps irBufferBinding -> TGSI BUFFER[slot] index.
    BufferMap: Map<int, int>
    /// Maps input location -> TGSI IN[slot] index.
    InputMap: Map<int, int>
    /// Local shared memory bytes requested (compute).
    SharedBytes: int
}

let private compChar = function 0 -> "x" | 1 -> "y" | 2 -> "z" | _ -> "w"

let private writeMask (n: int) : string =
    match n with
    | 1 -> ".x"
    | 2 -> ".xy"
    | 3 -> ".xyz"
    | _ -> ""

let private splat c = String.replicate 4 (compChar c)

let private tyWidth = function
    | Scalar _ -> 1
    | Vec (_, n) -> n
    | Ptr _ -> 1

let private tyScalar = function
    | Scalar s -> s
    | Vec (s, _) -> s
    | Ptr _ -> U32

let private fmtF32 (f: float32) : string =
    if Gpu.RbtCompat.singleIsNaN f then "0.0"
    elif Gpu.RbtCompat.singleIsInfinity f && f > 0.0f then "3.4028235e+38"
    elif Gpu.RbtCompat.singleIsInfinity f then "-3.4028235e+38"
    else
        let s = Gpu.RbtCompat.formatFloat32 f
        if s.Contains(".") || s.Contains("E") || s.Contains("e") then s
        else s + ".0"

type private ImmKind = ImmF32 | ImmI32 | ImmU32

/// Largest uniform range a shader can address: 256 vec4s.
let private maxUniformBytes = 4096

/// `correctViewport` makes a vertex shader apply the clip-space scale (xy) and
/// offset (zw) in inline constant CONST[0][0] to every position it writes.
///
/// Also returns the bytes each CONST slot must have bound, a multiple of 16.
/// It is zero for the inline slot and for uniforms the shader never loads.
/// The final mask has bit N set if CONST slot N has a runtime-indexed load.
let private emitTgsiCore (correctViewport: bool) (k: Kernel) : Result<struct (TgsiShader * int[] * uint64), string> =
    match Validate.kernel k with
    | Error e -> Error ("ir validation: " + e)
    | Ok () ->
    try
        let decls = List<string>()
        let body = List<string>()
        let mutable instrNo = 0
        let emit (s: string) =
            body.Add(string instrNo + ": " + s)
            instrNo <- instrNo + 1

        let pipeStage =
            match k.Stage with
            | Stage.Vertex   -> Pipe.ShaderVertex
            | Stage.Fragment -> Pipe.ShaderFragment
            | Stage.Compute _ -> Pipe.ShaderCompute

        let stageHeader =
            match k.Stage with
            | Stage.Vertex   -> "VERT"
            | Stage.Fragment -> "FRAG"
            | Stage.Compute _ -> "COMP"

        // Scan uses across nested blocks.
        let usedBuiltins = HashSet<Builtin>()
        let mutable usesPosOut = false
        let mutable usesDepthOut = false
        let mutable usesShared = false
        let usedSamplers = HashSet<int * int>()
        // Texture bindings sampled as cubes or 2D arrays.
        let cubeTextures = HashSet<int>()
        let arrayTextures = HashSet<int>()
        let valueTypes = Dictionary<ValueId, Ty>()
        let rec scan (blk: Block) =
            for i in blk.Instrs do
                match i with
                | Instr.Const(v, t, _)
                | Instr.Bin(v, t, _, _, _)
                | Instr.Un(v, t, _, _)
                | Instr.Extract(v, t, _, _)
                | Instr.Insert(v, t, _, _, _)
                | Instr.Compose(v, t, _)
                | Instr.Select(v, t, _, _, _)
                | Instr.AllocLocal(v, t)
                | Instr.LoadLocal(v, t, _)
                | Instr.LoadInput(v, t, _)
                | Instr.LoadUniform(v, t, _, _)
                | Instr.LoadUniformOffset(v, t, _, _, _)
                | Instr.LoadBuffer(v, t, _, _)
                | Instr.AtomicBuffer(v, t, _, _, _, _)
                | Instr.Dfdx(v, t, _)
                | Instr.Dfdy(v, t, _)
                | Instr.MatrixTimesVector(v, t, _, _) ->
                    valueTypes.[v] <- t
                | Instr.LoadShared(v, t, _)
                | Instr.AtomicShared(v, t, _, _, _) ->
                    valueTypes.[v] <- t
                    usesShared <- true
                | Instr.StoreShared _ -> usesShared <- true
                | Instr.LoadBuiltin(v, t, b) ->
                    valueTypes.[v] <- t
                    usedBuiltins.Add b |> ignore
                | Instr.StoreBuiltin(Builtin.Position, _) -> usesPosOut <- true
                | Instr.StoreBuiltin(Builtin.FragDepth, _) -> usesDepthOut <- true
                | Instr.SampleTexture(v, t, tb, uv) ->
                    valueTypes.[v] <- t
                    usedSamplers.Add(tb, tb) |> ignore
                    match valueTypes.TryGetValue uv with
                    | true, Vec(_, 3) -> arrayTextures.Add tb |> ignore
                    | _ -> ()
                | Instr.SampleTextureLod(v, t, tb, uv, _) ->
                    valueTypes.[v] <- t
                    usedSamplers.Add(tb, tb) |> ignore
                    match valueTypes.TryGetValue uv with
                    | true, Vec(_, 3) -> arrayTextures.Add tb |> ignore
                    | _ -> ()
                | Instr.TexelFetch(v, t, tb, coord, _) ->
                    valueTypes.[v] <- t
                    usedSamplers.Add(tb, tb) |> ignore
                    match valueTypes.TryGetValue coord with
                    | true, Vec(_, 3) -> arrayTextures.Add tb |> ignore
                    | _ -> ()
                | Instr.TextureSize(v, t, tb, _) ->
                    valueTypes.[v] <- t
                    usedSamplers.Add(tb, tb) |> ignore
                    match t with
                    | Vec(_, 3) -> arrayTextures.Add tb |> ignore
                    | _ -> ()
                | Instr.LoadImage(v, t, tb, _) ->
                    valueTypes.[v] <- t
                    usedSamplers.Add(tb, tb) |> ignore
                | Instr.SampleTextureWithSampler(v, t, tb, sb, uv)
                | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, _) ->
                    valueTypes.[v] <- t
                    usedSamplers.Add(tb, sb) |> ignore
                    match valueTypes.TryGetValue uv with
                    | true, Vec(_, 3) -> arrayTextures.Add tb |> ignore
                    | _ -> ()
                | Instr.SampleCubeWithSampler(v, t, tb, sb, _) ->
                    valueTypes.[v] <- t
                    usedSamplers.Add(tb, sb) |> ignore
                    cubeTextures.Add tb |> ignore
                | Instr.If(_, t, e) -> scan t; scan e
                | Instr.Loop bd -> scan bd
                | _ -> ()
        scan k.Body

        // Properties
        match k.Stage with
        | Stage.Compute (lx, ly, lz) ->
            decls.Add("PROPERTY CS_FIXED_BLOCK_WIDTH " + string lx)
            decls.Add("PROPERTY CS_FIXED_BLOCK_HEIGHT " + string ly)
            decls.Add("PROPERTY CS_FIXED_BLOCK_DEPTH " + string lz)
        | Stage.Fragment when usesDepthOut ->
            decls.Add("PROPERTY FS_DEPTH_LAYOUT 1") // TGSI_FS_DEPTH_LAYOUT_ANY
        | _ -> ()

        // Input declarations
        let inputMap = Dictionary<int, int>()
        let mutable nextIn = 0
        let sortedInputs = k.Inputs |> List.sortBy (fun d -> d.Index)
        for inp in sortedInputs do
            let slot = nextIn
            nextIn <- nextIn + 1
            inputMap.[inp.Index] <- slot
            match k.Stage with
            | Stage.Vertex ->
                decls.Add("DCL IN[" + string slot + "]")
            | Stage.Fragment ->
                let interp =
                    match tyScalar inp.Ty with
                    | I32 | U32 | Bool -> "CONSTANT"
                    | F32 -> "PERSPECTIVE"
                decls.Add("DCL IN[" + string slot + "], GENERIC[" + string inp.Index + "], " + interp)
            | Stage.Compute _ -> ()

        let fragCoordIn =
            if k.Stage = Stage.Fragment && usedBuiltins.Contains Builtin.FragCoord then
                let s = nextIn
                nextIn <- nextIn + 1
                decls.Add("DCL IN[" + string s + "], POSITION")
                s
            else -1

        let faceIn =
            if usedBuiltins.Contains Builtin.FrontFacing then
                let s = nextIn
                nextIn <- nextIn + 1
                decls.Add("DCL IN[" + string s + "], FACE, CONSTANT")
                s
            else -1

        // System values
        let svMap = Dictionary<string, int>()
        let mutable nextSv = 0
        let ensureSv (semantic: string) =
            match svMap.TryGetValue semantic with
            | true, idx -> idx
            | _ ->
                let idx = nextSv
                nextSv <- nextSv + 1
                decls.Add("DCL SV[" + string idx + "], " + semantic)
                svMap.[semantic] <- idx
                idx

        for b in usedBuiltins do
            match b with
            | Builtin.VertexIndex   -> ensureSv "VERTEXID" |> ignore
            | Builtin.InstanceIndex -> ensureSv "INSTANCEID" |> ignore
            | Builtin.WorkitemIdX | Builtin.WorkitemIdY | Builtin.WorkitemIdZ ->
                ensureSv "THREAD_ID" |> ignore
            | Builtin.WorkgroupIdX | Builtin.WorkgroupIdY | Builtin.WorkgroupIdZ ->
                ensureSv "BLOCK_ID" |> ignore
            | Builtin.GlobalInvocationIdX | Builtin.GlobalInvocationIdY | Builtin.GlobalInvocationIdZ ->
                ensureSv "BLOCK_ID" |> ignore
                ensureSv "THREAD_ID" |> ignore
            | Builtin.NumWorkgroupsX | Builtin.NumWorkgroupsY | Builtin.NumWorkgroupsZ ->
                ensureSv "GRID_SIZE" |> ignore
            | _ -> ()

        // Output declarations
        let outputSlotMap = Dictionary<int, int>()
        let mutable nextOut = 0
        let posOutSlot =
            if usesPosOut then
                let s = nextOut
                nextOut <- nextOut + 1
                decls.Add("DCL OUT[" + string s + "], POSITION")
                s
            else -1
        let depthOutSlot =
            if usesDepthOut then
                let s = nextOut
                nextOut <- nextOut + 1
                decls.Add("DCL OUT[" + string s + "].z, POSITION")
                s
            else -1
        let sortedOutputs = k.Outputs |> List.sortBy (fun d -> d.Index)
        for outp in sortedOutputs do
            let s = nextOut
            nextOut <- nextOut + 1
            outputSlotMap.[outp.Index] <- s
            match k.Stage with
            | Stage.Vertex ->
                decls.Add("DCL OUT[" + string s + "], GENERIC[" + string outp.Index + "]")
            | Stage.Fragment ->
                if outp.Index = 0 then decls.Add("DCL OUT[" + string s + "], COLOR")
                else decls.Add("DCL OUT[" + string s + "], COLOR[" + string outp.Index + "]")
            | Stage.Compute _ -> ()

        // Uniform buffers (dense remapping so GLSL binding 16+ fits TGSI slots)
        let uniMap = Dictionary<int * int, int>()
        // Slot zero is the inline constant file, not a GPU buffer binding.
        if correctViewport && usesPosOut then decls.Add("DCL CONST[0][0]")
        // Emitting the loads finds each slot's extent; its declaration is then
        // inserted here.
        let uniDeclIndex = decls.Count
        let uniBytes = List<int>()
        uniBytes.Add 0
        for u in k.Uniforms |> List.sortBy (fun u -> u.Set, u.Binding) do
            let key = (u.Set, u.Binding)
            if not (uniMap.ContainsKey key) then
                uniMap.[key] <- uniBytes.Count
                uniBytes.Add 0

        // Storage buffers (compute)
        let bufMap = Dictionary<int, int>()
        let mutable nextBuf = 0
        for bf in k.Buffers |> List.sortBy (fun b -> b.Binding) do
            if not (bufMap.ContainsKey bf.Binding) then
                let slot = nextBuf
                nextBuf <- nextBuf + 1
                bufMap.[bf.Binding] <- slot
                decls.Add("DCL BUFFER[" + string slot + "]")

        // Workgroup shared memory (compute)
        if usesShared || k.SharedBytes > 0 then
            decls.Add("DCL MEMORY[0], SHARED")

        // Textures & samplers (dense remapping)
        let texMap = Dictionary<int * int, int>()
        for pair in (usedSamplers |> Seq.sort) do
            let slot = texMap.Count
            texMap.[pair] <- slot
            decls.Add("DCL SAMP[" + string slot + "]")
            let target =
                if cubeTextures.Contains(fst pair) then "CUBE"
                elif arrayTextures.Contains(fst pair) then "2D_ARRAY"
                else "2D"
            decls.Add("DCL SVIEW[" + string slot + "], " + target + ", FLOAT")

        // Temporaries & immediates
        let mutable nextTemp = 0
        let allocTemp () =
            let t = nextTemp
            nextTemp <- nextTemp + 1
            "TEMP[" + string t + "]"

        let immList = List<string>()
        let immCache = Dictionary<string, string>()
        let getImm (kind: ImmKind) (vals: string list) : string =
            let padded =
                match vals with
                | [ a ] -> [ a; a; a; a ]
                | [ a; b ] -> [ a; b; b; b ]
                | [ a; b; c ] -> [ a; b; c; c ]
                | a :: b :: c :: d :: _ -> [ a; b; c; d ]
                | [] -> [ "0"; "0"; "0"; "0" ]
            let kindStr = match kind with ImmF32 -> "FLT32" | ImmI32 -> "INT32" | ImmU32 -> "UINT32"
            let key = kindStr + " { " + (String.concat ", " padded) + " }"
            match immCache.TryGetValue key with
            | true, name -> name
            | _ ->
                let idx = immList.Count
                let name = "IMM[" + string idx + "]"
                immList.Add(name + " " + key)
                immCache.[key] <- name
                name

        let immF (f: float32) =
            if Gpu.RbtCompat.singleIsFinite f then getImm ImmF32 [ fmtF32 f ]
            else getImm ImmU32 [ string (Gpu.RbtCompat.singleToUInt32Bits f) ]
        let immI (i: int32) = getImm ImmI32 [ string i ]
        let immU (u: uint32) = getImm ImmU32 [ string u ]

        // SSA value tracking: ValueId -> (register string, Ty)
        let valReg = Dictionary<ValueId, string * Ty>()
        let getVal (id: ValueId) =
            match valReg.TryGetValue id with
            | true, r -> r
            | _ -> failwith ("Virgl.TGSI: undefined value %" + string id)
        let setVal (id: ValueId) (reg: string) (ty: Ty) =
            valReg.[id] <- (reg, ty)

        // Track constant i32/u32 values, including sums and products of them, for
        // constant UBO offset folding. Frontends add member offsets separately.
        let constInt = Dictionary<ValueId, int>()
        let aligned16 = HashSet<ValueId>()

        let uniformWidth = function
            | Scalar _ -> 1
            | Vec (_, n) when n >= 1 && n <= 4 -> n
            | ty -> failwith ("Virgl.TGSI: cannot load " + Print.ty ty + " from a uniform buffer")

        let emitLoadUniform (dst: string) (ty: Ty) (set: int) (binding: int) (offBytes: int) =
            let slot = uniMap.[(set, binding)]
            let w = uniformWidth ty
            if offBytes < 0 || offBytes % 4 <> 0 || offBytes > maxUniformBytes - 4 * w then
                failwith ("Virgl.TGSI: invalid uniform offset " + string offBytes + " for " + Print.ty ty)
            uniBytes.[slot] <- max uniBytes.[slot] ((offBytes + 4 * w + 15) &&& ~~~15)
            let baseWord = offBytes / 4
            let vecIdx = baseWord / 4
            let lane = baseWord % 4
            if lane = 0 then
                let swz = match w with 1 -> ".xxxx" | 2 -> ".xyyy" | 3 -> ".xyzz" | _ -> ""
                emit ("MOV " + dst + (writeMask w) + ", CONST[" + string slot + "][" + string vecIdx + "]" + swz)
            elif lane + w <= 4 then
                let swz = [ for c in 0 .. w - 1 -> compChar (lane + c) ] |> String.concat ""
                let pad = String.replicate (4 - w) (compChar (lane + w - 1))
                emit ("MOV " + dst + (writeMask w) + ", CONST[" + string slot + "][" + string vecIdx + "]." + swz + pad)
            else
                // Straddles a vec4 boundary; emit component-by-component.
                for c in 0 .. w - 1 do
                    let wi = baseWord + c
                    let vi = wi / 4
                    let li = wi % 4
                    emit ("MOV " + dst + "." + (compChar c) + ", CONST[" + string slot + "][" + string vi + "]." + (splat li))

        let mutable dynamicSlots = 0UL

        // An offset that is negative, unaligned or too large reads as zero. Every
        // fetch uses a checked address, so none is ever outside the declaration.
        let emitLoadUniformDynamic (dst: string) (ty: Ty) (set: int) (binding: int) (offR: string) (isAligned16: bool) =
            let slot = uniMap.[(set, binding)]
            let w = uniformWidth ty
            if slot >= 64 then failwith ("Virgl.TGSI: too many uniform buffers for a dynamic load from slot " + string slot)
            uniBytes.[slot] <- maxUniformBytes
            dynamicSlots <- dynamicSlots ||| (1UL <<< slot)
            let ctl = allocTemp ()
            let fetch (reg: string) (byteAddress: string) =
                emit ("USHR " + ctl + ".z, " + byteAddress + ", " + (immU 4u) + ".xxxx")
                emit ("UARL ADDR[0].x, " + ctl + ".zzzz")
                emit ("MOV " + reg + ", CONST[" + string slot + "][ADDR[0].x]")
            if isAligned16 && w = 4 then
                // Offset is provably 16-byte aligned (e.g., D3D9 row * 16): no vec4 straddle or lane rotation.
                emit ("USLT " + ctl + ".x, " + offR + ".xxxx, " + (immU (uint32 (maxUniformBytes - 15))) + ".xxxx")
                emit ("UCMP " + ctl + ".y, " + ctl + ".xxxx, " + offR + ".xxxx, " + (immU 0u) + ".xxxx")
                fetch dst (ctl + ".yyyy")
                emit ("UCMP " + dst + ", " + ctl + ".xxxx, " + dst + ", " + (immU 0u))
            else
                // ctl.x: offset is valid (the unsigned compare rejects negatives).
                // ctl.y: the offset if valid, otherwise 0.
                emit ("AND " + ctl + ".x, " + offR + ".xxxx, " + (immU 3u) + ".xxxx")
                emit ("USEQ " + ctl + ".x, " + ctl + ".xxxx, " + (immU 0u) + ".xxxx")
                emit ("USLT " + ctl + ".y, " + offR + ".xxxx, " + (immU (uint32 (maxUniformBytes - 4 * w + 1))) + ".xxxx")
                emit ("AND " + ctl + ".x, " + ctl + ".xxxx, " + ctl + ".yyyy")
                emit ("UCMP " + ctl + ".y, " + ctl + ".xxxx, " + offR + ".xxxx, " + (immU 0u) + ".xxxx")
                fetch dst (ctl + ".yyyy")
                if w > 1 then
                    // Fetch the vec4 holding the last component, which may be the same
                    // one. Lanes before the first component can only come from there.
                    let tail = allocTemp ()
                    let before = allocTemp ()
                    emit ("UADD " + ctl + ".z, " + ctl + ".yyyy, " + (immU (uint32 (4 * (w - 1)))) + ".xxxx")
                    fetch tail (ctl + ".zzzz")
                    emit ("AND " + ctl + ".z, " + ctl + ".yyyy, " + (immU 15u) + ".xxxx")
                    emit ("USLT " + before + ", " + (getImm ImmU32 [ "0"; "4"; "8"; "12" ]) + ", " + ctl + ".zzzz")
                    emit ("UCMP " + dst + ", " + before + ", " + tail + ", " + dst)
                // Rotate the first component into lane x: by two lanes, then by one.
                emit ("AND " + ctl + ".zw, " + ctl + ".yyyy, " + (getImm ImmU32 [ "8"; "8"; "8"; "4" ]))
                emit ("UCMP " + dst + ", " + ctl + ".zzzz, " + dst + ".zwxy, " + dst)
                emit ("UCMP " + dst + ", " + ctl + ".wwww, " + dst + ".yzwx, " + dst)
                emit ("UCMP " + dst + (writeMask w) + ", " + ctl + ".xxxx, " + dst + ", " + (immU 0u))

        let rec emitBlock (blk: Block) =
            for ins in blk.Instrs do
                emitInstr ins

        and emitInstr (ins: Instr) =
            match ins with
            | Instr.Const(v, t, c) ->
                match c with
                | CF32 f -> setVal v (immF f) t
                | CI32 i -> constInt.[v] <- int i; setVal v (immI i) t
                | CU32 u -> constInt.[v] <- int u; setVal v (immU u) t
                | CBool bv -> setVal v (immU (if bv then 0xFFFFFFFFu else 0u)) t
                | CVec cs ->
                    let dst = allocTemp ()
                    let sty = tyScalar t
                    let nonFiniteFloat =
                        sty = F32 && cs |> List.exists (function CF32 f -> not (Gpu.RbtCompat.singleIsFinite f) | _ -> false)
                    let parts =
                        cs |> List.map (function
                            | CF32 f when nonFiniteFloat -> string (Gpu.RbtCompat.singleToUInt32Bits f)
                            | CF32 f -> fmtF32 f
                            | CI32 i -> string i
                            | CU32 u -> string u
                            | CBool b -> if b then "4294967295" else "0"
                            | CVec _ -> "0")
                    let kind =
                        if nonFiniteFloat then ImmU32
                        else match sty with F32 -> ImmF32 | I32 -> ImmI32 | U32 | Bool -> ImmU32
                    emit ("MOV " + dst + ", " + (getImm kind parts))
                    setVal v dst t

            | Instr.AllocLocal(v, t) ->
                let slot = allocTemp ()
                setVal v slot t

            | Instr.LoadLocal(v, t, slot) ->
                let sr, _ = getVal slot
                let dst = allocTemp ()
                emit ("MOV " + dst + (writeMask (tyWidth t)) + ", " + sr)
                setVal v dst t

            | Instr.StoreLocal(slot, value) ->
                let sr, st = getVal slot
                let vr, _ = getVal value
                emit ("MOV " + sr + (writeMask (tyWidth st)) + ", " + vr)

            | Instr.LoadInput(v, t, idx) ->
                let slot = inputMap.[idx]
                setVal v ("IN[" + string slot + "]") t

            | Instr.StoreOutput(idx, value) ->
                let vr, vt = getVal value
                let slot = outputSlotMap.[idx]
                let w = tyWidth vt
                emit ("MOV OUT[" + string slot + "]" + (writeMask w) + ", " + vr)

            | Instr.StoreBuiltin(Builtin.Position, value) ->
                let vr, _ = getVal value
                let out = "OUT[" + string posOutSlot + "]"
                if correctViewport then
                    // The offset is scaled by w, so it survives the perspective
                    // divide and is applied before clipping.
                    let scaled = allocTemp ()
                    emit ("MUL " + scaled + ".xy, " + vr + ", CONST[0][0]")
                    emit ("MAD " + out + ".xy, " + vr + ".wwww, CONST[0][0].zwww, " + scaled)
                    emit ("MOV " + out + ".zw, " + vr)
                else
                    emit ("MOV " + out + ", " + vr)

            | Instr.StoreBuiltin(Builtin.FragDepth, value) ->
                let vr, _ = getVal value
                emit ("MOV OUT[" + string depthOutSlot + "].z, " + vr + ".xxxx")

            | Instr.StoreBuiltin(b, _) ->
                failwith ("Virgl.TGSI: unsupported StoreBuiltin " + Print.builtin b)

            | Instr.LoadBuiltin(v, t, btn) ->
                let dst = allocTemp ()
                match btn with
                | Builtin.VertexIndex ->
                    emit ("MOV " + dst + ".x, SV[" + string (ensureSv "VERTEXID") + "].xxxx")
                | Builtin.InstanceIndex ->
                    emit ("MOV " + dst + ".x, SV[" + string (ensureSv "INSTANCEID") + "].xxxx")
                | Builtin.FragCoord ->
                    emit ("MOV " + dst + ", IN[" + string fragCoordIn + "]")
                | Builtin.FrontFacing ->
                    emit ("FSLT " + dst + ".x, " + (immF 0.0f) + ".xxxx, IN[" + string faceIn + "].xxxx")
                | Builtin.WorkitemIdX -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "THREAD_ID") + "].xxxx")
                | Builtin.WorkitemIdY -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "THREAD_ID") + "].yyyy")
                | Builtin.WorkitemIdZ -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "THREAD_ID") + "].zzzz")
                | Builtin.WorkgroupIdX -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "BLOCK_ID") + "].xxxx")
                | Builtin.WorkgroupIdY -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "BLOCK_ID") + "].yyyy")
                | Builtin.WorkgroupIdZ -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "BLOCK_ID") + "].zzzz")
                | Builtin.NumWorkgroupsX -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "GRID_SIZE") + "].xxxx")
                | Builtin.NumWorkgroupsY -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "GRID_SIZE") + "].yyyy")
                | Builtin.NumWorkgroupsZ -> emit ("MOV " + dst + ".x, SV[" + string (ensureSv "GRID_SIZE") + "].zzzz")
                | Builtin.GlobalInvocationIdX | Builtin.GlobalInvocationIdY | Builtin.GlobalInvocationIdZ ->
                    let (lx, ly, lz) = match k.Stage with Stage.Compute s -> s | _ -> (1, 1, 1)
                    let comp, sz =
                        match btn with
                        | Builtin.GlobalInvocationIdX -> "x", lx
                        | Builtin.GlobalInvocationIdY -> "y", ly
                        | _ -> "z", lz
                    let bid = ensureSv "BLOCK_ID"
                    let tid = ensureSv "THREAD_ID"
                    let lane = String.replicate 4 comp
                    emit ("UMAD " + dst + ".x, SV[" + string bid + "]." + lane + ", " + (immU (uint32 sz)) + ".xxxx, SV[" + string tid + "]." + lane)
                | other -> failwith ("Virgl.TGSI: unsupported LoadBuiltin " + Print.builtin other)
                setVal v dst t

            | Instr.LoadUniform(v, t, set, binding) ->
                let dst = allocTemp ()
                emitLoadUniform dst t set binding 0
                setVal v dst t

            | Instr.LoadUniformOffset(v, t, set, binding, offV) ->
                let offR, offTy = getVal offV
                match offTy with
                | Scalar (I32 | U32) -> ()
                | _ -> failwith ("Virgl.TGSI: uniform offset must be i32 or u32, not " + Print.ty offTy)
                let dst = allocTemp ()
                match constInt.TryGetValue offV with
                | true, offBytes -> emitLoadUniform dst t set binding offBytes
                | _ -> emitLoadUniformDynamic dst t set binding offR (aligned16.Contains offV)
                setVal v dst t

            | Instr.LoadBuffer(v, t, binding, offV) ->
                let dst = allocTemp ()
                let offR, _ = getVal offV
                let slot = bufMap.[binding]
                emit ("LOAD " + dst + (writeMask (tyWidth t)) + ", BUFFER[" + string slot + "], " + offR + ".xxxx")
                setVal v dst t

            | Instr.StoreBuffer(binding, offV, valV) ->
                let offR, _ = getVal offV
                let vr, vt = getVal valV
                let slot = bufMap.[binding]
                emit ("STORE BUFFER[" + string slot + "]" + (writeMask (tyWidth vt)) + ", " + offR + ".xxxx, " + vr)

            | Instr.LoadShared(v, t, offV) ->
                let dst = allocTemp ()
                let offR, _ = getVal offV
                emit ("LOAD " + dst + (writeMask (tyWidth t)) + ", MEMORY[0], " + offR + ".xxxx")
                setVal v dst t

            | Instr.StoreShared(offV, valV) ->
                let offR, _ = getVal offV
                let vr, vt = getVal valV
                emit ("STORE MEMORY[0]" + (writeMask (tyWidth vt)) + ", " + offR + ".xxxx, " + vr)

            | Instr.AtomicBuffer(v, t, op, binding, offV, valV) ->
                let dst = allocTemp ()
                let offR, _ = getVal offV
                let vr, _ = getVal valV
                let slot = bufMap.[binding]
                let mnem =
                    match op, tyScalar t with
                    | AAdd, _ -> "ATOMUADD"
                    | AMin, I32 -> "ATOMIMIN" | AMin, _ -> "ATOMUMIN"
                    | AMax, I32 -> "ATOMIMAX" | AMax, _ -> "ATOMUMAX"
                    | AAnd, _ -> "ATOMAND" | AOr, _ -> "ATOMOR" | AXor, _ -> "ATOMXOR" | AXchg, _ -> "ATOMXCHG"
                emit (mnem + " " + dst + ".x, BUFFER[" + string slot + "], " + offR + ".xxxx, " + vr + ".xxxx")
                setVal v dst t

            | Instr.AtomicShared(v, t, op, offV, valV) ->
                let dst = allocTemp ()
                let offR, _ = getVal offV
                let vr, _ = getVal valV
                let mnem =
                    match op, tyScalar t with
                    | AAdd, _ -> "ATOMUADD"
                    | AMin, I32 -> "ATOMIMIN" | AMin, _ -> "ATOMUMIN"
                    | AMax, I32 -> "ATOMIMAX" | AMax, _ -> "ATOMUMAX"
                    | AAnd, _ -> "ATOMAND" | AOr, _ -> "ATOMOR" | AXor, _ -> "ATOMXOR" | AXchg, _ -> "ATOMXCHG"
                emit (mnem + " " + dst + ".x, MEMORY[0], " + offR + ".xxxx, " + vr + ".xxxx")
                setVal v dst t

            | Instr.Barrier ->
                emit "MEMBAR 15"
                emit "BARRIER"

            | Instr.Extract(v, t, srcV, idx) ->
                let sr, _ = getVal srcV
                let dst = allocTemp ()
                emit ("MOV " + dst + ".x, " + sr + "." + (splat idx))
                setVal v dst t

            | Instr.Insert(v, t, vecV, idx, elemV) ->
                let vr, _ = getVal vecV
                let er, _ = getVal elemV
                let dst = allocTemp ()
                emit ("MOV " + dst + (writeMask (tyWidth t)) + ", " + vr)
                emit ("MOV " + dst + "." + (compChar idx) + ", " + er + ".xxxx")
                setVal v dst t

            | Instr.Compose(v, t, parts) ->
                let dst = allocTemp ()
                parts |> List.iteri (fun i pv ->
                    let pr, _ = getVal pv
                    emit ("MOV " + dst + "." + (compChar i) + ", " + pr + ".xxxx"))
                setVal v dst t

            | Instr.Select(v, t, cndV, aV, bV) ->
                let cr, _ = getVal cndV
                let ar, _ = getVal aV
                let br, _ = getVal bV
                let dst = allocTemp ()
                emit ("UCMP " + dst + (writeMask (tyWidth t)) + ", " + cr + ".xxxx, " + ar + ", " + br)
                setVal v dst t

            | Instr.SampleTexture(v, t, tb, uvV) ->
                emitInstr (Instr.SampleTextureWithSampler(v, t, tb, tb, uvV))

            | Instr.SampleTextureLod(v, t, tb, uvV, lodV) ->
                emitInstr (Instr.SampleTextureLodWithSampler(v, t, tb, tb, uvV, lodV))

            | Instr.SampleTextureWithSampler(v, t, tb, sb, uvV) ->
                let uvr, _ = getVal uvV
                let dst = allocTemp ()
                let slot = texMap.[(tb, sb)]
                let target = if arrayTextures.Contains tb then "2D_ARRAY" else "2D"
                emit ("TEX " + dst + ", " + uvr + ", SAMP[" + string slot + "], " + target)
                setVal v dst t

            | Instr.SampleCubeWithSampler(v, t, tb, sb, dirV) ->
                let dirR, _ = getVal dirV
                let dst = allocTemp ()
                let slot = texMap.[(tb, sb)]
                emit ("TEX " + dst + ", " + dirR + ", SAMP[" + string slot + "], CUBE")
                setVal v dst t

            | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uvV, lodV) ->
                let uvr, _ = getVal uvV
                let lodr, _ = getVal lodV
                let dst = allocTemp ()
                let slot = texMap.[(tb, sb)]
                let coord = allocTemp ()
                let isArr = arrayTextures.Contains tb
                if isArr then
                    emit ("MOV " + coord + ".xyz, " + uvr + ".xyzz")
                else
                    emit ("MOV " + coord + ".xy, " + uvr + ".xyyy")
                    emit ("MOV " + coord + ".z, " + (immF 0.0f) + ".xxxx")
                emit ("MOV " + coord + ".w, " + lodr + ".xxxx")
                emit ("TXL " + dst + ", " + coord + ", SAMP[" + string slot + "], " + (if isArr then "2D_ARRAY" else "2D"))
                setVal v dst t

            | Instr.TexelFetch(v, t, tb, coordV, lodV) ->
                let cr, _ = getVal coordV
                let lr, _ = getVal lodV
                let dst = allocTemp ()
                let slot = texMap.[(tb, tb)]
                let tmp = allocTemp ()
                let isArr = arrayTextures.Contains tb
                if isArr then
                    emit ("MOV " + tmp + ".xyz, " + cr + ".xyzz")
                else
                    emit ("MOV " + tmp + ".xy, " + cr + ".xyyy")
                emit ("MOV " + tmp + ".w, " + lr + ".xxxx")
                emit ("TXF " + dst + ", " + tmp + ", SAMP[" + string slot + "], " + (if isArr then "2D_ARRAY" else "2D"))
                setVal v dst t

            | Instr.TextureSize(v, t, tb, lodV) ->
                let lr, _ = getVal lodV
                let dst = allocTemp ()
                let slot = texMap.[(tb, tb)]
                let target = if arrayTextures.Contains tb then "2D_ARRAY" else "2D"
                emit ("TXQ " + dst + (writeMask (tyWidth t)) + ", " + lr + ".xxxx, SAMP[" + string slot + "], " + target)
                setVal v dst t

            | Instr.LoadImage(v, t, tb, coordV) ->
                let cr, _ = getVal coordV
                let dst = allocTemp ()
                let slot = texMap.[(tb, tb)]
                emit ("TXF " + dst + ", " + cr + ", SAMP[" + string slot + "], 2D")
                setVal v dst t

            | Instr.StoreImage _ ->
                failwith "VirGL storage images require an image format and writable image binding"

            | Instr.Dfdx(v, t, xV) ->
                let xr, _ = getVal xV
                let dst = allocTemp ()
                emit ("DDX " + dst + (writeMask (tyWidth t)) + ", " + xr)
                setVal v dst t

            | Instr.Dfdy(v, t, xV) ->
                let xr, _ = getVal xV
                let dst = allocTemp ()
                emit ("DDY " + dst + (writeMask (tyWidth t)) + ", " + xr)
                setVal v dst t

            | Instr.Discard ->
                emit "KILL"

            | Instr.Bin(v, t, op, aV, bV) ->
                let ar, at = getVal aV
                let br, bt = getVal bV
                let dst = allocTemp ()
                let sty = tyScalar at
                let isF = sty = F32
                let isU = sty = U32
                let wm = writeMask (tyWidth t)
                let broadcast ty (r: string) =
                    if tyWidth ty = 1 && tyWidth t > 1 then r + ".xxxx" else r
                let aSrc = broadcast at ar
                let bSrc = broadcast bt br
                match op with
                | BinOp.Add ->
                    emit ((if isF then "ADD" else "UADD") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Sub ->
                    emit ((if isF then "ADD" else "UADD") + " " + dst + wm + ", " + aSrc + ", -" + bSrc)
                | BinOp.Mul ->
                    emit ((if isF then "MUL" else "UMUL") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Div ->
                    emit ((if isF then "DIV" elif isU then "UDIV" else "IDIV") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Rem ->
                    if isF then
                        let q = allocTemp ()
                        emit ("DIV " + q + wm + ", " + aSrc + ", " + bSrc)
                        emit ("TRUNC " + q + wm + ", " + q)
                        emit ("MAD " + dst + wm + ", -" + q + ", " + bSrc + ", " + aSrc)
                    else
                        emit ((if isU then "UMOD" else "MOD") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.And -> emit ("AND " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Or  -> emit ("OR " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Xor -> emit ("XOR " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Shl -> emit ("SHL " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.LShr -> emit ("USHR " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.AShr -> emit ("ISHR " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Min ->
                    emit ((if isF then "MIN" elif isU then "UMIN" else "IMIN") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Max ->
                    emit ((if isF then "MAX" elif isU then "UMAX" else "IMAX") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Eq ->
                    emit ((if isF then "FSEQ" else "USEQ") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Ne ->
                    emit ((if isF then "FSNE" else "USNE") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Lt ->
                    emit ((if isF then "FSLT" elif isU then "USLT" else "ISLT") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Ge ->
                    emit ((if isF then "FSGE" elif isU then "USGE" else "ISGE") + " " + dst + wm + ", " + aSrc + ", " + bSrc)
                | BinOp.Gt ->
                    emit ((if isF then "FSLT" elif isU then "USLT" else "ISLT") + " " + dst + wm + ", " + bSrc + ", " + aSrc)
                | BinOp.Le ->
                    emit ((if isF then "FSGE" elif isU then "USGE" else "ISGE") + " " + dst + wm + ", " + bSrc + ", " + aSrc)
                | BinOp.Dot ->
                    let dp = match tyWidth at with 2 -> "DP2" | 3 -> "DP3" | _ -> "DP4"
                    emit (dp + " " + dst + ".x, " + ar + ", " + br)
                | BinOp.Pow ->
                    let safeA = allocTemp ()
                    emit ("MOV " + safeA + ".x, |" + ar + ".xxxx|")
                    emit ("MAX " + safeA + ".x, " + safeA + ".xxxx, " + (immF 1e-6f) + ".xxxx")
                    emit ("POW " + dst + ".x, " + safeA + ".xxxx, " + br + ".xxxx")
                | BinOp.Step ->
                    emit ("SGE " + dst + wm + ", " + bSrc + ", " + aSrc)
                | BinOp.Cross ->
                    let t1 = allocTemp ()
                    let t2 = allocTemp ()
                    emit ("MUL " + t1 + ".xyz, " + ar + ".yzxx, " + br + ".zxyy")
                    emit ("MUL " + t2 + ".xyz, " + ar + ".zxyy, " + br + ".yzxx")
                    emit ("ADD " + dst + ".xyz, " + t1 + ", -" + t2)
                | BinOp.Reflect ->
                    let d = allocTemp ()
                    let dp = match tyWidth at with 2 -> "DP2" | 3 -> "DP3" | _ -> "DP4"
                    emit (dp + " " + d + ".x, " + br + ", " + ar)
                    emit ("MUL " + d + ".x, " + d + ".xxxx, " + (immF 2.0f) + ".xxxx")
                    emit ("MAD " + dst + wm + ", -" + d + ".xxxx, " + br + ", " + ar)
                | BinOp.Distance ->
                    let diff = allocTemp ()
                    let sq = allocTemp ()
                    let dp = match tyWidth at with 2 -> "DP2" | 3 -> "DP3" | _ -> "DP4"
                    emit ("ADD " + diff + (writeMask (tyWidth at)) + ", " + ar + ", -" + br)
                    emit (dp + " " + sq + ".x, " + diff + ", " + diff)
                    emit ("SQRT " + dst + ".x, " + sq + ".xxxx")
                | BinOp.Atan2 ->
                    // Full 4-quadrant atan2(y, x) via minimax odd polynomial on [0, 1] (max err < 4e-8).
                    let ax = allocTemp ()
                    let ay = allocTemp ()
                    let mn = allocTemp ()
                    let mx = allocTemp ()
                    let isZero = allocTemp ()
                    let safeMx = allocTemp ()
                    let u = allocTemp ()
                    let u2 = allocTemp ()
                    let p = allocTemp ()
                    let alt = allocTemp ()
                    let swap = allocTemp ()
                    let q = allocTemp ()
                    let piMinusQ = allocTemp ()
                    let negX = allocTemp ()
                    let r = allocTemp ()
                    let negR = allocTemp ()
                    let negY = allocTemp ()
                    emit ("MOV " + ay + wm + ", |" + aSrc + "|")
                    emit ("MOV " + ax + wm + ", |" + bSrc + "|")
                    emit ("MIN " + mn + wm + ", " + ax + ", " + ay)
                    emit ("MAX " + mx + wm + ", " + ax + ", " + ay)
                    emit ("FSEQ " + isZero + wm + ", " + mx + ", " + (immF 0.0f))
                    emit ("UCMP " + safeMx + wm + ", " + isZero + ", " + (immF 1.0f) + ", " + mx)
                    emit ("DIV " + u + wm + ", " + mn + ", " + safeMx)
                    emit ("MUL " + u2 + wm + ", " + u + ", " + u)
                    emit ("MAD " + p + wm + ", " + u2 + ", " + (immF -0.0040540580f) + ", " + (immF 0.0218612288f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF -0.0559098861f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF 0.0964200441f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF -0.1390853351f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF 0.1994653599f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF -0.3332985605f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF 0.9999993329f))
                    emit ("MUL " + p + wm + ", " + u + ", " + p)
                    emit ("ADD " + alt + wm + ", " + (immF 1.57079637f) + ", -" + p)
                    emit ("FSLT " + swap + wm + ", " + ax + ", " + ay)
                    emit ("UCMP " + q + wm + ", " + swap + ", " + alt + ", " + p)
                    emit ("ADD " + piMinusQ + wm + ", " + (immF 3.14159274f) + ", -" + q)
                    emit ("FSLT " + negX + wm + ", " + bSrc + ", " + (immF 0.0f))
                    emit ("UCMP " + r + wm + ", " + negX + ", " + piMinusQ + ", " + q)
                    emit ("MOV " + negR + wm + ", -" + r)
                    emit ("FSLT " + negY + wm + ", " + aSrc + ", " + (immF 0.0f))
                    emit ("UCMP " + dst + wm + ", " + negY + ", " + negR + ", " + r)
                setVal v dst t
                match t, constInt.TryGetValue aV, constInt.TryGetValue bV with
                | Scalar (I32 | U32), (true, a), (true, b) ->
                    // Wraps like the emitted instruction.
                    match op with
                    | BinOp.Add -> constInt.[v] <- a + b
                    | BinOp.Sub -> constInt.[v] <- a - b
                    | BinOp.Mul -> constInt.[v] <- a * b
                    | _ -> ()
                | Scalar (I32 | U32), _, (true, b) when (op = BinOp.Mul && b % 16 = 0) || (op = BinOp.Shl && b >= 4) ->
                    aligned16.Add v |> ignore
                | Scalar (I32 | U32), (true, a), _ when op = BinOp.Mul && a % 16 = 0 ->
                    aligned16.Add v |> ignore
                | _ -> ()

            | Instr.Un(v, t, op, xV) ->
                let xr, xt = getVal xV
                let dst = allocTemp ()
                let isF = tyScalar xt = F32
                let wm = writeMask (tyWidth t)
                match op with
                | UnOp.Neg ->
                    emit ((if isF then "MOV" else "INEG") + " " + dst + wm + ", " + (if isF then "-" else "") + xr)
                | UnOp.Not ->
                    emit ("NOT " + dst + wm + ", " + xr)
                | UnOp.BitNot ->
                    emit ("NOT " + dst + wm + ", " + xr)
                | UnOp.Abs ->
                    emit ((if isF then "MOV" else "IABS") + " " + dst + wm + ", " + (if isF then "|" + xr + "|" else xr))
                | UnOp.Sqrt ->
                    for c in 0 .. tyWidth t - 1 do
                        emit ("SQRT " + dst + "." + (compChar c) + ", " + xr + "." + (splat c))
                | UnOp.Rsqrt ->
                    for c in 0 .. tyWidth t - 1 do
                        emit ("RSQ " + dst + "." + (compChar c) + ", " + xr + "." + (splat c))
                | UnOp.Rcp ->
                    for c in 0 .. tyWidth t - 1 do
                        emit ("RCP " + dst + "." + (compChar c) + ", " + xr + "." + (splat c))
                | UnOp.Floor -> emit ("FLR " + dst + wm + ", " + xr)
                | UnOp.Ceil  -> emit ("CEIL " + dst + wm + ", " + xr)
                | UnOp.Trunc -> emit ("TRUNC " + dst + wm + ", " + xr)
                | UnOp.Round -> emit ("ROUND " + dst + wm + ", " + xr)
                | UnOp.Fract -> emit ("FRC " + dst + wm + ", " + xr)
                | UnOp.Sign  -> emit ("SSG " + dst + wm + ", " + xr)
                | UnOp.Sin ->
                    for c in 0 .. tyWidth t - 1 do
                        emit ("SIN " + dst + "." + (compChar c) + ", " + xr + "." + (splat c))
                | UnOp.Cos ->
                    for c in 0 .. tyWidth t - 1 do
                        emit ("COS " + dst + "." + (compChar c) + ", " + xr + "." + (splat c))
                | UnOp.Tan ->
                    let s = allocTemp ()
                    let co = allocTemp ()
                    for c in 0 .. tyWidth t - 1 do
                        let cc = compChar c
                        emit ("SIN " + s + "." + cc + ", " + xr + "." + (splat c))
                        emit ("COS " + co + "." + cc + ", " + xr + "." + (splat c))
                        emit ("DIV " + dst + "." + cc + ", " + s + "." + (splat c) + ", " + co + "." + (splat c))
                | UnOp.Exp2 ->
                    for c in 0 .. tyWidth t - 1 do
                        emit ("EX2 " + dst + "." + (compChar c) + ", " + xr + "." + (splat c))
                | UnOp.Log2 ->
                    for c in 0 .. tyWidth t - 1 do
                        emit ("LG2 " + dst + "." + (compChar c) + ", " + xr + "." + (splat c))
                | UnOp.Asin ->
                    // Abramowitz & Stegun 4.4.46 minimax polynomial for acos(|x|) on [0, 1] (max err < 2.2e-8).
                    let ax = allocTemp ()
                    let p = allocTemp ()
                    let omx = allocTemp ()
                    let sq = allocTemp ()
                    let r = allocTemp ()
                    let pos = allocTemp ()
                    let negPos = allocTemp ()
                    let neg = allocTemp ()
                    emit ("MOV " + ax + wm + ", |" + xr + "|")
                    emit ("MIN " + ax + wm + ", " + ax + ", " + (immF 1.0f))
                    emit ("MAD " + p + wm + ", " + ax + ", " + (immF -0.0012624911f) + ", " + (immF 0.0066700901f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF -0.0170881256f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF 0.0308918810f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF -0.0501743046f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF 0.0889789874f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF -0.2145988016f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF 1.5707963050f))
                    emit ("ADD " + omx + wm + ", " + (immF 1.0f) + ", -" + ax)
                    emit ("MAX " + omx + wm + ", " + omx + ", " + (immF 0.0f))
                    for c in 0 .. tyWidth t - 1 do
                        emit ("SQRT " + sq + "." + (compChar c) + ", " + omx + "." + (splat c))
                    emit ("MUL " + r + wm + ", " + sq + ", " + p)
                    emit ("ADD " + pos + wm + ", " + (immF 1.57079637f) + ", -" + r)
                    emit ("MOV " + negPos + wm + ", -" + pos)
                    emit ("FSLT " + neg + wm + ", " + xr + ", " + (immF 0.0f))
                    emit ("UCMP " + dst + wm + ", " + neg + ", " + negPos + ", " + pos)
                | UnOp.Acos ->
                    // Abramowitz & Stegun 4.4.46 minimax polynomial for acos(x) on [-1, 1] (max err < 2.2e-8).
                    let ax = allocTemp ()
                    let p = allocTemp ()
                    let omx = allocTemp ()
                    let sq = allocTemp ()
                    let r = allocTemp ()
                    let piMinusR = allocTemp ()
                    let neg = allocTemp ()
                    emit ("MOV " + ax + wm + ", |" + xr + "|")
                    emit ("MIN " + ax + wm + ", " + ax + ", " + (immF 1.0f))
                    emit ("MAD " + p + wm + ", " + ax + ", " + (immF -0.0012624911f) + ", " + (immF 0.0066700901f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF -0.0170881256f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF 0.0308918810f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF -0.0501743046f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF 0.0889789874f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF -0.2145988016f))
                    emit ("MAD " + p + wm + ", " + p + ", " + ax + ", " + (immF 1.5707963050f))
                    emit ("ADD " + omx + wm + ", " + (immF 1.0f) + ", -" + ax)
                    emit ("MAX " + omx + wm + ", " + omx + ", " + (immF 0.0f))
                    for c in 0 .. tyWidth t - 1 do
                        emit ("SQRT " + sq + "." + (compChar c) + ", " + omx + "." + (splat c))
                    emit ("MUL " + r + wm + ", " + sq + ", " + p)
                    emit ("ADD " + piMinusR + wm + ", " + (immF 3.14159274f) + ", -" + r)
                    emit ("FSLT " + neg + wm + ", " + xr + ", " + (immF 0.0f))
                    emit ("UCMP " + dst + wm + ", " + neg + ", " + piMinusR + ", " + r)
                | UnOp.Atan ->
                    // Range reduction to [0, 1] + minimax odd polynomial (max err < 4e-8).
                    let ax = allocTemp ()
                    let mn = allocTemp ()
                    let mx = allocTemp ()
                    let u = allocTemp ()
                    let u2 = allocTemp ()
                    let p = allocTemp ()
                    let alt = allocTemp ()
                    let gt1 = allocTemp ()
                    let res = allocTemp ()
                    let negRes = allocTemp ()
                    let neg = allocTemp ()
                    emit ("MOV " + ax + wm + ", |" + xr + "|")
                    emit ("MIN " + mn + wm + ", " + ax + ", " + (immF 1.0f))
                    emit ("MAX " + mx + wm + ", " + ax + ", " + (immF 1.0f))
                    emit ("DIV " + u + wm + ", " + mn + ", " + mx)
                    emit ("MUL " + u2 + wm + ", " + u + ", " + u)
                    emit ("MAD " + p + wm + ", " + u2 + ", " + (immF -0.0040540580f) + ", " + (immF 0.0218612288f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF -0.0559098861f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF 0.0964200441f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF -0.1390853351f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF 0.1994653599f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF -0.3332985605f))
                    emit ("MAD " + p + wm + ", " + p + ", " + u2 + ", " + (immF 0.9999993329f))
                    emit ("MUL " + p + wm + ", " + u + ", " + p)
                    emit ("ADD " + alt + wm + ", " + (immF 1.57079637f) + ", -" + p)
                    emit ("FSLT " + gt1 + wm + ", " + (immF 1.0f) + ", " + ax)
                    emit ("UCMP " + res + wm + ", " + gt1 + ", " + alt + ", " + p)
                    emit ("MOV " + negRes + wm + ", -" + res)
                    emit ("FSLT " + neg + wm + ", " + xr + ", " + (immF 0.0f))
                    emit ("UCMP " + dst + wm + ", " + neg + ", " + negRes + ", " + res)
                | UnOp.FToI -> emit ("F2I " + dst + wm + ", " + xr)
                | UnOp.FToU -> emit ("F2U " + dst + wm + ", " + xr)
                | UnOp.IToF -> emit ("I2F " + dst + wm + ", " + xr)
                | UnOp.UToF -> emit ("U2F " + dst + wm + ", " + xr)
                | UnOp.BitcastFToI | UnOp.BitcastIToF | UnOp.BitcastFToU | UnOp.BitcastUToF ->
                    emit ("MOV " + dst + wm + ", " + xr)
                | UnOp.Length ->
                    let sq = allocTemp ()
                    let dp = match tyWidth xt with 2 -> "DP2" | 3 -> "DP3" | _ -> "DP4"
                    emit (dp + " " + sq + ".x, " + xr + ", " + xr)
                    emit ("SQRT " + dst + ".x, " + sq + ".xxxx")
                | UnOp.Normalize ->
                    let sq = allocTemp ()
                    let inv = allocTemp ()
                    let dp = match tyWidth xt with 2 -> "DP2" | 3 -> "DP3" | _ -> "DP4"
                    emit (dp + " " + sq + ".x, " + xr + ", " + xr)
                    emit ("RSQ " + inv + ".x, " + sq + ".xxxx")
                    emit ("MUL " + dst + wm + ", " + xr + ", " + inv + ".xxxx")
                setVal v dst t

            | Instr.If(cndV, thenBlk, elseBlk) ->
                let cr, _ = getVal cndV
                emit ("UIF " + cr + ".xxxx")
                emitBlock thenBlk
                if not elseBlk.Instrs.IsEmpty then
                    emit "ELSE"
                    emitBlock elseBlk
                emit "ENDIF"

            | Instr.Loop bd ->
                emit "BGNLOOP"
                emitBlock bd
                emit "ENDLOOP"

            | Instr.Break -> emit "BRK"
            | Instr.Continue -> emit "CONT"
            | Instr.Return -> emit "RET"
            | Instr.MatrixTimesVector(v, t, columnIds, weightsId) ->
                let columns = [| for c in columnIds -> fst (getVal c) |]
                let wr, _ = getVal weightsId
                let dst = allocTemp ()
                let row = allocTemp ()
                let dp = match columns.Length with 2 -> "DP2" | 3 -> "DP3" | _ -> "DP4"
                for r in 0 .. tyWidth t - 1 do
                    for c in 0 .. columns.Length - 1 do
                        emit ("MOV " + row + "." + (compChar c) + ", " + columns.[c] + "." + (splat r))
                    emit (dp + " " + dst + "." + (compChar r) + ", " + row + ", " + wr)
                setVal v dst t

        emitBlock k.Body
        emit "END"

        if dynamicSlots <> 0UL then decls.Add("DCL ADDR[0]")
        let sb = StringBuilder()
        sb.Append(stageHeader).Append('\n') |> ignore
        for idx = 0 to uniDeclIndex - 1 do
            sb.Append(decls.[idx]).Append('\n') |> ignore
        for slot in 1 .. uniBytes.Count - 1 do
            let last = uniBytes.[slot] / 16 - 1
            if last >= 0 then
                sb.Append("DCL CONST[" + string slot + "][" + (if last = 0 then "0" else "0.." + string last) + "]\n") |> ignore
        for idx = uniDeclIndex to decls.Count - 1 do
            sb.Append(decls.[idx]).Append('\n') |> ignore
        if nextTemp > 0 then
            if nextTemp = 1 then sb.Append("DCL TEMP[0]\n") |> ignore
            else sb.Append("DCL TEMP[0.." + string (nextTemp - 1) + "]\n") |> ignore
        for im in immList do sb.Append(im).Append('\n') |> ignore
        for line in body do sb.Append(line).Append('\n') |> ignore

        let toMap (d: Dictionary<'k, int>) =
            d |> Seq.map (fun kv -> kv.Key, kv.Value) |> Map.ofSeq

        let shader = {
            Text = sb.ToString()
            Stage = k.Stage
            PipeShaderType = pipeStage
            UniformMap = toMap uniMap
            TextureMap = toMap texMap
            BufferMap = toMap bufMap
            InputMap = toMap inputMap
            SharedBytes = k.SharedBytes
        }
        Ok (struct (shader, uniBytes.ToArray(), dynamicSlots))
    with ex ->
        Error ("tgsi emit failed: " + ex.Message)

/// Lower a validated Gpu.Ir.Kernel into Gallium TGSI text plus binding maps.
let emitTgsiWithInfo (k: Kernel) : Result<TgsiShader, string> =
    emitTgsiCore false k |> Gpu.RbtCompat.resultMap (fun (struct (shader, _, _)) -> shader)

/// As emitTgsiWithInfo, but vertex shaders need SetViewportCorrection before drawing.
/// Also returns the bytes to bind for each CONST slot (slots with zero are unused)
/// and the mask of slots with runtime-indexed loads.
let internal emitTgsiForDevice (k: Kernel) : Result<struct (TgsiShader * int[] * uint64), string> = emitTgsiCore true k

/// Emit Gallium TGSI text for a Gpu.Ir.Kernel.
let emitTgsi(k: Kernel) : Result<string, string> =
    emitTgsiWithInfo k |> Gpu.RbtCompat.resultMap (fun s -> s.Text)
