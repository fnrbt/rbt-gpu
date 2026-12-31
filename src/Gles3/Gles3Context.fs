module Rbt.Gpu.Gles3.Gles3Context

// Pure-F# OpenGL ES 3.0 / WebGL2 state machine sitting solely on IGpuDevice
// and Gpu.Glsl. Zero OS or Vulkan dependencies.
//
// Coordinate convention:
//   Render targets store row 0 = OpenGL bottom (NDC y=-1, gl_FragCoord.y=0, v=0),
//   so gl_Position, gl_FragCoord, dFdy, texImage2D, FBO sampling, glReadPixels,
//   glViewport and glScissor all match GLES 3.0 natively with zero shader flips.
//   Only FrontFace winding is inverted on pipeline creation, and
//   PresentRgbaTopDown() flips rows bottom-to-top for 2D canvas/window output.

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.Glsl
open Rbt.Gpu.Device
open Rbt.Gpu.Gles3.GlConstants

// --- Public reflection type -------------------------------------------------

type ActiveInfo = {
    Name: string
    Size: int
    GlType: uint32
}

// --- Internal GL object types -----------------------------------------------

type private BufferObj = {
    mutable Gpu: GpuBuffer option
    mutable Size: uint64
    mutable Data: byte[]
}

type private AttribState = {
    mutable Enabled: bool
    mutable Size: int
    mutable GlType: uint32
    mutable Normalized: bool
    mutable IsInteger: bool
    mutable Stride: int
    mutable Offset: uint64
    mutable BufferId: uint32
    mutable Divisor: uint32
}

type private VaoObj = {
    Attribs: AttribState[]
    mutable ElementBufferId: uint32
}

type private ShaderObj = {
    Stage: Stage
    mutable Source: string
    mutable Compiled: bool
    mutable InfoLog: string
}

type private UniformTarget = {
    IsFragment: bool
    ByteOffset: int
    ByteSize: int
    GlslTy: GlslType
    ArrayLen: int
}

type private UniformEntry = {
    Name: string
    GlslTy: GlslType
    IsSampler: bool
    SamplerBindings: int list
    Targets: UniformTarget list
}

type private UniformBlockState = {
    Name: string
    DefaultBinding: int
    mutable AssignedSlot: int // glUniformBlockBinding slot
    ByteSize: int
    Members: (string * GlslType * int * int) list
}

type private ProgramObj = {
    mutable VsId: uint32
    mutable FsId: uint32
    ExplicitAttribs: Dictionary<string, int>
    mutable Linked: bool
    mutable InfoLog: string
    mutable VsModule: GpuShaderModule option
    mutable FsModule: GpuShaderModule option
    mutable VsCompiled: CompiledShader option
    mutable FsCompiled: CompiledShader option
    mutable BindGroupLayout: GpuBindGroupLayout option
    mutable VsUboData: byte[]
    mutable FsUboData: byte[]
    mutable VsUboBuf: GpuBuffer option
    mutable FsUboBuf: GpuBuffer option
    mutable SamplerUnits: Dictionary<int, int> // texture binding -> GL texture unit index
    Uniforms: List<UniformEntry>
    UniformLocMap: Dictionary<string, int>
    AttribLocMap: Dictionary<string, int>
    UniformBlocks: List<UniformBlockState>
    PipeCache: Dictionary<string, GpuRenderPipeline>
}

type private TextureObj = {
    mutable Gpu: GpuTexture option
    mutable View: GpuTextureView option
    mutable Width: uint32
    mutable Height: uint32
    mutable ArrayLayers: uint32
    mutable Format: TextureFormat
    mutable MinFilter: FilterMode
    mutable MagFilter: FilterMode
    mutable WrapS: AddressMode
    mutable WrapT: AddressMode
    mutable WrapR: AddressMode
    mutable MipLevels: uint32
}

type private SamplerObj = {
    mutable Gpu: GpuSampler option
    mutable MinFilter: FilterMode
    mutable MagFilter: FilterMode
    mutable WrapS: AddressMode
    mutable WrapT: AddressMode
    mutable WrapR: AddressMode
    mutable Dirty: bool
}

type private RenderbufferObj = {
    mutable Gpu: GpuTexture option
    mutable View: GpuTextureView option
    mutable Width: uint32
    mutable Height: uint32
    mutable Samples: uint32
    mutable Format: TextureFormat
}

type private FboAttachment =
    | AttNone
    | AttTexture of texId: uint32
    | AttRenderbuffer of rbId: uint32

type private FramebufferObj = {
    ColorAttachments: FboAttachment[] // GL_COLOR_ATTACHMENT0..3 (MRT)
    mutable DrawBuffers: uint32[]
    mutable Depth: FboAttachment
    mutable Stencil: FboAttachment
}

type private UboSlotBinding = {
    mutable BufferId: uint32
    mutable Offset: uint64
    mutable Size: uint64
}

// --- Format & enum conversion helpers ---------------------------------------

let private isDepthTexFormat = function
    | Depth16Unorm | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> true
    | _ -> false

let rec private mapGlslTypeToGl (t: GlslType) : uint32 * int =
    match t with
    | GFloat -> GL_FLOAT, 1
    | GInt -> GL_INT, 1
    | GUint -> GL_UNSIGNED_INT, 1
    | GBool -> GL_BOOL, 1
    | GVec (F32, 2) -> GL_FLOAT_VEC2, 1
    | GVec (F32, 3) -> GL_FLOAT_VEC3, 1
    | GVec (F32, 4) -> GL_FLOAT_VEC4, 1
    | GVec (I32, 2) -> GL_INT_VEC2, 1
    | GVec (I32, 3) -> GL_INT_VEC3, 1
    | GVec (I32, 4) -> GL_INT_VEC4, 1
    | GVec (U32, 2) -> GL_UNSIGNED_INT_VEC2, 1
    | GVec (U32, 3) -> GL_UNSIGNED_INT_VEC3, 1
    | GVec (U32, 4) -> GL_UNSIGNED_INT_VEC4, 1
    | GVec (Bool, 2) -> GL_BOOL_VEC2, 1
    | GVec (Bool, 3) -> GL_BOOL_VEC3, 1
    | GVec (Bool, 4) -> GL_BOOL_VEC4, 1
    | GMat (2, 2) -> GL_FLOAT_MAT2, 1
    | GMat (3, 3) -> GL_FLOAT_MAT3, 1
    | GMat (4, 4) -> GL_FLOAT_MAT4, 1
    | GSampler2D -> GL_SAMPLER_2D, 1
    | GSamplerCube -> GL_SAMPLER_CUBE, 1
    | GSampler3D -> GL_SAMPLER_3D, 1
    | GSampler2DArray -> GL_SAMPLER_2D_ARRAY, 1
    | GArray (elem, n) ->
        let et, _ = mapGlslTypeToGl elem
        et, max 1 n
    | _ -> GL_FLOAT, 1

let private mapGlFormat (internalFmt: uint32) (format: uint32) (glType: uint32) : TextureFormat =
    match internalFmt with
    | f when f = GL_RGBA8 -> RGBA8Unorm
    | f when f = GL_SRGB8_ALPHA8 -> RGBA8UnormSrgb
    | f when f = GL_RGBA16F -> RGBA16Float
    | f when f = GL_RGBA32F -> RGBA32Float
    | f when f = GL_R8 -> R8Unorm
    | f when f = GL_RG8 -> RG8Unorm
    | f when f = GL_DEPTH_COMPONENT16 -> Depth16Unorm
    | f when f = GL_DEPTH_COMPONENT24 -> Depth24Plus
    | f when f = GL_DEPTH_COMPONENT32F -> Depth32Float
    | f when f = GL_DEPTH24_STENCIL8 -> Depth24PlusStencil8
    | _ ->
        match format, glType with
        | f, _ when f = GL_DEPTH_COMPONENT -> Depth32Float
        | f, _ when f = GL_DEPTH_STENCIL -> Depth24PlusStencil8
        | _, t when t = GL_FLOAT -> RGBA32Float
        | _, t when t = GL_HALF_FLOAT -> RGBA16Float
        | _ -> RGBA8Unorm

let private mapCompare = function
    | c when c = GL_NEVER -> CompareFunction.Never
    | c when c = GL_LESS -> CompareFunction.Less
    | c when c = GL_EQUAL -> CompareFunction.Equal
    | c when c = GL_LEQUAL -> CompareFunction.LessEqual
    | c when c = GL_GREATER -> CompareFunction.Greater
    | c when c = GL_NOTEQUAL -> CompareFunction.NotEqual
    | c when c = GL_GEQUAL -> CompareFunction.GreaterEqual
    | _ -> CompareFunction.Always

let private mapStencilOp = function
    | o when o = GL_KEEP -> StencilOperation.Keep
    | o when o = GL_ZERO -> StencilOperation.Zero
    | o when o = GL_REPLACE -> StencilOperation.Replace
    | o when o = GL_INCR -> StencilOperation.IncrementClamp
    | o when o = GL_DECR -> StencilOperation.DecrementClamp
    | o when o = GL_INVERT -> StencilOperation.Invert
    | o when o = GL_INCR_WRAP -> StencilOperation.IncrementWrap
    | o when o = GL_DECR_WRAP -> StencilOperation.DecrementWrap
    | _ -> StencilOperation.Keep

let private mapBlendFactor = function
    | f when f = GL_ZERO -> BlendFactor.Zero
    | f when f = GL_ONE -> BlendFactor.One
    | f when f = GL_SRC_COLOR -> BlendFactor.Src
    | f when f = GL_ONE_MINUS_SRC_COLOR -> BlendFactor.OneMinusSrc
    | f when f = GL_SRC_ALPHA -> BlendFactor.SrcAlpha
    | f when f = GL_ONE_MINUS_SRC_ALPHA -> BlendFactor.OneMinusSrcAlpha
    | f when f = GL_DST_ALPHA -> BlendFactor.DstAlpha
    | f when f = GL_ONE_MINUS_DST_ALPHA -> BlendFactor.OneMinusDstAlpha
    | f when f = GL_DST_COLOR -> BlendFactor.Dst
    | f when f = GL_ONE_MINUS_DST_COLOR -> BlendFactor.OneMinusDst
    | f when f = GL_CONSTANT_COLOR || f = GL_CONSTANT_ALPHA -> BlendFactor.Constant
    | f when f = GL_ONE_MINUS_CONSTANT_COLOR || f = GL_ONE_MINUS_CONSTANT_ALPHA -> BlendFactor.OneMinusConstant
    | _ -> BlendFactor.One

let private mapBlendOp = function
    | e when e = GL_FUNC_ADD -> BlendOperation.Add
    | e when e = GL_FUNC_SUBTRACT -> BlendOperation.Subtract
    | e when e = GL_FUNC_REVERSE_SUBTRACT -> BlendOperation.ReverseSubtract
    | e when e = GL_MIN -> BlendOperation.Min
    | e when e = GL_MAX -> BlendOperation.Max
    | _ -> BlendOperation.Add

let private mapFilter = function
    | f when f = GL_NEAREST || f = GL_NEAREST_MIPMAP_NEAREST || f = GL_NEAREST_MIPMAP_LINEAR -> FilterMode.Nearest
    | _ -> FilterMode.Linear

let private mapWrap = function
    | w when w = GL_REPEAT -> AddressMode.Repeat
    | w when w = GL_MIRRORED_REPEAT -> AddressMode.MirrorRepeat
    | _ -> AddressMode.ClampToEdge

let private mapTopology = function
    | m when m = GL_POINTS -> PrimitiveTopology.PointList
    | m when m = GL_LINES -> PrimitiveTopology.LineList
    | m when m = GL_LINE_STRIP || m = GL_LINE_LOOP -> PrimitiveTopology.LineStrip
    | m when m = GL_TRIANGLE_STRIP || m = GL_TRIANGLE_FAN -> PrimitiveTopology.TriangleStrip
    | _ -> PrimitiveTopology.TriangleList

let private mapVertexFormat (size: int) (glType: uint32) (normalized: bool) : VertexFormat * int =
    match glType, size with
    | t, 1 when t = GL_FLOAT -> VertexFormat.Float32, 4
    | t, 2 when t = GL_FLOAT -> VertexFormat.Float32x2, 8
    | t, 3 when t = GL_FLOAT -> VertexFormat.Float32x3, 12
    | t, 4 when t = GL_FLOAT -> VertexFormat.Float32x4, 16
    | t, 1 when t = GL_INT -> VertexFormat.Int32, 4
    | t, 2 when t = GL_INT -> VertexFormat.Int32x2, 8
    | t, 3 when t = GL_INT -> VertexFormat.Int32x3, 12
    | t, 4 when t = GL_INT -> VertexFormat.Int32x4, 16
    | t, 1 when t = GL_UNSIGNED_INT -> VertexFormat.Uint32, 4
    | t, 2 when t = GL_UNSIGNED_INT -> VertexFormat.Uint32x2, 8
    | t, 3 when t = GL_UNSIGNED_INT -> VertexFormat.Uint32x3, 12
    | t, 4 when t = GL_UNSIGNED_INT -> VertexFormat.Uint32x4, 16
    | t, 4 when t = GL_UNSIGNED_BYTE && normalized -> VertexFormat.Unorm8x4, 4
    | _ -> VertexFormat.Float32x4, size * 4

let private mapIrTyToVertexFormat (t: Gpu.Ir.Ty) : VertexFormat =
    match t with
    | Scalar F32 -> VertexFormat.Float32
    | Vec(F32, 2) -> VertexFormat.Float32x2
    | Vec(F32, 3) -> VertexFormat.Float32x3
    | Vec(F32, 4) -> VertexFormat.Float32x4
    | Scalar I32 -> VertexFormat.Int32
    | Vec(I32, 2) -> VertexFormat.Int32x2
    | Vec(I32, 3) -> VertexFormat.Int32x3
    | Vec(I32, 4) -> VertexFormat.Int32x4
    | Scalar U32 -> VertexFormat.Uint32
    | Vec(U32, 2) -> VertexFormat.Uint32x2
    | Vec(U32, 3) -> VertexFormat.Uint32x3
    | Vec(U32, 4) -> VertexFormat.Uint32x4
    | _ -> VertexFormat.Float32x4

let private convertPixelsToRgba8 (w: int) (h: int) (srcFmt: uint32) (srcType: uint32) (unpackAlign: int) (flipY: bool) (src: byte[]) : byte[] =
    let comps =
        match srcFmt with
        | f when f = GL_RGBA -> 4
        | f when f = GL_RGB -> 3
        | f when f = GL_RG || f = GL_LUMINANCE_ALPHA -> 2
        | _ -> 1
    let compBytes = if srcType = GL_FLOAT then 4 else 1
    let rawRow = w * comps * compBytes
    let align = max 1 unpackAlign
    let srcStride = ((rawRow + align - 1) / align) * align
    let dst = Array.zeroCreate<byte> (w * h * 4)
    let toByte (off: int) =
        if srcType = GL_FLOAT then
            let f = readF32LE src off
            byte (mathClampInt (int (f * 255.0f + 0.5f)) 0 255)
        else src.[off]
    for y in 0 .. h - 1 do
        let sy = if flipY then h - 1 - y else y
        let rowOff = sy * srcStride
        let dstOff = y * w * 4
        for x in 0 .. w - 1 do
            let p = rowOff + x * comps * compBytes
            let d = dstOff + x * 4
            if p + comps * compBytes <= src.Length then
                if srcFmt = GL_RGBA then
                    dst.[d] <- toByte p
                    dst.[d + 1] <- toByte (p + compBytes)
                    dst.[d + 2] <- toByte (p + compBytes * 2)
                    dst.[d + 3] <- toByte (p + compBytes * 3)
                elif srcFmt = GL_RGB then
                    dst.[d] <- toByte p
                    dst.[d + 1] <- toByte (p + compBytes)
                    dst.[d + 2] <- toByte (p + compBytes * 2)
                    dst.[d + 3] <- 255uy
                elif srcFmt = GL_LUMINANCE_ALPHA then
                    let l = toByte p
                    dst.[d] <- l; dst.[d + 1] <- l; dst.[d + 2] <- l; dst.[d + 3] <- toByte (p + compBytes)
                elif srcFmt = GL_LUMINANCE then
                    let l = toByte p
                    dst.[d] <- l; dst.[d + 1] <- l; dst.[d + 2] <- l; dst.[d + 3] <- 255uy
                elif srcFmt = GL_ALPHA then
                    dst.[d] <- 0uy; dst.[d + 1] <- 0uy; dst.[d + 2] <- 0uy; dst.[d + 3] <- toByte p
                elif srcFmt = GL_RG then
                    dst.[d] <- toByte p; dst.[d + 1] <- toByte (p + compBytes); dst.[d + 2] <- 0uy; dst.[d + 3] <- 255uy
                else
                    dst.[d] <- toByte p; dst.[d + 1] <- 0uy; dst.[d + 2] <- 0uy; dst.[d + 3] <- 255uy
    dst

// --- Gles3Context -----------------------------------------------------------

type Gles3Context(device: IGpuDevice, initialWidth: int, initialHeight: int) =
    let mutable backW = max 1 initialWidth
    let mutable backH = max 1 initialHeight
    let mutable backColor : GpuTexture = Unchecked.defaultof<_>
    let mutable backColorView : GpuTextureView = Unchecked.defaultof<_>
    let mutable backDepth : GpuTexture = Unchecked.defaultof<_>
    let mutable backDepthView : GpuTextureView = Unchecked.defaultof<_>

    let mutable fallbackTex : GpuTexture = Unchecked.defaultof<_>
    let mutable fallbackView : GpuTextureView = Unchecked.defaultof<_>
    let mutable fallbackSampler : GpuSampler = Unchecked.defaultof<_>
    let samplerCache = Dictionary<string, GpuSampler>()

    let initBackbuffer (w: int) (h: int) =
        backW <- max 1 w
        backH <- max 1 h
        backColor <- device.CreateTexture {
            Width = uint32 backW; Height = uint32 backH; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc ||| TextureUsage.CopyDst ||| TextureUsage.TextureBinding
            Label = "gles3_backbuffer_color"
        }
        backColorView <- device.CreateTextureView(backColor, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        backDepth <- device.CreateTexture {
            Width = uint32 backW; Height = uint32 backH; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.Depth24PlusStencil8
            Usage = TextureUsage.RenderAttachment
            Label = "gles3_backbuffer_depth"
        }
        backDepthView <- device.CreateTextureView(backDepth, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })

    do
        initBackbuffer backW backH
        fallbackTex <- device.CreateTexture {
            Width = 1u; Height = 1u; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label = "gles3_fallback_tex"
        }
        device.WriteTexture(fallbackTex, [| 0uy; 0uy; 0uy; 255uy |], 4u, 1u, 1u)
        fallbackView <- device.CreateTextureView(fallbackTex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        fallbackSampler <- device.CreateSampler {
            AddressModeU = AddressMode.ClampToEdge; AddressModeV = AddressMode.ClampToEdge; AddressModeW = AddressMode.ClampToEdge
            MagFilter = FilterMode.Nearest; MinFilter = FilterMode.Nearest; MipmapFilter = FilterMode.Nearest
            MaxAnisotropy = 1.0f; Compare = Option.None
        }

    // Constant (disabled) vertex attribute buffer: 16 slots x 16 bytes (default 0,0,0,1)
    let defaultAttribData =
        let arr = Array.zeroCreate<byte> 256
        for i in 0 .. 15 do
            writeF32LE arr (i * 16 + 12) 1.0f
        arr
    let mutable defaultAttribDirty = true
    let defaultAttribBuf =
        device.CreateBuffer { Size = 256UL; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "gl_default_attribs" }
    let mutable fanIndexBuf : GpuBuffer option = Option.None
    let mutable fanIndexCap = 0UL

    // Object tables (1-based IDs)
    let mutable nextId = 1u
    let allocId () = let i = nextId in nextId <- nextId + 1u; i

    let buffers = Dictionary<uint32, BufferObj>()
    let vaos = Dictionary<uint32, VaoObj>()
    let shaders = Dictionary<uint32, ShaderObj>()
    let programs = Dictionary<uint32, ProgramObj>()
    let textures = Dictionary<uint32, TextureObj>()
    let samplers = Dictionary<uint32, SamplerObj>()
    let renderbuffers = Dictionary<uint32, RenderbufferObj>()
    let framebuffers = Dictionary<uint32, FramebufferObj>()
    let pendingFences = List<GpuFence>()

    let makeVao () : VaoObj = {
        Attribs = Array.init 16 (fun _ -> {
            Enabled = false; Size = 4; GlType = GL_FLOAT; Normalized = false; IsInteger = false
            Stride = 0; Offset = 0UL; BufferId = 0u; Divisor = 0u
        })
        ElementBufferId = 0u
    }
    let defaultVao = makeVao ()

    // GL state
    let mutable lastError = GL_NO_ERROR
    let mutable currentProgram = 0u
    let mutable boundVao = 0u
    let mutable boundArrayBuffer = 0u
    let mutable boundUniformBuffer = 0u
    let mutable boundCopyReadBuffer = 0u
    let mutable boundCopyWriteBuffer = 0u
    let mutable boundPixelPackBuffer = 0u
    let mutable boundPixelUnpackBuffer = 0u
    let mutable boundDrawFbo = 0u
    let mutable boundReadFbo = 0u
    let mutable boundRenderbuffer = 0u
    let mutable activeTexUnit = 0
    let texUnits = Array.zeroCreate<uint32> 32
    let samplerUnits = Array.zeroCreate<uint32> 32
    let uboSlots = Array.init 32 (fun _ -> { BufferId = 0u; Offset = 0UL; Size = 0UL })

    let mutable unpackAlignment = 4
    let mutable packAlignment = 4
    let mutable unpackFlipY = false
    let mutable unpackPremul = false

    let mutable vpX = 0
    let mutable vpY = 0
    let mutable vpW = backW
    let mutable vpH = backH
    let mutable depthNear = 0.0f
    let mutable depthFar = 1.0f
    let mutable scX = 0
    let mutable scY = 0
    let mutable scW = backW
    let mutable scH = backH
    let mutable scissorEnabled = false

    let mutable depthTestEnabled = false
    let mutable depthWriteEnabled = true
    let mutable depthFunc = GL_LESS
    let mutable stencilTestEnabled = false
    let mutable stencilFunc = GL_ALWAYS
    let mutable stencilRef = 0
    let mutable stencilReadMask = 0xFFFFFFFFu
    let mutable stencilWriteMask = 0xFFFFFFFFu
    let mutable stencilFailOp = GL_KEEP
    let mutable stencilDepthFailOp = GL_KEEP
    let mutable stencilDepthPassOp = GL_KEEP
    let mutable polygonOffsetFillEnabled = false
    let mutable polygonOffsetFactor = 0.0f
    let mutable polygonOffsetUnits = 0.0f
    let mutable blendEnabled = false
    let mutable blendSrcRgb = GL_ONE
    let mutable blendDstRgb = GL_ZERO
    let mutable blendSrcAlpha = GL_ONE
    let mutable blendDstAlpha = GL_ZERO
    let mutable blendEqRgb = GL_FUNC_ADD
    let mutable blendEqAlpha = GL_FUNC_ADD
    let mutable blendConst = { R = 0.0f; G = 0.0f; B = 0.0f; A = 0.0f }
    let mutable cullEnabled = false
    let mutable cullFace = GL_BACK
    let mutable frontFace = GL_CCW
    let mutable colorMask = ColorWriteMask.All
    let mutable clearR = 0.0f
    let mutable clearG = 0.0f
    let mutable clearB = 0.0f
    let mutable clearA = 0.0f
    let mutable clearDepthVal = 1.0f
    let mutable clearStencilVal = 0u
    let mutable pendingClearColor = false
    let mutable pendingClearDepth = false
    let mutable pendingClearStencil = false
    let mutable disposed = false
#if !RBT
    let mutable presentRowScratch : byte[] = [||]
#endif

    let getVao () =
        if boundVao = 0u then defaultVao
        else
            match vaos.TryGetValue boundVao with
            | true, v -> v
            | _ -> defaultVao

    let filterKey = function FilterMode.Nearest -> "N" | FilterMode.Linear -> "L"
    let addrKey = function AddressMode.ClampToEdge -> "C" | AddressMode.Repeat -> "R" | AddressMode.MirrorRepeat -> "M"
    let vfmtKey = function
        | VertexFormat.Float32 -> "f1" | VertexFormat.Float32x2 -> "f2" | VertexFormat.Float32x3 -> "f3" | VertexFormat.Float32x4 -> "f4"
        | VertexFormat.Int32 -> "i1" | VertexFormat.Int32x2 -> "i2" | VertexFormat.Int32x3 -> "i3" | VertexFormat.Int32x4 -> "i4"
        | VertexFormat.Uint32 -> "u1" | VertexFormat.Uint32x2 -> "u2" | VertexFormat.Uint32x3 -> "u3" | VertexFormat.Uint32x4 -> "u4"
        | VertexFormat.Unorm8x4 -> "un4"
    let stepKey = function VertexStepMode.Vertex -> "V" | VertexStepMode.Instance -> "I"
    let texFmtKey = function
        | RGBA8Unorm -> "rgba8" | RGBA8UnormSrgb -> "rgba8s" | BGRA8Unorm -> "bgra8" | BGRA8UnormSrgb -> "bgra8s"
        | R8Unorm -> "r8" | RG8Unorm -> "rg8" | RGBA16Float -> "rgba16f" | RGBA32Float -> "rgba32f"
        | Depth16Unorm -> "d16" | Depth24Plus -> "d24" | Depth32Float -> "d32" | Depth24PlusStencil8 -> "d24s8"
    let topoKey = function
        | PointList -> "pt" | LineList -> "ll" | LineStrip -> "ls" | TriangleList -> "tl" | TriangleStrip -> "ts"
    let ffKey = function FrontFace.CCW -> "ccw" | FrontFace.CW -> "cw"
    let cullKey = function CullMode.None -> "n" | CullMode.Front -> "f" | CullMode.Back -> "b"

    let getOrCreateSampler (minF: FilterMode) (magF: FilterMode) (ws: AddressMode) (wt: AddressMode) (wr: AddressMode) : GpuSampler =
        let key = sprintf "%s|%s|%s|%s|%s" (filterKey minF) (filterKey magF) (addrKey ws) (addrKey wt) (addrKey wr)
        match samplerCache.TryGetValue key with
        | true, s -> s
        | _ ->
            let s = device.CreateSampler {
                AddressModeU = ws; AddressModeV = wt; AddressModeW = wr
                MagFilter = magF; MinFilter = minF; MipmapFilter = minF
                MaxAnisotropy = 1.0f; Compare = Option.None
            }
            samplerCache.[key] <- s
            s

    let resolveColorAttachment = function
        | AttTexture tid ->
            match textures.TryGetValue tid with
            | true, t when t.Gpu.IsSome && t.View.IsSome -> Some (t.Gpu.Value, t.View.Value, t.Format, t.Width, t.Height)
            | _ -> Option.None
        | AttRenderbuffer rid ->
            match renderbuffers.TryGetValue rid with
            | true, r when r.Gpu.IsSome && r.View.IsSome -> Some (r.Gpu.Value, r.View.Value, r.Format, r.Width, r.Height)
            | _ -> Option.None
        | AttNone -> Option.None

    let getAllColorAttachments (fboId: uint32) : (GpuTexture * GpuTextureView * TextureFormat * uint32 * uint32)[] =
        if fboId = 0u then
            [| (backColor, backColorView, RGBA8Unorm, uint32 backW, uint32 backH) |]
        else
            match framebuffers.TryGetValue fboId with
            | false, _ -> [||]
            | true, fb ->
                let res = List<GpuTexture * GpuTextureView * TextureFormat * uint32 * uint32>()
                for db in fb.DrawBuffers do
                    if db >= GL_COLOR_ATTACHMENT0 && db <= GL_COLOR_ATTACHMENT3 then
                        let idx = int (db - GL_COLOR_ATTACHMENT0)
                        match resolveColorAttachment fb.ColorAttachments.[idx] with
                        | Some att -> res.Add att
                        | Option.None -> ()
                if res.Count = 0 then
                    match resolveColorAttachment fb.ColorAttachments.[0] with
                    | Some att -> res.Add att
                    | Option.None -> ()
                res.ToArray()

    let getTargetAttachments (fboId: uint32) : (GpuTexture * GpuTextureView * TextureFormat * uint32 * uint32) option * (GpuTexture * GpuTextureView * TextureFormat * uint32 * uint32) option =
        if fboId = 0u then
            Some (backColor, backColorView, RGBA8Unorm, uint32 backW, uint32 backH),
            Some (backDepth, backDepthView, Depth24PlusStencil8, uint32 backW, uint32 backH)
        else
            match framebuffers.TryGetValue fboId with
            | false, _ -> Option.None, Option.None
            | true, fb ->
                let resolveDepth = function
                    | AttTexture tid ->
                        match textures.TryGetValue tid with
                        | true, t when t.Gpu.IsSome && t.View.IsSome -> Some (t.Gpu.Value, t.View.Value, t.Format, t.Width, t.Height)
                        | _ -> Option.None
                    | AttRenderbuffer rid ->
                        match renderbuffers.TryGetValue rid with
                        | true, r when r.Gpu.IsSome && r.View.IsSome -> Some (r.Gpu.Value, r.View.Value, r.Format, r.Width, r.Height)
                        | _ -> Option.None
                    | AttNone -> Option.None
                resolveColorAttachment fb.ColorAttachments.[0], resolveDepth fb.Depth

    let flushFences () =
        for f in pendingFences do
            device.WaitFence(f, UInt64.MaxValue) |> ignore
        pendingFences.Clear()

    let ensureClearExecuted () =
        if pendingClearColor || pendingClearDepth || pendingClearStencil then
            let colors = getAllColorAttachments boundDrawFbo
            let _, depthOpt = getTargetAttachments boundDrawFbo
            if colors.Length > 0 || depthOpt.IsSome then
                let enc = device.CreateCommandEncoder()
                let da =
                    depthOpt |> Option.map (fun (_, dv, _, _, _) ->
                        { View = dv
                          DepthLoadOp = if pendingClearDepth then LoadOp.Clear else LoadOp.Load
                          DepthStoreOp = StoreOp.Store
                          DepthClearValue = clearDepthVal
                          StencilLoadOp = if pendingClearStencil then LoadOp.Clear else LoadOp.Load
                          StencilStoreOp = StoreOp.Store
                          StencilClearValue = clearStencilVal })
                let pass = enc.BeginRenderPass {
                    Label = "gles3_clear"
                    ColorAttachments =
                        colors |> Array.map (fun (_, cView, _, _, _) ->
                            { View = cView
                              LoadOp = if pendingClearColor then LoadOp.Clear else LoadOp.Load
                              StoreOp = StoreOp.Store
                              ClearValue = { R = clearR; G = clearG; B = clearB; A = clearA } })
                    DepthStencilAttachment = da
                }
                pass.End()
                let f = device.Submit [| enc.Finish() |]
                pendingFences.Add f
            pendingClearColor <- false
            pendingClearDepth <- false
            pendingClearStencil <- false

    let resolveBufferTarget (target: uint32) : uint32 =
        match target with
        | t when t = GL_ARRAY_BUFFER -> boundArrayBuffer
        | t when t = GL_ELEMENT_ARRAY_BUFFER -> (getVao ()).ElementBufferId
        | t when t = GL_UNIFORM_BUFFER -> boundUniformBuffer
        | t when t = GL_COPY_READ_BUFFER -> boundCopyReadBuffer
        | t when t = GL_COPY_WRITE_BUFFER -> boundCopyWriteBuffer
        | t when t = GL_PIXEL_PACK_BUFFER -> boundPixelPackBuffer
        | t when t = GL_PIXEL_UNPACK_BUFFER -> boundPixelUnpackBuffer
        | _ -> 0u

    // --- Public API ---

    member _.Device = device
    member _.Width = backW
    member _.Height = backH

    /// The live default-framebuffer color texture, for sharing with other users of `Device`.
    /// RGBA8Unorm, Width x Height, row 0 at the bottom of the GL image; its usage includes
    /// CopySrc and TextureBinding.
    ///
    /// Borrowed: the context owns the texture and the caller must not destroy it. The handle
    /// is valid until a Resize that changes the size, or until Dispose; fetch it again after
    /// resizing. Call Finish first so deferred clears and draws are visible.
    member _.ColorBackbuffer : GpuTexture =
        if disposed then raise (ObjectDisposedException "Gles3Context")
        backColor

    member _.Resize(w: int, h: int) =
        let nw, nh = max 1 w, max 1 h
        if nw <> backW || nh <> backH then
            flushFences ()
            device.DestroyTextureView backColorView
            device.DestroyTexture backColor
            device.DestroyTextureView backDepthView
            device.DestroyTexture backDepth
            initBackbuffer nw nh
            vpX <- 0; vpY <- 0; vpW <- nw; vpH <- nh
            scX <- 0; scY <- 0; scW <- nw; scH <- nh

    member _.GetError() =
        let e = lastError
        lastError <- GL_NO_ERROR
        e

    member _.GetString(name: uint32) =
        match name with
        | n when n = GL_VENDOR -> "Rbt.Gpu"
        | n when n = GL_RENDERER -> device.DeviceName
        | n when n = GL_VERSION -> "OpenGL ES 3.0 (WebGL 2.0 Rbt.Gpu)"
        | n when n = GL_SHADING_LANGUAGE_VERSION -> "OpenGL ES GLSL ES 3.00"
        | _ -> ""

    member _.GetParameterInt(name: uint32) =
        match name with
        | n when n = GL_MAJOR_VERSION -> 3
        | n when n = GL_MINOR_VERSION -> 0
        | n when n = GL_MAX_TEXTURE_SIZE -> 8192
        | n when n = GL_MAX_VERTEX_ATTRIBS -> 16
        | n when n = GL_MAX_TEXTURE_IMAGE_UNITS -> 16
        | n when n = GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS -> 32
        | n when n = GL_MAX_UNIFORM_BLOCKS -> 12
        | n when n = GL_MAX_VERTEX_UNIFORM_BLOCKS -> 12
        | n when n = GL_MAX_FRAGMENT_UNIFORM_BLOCKS -> 12
        | n when n = GL_MAX_UNIFORM_BUFFER_BINDINGS -> 32
        | n when n = GL_MAX_COLOR_ATTACHMENTS -> 4
        | n when n = GL_MAX_DRAW_BUFFERS -> 4
        | n when n = GL_MAX_SAMPLES -> 4
        | n when n = GL_MAX_ARRAY_TEXTURE_LAYERS -> 256
        | n when n = GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS -> 4
        | n when n = GL_CURRENT_PROGRAM -> int currentProgram
        | n when n = GL_ARRAY_BUFFER_BINDING -> int boundArrayBuffer
        | n when n = GL_ELEMENT_ARRAY_BUFFER_BINDING -> int (getVao ()).ElementBufferId
        | n when n = GL_FRAMEBUFFER_BINDING -> int boundDrawFbo
        | _ -> 0

    // State
    member _.Viewport(x: int, y: int, w: int, h: int) = vpX <- x; vpY <- y; vpW <- max 0 w; vpH <- max 0 h
    member _.DepthRangef(zNear: float32, zFar: float32) =
        depthNear <- mathFClamp zNear 0.0f 1.0f
        depthFar <- mathFClamp zFar 0.0f 1.0f
    member _.PolygonOffset(factor: float32, units: float32) =
        polygonOffsetFactor <- factor
        polygonOffsetUnits <- units
    member _.StencilFunc(func: uint32, ref: int, mask: uint32) =
        stencilFunc <- func
        stencilRef <- ref
        stencilReadMask <- mask
    member _.StencilOp(sfail: uint32, dpfail: uint32, dppass: uint32) =
        stencilFailOp <- sfail
        stencilDepthFailOp <- dpfail
        stencilDepthPassOp <- dppass
    member _.StencilMask(mask: uint32) =
        stencilWriteMask <- mask
    member _.Scissor(x: int, y: int, w: int, h: int) = scX <- x; scY <- y; scW <- max 0 w; scH <- max 0 h
    member _.ClearColor(r: float32, g: float32, b: float32, a: float32) = clearR <- r; clearG <- g; clearB <- b; clearA <- a
    member _.ClearDepth(d: float32) = clearDepthVal <- mathFClamp d 0.0f 1.0f
    member _.ClearStencil(s: int) = clearStencilVal <- uint32 s
    member _.DepthFunc(f: uint32) = depthFunc <- f
    member _.DepthMask(flag: bool) = depthWriteEnabled <- flag
    member _.ColorMask(r: bool, g: bool, b: bool, a: bool) =
        let mutable m = ColorWriteMask.None
        if r then m <- m ||| ColorWriteMask.Red
        if g then m <- m ||| ColorWriteMask.Green
        if b then m <- m ||| ColorWriteMask.Blue
        if a then m <- m ||| ColorWriteMask.Alpha
        colorMask <- m
    member _.BlendFunc(src: uint32, dst: uint32) = blendSrcRgb <- src; blendDstRgb <- dst; blendSrcAlpha <- src; blendDstAlpha <- dst
    member _.BlendFuncSeparate(sr: uint32, dr: uint32, sa: uint32, da: uint32) = blendSrcRgb <- sr; blendDstRgb <- dr; blendSrcAlpha <- sa; blendDstAlpha <- da
    member _.BlendEquation(mode: uint32) = blendEqRgb <- mode; blendEqAlpha <- mode
    member _.BlendEquationSeparate(mr: uint32, ma: uint32) = blendEqRgb <- mr; blendEqAlpha <- ma
    member _.BlendColor(r: float32, g: float32, b: float32, a: float32) = blendConst <- { R = r; G = g; B = b; A = a }
    member _.CullFace(mode: uint32) = cullFace <- mode
    member _.FrontFace(mode: uint32) = frontFace <- mode
    member _.PixelStorei(pname: uint32, param: int) =
        if pname = GL_UNPACK_ALIGNMENT then unpackAlignment <- max 1 param
        elif pname = GL_PACK_ALIGNMENT then packAlignment <- max 1 param
        elif pname = GL_UNPACK_FLIP_Y_WEBGL then unpackFlipY <- param <> 0
        elif pname = GL_UNPACK_PREMULTIPLY_ALPHA_WEBGL then unpackPremul <- param <> 0

    member _.Enable(cap: uint32) =
        if cap = GL_DEPTH_TEST then depthTestEnabled <- true
        elif cap = GL_STENCIL_TEST then stencilTestEnabled <- true
        elif cap = GL_POLYGON_OFFSET_FILL then polygonOffsetFillEnabled <- true
        elif cap = GL_BLEND then blendEnabled <- true
        elif cap = GL_CULL_FACE then cullEnabled <- true
        elif cap = GL_SCISSOR_TEST then scissorEnabled <- true

    member _.Disable(cap: uint32) =
        if cap = GL_DEPTH_TEST then depthTestEnabled <- false
        elif cap = GL_STENCIL_TEST then stencilTestEnabled <- false
        elif cap = GL_POLYGON_OFFSET_FILL then polygonOffsetFillEnabled <- false
        elif cap = GL_BLEND then blendEnabled <- false
        elif cap = GL_CULL_FACE then cullEnabled <- false
        elif cap = GL_SCISSOR_TEST then scissorEnabled <- false

    member _.Clear(mask: uint32) =
        if (mask &&& GL_COLOR_BUFFER_BIT) <> 0u then pendingClearColor <- true
        if (mask &&& GL_DEPTH_BUFFER_BIT) <> 0u then pendingClearDepth <- true
        if (mask &&& GL_STENCIL_BUFFER_BIT) <> 0u then pendingClearStencil <- true

    member _.ClearBufferfv(buffer: uint32, drawbuffer: int, values: float32[]) =
        if drawbuffer <> 0 || values.Length = 0 then () else
        match buffer with
        | b when b = GL_COLOR ->
            let sr, sg, sb, sa = clearR, clearG, clearB, clearA
            clearR <- if values.Length > 0 then values.[0] else 0.0f
            clearG <- if values.Length > 1 then values.[1] else 0.0f
            clearB <- if values.Length > 2 then values.[2] else 0.0f
            clearA <- if values.Length > 3 then values.[3] else 1.0f
            pendingClearColor <- true
            ensureClearExecuted ()
            clearR <- sr; clearG <- sg; clearB <- sb; clearA <- sa
        | b when b = GL_DEPTH ->
            let sd = clearDepthVal
            clearDepthVal <- mathFClamp values.[0] 0.0f 1.0f
            pendingClearDepth <- true
            ensureClearExecuted ()
            clearDepthVal <- sd
        | _ -> lastError <- GL_INVALID_ENUM

    member _.ClearBufferiv(buffer: uint32, drawbuffer: int, values: int[]) =
        if drawbuffer <> 0 || values.Length = 0 then () else
        match buffer with
        | b when b = GL_COLOR ->
            let sr, sg, sb, sa = clearR, clearG, clearB, clearA
            clearR <- if values.Length > 0 then float32 values.[0] else 0.0f
            clearG <- if values.Length > 1 then float32 values.[1] else 0.0f
            clearB <- if values.Length > 2 then float32 values.[2] else 0.0f
            clearA <- if values.Length > 3 then float32 values.[3] else 1.0f
            pendingClearColor <- true
            ensureClearExecuted ()
            clearR <- sr; clearG <- sg; clearB <- sb; clearA <- sa
        | b when b = GL_STENCIL ->
            match getTargetAttachments boundDrawFbo with
            | Some (_, cView, _, _, _), Some (_, dv, _, _, _) ->
                let enc = device.CreateCommandEncoder()
                let pass = enc.BeginRenderPass {
                    Label = "gles3_clear_stencil_i"
                    ColorAttachments = [| { View = cView; LoadOp = LoadOp.Load; StoreOp = StoreOp.Store; ClearValue = { R = clearR; G = clearG; B = clearB; A = clearA } } |]
                    DepthStencilAttachment = Some { View = dv; DepthLoadOp = LoadOp.Load; DepthStoreOp = StoreOp.Store; DepthClearValue = clearDepthVal; StencilLoadOp = LoadOp.Clear; StencilStoreOp = StoreOp.Store; StencilClearValue = uint32 values.[0] }
                }
                pass.End()
                pendingFences.Add(device.Submit [| enc.Finish() |])
            | _ -> ()
        | _ -> lastError <- GL_INVALID_ENUM

    member _.ClearBufferuiv(buffer: uint32, drawbuffer: int, values: uint32[]) =
        if drawbuffer <> 0 || values.Length = 0 then () else
        match buffer with
        | b when b = GL_COLOR ->
            let sr, sg, sb, sa = clearR, clearG, clearB, clearA
            clearR <- if values.Length > 0 then float32 values.[0] else 0.0f
            clearG <- if values.Length > 1 then float32 values.[1] else 0.0f
            clearB <- if values.Length > 2 then float32 values.[2] else 0.0f
            clearA <- if values.Length > 3 then float32 values.[3] else 1.0f
            pendingClearColor <- true
            ensureClearExecuted ()
            clearR <- sr; clearG <- sg; clearB <- sb; clearA <- sa
        | b when b = GL_STENCIL ->
            match getTargetAttachments boundDrawFbo with
            | Some (_, cView, _, _, _), Some (_, dv, _, _, _) ->
                let enc = device.CreateCommandEncoder()
                let pass = enc.BeginRenderPass {
                    Label = "gles3_clear_stencil_u"
                    ColorAttachments = [| { View = cView; LoadOp = LoadOp.Load; StoreOp = StoreOp.Store; ClearValue = { R = clearR; G = clearG; B = clearB; A = clearA } } |]
                    DepthStencilAttachment = Some { View = dv; DepthLoadOp = LoadOp.Load; DepthStoreOp = StoreOp.Store; DepthClearValue = clearDepthVal; StencilLoadOp = LoadOp.Clear; StencilStoreOp = StoreOp.Store; StencilClearValue = values.[0] }
                }
                pass.End()
                pendingFences.Add(device.Submit [| enc.Finish() |])
            | _ -> ()
        | _ -> lastError <- GL_INVALID_ENUM

    member _.ClearBufferfi(buffer: uint32, drawbuffer: int, depth: float32, stencil: int) =
        if drawbuffer <> 0 then () else
        if buffer = GL_DEPTH_STENCIL then
            match getTargetAttachments boundDrawFbo with
            | Some (_, cView, _, _, _), Some (_, dv, _, _, _) ->
                let enc = device.CreateCommandEncoder()
                let pass = enc.BeginRenderPass {
                    Label = "gles3_clear_ds"
                    ColorAttachments = [| { View = cView; LoadOp = LoadOp.Load; StoreOp = StoreOp.Store; ClearValue = { R = clearR; G = clearG; B = clearB; A = clearA } } |]
                    DepthStencilAttachment = Some { View = dv; DepthLoadOp = LoadOp.Clear; DepthStoreOp = StoreOp.Store; DepthClearValue = mathFClamp depth 0.0f 1.0f; StencilLoadOp = LoadOp.Clear; StencilStoreOp = StoreOp.Store; StencilClearValue = uint32 stencil }
                }
                pass.End()
                pendingFences.Add(device.Submit [| enc.Finish() |])
            | _ -> ()
        else
            lastError <- GL_INVALID_ENUM

    // Buffers
    member _.CreateBuffer() =
        let id = allocId ()
        buffers.[id] <- { Gpu = Option.None; Size = 0UL; Data = [||] }
        id

    member _.DeleteBuffer(id: uint32) =
        match buffers.TryGetValue id with
        | true, b ->
            buffers.Remove id |> ignore
            b.Gpu |> Option.iter device.DestroyBuffer
        | _ -> ()

    member _.BindBuffer(target: uint32, id: uint32) =
        match target with
        | t when t = GL_ARRAY_BUFFER -> boundArrayBuffer <- id
        | t when t = GL_ELEMENT_ARRAY_BUFFER -> (getVao ()).ElementBufferId <- id
        | t when t = GL_UNIFORM_BUFFER -> boundUniformBuffer <- id
        | t when t = GL_COPY_READ_BUFFER -> boundCopyReadBuffer <- id
        | t when t = GL_COPY_WRITE_BUFFER -> boundCopyWriteBuffer <- id
        | t when t = GL_PIXEL_PACK_BUFFER -> boundPixelPackBuffer <- id
        | t when t = GL_PIXEL_UNPACK_BUFFER -> boundPixelUnpackBuffer <- id
        | _ -> lastError <- GL_INVALID_ENUM

    member _.BufferData(target: uint32, size: uint64, data: byte[] option, _usage: uint32) =
        let bid = resolveBufferTarget target
        match buffers.TryGetValue bid with
        | false, _ -> lastError <- GL_INVALID_OPERATION
        | true, b ->
            let allocSz = max 16UL (if target = GL_UNIFORM_BUFFER then ((size + 15UL) / 16UL) * 16UL else size)
            if b.Gpu.IsNone || b.Size < allocSz then
                b.Gpu |> Option.iter device.DestroyBuffer
                b.Gpu <- Some (device.CreateBuffer {
                    Size = allocSz
                    Usage = BufferUsage.Vertex ||| BufferUsage.Index ||| BufferUsage.Uniform ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
                    Label = sprintf "gl_buf_%d" bid
                })
                b.Size <- allocSz
            if b.Data.Length <> int allocSz then
                b.Data <- Array.zeroCreate<byte> (int allocSz)
            match data with
            | Some bytes when bytes.Length > 0 ->
                device.WriteBuffer(b.Gpu.Value, 0UL, bytes)
                let n = min bytes.Length b.Data.Length
                Array.blit bytes 0 b.Data 0 n
            | _ -> ()

    member _.BufferSubData(target: uint32, offset: uint64, data: byte[]) =
        let bid = resolveBufferTarget target
        match buffers.TryGetValue bid with
        | true, b when b.Gpu.IsSome && data.Length > 0 ->
            device.WriteBuffer(b.Gpu.Value, offset, data)
            let off = int offset
            if off >= 0 && off < b.Data.Length then
                let n = min data.Length (b.Data.Length - off)
                Array.blit data 0 b.Data off n
        | _ -> lastError <- GL_INVALID_OPERATION

    member _.BindBufferBase(target: uint32, index: uint32, bufId: uint32) =
        if target = GL_UNIFORM_BUFFER && int index < uboSlots.Length then
            boundUniformBuffer <- bufId
            let sz = match buffers.TryGetValue bufId with true, b -> b.Size | _ -> 0UL
            uboSlots.[int index] <- { BufferId = bufId; Offset = 0UL; Size = sz }

    member _.BindBufferRange(target: uint32, index: uint32, bufId: uint32, offset: uint64, size: uint64) =
        if target = GL_UNIFORM_BUFFER && int index < uboSlots.Length then
            boundUniformBuffer <- bufId
            uboSlots.[int index] <- { BufferId = bufId; Offset = offset; Size = size }

    // VAOs
    member _.CreateVertexArray() =
        let id = allocId ()
        vaos.[id] <- makeVao ()
        id
    member _.DeleteVertexArray(id: uint32) = vaos.Remove id |> ignore
    member _.BindVertexArray(id: uint32) = boundVao <- id
    member _.EnableVertexAttribArray(idx: uint32) =
        if int idx < 16 then (getVao ()).Attribs.[int idx].Enabled <- true
    member _.DisableVertexAttribArray(idx: uint32) =
        if int idx < 16 then (getVao ()).Attribs.[int idx].Enabled <- false
    member _.VertexAttribPointer(idx: uint32, size: int, glType: uint32, normalized: bool, stride: int, offset: uint64) =
        if int idx < 16 then
            let a = (getVao ()).Attribs.[int idx]
            a.Size <- size; a.GlType <- glType; a.Normalized <- normalized; a.IsInteger <- false
            a.Stride <- stride; a.Offset <- offset; a.BufferId <- boundArrayBuffer
    member _.VertexAttribIPointer(idx: uint32, size: int, glType: uint32, stride: int, offset: uint64) =
        if int idx < 16 then
            let a = (getVao ()).Attribs.[int idx]
            a.Size <- size; a.GlType <- glType; a.Normalized <- false; a.IsInteger <- true
            a.Stride <- stride; a.Offset <- offset; a.BufferId <- boundArrayBuffer
    member _.VertexAttribDivisor(idx: uint32, divisor: uint32) =
        if int idx < 16 then (getVao ()).Attribs.[int idx].Divisor <- divisor
    member this.VertexAttrib1f(idx: uint32, x: float32) = this.VertexAttrib4f(idx, x, 0.0f, 0.0f, 1.0f)
    member this.VertexAttrib2f(idx: uint32, x: float32, y: float32) = this.VertexAttrib4f(idx, x, y, 0.0f, 1.0f)
    member this.VertexAttrib3f(idx: uint32, x: float32, y: float32, z: float32) = this.VertexAttrib4f(idx, x, y, z, 1.0f)
    member _.VertexAttrib4f(idx: uint32, x: float32, y: float32, z: float32, w: float32) =
        if int idx < 16 then
            let off = int idx * 16
            writeF32LE defaultAttribData off x
            writeF32LE defaultAttribData (off + 4) y
            writeF32LE defaultAttribData (off + 8) z
            writeF32LE defaultAttribData (off + 12) w
            defaultAttribDirty <- true
    member _.VertexAttribI4i(idx: uint32, x: int, y: int, z: int, w: int) =
        if int idx < 16 then
            let off = int idx * 16
            writeI32LE defaultAttribData off x
            writeI32LE defaultAttribData (off + 4) y
            writeI32LE defaultAttribData (off + 8) z
            writeI32LE defaultAttribData (off + 12) w
            defaultAttribDirty <- true
    member _.VertexAttribI4ui(idx: uint32, x: uint32, y: uint32, z: uint32, w: uint32) =
        if int idx < 16 then
            let off = int idx * 16
            writeU32LE defaultAttribData off x
            writeU32LE defaultAttribData (off + 4) y
            writeU32LE defaultAttribData (off + 8) z
            writeU32LE defaultAttribData (off + 12) w
            defaultAttribDirty <- true

    // Textures & Samplers
    member _.ActiveTexture(unit: uint32) =
        let idx = int (unit - GL_TEXTURE0)
        if idx >= 0 && idx < texUnits.Length then activeTexUnit <- idx

    member _.CreateTexture() =
        let id = allocId ()
        textures.[id] <- {
            Gpu = Option.None; View = Option.None; Width = 0u; Height = 0u; ArrayLayers = 1u; Format = RGBA8Unorm
            MinFilter = FilterMode.Nearest; MagFilter = FilterMode.Nearest
            WrapS = AddressMode.Repeat; WrapT = AddressMode.Repeat; WrapR = AddressMode.Repeat
            MipLevels = 1u
        }
        id

    member _.DeleteTexture(id: uint32) =
        match textures.TryGetValue id with
        | true, t ->
            textures.Remove id |> ignore
            t.View |> Option.iter device.DestroyTextureView
            t.Gpu |> Option.iter device.DestroyTexture
        | _ -> ()

    member _.BindTexture(_target: uint32, id: uint32) =
        texUnits.[activeTexUnit] <- id

    member _.TexParameteri(_target: uint32, pname: uint32, param: uint32) =
        let tid = texUnits.[activeTexUnit]
        match textures.TryGetValue tid with
        | false, _ -> ()
        | true, t ->
            if pname = GL_TEXTURE_MIN_FILTER then t.MinFilter <- mapFilter param
            elif pname = GL_TEXTURE_MAG_FILTER then t.MagFilter <- mapFilter param
            elif pname = GL_TEXTURE_WRAP_S then t.WrapS <- mapWrap param
            elif pname = GL_TEXTURE_WRAP_T then t.WrapT <- mapWrap param
            elif pname = GL_TEXTURE_WRAP_R then t.WrapR <- mapWrap param

    member _.TexImage2D(_target: uint32, level: int, internalFmt: uint32, width: int, height: int, format: uint32, glType: uint32, pixels: byte[] option) =
        if level > 0 then () else
        let tid = texUnits.[activeTexUnit]
        match textures.TryGetValue tid with
        | false, _ -> lastError <- GL_INVALID_OPERATION
        | true, t ->
            let fmt = mapGlFormat internalFmt format glType
            let w, h = uint32 (max 1 width), uint32 (max 1 height)
            if t.Gpu.IsNone || t.Width <> w || t.Height <> h || t.Format <> fmt then
                t.View |> Option.iter device.DestroyTextureView
                t.Gpu |> Option.iter device.DestroyTexture
                let gpu = device.CreateTexture {
                    Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                    Dimension = TextureDimension.D2; Format = fmt
                    Usage = TextureUsage.TextureBinding ||| TextureUsage.RenderAttachment ||| TextureUsage.CopyDst ||| TextureUsage.CopySrc
                    Label = sprintf "gl_tex_%d" tid
                }
                t.Gpu <- Some gpu
                t.View <- Some (device.CreateTextureView(gpu, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u }))
                t.Width <- w; t.Height <- h; t.Format <- fmt
            match pixels with
            | Some raw when raw.Length > 0 && not (isDepthTexFormat fmt) ->
                let rgba = convertPixelsToRgba8 width height format glType unpackAlignment unpackFlipY raw
                device.WriteTexture(t.Gpu.Value, rgba, uint32 (width * 4), w, h)
            | _ -> ()

    member this.TexSubImage2D(target: uint32, level: int, xoff: int, yoff: int, w: int, h: int, format: uint32, glType: uint32, pixels: byte[]) =
        if level > 0 || pixels.Length = 0 then () else
        let tid = texUnits.[activeTexUnit]
        match textures.TryGetValue tid with
        | true, t when t.Gpu.IsSome && xoff = 0 && yoff = 0 && uint32 w = t.Width && uint32 h = t.Height ->
            let rgba = convertPixelsToRgba8 w h format glType unpackAlignment unpackFlipY pixels
            device.WriteTexture(t.Gpu.Value, rgba, uint32 (w * 4), t.Width, t.Height)
        | true, t when t.Gpu.IsSome ->
            // Stage sub-rect via CopyBufferToTexture
            let rgba = convertPixelsToRgba8 w h format glType unpackAlignment unpackFlipY pixels
            let staging = device.CreateBuffer { Size = uint64 rgba.Length; Usage = BufferUsage.CopySrc ||| BufferUsage.CopyDst; Label = "tex_sub" }
            device.WriteBuffer(staging, 0UL, rgba)
            let enc = device.CreateCommandEncoder()
            enc.CopyBufferToTexture(staging, 0UL, uint32 (w * 4), t.Gpu.Value, uint32 xoff, uint32 yoff, uint32 w, uint32 h)
            let f = device.Submit [| enc.Finish() |]
            device.WaitFence(f, UInt64.MaxValue) |> ignore
            device.DestroyBuffer staging
        | _ -> ()

    member _.TexStorage2D(_target: uint32, levels: int, internalFmt: uint32, width: int, height: int) =
        if levels <= 0 || width <= 0 || height <= 0 then
            lastError <- GL_INVALID_VALUE
        else
            let tid = texUnits.[activeTexUnit]
            match textures.TryGetValue tid with
            | false, _ -> lastError <- GL_INVALID_OPERATION
            | true, t ->
                let fmt = mapGlFormat internalFmt GL_RGBA GL_UNSIGNED_BYTE
                let w, h = uint32 width, uint32 height
                t.View |> Option.iter device.DestroyTextureView
                t.Gpu |> Option.iter device.DestroyTexture
                let gpu = device.CreateTexture {
                    Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                    Dimension = TextureDimension.D2; Format = fmt
                    Usage = TextureUsage.TextureBinding ||| TextureUsage.RenderAttachment ||| TextureUsage.CopyDst ||| TextureUsage.CopySrc
                    Label = sprintf "gl_tex_storage_%d" tid
                }
                t.Gpu <- Some gpu
                t.View <- Some (device.CreateTextureView(gpu, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u }))
                t.Width <- w; t.Height <- h; t.ArrayLayers <- 1u; t.Format <- fmt; t.MipLevels <- uint32 levels

    member _.TexStorage3D(target: uint32, levels: int, internalFmt: uint32, width: int, height: int, depth: int) =
        if levels <= 0 || width <= 0 || height <= 0 || depth <= 0 then
            lastError <- GL_INVALID_VALUE
        elif target <> GL_TEXTURE_2D_ARRAY && target <> GL_TEXTURE_3D then
            lastError <- GL_INVALID_ENUM
        else
            let tid = texUnits.[activeTexUnit]
            match textures.TryGetValue tid with
            | false, _ -> lastError <- GL_INVALID_OPERATION
            | true, t ->
                let fmt = mapGlFormat internalFmt GL_RGBA GL_UNSIGNED_BYTE
                let w, h, d = uint32 width, uint32 height, uint32 depth
                let dim = if target = GL_TEXTURE_3D then TextureDimension.D3 else TextureDimension.D2
                t.View |> Option.iter device.DestroyTextureView
                t.Gpu |> Option.iter device.DestroyTexture
                let gpu = device.CreateTexture {
                    Width = w; Height = h; DepthOrArrayLayers = d; MipLevelCount = uint32 (max 1 levels)
                    Dimension = dim; Format = fmt
                    Usage = TextureUsage.TextureBinding ||| TextureUsage.RenderAttachment ||| TextureUsage.CopyDst ||| TextureUsage.CopySrc
                    Label = sprintf "gl_tex3d_%d" tid
                }
                t.Gpu <- Some gpu
                t.View <- Some (device.CreateTextureView(gpu, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = uint32 (max 1 levels); BaseArrayLayer = 0u; ArrayLayerCount = d }))
                t.Width <- w; t.Height <- h; t.ArrayLayers <- d; t.Format <- fmt; t.MipLevels <- uint32 levels

    member _.TexSubImage3D(_target: uint32, level: int, xoff: int, yoff: int, zoff: int, w: int, h: int, d: int, format: uint32, glType: uint32, pixels: byte[]) =
        if level > 0 || pixels.Length = 0 || w <= 0 || h <= 0 || d <= 0 then () else
        let tid = texUnits.[activeTexUnit]
        match textures.TryGetValue tid with
        | true, t when t.Gpu.IsSome ->
            match box device with
            | :? ITextureLayerWriter as lw ->
                let sliceInBytes = pixels.Length / d
                for slice in 0 .. d - 1 do
                    let sliceRaw =
                        if d = 1 then pixels
                        else Array.sub pixels (slice * sliceInBytes) sliceInBytes
                    let rgba = convertPixelsToRgba8 w h format glType unpackAlignment unpackFlipY sliceRaw
                    lw.WriteTextureLayer(t.Gpu.Value, uint32 (zoff + slice), rgba, 0UL, uint32 (w * 4), uint32 xoff, uint32 yoff, uint32 w, uint32 h)
            | _ -> lastError <- GL_INVALID_OPERATION
        | _ -> lastError <- GL_INVALID_OPERATION

    member _.GenerateMipmap(_target: uint32) = ()

    member _.CreateSampler() =
        let id = allocId ()
        samplers.[id] <- {
            Gpu = Option.None; MinFilter = FilterMode.Nearest; MagFilter = FilterMode.Nearest
            WrapS = AddressMode.ClampToEdge; WrapT = AddressMode.ClampToEdge; WrapR = AddressMode.ClampToEdge
            Dirty = true
        }
        id
    member _.DeleteSampler(id: uint32) = samplers.Remove id |> ignore
    member _.BindSampler(unit: uint32, id: uint32) =
        if int unit < samplerUnits.Length then samplerUnits.[int unit] <- id
    member _.SamplerParameteri(id: uint32, pname: uint32, param: uint32) =
        match samplers.TryGetValue id with
        | false, _ -> ()
        | true, s ->
            if pname = GL_TEXTURE_MIN_FILTER then s.MinFilter <- mapFilter param
            elif pname = GL_TEXTURE_MAG_FILTER then s.MagFilter <- mapFilter param
            elif pname = GL_TEXTURE_WRAP_S then s.WrapS <- mapWrap param
            elif pname = GL_TEXTURE_WRAP_T then s.WrapT <- mapWrap param
            elif pname = GL_TEXTURE_WRAP_R then s.WrapR <- mapWrap param
            s.Dirty <- true

    // Framebuffers & Renderbuffers
    member _.CreateFramebuffer() =
        let id = allocId ()
        framebuffers.[id] <- {
            ColorAttachments = Array.create 4 AttNone
            DrawBuffers = [| GL_COLOR_ATTACHMENT0 |]
            Depth = AttNone
            Stencil = AttNone
        }
        id
    member _.DeleteFramebuffer(id: uint32) = framebuffers.Remove id |> ignore
    member _.BindFramebuffer(target: uint32, id: uint32) =
        if target = GL_FRAMEBUFFER || target = GL_DRAW_FRAMEBUFFER then
            if id <> boundDrawFbo then
                ensureClearExecuted ()
            boundDrawFbo <- id
        if target = GL_FRAMEBUFFER || target = GL_READ_FRAMEBUFFER then boundReadFbo <- id
    member _.DrawBuffers(bufs: uint32[]) =
        match framebuffers.TryGetValue boundDrawFbo with
        | true, fb when not (isNull bufs) && bufs.Length <= 4 ->
            fb.DrawBuffers <- Array.copy bufs
        | _ when boundDrawFbo = 0u -> ()
        | _ -> lastError <- GL_INVALID_VALUE
    member _.FramebufferTexture2D(_target: uint32, attachment: uint32, _texTarget: uint32, texId: uint32, _level: int) =
        match framebuffers.TryGetValue boundDrawFbo with
        | false, _ -> lastError <- GL_INVALID_OPERATION
        | true, fb ->
            let att = if texId = 0u then AttNone else AttTexture texId
            if attachment >= GL_COLOR_ATTACHMENT0 && attachment <= GL_COLOR_ATTACHMENT3 then
                fb.ColorAttachments.[int (attachment - GL_COLOR_ATTACHMENT0)] <- att
            elif attachment = GL_DEPTH_ATTACHMENT then fb.Depth <- att
            elif attachment = GL_DEPTH_STENCIL_ATTACHMENT then fb.Depth <- att; fb.Stencil <- att
    member _.CreateRenderbuffer() =
        let id = allocId ()
        renderbuffers.[id] <- { Gpu = Option.None; View = Option.None; Width = 0u; Height = 0u; Samples = 1u; Format = RGBA8Unorm }
        id
    member _.DeleteRenderbuffer(id: uint32) =
        match renderbuffers.TryGetValue id with
        | true, r ->
            renderbuffers.Remove id |> ignore
            r.View |> Option.iter device.DestroyTextureView
            r.Gpu |> Option.iter device.DestroyTexture
        | _ -> ()
    member _.BindRenderbuffer(_target: uint32, id: uint32) = boundRenderbuffer <- id
    member this.RenderbufferStorage(target: uint32, internalFmt: uint32, w: int, h: int) =
        this.RenderbufferStorageMultisample(target, 1, internalFmt, w, h)
    member _.RenderbufferStorageMultisample(_target: uint32, samples: int, internalFmt: uint32, w: int, h: int) =
        if samples < 0 || samples > 4 then
            lastError <- GL_INVALID_VALUE
        else
            match renderbuffers.TryGetValue boundRenderbuffer with
            | false, _ -> lastError <- GL_INVALID_OPERATION
            | true, r ->
                r.View |> Option.iter device.DestroyTextureView
                r.Gpu |> Option.iter device.DestroyTexture
                let fmt = mapGlFormat internalFmt GL_RGBA GL_UNSIGNED_BYTE
                let gpu = device.CreateTexture {
                    Width = uint32 (max 1 w); Height = uint32 (max 1 h); DepthOrArrayLayers = 1u; MipLevelCount = 1u
                    Dimension = TextureDimension.D2; Format = fmt
                    Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc ||| TextureUsage.CopyDst
                    Label = sprintf "gl_rb_%d" boundRenderbuffer
                }
                r.Gpu <- Some gpu
                r.View <- Some (device.CreateTextureView(gpu, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u }))
                r.Width <- uint32 (max 1 w); r.Height <- uint32 (max 1 h); r.Samples <- uint32 (max 1 samples); r.Format <- fmt
    member _.FramebufferRenderbuffer(_target: uint32, attachment: uint32, _rbTarget: uint32, rbId: uint32) =
        match framebuffers.TryGetValue boundDrawFbo with
        | false, _ -> ()
        | true, fb ->
            let att = if rbId = 0u then AttNone else AttRenderbuffer rbId
            if attachment >= GL_COLOR_ATTACHMENT0 && attachment <= GL_COLOR_ATTACHMENT3 then
                fb.ColorAttachments.[int (attachment - GL_COLOR_ATTACHMENT0)] <- att
            elif attachment = GL_DEPTH_ATTACHMENT then fb.Depth <- att
            elif attachment = GL_DEPTH_STENCIL_ATTACHMENT then fb.Depth <- att; fb.Stencil <- att
    member _.CheckFramebufferStatus(_target: uint32) = GL_FRAMEBUFFER_COMPLETE

    member _.BlitFramebuffer(srcX0: int, srcY0: int, srcX1: int, srcY1: int,
                             dstX0: int, dstY0: int, dstX1: int, dstY1: int,
                             mask: uint32, filter: uint32) =
        ensureClearExecuted ()
        flushFences ()
        if (mask &&& GL_COLOR_BUFFER_BIT) = 0u then () else
        match getTargetAttachments boundReadFbo, getTargetAttachments boundDrawFbo with
        | (Some (srcTex, _, _, srcRtW, srcRtH), _), (Some (dstTex, _, _, dstRtW, dstRtH), _) ->
            let sMinX, sMaxX = min srcX0 srcX1, max srcX0 srcX1
            let sMinY, sMaxY = min srcY0 srcY1, max srcY0 srcY1
            let dMinX, dMaxX = min dstX0 dstX1, max dstX0 dstX1
            let dMinY, dMaxY = min dstY0 dstY1, max dstY0 dstY1
            let sw, sh = sMaxX - sMinX, sMaxY - sMinY
            let dw, dh = dMaxX - dMinX, dMaxY - dMinY
            if sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 then () else
            let flipX = (srcX1 < srcX0) <> (dstX1 < dstX0)
            let flipY = (srcY1 < srcY0) <> (dstY1 < dstY0)
            let isFullExact =
                not flipX && not flipY && sw = dw && sh = dh
                && sMinX = 0 && sMinY = 0 && dMinX = 0 && dMinY = 0
                && uint32 sw = srcRtW && uint32 sh = srcRtH
                && uint32 dw = dstRtW && uint32 dh = dstRtH
            if isFullExact then
                let enc = device.CreateCommandEncoder()
                enc.CopyTextureToTexture(srcTex, dstTex, uint32 sw, uint32 sh)
                let f = device.Submit [| enc.Finish() |]
                device.WaitFence(f, UInt64.MaxValue) |> ignore
            else
                let cMinX = mathClampInt sMinX 0 (int srcRtW - 1)
                let cMinY = mathClampInt sMinY 0 (int srcRtH - 1)
                let cMaxX = mathClampInt sMaxX (cMinX + 1) (int srcRtW)
                let cMaxY = mathClampInt sMaxY (cMinY + 1) (int srcRtH)
                let cw, ch = cMaxX - cMinX, cMaxY - cMinY
                let srcBytes = Array.zeroCreate<byte> (cw * ch * 4)
                let rb = device.CreateBuffer { Size = uint64 srcBytes.Length; Usage = BufferUsage.CopyDst; Label = "gl_blit_src" }
                let enc1 = device.CreateCommandEncoder()
                enc1.CopyTextureToBuffer(srcTex, uint32 cMinX, uint32 cMinY, uint32 cw, uint32 ch, rb, 0UL, uint32 (cw * 4))
                let f1 = device.Submit [| enc1.Finish() |]
                device.WaitFence(f1, UInt64.MaxValue) |> ignore
                device.ReadBuffer(rb, 0UL, srcBytes)
                device.DestroyBuffer rb

                let dstBytes = Array.zeroCreate<byte> (dw * dh * 4)
                let linear = filter = GL_LINEAR
                let sampleChan (sx: float32) (sy: float32) (c: int) =
                    if linear then
                        let x0 = mathClampInt (int (mathFFloor sx)) 0 (cw - 1)
                        let y0 = mathClampInt (int (mathFFloor sy)) 0 (ch - 1)
                        let x1 = min (cw - 1) (x0 + 1)
                        let y1 = min (ch - 1) (y0 + 1)
                        let fx = mathFClamp (sx - float32 x0) 0.0f 1.0f
                        let fy = mathFClamp (sy - float32 y0) 0.0f 1.0f
                        let p00 = float32 srcBytes.[(y0 * cw + x0) * 4 + c]
                        let p10 = float32 srcBytes.[(y0 * cw + x1) * 4 + c]
                        let p01 = float32 srcBytes.[(y1 * cw + x0) * 4 + c]
                        let p11 = float32 srcBytes.[(y1 * cw + x1) * 4 + c]
                        let top = p00 + (p10 - p00) * fx
                        let bot = p01 + (p11 - p01) * fx
                        byte (mathClampInt (int (top + (bot - top) * fy + 0.5f)) 0 255)
                    else
                        let ix = mathClampInt (int (floor (sx + 0.5f))) 0 (cw - 1)
                        let iy = mathClampInt (int (floor (sy + 0.5f))) 0 (ch - 1)
                        srcBytes.[(iy * cw + ix) * 4 + c]

                for dy in 0 .. dh - 1 do
                    let v = (float32 dy + 0.5f) / float32 dh
                    let sv = if flipY then 1.0f - v else v
                    let sy = sv * float32 ch - 0.5f
                    for dx in 0 .. dw - 1 do
                        let u = (float32 dx + 0.5f) / float32 dw
                        let su = if flipX then 1.0f - u else u
                        let sx = su * float32 cw - 0.5f
                        let o = (dy * dw + dx) * 4
                        dstBytes.[o] <- sampleChan sx sy 0
                        dstBytes.[o + 1] <- sampleChan sx sy 1
                        dstBytes.[o + 2] <- sampleChan sx sy 2
                        dstBytes.[o + 3] <- sampleChan sx sy 3

                let dxClamped = mathClampInt dMinX 0 (int dstRtW - 1)
                let dyClamped = mathClampInt dMinY 0 (int dstRtH - 1)
                let copyW = min dw (int dstRtW - dxClamped)
                let copyH = min dh (int dstRtH - dyClamped)
                if copyW > 0 && copyH > 0 then
                    let staging = device.CreateBuffer { Size = uint64 dstBytes.Length; Usage = BufferUsage.CopySrc ||| BufferUsage.CopyDst; Label = "gl_blit_dst" }
                    device.WriteBuffer(staging, 0UL, dstBytes)
                    let enc2 = device.CreateCommandEncoder()
                    enc2.CopyBufferToTexture(staging, 0UL, uint32 (dw * 4), dstTex, uint32 dxClamped, uint32 dyClamped, uint32 copyW, uint32 copyH)
                    let f2 = device.Submit [| enc2.Finish() |]
                    device.WaitFence(f2, UInt64.MaxValue) |> ignore
                    device.DestroyBuffer staging
        | _ -> lastError <- GL_INVALID_FRAMEBUFFER_OPERATION

    // Shaders & Programs
    member _.CreateShader(shaderType: uint32) =
        let st = if shaderType = GL_VERTEX_SHADER then Stage.Vertex else Stage.Fragment
        let id = allocId ()
        shaders.[id] <- { Stage = st; Source = ""; Compiled = false; InfoLog = "" }
        id
    member _.DeleteShader(id: uint32) = shaders.Remove id |> ignore
    member _.ShaderSource(id: uint32, src: string) =
        match shaders.TryGetValue id with
        | true, s -> s.Source <- src
        | _ -> ()
    member _.CompileShader(id: uint32) =
        match shaders.TryGetValue id with
        | false, _ -> ()
        | true, s ->
            match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions s.Stage) s.Source with
            | Ok _ -> s.Compiled <- true; s.InfoLog <- ""
            | Error e -> s.Compiled <- false; s.InfoLog <- e
    member _.GetShaderCompileStatus(id: uint32) =
        match shaders.TryGetValue id with true, s -> s.Compiled | _ -> false
    member _.GetShaderInfoLog(id: uint32) =
        match shaders.TryGetValue id with true, s -> s.InfoLog | _ -> ""

    member _.CreateProgram() =
        let id = allocId ()
        programs.[id] <- {
            VsId = 0u; FsId = 0u; ExplicitAttribs = Dictionary(); Linked = false; InfoLog = ""
            VsModule = Option.None; FsModule = Option.None; VsCompiled = Option.None; FsCompiled = Option.None
            BindGroupLayout = Option.None; VsUboData = [||]; FsUboData = [||]
            VsUboBuf = Option.None; FsUboBuf = Option.None
            SamplerUnits = Dictionary(); Uniforms = List(); UniformLocMap = Dictionary()
            AttribLocMap = Dictionary(); UniformBlocks = List(); PipeCache = Dictionary()
        }
        id
    member _.DeleteProgram(id: uint32) =
        match programs.TryGetValue id with
        | true, p ->
            programs.Remove id |> ignore
            for kv in p.PipeCache do device.DestroyRenderPipeline kv.Value
            p.VsModule |> Option.iter device.DestroyShaderModule
            p.FsModule |> Option.iter device.DestroyShaderModule
            p.BindGroupLayout |> Option.iter device.DestroyBindGroupLayout
            p.VsUboBuf |> Option.iter device.DestroyBuffer
            p.FsUboBuf |> Option.iter device.DestroyBuffer
        | _ -> ()
    member _.AttachShader(progId: uint32, shaderId: uint32) =
        match programs.TryGetValue progId, shaders.TryGetValue shaderId with
        | (true, p), (true, s) ->
            match s.Stage with Stage.Vertex -> p.VsId <- shaderId | _ -> p.FsId <- shaderId
        | _ -> ()
    member _.BindAttribLocation(progId: uint32, index: uint32, name: string) =
        match programs.TryGetValue progId with
        | true, p -> p.ExplicitAttribs.[name] <- int index
        | _ -> ()

    member _.LinkProgram(progId: uint32) =
        match programs.TryGetValue progId with
        | false, _ -> ()
        | true, p ->
            match shaders.TryGetValue p.VsId, shaders.TryGetValue p.FsId with
            | (true, vs), (true, fs) ->
                // First pass to discover varying names and match locations
                let explicitAttribs = p.ExplicitAttribs |> Seq.map (fun kv -> kv.Key, kv.Value) |> Map.ofSeq
                let vsPre = Gpu.Glsl.compile { Gpu.Glsl.defaultOptions Stage.Vertex with ExplicitAttribLocations = explicitAttribs } vs.Source
                match vsPre with
                | Error e -> p.Linked <- false; p.InfoLog <- "VS: " + e
                | Ok vs0 ->
                let varyingMap = vs0.Outputs |> List.map (fun o -> o.Name, o.Location) |> Map.ofList
                let vsOpts = {
                    Stage = Stage.Vertex
                    ExplicitAttribLocations = explicitAttribs
                    VaryingLocations = varyingMap
                    DefaultUboBinding = 0
                    FirstTextureBinding = 2
                    FirstNamedUboBinding = 16
                }
                match Gpu.Glsl.compile vsOpts vs.Source with
                | Error e -> p.Linked <- false; p.InfoLog <- "VS: " + e
                | Ok vsComp ->
                let fsOpts = {
                    Stage = Stage.Fragment
                    ExplicitAttribLocations = Map.empty
                    VaryingLocations = varyingMap
                    DefaultUboBinding = 1
                    FirstTextureBinding = 2 + vsComp.Samplers.Length
                    FirstNamedUboBinding = 16 + vsComp.UniformBlocks.Length
                }
                match Gpu.Glsl.compile fsOpts fs.Source with
                | Error e -> p.Linked <- false; p.InfoLog <- "FS: " + e
                | Ok fsComp ->
                let remapGlDepthToVulkan (k: Kernel) : Kernel =
                    // OpenGL NDC z is [-w, w]; Vulkan NDC z is [0, w].
                    // Rewrite StoreBuiltin(Position, p) -> p' with z' = (p.z + p.w) * 0.5.
                    let mutable nextId = k.NextId
                    let fresh () = let id = nextId in nextId <- nextId + 1; id
                    let rec rwBlock (blk: Block) : Block =
                        let out = List<Instr>()
                        for ins in blk.Instrs do
                            match ins with
                            | Instr.StoreBuiltin(Builtin.Position, p) ->
                                let x = fresh () in out.Add(Instr.Extract(x, Scalar F32, p, 0))
                                let y = fresh () in out.Add(Instr.Extract(y, Scalar F32, p, 1))
                                let z = fresh () in out.Add(Instr.Extract(z, Scalar F32, p, 2))
                                let w = fresh () in out.Add(Instr.Extract(w, Scalar F32, p, 3))
                                let zw = fresh () in out.Add(Instr.Bin(zw, Scalar F32, BinOp.Add, z, w))
                                let half = fresh () in out.Add(Instr.Const(half, Scalar F32, CF32 0.5f))
                                let zn = fresh () in out.Add(Instr.Bin(zn, Scalar F32, BinOp.Mul, zw, half))
                                let p2 = fresh () in out.Add(Instr.Compose(p2, Vec(F32, 4), [ x; y; zn; w ]))
                                out.Add(Instr.StoreBuiltin(Builtin.Position, p2))
                            | Instr.If(c, t, e) -> out.Add(Instr.If(c, rwBlock t, rwBlock e))
                            | Instr.Loop body -> out.Add(Instr.Loop(rwBlock body))
                            | other -> out.Add other
                        { Instrs = List.ofSeq out }
                    { k with Body = rwBlock k.Body; NextId = nextId }

                match device.CreateShaderModule { Source = IrKernel (remapGlDepthToVulkan vsComp.Kernel); Label = "vs" },
                      device.CreateShaderModule { Source = IrKernel fsComp.Kernel; Label = "fs" } with
                | Error e, _ | _, Error e -> p.Linked <- false; p.InfoLog <- e
                | Ok vsMod, Ok fsMod ->
                    p.VsModule <- Some vsMod
                    p.FsModule <- Some fsMod
                    p.VsCompiled <- Some vsComp
                    p.FsCompiled <- Some fsComp
                    p.Uniforms.Clear(); p.UniformLocMap.Clear(); p.AttribLocMap.Clear(); p.UniformBlocks.Clear(); p.SamplerUnits.Clear()
                    for a in vsComp.Inputs do p.AttribLocMap.[a.Name] <- a.Location

                    // Build bind group layout entries
                    let bglEntries = List<BindGroupLayoutEntry>()
                    if vsComp.DefaultUboBytes > 0 then
                        p.VsUboData <- Array.zeroCreate<byte> vsComp.DefaultUboBytes
                        p.VsUboBuf <- Some (device.CreateBuffer { Size = uint64 vsComp.DefaultUboBytes; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "vs_ubo" })
                        bglEntries.Add { Binding = 0u; Visibility = ShaderStage.Vertex; Type = BindingType.UniformBuffer }
                    if fsComp.DefaultUboBytes > 0 then
                        p.FsUboData <- Array.zeroCreate<byte> fsComp.DefaultUboBytes
                        p.FsUboBuf <- Some (device.CreateBuffer { Size = uint64 fsComp.DefaultUboBytes; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "fs_ubo" })
                        bglEntries.Add { Binding = 1u; Visibility = ShaderStage.Fragment; Type = BindingType.UniformBuffer }
                    for (_, tb) in vsComp.Samplers do
                        p.SamplerUnits.[tb] <- 0
                        bglEntries.Add { Binding = uint32 tb; Visibility = ShaderStage.Vertex; Type = BindingType.CombinedImageSampler }
                    for (_, tb) in fsComp.Samplers do
                        p.SamplerUnits.[tb] <- 0
                        bglEntries.Add { Binding = uint32 tb; Visibility = ShaderStage.Fragment; Type = BindingType.CombinedImageSampler }
                    for ub in vsComp.UniformBlocks do
                        p.UniformBlocks.Add { Name = ub.Name; DefaultBinding = ub.Binding; AssignedSlot = p.UniformBlocks.Count; ByteSize = ub.ByteSize; Members = ub.Members }
                        bglEntries.Add { Binding = uint32 ub.Binding; Visibility = ShaderStage.Vertex; Type = BindingType.UniformBuffer }
                    for ub in fsComp.UniformBlocks do
                        p.UniformBlocks.Add { Name = ub.Name; DefaultBinding = ub.Binding; AssignedSlot = p.UniformBlocks.Count; ByteSize = ub.ByteSize; Members = ub.Members }
                        bglEntries.Add { Binding = uint32 ub.Binding; Visibility = ShaderStage.Fragment; Type = BindingType.UniformBuffer }

                    p.BindGroupLayout <- Some (device.CreateBindGroupLayout { Entries = bglEntries.ToArray(); Label = sprintf "gl_prog_%d" progId })

                    // Merge uniforms by name
                    let mergeUni (isFrag: bool) (u: ActiveUniform) =
                        if u.BlockIndex >= 0 then () else
                        match p.UniformLocMap.TryGetValue u.Name with
                        | true, idx ->
                            let prev = p.Uniforms.[idx]
                            p.Uniforms.[idx] <- {
                                prev with
                                    SamplerBindings = if u.TextureBinding >= 0 then u.TextureBinding :: prev.SamplerBindings else prev.SamplerBindings
                                    Targets = if u.TextureBinding < 0 then { IsFragment = isFrag; ByteOffset = u.ByteOffset; ByteSize = u.ByteSize; GlslTy = u.GlslTy; ArrayLen = u.ArrayLength } :: prev.Targets else prev.Targets
                            }
                        | _ ->
                            let idx = p.Uniforms.Count
                            p.UniformLocMap.[u.Name] <- idx
                            p.Uniforms.Add {
                                Name = u.Name
                                GlslTy = u.GlslTy
                                IsSampler = u.TextureBinding >= 0
                                SamplerBindings = if u.TextureBinding >= 0 then [ u.TextureBinding ] else []
                                Targets = if u.TextureBinding < 0 then [ { IsFragment = isFrag; ByteOffset = u.ByteOffset; ByteSize = u.ByteSize; GlslTy = u.GlslTy; ArrayLen = u.ArrayLength } ] else []
                            }
                    for u in vsComp.Uniforms do mergeUni false u
                    for u in fsComp.Uniforms do mergeUni true u

                    p.Linked <- true
                    p.InfoLog <- ""
            | _ -> p.Linked <- false; p.InfoLog <- "missing vertex or fragment shader"

    member _.GetProgramLinkStatus(id: uint32) = match programs.TryGetValue id with true, p -> p.Linked | _ -> false
    member _.GetProgramInfoLog(id: uint32) = match programs.TryGetValue id with true, p -> p.InfoLog | _ -> ""
    member _.GetProgramiv(id: uint32, pname: uint32) =
        match programs.TryGetValue id with
        | false, _ -> lastError <- GL_INVALID_VALUE; 0
        | true, p ->
            match pname with
            | n when n = GL_LINK_STATUS -> if p.Linked then 1 else 0
            | n when n = GL_VALIDATE_STATUS -> if p.Linked then 1 else 0
            | n when n = GL_DELETE_STATUS -> 0
            | n when n = GL_ATTACHED_SHADERS ->
                (if p.VsId <> 0u then 1 else 0) + (if p.FsId <> 0u then 1 else 0)
            | n when n = GL_ACTIVE_UNIFORMS -> p.Uniforms.Count
            | n when n = GL_ACTIVE_ATTRIBUTES ->
                match p.VsCompiled with Some vc -> vc.Inputs.Length | Option.None -> 0
            | _ -> lastError <- GL_INVALID_ENUM; 0

    member _.GetActiveUniform(progId: uint32, index: int) : ActiveInfo option =
        match programs.TryGetValue progId with
        | true, p when index >= 0 && index < p.Uniforms.Count ->
            let u = p.Uniforms.[index]
            let glTy, arrSz = mapGlslTypeToGl u.GlslTy
            let size =
                match u.Targets with
                | t :: _ when t.ArrayLen > 1 -> t.ArrayLen
                | _ -> arrSz
            Some { Name = u.Name; Size = size; GlType = glTy }
        | _ ->
            lastError <- GL_INVALID_VALUE
            Option.None

    member _.GetActiveAttrib(progId: uint32, index: int) : ActiveInfo option =
        match programs.TryGetValue progId with
        | true, p ->
            match p.VsCompiled with
            | Some vc when index >= 0 && index < vc.Inputs.Length ->
                let a = vc.Inputs.[index]
                let glTy, sz = mapGlslTypeToGl a.GlslTy
                Some { Name = a.Name; Size = sz; GlType = glTy }
            | _ ->
                lastError <- GL_INVALID_VALUE
                Option.None
        | _ ->
            lastError <- GL_INVALID_VALUE
            Option.None
    member _.UseProgram(id: uint32) = currentProgram <- id
    member _.GetAttribLocation(progId: uint32, name: string) =
        match programs.TryGetValue progId with
        | true, p -> match p.AttribLocMap.TryGetValue name with true, l -> l | _ -> -1
        | _ -> -1
    member _.GetUniformLocation(progId: uint32, name: string) =
        match programs.TryGetValue progId with
        | true, p -> match p.UniformLocMap.TryGetValue name with true, l -> l | _ -> -1
        | _ -> -1
    member _.GetUniformBlockIndex(progId: uint32, name: string) =
        match programs.TryGetValue progId with
        | true, p ->
            let mutable found = GL_INVALID_INDEX
            for i = 0 to p.UniformBlocks.Count - 1 do
                if found = GL_INVALID_INDEX && p.UniformBlocks.[i].Name = name then
                    found <- uint32 i
            found
        | _ -> GL_INVALID_INDEX
    member _.UniformBlockBinding(progId: uint32, blockIdx: uint32, slot: uint32) =
        match programs.TryGetValue progId with
        | true, p ->
            for i in 0 .. p.UniformBlocks.Count - 1 do
                if uint32 i = blockIdx || (int blockIdx < p.UniformBlocks.Count && p.UniformBlocks.[i].Name = p.UniformBlocks.[int blockIdx].Name) then
                    p.UniformBlocks.[i].AssignedSlot <- int slot
        | _ -> ()

    // Uniform setters
    member private _.WriteUniformBytes(loc: int, data: byte[]) =
        match programs.TryGetValue currentProgram with
        | true, p when loc >= 0 && loc < p.Uniforms.Count ->
            let u = p.Uniforms.[loc]
            for t in u.Targets do
                let dst = if t.IsFragment then p.FsUboData else p.VsUboData
                let n = min data.Length (min t.ByteSize (dst.Length - t.ByteOffset))
                if n > 0 && t.ByteOffset >= 0 then
                    Array.blit data 0 dst t.ByteOffset n
        | _ -> ()

    member this.Uniform1f(loc: int, x: float32) = this.WriteUniformBytes(loc, getBytesF32 x)
    member this.Uniform2f(loc: int, x: float32, y: float32) =
        let bs = Array.zeroCreate<byte> 8
        writeF32LE bs 0 x; writeF32LE bs 4 y
        this.WriteUniformBytes(loc, bs)
    member this.Uniform3f(loc: int, x: float32, y: float32, z: float32) =
        let bs = Array.zeroCreate<byte> 12
        writeF32LE bs 0 x; writeF32LE bs 4 y; writeF32LE bs 8 z
        this.WriteUniformBytes(loc, bs)
    member this.Uniform4f(loc: int, x: float32, y: float32, z: float32, w: float32) =
        let bs = Array.zeroCreate<byte> 16
        writeF32LE bs 0 x; writeF32LE bs 4 y; writeF32LE bs 8 z; writeF32LE bs 12 w
        this.WriteUniformBytes(loc, bs)
    member this.Uniform1fv(loc: int, values: float32[]) =
        let bs = Array.zeroCreate<byte> (values.Length * 4)
        copySinglesToBytes values bs 0
        this.WriteUniformBytes(loc, bs)
    member this.Uniform2fv(loc: int, values: float32[]) = this.Uniform1fv(loc, values)
    member this.Uniform3fv(loc: int, values: float32[]) = this.Uniform1fv(loc, values)
    member this.Uniform4fv(loc: int, values: float32[]) = this.Uniform1fv(loc, values)
    member this.Uniform1i(loc: int, x: int) =
        match programs.TryGetValue currentProgram with
        | true, p when loc >= 0 && loc < p.Uniforms.Count ->
            let u = p.Uniforms.[loc]
            if u.IsSampler then
                for b in u.SamplerBindings do p.SamplerUnits.[b] <- x
            else
                this.WriteUniformBytes(loc, getBytesI32 x)
        | _ -> ()
    member this.Uniform1iv(loc: int, values: int[]) =
        if values.Length = 0 then () else
        match programs.TryGetValue currentProgram with
        | true, p when loc >= 0 && loc < p.Uniforms.Count ->
            let u = p.Uniforms.[loc]
            if u.IsSampler then
                for b in u.SamplerBindings do p.SamplerUnits.[b] <- values.[0]
            else
                let bs = Array.zeroCreate<byte> (values.Length * 4)
                copyIntsToBytes values bs 0
                this.WriteUniformBytes(loc, bs)
        | _ -> ()
    member this.Uniform2iv(loc: int, values: int[]) =
        let bs = Array.zeroCreate<byte> (values.Length * 4)
        copyIntsToBytes values bs 0
        this.WriteUniformBytes(loc, bs)
    member this.Uniform3iv(loc: int, values: int[]) = this.Uniform2iv(loc, values)
    member this.Uniform4iv(loc: int, values: int[]) = this.Uniform2iv(loc, values)
    member this.Uniform1uiv(loc: int, values: uint32[]) =
        let bs = Array.zeroCreate<byte> (values.Length * 4)
        copyUIntsToBytes values bs 0
        this.WriteUniformBytes(loc, bs)
    member this.Uniform2uiv(loc: int, values: uint32[]) = this.Uniform1uiv(loc, values)
    member this.Uniform3uiv(loc: int, values: uint32[]) = this.Uniform1uiv(loc, values)
    member this.Uniform4uiv(loc: int, values: uint32[]) = this.Uniform1uiv(loc, values)
    member this.UniformMatrix4fv(loc: int, transpose: bool, values: float32[]) =
        let count = values.Length / 16
        if count >= 1 then
            let bs = Array.zeroCreate<byte> (count * 64)
            for idx in 0 .. count - 1 do
                let baseF = idx * 16
                let baseB = idx * 64
                for c in 0 .. 3 do
                    for r in 0 .. 3 do
                        let v = if transpose then values.[baseF + r * 4 + c] else values.[baseF + c * 4 + r]
                        writeF32LE bs (baseB + (c * 4 + r) * 4) v
            this.WriteUniformBytes(loc, bs)
    member this.UniformMatrix3fv(loc: int, transpose: bool, values: float32[]) =
        let count = values.Length / 9
        if count >= 1 then
            let bs = Array.zeroCreate<byte> (count * 48)
            for idx in 0 .. count - 1 do
                let baseF = idx * 9
                let baseB = idx * 48
                for c in 0 .. 2 do
                    for r in 0 .. 2 do
                        let v = if transpose then values.[baseF + r * 3 + c] else values.[baseF + c * 3 + r]
                        writeF32LE bs (baseB + c * 16 + r * 4) v
            this.WriteUniformBytes(loc, bs)
    member this.UniformMatrix2fv(loc: int, transpose: bool, values: float32[]) =
        let count = values.Length / 4
        if count >= 1 then
            let bs = Array.zeroCreate<byte> (count * 32)
            for idx in 0 .. count - 1 do
                let baseF = idx * 4
                let baseB = idx * 32
                for c in 0 .. 1 do
                    for r in 0 .. 1 do
                        let v = if transpose then values.[baseF + r * 2 + c] else values.[baseF + c * 2 + r]
                        writeF32LE bs (baseB + c * 16 + r * 4) v
            this.WriteUniformBytes(loc, bs)

    // Draws
    member private _.ExecuteDraw(mode: uint32, firstVert: int, count: int, instCount: int, isIndexed: bool, indexType: uint32, indexOffset: uint64) =
        if count <= 0 || instCount <= 0 then () else
        match programs.TryGetValue currentProgram with
        | false, _ -> ()
        | true, p when not p.Linked || p.VsModule.IsNone || p.FsModule.IsNone || p.BindGroupLayout.IsNone -> ()
        | true, p ->
        let colorTargets = getAllColorAttachments boundDrawFbo
        let _, depthOpt = getTargetAttachments boundDrawFbo
        if colorTargets.Length = 0 && depthOpt.IsNone then
            lastError <- GL_INVALID_FRAMEBUFFER_OPERATION
        else
            let rtW, rtH =
                if colorTargets.Length > 0 then
                    let (_, _, _, w, h) = colorTargets.[0] in w, h
                else
                    let (_, _, _, w, h) = depthOpt.Value in w, h
            let vao = getVao ()
            let vsComp = p.VsCompiled.Value
            let fsComp = p.FsCompiled.Value

            // Build vertex buffer layouts matching VS input locations
            if defaultAttribDirty then
                flushFences ()
                device.WriteBuffer(defaultAttribBuf, 0UL, defaultAttribData)
                defaultAttribDirty <- false
            let vbLayouts = List<VertexBufferLayout>()
            let vbBinds = List<uint32 * GpuBuffer * uint64>()
            let layoutKey = System.Text.StringBuilder()
            for inp in vsComp.Inputs do
                if inp.Location >= 0 && inp.Location < 16 then
                    let a = vao.Attribs.[inp.Location]
                    let bound =
                        if a.Enabled then
                            match buffers.TryGetValue a.BufferId with
                            | true, bo when bo.Gpu.IsSome -> Some bo.Gpu.Value
                            | _ -> Option.None
                        else Option.None
                    match bound with
                    | Some gBuf ->
                        let slot = uint32 vbLayouts.Count
                        let vFmt, tight = mapVertexFormat a.Size a.GlType a.Normalized
                        let stride = if a.Stride > 0 then uint64 a.Stride else uint64 tight
                        let step = if a.Divisor > 0u then VertexStepMode.Instance else VertexStepMode.Vertex
                        vbLayouts.Add {
                            ArrayStride = stride; StepMode = step
                            Attributes = [| { Format = vFmt; Offset = a.Offset; ShaderLocation = uint32 inp.Location } |]
                        }
                        vbBinds.Add(slot, gBuf, 0UL)
                        layoutKey.Append(sprintf "%d:%s:%d:%s|" inp.Location (vfmtKey vFmt) stride (stepKey step)) |> ignore
                    | Option.None ->
                        let slot = uint32 vbLayouts.Count
                        let vFmt = mapIrTyToVertexFormat inp.IrTy
                        vbLayouts.Add {
                            ArrayStride = 0UL; StepMode = VertexStepMode.Vertex
                            Attributes = [| { Format = vFmt; Offset = 0UL; ShaderLocation = uint32 inp.Location } |]
                        }
                        vbBinds.Add(slot, defaultAttribBuf, uint64 (inp.Location * 16))
                        layoutKey.Append(sprintf "%d:Const:%s|" inp.Location (vfmtKey vFmt)) |> ignore

            // Build triangle fan index buffer if needed (Vulkan lacks native TriangleFan on all paths/topologies)
            let isFan = (mode = GL_TRIANGLE_FAN)
            if isFan && count < 3 then () else
            let fanTriCount = if isFan then (count - 2) * 3 else 0
            let fanUpload =
                if not isFan then Option.None
                else
                    let triIdx = Array.zeroCreate<uint32> fanTriCount
                    if not isIndexed then
                        let fv = uint32 firstVert
                        for k in 0 .. count - 3 do
                            triIdx.[k * 3] <- fv
                            triIdx.[k * 3 + 1] <- fv + uint32 (k + 1)
                            triIdx.[k * 3 + 2] <- fv + uint32 (k + 2)
                        Some triIdx
                    else
                        match buffers.TryGetValue vao.ElementBufferId with
                        | true, ib ->
                            let src = ib.Data
                            let off = int indexOffset
                            let readIdx (k: int) : uint32 =
                                if indexType = GL_UNSIGNED_BYTE then
                                    let p = off + k
                                    if p >= 0 && p < src.Length then uint32 src.[p] else 0u
                                elif indexType = GL_UNSIGNED_SHORT then
                                    let p = off + k * 2
                                    if p >= 0 && p + 1 < src.Length then uint32 (readU16LE src p) else 0u
                                else
                                    let p = off + k * 4
                                    if p >= 0 && p + 3 < src.Length then readU32LE src p else 0u
                            let i0 = readIdx 0
                            for k in 0 .. count - 3 do
                                triIdx.[k * 3] <- i0
                                triIdx.[k * 3 + 1] <- readIdx (k + 1)
                                triIdx.[k * 3 + 2] <- readIdx (k + 2)
                            Some triIdx
                        | _ -> Option.None
            if isFan && fanUpload.IsNone then () else
            match fanUpload with
            | Some triIdx ->
                let needBytes = uint64 (triIdx.Length * 4)
                if fanIndexBuf.IsNone || fanIndexCap < needBytes then
                    flushFences ()
                    fanIndexBuf |> Option.iter device.DestroyBuffer
                    let cap = max 256UL ((needBytes + 255UL) &&& ~~~255UL)
                    fanIndexBuf <- Some (device.CreateBuffer { Size = cap; Usage = BufferUsage.Index ||| BufferUsage.CopyDst; Label = "gl_fan_idx" })
                    fanIndexCap <- cap
                else
                    flushFences ()
                let bs = Array.zeroCreate<byte> (int needBytes)
                copyUIntsToBytes triIdx bs 0
                device.WriteBuffer(fanIndexBuf.Value, 0UL, bs)
            | Option.None -> ()

            // Build pipeline cache key
            let topo = if isFan then PrimitiveTopology.TriangleList else mapTopology mode
            let hasDepth = depthOpt.IsSome
            let depthFmt = match depthOpt with Some (_, _, f, _, _) -> f | Option.None -> Depth24PlusStencil8
            // Invert winding because render targets use bottom-up GL coordinates!
            let ff = if frontFace = GL_CCW then FrontFace.CW else FrontFace.CCW
            let cull =
                if not cullEnabled then CullMode.None
                elif cullFace = GL_FRONT then CullMode.Front
                else CullMode.Back
            let fmtKey = colorTargets |> Array.map (fun (_, _, f, _, _) -> texFmtKey f) |> String.concat ","
#if RBT
            let useStencilPipe = false
#else
            let useStencilPipe = stencilTestEnabled && hasDepth && depthFmt = Depth24PlusStencil8 && (box device :? IStencilDevice)
#endif
            let pipeKey =
                sprintf "%s|%s|%b|%s|%s|%s|%s|%b|%b|%d|%b|%d|%d|%d|%d|%d|%d|%d|%b|%d|%d|%d|%d|%d|%d"
                    (layoutKey.ToString()) fmtKey hasDepth (texFmtKey depthFmt) (topoKey topo) (ffKey ff) (cullKey cull)
                    depthTestEnabled depthWriteEnabled depthFunc blendEnabled
                    blendSrcRgb blendDstRgb blendSrcAlpha blendDstAlpha blendEqRgb blendEqAlpha (int colorMask)
                    useStencilPipe stencilFunc stencilReadMask stencilWriteMask stencilFailOp stencilDepthFailOp stencilDepthPassOp

            let pipeOpt =
                match p.PipeCache.TryGetValue pipeKey with
                | true, cached -> Some cached
                | _ ->
                    let blend =
                        if blendEnabled then
                            Some {
                                Color = { SrcFactor = mapBlendFactor blendSrcRgb; DstFactor = mapBlendFactor blendDstRgb; Operation = mapBlendOp blendEqRgb }
                                Alpha = { SrcFactor = mapBlendFactor blendSrcAlpha; DstFactor = mapBlendFactor blendDstAlpha; Operation = mapBlendOp blendEqAlpha }
                            }
                        else Option.None
                    let ds =
                        if hasDepth then
                            Some {
                                Format = depthFmt
                                DepthWriteEnabled = depthTestEnabled && depthWriteEnabled
                                DepthCompare = if depthTestEnabled then mapCompare depthFunc else CompareFunction.Always
                            }
                        else Option.None
                    let rpDesc = {
                        Label = sprintf "gl_pipe_%d" currentProgram
                        BindGroupLayouts = [| p.BindGroupLayout.Value |]
                        VertexShader = p.VsModule.Value; VertexEntryPoint = "main"
                        FragmentShader = Some p.FsModule.Value; FragmentEntryPoint = "main"
                        VertexBuffers = vbLayouts.ToArray()
                        Targets = colorTargets |> Array.map (fun (_, _, tf, _, _) -> { Format = tf; Blend = blend; WriteMask = colorMask })
                        Primitive = { Topology = topo; FrontFace = ff; CullMode = cull }
                        DepthStencil = ds
                    }
                    let created =
#if !RBT
                        if useStencilPipe then
                            let face : StencilFaceState = {
                                Compare = mapCompare stencilFunc
                                FailOp = mapStencilOp stencilFailOp
                                DepthFailOp = mapStencilOp stencilDepthFailOp
                                PassOp = mapStencilOp stencilDepthPassOp
                                ReadMask = byte (stencilReadMask &&& 0xFFu)
                                WriteMask = byte (stencilWriteMask &&& 0xFFu)
                            }
                            (box device :?> IStencilDevice).CreateStencilRenderPipeline(rpDesc, { Front = face; Back = face })
                        else
#endif
                            device.CreateRenderPipeline rpDesc
                    match created with
                    | Ok rp -> p.PipeCache.[pipeKey] <- rp; Some rp
                    | Error e -> p.InfoLog <- e; Option.None

            match pipeOpt with
            | Option.None -> ()
            | Some pipe ->
            // Flush pending UBO writes before uploading next frame's UBOs
            if p.VsUboBuf.IsSome || p.FsUboBuf.IsSome then flushFences ()
            match p.VsUboBuf with Some b -> device.WriteBuffer(b, 0UL, p.VsUboData) | _ -> ()
            match p.FsUboBuf with Some b -> device.WriteBuffer(b, 0UL, p.FsUboData) | _ -> ()

            // Build bind group
            let bgEntries = List<BindGroupEntry>()
            let sampledTexs = List<GpuTexture>()
            match p.VsUboBuf with
            | Some b -> bgEntries.Add { Binding = 0u; Resource = BufferBinding(b, 0UL, uint64 p.VsUboData.Length) }
            | _ -> ()
            match p.FsUboBuf with
            | Some b -> bgEntries.Add { Binding = 1u; Resource = BufferBinding(b, 0UL, uint64 p.FsUboData.Length) }
            | _ -> ()
            for kv in p.SamplerUnits do
                let unit = kv.Value
                let texId = if unit >= 0 && unit < texUnits.Length then texUnits.[unit] else 0u
                let tView, tObjOpt =
                    match textures.TryGetValue texId with
                    | true, t when t.View.IsSome && t.Gpu.IsSome ->
                        sampledTexs.Add t.Gpu.Value
                        t.View.Value, Some t
                    | _ ->
                        sampledTexs.Add fallbackTex
                        fallbackView, Option.None
                let sampId = if unit >= 0 && unit < samplerUnits.Length then samplerUnits.[unit] else 0u
                let samp =
                    match samplers.TryGetValue sampId with
                    | true, s -> getOrCreateSampler s.MinFilter s.MagFilter s.WrapS s.WrapT s.WrapR
                    | _ ->
                        match tObjOpt with
                        | Some t -> getOrCreateSampler t.MinFilter t.MagFilter t.WrapS t.WrapT t.WrapR
                        | _ -> fallbackSampler
                bgEntries.Add { Binding = uint32 kv.Key; Resource = CombinedImageSamplerBinding(tView, samp) }
            for ub in p.UniformBlocks do
                let slot = uboSlots.[ub.AssignedSlot]
                match buffers.TryGetValue slot.BufferId with
                | true, bo when bo.Gpu.IsSome ->
                    let rng = if slot.Size > 0UL then slot.Size else bo.Size
                    bgEntries.Add { Binding = uint32 ub.DefaultBinding; Resource = BufferBinding(bo.Gpu.Value, slot.Offset, rng) }
                | _ -> ()

            let bg = device.CreateBindGroup { Layout = p.BindGroupLayout.Value; Entries = bgEntries.ToArray(); Label = "gl_draw_bg" }

            let enc = device.CreateCommandEncoder()
            for st in sampledTexs do
                enc.PrepareSampledTexture st

            let da =
                depthOpt |> Option.map (fun (_, dv, _, _, _) ->
                    { View = dv
                      DepthLoadOp = if pendingClearDepth then LoadOp.Clear else LoadOp.Load
                      DepthStoreOp = StoreOp.Store
                      DepthClearValue = clearDepthVal
                      StencilLoadOp = if pendingClearStencil then LoadOp.Clear else LoadOp.Load
                      StencilStoreOp = StoreOp.Store
                      StencilClearValue = clearStencilVal })
            let pass = enc.BeginRenderPass {
                Label = "gles3_draw"
                ColorAttachments =
                    colorTargets |> Array.map (fun (_, v, _, _, _) ->
                        { View = v
                          LoadOp = if pendingClearColor then LoadOp.Clear else LoadOp.Load
                          StoreOp = StoreOp.Store
                          ClearValue = { R = clearR; G = clearG; B = clearB; A = clearA } })
                DepthStencilAttachment = da
            }
            pendingClearColor <- false
            pendingClearDepth <- false
            pendingClearStencil <- false

            pass.SetViewport(float32 vpX, float32 vpY, float32 vpW, float32 vpH, depthNear, depthFar)
            if scissorEnabled then
                let sx = mathClampInt scX 0 (int rtW)
                let sy = mathClampInt scY 0 (int rtH)
                let sw = mathClampInt scW 0 (int rtW - sx)
                let sh = mathClampInt scH 0 (int rtH - sy)
                pass.SetScissorRect(uint32 sx, uint32 sy, uint32 sw, uint32 sh)
            else
                pass.SetScissorRect(0u, 0u, rtW, rtH)
            pass.SetBlendConstant blendConst
#if !RBT
            match box pass with
            | :? IDepthBiasRenderPass as dbp ->
                if polygonOffsetFillEnabled then dbp.SetDepthBias(polygonOffsetUnits, polygonOffsetFactor)
                else dbp.SetDepthBias(0.0f, 0.0f)
            | _ -> ()
#endif
            if stencilTestEnabled then
                pass.SetStencilReference(uint32 (stencilRef &&& 0xFF))
            pass.SetPipeline pipe
            pass.SetBindGroup(0u, bg)
            for (slot, gBuf, off) in vbBinds do
                pass.SetVertexBuffer(slot, gBuf, off)
            if isFan then
                pass.SetIndexBuffer(fanIndexBuf.Value, IndexFormat.Uint32, 0UL)
                pass.DrawIndexed(uint32 fanTriCount, uint32 instCount, 0u, 0, 0u)
            elif isIndexed then
                match buffers.TryGetValue vao.ElementBufferId with
                | true, ib when ib.Gpu.IsSome ->
                    let iFmt = if indexType = GL_UNSIGNED_SHORT then IndexFormat.Uint16 else IndexFormat.Uint32
                    pass.SetIndexBuffer(ib.Gpu.Value, iFmt, indexOffset)
                    pass.DrawIndexed(uint32 count, uint32 instCount, 0u, 0, 0u)
                | _ -> ()
            else
                pass.Draw(uint32 count, uint32 instCount, uint32 firstVert, 0u)
            pass.End()
            let fence = device.Submit [| enc.Finish() |]
            device.WaitFence(fence, UInt64.MaxValue) |> ignore
            device.DestroyBindGroup bg

    member this.DrawArrays(mode: uint32, first: int, count: int) =
        this.ExecuteDraw(mode, first, count, 1, false, 0u, 0UL)
    member this.DrawArraysInstanced(mode: uint32, first: int, count: int, instCount: int) =
        this.ExecuteDraw(mode, first, count, instCount, false, 0u, 0UL)
    member this.DrawElements(mode: uint32, count: int, indexType: uint32, offset: uint64) =
        this.ExecuteDraw(mode, 0, count, 1, true, indexType, offset)
    member this.DrawElementsInstanced(mode: uint32, count: int, indexType: uint32, offset: uint64, instCount: int) =
        this.ExecuteDraw(mode, 0, count, instCount, true, indexType, offset)

    member _.Finish() =
        ensureClearExecuted ()
        flushFences ()
        device.WaitIdle ()

    member _.Flush() =
        ensureClearExecuted ()

    member _.ReadPixels(x: int, y: int, w: int, h: int, _format: uint32, _glType: uint32, dst: byte[]) =
        ensureClearExecuted ()
        flushFences ()
        if w <= 0 || h <= 0 then () else
        match getTargetAttachments boundReadFbo with
        | Some (tex, _, _, rtW, rtH), _ ->
            let rx = mathClampInt x 0 (int rtW - 1)
            let ry = mathClampInt y 0 (int rtH - 1)
            let rw = min w (int rtW - rx)
            let rh = min h (int rtH - ry)
            let bytes = uint64 (rw * rh * 4)
            let rb = device.CreateBuffer { Size = bytes; Usage = BufferUsage.CopyDst; Label = "gl_read_pixels" }
            let enc = device.CreateCommandEncoder()
            enc.CopyTextureToBuffer(tex, uint32 rx, uint32 ry, uint32 rw, uint32 rh, rb, 0UL, uint32 (rw * 4))
            let f = device.Submit [| enc.Finish() |]
            device.WaitFence(f, UInt64.MaxValue) |> ignore
            let tmp = Array.zeroCreate<byte> (int bytes)
            device.ReadBuffer(rb, 0UL, tmp)
            device.DestroyBuffer rb
            Array.blit tmp 0 dst 0 (min tmp.Length dst.Length)
        | _ -> ()

#if !RBT
    /// Copy the default backbuffer into a top-down RGBA8 span (row 0 = top)
    /// suitable for presenting to HTML <canvas>, shared memory, or window compositors.
    /// Reads bottom-up pixels straight into `dst` and flips rows in-place using a 1-row scratch buffer.
    member _.PresentRgbaTopDown(dst: System.Span<byte>) =
        ensureClearExecuted ()
        flushFences ()
        let rowBytes = backW * 4
        let total = rowBytes * backH
        if dst.Length < total || backW <= 0 || backH <= 0 then () else
        let rb = device.CreateBuffer { Size = uint64 total; Usage = BufferUsage.CopyDst; Label = "gl_present" }
        let enc = device.CreateCommandEncoder()
        enc.CopyTextureToBuffer(backColor, 0u, 0u, uint32 backW, uint32 backH, rb, 0UL, uint32 rowBytes)
        let f = device.Submit [| enc.Finish() |]
        device.WaitFence(f, UInt64.MaxValue) |> ignore
        device.ReadBufferSpan(rb, 0UL, dst.Slice(0, total))
        device.DestroyBuffer rb
        if backH > 1 then
            if presentRowScratch.Length < rowBytes then
                presentRowScratch <- System.GC.AllocateUninitializedArray<byte> rowBytes
            let rowTmp = System.Span<byte>(presentRowScratch, 0, rowBytes)
            let mutable lo = 0
            let mutable hi = backH - 1
            while lo < hi do
                let top = dst.Slice(lo * rowBytes, rowBytes)
                let bot = dst.Slice(hi * rowBytes, rowBytes)
                top.CopyTo(rowTmp)
                bot.CopyTo(top)
                rowTmp.CopyTo(bot)
                lo <- lo + 1
                hi <- hi - 1

    /// Copy the default backbuffer into a top-down RGBA8 buffer (row 0 = top)
    /// suitable for presenting to HTML <canvas> or window compositors.
    member this.PresentRgbaTopDown(dst: byte[]) =
        this.PresentRgbaTopDown(dst.AsSpan())
#else
    /// Copy the default backbuffer into a top-down RGBA8 buffer (row 0 = top)
    /// suitable for presenting to HTML <canvas> or window compositors.
    member _.PresentRgbaTopDown(dst: byte[]) =
        ensureClearExecuted ()
        flushFences ()
        let rowBytes = backW * 4
        let total = rowBytes * backH
        let rb = device.CreateBuffer { Size = uint64 total; Usage = BufferUsage.CopyDst; Label = "gl_present" }
        let enc = device.CreateCommandEncoder()
        enc.CopyTextureToBuffer(backColor, 0u, 0u, uint32 backW, uint32 backH, rb, 0UL, uint32 rowBytes)
        let f = device.Submit [| enc.Finish() |]
        device.WaitFence(f, UInt64.MaxValue) |> ignore
        let raw = Array.zeroCreate<byte> total
        device.ReadBuffer(rb, 0UL, raw)
        device.DestroyBuffer rb
        if dst.Length >= total then
            for y in 0 .. backH - 1 do
                Array.blit raw ((backH - 1 - y) * rowBytes) dst (y * rowBytes) rowBytes
#endif

    interface IDisposable with
        member _.Dispose() =
            if not disposed then
                disposed <- true
                flushFences ()
                for kv in programs do
                    let p = kv.Value
                    for pkv in p.PipeCache do device.DestroyRenderPipeline pkv.Value
                    p.VsModule |> Option.iter device.DestroyShaderModule
                    p.FsModule |> Option.iter device.DestroyShaderModule
                    p.BindGroupLayout |> Option.iter device.DestroyBindGroupLayout
                    p.VsUboBuf |> Option.iter device.DestroyBuffer
                    p.FsUboBuf |> Option.iter device.DestroyBuffer
                programs.Clear()
                for kv in buffers do kv.Value.Gpu |> Option.iter device.DestroyBuffer
                buffers.Clear()
                for kv in textures do
                    kv.Value.View |> Option.iter device.DestroyTextureView
                    kv.Value.Gpu |> Option.iter device.DestroyTexture
                textures.Clear()
                for kv in renderbuffers do
                    kv.Value.View |> Option.iter device.DestroyTextureView
                    kv.Value.Gpu |> Option.iter device.DestroyTexture
                renderbuffers.Clear()
                for kv in samplerCache do device.DestroySampler kv.Value
                samplerCache.Clear()
                device.DestroySampler fallbackSampler
                device.DestroyTextureView fallbackView
                device.DestroyTexture fallbackTex
                device.DestroyBuffer defaultAttribBuf
                fanIndexBuf |> Option.iter device.DestroyBuffer
                device.DestroyTextureView backColorView
                device.DestroyTexture backColor
                device.DestroyTextureView backDepthView
                device.DestroyTexture backDepth
