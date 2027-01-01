module Rbt.Gpu.Device

// WebGPU-shaped portable GPU device API (Gpu3D/1).
//
// Implemented on Linux by Rbt.Gpu.Vulkan (libvulkan.so.1 + Gpu.SpirV),
// and on rbt-os by the native Gpu3D/1 driver (AMD / Intel / VirGL).
// Consumed directly by rbt-renderer, WebGPU, and Rbt.Gpu.Gles3.

open System

// --- opaque handles ---------------------------------------------------------

[<Struct>] type GpuBuffer          = { Id: uint64 }
[<Struct>] type GpuTexture         = { Id: uint64 }
[<Struct>] type GpuTextureView     = { Id: uint64 }
[<Struct>] type GpuSampler         = { Id: uint64 }
[<Struct>] type GpuShaderModule    = { Id: uint64 }
[<Struct>] type GpuBindGroupLayout = { Id: uint64 }
[<Struct>] type GpuBindGroup       = { Id: uint64 }
[<Struct>] type GpuRenderPipeline  = { Id: uint64 }
[<Struct>] type GpuComputePipeline = { Id: uint64 }
[<Struct>] type GpuCommandBuffer   = { Id: uint64 }
[<Struct>] type GpuFence           = { Id: uint64 }

// --- enums / flags ----------------------------------------------------------

[<Flags>]
type BufferUsage =
    | None     = 0u
    | CopySrc  = 1u
    | CopyDst  = 2u
    | Index    = 4u
    | Vertex   = 8u
    | Uniform  = 16u
    | Storage  = 32u
    | Indirect = 64u

[<Flags>]
type TextureUsage =
    | None             = 0u
    | CopySrc          = 1u
    | CopyDst          = 2u
    | TextureBinding   = 4u
    | StorageBinding   = 8u
    | RenderAttachment = 16u

[<Flags>]
type ShaderStage =
    | None     = 0u
    | Vertex   = 1u
    | Fragment = 2u
    | Compute  = 4u

[<Flags>]
type ColorWriteMask =
    | None  = 0u
    | Red   = 1u
    | Green = 2u
    | Blue  = 4u
    | Alpha = 8u
    | All   = 15u

type TextureFormat =
    | RGBA8Unorm
    | RGBA8UnormSrgb
    | BGRA8Unorm
    | BGRA8UnormSrgb
    | R8Unorm
    | RG8Unorm
    | RGBA16Float
    | RGBA32Float
    | Depth16Unorm
    | Depth24Plus
    | Depth32Float
    | Depth24PlusStencil8

type TextureDimension = D1 | D2 | D3 | Cube

type VertexFormat =
    | Float32
    | Float32x2
    | Float32x3
    | Float32x4
    | Int32
    | Int32x2
    | Int32x3
    | Int32x4
    | Uint32
    | Uint32x2
    | Uint32x3
    | Uint32x4
    | Unorm8x4

type VertexStepMode = Vertex | Instance

type PrimitiveTopology =
    | PointList
    | LineList
    | LineStrip
    | TriangleList
    | TriangleStrip

type FrontFace = CCW | CW

type CullMode = None | Front | Back

type CompareFunction =
    | Never
    | Less
    | Equal
    | LessEqual
    | Greater
    | NotEqual
    | GreaterEqual
    | Always

type BlendFactor =
    | Zero
    | One
    | Src
    | OneMinusSrc
    | SrcAlpha
    | OneMinusSrcAlpha
    | Dst
    | OneMinusDst
    | DstAlpha
    | OneMinusDstAlpha
    | Constant
    | OneMinusConstant

type BlendOperation =
    | Add
    | Subtract
    | ReverseSubtract
    | Min
    | Max

[<RequireQualifiedAccess>]
type StencilOperation =
    | Keep
    | Zero
    | Replace
    | IncrementClamp
    | DecrementClamp
    | Invert
    | IncrementWrap
    | DecrementWrap

type FilterMode = Nearest | Linear

type AddressMode = ClampToEdge | Repeat | MirrorRepeat

type LoadOp = Load | Clear

type StoreOp = Store | Discard

type IndexFormat = Uint16 | Uint32

type BindingType =
    | UniformBuffer
    | StorageBuffer of readOnly: bool
    | Sampler
    | SampledTexture
    | CombinedImageSampler
    | StorageTexture

// --- descriptors ------------------------------------------------------------

// Optional stencil extension state (see IStencilDevice). Declared before the
// other descriptors so their Compare / WriteMask fields keep inference priority.
type StencilFaceState = {
    Compare: CompareFunction
    FailOp: StencilOperation
    DepthFailOp: StencilOperation
    PassOp: StencilOperation
    ReadMask: byte
    WriteMask: byte
}

type StencilState = {
    Front: StencilFaceState
    Back: StencilFaceState
}

type BufferDescriptor = {
    Size: uint64
    Usage: BufferUsage
    Label: string
}

type TextureDescriptor = {
    Width: uint32
    Height: uint32
    DepthOrArrayLayers: uint32
    MipLevelCount: uint32
    Dimension: TextureDimension
    Format: TextureFormat
    Usage: TextureUsage
    Label: string
}

type TextureViewDescriptor = {
    Format: TextureFormat option
    BaseMipLevel: uint32
    MipLevelCount: uint32
    BaseArrayLayer: uint32
    ArrayLayerCount: uint32
}

type SamplerDescriptor = {
    AddressModeU: AddressMode
    AddressModeV: AddressMode
    AddressModeW: AddressMode
    MagFilter: FilterMode
    MinFilter: FilterMode
    MipmapFilter: FilterMode
    MaxAnisotropy: float32
    Compare: CompareFunction option
}

type ShaderModuleSource =
    | IrKernel of Gpu.Ir.Kernel
    | IrBytes of byte[]

type ShaderModuleDescriptor = {
    Source: ShaderModuleSource
    Label: string
}

type BindGroupLayoutEntry = {
    Binding: uint32
    Visibility: ShaderStage
    Type: BindingType
}

type BindGroupLayoutDescriptor = {
    Entries: BindGroupLayoutEntry array
    Label: string
}

type BindGroupResource =
    | BufferBinding of buffer: GpuBuffer * offset: uint64 * size: uint64
    | SamplerBinding of sampler: GpuSampler
    | TextureViewBinding of view: GpuTextureView
    | CombinedImageSamplerBinding of view: GpuTextureView * sampler: GpuSampler

type BindGroupEntry = {
    Binding: uint32
    Resource: BindGroupResource
}

type BindGroupDescriptor = {
    Layout: GpuBindGroupLayout
    Entries: BindGroupEntry array
    Label: string
}

type VertexAttribute = {
    Format: VertexFormat
    Offset: uint64
    ShaderLocation: uint32
}

type VertexBufferLayout = {
    ArrayStride: uint64
    StepMode: VertexStepMode
    Attributes: VertexAttribute array
}

type BlendComponent = {
    SrcFactor: BlendFactor
    DstFactor: BlendFactor
    Operation: BlendOperation
}

type BlendState = {
    Color: BlendComponent
    Alpha: BlendComponent
}

type ColorTargetState = {
    Format: TextureFormat
    Blend: BlendState option
    WriteMask: ColorWriteMask
}

type DepthStencilState = {
    Format: TextureFormat
    DepthWriteEnabled: bool
    DepthCompare: CompareFunction
}

type PrimitiveState = {
    Topology: PrimitiveTopology
    FrontFace: FrontFace
    CullMode: CullMode
}

type RenderPipelineDescriptor = {
    BindGroupLayouts: GpuBindGroupLayout array
    VertexShader: GpuShaderModule
    VertexEntryPoint: string
    VertexBuffers: VertexBufferLayout array
    FragmentShader: GpuShaderModule option
    FragmentEntryPoint: string
    Targets: ColorTargetState array
    Primitive: PrimitiveState
    DepthStencil: DepthStencilState option
    Label: string
}

type ComputePipelineDescriptor = {
    BindGroupLayouts: GpuBindGroupLayout array
    Shader: GpuShaderModule
    EntryPoint: string
    Label: string
}

[<Struct>]
type Color4 = { R: float32; G: float32; B: float32; A: float32 }

type RenderPassColorAttachment = {
    View: GpuTextureView
    LoadOp: LoadOp
    StoreOp: StoreOp
    ClearValue: Color4
}

type RenderPassDepthStencilAttachment = {
    View: GpuTextureView
    DepthLoadOp: LoadOp
    DepthStoreOp: StoreOp
    DepthClearValue: float32
    StencilLoadOp: LoadOp
    StencilStoreOp: StoreOp
    StencilClearValue: uint32
}

type RenderPassDescriptor = {
    ColorAttachments: RenderPassColorAttachment array
    DepthStencilAttachment: RenderPassDepthStencilAttachment option
    Label: string
}

// --- command interfaces -----------------------------------------------------

type IGpuRenderPass =
    abstract SetPipeline : GpuRenderPipeline -> unit
    abstract SetBindGroup : uint32 * GpuBindGroup -> unit
    abstract SetVertexBuffer : uint32 * GpuBuffer * uint64 -> unit
    abstract SetIndexBuffer : GpuBuffer * IndexFormat * uint64 -> unit
    abstract SetViewport : float32 * float32 * float32 * float32 * float32 * float32 -> unit
    abstract SetScissorRect : uint32 * uint32 * uint32 * uint32 -> unit
    abstract SetBlendConstant : Color4 -> unit
    abstract SetStencilReference : uint32 -> unit
#if RBT
    abstract SetStencilReferences : byte * byte -> unit
#endif
    abstract Draw : uint32 * uint32 * uint32 * uint32 -> unit
    abstract DrawIndexed : uint32 * uint32 * uint32 * int32 * uint32 -> unit
    abstract End : unit -> unit

type IGpuComputePass =
    abstract SetPipeline : GpuComputePipeline -> unit
    abstract SetBindGroup : uint32 * GpuBindGroup -> unit
    abstract DispatchWorkgroups : uint32 * uint32 * uint32 -> unit
    abstract End : unit -> unit

type IGpuCommandEncoder =
    abstract BeginRenderPass : RenderPassDescriptor -> IGpuRenderPass
    abstract BeginComputePass : string -> IGpuComputePass
    abstract PrepareSampledTexture : GpuTexture -> unit
    abstract CopyBufferToBuffer : GpuBuffer * uint64 * GpuBuffer * uint64 * uint64 -> unit
    abstract CopyBufferToTexture : GpuBuffer * uint64 * uint32 * GpuTexture * uint32 * uint32 * uint32 * uint32 -> unit
    abstract CopyTextureToBuffer : GpuTexture * uint32 * uint32 * uint32 * uint32 * GpuBuffer * uint64 * uint32 -> unit
    abstract CopyTextureToTexture : GpuTexture * GpuTexture * uint32 * uint32 -> unit
    abstract Finish : unit -> GpuCommandBuffer

type IGpuDevice =
    inherit IDisposable
    abstract DeviceName : string
    abstract CreateBuffer : BufferDescriptor -> GpuBuffer
    abstract DestroyBuffer : GpuBuffer -> unit
    abstract WriteBuffer : GpuBuffer * uint64 * byte[] -> unit
    abstract ReadBuffer : GpuBuffer * uint64 * byte[] -> unit
#if !RBT
    abstract ReadBufferSpan : GpuBuffer * uint64 * System.Span<byte> -> unit
#endif
    abstract CreateTexture : TextureDescriptor -> GpuTexture
    abstract DestroyTexture : GpuTexture -> unit
    abstract WriteTexture : GpuTexture * byte[] * uint32 * uint32 * uint32 -> unit
    abstract CreateTextureView : GpuTexture * TextureViewDescriptor -> GpuTextureView
    abstract DestroyTextureView : GpuTextureView -> unit
    abstract CreateSampler : SamplerDescriptor -> GpuSampler
    abstract DestroySampler : GpuSampler -> unit
    abstract CreateShaderModule : ShaderModuleDescriptor -> Result<GpuShaderModule, string>
    abstract DestroyShaderModule : GpuShaderModule -> unit
    abstract CreateBindGroupLayout : BindGroupLayoutDescriptor -> GpuBindGroupLayout
    abstract DestroyBindGroupLayout : GpuBindGroupLayout -> unit
    abstract CreateBindGroup : BindGroupDescriptor -> GpuBindGroup
    abstract DestroyBindGroup : GpuBindGroup -> unit
    abstract CreateRenderPipeline : RenderPipelineDescriptor -> Result<GpuRenderPipeline, string>
#if RBT
    abstract CreateStencilRenderPipeline : RenderPipelineDescriptor * StencilState -> Result<GpuRenderPipeline, string>
    abstract WriteTextureLayer : GpuTexture * uint32 * byte[] * uint64 * uint32 * uint32 * uint32 * uint32 * uint32 -> unit
#endif
    abstract DestroyRenderPipeline : GpuRenderPipeline -> unit
    abstract CreateComputePipeline : ComputePipelineDescriptor -> Result<GpuComputePipeline, string>
    abstract DestroyComputePipeline : GpuComputePipeline -> unit
    abstract CreateCommandEncoder : unit -> IGpuCommandEncoder
    abstract Submit : GpuCommandBuffer array -> GpuFence
    abstract WaitFence : GpuFence * uint64 -> bool
    abstract WaitIdle : unit -> unit

// --- optional stencil extension ---------------------------------------------
// Backends opt in by implementing these alongside IGpuDevice / IGpuRenderPass.
// Callers must type-test for support; there is no implicit fallback.

/// Stencil pipelines are valid only with a Depth24PlusStencil8 attachment.
type IStencilDevice =
    abstract CreateStencilRenderPipeline : RenderPipelineDescriptor * StencilState -> Result<GpuRenderPipeline, string>

/// References are front then back, both initially 0 in each pass.
/// The scalar IGpuRenderPass.SetStencilReference sets both.
type IStencilRenderPass =
    abstract SetStencilReferences : byte * byte -> unit

/// Optional polygon offset / depth bias extension on IGpuRenderPass.
/// Backends opt in by implementing this alongside IGpuRenderPass.
type IDepthBiasRenderPass =
    abstract SetDepthBias : constantFactor: float32 * slopeFactor: float32 -> unit

// --- optional texture layer upload extension --------------------------------
// Backends opt in by implementing this alongside IGpuDevice.
// Callers must type-test for support; there is no implicit fallback.

/// Uploads a rectangle of texels to one layer of a texture.
/// Cube layers 0..5 are the faces +X, -X, +Y, -Y, +Z, -Z, in that order.
/// Device cube contract: cube regions never written must read as zero, and a
/// partial write must preserve previously written texels outside its rectangle.
type ITextureLayerWriter =
    /// `offset` is the byte offset in `data` of the first texel of the first row.
    /// `pitch` is the byte distance between the starts of consecutive rows.
    /// Neither needs any particular alignment, and the last row needs only its
    /// texel bytes, not a full pitch. `x`, `y`, `width` and `height` are in texels.
    /// See CubeRules.validWrite for the accepted cube writes.
    abstract WriteTextureLayer :
        texture: GpuTexture *
        layer: uint32 *
        data: byte[] *
        offset: uint64 *
        pitch: uint32 *
        x: uint32 *
        y: uint32 *
        width: uint32 *
        height: uint32 -> unit

#if !RBT
// --- optional zero-copy slice transfer & ownership-handoff extensions -------
// Backends opt in by implementing ISliceTransferDevice alongside IGpuDevice so
// Render/1 can pass ReadOnlyMemory<byte> wire slices straight to device uploads
// without allocating intermediate Array.sub copies.
type ISliceTransferDevice =
    abstract WriteBufferMemory : GpuBuffer * uint64 * System.ReadOnlyMemory<byte> -> unit
    abstract WriteTextureMemory : GpuTexture * System.ReadOnlyMemory<byte> * uint32 * uint32 * uint32 -> unit
    abstract WriteTextureLayerMemory :
        texture: GpuTexture *
        layer: uint32 *
        data: System.ReadOnlyMemory<byte> *
        offset: uint64 *
        pitch: uint32 *
        x: uint32 *
        y: uint32 *
        width: uint32 *
        height: uint32 -> unit
#else
/// Zero-copy slice transfer for freestanding RBT-OS (no ReadOnlyMemory/Span needed).
type ISliceTransferRbt =
    abstract WriteBufferSlice : GpuBuffer * dstOffset: uint64 * data: byte[] * srcOffset: int * srcLength: int -> unit
    abstract WriteTextureSlice : GpuTexture * data: byte[] * srcOffset: int * srcLength: int * rowStride: uint32 * width: uint32 * height: uint32 -> unit
    abstract WriteTextureLayerSlice :
        texture: GpuTexture *
        layer: uint32 *
        data: byte[] *
        srcOffset: int *
        srcLength: int *
        offset: uint64 *
        pitch: uint32 *
        x: uint32 *
        y: uint32 *
        width: uint32 *
        height: uint32 -> unit
#endif

/// Optional ownership-transfer writer implemented by Render/1 Client devices:
/// callers transfer ownership of an already-private/immutable byte[] without
/// paying an extra defensive Array.copy on upload.
type IOwnedGpuWriter =
    abstract WriteBufferOwned : GpuBuffer * uint64 * byte[] -> unit
    abstract WriteTextureOwned : GpuTexture * byte[] * uint32 * uint32 * uint32 -> unit

/// Validation predicates for the supported cube texture subset.
/// Not named Cube, which the TextureDimension.Cube case would shadow.
module CubeRules =

    /// Square, single-mip, six-layer RGBA8Unorm / BGRA8Unorm cube whose usage is
    /// exactly TextureBinding ||| CopyDst.
    let validTexture (d: TextureDescriptor) : bool =
        d.Dimension = TextureDimension.Cube
        && d.Width > 0u
        && d.Width = d.Height
        && d.DepthOrArrayLayers = 6u
        && d.MipLevelCount = 1u
        && (d.Format = TextureFormat.RGBA8Unorm || d.Format = TextureFormat.BGRA8Unorm)
        && d.Usage = (TextureUsage.TextureBinding ||| TextureUsage.CopyDst)

    /// View of the full cube, with no format override or the texture's own format.
    let validView (d: TextureDescriptor) (view: TextureViewDescriptor) : bool =
        validTexture d
        && view.BaseMipLevel = 0u
        && view.MipLevelCount = 1u
        && view.BaseArrayLayer = 0u
        && view.ArrayLayerCount = 6u
        && Option.forall (fun (format: TextureFormat) -> format = d.Format) view.Format

    /// Nearest or linear filtering, clamped on U, V and W, no comparison, and
    /// MaxAnisotropy in 0..1 (NaN is rejected).
    let validSampler (s: SamplerDescriptor) : bool =
        (s.MagFilter = FilterMode.Nearest || s.MagFilter = FilterMode.Linear)
        && (s.MinFilter = FilterMode.Nearest || s.MinFilter = FilterMode.Linear)
        && (s.MipmapFilter = FilterMode.Nearest || s.MipmapFilter = FilterMode.Linear)
        && s.AddressModeU = AddressMode.ClampToEdge
        && s.AddressModeV = AddressMode.ClampToEdge
        && s.AddressModeW = AddressMode.ClampToEdge
        && Option.isNone s.Compare
        && s.MaxAnisotropy >= 0.0f
        && s.MaxAnisotropy <= 1.0f

    /// Non-empty in-bounds write to one face whose source rows fit in the data.
    /// `dataLength`, `offset` and `pitch` are in bytes; see ITextureLayerWriter.
    let validWrite
        (d: TextureDescriptor)
        (layer: uint32)
        (dataLength: uint64)
        (offset: uint64)
        (pitch: uint32)
        (x: uint32)
        (y: uint32)
        (width: uint32)
        (height: uint32)
        : bool =
        // Each subtraction is guarded by the comparison before it.
        if not (validTexture d)
           || layer > 5u
           || width = 0u
           || height = 0u
           || x >= d.Width
           || width > d.Width - x
           || y >= d.Height
           || height > d.Height - y
           || offset > dataLength then
            false
        else
            let rowBytes = 4UL * uint64 width
            let pitchBytes = uint64 pitch
            // With rowBytes <= pitchBytes, the required size is at most
            // pitch * height, a product of two uint32s, so it fits in uint64.
            rowBytes <= pitchBytes
            && pitchBytes * uint64 (height - 1u) + rowBytes <= dataLength - offset
