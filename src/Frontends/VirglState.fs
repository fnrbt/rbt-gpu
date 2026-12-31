module internal Rbt.Gpu.Frontends.VirglState

// Decodes VirGL3D guest streams into immutable context state and a list of bounded
// draw operations. Nothing here touches the device, so a malformed stream has no effect.
//
// The wire layout is virglrenderer's virgl_protocol.h, as summarized in Backends/Virgl.fs.
// Fields that cannot affect single-sampled, unculled triangles are accepted; every other
// unsupported field rejects the stream.

open System
open Gpu.RbtCompat
open System.Collections.Generic
open System.Text
open Rbt.Gpu.Device

// --- limits -----------------------------------------------------------------

let MaxWords = 1048576
let MaxCommands = 65536
let MaxSubContexts = 16
/// Per sub-context.
let MaxObjects = 4096
/// Per sub-context.
let MaxShaders = 512
let MaxShaderText = 262144u
let MaxShaderTokens = 262144u
let MaxShaderUnits = 2097152
let MaxStreamShaderUnits = 8388608
/// Distinct pipelines one stream may use, and the size of the pipeline cache.
let MaxPipelines = 1024
let MaxVertexSlots = 16
let MaxVertexStride = 2048u
let MaxAttributeOffset = 2047u
let MaxViewportExtent = 16384f
let MaxViewportOffset = 32768f
/// Clears and draws (kept <= 2048 so every stream fits one gpu-worker VirGL batch without splitting).
let MaxOperations = 2048
/// Sampler slots of each of the vertex and fragment stages.
let StageSlots = 8
/// Slots are numbered by their set 0 binding: the fragment stage's, then the vertex stage's.
let SamplerSlots = 2 * StageSlots
/// Gallium's limits per stage, up to which Mesa unbinds slots that nothing here can bind.
let MaxShaderStage = 5u
let GalliumSamplers = 32
let GalliumShaderBuffers = 16
let GalliumShaderImages = 32
let MaxConstantIndex = 14u
let ConstantSlotCount = 15
let MaxColorAttachments = 4
let MaxSamples = 4u
let MaxTextureArrayLayers = 256u
/// Set 0 bindings of constant buffer 0 (legacy slot 0) and UBO slots 1..14.
let FragmentConstantBinding = 16
let VertexConstantBinding = 17
/// Highest set 0 binding index (cube samplers use 47..62, paired with texture slots 0..15).
let MaxBindingIndex = 62
/// Size of the largest constant/uniform buffer: 1024 float4 registers (16 KiB, GLES 3.0 minimum).
let MaxConstantBytes = 16384
/// Distinct constant blocks drawn with by one stream, each padded to ConstantAlignment.
let MaxStreamConstantBytes = 4194304
let ConstantAlignment = 256
/// Vertices drawn by one stream. A fan counts as the triangle list it expands to, and an
/// indexed draw as its indices.
let MaxVertices = 33554432UL
/// Candidate fragments of one stream: raised so multi-hundred-triangle draws on 960x600+ never trip.
let MaxPixels = 68719476736UL

// --- rejection --------------------------------------------------------------

exception Rejected of string

let reject reason : 'T = raise (Rejected reason)
let check condition reason = if not condition then reject reason
let accept (result: Result<'T, string>) : 'T =
    match result with
    | Ok value -> value
    | Error reason -> reject reason

// --- textures ---------------------------------------------------------------

// VIRGL_FORMAT_* of the supported textures, named in guest byte order. Device textures are
// always RGBA8: only transfers and readback convert. Those of X formats have alpha 1.
let FormatBgra8 = 1u
let FormatBgrx8 = 2u
let FormatRgba8 = 67u
let FormatRgbx8 = 134u

/// Whether blue is the first byte (4-byte BGRA/BGRX/sRGB).
let isBgr (format: uint32) =
    format = FormatBgra8 || format = FormatBgrx8 || format = 100u || format = 101u || format = 131u

/// Whether the fourth channel is X (forced opaque alpha = 1).
let isOpaque (format: uint32) =
    format = FormatBgrx8 || format = FormatRgbx8 || format = 101u || format = 230u || format = 308u

/// Whether this is a depth or depth/stencil format (only ever attachments).
let isDepthStencilFormat (format: uint32) =
    format = 16u || format = 18u || format = 20u || format = 21u || format = 126u

/// Bytes per texel of a supported VIRGL_FORMAT_*, or 0 if unsupported.
let formatBytesPerPixel (format: uint32) : uint32 =
    match format with
    | 64u | 74u | 177u | 181u -> 1u
    | 16u | 65u | 75u | 91u | 178u | 182u | 185u | 189u -> 2u
    | 1u | 2u | 3u | 4u | 8u | 18u | 20u | 21u | 28u | 67u | 68u | 77u | 92u
    | 100u | 101u | 104u | 121u | 124u | 125u | 131u | 134u
    | 180u | 184u | 186u | 190u | 193u | 197u | 230u | 253u | 308u -> 4u
    | 29u | 94u | 126u | 188u | 192u | 194u | 198u -> 8u
    | 31u | 196u | 200u -> 16u
    | _ -> 0u

let isTextureFormat (format: uint32) =
    not (isDepthStencilFormat format) && formatBytesPerPixel format <> 0u

let private BindDepthStencil = 1u
/// The whole bind mask of a buffer that can hold indices. It can hold vertices as well.
let private BindIndexBuffer = 32u
/// VIRGL_BIND_CONSTANT_BUFFER (UBO backing buffer).
let BindConstantBuffer = 64u
let BindStreamOutput = 0x400u
// VIRGL_BIND_* bits of a color texture. Only the first two have any effect here. The others
// are hints for what every texture allows: packed linear transfers, and presenting a target.
let BindRenderTarget = 2u
let BindSamplerView = 8u
let private BindDisplayTarget = 0x80u
let private BindScanout = 0x40000u
let private BindShared = 0x100000u
let private BindLinear = 0x400000u

let isTextureBind (bind: uint32) =
    let has bits = bind &&& bits <> 0u
    let known = BindRenderTarget ||| BindSamplerView ||| BindDisplayTarget ||| BindScanout ||| BindShared ||| BindLinear
    not (has (~~~known)) && has (BindRenderTarget ||| BindSamplerView)
    && (has BindRenderTarget || not (has (BindDisplayTarget ||| BindScanout)))

// --- state ------------------------------------------------------------------

[<RequireQualifiedAccess>]
type Storage =
    | Buffer of GpuBuffer
    | Target of GpuTexture * GpuTextureView

/// The least and greatest index in the bytes from FromByte up to but excluding ToByte of a
/// buffer, for one index size. Both are multiples of that size.
[<Struct>]
type IndexSummary = { FromByte: uint32; ToByte: uint32; Least: uint32; Greatest: uint32 }

/// What the executor knows of the indices in a buffer since it was last written.
type IndexCache =
    { /// The last range whose exact bounds were found: format, byte offset and count, then the
      /// minimum and maximum index there.
      mutable Last: struct (IndexFormat * uint64 * uint32 * uint32 * uint32) voption
      /// The last write, if it succeeded, as 16-bit indices: ascending intervals without gaps
      /// that cover every aligned index entirely within it. Empty if nothing is known.
      mutable Summaries16: IndexSummary[]
      /// The same write as 32-bit indices.
      mutable Summaries32: IndexSummary[]
      /// Local CPU shadow of the index buffer so bounds checks never round-trip ReadBuffer IPC.
      Shadow: byte[]
      /// Cached exact (least, greatest) per (format, offset, count) since the last write.
      Ranges: Dictionary<struct (IndexFormat * uint64 * uint32), struct (uint32 * uint32)> }

/// Compared by identity, so that a reused ID never revives an old reference.
/// Format is exactly what the guest gave. Peer contexts attach one Storage through separate
/// Resources with the same Attachments, which counts them; the last to go destroys it.
[<ReferenceEquality>]
type Resource =
    { Id: uint32; Target: uint32; Format: uint32; Bind: uint32
      Width: uint32; Height: uint32; Depth: uint32; ArraySize: uint32; NrSamples: uint32; Bytes: uint64
      Storage: Storage; Attachments: int ref
      /// Used by the executor only; decoding neither reads nor writes it. Shared by peer Resources of one Storage.
      Initialized: bool ref
      /// Present only for index buffers, and shared by the Resources of one Storage. Used by
      /// the executor only, like Initialized.
      IndexCache: IndexCache option
      /// CPU shadow of uploaded level-0 cube faces (length 6 for cubes, empty otherwise),
      /// used to service Mesa cube->cube copies (e.g. glGenerateMipmap reallocation).
      CubeFaces: byte[][] }

/// The depth/stencil attachment of an operation.
type DepthTarget = { Source: Resource; View: GpuTextureView }

/// Offset is in bytes, a multiple of the index size and within the buffer.
type IndexBinding = { Source: Resource; Buffer: GpuBuffer; Format: IndexFormat; Offset: uint64 }

/// A vertex shader has a kernel that keeps clip-space y and one that negates it.
/// Modules are created when first drawn with. Units is the cost that MaxShaderUnits limits.
/// Bit n of Bindings is set if the kernels need set 0 binding n. ConstantBytes[slot] is how much
/// of constant/UBO slot 0..14 they need, or zero.
[<ReferenceEquality>]
type Shader =
    { IsVertex: bool; Kernels: Gpu.Ir.Kernel[]; Units: int; Modules: GpuShaderModule voption[]
      Bindings: uint64; ConstantBytes: int[]; DynamicConstantSlots: uint32; LowerLeftFragCoord: bool }

/// The contents given by one SET_CONSTANT_BUFFER, never modified. Compared by identity.
[<ReferenceEquality>]
type Constants = { Bytes: byte[] }

/// Constant/UBO binding for one shader stage & slot (0..14).
[<RequireQualifiedAccess>]
type UniformBinding =
    | Inline of Constants
    | Buffer of Resource * GpuBuffer * offset: uint64 * length: uint64

[<Struct>]
type VertexElement =
    { Slot: int
      ElementOffset: uint32
      ElementFormat: VertexFormat
      Decode: Gpu.TgsiReader.VertexInputDecode
      StepMode: VertexStepMode }

[<RequireQualifiedAccess>]
[<Struct>]
type BorderClamp = { Mask: byte; R: float32; G: float32; B: float32; A: float32 }

type Object =
    | Blend of ColorWriteMask * BlendState option
    /// Whether the guest asked for the bottom edge rule, scissor test, backface culling, and CCW front face.
    | Rasterizer of bottomEdge: bool * scissor: bool * cull: CullMode * frontCcw: bool
    /// Depth test/write state, enabled stencil test, and whether the guest gave the back face its own state.
    | DepthStencilAlpha of depthWrite: bool * depthCompare: CompareFunction * stencil: StencilState option * twoSided: bool
    | Shader of Shader
    | VertexElements of VertexElement[]
    | SamplerView of Resource * GpuTexture * GpuTextureView * swizzle: uint32
    | SamplerState of SamplerDescriptor * BorderClamp
    | Surface of Resource * GpuTextureView
    | Query
    | StreamOutTarget

[<Struct>]
type VertexBinding = { Stride: uint32; Offset: uint32; Source: Resource; Buffer: GpuBuffer }

/// Kernel indexes the vertex shader's Kernels.
[<Struct>]
type Viewport = { X: float32; Y: float32; W: float32; H: float32; Near: float32; Far: float32; Kernel: int }

/// Bindings are object handles, or zero. Destroying an object clears its bindings, so
/// a nonzero one always names a live object of the right type. Arrays are never modified.
type State =
    { Objects: Map<uint32, Object>
      ObjectCount: int
      ShaderCount: int
      ShaderUnits: int
      Blend: uint32
      Rasterizer: uint32
      DepthStencilAlpha: uint32
      VertexShader: uint32
      FragmentShader: uint32
      VertexElements: uint32
      ColorSurfaces: uint32[]
      DepthSurface: uint32
      FrontStencilRef: byte
      BackStencilRef: byte
      /// SamplerSlots elements, indexed by set 0 binding.
      SamplerViews: uint32[]
      SamplerStates: uint32[]
      FragmentUniforms: UniformBinding voption[]
      VertexUniforms: UniformBinding voption[]
      Viewport: Viewport voption
      /// Minimum x and y, then exclusive maximum x and y, never less than the minimum. Not
      /// limited to any target.
      Scissor: struct (uint32 * uint32 * uint32 * uint32) voption
      VertexBuffers: VertexBinding voption[]
      IndexBuffer: IndexBinding voption }

let private emptyState =
    { Objects = Map.empty; ObjectCount = 0; ShaderCount = 0; ShaderUnits = 0
      Blend = 0u; Rasterizer = 0u; DepthStencilAlpha = 0u
      VertexShader = 0u; FragmentShader = 0u; VertexElements = 0u; ColorSurfaces = [||]
      DepthSurface = 0u; FrontStencilRef = 0uy; BackStencilRef = 0uy
      SamplerViews = Array.zeroCreate SamplerSlots; SamplerStates = Array.zeroCreate SamplerSlots
      FragmentUniforms = Array.create ConstantSlotCount ValueNone
      VertexUniforms = Array.create ConstantSlotCount ValueNone
      Viewport = ValueNone; Scissor = ValueNone; VertexBuffers = [||]; IndexBuffer = ValueNone }

/// Sub-contexts have separate objects and bindings but share resources. Zero always exists.
type Session = { Current: uint32; SubContexts: Map<uint32, State> }

let emptySession = { Current = 0u; SubContexts = Map.ofList [ 0u, emptyState ] }

/// A texture a draw samples, as bound when it was decoded, and its set 0 binding.
type Sample = { Binding: uint32; Texture: GpuTexture; View: GpuTextureView; Sampler: SamplerDescriptor }

/// One bound uniform buffer or inline constant block for a draw.
type BoundUniform = { Binding: uint32; Source: UniformBinding }

/// What a draw reads through set 0: exactly the bindings its pipeline needs.
type DrawBindings =
    { /// In ascending order of binding. None is the target's own texture.
      Samples: Sample[]
      /// In ascending order of set 0 binding (inline constants and UBOs CONST[0..14]).
      Uniforms: BoundUniform[] }

/// Everything a pipeline depends on. Compares shaders by identity and layouts by value.
type PipelineKey =
    { Vertex: Shader
      Kernel: int
      Fragment: Shader
      /// Effective component mappings by set 0 binding. Empty for ordinary RGBA samples.
      Swizzles: uint32[]
      /// Clamp-to-border overrides by set 0 binding. Empty when no sampler uses border clamp.
      Borders: BorderClamp[]
      /// Target height in pixels when Fragment uses FS_COORD_ORIGIN LOWER_LEFT with POSITION; 0 otherwise.
      FragCoordHeight: uint32
      /// Packed/scaled vertex attribute decodes by shader location. Empty when all inputs are Float/Unorm8x4.
      VertexDecodes: Gpu.TgsiReader.VertexInputDecode[]
      Layouts: VertexBufferLayout[]
      /// Number of bound MRT color attachments (1..4).
      TargetCount: int
      Mask: ColorWriteMask
      Blend: BlendState option
      /// Whether a depth/stencil buffer is attached, even if no test uses it.
      HasDepth: bool
      DepthWrite: bool
      DepthCompare: CompareFunction
      Cull: CullMode
      FrontFace: FrontFace
      /// The enabled stencil test. Its reference is dynamic: see DrawCall.StencilRef.
      Stencil: StencilState option
      /// Bit n is set if a shader needs set 0 binding n: combined images and samplers at 0..15,
      /// fragment constants/UBOs at 16 & 19..32, vertex constants/UBOs at 17 & 33..46.
      Bindings: uint64 }

/// Gallium maps each component of a filtered texel to R, G, B, A, zero or one.
/// A view does not change the stored texture, its uploads, or other views of it.
module Swizzle =
    open Gpu.Ir

    let identity = 0x688u
    let private selector (word: uint32) lane = int ((word >>> (3 * lane)) &&& 7u)

    let decode format word =
        check (word >>> 12 = 0u) "Invalid sampler view swizzle padding"
        for lane = 0 to 3 do
            check (selector word lane <= 5) "Invalid sampler view swizzle selector"
        // The alpha component in the device storage of an X format is already one.
        if isOpaque format && word = 0xA88u then identity else word

    let private needed (words: uint32[]) (kernel: Kernel) =
        words.Length <> 0 && kernel.Textures |> List.exists (fun t -> words[t.Binding] <> identity)

    /// Charge each variant once per distinct pipeline before making any device objects.
    let units (words: uint32[]) (kernel: Kernel) =
        if not (needed words kernel) then 0
        else
            let mutable cost = kernel.NextId
            let rec scan (blk: Block) =
                for instr in blk.Instrs do
                    cost <- cost + 1
                    match instr with
                    // The sample and four scalars need fresh IDs; Compose keeps the old ID.
                    | Instr.SampleTexture(_, _, slot, _) when words[slot] <> identity -> cost <- cost + 10
                    | Instr.SampleCubeWithSampler(_, _, slot, _, _) when words[slot] <> identity -> cost <- cost + 10
                    | Instr.If(_, t, e) -> scan t; scan e
                    | Instr.Loop b -> scan b
                    | _ -> ()
            scan kernel.Body
            cost

    /// Keeping each original result ID applies the view before any TGSI source swizzle or arithmetic.
    let specialize (words: uint32[]) (kernel: Kernel) =
        if not (needed words kernel) then kernel
        else
            let mutable next = kernel.NextId
            let rec mapBlock (blk: Block) : Block =
                let body = ResizeArray<Instr>()
                let value make =
                    let id = next
                    next <- id + 1
                    body.Add(make id)
                    id
                for instr in blk.Instrs do
                    match instr with
                    | Instr.SampleTexture(id, ty, slot, uv) when words[slot] <> identity ->
                        let sample = value (fun v -> Instr.SampleTexture(v, ty, slot, uv))
                        let channel i =
                            let source = selector words[slot] i
                            if source < 4 then value (fun v -> Instr.Extract(v, Scalar F32, sample, source))
                            else value (fun v -> Instr.Const(v, Scalar F32, CF32 (float32 (source - 4))))
                        body.Add(Instr.Compose(id, ty, List.init 4 channel))
                    | Instr.SampleCubeWithSampler(id, ty, slot, sb, dir) when words[slot] <> identity ->
                        let sample = value (fun v -> Instr.SampleCubeWithSampler(v, ty, slot, sb, dir))
                        let channel i =
                            let source = selector words[slot] i
                            if source < 4 then value (fun v -> Instr.Extract(v, Scalar F32, sample, source))
                            else value (fun v -> Instr.Const(v, Scalar F32, CF32 (float32 (source - 4))))
                        body.Add(Instr.Compose(id, ty, List.init 4 channel))
                    | Instr.If(c, t, e) -> body.Add(Instr.If(c, mapBlock t, mapBlock e))
                    | Instr.Loop b -> body.Add(Instr.Loop(mapBlock b))
                    | _ -> body.Add instr
                { Instrs = List.ofSeq body }
            let mapped = { kernel with Body = mapBlock kernel.Body; NextId = next }
            accept (Validate.kernel mapped)
            mapped

/// Emulates PIPE_TEX_WRAP_CLAMP_TO_BORDER in shader IR when a sampler uses border clamp on U or V.
module BorderClamp =
    open Gpu.Ir

    let none: BorderClamp = { Mask = 0uy; R = 0f; G = 0f; B = 0f; A = 0f }

    let private needed (borders: BorderClamp[]) (kernel: Kernel) =
        borders.Length <> 0 && kernel.Textures |> List.exists (fun t -> borders[t.Binding].Mask <> 0uy)

    let units (borders: BorderClamp[]) (kernel: Kernel) =
        if not (needed borders kernel) then 0
        else
            let mutable cost = kernel.NextId
            let rec scan (blk: Block) =
                for instr in blk.Instrs do
                    cost <- cost + 1
                    match instr with
                    | Instr.SampleTexture(_, _, slot, _) when borders[slot].Mask <> 0uy -> cost <- cost + 24
                    | Instr.If(_, t, e) -> scan t; scan e
                    | Instr.Loop b -> scan b
                    | _ -> ()
            scan kernel.Body
            cost

    let specialize (borders: BorderClamp[]) (kernel: Kernel) =
        if not (needed borders kernel) then kernel
        else
            let mutable next = kernel.NextId
            let rec mapBlock (blk: Block) : Block =
                let body = ResizeArray<Instr>()
                let value make =
                    let id = next
                    next <- id + 1
                    body.Add(make id)
                    id
                for instr in blk.Instrs do
                    match instr with
                    | Instr.SampleTexture(id, ty, slot, uv) when borders[slot].Mask <> 0uy ->
                        let b = borders[slot]
                        let zero = value (fun v -> Instr.Const(v, Scalar F32, CF32 0f))
                        let one = value (fun v -> Instr.Const(v, Scalar F32, CF32 1f))
                        let axisOob lane =
                            let c = value (fun v -> Instr.Extract(v, Scalar F32, uv, lane))
                            let lt = value (fun v -> Instr.Bin(v, Scalar Bool, BinOp.Lt, c, zero))
                            let gt = value (fun v -> Instr.Bin(v, Scalar Bool, BinOp.Gt, c, one))
                            value (fun v -> Instr.Bin(v, Scalar Bool, BinOp.Or, lt, gt))
                        let oob =
                            match b.Mask &&& 3uy with
                            | 1uy -> axisOob 0
                            | 2uy -> axisOob 1
                            | _ ->
                                let oU = axisOob 0
                                let oV = axisOob 1
                                value (fun v -> Instr.Bin(v, Scalar Bool, BinOp.Or, oU, oV))
                        let sample = value (fun v -> Instr.SampleTexture(v, ty, slot, uv))
                        let border = value (fun v -> Instr.Const(v, ty, CVec [ CF32 b.R; CF32 b.G; CF32 b.B; CF32 b.A ]))
                        body.Add(Instr.Select(id, ty, oob, border, sample))
                    | Instr.If(c, t, e) -> body.Add(Instr.If(c, mapBlock t, mapBlock e))
                    | Instr.Loop b -> body.Add(Instr.Loop(mapBlock b))
                    | _ -> body.Add instr
                { Instrs = List.ofSeq body }
            let mapped = { kernel with Body = mapBlock kernel.Body; NextId = next }
            accept (Validate.kernel mapped)
            mapped

/// Rewrites UPPER_LEFT Builtin.FragCoord into LOWER_LEFT (y' = height - y) for targets of a given height.
module FragCoord =
    open Gpu.Ir

    let units (height: uint32) (kernel: Kernel) =
        if height = 0u then 0
        else
            let mutable cost = kernel.NextId
            let rec scan (blk: Block) =
                for instr in blk.Instrs do
                    cost <- cost + 1
                    match instr with
                    | Instr.LoadBuiltin(_, _, Builtin.FragCoord) -> cost <- cost + 14
                    | Instr.If(_, t, e) -> scan t; scan e
                    | Instr.Loop b -> scan b
                    | _ -> ()
            scan kernel.Body
            cost

    let specialize (height: uint32) (kernel: Kernel) =
        if height = 0u then kernel
        else
            let mutable next = kernel.NextId
            let rec mapBlock (blk: Block) : Block =
                let body = ResizeArray<Instr>()
                let value make =
                    let id = next
                    next <- id + 1
                    body.Add(make id)
                    id
                for instr in blk.Instrs do
                    match instr with
                    | Instr.LoadBuiltin(id, ty, Builtin.FragCoord) ->
                        let raw = value (fun v -> Instr.LoadBuiltin(v, ty, Builtin.FragCoord))
                        let x = value (fun v -> Instr.Extract(v, Scalar F32, raw, 0))
                        let y = value (fun v -> Instr.Extract(v, Scalar F32, raw, 1))
                        let z = value (fun v -> Instr.Extract(v, Scalar F32, raw, 2))
                        let w = value (fun v -> Instr.Extract(v, Scalar F32, raw, 3))
                        let h = value (fun v -> Instr.Const(v, Scalar F32, CF32 (float32 height)))
                        let yFlipped = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Sub, h, y))
                        body.Add(Instr.Compose(id, ty, [ x; yFlipped; z; w ]))
                    | Instr.If(c, t, e) -> body.Add(Instr.If(c, mapBlock t, mapBlock e))
                    | Instr.Loop b -> body.Add(Instr.Loop(mapBlock b))
                    | _ -> body.Add instr
                { Instrs = List.ofSeq body }
            let mapped = { kernel with Body = mapBlock kernel.Body; NextId = next }
            accept (Validate.kernel mapped)
            mapped

/// Components that a vertex shader input of this format fetches.
let private vertexComponents format : int =
    match format with
    | VertexFormat.Float32 | VertexFormat.Int32 | VertexFormat.Uint32 -> 1
    | VertexFormat.Float32x2 | VertexFormat.Int32x2 | VertexFormat.Uint32x2 -> 2
    | VertexFormat.Float32x3 | VertexFormat.Int32x3 | VertexFormat.Uint32x3 -> 3
    | VertexFormat.Float32x4 | VertexFormat.Int32x4 | VertexFormat.Uint32x4 | VertexFormat.Unorm8x4 -> 4

/// The pipeline's vertex kernel with inputs specialized to its vertex formats, or Rejected.
/// Translates the kernel each time, so call this only to create a pipeline. The shader's own
/// kernels and modules are unaffected, and if every input is Float4/Unorm8x4, the result
/// is the shader's kernel itself.
let specializedVertex (key: PipelineKey) : Gpu.Ir.Kernel =
    let decodes = Array.create MaxVertexSlots Gpu.TgsiReader.VertexInputDecode.None
    for layout in key.Layouts do
        for attribute in layout.Attributes do
            let loc = int attribute.ShaderLocation
            if key.VertexDecodes.Length <> 0 && key.VertexDecodes[loc] <> Gpu.TgsiReader.VertexInputDecode.None then
                decodes[loc] <- key.VertexDecodes[loc]
            else
                decodes[loc] <- Gpu.TgsiReader.VertexInputDecode.Float(vertexComponents attribute.Format)
    accept (Gpu.TgsiReader.specializeVertexInputsDecoded key.Vertex.Kernels[key.Kernel] decodes)

type DrawCall =
    { Targets: GpuTextureView[]
      /// Present exactly if Pipeline.HasDepth.
      Depth: DepthTarget voption
      /// For both faces. Zero without a stencil test.
      StencilRef: byte
      Pipeline: PipelineKey
      Bindings: DrawBindings
      Area: Viewport
      /// Buffer and offset for each of the pipeline's layouts.
      Buffers: struct (GpuBuffer * uint64)[]
      /// X, y, width and height in target pixels: within the target and never empty.
      /// ValueNone if the scissor test is disabled.
      Scissor: struct (uint32 * uint32 * uint32 * uint32) voption
      /// Whether the vertices are a triangle fan, of Count - 2 triangles, instead of a list.
      /// If so, First is at most Int32.MaxValue, so it can be a base vertex.
      Fan: bool
      /// Whether the vertices are a triangle strip, of Count - 2 triangles, instead of a list.
      Strip: bool
      /// For an indexed list, never a fan: the index buffer, the base vertex added to each
      /// index, and the highest sum, at most Int32.MaxValue, whose attributes are all within
      /// their buffers. The Count indices are within the index buffer, but their values are
      /// unchecked: the executor must require every sum to be from zero to that limit.
      Index: struct (IndexBinding * int32 * uint32) voption
      /// Vertices, or indices if Index is present. At least 3, and a multiple of 3 for a list.
      Count: uint32
      /// Zero if Index is present, whose offset already locates the first index.
      First: uint32
      /// Number of instances to draw (>= 1).
      InstanceCount: uint32
      /// First instance ID.
      FirstInstance: uint32 }

/// Fast-path origin-aligned 1:1 copy between distinct RGBA8 textures.
type CopyTextureOp =
    { Src: Resource
      SrcTexture: GpuTexture
      SrcView: GpuTextureView
      Dst: Resource
      DstTexture: GpuTexture
      DstView: GpuTextureView
      Width: uint32
      Height: uint32 }

/// General color blit rendered through an internal textured quad pass.
/// Destination box is normalized so DstW > 0 and DstH > 0; flips live in SrcX0/SrcX1 and SrcY0/SrcY1.
type BlitOp =
    { Src: Resource
      SrcTexture: GpuTexture
      SrcView: GpuTextureView
      Dst: Resource
      DstTexture: GpuTexture
      DstView: GpuTextureView
      DstX: int
      DstY: int
      DstW: int
      DstH: int
      SrcX0: int
      SrcY0: int
      SrcX1: int
      SrcY1: int
      Mask: ColorWriteMask
      Linear: bool
      Scissor: struct (uint32 * uint32 * uint32 * uint32) voption
      AlphaBlend: bool
      ForceSrcAlphaOne: bool }

type CopyCubeFaceOp =
    { Src: Resource
      SrcFace: int
      Dst: Resource
      DstTexture: GpuTexture
      DstFace: int
      FlipY: bool }

[<RequireQualifiedAccess>]
type Operation =
    /// Color attachments, clear value, depth/stencil attachment, its clear depth and clear
    /// stencil. An aspect without a clear value keeps its contents. The depth/stencil
    /// attachment is present exactly if at least one of its aspects is cleared.
    | Clear of GpuTextureView[] * Color4 voption * DepthTarget voption * float32 voption * uint32 voption
    | Draw of DrawCall
    | CopyTexture of CopyTextureOp
    | Blit of BlitOp
    | CopyCubeFace of CopyCubeFaceOp

/// What a stream would execute.
type Staged() =
    /// Whether the last draw was scissored, so that the next one has to change that.
    let mutable scissored = false
    member val Operations = ResizeArray<Operation>()
    member val Pipelines = HashSet<PipelineKey>()
    /// Every color resource that Operations clear or draw to, never a depth/stencil one.
    member val Targets = HashSet<Resource>()
    member val Vertices = 0UL with get, set
    member val Pixels = 0UL with get, set
    member val ShaderUnits = 0 with get, set
    /// Every distinct constant block that Operations read, and their total padded size.
    member val Constants = HashSet<Constants>()
    member val ConstantBytes = 0 with get, set
    /// Textures of draws beyond the first of each, which count towards MaxOperations.
    member val ExtraSamples = 0 with get, set
    /// Index buffers, including those of fans, and scissor changes, which count towards
    /// MaxOperations.
    member val ExtraCommands = 0 with get, set

    member private this.AddConstants(binding: UniformBinding) =
        match binding with
        | UniformBinding.Inline block when this.Constants.Add block ->
            let padded = (block.Bytes.Length + ConstantAlignment - 1) / ConstantAlignment * ConstantAlignment
            this.ConstantBytes <- this.ConstantBytes + padded
            check (this.ConstantBytes <= MaxStreamConstantBytes) "Stream exceeds the constant buffer limit"
        | _ -> ()

    /// Targets are the color buffers, charged for even if only depth or stencil is cleared: a
    /// depth/stencil buffer has the same size. Layers is how many times the operation can
    /// cover the whole target.
    member this.Add(targets: Resource[], layers: uint32, operation: Operation) =
        let target = targets[0]
        match operation with
        | Operation.Draw call ->
            for u in call.Bindings.Uniforms do this.AddConstants u.Source
            this.ExtraSamples <- this.ExtraSamples + max 0 (call.Bindings.Samples.Length - 1)
            if call.Fan || call.Strip || call.Index.IsSome then this.ExtraCommands <- this.ExtraCommands + 1
            if call.Scissor.IsSome || scissored then this.ExtraCommands <- this.ExtraCommands + 1
            scissored <- call.Scissor.IsSome
        | Operation.Clear _ | Operation.CopyCubeFace _ -> ()
        | Operation.CopyTexture _ -> scissored <- false
        | Operation.Blit op ->
            if op.Scissor.IsSome || scissored then this.ExtraCommands <- this.ExtraCommands + 1
            scissored <- false
        // Targets have at most 2^24 pixels and draws fewer than 2^21 triangles, and
        // Pixels is within its limit before each addition, so this cannot wrap.
        this.Pixels <- this.Pixels + uint64 layers * uint64 target.Width * uint64 target.Height
        let used = this.Operations.Count + this.ExtraSamples + this.ExtraCommands
        check (used < MaxOperations && this.Pixels <= MaxPixels) "Stream exceeds the drawing limit"
        this.Operations.Add operation
        match operation with
        | Operation.Clear(_, ValueNone, _, _, _) | Operation.CopyCubeFace _ -> ()
        | _ -> for t in targets do this.Targets.Add t |> ignore

// --- packets ----------------------------------------------------------------

[<Struct>]
type private Packet =
    { Words: uint32[]; Start: int; Length: int }
    member p.Item with get (index: int) = p.Words[p.Start + index]
    member p.Exactly(length: int) = check (p.Length = length) "Invalid packet length"

let private float (word: uint32) : float32 =
    let value = uint32BitsToSingle word
    check (singleIsFinite value) "Value is not finite"
    value

/// The resource with this ID, which must exist now.
let find (resources: Dictionary<uint32, Resource>) (id: uint32) : Resource =
    match resources.TryGetValue id with
    | true, resource -> resource
    | _ -> reject "Unknown resource"

let private isLive (resources: Dictionary<uint32, Resource>) (resource: Resource) =
    match resources.TryGetValue resource.Id with
    | true, current -> obj.ReferenceEquals(current, resource)
    | _ -> false

// --- object creation --------------------------------------------------------

let private createBlend (p: Packet) =
    p.Exactly 11
    // Independent blending, logic operations, and alpha to coverage/one. Allow GL_DITHER (bit 2).
    check ((p[1] &&& ~~~4u) = 0u && p[2] < 16u) ("Unsupported blend state s0=" + string p[1])
    for i in 4 .. 10 do check (p[i] &&& 0x87FFFFFFu = 0u) "Independent blending is not supported"
    let word = p[3]
    check (word >>> 31 = 0u) "Unsupported blend state"
    // Function, source and destination factor, from the lowest bit up.
    let blendFactor (raw: uint32) : BlendFactor =
        match raw with
        | 1u -> BlendFactor.One
        | 2u -> BlendFactor.Src
        | 3u -> BlendFactor.SrcAlpha
        | 4u -> BlendFactor.DstAlpha
        | 5u -> BlendFactor.Dst
        | 0x11u -> BlendFactor.Zero
        | 0x12u -> BlendFactor.OneMinusSrc
        | 0x13u -> BlendFactor.OneMinusSrcAlpha
        | 0x14u -> BlendFactor.OneMinusDstAlpha
        | 0x15u -> BlendFactor.OneMinusDst
        | _ -> reject ("Unsupported blend factor " + string raw)
    let blendOp (raw: uint32) : BlendOperation =
        match raw with
        | 0u -> BlendOperation.Add
        | 1u -> BlendOperation.Subtract
        | 2u -> BlendOperation.ReverseSubtract
        | 3u -> BlendOperation.Min
        | 4u -> BlendOperation.Max
        | _ -> reject ("Unsupported blend function " + string raw)
    let blendComponent shift : BlendComponent =
        let op = blendOp ((word >>> shift) &&& 7u)
        let source = blendFactor ((word >>> (shift + 3)) &&& 0x1Fu)
        let dest = blendFactor ((word >>> (shift + 8)) &&& 0x1Fu)
        { SrcFactor = source; DstFactor = dest; Operation = op }
    let blend: BlendState option =
        if word &&& 1u = 0u then
            check (word &&& 0x07FFFFFEu = 0u) "Unsupported blend state"
            Option.None
        else Some { Color = blendComponent 1; Alpha = blendComponent 14 }
    Object.Blend(LanguagePrimitives.EnumOfValue<uint32, ColorWriteMask>(word >>> 27), blend)

let private createRasterizer (p: Packet) =
    p.Exactly 9
    let bits = List.fold (fun word bit -> word ||| (1u <<< bit)) 0u
    let required = bits [ 29 ] // half_pixel_center
    // Allow depth_clip, clip_halfz, flatshade_first, point sprite modes, cull_face (8..9),
    // scissor (14), front_ccw (15), line/poly smooth, poly_offset, multisample, clamp, point_size, line_last_pixel, bottom_edge.
    let allowed = bits [ 0; 1; 2; 4; 5; 6; 7; 8; 9; 14; 15; 16; 17; 18; 19; 20; 21; 24; 27; 28; 29; 30 ]
    let scissor, bottomEdge, frontCcwBit = bits [ 14 ], bits [ 30 ], bits [ 15 ]
    check ((p[1] &&& ~~~allowed) = 0u && (p[1] &&& required) = required) ("Unsupported rasterizer state s0=" + string p[1])
    check (p[3] = 0u && p[4] >>> 24 = 0u) ("Unsupported rasterizer state p3=" + string p[3] + " p4=" + string p[4])
    for i in [ 2; 5; 6; 7; 8 ] do float p[i] |> ignore
    let cull =
        match (p[1] >>> 8) &&& 3u with
        | 1u -> CullMode.Front
        | 2u -> CullMode.Back
        | _ -> CullMode.None
    Object.Rasterizer((p[1] &&& bottomEdge <> 0u), (p[1] &&& scissor <> 0u), cull, (p[1] &&& frontCcwBit <> 0u))

/// One face of the stencil state, whose fields have no invalid values. Bit 0 enables it.
let private stencilFace (word: uint32) : StencilFaceState =
    let operation shift =
        match (word >>> shift) &&& 7u with
        | 0u -> StencilOperation.Keep
        | 1u -> StencilOperation.Zero
        | 2u -> StencilOperation.Replace
        | 3u -> StencilOperation.IncrementClamp
        | 4u -> StencilOperation.DecrementClamp
        | 5u -> StencilOperation.IncrementWrap
        | 6u -> StencilOperation.DecrementWrap
        | _ -> StencilOperation.Invert
    let compare =
        match (word >>> 1) &&& 7u with
        | 0u -> CompareFunction.Never
        | 1u -> CompareFunction.Less
        | 2u -> CompareFunction.Equal
        | 3u -> CompareFunction.LessEqual
        | 4u -> CompareFunction.Greater
        | 5u -> CompareFunction.NotEqual
        | 6u -> CompareFunction.GreaterEqual
        | _ -> CompareFunction.Always
    { Compare = compare
      FailOp = operation 4
      DepthFailOp = operation 10
      PassOp = operation 7
      ReadMask = byte ((word >>> 13) &&& 0xFFu)
      WriteMask = byte ((word >>> 21) &&& 0xFFu) }

let private compareFunc (raw: uint32) : CompareFunction =
    match raw &&& 7u with
    | 0u -> CompareFunction.Never
    | 1u -> CompareFunction.Less
    | 2u -> CompareFunction.Equal
    | 3u -> CompareFunction.LessEqual
    | 4u -> CompareFunction.Greater
    | 5u -> CompareFunction.NotEqual
    | 6u -> CompareFunction.GreaterEqual
    | _ -> CompareFunction.Always

let private createDepthStencilAlpha (p: Packet) =
    p.Exactly 5
    // Depth test/write/func (bits 0..4); alpha test (bit 8) still rejected, stale alpha func (bits 9..11) allowed.
    check (p[1] &&& ~~~0xE1Fu = 0u) ("Unsupported depth/alpha state s0=" + string p[1])
    // Mesa leaves stale fields in a disabled face, but the reserved bits are always zero.
    for i in 2 .. 3 do check (p[i] >>> 29 = 0u) "Invalid stencil state"
    float p[4] |> ignore
    let depthEnabled = (p[1] &&& 1u) <> 0u
    let depthWrite = depthEnabled && ((p[1] &&& 2u) <> 0u)
    let depthCompare = if depthEnabled then compareFunc (p[1] >>> 2) else CompareFunction.Always
    let frontEnabled, backEnabled = (p[2] &&& 1u <> 0u), (p[3] &&& 1u <> 0u)
    check (frontEnabled || not backEnabled) "Stencil test of only the back face is not supported"
    let stencilOpt =
        if not frontEnabled then Option.None
        else
            let front = stencilFace p[2]
            let back = if backEnabled then stencilFace p[3] else front
            Some ({ Front = front; Back = back } : StencilState)
    Object.DepthStencilAlpha(depthWrite, depthCompare, stencilOpt, backEnabled)

/// The first sampler slot of the vertex or fragment stage.
let private firstSlot isVertex = if isVertex then StageSlots else 0

/// Mask of the set 0 bindings a kernel needs, all of which must be supported.
let private shaderBindings isVertex (constantBytes: int[]) (kernel: Gpu.Ir.Kernel) : uint64 =
    check kernel.Buffers.IsEmpty "Shader buffers are not supported"
    let mutable mask = 0UL
    for uniform in kernel.Uniforms do
        check (uniform.Set = 0) "Only set 0 uniforms are supported"
        let mutable matchedSlot = -1
        for slot in 0 .. ConstantSlotCount - 1 do
            if Gpu.TgsiReader.constantSlotBinding isVertex slot = uniform.Binding then
                matchedSlot <- slot
        check (matchedSlot >= 0) "Unsupported uniform binding slot"
        let sz = constantBytes[matchedSlot]
        check (sz >= 16 && sz <= MaxConstantBytes && sz % 16 = 0) "Invalid shader constant size"
        let bit = 1UL <<< uniform.Binding
        check (mask &&& bit = 0UL) "Duplicate shader uniform slot"
        mask <- mask ||| bit
    let first = firstSlot isVertex
    for texture in kernel.Textures do
        check (texture.Binding >= first && texture.Binding < first + StageSlots) "Unsupported shader texture slot"
        let bit = 1UL <<< texture.Binding
        check (mask &&& bit = 0UL) "Duplicate shader texture slot"
        mask <- mask ||| bit
    for (tb, sb) in Gpu.Ir.TextureOps.cubeSamples kernel do
        check (tb >= first && tb < first + StageSlots) "Unsupported shader cube texture slot"
        check (sb = 47 + tb) "Unsupported shader cube sampler slot"
        mask <- mask ||| (1UL <<< sb)
    mask

let private createShader (p: Packet) =
    check (p.Length > 5) "Invalid packet length"
    let stage, size = p[1], p[2]
    check (stage <= 1u) "Unsupported shader stage"
    // Bit 31 marks a continuation, so this also excludes those.
    check (size >= 2u && size <= MaxShaderText + 1u) "Invalid shader text length"
    let size = int size
    p.Exactly(5 + (size + 3) / 4)
    check (p[3] > 0u && p[3] <= MaxShaderTokens) "Invalid shader token count"
    check (p[4] = 0u) "Stream output is not supported"
    let chars = Array.zeroCreate<char> (size - 1)
    // The size includes the terminator. Mesa leaves the up to 3 bytes after it uninitialized,
    // so they are ignored.
    for i in 0 .. size - 1 do
        let c = (p[5 + i / 4] >>> (8 * (i % 4))) &&& 0xFFu
        if i < size - 1 then
            check (c > 0u && c < 128u) "Shader text is not ASCII"
            chars[i] <- char c
        else check (c = 0u) "Shader text is not terminated with a zero"
    let text = System.String(chars)
    let isVertex = (stage = 0u)
    let irStage = if isVertex then Gpu.Ir.Stage.Vertex else Gpu.Ir.Stage.Fragment
    let struct (kernel, constantBytes, lowerLeftFragCoord) =
        accept (Gpu.TgsiReader.readCountedWithUniformLayoutAndMetadata irStage p[3] text)
    let kernels = if isVertex then [| kernel; accept (Gpu.TgsiReader.readVertex true text) |] else [| kernel |]
    let bindings = shaderBindings isVertex constantBytes kernel
    for kernel in kernels do
        check (shaderBindings isVertex constantBytes kernel = bindings) "Shader variants need different bindings"
    let rec blockInstrs (blk: Gpu.Ir.Block) =
        let mutable n = 0
        for i in blk.Instrs do
            n <- n + 1
            match i with
            | Gpu.Ir.Instr.If(_, t, e) -> n <- n + blockInstrs t + blockInstrs e
            | Gpu.Ir.Instr.Loop b -> n <- n + blockInstrs b
            | _ -> ()
        n
    let mutable units = 0
    for kernel in kernels do units <- units + blockInstrs kernel.Body + kernel.NextId
    // Detect constant slots with dynamic (non-const) LoadUniformOffset so VirglDevice gets exact 4096-byte bindings.
    let mutable dynSlots = 0u
    let constInts = HashSet<Gpu.Ir.ValueId>()
    let rec scanDyn (blk: Gpu.Ir.Block) =
        for i in blk.Instrs do
            match i with
            | Gpu.Ir.Instr.Const(v, _, (Gpu.Ir.CI32 _ | Gpu.Ir.CU32 _)) -> constInts.Add v |> ignore
            | Gpu.Ir.Instr.LoadUniformOffset(_, _, 0, binding, offV) when not (constInts.Contains offV) ->
                let slot =
                    if binding = (if isVertex then VertexConstantBinding else FragmentConstantBinding) then 0
                    elif isVertex && binding >= 33 && binding <= 46 then binding - 32
                    elif not isVertex && binding >= 19 && binding <= 32 then binding - 18
                    else -1
                if slot >= 0 then dynSlots <- dynSlots ||| (1u <<< slot)
            | Gpu.Ir.Instr.If(_, t, e) -> scanDyn t; scanDyn e
            | Gpu.Ir.Instr.Loop b -> scanDyn b
            | _ -> ()
    scanDyn kernel.Body
    Object.Shader
        { IsVertex = isVertex; Kernels = kernels; Units = units; Modules = Array.create kernels.Length ValueNone
          Bindings = bindings; ConstantBytes = constantBytes; DynamicConstantSlots = dynSlots; LowerLeftFragCoord = lowerLeftFragCoord }

let private createVertexElements (p: Packet) =
    let count = (p.Length - 1) / 4
    check (p.Length = 1 + 4 * count && count <= MaxVertexSlots) "Invalid vertex element count"
    Object.VertexElements(
        Array.init count (fun i ->
            let at = 1 + 4 * i
            let offset, divisor, slot = p[at], p[at + 1], p[at + 2]
            check (offset <= MaxAttributeOffset && offset % 4u = 0u) "Invalid vertex element offset"
            let stepMode =
                match divisor with
                | 0u -> VertexStepMode.Vertex
                | 1u -> VertexStepMode.Instance
                | _ -> reject ("Unsupported vertex element divisor " + string divisor)
            check (slot < uint32 MaxVertexSlots) "Invalid vertex buffer index"
            let struct (format, decode) =
                match p[at + 3] with
                | 8u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U10_10_10_2 true)
                | 123u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U10_10_10_2 false)
                | 172u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S10_10_10_2 false)
                | 173u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S10_10_10_2 true)
                | 253u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U10_10_10_2Int)
                | 28u -> struct (VertexFormat.Float32, Gpu.TgsiReader.VertexInputDecode.Float 1)
                | 29u -> struct (VertexFormat.Float32x2, Gpu.TgsiReader.VertexInputDecode.Float 2)
                | 30u -> struct (VertexFormat.Float32x3, Gpu.TgsiReader.VertexInputDecode.Float 3)
                | 31u -> struct (VertexFormat.Float32x4, Gpu.TgsiReader.VertexInputDecode.Float 4)
                | 48u | 49u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U16x2 true)
                | 50u | 51u -> struct (VertexFormat.Uint32x2, Gpu.TgsiReader.VertexInputDecode.U16x4 true)
                | 52u | 53u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U16x2 false)
                | 54u | 55u -> struct (VertexFormat.Uint32x2, Gpu.TgsiReader.VertexInputDecode.U16x4 false)
                | 56u | 57u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S16x2 true)
                | 58u | 59u -> struct (VertexFormat.Int32x2, Gpu.TgsiReader.VertexInputDecode.S16x4 true)
                | 60u | 61u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S16x2 false)
                | 62u | 63u -> struct (VertexFormat.Int32x2, Gpu.TgsiReader.VertexInputDecode.S16x4 false)
                | 64u | 65u | 66u | 67u -> struct (VertexFormat.Unorm8x4, Gpu.TgsiReader.VertexInputDecode.Float 4)
                | 69u | 70u | 71u | 72u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U8x4Scaled)
                | 74u | 75u | 76u | 77u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S8x4 true)
                | 79u | 82u | 83u | 84u | 85u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S8x4 false)
                | 91u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.F16 1)
                | 92u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.F16 2)
                | 93u -> struct (VertexFormat.Uint32x2, Gpu.TgsiReader.VertexInputDecode.F16 3)
                | 94u -> struct (VertexFormat.Uint32x2, Gpu.TgsiReader.VertexInputDecode.F16 4)
                | 177u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U8Int 1)
                | 178u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U8Int 2)
                | 179u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U8Int 3)
                | 180u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U8Int 4)
                | 181u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S8Int 1)
                | 182u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S8Int 2)
                | 183u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S8Int 3)
                | 184u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S8Int 4)
                | 185u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U16Int 1)
                | 186u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.U16Int 2)
                | 187u -> struct (VertexFormat.Uint32x2, Gpu.TgsiReader.VertexInputDecode.U16Int 3)
                | 188u -> struct (VertexFormat.Uint32x2, Gpu.TgsiReader.VertexInputDecode.U16Int 4)
                | 189u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S16Int 1)
                | 190u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.S16Int 2)
                | 191u -> struct (VertexFormat.Int32x2, Gpu.TgsiReader.VertexInputDecode.S16Int 3)
                | 192u -> struct (VertexFormat.Int32x2, Gpu.TgsiReader.VertexInputDecode.S16Int 4)
                | 193u -> struct (VertexFormat.Uint32, Gpu.TgsiReader.VertexInputDecode.Uint 1)
                | 194u -> struct (VertexFormat.Uint32x2, Gpu.TgsiReader.VertexInputDecode.Uint 2)
                | 195u -> struct (VertexFormat.Uint32x3, Gpu.TgsiReader.VertexInputDecode.Uint 3)
                | 196u -> struct (VertexFormat.Uint32x4, Gpu.TgsiReader.VertexInputDecode.Uint 4)
                | 197u -> struct (VertexFormat.Int32, Gpu.TgsiReader.VertexInputDecode.Int 1)
                | 198u -> struct (VertexFormat.Int32x2, Gpu.TgsiReader.VertexInputDecode.Int 2)
                | 199u -> struct (VertexFormat.Int32x3, Gpu.TgsiReader.VertexInputDecode.Int 3)
                | 200u -> struct (VertexFormat.Int32x4, Gpu.TgsiReader.VertexInputDecode.Int 4)
                | bad -> reject ("Unsupported vertex format " + string bad)
            { Slot = int slot; ElementOffset = offset; ElementFormat = format; Decode = decode; StepMode = stepMode }))

let private createSamplerView (dummyDepthSample: unit -> struct (GpuTexture * GpuTextureView)) resources (p: Packet) =
    p.Exactly 6
    let resource = find resources p[1]
    // The top byte is the target: 2D (2), 3D (3), CUBE (4), 2D_ARRAY (7), or zero from older guests.
    let target = p[2] >>> 24
    let fmt = p[2] &&& 0xFFFFFFu
    let isDepth = isDepthStencilFormat resource.Format || isDepthStencilFormat fmt
    check ((isTextureFormat fmt || isDepth) && (target = 0u || target = 2u || target = 3u || target = 4u || target = 7u))
        "Unsupported sampler view format or target"
    let firstLayer = p[3] &&& 0xFFFFu
    let lastLayer = p[3] >>> 16
    check (firstLayer <= lastLayer && lastLayer < max 1u resource.ArraySize)
        ("Unsupported sampler view layers p3=" + string p[3])
    check ((p[4] &&& 0xFFu) <= 15u && (p[4] >>> 16) = 0u)
        ("Unsupported sampler view levels p4=" + string p[4])
    if isDepth then
        let struct (dTex, dView) = dummyDepthSample ()
        Object.SamplerView(resource, dTex, dView, Swizzle.identity)
    else
        let swizzle = Swizzle.decode fmt p[5]
        match resource.Storage with
        | Storage.Target(texture, view) -> Object.SamplerView(resource, texture, view, swizzle)
        | Storage.Buffer _ -> reject "Sampler view of a buffer"

let private createSamplerState (p: Packet) =
    p.Exactly 9
    let field shift mask = (p[1] >>> shift) &&& mask
    let addressMode mode =
        match mode with
        | 0u -> struct (AddressMode.Repeat, false)
        | 2u -> struct (AddressMode.ClampToEdge, false)
        | 3u -> struct (AddressMode.ClampToEdge, true)
        | 4u -> struct (AddressMode.MirrorRepeat, false)
        | _ -> reject ("Unsupported sampler wrap mode " + string mode)
    let filterMode mode =
        match mode with
        | 0u -> FilterMode.Nearest
        | 1u -> FilterMode.Linear
        | _ -> reject ("Unsupported sampler filter " + string mode)
    let struct (addrU, borderU) = addressMode (field 0 7u)
    let struct (addrV, borderV) = addressMode (field 3 7u)
    let minF = filterMode (field 9 3u)
    let mipRaw = field 11 3u
    check (mipRaw <= 2u) "Unsupported mipmap filter"
    let mipF = if mipRaw = 1u then FilterMode.Linear else FilterMode.Nearest
    let magF = filterMode (field 13 3u)
    check (field 15 1u = 0u) "Comparison samplers are not supported"
    check (field 20 0x3Fu <= 16u) "Anisotropic filtering is not supported"
    check (field 26 0x3Fu = 0u) "Unsupported sampler state"
    // LOD bias and range, then the border color.
    for i in 2 .. 4 do float p[i] |> ignore
    let br, bg, bb, ba = float p[5], float p[6], float p[7], float p[8]
    let borderMask = (if borderU then 1uy else 0uy) ||| (if borderV then 2uy else 0uy)
    let border =
        if borderMask = 0uy then BorderClamp.none
        else { Mask = borderMask; R = br; G = bg; B = bb; A = ba }
    Object.SamplerState(
        { AddressModeU = addrU
          AddressModeV = addrV
          AddressModeW = AddressMode.ClampToEdge
          MagFilter = magF
          MinFilter = minF
          MipmapFilter = mipF
          MaxAnisotropy = 1f
          Compare = Option.None },
        border)

let private createSurface resources (p: Packet) =
    p.Exactly 5
    let resource = find resources p[1]
    let renderable =
        if isDepthStencilFormat resource.Format then (resource.Bind &&& BindDepthStencil) <> 0u
        else resource.Bind &&& BindRenderTarget <> 0u
    check renderable "Resource cannot be rendered to"
    let firstLayer = p[4] &&& 0xFFFFu
    let lastLayer = p[4] >>> 16
    check ((p[2] = resource.Format || isTextureFormat p[2] || isDepthStencilFormat p[2])
           && p[3] <= 15u && firstLayer <= lastLayer && lastLayer < max 1u resource.ArraySize)
        "Unsupported surface format, level or layers"
    match resource.Storage with
    | Storage.Target(_, view) -> Object.Surface(resource, view)
    | Storage.Buffer _ -> reject "Surface of a buffer"

let private createMsaaSurface resources (p: Packet) =
    p.Exactly 6
    let resource = find resources p[1]
    let renderable =
        if isDepthStencilFormat resource.Format then (resource.Bind &&& BindDepthStencil) <> 0u
        else resource.Bind &&& BindRenderTarget <> 0u
    check renderable "Resource cannot be rendered to"
    let firstLayer = p[4] &&& 0xFFFFu
    let lastLayer = p[4] >>> 16
    let nrSamples = p[5]
    check ((p[2] = resource.Format || isTextureFormat p[2] || isDepthStencilFormat p[2])
           && p[3] <= 15u && firstLayer <= lastLayer && lastLayer < max 1u resource.ArraySize
           && nrSamples <= MaxSamples)
        "Unsupported MSAA surface format, layers or sample count"
    match resource.Storage with
    | Storage.Target(_, view) -> Object.Surface(resource, view)
    | Storage.Buffer _ -> reject "Surface of a buffer"

// --- commands ---------------------------------------------------------------

let private shaderUnits (value: Object) =
    match value with
    | Object.Shader shader -> shader.Units
    | _ -> 0

let private createObject dummyDepthSample resources (staged: Staged) (state: State) kind (p: Packet) =
    check (p.Length > 0) "Invalid packet length"
    let handle = p[0]
    check (handle <> 0u && not (state.Objects.ContainsKey handle)) "Object handle is zero or in use"
    check (state.ObjectCount < MaxObjects) "Too many objects"
    let created =
        match kind with
        | 1u -> createBlend p
        | 2u -> createRasterizer p
        | 3u -> createDepthStencilAlpha p
        | 4u ->
            check (state.ShaderCount < MaxShaders) "Too many shaders"
            createShader p
        | 5u -> createVertexElements p
        | 6u -> createSamplerView dummyDepthSample resources p
        | 7u -> createSamplerState p
        | 8u -> createSurface resources p
        | 9u -> Object.Query
        | 10u -> Object.StreamOutTarget
        | 11u -> createMsaaSurface resources p
        | _ -> reject ("Unsupported object type " + string kind)
    let units = shaderUnits created
    check (state.ShaderUnits + units <= MaxShaderUnits) "Shaders of the sub-context are too large"
    staged.ShaderUnits <- staged.ShaderUnits + units
    check (staged.ShaderUnits <= MaxStreamShaderUnits) "Stream creates too many large shaders"
    { state with
        Objects = state.Objects.Add(handle, created)
        ObjectCount = state.ObjectCount + 1
        ShaderCount = state.ShaderCount + (if kind = 4u then 1 else 0)
        ShaderUnits = state.ShaderUnits + units }

let private objectType (value: Object) =
    match value with
    | Object.Blend _ -> 1u
    | Object.Rasterizer _ -> 2u
    | Object.DepthStencilAlpha _ -> 3u
    | Object.Shader _ -> 4u
    | Object.VertexElements _ -> 5u
    | Object.SamplerView _ -> 6u
    | Object.SamplerState _ -> 7u
    | Object.Surface _ -> 8u
    | Object.Query -> 9u
    | Object.StreamOutTarget -> 10u

let private lookup (state: State) kind handle : Object =
    match Map.tryFind handle state.Objects with
    | Some value ->
        check (objectType value = kind) "Object has the wrong type"
        value
    | Option.None -> reject "Unknown or unbound object"

let private bindObject (state: State) kind (p: Packet) : State =
    p.Exactly 1
    let handle = p[0]
    check (kind = 1u || kind = 2u || kind = 3u || kind = 5u) "Object type cannot be bound"
    if handle <> 0u then lookup state kind handle |> ignore
    match kind with
    | 1u -> { state with Blend = handle }
    | 2u -> { state with Rasterizer = handle }
    | 3u -> { state with DepthStencilAlpha = handle }
    | _ -> { state with VertexElements = handle }

let private destroyObject (state: State) kind (p: Packet) : State =
    p.Exactly 1
    let handle = p[0]
    let lookupKind = if kind = 11u then 8u else kind
    let destroyed = lookup state lookupKind handle
    let unbind bound = if bound = handle then 0u else bound
    { state with
        Objects = state.Objects.Remove handle
        ObjectCount = state.ObjectCount - 1
        ShaderCount = state.ShaderCount - (if kind = 4u then 1 else 0)
        ShaderUnits = state.ShaderUnits - shaderUnits destroyed
        Blend = unbind state.Blend
        Rasterizer = unbind state.Rasterizer
        DepthStencilAlpha = unbind state.DepthStencilAlpha
        VertexShader = unbind state.VertexShader
        FragmentShader = unbind state.FragmentShader
        VertexElements = unbind state.VertexElements
        ColorSurfaces = Array.map unbind state.ColorSurfaces
        DepthSurface = unbind state.DepthSurface
        SamplerViews = Array.map unbind state.SamplerViews
        SamplerStates = Array.map unbind state.SamplerStates }

/// Check the shape of a command that binds slots: stage, first slot, then one or more
/// handles or zeros for consecutive slots of that stage, which has this many.
let private checkSlots slots (p: Packet) =
    check (p.Length >= 3) "Invalid packet length"
    check (p[1] < uint32 slots && p.Length - 2 <= slots - int p[1]) "Unsupported sampler slot"

/// A copy of the bound handles with those of the packet, which passed checkSlots, applied.
/// Those past the supported slots are skipped, so the caller must require them to be zero.
let private replaceSlots (bound: uint32[]) (p: Packet) : uint32[] =
    let replaced = Array.copy bound
    let start = int p[1]
    let first = firstSlot (p[0] = 0u) + start
    for i in 0 .. min (p.Length - 2) (StageSlots - start) - 1 do replaced[first + i] <- p[i + 2]
    replaced

let private setSamplerViews resources (state: State) (p: Packet) : State =
    checkSlots StageSlots p
    check (p[0] <= 1u) "Only vertex and fragment textures are supported"
    for i in 2 .. p.Length - 1 do
        if p[i] <> 0u then
            match lookup state 6u p[i] with
            | Object.SamplerView(resource, _, _, _) when isLive resources resource -> ()
            | _ -> reject "Sampler view of a destroyed resource"
    { state with SamplerViews = replaceSlots state.SamplerViews p }

let private bindSamplerStates (state: State) (p: Packet) : State =
    checkSlots GalliumSamplers p
    check (p[0] <= MaxShaderStage) "Invalid shader stage"
    // A range that reaches an unsupported slot or stage can only unbind.
    let bindable = p[0] <= 1u && int p[1] + p.Length - 2 <= StageSlots
    for i in 2 .. p.Length - 1 do
        if p[i] <> 0u then
            check bindable "Unsupported sampler stage or slot"
            lookup state 7u p[i] |> ignore
    // Nothing can be bound to the other stages, so unbinding them is complete.
    if p[0] <= 1u then { state with SamplerStates = replaceSlots state.SamplerStates p }
    else state

/// Stage and slot (0..14), then the contents as whole float4 registers, or nothing to unbind.
/// The values are raw bits: any float or integer is allowed.
let private setConstantBuffer (state: State) (p: Packet) : State =
    check (p.Length >= 2) "Invalid packet length"
    let count = p.Length - 2
    if p[0] <= 1u && p[1] <= MaxConstantIndex then
        check (count % 4 = 0 && count <= MaxConstantBytes / 4) "Invalid constant buffer size"
        let slot = int p[1]
        let binding: UniformBinding voption =
            if count = 0 then ValueNone
            else
                let bytes: byte[] = Array.zeroCreate (4 * count)
                for i in 0 .. count - 1 do
                    writeU32LE bytes (4 * i) p[2 + i]
                ValueSome (UniformBinding.Inline { Bytes = bytes })
        if p[0] = 0u then
            let arr = Array.copy state.VertexUniforms
            arr[slot] <- binding
            { state with VertexUniforms = arr }
        else
            let arr = Array.copy state.FragmentUniforms
            arr[slot] <- binding
            { state with FragmentUniforms = arr }
    else
        // Nothing can be bound to the other stages, so unbinding them is complete.
        check (count = 0 && p[0] <= MaxShaderStage && p[1] <= MaxConstantIndex) "Unsupported constant buffer stage or slot"
        state

/// VIRGL_CCMD_SET_UNIFORM_BUFFER (cmd 27): stage, slot (0..14), offset, length, resHandle.
let private setUniformBuffer resources (state: State) (p: Packet) : State =
    p.Exactly 5
    let stage, slot, offset, length, resId = p[0], p[1], p[2], p[3], p[4]
    check (stage <= MaxShaderStage && slot <= MaxConstantIndex) "Unsupported uniform buffer stage or slot"
    if stage > 1u then
        check (resId = 0u) "Unsupported uniform buffer stage"
        state
    else
        let binding: UniformBinding voption =
            if resId = 0u then ValueNone
            else
                let resource = find resources resId
                check (uint64 offset + uint64 length <= resource.Bytes && length > 0u) "Invalid uniform buffer range"
                match resource.Storage with
                | Storage.Buffer buffer -> ValueSome (UniformBinding.Buffer(resource, buffer, uint64 offset, uint64 length))
                | Storage.Target _ -> reject "Uniform buffer is a texture"
        if stage = 0u then
            let arr = Array.copy state.VertexUniforms
            arr[int slot] <- binding
            { state with VertexUniforms = arr }
        else
            let arr = Array.copy state.FragmentUniforms
            arr[int slot] <- binding
            { state with FragmentUniforms = arr }

let private bindShader (state: State) (p: Packet) =
    p.Exactly 2
    let handle, stage = p[0], p[1]
    if handle <> 0u then
        match lookup state 4u handle with
        | Object.Shader shader when stage = (if shader.IsVertex then 0u else 1u) -> ()
        | _ -> reject "Shader does not match the stage"
    match stage with
    | 0u -> { state with VertexShader = handle }
    | 1u -> { state with FragmentShader = handle }
    // Nothing can be bound to the remaining Gallium stages, so unbinding them is complete.
    | 2u | 3u | 4u | 5u -> state
    | _ -> reject "Invalid shader stage"

let private setViewport (state: State) (p: Packet) =
    p.Exactly 7
    check (p[0] = 0u) "Only one viewport is supported"
    let scaleX, scaleY, scaleZ = float p[1], float p[2], float p[3]
    let x, y, z = float p[4], float p[5], float p[6]
    let halfHeight = abs scaleY
    let viewport: Viewport =
        { X = x - scaleX; Y = y - halfHeight; W = 2f * scaleX; H = 2f * halfHeight
          Near = z - scaleZ; Far = z + scaleZ; Kernel = (if scaleY < 0f then 1 else 0) }
    let extent size = size >= 0f && size <= MaxViewportExtent
    let unit depth = depth >= 0f && depth <= 1f
    check (extent viewport.W && extent viewport.H) ("Unsupported viewport size w=" + formatFloat32 viewport.W + " h=" + formatFloat32 viewport.H)
    check (abs viewport.X <= MaxViewportOffset && abs viewport.Y <= MaxViewportOffset) "Unsupported viewport offset"
    check (unit viewport.Near && unit viewport.Far) "Invalid viewport depth range"
    { state with Viewport = ValueSome viewport }

/// First slot, then x in the low and y in the high half of the minimum and the maximum.
let private setScissor (state: State) (p: Packet) : State =
    p.Exactly 3
    check (p[0] = 0u) "Only one scissor rectangle is supported"
    let minX, minY = (p[1] &&& 0xFFFFu), (p[1] >>> 16)
    let maxX, maxY = (p[2] &&& 0xFFFFu), (p[2] >>> 16)
    check (maxX >= minX && maxY >= minY) "Invalid scissor rectangle"
    { state with Scissor = ValueSome(struct (minX, minY, maxX, maxY)) }

let private setFramebuffer resources (state: State) (p: Packet) =
    check (p.Length >= 2) "Invalid packet length"
    let nrCbufs = int p[0]
    check (nrCbufs <= MaxColorAttachments) "Too many color buffers"
    p.Exactly(2 + nrCbufs)
    let depthHandle = p[1]
    let colorHandles = Array.init nrCbufs (fun i -> p[2 + i])
    let surface handle : Resource =
        match lookup state 8u handle with
        | Object.Surface(resource, _) when isLive resources resource -> resource
        | _ -> reject "Surface of a destroyed resource"
    let liveColors = colorHandles |> Array.filter (fun h -> h <> 0u)
    if liveColors.Length = 0 then
        // Depth-only pass (e.g. shadow map): validate depth surface if present.
        if depthHandle <> 0u then
            let depth = surface depthHandle
            check (isDepthStencilFormat depth.Format) "Color surface bound as a depth buffer"
    else
        let firstColor = surface liveColors[0]
        check (not (isDepthStencilFormat firstColor.Format)) "Depth surface bound as a color buffer"
        for i in 1 .. liveColors.Length - 1 do
            let c = surface liveColors[i]
            check (not (isDepthStencilFormat c.Format)) "Depth surface bound as a color buffer"
            check (c.Width = firstColor.Width && c.Height = firstColor.Height) "MRT color buffers differ in size"
        if depthHandle <> 0u then
            let depth = surface depthHandle
            check (isDepthStencilFormat depth.Format) "Color surface bound as a depth buffer"
            for h in liveColors do
                let c = surface h
                check (not (obj.ReferenceEquals(c.Attachments, depth.Attachments))) "Color and depth buffers are the same resource"
            check (firstColor.Width = depth.Width && firstColor.Height = depth.Height) "Color and depth buffers differ in size"
    { state with ColorSurfaces = colorHandles; DepthSurface = depthHandle }

/// Front reference in the low byte, back in the next.
let private setStencilRef (state: State) (p: Packet) : State =
    p.Exactly 1
    check (p[0] <= 0xFFFFu) "Invalid stencil reference"
    { state with FrontStencilRef = byte (p[0] &&& 0xFFu); BackStencilRef = byte (p[0] >>> 8) }

let private setVertexBuffers resources (state: State) (p: Packet) =
    let count = p.Length / 3
    check (p.Length = 3 * count && count <= MaxVertexSlots) "Invalid vertex buffer count"
    let bindings =
        Array.init count (fun i ->
            let stride, offset, id = p[3 * i], p[3 * i + 1], p[3 * i + 2]
            if id = 0u then ValueNone
            else
                let resource = find resources id
                check (stride <= MaxVertexStride && stride % 4u = 0u) "Unsupported vertex stride"
                check (uint64 offset < resource.Bytes && offset % 4u = 0u) "Invalid vertex buffer offset"
                match resource.Storage with
                | Storage.Buffer buffer -> ValueSome { Stride = stride; Offset = offset; Source = resource; Buffer = buffer }
                | Storage.Target _ -> reject "Vertex buffer is a texture")
    { state with VertexBuffers = bindings }

/// Zero alone to unbind, or resource, index size and byte offset. The same resource may also
/// be bound as a vertex buffer.
let private setIndexBuffer resources (state: State) (p: Packet) : State =
    check (p.Length > 0) "Invalid packet length"
    if p[0] = 0u then
        p.Exactly 1
        { state with IndexBuffer = ValueNone }
    else
        p.Exactly 3
        let resource = find resources p[0]
        let size, offset = p[1], p[2]
        let format =
            match size with
            | 2u -> IndexFormat.Uint16
            | 4u -> IndexFormat.Uint32
            | _ -> reject "Unsupported index size"
        check ((resource.Bind &&& BindIndexBuffer) <> 0u) "Resource is not an index buffer"
        check (uint64 offset < resource.Bytes && offset % size = 0u) "Invalid index buffer offset"
        match resource.Storage with
        | Storage.Buffer buffer ->
            let binding: IndexBinding = { Source = resource; Buffer = buffer; Format = format; Offset = uint64 offset }
            { state with IndexBuffer = ValueSome binding }
        | Storage.Target _ -> reject "Index buffer is a texture"

let private colorTargets (state: State) : struct (Resource[] * GpuTextureView[]) =
    let live = state.ColorSurfaces |> Array.filter (fun h -> h <> 0u)
    check (live.Length > 0) "No color buffer is bound"
    let res = Array.zeroCreate<Resource> live.Length
    let views = Array.zeroCreate<GpuTextureView> live.Length
    for i in 0 .. live.Length - 1 do
        match lookup state 8u live[i] with
        | Object.Surface(resource, view) ->
            res[i] <- resource
            views[i] <- view
        | _ -> reject "No color buffer is bound"
    struct (res, views)

let private depthTarget (state: State) : DepthTarget voption =
    if state.DepthSurface = 0u then ValueNone
    else
        match lookup state 8u state.DepthSurface with
        | Object.Surface(resource, view) ->
            let target: DepthTarget = { Source = resource; View = view }
            ValueSome target
        | _ -> reject "No depth buffer is bound"

/// SET_FRAMEBUFFER_STATE_NO_ATTACH, which Mesa also sends after binding a color buffer.
/// Accepted only if it repeats that buffer's size or, with nothing attached, is all zero.
let private checkNoAttach (state: State) (p: Packet) =
    p.Exactly 2
    let noColors = state.ColorSurfaces |> Array.forall (fun h -> h = 0u)
    let reset = p[0] = 0u && p[1] = 0u && noColors && state.DepthSurface = 0u
    if not reset then
        let resource =
            if not noColors then
                let struct (rs, _) = colorTargets state
                rs[0]
            else
                match depthTarget state with
                | ValueSome d -> d.Source
                | ValueNone -> reject "No color or depth buffer is bound"
        check (p[0] &&& 0xFFFFu = resource.Width && p[0] >>> 16 = resource.Height) "Framebuffer size does not match the color buffer"
        check ((p[1] &&& 0xFFFFu) <= MaxTextureArrayLayers && (p[1] >>> 16) <= MaxSamples)
            "Unsupported framebuffer layers or samples"

let private clear (staged: Staged) (state: State) (p: Packet) =
    p.Exactly 8
    // PIPE_CLEAR_DEPTH (1), STENCIL (2), COLOR0..3 (4, 8, 16, 32).
    check (p[0] <> 0u && p[0] <= 0x3Fu) "Unsupported clear buffers"
    let clearsDepth, clearsStencil, clearsColor = (p[0] &&& 1u <> 0u), (p[0] &&& 2u <> 0u), (p[0] &&& 0x3Cu <> 0u)
    // Values are checked even for buffers that are not cleared.
    let channel i = mathFClamp (float p[i]) 0f 1f
    let color = { R = channel 1; G = channel 2; B = channel 3; A = channel 4 }
    let depth = uint64BitsToDouble (uint64 p[5] ||| (uint64 p[6] <<< 32))
    check (doubleIsFinite depth && p[7] <= 255u) "Invalid clear value"
    check (not clearsDepth || (depth >= 0.0 && depth <= 1.0)) "Invalid clear depth"
    let noColors = state.ColorSurfaces |> Array.forall (fun h -> h = 0u)
    if noColors then
        // Depth-only FBO clear (e.g. shadow map pass): skip gracefully if no color attachment.
        let target = depthTarget state
        check (target.IsSome) "No color or depth buffer is bound"
        let clearDepth: float32 voption = if clearsDepth then ValueSome(float32 depth) else ValueNone
        let clearStencil: uint32 voption = if clearsStencil then ValueSome p[7] else ValueNone
        staged.Add([| target.Value.Source |], 1u, Operation.Clear([||], ValueNone, target, clearDepth, clearStencil))
    else
        let struct (targets, views) = colorTargets state
        if targets |> Array.exists (fun r -> r.Target = 4u) then ()
        else
        let color = if isOpaque targets[0].Format then { color with A = 1f } else color
        let target = if clearsDepth || clearsStencil then depthTarget state else ValueNone
        check (target.IsSome || not (clearsDepth || clearsStencil)) "No depth buffer is bound"
        let clearColor: Color4 voption = if clearsColor then ValueSome color else ValueNone
        let clearDepth: float32 voption = if clearsDepth then ValueSome(float32 depth) else ValueNone
        let clearStencil: uint32 voption = if clearsStencil then ValueSome p[7] else ValueNone
        staged.Add(targets, 1u, Operation.Clear(views, clearColor, target, clearDepth, clearStencil))

let private vertexBytes format =
    match format with
    | VertexFormat.Float32 | VertexFormat.Int32 | VertexFormat.Uint32 | VertexFormat.Unorm8x4 -> 4UL
    | VertexFormat.Float32x2 | VertexFormat.Int32x2 | VertexFormat.Uint32x2 -> 8UL
    | VertexFormat.Float32x3 | VertexFormat.Int32x3 | VertexFormat.Uint32x3 -> 12UL
    | VertexFormat.Float32x4 | VertexFormat.Int32x4 | VertexFormat.Uint32x4 -> 16UL

/// The highest vertex, at most Int32.MaxValue, that every per-vertex attribute can be fetched for.
/// Per-instance layouts are bounds-checked separately against the draw's instance range.
/// Rejects the draw if there is none.
let private highestVertex (bindings: VertexBinding[]) (layouts: VertexBufferLayout[]) : uint32 =
    let mutable highest = uint64 Int32.MaxValue
    for i in 0 .. bindings.Length - 1 do
        if layouts[i].StepMode = VertexStepMode.Vertex then
            let bytes = bindings[i].Source.Bytes
            let stride = layouts[i].ArrayStride
            for attribute in layouts[i].Attributes do
                // Where the attribute of vertex zero ends. Every term is far below 2^64.
                let finish = uint64 bindings[i].Offset + attribute.Offset + vertexBytes attribute.Format
                check (finish <= bytes) "Draw exceeds a vertex buffer"
                // With a stride of zero, every vertex fetches the same bytes.
                if stride <> 0UL then highest <- min highest ((bytes - finish) / stride)
    uint32 highest

let private noBindings: DrawBindings = { Samples = [||]; Uniforms = [||] }

/// What the shaders read of the bound textures, samplers and constants/UBOs.
let private resolveBindings (dummyDepthSample: unit -> struct (GpuTexture * GpuTextureView)) (targets: Resource[]) (state: State) (vertex: Shader) (fragment: Shader) =
    let used = vertex.Bindings ||| fragment.Bindings
    let mutable swizzles = Array.empty<uint32>
    let mutable borders = Array.empty<BorderClamp>
    let sample slot : Sample =
        match lookup state 6u state.SamplerViews[slot], lookup state 7u state.SamplerStates[slot] with
        | Object.SamplerView(source, texture, view, swizzle), Object.SamplerState(sampler, border) ->
            let selfSample = targets |> Array.exists (fun t -> obj.ReferenceEquals(source, t))
            if selfSample then
                let struct (dTex, dView) = dummyDepthSample ()
                { Binding = uint32 slot; Texture = dTex; View = dView; Sampler = sampler }
            else
                if swizzle <> Swizzle.identity then
                    if swizzles.Length = 0 then swizzles <- Array.create SamplerSlots Swizzle.identity
                    swizzles[slot] <- swizzle
                if border.Mask <> 0uy then
                    if borders.Length = 0 then borders <- Array.create SamplerSlots BorderClamp.none
                    borders[slot] <- border
                { Binding = uint32 slot; Texture = texture; View = view; Sampler = sampler }
        | _ -> reject "No texture or sampler is bound"
    let collectUniforms (isVertex: bool) (shader: Shader) (boundArr: UniformBinding voption[]) =
        [| for slot in 0 .. ConstantSlotCount - 1 do
            let needed = shader.ConstantBytes[slot]
            if needed > 0 then
                let binding = uint32 (Gpu.TgsiReader.constantSlotBinding isVertex slot)
                let isDyn = (shader.DynamicConstantSlots &&& (1u <<< slot)) <> 0u
                match boundArr[slot] with
                | ValueSome (UniformBinding.Inline block as src) ->
                    let targetLen = max needed (if isDyn then 4096 else needed)
                    let src' =
                        if block.Bytes.Length < targetLen || (isDyn && block.Bytes.Length <> 4096) then
                            let padded = Array.zeroCreate<byte> targetLen
                            Array.blit block.Bytes 0 padded 0 (min targetLen block.Bytes.Length)
                            UniformBinding.Inline { Bytes = padded }
                        else src
                    yield { Binding = binding; Source = src' }
                | ValueSome (UniformBinding.Buffer(res, buf, off, len) as src) ->
                    let targetLen = uint64 (max needed (if isDyn then 4096 else needed))
                    let hasTailPad = (res.Bind &&& BindConstantBuffer) <> 0u
                    let effLen =
                        if isDyn then
                            if len > 4096UL then 4096UL
                            elif hasTailPad then 4096UL
                            else len
                        elif len < targetLen && hasTailPad && targetLen <= 4096UL then
                            targetLen
                        else len
                    check (effLen >= uint64 needed || isDyn) "Uniform buffer is too small for the shader"
                    let src' =
                        if effLen <> len then UniformBinding.Buffer(res, buf, off, effLen)
                        else src
                    yield { Binding = binding; Source = src' }
                | ValueNone -> reject "No constant or uniform buffer is bound" |]
    let bindings =
        if used = 0UL then noBindings
        else
            let samples =
                if used &&& ((1UL <<< SamplerSlots) - 1UL) = 0UL then noBindings.Samples
                else [| for slot in 0 .. SamplerSlots - 1 do if used &&& (1UL <<< slot) <> 0UL then sample slot |]
            let uniforms =
                Array.append (collectUniforms false fragment state.FragmentUniforms) (collectUniforms true vertex state.VertexUniforms)
                |> Array.sortBy (fun u -> u.Binding)
            { Samples = samples; Uniforms = uniforms }
    struct (bindings, swizzles, borders)

let private draw dummyDepthSample (staged: Staged) (state: State) (p: Packet) =
    p.Exactly 12
    // Silently skip points, lines, line loops, line strips, or depth-only FBO draws (e.g. shadow pass without color target).
    let noColors = state.ColorSurfaces |> Array.forall (fun h -> h = 0u)
    if p[2] <= 3u || noColors then ()
    else
    let first, count = p[0], p[1]
    let fan = (p[2] = 6u)
    let strip = (p[2] = 5u)
    let expanded = fan || strip
    check (expanded || p[2] = 4u) ("Only triangle lists, strips and fans are supported mode=" + string p[2])
    check (p[3] <= 1u) "Invalid indexed flag"
    let indexed = (p[3] = 1u)
    check (indexed || p[5] = 0u) "Base vertex without indices is not supported"
    // Accept primitive restart flag (p[7] <= 1u); Mesa sets fixed-index restart on ES 3.0.
    check (p[7] <= 1u) "Invalid primitive restart flag"
    let instanceCount, startInstance = p[4], p[6]
    check (uint64 startInstance + uint64 instanceCount <= 0x100000000UL) "Instance range overflow"
    // The index bounds are only hints, so nothing relies on them.
    check (p[9] <= p[10]) "Invalid index bounds"
    check (p[11] = 0u) "Drawing from stream output is not supported"
    check (uint64 first + uint64 count <= 0x100000000UL) "Draw range overflow"
    check (not expanded || indexed || first <= uint32 Int32.MaxValue) "First vertex of a fan/strip is too large"
    let triangles =
        if not expanded then count / 3u
        elif count < 3u then 0u
        else count - 2u
    let perInstanceVertices = if expanded then 3UL * uint64 triangles else uint64 count
    if instanceCount > 0u then
        check (perInstanceVertices <= (MaxVertices - staged.Vertices) / uint64 instanceCount) "Stream exceeds the vertex limit"
        staged.Vertices <- staged.Vertices + perInstanceVertices * uint64 instanceCount
    // The offset of the binding already includes the first index: Mesa sends both, and
    // virglrenderer ignores the one in the draw.
    let indices: IndexBinding voption =
        if not indexed then ValueNone
        else
            match state.IndexBuffer with
            | ValueSome binding ->
                let size =
                    match binding.Format with
                    | IndexFormat.Uint16 -> 2UL
                    | IndexFormat.Uint32 -> 4UL
                // The offset is below 2^32 and the size of the indices below 2^34.
                check (binding.Offset + uint64 count * size <= binding.Source.Bytes) "Draw exceeds the index buffer"
                ValueSome binding
            | ValueNone -> reject "No index buffer is bound"

    let struct (targets, views) = colorTargets state
    if targets |> Array.exists (fun r -> r.Target = 4u) then ()
    else
    let resource = targets[0]
    let struct (_bottomEdge, scissorEnabled, cullMode, frontCcw) =
        match lookup state 2u state.Rasterizer with
        | Object.Rasterizer(bottomEdge, scissor, cull, ccw) -> struct (bottomEdge, scissor, cull, ccw)
        | _ -> reject "No rasterizer state is bound"
    // Clamping both ends keeps their order, so the differences cannot wrap.
    let scissor: struct (uint32 * uint32 * uint32 * uint32) voption =
        if not scissorEnabled then ValueNone
        else
            match state.Scissor with
            | ValueSome(struct (minX, minY, maxX, maxY)) ->
                let x, y = min minX resource.Width, min minY resource.Height
                let right, bottom = min maxX resource.Width, min maxY resource.Height
                ValueSome(struct (x, y, right - x, bottom - y))
            | ValueNone -> reject "No scissor rectangle is set"
    let depth = depthTarget state
    let struct (depthWrite, depthCompare, stencil) =
        match lookup state 3u state.DepthStencilAlpha with
        | Object.DepthStencilAlpha(dw, dc, stencil, twoSided) ->
            check (stencil.IsNone || depth.IsSome) "Stencil test without a depth-stencil buffer"
            check (not twoSided || state.FrontStencilRef = state.BackStencilRef) "Different stencil references per face are not supported"
            let dwEff = dw && depth.IsSome
            let dcEff = if depth.IsSome then dc else CompareFunction.Always
            struct (dwEff, dcEff, stencil)
        | _ -> reject "No depth and stencil state is bound"
    let struct (mask, blend) =
        match lookup state 1u state.Blend with
        | Object.Blend(mask, blend) -> struct (mask, blend)
        | _ -> reject "No blend state is bound"
    // Keeps the alpha of an X format at one. Blending still uses the source alpha.
    let mask = if isOpaque resource.Format then mask &&& (ColorWriteMask.Red ||| ColorWriteMask.Green ||| ColorWriteMask.Blue) else mask
    let shader handle =
        match lookup state 4u handle with
        | Object.Shader shader -> shader
        | _ -> reject "No shader is bound"
    let vertex, fragment = shader state.VertexShader, shader state.FragmentShader
    let struct (drawBindings, swizzles, borders) = resolveBindings dummyDepthSample targets state vertex fragment
    let elements =
        match lookup state 5u state.VertexElements with
        | Object.VertexElements elements -> elements
        | _ -> reject "No vertex elements are bound"
    let viewport =
        match state.Viewport with
        | ValueSome viewport -> viewport
        | ValueNone -> reject "No viewport is set"
    // Do not reject when bottomEdge != (viewport.Kernel = 1): FBO/flipped renders vary edge rule freely.

    // Only what the shader reads is fetched. Buffers get consecutive pipeline slots.
    let attributes =
        vertex.Kernels[viewport.Kernel].Inputs
        |> List.toArray
        |> Array.map (fun input ->
            check (input.Index >= 0 && input.Index < elements.Length) "Shader input has no vertex element"
            check (input.Ty = Gpu.Ir.Ty.Vec(Gpu.Ir.ScalarTy.F32, 4)) "Unsupported shader input type"
            struct (input.Index, elements[input.Index]))
    let slots = attributes |> Array.map (fun (struct (_, element)) -> element.Slot) |> Array.distinct |> Array.sort
    let bindings =
        slots |> Array.map (fun slot ->
            if slot >= state.VertexBuffers.Length then reject "Missing vertex buffer"
            match state.VertexBuffers[slot] with
            | ValueSome binding -> binding
            | ValueNone -> reject "Missing vertex buffer")
    let layouts =
        arrayMap2 (fun slot (binding: VertexBinding) ->
            let matchedList = ResizeArray<struct (int * VertexElement)>()
            for (struct (location, element)) in attributes do
                if element.Slot = slot then matchedList.Add(struct (location, element))
            let matched = matchedList.ToArray()
            let stepMode = (let (struct (_, el)) = matched[0] in el.StepMode)
            for (struct (_, el)) in matched do
                check (el.StepMode = stepMode) "Mixed vertex and instance step modes on one buffer"
            let used =
                matched |> Array.map (fun (struct (location, element)) ->
                    ({ Format = element.ElementFormat; Offset = uint64 element.ElementOffset; ShaderLocation = uint32 location } : VertexAttribute))
            let layout: VertexBufferLayout =
                { ArrayStride = uint64 binding.Stride; StepMode = stepMode; Attributes = used }
            layout) slots bindings

    // As in GL, trailing vertices that do not complete a triangle are ignored.
    let count =
        if triangles = 0u then 0u
        elif expanded then count
        else 3u * triangles
    let index: struct (IndexBinding * int32 * uint32) voption =
        match indices with
        // The base vertex is signed.
        | ValueSome binding when count > 0u && instanceCount > 0u -> ValueSome(struct (binding, int32 p[5], highestVertex bindings layouts))
        | _ -> ValueNone
    if count > 0u && instanceCount > 0u then
        let lastInstance = uint64 startInstance + uint64 instanceCount - 1UL
        let lastVertex = uint64 first + uint64 count - 1UL
        arrayIter2 (fun (binding: VertexBinding) (layout: VertexBufferLayout) ->
            match layout.StepMode with
            | VertexStepMode.Instance ->
                for attribute in layout.Attributes do
                    let finish = uint64 binding.Offset + lastInstance * layout.ArrayStride + attribute.Offset + vertexBytes attribute.Format
                    check (finish <= binding.Source.Bytes) "Draw exceeds an instance vertex buffer"
            | VertexStepMode.Vertex when not indexed ->
                for attribute in layout.Attributes do
                    let finish = uint64 binding.Offset + lastVertex * layout.ArrayStride + attribute.Offset + vertexBytes attribute.Format
                    check (finish <= binding.Source.Bytes) "Draw exceeds a vertex buffer"
            | VertexStepMode.Vertex -> ()) bindings layouts
    let fragCoordHeight = if fragment.LowerLeftFragCoord then resource.Height else 0u
    let vertexDecodes =
        let hasPacked =
            attributes |> Array.exists (fun (struct (_, el)) ->
                match el.Decode with Gpu.TgsiReader.VertexInputDecode.Float _ -> false | _ -> true)
        if not hasPacked then Array.empty
        else
            let arr = Array.create MaxVertexSlots Gpu.TgsiReader.VertexInputDecode.None
            for (struct (loc, el)) in attributes do arr[loc] <- el.Decode
            arr
    // Kernel 1 negates clip Y to match host +halfH viewport, preserving guest screen-space winding.
    let frontFace = if frontCcw then FrontFace.CCW else FrontFace.CW
    let key: PipelineKey =
        { Vertex = vertex; Kernel = viewport.Kernel; Fragment = fragment; Layouts = layouts; Swizzles = swizzles
          Borders = borders
          FragCoordHeight = fragCoordHeight
          VertexDecodes = vertexDecodes
          TargetCount = views.Length
          Mask = mask; Blend = blend; HasDepth = depth.IsSome
          DepthWrite = depthWrite; DepthCompare = depthCompare
          Cull = cullMode; FrontFace = frontFace; Stencil = stencil
          Bindings = vertex.Bindings ||| fragment.Bindings }
    if staged.Pipelines.Add key then
        check (staged.Pipelines.Count <= MaxPipelines) "Stream uses too many pipelines"
        if swizzles.Length <> 0 || borders.Length <> 0 || fragCoordHeight <> 0u then
            let cost =
                Swizzle.units swizzles vertex.Kernels[viewport.Kernel]
                + Swizzle.units swizzles fragment.Kernels[0]
                + BorderClamp.units borders vertex.Kernels[viewport.Kernel]
                + BorderClamp.units borders fragment.Kernels[0]
                + FragCoord.units fragCoordHeight fragment.Kernels[0]
            staged.ShaderUnits <- staged.ShaderUnits + cost
            check (staged.ShaderUnits <= MaxStreamShaderUnits) "Stream creates too many large shaders"
        accept (Gpu.TgsiReader.link vertex.Kernels[viewport.Kernel] fragment.Kernels[0])
    let visible =
        viewport.W > 0f && viewport.H > 0f &&
        match scissor with
        | ValueSome(struct (_, _, width, height)) -> width > 0u && height > 0u
        | ValueNone -> true
    if count > 0u && instanceCount > 0u && visible then
        let totalTriangles = uint64 triangles * uint64 instanceCount
        check (totalTriangles <= uint64 UInt32.MaxValue) "Stream exceeds the drawing limit"
        let buffers = bindings |> Array.map (fun binding -> struct (binding.Buffer, uint64 binding.Offset))
        let call: DrawCall =
            { Targets = views; Depth = depth; StencilRef = (if stencil.IsSome then state.FrontStencilRef else 0uy)
              Pipeline = key; Bindings = drawBindings; Area = viewport; Buffers = buffers
              Scissor = scissor; Fan = fan; Strip = strip; Index = index; Count = count
              First = (if indexed then 0u else first)
              InstanceCount = instanceCount; FirstInstance = startInstance }
        staged.Add(targets, uint32 totalTriangles, Operation.Draw call)

/// VIRGL_CCMD_BLIT (21 payload words). Does not modify any guest context state.
let private blit resources (staged: Staged) (p: Packet) =
    p.Exactly 21
    let s0 = p[0]
    let mask = s0 &&& 0xFFu
    let filter = (s0 >>> 8) &&& 0x3u
    let scissorEnable = (s0 &&& (1u <<< 10)) <> 0u
    // Bit 11 is render_condition_enable; no conditional render query is ever active here.
    let alphaBlend = (s0 &&& (1u <<< 12)) <> 0u
    check ((s0 >>> 13) = 0u) "Unsupported blit flags"
    check (filter <= 1u) "Unsupported blit filter"
    check (mask <> 0u && (mask &&& ~~~0xFu) = 0u) "Unsupported blit mask"

    let dstRes = find resources p[3]
    let srcRes = find resources p[12]
    let dstLevel, dstFmt = p[4], p[5]
    let srcLevel, srcFmt = p[13], p[14]
    if dstRes.Target = 4u && srcRes.Target = 4u && not (isDepthStencilFormat dstRes.Format) && not (isDepthStencilFormat srcRes.Format) then
        // Preserve level-0 cube->cube copies (e.g. Mesa glGenerateMipmap reallocation).
        if dstLevel = 0u && srcLevel = 0u && dstRes.Width = srcRes.Width && dstRes.Height = srcRes.Height then
            let dz, dd = int32 p[8], int32 p[11]
            let sz, sd = int32 p[17], int32 p[20]
            let dw, dh = int32 p[9], int32 p[10]
            let sw, sh = int32 p[18], int32 p[19]
            let faces = min dd sd
            if faces > 0 && abs dw = int srcRes.Width && abs dh = int srcRes.Height && abs sw = int srcRes.Width && abs sh = int srcRes.Height then
                match dstRes.Storage with
                | Storage.Target(dstTex, _) ->
                    let flipY = (dh < 0) <> (sh < 0)
                    for f = 0 to faces - 1 do
                        let sf, df = sz + f, dz + f
                        if sf >= 0 && sf < 6 && df >= 0 && df < 6 then
                            staged.Add([| dstRes |], 1u, Operation.CopyCubeFace { Src = srcRes; SrcFace = sf; Dst = dstRes; DstTexture = dstTex; DstFace = df; FlipY = flipY })
                | _ -> ()
    elif isDepthStencilFormat dstRes.Format || isDepthStencilFormat srcRes.Format || dstRes.Target = 4u || srcRes.Target = 4u then ()
    elif dstLevel <> 0u || srcLevel <> 0u then ()
    else
    check (isTextureFormat dstFmt && isTextureFormat srcFmt) "Unsupported blit format"

    let textureOf (res: Resource) =
        match res.Storage with
        | Storage.Target(texture, view) -> struct (texture, view)
        | Storage.Buffer _ -> reject "Blit requires 2D textures"
    let struct (dstTex, dstView) = textureOf dstRes
    let struct (srcTex, srcView) = textureOf srcRes

    let dx, dy, dz = int32 p[6], int32 p[7], int32 p[8]
    let dw, dh, dd = int32 p[9], int32 p[10], int32 p[11]
    let sx, sy, sz = int32 p[15], int32 p[16], int32 p[17]
    let sw, sh, sd = int32 p[18], int32 p[19], int32 p[20]
    if dz <> 0 || sz <> 0 || dd <= 0 || sd <= 0 then ()
    else
    check (dw <> 0 && dh <> 0 && sw <> 0 && sh <> 0) "Blit box is empty"
    let checkBox (x: int32) (y: int32) (w: int32) (h: int32) (res: Resource) =
        let x0, x1 = int64 x, int64 x + int64 w
        let y0, y1 = int64 y, int64 y + int64 h
        check (min x0 x1 >= 0L && max x0 x1 <= int64 res.Width
               && min y0 y1 >= 0L && max y0 y1 <= int64 res.Height) "Blit box exceeds resource"
    checkBox dx dy dw dh dstRes
    checkBox sx sy sw sh srcRes

    let scissor: struct (uint32 * uint32 * uint32 * uint32) voption =
        if not scissorEnable then ValueNone
        else
            let minX, minY = (p[1] &&& 0xFFFFu), (p[1] >>> 16)
            let maxX, maxY = (p[2] &&& 0xFFFFu), (p[2] >>> 16)
            check (maxX >= minX && maxY >= minY) "Invalid blit scissor rectangle"
            let x, y = min minX dstRes.Width, min minY dstRes.Height
            let right, bottom = min maxX dstRes.Width, min maxY dstRes.Height
            ValueSome(struct (x, y, right - x, bottom - y))

    // Normalize destination to positive width/height; any flip is carried by src endpoints.
    let dstX, dstW, srcX0, srcX1 =
        if dw > 0 then dx, dw, sx, sx + sw else dx + dw, -dw, sx + sw, sx
    let dstY, dstH, srcY0, srcY1 =
        if dh > 0 then dy, dh, sy, sy + sh else dy + dh, -dh, sy + sh, sy

    let rawMask = LanguagePrimitives.EnumOfValue<uint32, ColorWriteMask>(mask &&& 0xFu)
    let effectiveMask = if isOpaque dstRes.Format then rawMask &&& (ColorWriteMask.Red ||| ColorWriteMask.Green ||| ColorWriteMask.Blue) else rawMask
    let forceSrcAlphaOne = isOpaque srcFmt && not (isOpaque srcRes.Format)

    let visible =
        effectiveMask <> ColorWriteMask.None
        && (match scissor with
            | ValueSome(struct (_, _, w, h)) -> w > 0u && h > 0u
            | ValueNone -> true)
    if visible then
        let scissorCoversDst =
            match scissor with
            | ValueNone -> true
            | ValueSome(struct (x, y, w, h)) -> x = 0u && y = 0u && w >= uint32 dstW && h >= uint32 dstH
        let sameStorage = obj.ReferenceEquals(srcRes.Attachments, dstRes.Attachments)
        let canFastCopy =
            not sameStorage
            && not alphaBlend
            && not forceSrcAlphaOne
            && scissorCoversDst
            && dstX = 0 && dstY = 0 && srcX0 = 0 && srcY0 = 0
            && srcX1 = dstW && srcY1 = dstH
            && rawMask = ColorWriteMask.All
            && (not (isOpaque dstRes.Format) || isOpaque srcRes.Format)
        if canFastCopy then
            let copy: CopyTextureOp =
                { Src = srcRes; SrcTexture = srcTex; SrcView = srcView
                  Dst = dstRes; DstTexture = dstTex; DstView = dstView
                  Width = uint32 dstW; Height = uint32 dstH }
            staged.Add([| dstRes |], 1u, Operation.CopyTexture copy)
        else
            let op: BlitOp =
                { Src = srcRes; SrcTexture = srcTex; SrcView = srcView
                  Dst = dstRes; DstTexture = dstTex; DstView = dstView
                  DstX = dstX; DstY = dstY; DstW = dstW; DstH = dstH
                  SrcX0 = srcX0; SrcY0 = srcY0; SrcX1 = srcX1; SrcY1 = srcY1
                  Mask = effectiveMask; Linear = (filter = 1u); Scissor = scissor
                  AlphaBlend = alphaBlend; ForceSrcAlphaOne = forceSrcAlphaOne }
            staged.Add([| dstRes |], 1u, Operation.Blit op)

/// VIRGL_CCMD_RESOURCE_COPY_REGION (13 payload words).
let private copyRegion resources (staged: Staged) (p: Packet) =
    p.Exactly 13
    let dstRes = find resources p[0]
    let dstLevel = p[1]
    let dx, dy, dz = int32 p[2], int32 p[3], int32 p[4]
    let srcRes = find resources p[5]
    let srcLevel = p[6]
    let sx, sy, sz = int32 p[7], int32 p[8], int32 p[9]
    let w, h, d = int32 p[10], int32 p[11], int32 p[12]
    if dstLevel <> 0u || srcLevel <> 0u || w <= 0 || h <= 0 || d <= 0 then ()
    else
        match dstRes.Storage, srcRes.Storage with
        | Storage.Target(dstTex, _), Storage.Target _
            when dstRes.Target = 4u && srcRes.Target = 4u
                 && not (isDepthStencilFormat dstRes.Format) && not (isDepthStencilFormat srcRes.Format) ->
            if dx = 0 && dy = 0 && sx = 0 && sy = 0
               && w = int srcRes.Width && h = int srcRes.Height
               && dstRes.Width = srcRes.Width && dstRes.Height = srcRes.Height then
                for f = 0 to d - 1 do
                    let sf, df = sz + f, dz + f
                    if sf >= 0 && sf < 6 && df >= 0 && df < 6 then
                        staged.Add([| dstRes |], 1u, Operation.CopyCubeFace { Src = srcRes; SrcFace = sf; Dst = dstRes; DstTexture = dstTex; DstFace = df; FlipY = false })
        | Storage.Target(dstTex, dstView), Storage.Target(srcTex, srcView)
            when not (isDepthStencilFormat dstRes.Format) && not (isDepthStencilFormat srcRes.Format)
                 && dstRes.Target <> 4u && srcRes.Target <> 4u ->
            if dz <> 0 || sz <> 0 then ()
            else
            check (dx >= 0 && dy >= 0 && int64 dx + int64 w <= int64 dstRes.Width && int64 dy + int64 h <= int64 dstRes.Height) "copy_region dst exceeds resource"
            check (sx >= 0 && sy >= 0 && int64 sx + int64 w <= int64 srcRes.Width && int64 sy + int64 h <= int64 srcRes.Height) "copy_region src exceeds resource"
            let sameStorage = obj.ReferenceEquals(srcRes.Attachments, dstRes.Attachments)
            let canFastCopy =
                not sameStorage && dx = 0 && dy = 0 && sx = 0 && sy = 0
                && (not (isOpaque dstRes.Format) || isOpaque srcRes.Format)
            if canFastCopy then
                let copy: CopyTextureOp =
                    { Src = srcRes; SrcTexture = srcTex; SrcView = srcView
                      Dst = dstRes; DstTexture = dstTex; DstView = dstView
                      Width = uint32 w; Height = uint32 h }
                staged.Add([| dstRes |], 1u, Operation.CopyTexture copy)
            else
                let mask = if isOpaque dstRes.Format then (ColorWriteMask.Red ||| ColorWriteMask.Green ||| ColorWriteMask.Blue) else ColorWriteMask.All
                let op: BlitOp =
                    { Src = srcRes; SrcTexture = srcTex; SrcView = srcView
                      Dst = dstRes; DstTexture = dstTex; DstView = dstView
                      DstX = dx; DstY = dy; DstW = w; DstH = h
                      SrcX0 = sx; SrcY0 = sy; SrcX1 = sx + w; SrcY1 = sy + h
                      Mask = mask; Linear = false; Scissor = ValueNone
                      AlphaBlend = false; ForceSrcAlphaOne = isOpaque srcRes.Format && not (isOpaque dstRes.Format) }
                staged.Add([| dstRes |], 1u, Operation.Blit op)
        | _ -> ()

/// Check that shaders can be used together. Linking early has no other effect.
let private linkShaders (state: State) (p: Packet) =
    p.Exactly 6
    // Vertex, fragment, geometry, tessellation control and evaluation, compute.
    for i in 2 .. 5 do check (p[i] = 0u) "Unsupported shader stage"
    let kernel isVertex handle =
        match lookup state 4u handle with
        | Object.Shader shader when shader.IsVertex = isVertex -> shader.Kernels[0]
        | _ -> reject "Shader does not match the stage"
    let vertex = if p[0] = 0u then ValueNone else ValueSome(kernel true p[0])
    let fragment = if p[1] = 0u then ValueNone else ValueSome(kernel false p[1])
    match vertex, fragment with
    | ValueSome vertex, ValueSome fragment -> accept (Gpu.TgsiReader.link vertex fragment)
    | _ -> ()

/// State that Mesa always sends, but that only features rejected elsewhere can observe.
let private checkInert command (p: Packet) =
    let floats count =
        p.Exactly count
        for i in 0 .. count - 1 do float p[i] |> ignore
    // Stage, first slot, then descriptors of this many words, all zero. As these can never
    // be bound, unbinding them is complete.
    let unbinds words slots least =
        check (p.Length >= 2 && (p.Length - 2) % words = 0) "Invalid packet length"
        let count = (p.Length - 2) / words
        check (count >= least && count <= slots) "Invalid shader resource count"
        check (p[0] <= MaxShaderStage) "Invalid shader stage"
        check (p[1] <= uint32 (slots - count)) "Invalid shader resource slot"
        for i in 2 .. p.Length - 1 do check (p[i] = 0u) "Shader buffers and images are not supported"
    match command with
    | 14u -> floats 4 // SET_BLEND_COLOR: no supported factor uses it
    | 19u | 20u | 21u -> check (p.Length >= 1) "Invalid query packet" // BEGIN/END/GET_QUERY_RESULT
    | 22u -> p.Exactly 32 // SET_POLYGON_STIPPLE: stippling is off
    | 24u -> // SET_SAMPLE_MASK: at least one sample must be enabled
        p.Exactly 1
        check (p[0] <> 0u) "Masking out all samples is not supported"
    | 25u -> check (p.Length >= 1) "Invalid streamout targets packet" // SET_STREAMOUT_TARGETS
    | 26u -> () // SET_DEBUG_FLAGS
    | 32u -> floats 6 // SET_TESS_STATE: there are no tessellation shaders
    | 33u -> // SET_MIN_SAMPLES: up to MaxSamples (4x MSAA)
        p.Exactly 1
        check (p[0] <= MaxSamples) "Sample count exceeds MaxSamples"
    | 34u -> unbinds 3 GalliumShaderBuffers 1 // SET_SHADER_BUFFERS
    | 35u -> unbinds 5 GalliumShaderImages 0 // SET_SHADER_IMAGES, which Mesa also sends empty
    | 36u -> p.Exactly 1 // MEMORY_BARRIER
    | 40u -> // SET_ATOMIC_BUFFERS: only unbinding
        let count = (p.Length - 1) / 3
        check (p.Length = 1 + 3 * count && count <= 32) "Invalid atomic buffer count"
        check (p[0] <= uint32 (32 - count)) "Invalid atomic buffer slot"
        for i in 1 .. p.Length - 1 do check (p[i] = 0u) "Atomic buffers are not supported"
    | _ -> reject ("Unsupported command " + string command)

// --- streams ----------------------------------------------------------------

let private changeSubContext (session: Session) command (p: Packet) =
    p.Exactly 1
    let id = p[0]
    let exists = session.SubContexts.ContainsKey id
    if command = 29u then
        check (not exists) "Sub-context already exists"
        check (session.SubContexts.Count < MaxSubContexts) "Too many sub-contexts"
        { session with SubContexts = session.SubContexts.Add(id, emptyState) }
    else
        check exists "Unknown sub-context"
        if command = 28u then { session with Current = id }
        else
            check (id <> 0u) "The default sub-context cannot be destroyed"
            { Current = (if session.Current = id then 0u else session.Current)
              SubContexts = session.SubContexts.Remove id }

let private step dummyDepthSample resources (staged: Staged) (state: State) command kind (p: Packet) : State =
    match command with
    | 1u -> createObject dummyDepthSample resources staged state kind p
    | 2u -> bindObject state kind p
    | 3u -> destroyObject state kind p
    | 4u -> setViewport state p
    | 5u -> setFramebuffer resources state p
    | 6u -> setVertexBuffers resources state p
    | 7u ->
        clear staged state p
        state
    | 8u ->
        draw dummyDepthSample staged state p
        state
    | 10u -> setSamplerViews resources state p
    | 11u -> setIndexBuffer resources state p
    | 12u -> setConstantBuffer state p
    | 13u -> setStencilRef state p
    | 15u -> setScissor state p
    | 16u ->
        blit resources staged p
        state
    | 17u ->
        copyRegion resources staged p
        state
    | 18u -> bindSamplerStates state p
    | 27u -> setUniformBuffer resources state p
    | 31u -> bindShader state p
    | 38u ->
        checkNoAttach state p
        state
    | 44u -> // END_TRANSFERS: there is no inline transfer queue, so nothing it could end
        p.Exactly 0
        state
    | 52u ->
        linkShaders state p
        state
    | _ ->
        checkInert command p
        state

/// Decode a whole stream, or raise Rejected. Returns the state to commit once the
/// staged operations have executed.
let decode (dummyDepthSample: unit -> struct (GpuTexture * GpuTextureView)) (resources: Dictionary<uint32, Resource>) (initial: Session) (words: uint32[]) : Session * Staged =
    check (not (isNull words) && words.Length <= MaxWords) "Missing or oversized command stream"
    let staged = Staged()
    let mutable session = initial
    let mutable at = 0
    let mutable commands = 0
    while at < words.Length do
        commands <- commands + 1
        check (commands <= MaxCommands) "Too many commands"
        let header = words[at]
        let kind = (header >>> 8) &&& 0xFFu
        let p = { Words = words; Start = at + 1; Length = int (header >>> 16) }
        check (p.Length <= words.Length - p.Start) "Truncated packet"
        let command = header &&& 0xFFu
        check (kind = 0u || (command >= 1u && command <= 3u)) "Unexpected object type"
        if command >= 28u && command <= 30u then session <- changeSubContext session command p
        else
            let state = session.SubContexts[session.Current]
            let next = step dummyDepthSample resources staged state command kind p
            if not (obj.ReferenceEquals(next, state)) then
                session <- { session with SubContexts = session.SubContexts.Add(session.Current, next) }
        at <- p.Start + p.Length
    session, staged

/// Drop every binding that reaches a resource, directly or through a surface or sampler view.
let unbindResource (resource: Resource) (session: Session) : Session =
    let unbind (state: State) =
        let surface handle =
            match Map.tryFind handle state.Objects with
            | Some (Object.Surface(target, _)) when obj.ReferenceEquals(target, resource) -> 0u
            | _ -> handle
        let sampled =
            state.SamplerViews |> Array.map (fun handle ->
                match Map.tryFind handle state.Objects with
                | Some (Object.SamplerView(source, _, _, _)) when obj.ReferenceEquals(source, resource) -> 0u
                | _ -> handle)
        let buffers =
            state.VertexBuffers |> Array.map (fun bound ->
                match bound with
                | ValueSome binding when obj.ReferenceEquals(binding.Source, resource) -> ValueNone
                | _ -> bound)
        let indices =
            match state.IndexBuffer with
            | ValueSome binding when obj.ReferenceEquals(binding.Source, resource) -> ValueNone
            | bound -> bound
        let unbindUniforms (arr: UniformBinding voption[]) =
            arr |> Array.map (fun bound ->
                match bound with
                | ValueSome (UniformBinding.Buffer(src, _, _, _)) when obj.ReferenceEquals(src, resource) -> ValueNone
                | _ -> bound)
        { state with
            ColorSurfaces = Array.map surface state.ColorSurfaces
            DepthSurface = surface state.DepthSurface
            SamplerViews = sampled
            VertexBuffers = buffers
            IndexBuffer = indices
            FragmentUniforms = unbindUniforms state.FragmentUniforms
            VertexUniforms = unbindUniforms state.VertexUniforms }
    { session with SubContexts = session.SubContexts |> Map.map (fun _ state -> unbind state) }

/// Every shader the session can still draw with.
let liveShaders (session: Session) : HashSet<Shader> =
    let live = HashSet<Shader>()
    for KeyValue(_, state) in session.SubContexts do
        for KeyValue(_, value) in state.Objects do
            match value with
            | Object.Shader shader -> live.Add shader |> ignore
            | _ -> ()
    live
