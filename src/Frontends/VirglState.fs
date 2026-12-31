module internal Rbt.Gpu.Frontends.VirglState

// Decodes VirGL3D guest streams into immutable context state and a list of bounded
// draw operations. Nothing here touches the device, so a malformed stream has no effect.
//
// The wire layout is virglrenderer's virgl_protocol.h, as summarized in Backends/Virgl.fs.
// Fields that cannot affect single-sampled, unculled triangles are accepted; every other
// unsupported field rejects the stream.

open System
open System.Buffers.Binary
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
let MaxShaderText = 65536u
let MaxShaderTokens = 65536u
/// Cost of the live shaders of one sub-context: IR instructions plus value IDs, summed
/// over their kernels. The largest shader TgsiReader accepts (256 MADs of negated, mixed
/// operands, about 20 instructions each) costs about 21000 with both vertex kernels.
let MaxShaderUnits = 32768
/// The same cost for every shader one stream creates, including those it destroys again
/// and the pipeline variants needed for non-identity sampler views.
/// Enough to replace all shaders of a full sub-context.
let MaxStreamShaderUnits = 65536
/// Distinct pipelines one stream may use, and the size of the pipeline cache.
let MaxPipelines = 256
let MaxVertexSlots = 16
let MaxVertexStride = 2048u
let MaxAttributeOffset = 2047u
let MaxViewportExtent = 16384f
let MaxViewportOffset = 32768f
/// Clears and draws. A stream is recorded as one command buffer, so this, the pixel
/// budget and MaxPipelines together stay within one Render batch. Each texture of a draw
/// beyond the first counts as another operation, since it can add an encoder command. So
/// do the index buffer of a fan or an indexed draw and each setting or resetting of the
/// scissor rectangle.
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
/// Set 0 bindings of constant buffer 0.
let FragmentConstantBinding = 16
let VertexConstantBinding = 17
/// Size of the largest constant buffer: 256 float4 registers.
let MaxConstantBytes = 4096
/// Distinct constant blocks drawn with by one stream, each padded to ConstantAlignment.
let MaxStreamConstantBytes = 4194304
let ConstantAlignment = 256
/// Vertices drawn by one stream. A fan counts as the triangle list it expands to, and an
/// indexed draw as its indices.
let MaxVertices = 4194304UL
/// Candidate fragments of one stream: the whole target for each clear and each triangle,
/// since any number of triangles can cover it.
let MaxPixels = 134217728UL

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
// always RGBA8: only transfers and readback use the guest's order. Those of X formats have
// an alpha of one at all times.
let FormatBgra8 = 1u
let FormatBgrx8 = 2u
let FormatRgba8 = 67u
let FormatRgbx8 = 134u

/// Whether blue is the first byte.
let isBgr (format: uint32) = format = FormatBgra8 || format = FormatBgrx8
/// Whether the fourth byte is X.
let isOpaque (format: uint32) = format = FormatBgrx8 || format = FormatRgbx8
let isTextureFormat (format: uint32) = format = FormatRgba8 || isBgr format || isOpaque format
/// Whether this is the packed 24-bit depth and 8-bit stencil format. Such resources are
/// only ever attachments, with exactly the depth/stencil bind bit.
let isDepthStencilFormat (format: uint32) = format = 20u

let private BindDepthStencil = 1u
/// The whole bind mask of a buffer that can hold indices. It can hold vertices as well.
let private BindIndexBuffer = 32u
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
      mutable Summaries32: IndexSummary[] }

/// Compared by identity, so that a reused ID never revives an old reference.
/// Format is exactly what the guest gave. Peer contexts attach one Storage through separate
/// Resources with the same Attachments, which counts them; the last to go destroys it.
[<ReferenceEquality>]
type Resource =
    { Id: uint32; Format: uint32; Bind: uint32; Width: uint32; Height: uint32; Bytes: uint64
      Storage: Storage; Attachments: int ref
      /// Used by the executor only; decoding neither reads nor writes it.
      mutable Initialized: bool
      /// Present only for index buffers, and shared by the Resources of one Storage. Used by
      /// the executor only, like Initialized.
      IndexCache: IndexCache option }

/// The depth/stencil attachment of an operation.
type DepthTarget = { Source: Resource; View: GpuTextureView }

/// Offset is in bytes, a multiple of the index size and within the buffer.
type IndexBinding = { Source: Resource; Buffer: GpuBuffer; Format: IndexFormat; Offset: uint64 }

/// A vertex shader has a kernel that keeps clip-space y and one that negates it.
/// Modules are created when first drawn with. Units is the cost that MaxShaderUnits limits.
/// Bit n of Bindings is set if the kernels need set 0 binding n. ConstantBytes is how much
/// of the stage's constant buffer they need, or zero.
[<ReferenceEquality>]
type Shader =
    { IsVertex: bool; Kernels: Gpu.Ir.Kernel[]; Units: int; Modules: GpuShaderModule voption[]
      Bindings: uint32; ConstantBytes: int }

/// The contents given by one SET_CONSTANT_BUFFER, never modified. Compared by identity.
[<ReferenceEquality>]
type Constants = { Bytes: byte[] }

[<Struct>]
type VertexElement = { Slot: int; ElementOffset: uint32; ElementFormat: VertexFormat }

[<RequireQualifiedAccess>]
type Object =
    | Blend of ColorWriteMask * BlendState option
    /// Whether the guest asked for the bottom edge rule, and for the scissor test.
    | Rasterizer of bottomEdge: bool * scissor: bool
    /// The enabled stencil test, and whether the guest gave the back face its own state. If
    /// not, the front state and reference apply to both faces.
    | DepthStencilAlpha of stencil: StencilState option * twoSided: bool
    | Shader of Shader
    | VertexElements of VertexElement[]
    | SamplerView of Resource * GpuTexture * GpuTextureView * swizzle: uint32
    | SamplerState of SamplerDescriptor
    | Surface of Resource * GpuTextureView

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
      ColorSurface: uint32
      DepthSurface: uint32
      FrontStencilRef: byte
      BackStencilRef: byte
      /// SamplerSlots elements, indexed by set 0 binding.
      SamplerViews: uint32[]
      SamplerStates: uint32[]
      FragmentConstants: Constants voption
      VertexConstants: Constants voption
      Viewport: Viewport voption
      /// Minimum x and y, then exclusive maximum x and y, never less than the minimum. Not
      /// limited to any target.
      Scissor: struct (uint32 * uint32 * uint32 * uint32) voption
      VertexBuffers: VertexBinding voption[]
      IndexBuffer: IndexBinding voption }

let private emptyState =
    { Objects = Map.empty; ObjectCount = 0; ShaderCount = 0; ShaderUnits = 0
      Blend = 0u; Rasterizer = 0u; DepthStencilAlpha = 0u
      VertexShader = 0u; FragmentShader = 0u; VertexElements = 0u; ColorSurface = 0u
      DepthSurface = 0u; FrontStencilRef = 0uy; BackStencilRef = 0uy
      SamplerViews = Array.zeroCreate SamplerSlots; SamplerStates = Array.zeroCreate SamplerSlots
      FragmentConstants = ValueNone; VertexConstants = ValueNone
      Viewport = ValueNone; Scissor = ValueNone; VertexBuffers = [||]; IndexBuffer = ValueNone }

/// Sub-contexts have separate objects and bindings but share resources. Zero always exists.
type Session = { Current: uint32; SubContexts: Map<uint32, State> }

let emptySession = { Current = 0u; SubContexts = Map.ofList [ 0u, emptyState ] }

/// A texture a draw samples, as bound when it was decoded, and its set 0 binding.
type Sample = { Binding: uint32; Texture: GpuTexture; View: GpuTextureView; Sampler: SamplerDescriptor }

/// What a draw reads through set 0: exactly the bindings its pipeline needs. Compares
/// samples by value and constants by identity.
type DrawBindings =
    { /// In ascending order of binding. None is the target's own texture.
      Samples: Sample[]
      Fragment: Constants voption
      Vertex: Constants voption }

/// Everything a pipeline depends on. Compares shaders by identity and layouts by value.
type PipelineKey =
    { Vertex: Shader
      Kernel: int
      Fragment: Shader
      /// Effective component mappings by set 0 binding. Empty for ordinary RGBA samples.
      Swizzles: uint32[]
      Layouts: VertexBufferLayout[]
      Mask: ColorWriteMask
      Blend: BlendState option
      /// Whether a depth/stencil buffer is attached, even if no test uses it.
      HasDepth: bool
      /// The enabled stencil test. Its reference is dynamic: see DrawCall.StencilRef.
      Stencil: StencilState option
      /// Bit n is set if a shader needs set 0 binding n: combined images and samplers at 0
      /// to 7 (fragment) and 8 to 15 (vertex), constants at 16 (fragment) and 17 (vertex).
      Bindings: uint32 }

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
            for instr in kernel.Body.Instrs do
                cost <- cost + 1
                match instr with
                // The sample and four scalars need fresh IDs; Compose keeps the old ID.
                | Instr.SampleTexture(_, _, slot, _) when words[slot] <> identity -> cost <- cost + 10
                | _ -> ()
            cost

    /// TgsiReader emits straight-line code with float4 samples. Keeping each original
    /// result ID applies the view before any TGSI source swizzle or arithmetic.
    let specialize (words: uint32[]) (kernel: Kernel) =
        if not (needed words kernel) then kernel
        else
            let body = ResizeArray<Instr>()
            let mutable next = kernel.NextId
            let value make =
                let id = next
                next <- id + 1
                body.Add(make id)
                id
            for instr in kernel.Body.Instrs do
                match instr with
                | Instr.SampleTexture(id, ty, slot, uv) when words[slot] <> identity ->
                    let sample = value (fun v -> Instr.SampleTexture(v, ty, slot, uv))
                    let channel i =
                        let source = selector words[slot] i
                        if source < 4 then value (fun v -> Instr.Extract(v, Scalar F32, sample, source))
                        else value (fun v -> Instr.Const(v, Scalar F32, CF32 (float32 (source - 4))))
                    body.Add(Instr.Compose(id, ty, List.init 4 channel))
                | _ -> body.Add instr
            let mapped = { kernel with Body = { Instrs = List.ofSeq body }; NextId = next }
            accept (Validate.kernel mapped)
            mapped

/// Float32 components that a vertex shader input of this format fetches.
let private vertexComponents format : int =
    match format with
    | VertexFormat.Float32 -> 1
    | VertexFormat.Float32x2 -> 2
    | VertexFormat.Float32x3 -> 3
    | VertexFormat.Float32x4 | VertexFormat.Unorm8x4 -> 4
    | _ -> reject "Unsupported vertex format"

/// The pipeline's vertex kernel with inputs as wide as its vertex formats, or Rejected.
/// Translates the kernel each time, so call this only to create a pipeline. The shader's own
/// kernels and modules are unaffected, and if every input has four components, the result
/// is the shader's kernel itself.
let specializedVertex (key: PipelineKey) : Gpu.Ir.Kernel =
    // Zero is not a valid width, so an input without an attribute is rejected.
    let widths: int[] = Array.zeroCreate MaxVertexSlots
    for layout in key.Layouts do
        for attribute in layout.Attributes do
            widths[int attribute.ShaderLocation] <- vertexComponents attribute.Format
    accept (Gpu.TgsiReader.specializeVertexInputs key.Vertex.Kernels[key.Kernel] widths)

type DrawCall =
    { Target: GpuTextureView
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
      /// For an indexed list, never a fan: the index buffer, the base vertex added to each
      /// index, and the highest sum, at most Int32.MaxValue, whose attributes are all within
      /// their buffers. The Count indices are within the index buffer, but their values are
      /// unchecked: the executor must require every sum to be from zero to that limit.
      Index: struct (IndexBinding * int32 * uint32) voption
      /// Vertices, or indices if Index is present. At least 3, and a multiple of 3 for a list.
      Count: uint32
      /// Zero if Index is present, whose offset already locates the first index.
      First: uint32 }

[<RequireQualifiedAccess>]
type Operation =
    /// Color attachment, its clear value, depth/stencil attachment, its clear depth and clear
    /// stencil. An aspect without a clear value keeps its contents. The depth/stencil
    /// attachment is present exactly if at least one of its aspects is cleared.
    | Clear of GpuTextureView * Color4 voption * DepthTarget voption * float32 voption * uint32 voption
    | Draw of DrawCall
    /// Full-RGBA color / MSAA resolve blit from src texture to dst texture.
    | BlitResolve of src: GpuTexture * srcView: GpuTextureView * dst: GpuTexture * dstView: GpuTextureView * width: uint32 * height: uint32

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

    member private this.AddConstants(constants: Constants voption) =
        match constants with
        | ValueSome block when this.Constants.Add block ->
            let padded = (block.Bytes.Length + ConstantAlignment - 1) / ConstantAlignment * ConstantAlignment
            this.ConstantBytes <- this.ConstantBytes + padded
            check (this.ConstantBytes <= MaxStreamConstantBytes) "Stream exceeds the constant buffer limit"
        | _ -> ()

    /// Target is the color buffer, charged for even if only depth or stencil is cleared: a
    /// depth/stencil buffer has the same size. Layers is how many times the operation can
    /// cover the whole target.
    member this.Add(target: Resource, layers: uint32, operation: Operation) =
        match operation with
        | Operation.Draw call ->
            this.AddConstants call.Bindings.Fragment
            this.AddConstants call.Bindings.Vertex
            this.ExtraSamples <- this.ExtraSamples + max 0 (call.Bindings.Samples.Length - 1)
            if call.Fan || call.Index.IsSome then this.ExtraCommands <- this.ExtraCommands + 1
            if call.Scissor.IsSome || scissored then this.ExtraCommands <- this.ExtraCommands + 1
            scissored <- call.Scissor.IsSome
        | Operation.Clear _ | Operation.BlitResolve _ -> ()
        // Targets have at most 2^24 pixels and draws fewer than 2^21 triangles, and
        // Pixels is within its limit before each addition, so this cannot wrap.
        this.Pixels <- this.Pixels + uint64 layers * uint64 target.Width * uint64 target.Height
        let used = this.Operations.Count + this.ExtraSamples + this.ExtraCommands
        check (used < MaxOperations && this.Pixels <= MaxPixels) "Stream exceeds the drawing limit"
        this.Operations.Add operation
        match operation with
        | Operation.Clear(_, ValueNone, _, _, _) -> ()
        | _ -> this.Targets.Add target |> ignore

// --- packets ----------------------------------------------------------------

[<Struct>]
type private Packet =
    { Words: uint32[]; Start: int; Length: int }
    member p.Item with get (index: int) = p.Words[p.Start + index]
    member p.Exactly(length: int) = check (p.Length = length) "Invalid packet length"

let private float (word: uint32) : float32 =
    let value = BitConverter.UInt32BitsToSingle word
    check (Single.IsFinite value) "Value is not finite"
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
    // Independent blending, logic operations, dithering and alpha to coverage or one.
    check (p[1] = 0u && p[2] < 16u) "Unsupported blend state"
    for i in 4 .. 10 do check (p[i] &&& 0x87FFFFFFu = 0u) "Independent blending is not supported"
    let word = p[3]
    check (word >>> 31 = 0u) "Unsupported blend state"
    // Function, source and destination factor, from the lowest bit up.
    let blendComponent shift : BlendComponent =
        check ((word >>> shift) &&& 7u = 0u) "Unsupported blend function"
        let source =
            match (word >>> (shift + 3)) &&& 0x1Fu with
            | 1u -> BlendFactor.One
            | 3u -> BlendFactor.SrcAlpha
            | _ -> reject "Unsupported source blend factor"
        check ((word >>> (shift + 8)) &&& 0x1Fu = 0x13u) "Unsupported destination blend factor"
        { SrcFactor = source; DstFactor = BlendFactor.OneMinusSrcAlpha; Operation = BlendOperation.Add }
    let blend: BlendState option =
        if word &&& 1u = 0u then
            check (word &&& 0x07FFFFFEu = 0u) "Unsupported blend state"
            Option.None
        else Some { Color = blendComponent 1; Alpha = blendComponent 14 }
    Object.Blend(LanguagePrimitives.EnumOfValue<uint32, ColorWriteMask>(word >>> 27), blend)

let private createRasterizer (p: Packet) =
    p.Exactly 9
    let bits = List.fold (fun word bit -> word ||| (1u <<< bit)) 0u
    let required = bits [ 1; 29 ] // depth_clip, half_pixel_center
    // flatshade_first, the point sprite modes, front_ccw, clamp_fragment_color (the target
    // clamps anyway), point_size_per_vertex and line_last_pixel.
    let ignored = bits [ 4; 6; 7; 15; 17; 24; 28 ]
    // The device has no option for bottom_edge_rule, so each draw checks it.
    let scissor, bottomEdge = bits [ 14 ], bits [ 30 ]
    check (p[1] &&& ~~~(ignored ||| scissor ||| bottomEdge) = required) "Unsupported rasterizer state"
    // The low bits are the line stipple pattern and factor, the rest user clip planes.
    check (p[3] = 0u && p[4] >>> 24 = 0u) "Unsupported rasterizer state"
    for i in [ 2; 5; 6; 7; 8 ] do float p[i] |> ignore
    Object.Rasterizer((p[1] &&& bottomEdge <> 0u), (p[1] &&& scissor <> 0u))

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

let private createDepthStencilAlpha (p: Packet) =
    p.Exactly 5
    // The write mask and function of a disabled test have no effect.
    check (p[1] &&& ~~~0xE1Eu = 0u) "Depth and alpha tests are not supported"
    // Mesa leaves stale fields in a disabled face, but the reserved bits are always zero.
    for i in 2 .. 3 do check (p[i] >>> 29 = 0u) "Invalid stencil state"
    float p[4] |> ignore
    let frontEnabled, backEnabled = (p[2] &&& 1u <> 0u), (p[3] &&& 1u <> 0u)
    check (frontEnabled || not backEnabled) "Stencil test of only the back face is not supported"
    if not frontEnabled then Object.DepthStencilAlpha(Option.None, false)
    else
        // Different faces would depend on the winding, which the rasterizer state ignores.
        let front = stencilFace p[2]
        check (not backEnabled || stencilFace p[3] = front) "Different stencil tests per face are not supported"
        let stencil: StencilState = { Front = front; Back = front }
        Object.DepthStencilAlpha(Some stencil, backEnabled)

/// The first sampler slot of the vertex or fragment stage.
let private firstSlot isVertex = if isVertex then StageSlots else 0

/// Mask of the set 0 bindings a kernel needs, all of which must be supported.
let private shaderBindings isVertex constantBytes (kernel: Gpu.Ir.Kernel) : uint32 =
    check kernel.Buffers.IsEmpty "Shader buffers are not supported"
    let constantBinding = if isVertex then VertexConstantBinding else FragmentConstantBinding
    let constants =
        match kernel.Uniforms with
        | [] ->
            check (constantBytes = 0) "Invalid shader constant size"
            0u
        | [ uniform ] when uniform.Set = 0 && uniform.Binding = constantBinding ->
            check (constantBytes >= 16 && constantBytes <= MaxConstantBytes && constantBytes % 16 = 0) "Invalid shader constant size"
            1u <<< constantBinding
        | _ -> reject "Only constant buffer 0 is supported"
    let first = firstSlot isVertex
    let mutable mask = constants
    for texture in kernel.Textures do
        check (texture.Binding >= first && texture.Binding < first + StageSlots) "Unsupported shader texture slot"
        let bit = 1u <<< texture.Binding
        check (mask &&& bit = 0u) "Duplicate shader texture slot"
        mask <- mask ||| bit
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
    let text = StringBuilder(size)
    // The size includes the terminator. Mesa leaves the up to 3 bytes after it uninitialized,
    // so they are ignored.
    for i in 0 .. size - 1 do
        let c = (p[5 + i / 4] >>> (8 * (i % 4))) &&& 0xFFu
        if i < size - 1 then
            check (c > 0u && c < 128u) "Shader text is not ASCII"
            text.Append(char c) |> ignore
        else check (c = 0u) "Shader text is not terminated with a zero"
    let text = text.ToString()
    let isVertex = (stage = 0u)
    let irStage = if isVertex then Gpu.Ir.Stage.Vertex else Gpu.Ir.Stage.Fragment
    let struct (kernel, constantBytes) = accept (Gpu.TgsiReader.readCountedWithLayout irStage p[3] text)
    let kernels = if isVertex then [| kernel; accept (Gpu.TgsiReader.readVertex true text) |] else [| kernel |]
    let bindings = shaderBindings isVertex constantBytes kernel
    for kernel in kernels do
        check (shaderBindings isVertex constantBytes kernel = bindings) "Shader variants need different bindings"
    // TgsiReader only produces straight-line code, so there are no nested blocks to count.
    let units = kernels |> Array.sumBy (fun kernel -> kernel.Body.Instrs.Length + kernel.NextId)
    Object.Shader
        { IsVertex = isVertex; Kernels = kernels; Units = units; Modules = Array.create kernels.Length ValueNone
          Bindings = bindings; ConstantBytes = constantBytes }

let private createVertexElements (p: Packet) =
    let count = (p.Length - 1) / 4
    check (p.Length = 1 + 4 * count && count <= MaxVertexSlots) "Invalid vertex element count"
    Object.VertexElements(
        Array.init count (fun i ->
            let at = 1 + 4 * i
            let offset, divisor, slot = p[at], p[at + 1], p[at + 2]
            check (offset <= MaxAttributeOffset && offset % 4u = 0u) "Invalid vertex element offset"
            check (divisor = 0u) "Instanced vertex elements are not supported"
            check (slot < uint32 MaxVertexSlots) "Invalid vertex buffer index"
            let format =
                match p[at + 3] with
                | 28u -> VertexFormat.Float32
                | 29u -> VertexFormat.Float32x2
                | 30u -> VertexFormat.Float32x3
                | 31u -> VertexFormat.Float32x4
                | 67u -> VertexFormat.Unorm8x4
                | _ -> reject "Unsupported vertex format"
            { Slot = int slot; ElementOffset = offset; ElementFormat = format }))

let private createSamplerView resources (p: Packet) =
    p.Exactly 6
    let resource = find resources p[1]
    check (resource.Bind &&& BindSamplerView <> 0u && not (isDepthStencilFormat resource.Format)) "Resource cannot be sampled"
    // The top byte is the target: 2D, or zero from older guests, which means the resource's.
    // The rest is the format, which cannot be reinterpreted.
    check (p[2] = resource.Format || p[2] = (resource.Format ||| (2u <<< 24))) "Unsupported sampler view format or target"
    check (p[3] = 0u && p[4] = 0u) "Unsupported sampler view layers or levels"
    let swizzle = Swizzle.decode resource.Format p[5]
    match resource.Storage with
    | Storage.Target(texture, view) -> Object.SamplerView(resource, texture, view, swizzle)
    | Storage.Buffer _ -> reject "Sampler view of a buffer"

let private createSamplerState (p: Packet) =
    p.Exactly 9
    let field shift mask = (p[1] >>> shift) &&& mask
    check (field 0 7u = 2u && field 3 7u = 2u) "Only clamping to the edge is supported"
    // Accepted because they have no effect here: the R wrap mode (bits 6 to 8, every value
    // is a standard mode), the comparison function (16 to 18) while comparison is off, and
    // seamless cube maps (19).
    check (field 9 3u = 0u && field 13 3u = 0u) "Only nearest filtering is supported"
    check (field 11 3u = 2u) "Mipmapping is not supported"
    check (field 15 1u = 0u) "Comparison samplers are not supported"
    check (field 20 0x3Fu <= 1u) "Anisotropic filtering is not supported"
    check (field 26 0x3Fu = 0u) "Unsupported sampler state"
    // LOD bias and range, then the border color. None matters with one level, equal
    // filters and no border, but they still have to be numbers.
    for i in 2 .. 8 do float p[i] |> ignore
    Object.SamplerState
        { AddressModeU = AddressMode.ClampToEdge
          AddressModeV = AddressMode.ClampToEdge
          AddressModeW = AddressMode.ClampToEdge
          MagFilter = FilterMode.Nearest
          MinFilter = FilterMode.Nearest
          MipmapFilter = FilterMode.Nearest
          MaxAnisotropy = 1f
          Compare = Option.None }

let private createSurface resources (p: Packet) =
    p.Exactly 5
    let resource = find resources p[1]
    let renderable =
        if isDepthStencilFormat resource.Format then resource.Bind = BindDepthStencil
        else resource.Bind &&& BindRenderTarget <> 0u
    check renderable "Resource cannot be rendered to"
    check (p[2] = resource.Format && p[3] = 0u && p[4] = 0u) "Unsupported surface format, level or layers"
    match resource.Storage with
    | Storage.Target(_, view) -> Object.Surface(resource, view)
    | Storage.Buffer _ -> reject "Surface of a buffer"

// --- commands ---------------------------------------------------------------

let private shaderUnits (value: Object) =
    match value with
    | Object.Shader shader -> shader.Units
    | _ -> 0

let private createObject resources (staged: Staged) (state: State) kind (p: Packet) =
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
        | 6u -> createSamplerView resources p
        | 7u -> createSamplerState p
        | 8u -> createSurface resources p
        | _ -> reject "Unsupported object type"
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

let private lookup (state: State) kind handle : Object =
    match state.Objects.TryGetValue handle with
    | true, value ->
        check (objectType value = kind) "Object has the wrong type"
        value
    | _ -> reject "Unknown or unbound object"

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
    let destroyed = lookup state kind handle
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
        ColorSurface = unbind state.ColorSurface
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

/// Stage and slot, then the contents as whole float4 registers, or nothing to unbind.
/// The values are raw bits: any float is allowed.
let private setConstantBuffer (state: State) (p: Packet) : State =
    check (p.Length >= 2) "Invalid packet length"
    let count = p.Length - 2
    if p[0] <= 1u && p[1] = 0u then
        check (count % 4 = 0 && count <= MaxConstantBytes / 4) "Invalid constant buffer size"
        let constants: Constants voption =
            if count = 0 then ValueNone
            else
                let bytes: byte[] = Array.zeroCreate (4 * count)
                for i in 0 .. count - 1 do
                    BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(bytes, 4 * i, 4), p[2 + i])
                ValueSome { Bytes = bytes }
        if p[0] = 0u then { state with VertexConstants = constants }
        else { state with FragmentConstants = constants }
    else
        // Nothing can be bound to the other stages and slots, so unbinding them is complete.
        check (count = 0 && p[0] <= MaxShaderStage && p[1] <= MaxConstantIndex) "Unsupported constant buffer stage or slot"
        state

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
    let extent size = size > 0f && size <= MaxViewportExtent
    let unit depth = depth >= 0f && depth <= 1f
    check (extent viewport.W && extent viewport.H) "Unsupported viewport size"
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
    check (p[0] <= 1u) "Multiple color buffers are not supported"
    p.Exactly(2 + int p[0])
    let depthHandle = p[1]
    let colorHandle = if p[0] = 0u then 0u else p[2]
    let surface handle : Resource =
        match lookup state 8u handle with
        | Object.Surface(resource, _) when isLive resources resource -> resource
        | _ -> reject "Surface of a destroyed resource"
    if colorHandle = 0u then check (depthHandle = 0u) "A depth buffer without a color buffer is not supported"
    else
        let color = surface colorHandle
        check (not (isDepthStencilFormat color.Format)) "Depth surface bound as a color buffer"
        if depthHandle <> 0u then
            let depth = surface depthHandle
            check (isDepthStencilFormat depth.Format) "Color surface bound as a depth buffer"
            // Resources attached by several contexts share Attachments.
            check (not (obj.ReferenceEquals(color.Attachments, depth.Attachments))) "Color and depth buffers are the same resource"
            check (color.Width = depth.Width && color.Height = depth.Height) "Color and depth buffers differ in size"
    { state with ColorSurface = colorHandle; DepthSurface = depthHandle }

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
        check (resource.Bind = BindIndexBuffer) "Resource is not an index buffer"
        check (uint64 offset < resource.Bytes && offset % size = 0u) "Invalid index buffer offset"
        match resource.Storage with
        | Storage.Buffer buffer ->
            let binding: IndexBinding = { Source = resource; Buffer = buffer; Format = format; Offset = uint64 offset }
            { state with IndexBuffer = ValueSome binding }
        | Storage.Target _ -> reject "Index buffer is a texture"

let private colorTarget (state: State) =
    match lookup state 8u state.ColorSurface with
    | Object.Surface(resource, view) -> struct (resource, view)
    | _ -> reject "No color buffer is bound"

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
    let reset = p[0] = 0u && p[1] = 0u && state.ColorSurface = 0u && state.DepthSurface = 0u
    if not reset then
        let struct (resource, _) = colorTarget state
        check (p[0] &&& 0xFFFFu = resource.Width && p[0] >>> 16 = resource.Height) "Framebuffer size does not match the color buffer"
        // Layers, then samples. Zero and one both mean a plain framebuffer.
        check (p[1] &&& 0xFFFFu <= 1u && p[1] >>> 16 <= 1u) "Layered and multisampled framebuffers are not supported"

let private clear (staged: Staged) (state: State) (p: Packet) =
    p.Exactly 8
    check (p[0] <> 0u && p[0] <= 7u) "Unsupported clear buffers"
    let clearsDepth, clearsStencil, clearsColor = (p[0] &&& 1u <> 0u), (p[0] &&& 2u <> 0u), (p[0] &&& 4u <> 0u)
    // Values are checked even for buffers that are not cleared.
    let channel i = Math.Clamp(float p[i], 0f, 1f)
    let color = { R = channel 1; G = channel 2; B = channel 3; A = channel 4 }
    let depth = BitConverter.UInt64BitsToDouble(uint64 p[5] ||| (uint64 p[6] <<< 32))
    check (Double.IsFinite depth && p[7] <= 255u) "Invalid clear value"
    check (not clearsDepth || (depth >= 0.0 && depth <= 1.0)) "Invalid clear depth"
    let struct (resource, view) = colorTarget state
    let color = if isOpaque resource.Format then { color with A = 1f } else color
    let target = if clearsDepth || clearsStencil then depthTarget state else ValueNone
    check (target.IsSome || not (clearsDepth || clearsStencil)) "No depth buffer is bound"
    let clearColor: Color4 voption = if clearsColor then ValueSome color else ValueNone
    let clearDepth: float32 voption = if clearsDepth then ValueSome(float32 depth) else ValueNone
    let clearStencil: uint32 voption = if clearsStencil then ValueSome p[7] else ValueNone
    staged.Add(resource, 1u, Operation.Clear(view, clearColor, target, clearDepth, clearStencil))

/// VIRGL_CCMD_BLIT (cmd 16, 21 words): full-RGBA color / MSAA resolve blit.
let private decodeBlit resources (staged: Staged) (p: Packet) =
    p.Exactly 21
    let s0 = p[0]
    let mask = s0 &&& 0xFFu
    let scissorEnable = (s0 &&& (1u <<< 10)) <> 0u
    check (mask = 0xFu) "Only full RGBA color blits are supported"
    check (not scissorEnable) "Scissored blits are not supported"
    let dstRes = find resources p[3]
    let srcRes = find resources p[12]
    check (not (isDepthStencilFormat dstRes.Format) && not (isDepthStencilFormat srcRes.Format))
        "Depth-stencil blits are not supported"
    check (not (obj.ReferenceEquals(srcRes.Attachments, dstRes.Attachments))) "Self-blit is not supported"
    check (p[4] = 0u && p[13] = 0u) "Blit mip levels are not supported"
    check (p[5] = dstRes.Format && p[14] = srcRes.Format) "Blit format reinterpretation is not supported"
    check (isOpaque srcRes.Format = isOpaque dstRes.Format || not (isOpaque dstRes.Format))
        "Blit from alpha to opaque format is not supported"
    check (p[6] = 0u && p[7] = 0u && p[8] = 0u && p[11] = 1u &&
           p[15] = 0u && p[16] = 0u && p[17] = 0u && p[20] = 1u)
        "Sub-region and layered blits are not supported"
    let dstW, dstH = p[9], p[10]
    let srcW, srcH = p[18], p[19]
    check (dstW > 0u && dstH > 0u && dstW = srcW && dstH = srcH) "Scaled or empty blits are not supported"
    check (dstW <= dstRes.Width && dstH <= dstRes.Height && srcW <= srcRes.Width && srcH <= srcRes.Height)
        "Blit box exceeds resource"
    match srcRes.Storage, dstRes.Storage with
    | Storage.Target(srcTex, srcView), Storage.Target(dstTex, dstView) ->
        staged.Add(dstRes, 1u, Operation.BlitResolve(srcTex, srcView, dstTex, dstView, dstW, dstH))
    | _ -> reject "Blit requires texture resources"

let private vertexBytes format =
    match format with
    | VertexFormat.Unorm8x4 -> 4UL
    | _ -> 4UL * uint64 (vertexComponents format)

/// The highest vertex, at most Int32.MaxValue, that every attribute can be fetched for.
/// Rejects the draw if there is none.
let private highestVertex (bindings: VertexBinding[]) (layouts: VertexBufferLayout[]) : uint32 =
    let mutable highest = uint64 Int32.MaxValue
    for i in 0 .. bindings.Length - 1 do
        let bytes = bindings[i].Source.Bytes
        let stride = layouts[i].ArrayStride
        for attribute in layouts[i].Attributes do
            // Where the attribute of vertex zero ends. Every term is far below 2^64.
            let finish = uint64 bindings[i].Offset + attribute.Offset + vertexBytes attribute.Format
            check (finish <= bytes) "Draw exceeds a vertex buffer"
            // With a stride of zero, every vertex fetches the same bytes.
            if stride <> 0UL then highest <- min highest ((bytes - finish) / stride)
    uint32 highest

let private noBindings: DrawBindings = { Samples = [||]; Fragment = ValueNone; Vertex = ValueNone }

/// What the shaders read of the bound textures, samplers and constants. Whatever else is
/// bound has no effect.
let private resolveBindings (target: Resource) (state: State) (vertex: Shader) (fragment: Shader) =
    let used = vertex.Bindings ||| fragment.Bindings
    let mutable swizzles = Array.empty<uint32>
    let sample slot : Sample =
        match lookup state 6u state.SamplerViews[slot], lookup state 7u state.SamplerStates[slot] with
        | Object.SamplerView(source, texture, view, swizzle), Object.SamplerState sampler ->
            check (not (obj.ReferenceEquals(source, target))) "Draw samples its own color buffer"
            if swizzle <> Swizzle.identity then
                if swizzles.Length = 0 then swizzles <- Array.create SamplerSlots Swizzle.identity
                swizzles[slot] <- swizzle
            { Binding = uint32 slot; Texture = texture; View = view; Sampler = sampler }
        | _ -> reject "No texture or sampler is bound"
    let constants (shader: Shader) (bound: Constants voption) : Constants voption =
        if shader.ConstantBytes = 0 then ValueNone
        else
            match bound with
            | ValueSome block ->
                check (block.Bytes.Length >= shader.ConstantBytes) "Constant buffer is too small for the shader"
                bound
            | ValueNone -> reject "No constant buffer is bound"
    let bindings =
        if used = 0u then noBindings
        else
            { Samples =
                (if used &&& ((1u <<< SamplerSlots) - 1u) = 0u then noBindings.Samples
                 else [| for slot in 0 .. SamplerSlots - 1 do if used &&& (1u <<< slot) <> 0u then sample slot |])
              Fragment = constants fragment state.FragmentConstants
              Vertex = constants vertex state.VertexConstants }
    struct (bindings, swizzles)

let private draw (staged: Staged) (state: State) (p: Packet) =
    p.Exactly 12
    let first, count = p[0], p[1]
    let fan = (p[2] = 6u)
    check (fan || p[2] = 4u) "Only triangle lists and fans are supported"
    check (p[3] <= 1u) "Invalid indexed flag"
    let indexed = (p[3] = 1u)
    check (not (indexed && fan)) "Indexed triangle fans are not supported"
    check (indexed || p[5] = 0u) "Base vertex without indices is not supported"
    check (p[7] = 0u) "Primitive restart is not supported"
    check (p[4] = 1u && p[6] = 0u) "Instanced drawing is not supported"
    // The restart index (word 8) has no effect while restart is disabled. The index bounds
    // are only hints, so nothing relies on them.
    check (p[9] <= p[10]) "Invalid index bounds"
    check (p[11] = 0u) "Drawing from stream output is not supported"
    check (uint64 first + uint64 count <= 0x100000000UL) "Draw range overflow"
    check (not fan || first <= uint32 Int32.MaxValue) "First vertex of a fan is too large"
    let triangles =
        if not fan then count / 3u
        elif count < 3u then 0u
        else count - 2u
    staged.Vertices <- staged.Vertices + (if fan then 3UL * uint64 triangles else uint64 count)
    check (staged.Vertices <= MaxVertices) "Stream exceeds the vertex limit"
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

    let struct (resource, view) = colorTarget state
    let struct (bottomEdge, scissorEnabled) =
        match lookup state 2u state.Rasterizer with
        | Object.Rasterizer(bottomEdge, scissor) -> struct (bottomEdge, scissor)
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
    let stencil =
        match lookup state 3u state.DepthStencilAlpha with
        | Object.DepthStencilAlpha(stencil, twoSided) ->
            check (stencil.IsNone || depth.IsSome) "Stencil test without a stencil buffer"
            check (not twoSided || state.FrontStencilRef = state.BackStencilRef) "Different stencil references per face are not supported"
            stencil
        | _ -> reject "No depth and stencil state is bound"
    let struct (mask, blend) =
        match lookup state 1u state.Blend with
        | Object.Blend(mask, blend) -> struct (mask, blend)
        | _ -> reject "No blend state is bound"
    // Keeps the alpha of an X format at one. Blending still uses the source alpha.
    let mask = if isOpaque resource.Format then mask &&& ~~~ColorWriteMask.Alpha else mask
    let shader handle =
        match lookup state 4u handle with
        | Object.Shader shader -> shader
        | _ -> reject "No shader is bound"
    let vertex, fragment = shader state.VertexShader, shader state.FragmentShader
    let struct (drawBindings, swizzles) = resolveBindings resource state vertex fragment
    let elements =
        match lookup state 5u state.VertexElements with
        | Object.VertexElements elements -> elements
        | _ -> reject "No vertex elements are bound"
    let viewport =
        match state.Viewport with
        | ValueSome viewport -> viewport
        | ValueNone -> reject "No viewport is set"
    // Mesa asks for the bottom edge rule exactly where it also flips y.
    check (bottomEdge = (viewport.Kernel = 1)) "Edge rule does not match the viewport orientation"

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
        Array.map2 (fun slot (binding: VertexBinding) ->
            let used =
                attributes |> Array.choose (fun (struct (location, element)) ->
                    if element.Slot <> slot then Option.None
                    else
                        let attribute: VertexAttribute =
                            { Format = element.ElementFormat; Offset = uint64 element.ElementOffset; ShaderLocation = uint32 location }
                        Some attribute)
            let layout: VertexBufferLayout =
                { ArrayStride = uint64 binding.Stride; StepMode = VertexStepMode.Vertex; Attributes = used }
            layout) slots bindings

    // As in GL, trailing vertices that do not complete a triangle are ignored.
    let count =
        if triangles = 0u then 0u
        elif fan then count
        else 3u * triangles
    let index: struct (IndexBinding * int32 * uint32) voption =
        match indices with
        // The base vertex is signed.
        | ValueSome binding when count > 0u -> ValueSome(struct (binding, int32 p[5], highestVertex bindings layouts))
        | _ -> ValueNone
    if count > 0u && not indexed then
        let last = uint64 first + uint64 count - 1UL
        Array.iter2 (fun (binding: VertexBinding) (layout: VertexBufferLayout) ->
            for attribute in layout.Attributes do
                // Every term is far below 2^64.
                let finish = uint64 binding.Offset + last * layout.ArrayStride + attribute.Offset + vertexBytes attribute.Format
                check (finish <= binding.Source.Bytes) "Draw exceeds a vertex buffer") bindings layouts
    let key: PipelineKey =
        { Vertex = vertex; Kernel = viewport.Kernel; Fragment = fragment; Layouts = layouts; Swizzles = swizzles
          Mask = mask; Blend = blend; HasDepth = depth.IsSome; Stencil = stencil
          Bindings = vertex.Bindings ||| fragment.Bindings }
    if staged.Pipelines.Add key then
        check (staged.Pipelines.Count <= MaxPipelines) "Stream uses too many pipelines"
        if swizzles.Length <> 0 then
            let cost = Swizzle.units swizzles vertex.Kernels[viewport.Kernel] + Swizzle.units swizzles fragment.Kernels[0]
            staged.ShaderUnits <- staged.ShaderUnits + cost
            check (staged.ShaderUnits <= MaxStreamShaderUnits) "Stream creates too many large shaders"
        accept (Gpu.TgsiReader.link vertex.Kernels[viewport.Kernel] fragment.Kernels[0])
    let visible =
        match scissor with
        | ValueSome(struct (_, _, width, height)) -> width > 0u && height > 0u
        | ValueNone -> true
    if count > 0u && visible then
        let buffers = bindings |> Array.map (fun binding -> struct (binding.Buffer, uint64 binding.Offset))
        let call: DrawCall =
            { Target = view; Depth = depth; StencilRef = (if stencil.IsSome then state.FrontStencilRef else 0uy)
              Pipeline = key; Bindings = drawBindings; Area = viewport; Buffers = buffers
              Scissor = scissor; Fan = fan; Index = index; Count = count
              First = (if indexed then 0u else first) }
        staged.Add(resource, triangles, Operation.Draw call)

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
    | 22u -> p.Exactly 32 // SET_POLYGON_STIPPLE: stippling is off
    | 24u -> // SET_SAMPLE_MASK: bit 0 is the only sample there is
        p.Exactly 1
        check (p[0] &&& 1u = 1u) "Masking out the only sample is not supported"
    | 25u -> // SET_STREAMOUT_TARGETS: only an append mask of zero, without targets
        p.Exactly 1
        check (p[0] = 0u) "Stream output is not supported"
    | 32u -> floats 6 // SET_TESS_STATE: there are no tessellation shaders
    | 33u -> // SET_MIN_SAMPLES: Mesa sets 1, a single sample, to draw and 0 to clean up
        p.Exactly 1
        check (p[0] <= 1u) "Multisampling is not supported"
    | 34u -> unbinds 3 GalliumShaderBuffers 1 // SET_SHADER_BUFFERS
    | 35u -> unbinds 5 GalliumShaderImages 0 // SET_SHADER_IMAGES, which Mesa also sends empty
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

let private step resources (staged: Staged) (state: State) command kind (p: Packet) : State =
    match command with
    | 1u -> createObject resources staged state kind p
    | 2u -> bindObject state kind p
    | 3u -> destroyObject state kind p
    | 4u -> setViewport state p
    | 5u -> setFramebuffer resources state p
    | 6u -> setVertexBuffers resources state p
    | 7u ->
        clear staged state p
        state
    | 8u ->
        draw staged state p
        state
    | 10u -> setSamplerViews resources state p
    | 11u -> setIndexBuffer resources state p
    | 12u -> setConstantBuffer state p
    | 13u -> setStencilRef state p
    | 15u -> setScissor state p
    | 16u ->
        decodeBlit resources staged p
        state
    | 18u -> bindSamplerStates state p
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
let decode (resources: Dictionary<uint32, Resource>) (initial: Session) (words: uint32[]) : Session * Staged =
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
            let next = step resources staged state command kind p
            if not (obj.ReferenceEquals(next, state)) then
                session <- { session with SubContexts = session.SubContexts.Add(session.Current, next) }
        at <- p.Start + p.Length
    session, staged

/// Drop every binding that reaches a resource, directly or through a surface or sampler view.
let unbindResource (resource: Resource) (session: Session) : Session =
    let unbind (state: State) =
        let surface handle =
            match state.Objects.TryGetValue handle with
            | true, Object.Surface(target, _) when obj.ReferenceEquals(target, resource) -> 0u
            | _ -> handle
        let sampled =
            state.SamplerViews |> Array.map (fun handle ->
                match state.Objects.TryGetValue handle with
                | true, Object.SamplerView(source, _, _, _) when obj.ReferenceEquals(source, resource) -> 0u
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
        { state with
            ColorSurface = surface state.ColorSurface
            DepthSurface = surface state.DepthSurface
            SamplerViews = sampled
            VertexBuffers = buffers
            IndexBuffer = indices }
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
