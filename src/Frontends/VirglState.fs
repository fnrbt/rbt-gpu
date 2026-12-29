module internal Rbt.Gpu.Frontends.VirglState

// Decodes VirGL3D guest streams into immutable context state and a list of bounded
// draw operations. Nothing here touches the device, so a malformed stream has no effect.
//
// The wire layout is virglrenderer's virgl_protocol.h, as summarized in Backends/Virgl.fs.
// Fields that cannot affect single-sampled, unculled triangles are accepted; every other
// unsupported field rejects the stream.

open System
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
/// The same cost for every shader one stream creates, including those it destroys again.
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
/// budget and MaxPipelines together stay within one Render batch.
let MaxOperations = 2048
/// Vertices drawn by one stream.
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

// --- state ------------------------------------------------------------------

[<RequireQualifiedAccess>]
type Storage =
    | Buffer of GpuBuffer
    | Target of GpuTexture * GpuTextureView

/// Compared by identity, so that a reused ID never revives an old reference.
[<ReferenceEquality>]
type Resource = { Id: uint32; Bind: uint32; Width: uint32; Height: uint32; Bytes: uint64; Storage: Storage }

/// VIRGL_BIND_* bits of Resource.Bind.
let private BindRenderTarget = 2u
let private BindSamplerView = 8u

/// A vertex shader has a kernel that keeps clip-space y and one that negates it.
/// Modules are created when first drawn with. Units is the cost that MaxShaderUnits limits.
[<ReferenceEquality>]
type Shader = { IsVertex: bool; Kernels: Gpu.Ir.Kernel[]; Units: int; Modules: GpuShaderModule voption[] }

[<Struct>]
type VertexElement = { Slot: int; ElementOffset: uint32; ElementFormat: VertexFormat }

[<RequireQualifiedAccess>]
type Object =
    | Blend of ColorWriteMask * BlendState option
    | Rasterizer
    | DepthStencilAlpha
    | Shader of Shader
    | VertexElements of VertexElement[]
    | SamplerView of Resource * GpuTexture * GpuTextureView
    | SamplerState of SamplerDescriptor
    | Surface of Resource * GpuTextureView

[<Struct>]
type VertexBinding = { Stride: uint32; Offset: uint32; Source: Resource; Buffer: GpuBuffer }

/// Kernel indexes the vertex shader's Kernels.
[<Struct>]
type Viewport = { X: float32; Y: float32; W: float32; H: float32; Near: float32; Far: float32; Kernel: int }

/// Bindings are object handles, or zero. Destroying an object clears its bindings, so
/// a nonzero one always names a live object of the right type.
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
      /// Slot 0 of the fragment stage, the only one supported.
      SamplerView: uint32
      SamplerState: uint32
      Viewport: Viewport voption
      VertexBuffers: VertexBinding voption[] }

let private emptyState =
    { Objects = Map.empty; ObjectCount = 0; ShaderCount = 0; ShaderUnits = 0
      Blend = 0u; Rasterizer = 0u; DepthStencilAlpha = 0u
      VertexShader = 0u; FragmentShader = 0u; VertexElements = 0u; ColorSurface = 0u
      SamplerView = 0u; SamplerState = 0u
      Viewport = ValueNone; VertexBuffers = [||] }

/// Sub-contexts have separate objects and bindings but share resources. Zero always exists.
type Session = { Current: uint32; SubContexts: Map<uint32, State> }

let emptySession = { Current = 0u; SubContexts = Map.ofList [ 0u, emptyState ] }

/// Everything a pipeline depends on. Compares shaders by identity and layouts by value.
type PipelineKey =
    { Vertex: Shader
      Kernel: int
      Fragment: Shader
      Layouts: VertexBufferLayout[]
      Mask: ColorWriteMask
      Blend: BlendState option
      /// Whether the fragment shader reads a combined image and sampler at binding 0.
      Sampled: bool }

/// The texture a draw samples, as bound when it was decoded.
type Sample = { Texture: GpuTexture; View: GpuTextureView; Sampler: SamplerDescriptor }

type DrawCall =
    { Target: GpuTextureView
      Pipeline: PipelineKey
      /// Present exactly when the pipeline is Sampled. Never the target's own texture.
      Sample: Sample voption
      Area: Viewport
      /// Buffer and offset for each of the pipeline's layouts.
      Buffers: struct (GpuBuffer * uint64)[]
      Count: uint32
      First: uint32 }

[<RequireQualifiedAccess>]
type Operation =
    | Clear of GpuTextureView * Color4
    | Draw of DrawCall

/// What a stream would execute.
type Staged() =
    member val Operations = ResizeArray<Operation>()
    member val Pipelines = HashSet<PipelineKey>()
    /// Every resource that Operations clear or draw to.
    member val Targets = HashSet<Resource>()
    member val Vertices = 0UL with get, set
    member val Pixels = 0UL with get, set
    member val ShaderUnits = 0 with get, set

    /// Layers is how many times the operation can cover the whole target.
    member this.Add(target: Resource, layers: uint32, operation: Operation) =
        // Targets have at most 2^24 pixels and draws fewer than 2^21 triangles, and
        // Pixels is within its limit before each addition, so this cannot wrap.
        this.Pixels <- this.Pixels + uint64 layers * uint64 target.Width * uint64 target.Height
        check (this.Operations.Count < MaxOperations && this.Pixels <= MaxPixels) "Stream exceeds the drawing limit"
        this.Operations.Add operation
        this.Targets.Add target |> ignore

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
    // clamps anyway), point_size_per_vertex and line_last_pixel. Not bottom_edge_rule (30):
    // it changes which pixels a triangle covers, and the device has no such option.
    let ignored = bits [ 4; 6; 7; 15; 17; 24; 28 ]
    check (p[1] &&& ~~~ignored = required) "Unsupported rasterizer state"
    // The low bits are the line stipple pattern and factor, the rest user clip planes.
    check (p[3] = 0u && p[4] >>> 24 = 0u) "Unsupported rasterizer state"
    for i in [ 2; 5; 6; 7; 8 ] do float p[i] |> ignore
    Object.Rasterizer

let private createDepthStencilAlpha (p: Packet) =
    p.Exactly 5
    // The write mask and function of a disabled test have no effect.
    check (p[1] &&& ~~~0xE1Eu = 0u) "Depth and alpha tests are not supported"
    for i in 2 .. 3 do check (p[i] &&& 0xE0000001u = 0u) "Stencil tests are not supported"
    float p[4] |> ignore
    Object.DepthStencilAlpha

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
    for i in 0 .. 4 * (p.Length - 5) - 1 do
        let c = (p[5 + i / 4] >>> (8 * (i % 4))) &&& 0xFFu
        if i < size - 1 then
            check (c > 0u && c < 128u) "Shader text is not ASCII"
            text.Append(char c) |> ignore
        else check (c = 0u) "Shader text is not terminated and padded with zeros"
    let text = text.ToString()
    let isVertex = (stage = 0u)
    let irStage = if isVertex then Gpu.Ir.Stage.Vertex else Gpu.Ir.Stage.Fragment
    let kernel = accept (Gpu.TgsiReader.readCounted irStage p[3] text)
    let kernels = if isVertex then [| kernel; accept (Gpu.TgsiReader.readVertex true text) |] else [| kernel |]
    for kernel in kernels do
        check (kernel.Uniforms.IsEmpty && kernel.Buffers.IsEmpty) "Shader buffers are not supported"
        match kernel.Textures with
        | [] -> ()
        | [ texture ] when not isVertex && texture.Binding = 0 -> ()
        | _ -> reject "Only fragment texture 0 is supported"
    // TgsiReader only produces straight-line code, so there are no nested blocks to count.
    let units = kernels |> Array.sumBy (fun kernel -> kernel.Body.Instrs.Length + kernel.NextId)
    Object.Shader { IsVertex = isVertex; Kernels = kernels; Units = units; Modules = Array.create kernels.Length ValueNone }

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
                | 31u -> VertexFormat.Float32x4
                | 67u -> VertexFormat.Unorm8x4
                | _ -> reject "Unsupported vertex format"
            { Slot = int slot; ElementOffset = offset; ElementFormat = format }))

let private createSamplerView resources (p: Packet) =
    p.Exactly 6
    let resource = find resources p[1]
    check (resource.Bind &&& BindSamplerView <> 0u) "Resource cannot be sampled"
    // The top byte is the target: 2D, or zero from older guests, which means the resource's.
    check (p[2] = 67u || p[2] = (67u ||| (2u <<< 24))) "Unsupported sampler view format or target"
    check (p[3] = 0u && p[4] = 0u) "Unsupported sampler view layers or levels"
    check (p[5] = 0x688u) "Unsupported sampler view swizzle"
    match resource.Storage with
    | Storage.Target(texture, view) -> Object.SamplerView(resource, texture, view)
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
    check (resource.Bind &&& BindRenderTarget <> 0u) "Resource cannot be rendered to"
    check (p[2] = 67u && p[3] = 0u && p[4] = 0u) "Unsupported surface format, level or layers"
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
    | Object.Rasterizer -> 2u
    | Object.DepthStencilAlpha -> 3u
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
        SamplerView = unbind state.SamplerView
        SamplerState = unbind state.SamplerState }

/// The one handle, or zero, of a command that binds slots of a shader stage.
let private fragmentSlot (p: Packet) =
    p.Exactly 3
    check (p[0] = 1u && p[1] = 0u) "Only fragment texture 0 is supported"
    p[2]

let private setSamplerViews resources (state: State) (p: Packet) : State =
    let handle = fragmentSlot p
    if handle <> 0u then
        match lookup state 6u handle with
        | Object.SamplerView(resource, _, _) when isLive resources resource -> ()
        | _ -> reject "Sampler view of a destroyed resource"
    { state with SamplerView = handle }

let private bindSamplerStates (state: State) (p: Packet) : State =
    let handle = fragmentSlot p
    if handle <> 0u then lookup state 7u handle |> ignore
    { state with SamplerState = handle }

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

let private setFramebuffer resources (state: State) (p: Packet) =
    check (p.Length >= 2) "Invalid packet length"
    check (p[0] <= 1u) "Multiple color buffers are not supported"
    p.Exactly(2 + int p[0])
    check (p[1] = 0u) "Depth buffers are not supported"
    let handle = if p[0] = 0u then 0u else p[2]
    if handle <> 0u then
        match lookup state 8u handle with
        | Object.Surface(resource, _) when isLive resources resource -> ()
        | _ -> reject "Surface of a destroyed resource"
    { state with ColorSurface = handle }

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

let private colorTarget (state: State) =
    match lookup state 8u state.ColorSurface with
    | Object.Surface(resource, view) -> struct (resource, view)
    | _ -> reject "No color buffer is bound"

/// SET_FRAMEBUFFER_STATE_NO_ATTACH, which Mesa also sends after binding a color buffer.
/// Accepted only then, and only if it repeats that buffer's size.
let private checkNoAttach (state: State) (p: Packet) =
    p.Exactly 2
    let struct (resource, _) = colorTarget state
    check (p[0] &&& 0xFFFFu = resource.Width && p[0] >>> 16 = resource.Height) "Framebuffer size does not match the color buffer"
    // Layers, then samples. Zero and one both mean a plain framebuffer.
    check (p[1] &&& 0xFFFFu <= 1u && p[1] >>> 16 <= 1u) "Layered and multisampled framebuffers are not supported"

let private clear (staged: Staged) (state: State) (p: Packet) =
    p.Exactly 8
    check (p[0] = 4u) "Only the color buffer can be cleared"
    let channel i = Math.Clamp(float p[i], 0f, 1f)
    let color = { R = channel 1; G = channel 2; B = channel 3; A = channel 4 }
    let depth = BitConverter.UInt64BitsToDouble(uint64 p[5] ||| (uint64 p[6] <<< 32))
    check (Double.IsFinite depth && p[7] <= 255u) "Invalid clear value"
    let struct (resource, view) = colorTarget state
    staged.Add(resource, 1u, Operation.Clear(view, color))

let private vertexBytes format =
    match format with
    | VertexFormat.Unorm8x4 -> 4UL
    | _ -> 16UL

let private draw (staged: Staged) (state: State) (p: Packet) =
    p.Exactly 12
    let first, count = p[0], p[1]
    check (p[2] = 4u) "Only triangle lists are supported"
    check (p[3] = 0u && p[5] = 0u && p[7] = 0u) "Indexed drawing is not supported"
    check (p[4] = 1u && p[6] = 0u) "Instanced drawing is not supported"
    // The restart index (word 8) has no effect while restart is disabled.
    check (p[9] <= p[10]) "Invalid index bounds"
    check (p[11] = 0u) "Drawing from stream output is not supported"
    check (uint64 first + uint64 count <= 0x100000000UL) "Draw range overflow"
    staged.Vertices <- staged.Vertices + uint64 count
    check (staged.Vertices <= MaxVertices) "Stream exceeds the vertex limit"

    let struct (resource, view) = colorTarget state
    lookup state 2u state.Rasterizer |> ignore
    lookup state 3u state.DepthStencilAlpha |> ignore
    let struct (mask, blend) =
        match lookup state 1u state.Blend with
        | Object.Blend(mask, blend) -> struct (mask, blend)
        | _ -> reject "No blend state is bound"
    let shader handle =
        match lookup state 4u handle with
        | Object.Shader shader -> shader
        | _ -> reject "No shader is bound"
    let vertex, fragment = shader state.VertexShader, shader state.FragmentShader
    // Whatever is bound has no effect on a shader that does not sample.
    let sample: Sample voption =
        if fragment.Kernels[0].Textures.IsEmpty then ValueNone
        else
            match lookup state 6u state.SamplerView, lookup state 7u state.SamplerState with
            | Object.SamplerView(source, texture, view), Object.SamplerState sampler ->
                check (not (obj.ReferenceEquals(source, resource))) "Draw samples its own color buffer"
                ValueSome { Texture = texture; View = view; Sampler = sampler }
            | _ -> reject "No texture or sampler is bound"
    let elements =
        match lookup state 5u state.VertexElements with
        | Object.VertexElements elements -> elements
        | _ -> reject "No vertex elements are bound"
    let viewport =
        match state.Viewport with
        | ValueSome viewport -> viewport
        | ValueNone -> reject "No viewport is set"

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
    let count = count - count % 3u
    if count > 0u then
        let last = uint64 first + uint64 count - 1UL
        Array.iter2 (fun (binding: VertexBinding) (layout: VertexBufferLayout) ->
            for attribute in layout.Attributes do
                // Every term is far below 2^64.
                let finish = uint64 binding.Offset + last * layout.ArrayStride + attribute.Offset + vertexBytes attribute.Format
                check (finish <= binding.Source.Bytes) "Draw exceeds a vertex buffer") bindings layouts
    let key: PipelineKey =
        { Vertex = vertex; Kernel = viewport.Kernel; Fragment = fragment; Layouts = layouts
          Mask = mask; Blend = blend; Sampled = sample.IsSome }
    if staged.Pipelines.Add key then
        check (staged.Pipelines.Count <= MaxPipelines) "Stream uses too many pipelines"
        accept (Gpu.TgsiReader.link vertex.Kernels[viewport.Kernel] fragment.Kernels[0])
    if count > 0u then
        let buffers = bindings |> Array.map (fun binding -> struct (binding.Buffer, uint64 binding.Offset))
        let call: DrawCall =
            { Target = view; Pipeline = key; Sample = sample; Area = viewport; Buffers = buffers; Count = count; First = first }
        staged.Add(resource, count / 3u, Operation.Draw call)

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
    match command with
    | 14u -> floats 4 // SET_BLEND_COLOR: no supported factor uses it
    | 22u -> p.Exactly 32 // SET_POLYGON_STIPPLE: stippling is off
    | 32u -> floats 6 // SET_TESS_STATE: there are no tessellation shaders
    | 33u -> // SET_MIN_SAMPLES
        p.Exactly 1
        check (p[0] <= 1u) "Multisampling is not supported"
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
        let color =
            match state.Objects.TryGetValue state.ColorSurface with
            | true, Object.Surface(target, _) when obj.ReferenceEquals(target, resource) -> 0u
            | _ -> state.ColorSurface
        let sampled =
            match state.Objects.TryGetValue state.SamplerView with
            | true, Object.SamplerView(source, _, _) when obj.ReferenceEquals(source, resource) -> 0u
            | _ -> state.SamplerView
        let buffers =
            state.VertexBuffers |> Array.map (fun bound ->
                match bound with
                | ValueSome binding when obj.ReferenceEquals(binding.Source, resource) -> ValueNone
                | _ -> bound)
        { state with ColorSurface = color; SamplerView = sampled; VertexBuffers = buffers }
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
