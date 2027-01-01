module Rbt.Gpu.Render.Provider

// Executes untrusted Render batches against an owned IGpuDevice.
//
// Each batch is handled in two phases. Planning decodes and validates every
// command against wire-side metadata, queueing one closure per backend call;
// only a fully valid batch is then executed. Any failure in either phase closes
// the connection, so planning never needs to roll its state back.
//
// Destroying a wire handle invalidates it at once, but the backend object lives
// until nothing depends on it: views, bind groups, pipelines, recorded commands
// and submissions whose fence has not been observed all hold references.

open System
open System.Collections.Generic
open System.Diagnostics
open Gpu.RbtCompat
open Rbt.Gpu.Device
open Rbt.Gpu.Render.Protocol

// --- limits -----------------------------------------------------------------

[<Literal>]
let private MaxObjects = 65536
[<Literal>]
let private MaxResourceBytes = 1073741824UL
/// Hard limit, and default, for everything a connection keeps alive.
[<Literal>]
let private MaxLiveBytes = 2147483648UL
/// Host memory charged per encoder command, until the recording has completed.
[<Literal>]
let private CommandBytes = 256UL
/// Host memory charged per object or binding referenced by a recording.
[<Literal>]
let private ReferenceBytes = 64UL
/// Host memory charged for the two-face state of a stencil pipeline.
[<Literal>]
let private StencilStateBytes = 160UL
/// Host memory charged per retained cube sample pair or cube binding.
[<Literal>]
let private CubeSlotBytes = 128UL
[<Literal>]
let private MaxTextureExtent = 16384u
[<Literal>]
let private MaxTextureLayers = 2048u
[<Literal>]
let private MaxBindings = 256
[<Literal>]
let private MaxBindGroups = 8
[<Literal>]
let private MaxColorTargets = 8
[<Literal>]
let private MaxVertexBuffers = 16
[<Literal>]
let private MaxVertexAttributes = 32
[<Literal>]
let private MaxVertexStride = 65536UL
[<Literal>]
let private MaxSharedBytes = 65536
/// Backends may size tables by a kernel's NextId.
[<Literal>]
let private MaxValueIds = 1048576
[<Literal>]
let private MaxLocalInvocations = 1024UL

/// Abstract work units (vertices, compute invocations, attachment pixels, dwords moved).
/// Bounds both the work one batch may run and all recorded but unsubmitted work.
[<Literal>]
let private MaxWork = 4294967296UL
/// Charged per encoder command, which also bounds recorded command counts.
[<Literal>]
let private CommandWork = 16384UL
/// Charged per shader or pipeline compilation.
[<Literal>]
let private CompileWork = 1048576UL

/// Total time one batch may spend waiting on backend fences.
[<Literal>]
let private FenceBudgetNs = 10000000000UL

// --- wire-side state --------------------------------------------------------

/// A reference-counted backend object. Real is assigned during execution.
type private Node(cost: uint64, dependencies: Node array, destroy: Node -> unit) =
    member _.Cost = cost
    member _.Dependencies = dependencies
    member this.Destroy() = destroy this
    /// Starts with the reference owned by the wire handle.
    member val Refs = 1 with get, set
    member val Real = 0UL with get, set

type private Entry<'T> = { Node: Node; Info: 'T }

type private ViewInfo =
    { Image: Entry<TextureDescriptor>
      ViewFormat: TextureFormat
      ViewWidth: uint32
      ViewHeight: uint32
      /// Exactly one mip level and layer of a 2D texture.
      Attachable: bool }

type private ShaderInfo =
    { Stage: Gpu.Ir.Stage
      /// Shared with the kernel, whose cost already covers it.
      Declared: Gpu.Ir.TextureDecl list
      /// (texture, sampler) bindings of every cube sample; only fragment shaders have any.
      CubeSamples: Set<int * int> }

/// Bindings used for cube sampling. Everything without cubes shares noCubes.
type private CubeSlots = { CubeTextures: Set<int>; CubeSamplers: Set<int> }

let private noCubes: CubeSlots = { CubeTextures = Set.empty; CubeSamplers = Set.empty }

type private GroupInfo =
    { GroupLayout: Node
      Images: Node array
      /// Cube views and, only if there are any, the samplers valid for cubes.
      ProvidedCubes: CubeSlots }

type private PipelineInfo =
    { Layouts: Entry<BindGroupLayoutEntry array> array
      /// Cube bindings the fragment shader samples, all in group 0.
      ExpectedCubes: CubeSlots
      VertexLayouts: VertexBufferLayout array
      /// Precomputed max(a.Offset + vertexBytes a.Format) per vertex layout slot.
      VertexExtents: uint64 array
      /// Precomputed ReferenceBytes * (VertexLayouts.Length + sum layout.Info.Length).
      BindingChargeBytes: uint64
      ColorFormats: TextureFormat array
      DepthFormat: TextureFormat option
      /// Invocations per workgroup; zero for render pipelines.
      Invocations: uint64 }

/// Integer-indexed flat wire-handle table: O(1) array lookup for handles < 65536
/// (zero hashing on hot draw paths) with Dictionary fallback for sparse/high IDs.
type private FlatTable<'T>() =
    [<Literal>]
    let MaxFlat = 65536
    let mutable slots : 'T[] = Array.zeroCreate<'T> 128
    let mutable present : byte[] = Array.zeroCreate<byte> 128
    let mutable highWater = 0
    let mutable overflow : Dictionary<uint64, 'T> = null

    let growTo (idx: int) =
        let mutable cap = slots.Length
        while cap <= idx && cap < MaxFlat do cap <- cap * 2
        if cap > MaxFlat then cap <- MaxFlat
        let ns = Array.zeroCreate<'T> cap
        let np = Array.zeroCreate<byte> cap
        Array.blit slots 0 ns 0 slots.Length
        Array.blit present 0 np 0 present.Length
        slots <- ns
        present <- np

    member _.TryFind(id: uint64) : 'T voption =
        if id < uint64 slots.Length then
            let idx = int id
            if present.[idx] <> 0uy then ValueSome slots.[idx] else ValueNone
        elif not (isNull overflow) then
            match overflow.TryGetValue id with
            | true, v -> ValueSome v
            | _ -> ValueNone
        else ValueNone

    member _.Add(id: uint64, v: 'T) : unit =
        if id < uint64 MaxFlat then
            let idx = int id
            if idx >= slots.Length then growTo idx
            present.[idx] <- 1uy
            slots.[idx] <- v
            if idx >= highWater then highWater <- idx + 1
        else
            if isNull overflow then overflow <- Dictionary<uint64, 'T>()
            overflow.Add(id, v)

    member _.Remove(id: uint64) : bool =
        if id < uint64 slots.Length then
            let idx = int id
            if present.[idx] <> 0uy then
                present.[idx] <- 0uy
                slots.[idx] <- Unchecked.defaultof<'T>
                true
            else false
        elif not (isNull overflow) then overflow.Remove id
        else false

    member _.Clear() : unit =
        let mutable i = 0
        while i < highWater do
            if present.[i] <> 0uy then
                present.[i] <- 0uy
                slots.[i] <- Unchecked.defaultof<'T>
            i <- i + 1
        highWater <- 0
        if not (isNull overflow) then overflow.Clear()

/// A validated binding; Make builds the backend resource during execution.
type private Bound =
    { Nodes: Node array
      Sampled: Node array
      /// A sampled view of a cube texture.
      CubeView: bool
      /// A separate sampler that may be used with a cube.
      CubeSampler: bool
      Make: unit -> BindGroupResource }

/// The active encoder, or a finished command buffer awaiting submission.
type private Recording() =
    member val Held = HashSet<Node>()
    member val Work = 0UL with get, set
    /// Live bytes charged for the recording itself, not for the objects it holds.
    member val Bytes = 0UL with get, set
    member val Real = 0UL with get, set

let private sameFormats (a: TextureFormat array) (b: TextureFormat array) : bool =
    if a.Length <> b.Length then false
    else
        let mutable ok = true
        let mutable i = 0
        while ok && i < a.Length do
            if a.[i] <> b.[i] then ok <- false
            i <- i + 1
        ok

let private sameDepthOpt (a: TextureFormat option) (b: TextureFormat option) : bool =
    match a, b with
    | Option.None, _ -> true
    | Some x, Some y -> x = y
    | Some _, Option.None -> false

type private Pass(compute: bool, width: uint32, height: uint32,
                  colors: TextureFormat array, depth: TextureFormat option, targets: HashSet<Node>) =
    member _.Compute = compute
    member _.Width = width
    member _.Height = height
    member _.Colors = colors
    member _.Depth = depth
    member _.Targets = targets
    member val Pipeline: PipelineInfo voption = ValueNone with get, set
    member val PipelineId = 0UL with get, set
    /// Flat integer-indexed bind groups (0..MaxBindGroups-1) + bitmask.
    member val Groups = Array.zeroCreate<Entry<GroupInfo>> MaxBindGroups
    member val GroupsMask = 0UL with get, set
    /// Flat integer-indexed groups already sent to backend for current pipeline + bitmask.
    member val Sent = Array.zeroCreate<Node> MaxBindGroups
    member val SentMask = 0UL with get, set
    /// Bytes available past the bound offset, per vertex slot (0..MaxVertexBuffers-1) + bitmask.
    member val VertexBytes = Array.zeroCreate<uint64> MaxVertexBuffers
    member val VertexMask = 0UL with get, set
    /// Cached last VB/IB/viewport/scissor state for zero-redundant-forward diffing on fused fast path.
    member val LastVbId = Array.zeroCreate<uint64> MaxVertexBuffers
    member val LastVbOff = Array.zeroCreate<uint64> MaxVertexBuffers
    member val LastIbId = 0UL with get, set
    member val LastIbFmt = IndexFormat.Uint16 with get, set
    member val LastIbOff = 0UL with get, set
    member val HasVp = false with get, set
    member val LastVpX = 0.0f with get, set
    member val LastVpY = 0.0f with get, set
    member val LastVpW = 0.0f with get, set
    member val LastVpH = 0.0f with get, set
    member val LastVpNear = 0.0f with get, set
    member val LastVpFar = 0.0f with get, set
    member val HasScissor = false with get, set
    member val LastScX = 0u with get, set
    member val LastScY = 0u with get, set
    member val LastScW = 0u with get, set
    member val LastScH = 0u with get, set
    /// Index size and bytes available past the bound offset.
    member val Index: struct (uint64 * uint64) voption = ValueNone with get, set

let private bufferOf (n: Node) : GpuBuffer = { Id = n.Real }
let private textureOf (n: Node) : GpuTexture = { Id = n.Real }
let private viewOf (n: Node) : GpuTextureView = { Id = n.Real }
let private samplerOf (n: Node) : GpuSampler = { Id = n.Real }
let private shaderOf (n: Node) : GpuShaderModule = { Id = n.Real }
let private layoutOf (n: Node) : GpuBindGroupLayout = { Id = n.Real }
let private groupOf (n: Node) : GpuBindGroup = { Id = n.Real }
let private renderPipelineOf (n: Node) : GpuRenderPipeline = { Id = n.Real }
let private computePipelineOf (n: Node) : GpuComputePipeline = { Id = n.Real }

// --- pure validation --------------------------------------------------------

let private require condition message = if not condition then invalidOp message
let private unwrap = function Ok value -> value | Error message -> invalidOp message
let private inRange (total: uint64) offset size = offset <= total && size <= total - offset
let private unit01 (x: float32) = x >= 0.f && x <= 1.f

let private isDepth = function
    | Depth16Unorm | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> true
    | _ -> false

let private texelBytes = function
    | R8Unorm -> 1UL
    | RG8Unorm | Depth16Unorm -> 2UL
    | RGBA16Float -> 8UL
    | RGBA32Float -> 16UL
    | _ -> 4UL

let private withoutSrgb = function
    | RGBA8UnormSrgb -> RGBA8Unorm
    | BGRA8UnormSrgb -> BGRA8Unorm
    | format -> format

let private vertexBytes = function
    | VertexFormat.Float32 | VertexFormat.Int32 | VertexFormat.Uint32 | VertexFormat.Unorm8x4 -> 4UL
    | VertexFormat.Float32x2 | VertexFormat.Int32x2 | VertexFormat.Uint32x2 -> 8UL
    | VertexFormat.Float32x3 | VertexFormat.Int32x3 | VertexFormat.Uint32x3 -> 12UL
    | VertexFormat.Float32x4 | VertexFormat.Int32x4 | VertexFormat.Uint32x4 -> 16UL

/// Approximate host memory retained for a descriptor.
let private metadata (text: string) entries = 256UL + 2UL * uint64 text.Length + 64UL * uint64 (entries: int)

let private cubeSlotBytes (slots: CubeSlots) =
    CubeSlotBytes * uint64 (slots.CubeTextures.Count + slots.CubeSamplers.Count)

let private mipExtent (extent: uint32) (level: int) = max 1u (extent >>> level)

let private checkTexture (d: TextureDescriptor) =
    require (d.Usage <> TextureUsage.None && uint32 d.Usage <= 31u) "Invalid texture usage"
    require (d.Width >= 1u && d.Width <= MaxTextureExtent && d.Height >= 1u && d.Height <= MaxTextureExtent
             && d.DepthOrArrayLayers >= 1u && d.DepthOrArrayLayers <= MaxTextureLayers) "Invalid texture dimensions"
    require (d.Dimension <> D1 || (d.Height = 1u && d.DepthOrArrayLayers = 1u && d.MipLevelCount = 1u)) "Invalid 1D texture"
    require (d.Dimension = D2 || not (isDepth d.Format)) "Depth textures must be 2D"
    require (d.Dimension <> TextureDimension.Cube || CubeRules.validTexture d) "Invalid cube texture"
    let largest = max (max d.Width d.Height) (if d.Dimension = D3 then d.DepthOrArrayLayers else 1u)
    let levels =
#if RBT
        let mutable v = largest
        let mutable bits = 0
        while v > 0u do
            bits <- bits + 1
            v <- v >>> 1
        bits
#else
        32 - System.Numerics.BitOperations.LeadingZeroCount largest
#endif
    require (d.MipLevelCount >= 1u && d.MipLevelCount <= uint32 levels) "Invalid mip level count"
    let mutable texels = 0UL
    for level in 0 .. int d.MipLevelCount - 1 do
        let layers = if d.Dimension = D3 then mipExtent d.DepthOrArrayLayers level else d.DepthOrArrayLayers
        texels <- texels + uint64 (mipExtent d.Width level) * uint64 (mipExtent d.Height level) * uint64 layers
    let bytes = texels * texelBytes d.Format
    require (bytes <= MaxResourceBytes) "Texture too large"
    bytes

/// Check a copy region in the base level of a texture; returns its byte count.
/// These copies cannot name a face, so cubes are written only by WriteTextureLayer.
let private checkRegion (d: TextureDescriptor) (x: uint32) (y: uint32) (w: uint32) (h: uint32) =
    require (d.Dimension <> TextureDimension.Cube) "Cube textures require layer writes"
    require (inRange (uint64 d.Width) (uint64 x) (uint64 w) && inRange (uint64 d.Height) (uint64 y) (uint64 h)) "Copy exceeds texture extent"
    uint64 w * uint64 h * texelBytes d.Format

/// Check the linear side of a texture copy; returns the explicit row pitch.
/// A zero pitch means tightly packed rows. Call checkRegion first to bound w.
let private checkRows total offset (pitch: uint32) format (w: uint32) (h: uint32) =
    let texel = texelBytes format
    let row = uint64 w * texel
    let stride = if pitch = 0u then row else uint64 pitch
    require (stride >= row && stride % texel = 0UL && offset % texel = 0UL) "Invalid row pitch or offset"
    let size = if w = 0u || h = 0u then 0UL else uint64 (h - 1u) * stride + row
    require (inRange total offset size) "Copy exceeds linear data"
    uint32 stride

let private checkLayout (d: BindGroupLayoutDescriptor) =
    require (d.Entries.Length <= MaxBindings) "Too many bindings"
    let seen = HashSet<uint32>()
    for e in d.Entries do
        require (e.Binding <= uint32 Int32.MaxValue && seen.Add e.Binding) "Invalid or repeated binding"
        require (e.Visibility <> ShaderStage.None && uint32 e.Visibility <= 7u) "Invalid binding visibility"

let private checkRenderPipeline (d: RenderPipelineDescriptor) =
    require (d.VertexBuffers.Length <= MaxVertexBuffers) "Too many vertex buffers"
    let locations = HashSet<uint32>()
    for layout in d.VertexBuffers do
        require (layout.ArrayStride <= MaxVertexStride) "Vertex stride too large"
        for a in layout.Attributes do
            require (a.Offset <= MaxVertexStride) "Vertex attribute offset too large"
            require (a.ShaderLocation < uint32 MaxVertexAttributes && locations.Add a.ShaderLocation) "Invalid or repeated vertex location"
    require (d.Targets.Length <= MaxColorTargets) "Too many color targets"
    require (d.Targets.Length > 0 || d.DepthStencil.IsSome) "Pipeline has no targets"
    for t in d.Targets do
        require (not (isDepth t.Format) && uint32 t.WriteMask <= 15u) "Invalid color target"
    match d.DepthStencil with
    | Some state -> require (isDepth state.Format) "Invalid depth format"
    | Option.None -> ()

/// Check a pipeline's cube samples against its group layouts and vertex shader.
let private checkCubePipeline (layouts: Entry<BindGroupLayoutEntry array> array) (vertex: ShaderInfo) (fragment: ShaderInfo) : CubeSlots =
    if fragment.CubeSamples.IsEmpty then noCubes
    else
        require (layouts.Length > 0) "Cube sampling requires bind group layout 0"
        let slots = layouts[0].Info
        let visible (binding: int) (kind: BindingType) =
            slots |> Array.exists (fun (e: BindGroupLayoutEntry) ->
                e.Binding = uint32 binding && e.Type = kind
                && (e.Visibility &&& ShaderStage.Fragment) <> ShaderStage.None)
        let cubes: CubeSlots =
            { CubeTextures = Set.map fst fragment.CubeSamples; CubeSamplers = Set.map snd fragment.CubeSamples }
        for binding in cubes.CubeTextures do
            require (visible binding BindingType.SampledTexture) "Cube texture does not match bind group layout 0"
        for binding in cubes.CubeSamplers do
            require (visible binding BindingType.Sampler) "Cube sampler does not match bind group layout 0"
        // Vertex shaders cannot sample cubes, so any texture they declare is 2D.
        for t in vertex.Declared do
            require (not (cubes.CubeTextures.Contains t.Binding)) "Texture binding is 2D in the vertex shader and cube in the fragment shader"
        cubes

/// Check that a group has cube views at exactly the bindings the pipeline samples as cubes.
let private checkGroupCubes (pipeline: PipelineInfo) (slot: uint32) (group: GroupInfo) =
    let expected = if slot = 0u then pipeline.ExpectedCubes else noCubes
    let provided = group.ProvidedCubes
    if not (expected.CubeTextures.IsEmpty && provided.CubeTextures.IsEmpty) then
        require (provided.CubeTextures = expected.CubeTextures) "Texture view dimension does not match the shader"
        require (Set.isSubset expected.CubeSamplers provided.CubeSamplers) "Sampler is not valid for cube sampling"

/// Validated invocations per workgroup, or zero for a graphics stage.
let private localInvocations (stage: Gpu.Ir.Stage) =
    match stage with
    | Gpu.Ir.Stage.Compute(x, y, z) ->
        let valid n = n > 0 && uint64 n <= MaxLocalInvocations
        // Bounding each dimension first keeps the product far from overflow.
        require (valid x && valid y && valid z) "Invalid compute local size"
        let invocations = uint64 x * uint64 y * uint64 z
        require (invocations <= MaxLocalInvocations) "Compute local size too large"
        invocations
    | _ -> 0UL

let private checkKernel (k: Gpu.Ir.Kernel) =
    require (k.SharedBytes >= 0 && k.SharedBytes <= MaxSharedBytes) "Invalid shader shared memory size"
    require (k.NextId >= 0 && k.NextId <= MaxValueIds) "Invalid shader value count"
    localInvocations k.Stage |> ignore

// Approximate host memory retained by decoded IR, linear in its size. Decoding
// has already bounded the nesting depth of types, constants and blocks.

let rec private typeBytes (t: Gpu.Ir.Ty) : uint64 =
    match t with
    | Gpu.Ir.Ty.Ptr inner -> 32UL + typeBytes inner
    | _ -> 64UL

let rec private constBytes (c: Gpu.Ir.Const) : uint64 =
    match c with
    | Gpu.Ir.CVec items -> 64UL + List.sumBy constBytes items
    | _ -> 64UL

// A backend without native matrix products may retain the expanded shader instead,
// so every product is also charged for its expansion, whichever backend is in use.
// extraIds accumulates the value ids those expansions would add; it is 64-bit so
// that it cannot wrap before kernelBytes checks it.

let rec private blockBytes (block: Gpu.Ir.Block) (extraIds: uint64[]) : uint64 =
    let mutable total = 32UL
    for instr in block.Instrs do
        total <- total + instrBytes instr extraIds
    total

and private instrBytes (instr: Gpu.Ir.Instr) (extraIds: uint64[]) : uint64 =
    let operands =
        match instr with
        | Gpu.Ir.Instr.Const(_, t, c) -> typeBytes t + constBytes c
        | Gpu.Ir.Instr.Compose(_, t, xs) -> typeBytes t + 32UL * uint64 xs.Length
        | Gpu.Ir.Instr.MatrixTimesVector(_, t, xs, _) ->
            let columns = xs.Length
            let rows =
                match t with
                | Gpu.Ir.Ty.Vec(_, rows) -> rows
                | _ -> invalidOp "Invalid matrix product type" // decoding already rejects this
            // One extra instruction per extra id, each typed no larger than t. Each column's
            // weight is splatted by a Compose listing it once per row; those lists are never
            // smaller than the product's own column list, so they are charged in its place.
            let extra = uint64 (Gpu.Ir.Lower.matrixProductExtraIds columns)
            extraIds.[0] <- extraIds.[0] + extra
            typeBytes t + 32UL * uint64 columns * uint64 rows + extra * (128UL + typeBytes t)
        | Gpu.Ir.Instr.If(_, thenBlock, elseBlock) -> blockBytes thenBlock extraIds + blockBytes elseBlock extraIds
        | Gpu.Ir.Instr.Loop body -> blockBytes body extraIds
        | Gpu.Ir.Instr.Bin(_, t, _, _, _)
        | Gpu.Ir.Instr.Un(_, t, _, _)
        | Gpu.Ir.Instr.Extract(_, t, _, _)
        | Gpu.Ir.Instr.Insert(_, t, _, _, _)
        | Gpu.Ir.Instr.Select(_, t, _, _, _)
        | Gpu.Ir.Instr.AllocLocal(_, t)
        | Gpu.Ir.Instr.LoadLocal(_, t, _)
        | Gpu.Ir.Instr.LoadInput(_, t, _)
        | Gpu.Ir.Instr.LoadBuiltin(_, t, _)
        | Gpu.Ir.Instr.LoadUniform(_, t, _, _)
        | Gpu.Ir.Instr.LoadUniformOffset(_, t, _, _, _)
        | Gpu.Ir.Instr.LoadBuffer(_, t, _, _)
        | Gpu.Ir.Instr.SampleTexture(_, t, _, _)
        | Gpu.Ir.Instr.SampleTextureLod(_, t, _, _, _)
        | Gpu.Ir.Instr.SampleTextureWithSampler(_, t, _, _, _)
        | Gpu.Ir.Instr.SampleTextureLodWithSampler(_, t, _, _, _, _)
        | Gpu.Ir.Instr.SampleCubeWithSampler(_, t, _, _, _)
        | Gpu.Ir.Instr.TexelFetch(_, t, _, _, _)
        | Gpu.Ir.Instr.TextureSize(_, t, _, _)
        | Gpu.Ir.Instr.Dfdx(_, t, _)
        | Gpu.Ir.Instr.Dfdy(_, t, _)
        | Gpu.Ir.Instr.LoadShared(_, t, _)
        | Gpu.Ir.Instr.AtomicBuffer(_, t, _, _, _, _)
        | Gpu.Ir.Instr.AtomicShared(_, t, _, _, _)
        | Gpu.Ir.Instr.LoadImage(_, t, _, _)
        | Gpu.Ir.Instr.SubgroupShuffle(_, t, _, _, _)
        | Gpu.Ir.Instr.SubgroupAdd(_, t, _)
        | Gpu.Ir.Instr.SubgroupMax(_, t, _)
        | Gpu.Ir.Instr.SubgroupBroadcast(_, t, _, _)
        | Gpu.Ir.Instr.MatrixMulAcc(_, t, _, _, _, _, _) -> typeBytes t
        | _ -> 0UL
    128UL + operands

/// Call checkKernel first to bound NextId.
let private kernelBytes (k: Gpu.Ir.Kernel) : uint64 =
    let extraIds = [| 0UL |]
    let body = blockBytes k.Body extraIds
    require (extraIds.[0] <= uint64 (MaxValueIds - k.NextId)) "Invalid shader value count"
    let decl name ty = metadata name 0 + typeBytes ty
    let inputs = k.Inputs |> List.sumBy (fun d -> decl d.Name d.Ty)
    let outputs = k.Outputs |> List.sumBy (fun d -> decl d.Name d.Ty)
    let uniforms = k.Uniforms |> List.sumBy (fun d -> decl d.Name d.Ty)
    let storage = k.Buffers |> List.sumBy (fun d -> decl d.Name d.ElementTy)
    let images = k.Textures |> List.sumBy (fun d -> metadata d.Name 0)
    metadata k.Name 0 + inputs + outputs + uniforms + storage + images + body

// --- connection -------------------------------------------------------------

/// One client's device. Owns the device and disposes it exactly once, either on
/// Dispose or on the first failed batch. With decodeDxbc, shader modules may also
/// be sent as DXBC, and with decodeSpirV as little-endian SPIR-V; each runs on
/// untrusted bytes while the connection is locked.
///
/// maxLiveBytes bounds the accounted bytes of all live resources and recordings,
/// across batches and including destroyed objects that are still referenced. It
/// must be from 1 to 2 GiB, the default; otherwise construction raises
/// ArgumentOutOfRangeException and the device remains the caller's.
type Connection
    (
        device: IGpuDevice,
        ?decodeDxbc: (byte[] -> Result<Gpu.Ir.Kernel, string>),
        ?maxLiveBytes: uint64,
        ?decodeSpirV: (byte[] -> Result<Gpu.Ir.Kernel, string>)
    ) as self =
    let liveLimit = defaultArg maxLiveBytes MaxLiveBytes
    do
        if liveLimit = 0UL || liveLimit > MaxLiveBytes then
            raise (ArgumentOutOfRangeException("maxLiveBytes", "Live byte limit must be from 1 to 2147483648"))

    let decodeCommands (bytes: byte[]) : Result<Command array, string> =
        Codec.decodeWithShaders decodeDxbc decodeSpirV bytes

    let gate = obj ()
    let mutable closed: string = null
    let mutable cleanupFailed = false
    let mutable lastSerial = 0UL
    let mutable lastHandle = 0UL
    let mutable objects = 0
    let mutable liveBytes = 0UL

    let buffers = FlatTable<Entry<BufferDescriptor>>()
    let textures = FlatTable<Entry<TextureDescriptor>>()
    let views = FlatTable<Entry<ViewInfo>>()
    /// Whether each sampler may be used with a cube.
    let samplers = FlatTable<Entry<bool>>()
    let shaders = FlatTable<Entry<ShaderInfo>>()
    let layouts = FlatTable<Entry<BindGroupLayoutEntry array>>()
    let groups = FlatTable<Entry<GroupInfo>>()
    let renderPipelines = FlatTable<Entry<PipelineInfo>>()
    let computePipelines = FlatTable<Entry<PipelineInfo>>()
    let commandBuffers = Dictionary<uint64, Recording>()

    // Planning state. Finished command buffers persist across batches, but an
    // open encoder or pass does not.
    let ops = ResizeArray<unit -> unit>()
    let submitted = ResizeArray<Recording>()
#if RBT
    let mutable grants: byte[][] = [||]
    let mutable rawFrame: byte[] = null
    let mutable rawGrantOffs: int[] = [||]
    let mutable rawGrantLens: int[] = [||]
    let mutable sliceTransferRbt: ISliceTransferRbt option = Option.None
#else
    let mutable grants: ReadOnlyMemory<byte>[] = [||]
#endif
    let mutable nextGrant = 0
    let mutable recording: Recording voption = ValueNone
    let mutable pass: Pass voption = ValueNone
    let mutable batchWork = 0UL
    let mutable pendingWork = 0UL
    /// When true, ExecuteFused executes validated ops immediately in a single pass.
    let mutable fusedDirect = false
    let mutable sawReadBuffer = false

    // Execution state.
    let fences = SimpleQueue<GpuFence>()
    let mutable fenceBudget = 0UL
    let mutable readback: byte[] option = Option.None
    let mutable encoder = Unchecked.defaultof<IGpuCommandEncoder>
    let mutable renderPass = Unchecked.defaultof<IGpuRenderPass>
    let mutable computePass = Unchecked.defaultof<IGpuComputePass>

    let emit (op: unit -> unit) =
        if fusedDirect then op () else ops.Add op

    // --- handles and lifetime ---

    let find (table: FlatTable<Entry<'T>>) (id: uint64) : Entry<'T> =
        match table.TryFind id with
        | ValueSome entry -> entry
        | ValueNone -> invalidOp "Unknown, stale or wrong-kind handle"

    /// Handles share one increasing space, so an ID is never reused or retyped.
    let claim (id: uint64) =
        require (id > lastHandle) "Handle is zero, reused or out of order"
        lastHandle <- id

    /// Charge live memory. liveBytes never exceeds liveLimit, so neither the
    /// subtraction nor the addition can wrap, however large the request.
    let allocate (bytes: uint64) =
        require (bytes <= liveLimit - liveBytes) "Resource memory limit exceeded"
        liveBytes <- liveBytes + bytes

    let retain (node: Node) = node.Refs <- node.Refs + 1

    let rec release (node: Node) =
        node.Refs <- node.Refs - 1
        if node.Refs = 0 then
            objects <- objects - 1
            liveBytes <- liveBytes - node.Cost
            emit (fun () -> node.Destroy())
            for dependency in node.Dependencies do release dependency

    let create (table: FlatTable<Entry<'T>>) id cost (dependencies: Node array) destroy (info: 'T) (build: unit -> uint64) =
        claim id
        require (objects < MaxObjects) "Too many live objects"
        allocate cost
        objects <- objects + 1
        for dependency in dependencies do retain dependency
        let node = Node(cost, dependencies, destroy)
        table.Add(id, { Node = node; Info = info })
        emit (fun () -> node.Real <- build ())

    let destroy (table: FlatTable<Entry<'T>>) id =
        let entry = find table id
        table.Remove id |> ignore
        release entry.Node

    let buffer (h: GpuBuffer) (usage: BufferUsage) =
        let entry = find buffers h.Id
        require ((entry.Info.Usage &&& usage) = usage) "Buffer lacks required usage"
        entry

    let texture (h: GpuTexture) (usage: TextureUsage) =
        let entry = find textures h.Id
        require ((entry.Info.Usage &&& usage) = usage) "Texture lacks required usage"
        entry

    let view (h: GpuTextureView) (usage: TextureUsage) =
        let entry = find views h.Id
        require ((entry.Info.Image.Info.Usage &&& usage) = usage) "Texture lacks required usage"
        entry

    let findLayouts (handles: GpuBindGroupLayout array) =
        require (handles.Length <= MaxBindGroups) "Too many bind group layouts"
        handles |> Array.map (fun h -> find layouts h.Id)

    // --- work and synchronization ---

    /// Account for work this batch causes immediately.
    let charge amount =
        require (amount <= MaxWork - batchWork) "Batch work limit exceeded"
        batchWork <- batchWork + amount

    let current () =
        match recording with
        | ValueSome r -> r
        | ValueNone -> invalidOp "No active encoder"

    /// Charge memory that lives until the active encoder's commands have completed.
    let recordBytes bytes =
        let r = current ()
        allocate bytes
        r.Bytes <- r.Bytes + bytes

    /// Account for work recorded into the active encoder.
    let record amount =
        let r = current ()
        let amount = amount + CommandWork
        require (amount <= MaxWork - pendingWork) "Recorded work limit exceeded"
        pendingWork <- pendingWork + amount
        r.Work <- r.Work + amount
        recordBytes CommandBytes

    /// Keep an object alive until the active encoder's commands have completed.
    let hold (node: Node) =
        if (current ()).Held.Add node then
            recordBytes ReferenceBytes
            retain node

    let waitFences () =
        while fences.Count > 0 do
            let start = getTimestamp ()
            let signaled = device.WaitFence(fences.Peek(), fenceBudget)
            let spent = elapsedNs start
            fenceBudget <- if spent >= fenceBudget then 0UL else fenceBudget - spent
            if not signaled then raise (TimeoutException "Backend fence wait timed out")
            fences.Dequeue() |> ignore

    /// Wait for earlier submissions, then drop their references. Used before host
    /// access, so backends never see it race with (or block on) queued GPU work.
    let settle () =
        if submitted.Count > 0 then
            emit waitFences
            for r in submitted do
                liveBytes <- liveBytes - r.Bytes
                for node in r.Held do release node
            submitted.Clear()

    // --- encoder and passes ---

    let outsidePass () =
        current () |> ignore
        require pass.IsNone "Command is not allowed inside a pass"

    let insidePass compute =
        match pass with
        | ValueSome p when p.Compute = compute -> p
        | _ -> invalidOp "Command requires an active pass of the matching kind"

    let beginRenderPass (desc: RenderPassDescriptor) =
        outsidePass ()
        require (desc.ColorAttachments.Length <= MaxColorTargets) "Too many color attachments"
        let targets = HashSet<Node>()
        let attach depth handle =
            let v = view handle TextureUsage.RenderAttachment
            require (v.Info.Attachable && isDepth v.Info.ViewFormat = depth) "Incompatible attachment view"
            require (targets.Add v.Info.Image.Node) "Aliased render attachment"
            v
        let colors =
            desc.ColorAttachments |> Array.map (fun (a: RenderPassColorAttachment) ->
                let c = a.ClearValue
                require (singleIsFinite c.R && singleIsFinite c.G && singleIsFinite c.B && singleIsFinite c.A) "Invalid clear color"
                attach false a.View)
        let depth =
            desc.DepthStencilAttachment |> Option.map (fun (a: RenderPassDepthStencilAttachment) ->
                require (a.DepthLoadOp <> LoadOp.Clear || unit01 a.DepthClearValue) "Invalid depth clear"
                attach true a.View)
        let all = match depth with Some d -> Array.append colors [| d |] | Option.None -> colors
        require (all.Length > 0) "Render pass has no attachments"
        let width, height = all[0].Info.ViewWidth, all[0].Info.ViewHeight
        for v in all do
            require (v.Info.ViewWidth = width && v.Info.ViewHeight = height) "Attachment dimensions differ"
        record (uint64 width * uint64 height * uint64 all.Length)
        recordBytes (metadata desc.Label all.Length)
        for v in all do hold v.Node
        let formats = colors |> Array.map (fun v -> v.Info.ViewFormat)
        let depthFormat = depth |> Option.map (fun v -> v.Info.ViewFormat)
        pass <- ValueSome(Pass(false, width, height, formats, depthFormat, targets))
        emit (fun () ->
            let backendColors =
                arrayMap2 (fun (a: RenderPassColorAttachment) (v: Entry<ViewInfo>) ->
                    ({ a with View = viewOf v.Node } : RenderPassColorAttachment)) desc.ColorAttachments colors
            let backendDepth =
                match desc.DepthStencilAttachment, depth with
                | Some a, Some v -> Some ({ a with View = viewOf v.Node } : RenderPassDepthStencilAttachment)
                | _ -> Option.None
            let backendDesc: RenderPassDescriptor =
                { ColorAttachments = backendColors; DepthStencilAttachment = backendDepth; Label = desc.Label }
            renderPass <- encoder.BeginRenderPass backendDesc)

    let setPipeline (p: Pass) (pipeline: Entry<PipelineInfo>) =
        record 0UL
        hold pipeline.Node
        p.Pipeline <- ValueSome pipeline.Info
        p.SentMask <- 0UL

    /// Check the groups the current pipeline needs and send any the backend lacks.
    /// Binding is deferred to here because clients may bind before setting a
    /// pipeline, while backends may need the pipeline's layout in order to bind.
    let bindGroups (p: Pass) =
        match p.Pipeline with
        | ValueNone -> invalidOp "No pipeline set"
        | ValueSome pipeline ->
            recordBytes pipeline.BindingChargeBytes
            let layouts = pipeline.Layouts
            let mutable i = 0
            while i < layouts.Length do
                let slot = uint32 i
                let bit = 1UL <<< i
                let layout = layouts.[i]
                if (p.GroupsMask &&& bit) <> 0UL then
                    let group = p.Groups.[i]
                    if Object.ReferenceEquals(group.Info.GroupLayout, layout.Node) then
                        let sent = (p.SentMask &&& bit) <> 0UL && Object.ReferenceEquals(p.Sent.[i], group.Node)
                        if not sent then
                            checkGroupCubes pipeline slot group.Info
                            let imgs = group.Info.Images
                            let mutable ii = 0
                            while ii < imgs.Length do
                                require (not (p.Targets.Contains imgs.[ii])) "Render attachment feedback loop"
                                ii <- ii + 1
                            p.Sent.[i] <- group.Node
                            p.SentMask <- p.SentMask ||| bit
                            if fusedDirect then
                                if p.Compute then computePass.SetBindGroup(slot, groupOf group.Node)
                                else renderPass.SetBindGroup(slot, groupOf group.Node)
                            else
                                if p.Compute then emit (fun () -> computePass.SetBindGroup(slot, groupOf group.Node))
                                else emit (fun () -> renderPass.SetBindGroup(slot, groupOf group.Node))
                    else require (layout.Info.Length = 0) "Missing or incompatible bind group"
                else require (layout.Info.Length = 0) "Missing or incompatible bind group"
                i <- i + 1
            pipeline

    /// Validate vertex/index bounds for a draw call (shared by both 2-phase and fused paths).
    let validateDraw indexed (count: uint32) (instances: uint32) (first: uint32) (firstInstance: uint32) : bool =
        let p = insidePass false
        let vertexEnd = uint64 first + uint64 count
        let instanceEnd = uint64 firstInstance + uint64 instances
        require (vertexEnd <= 0x100000000UL && instanceEnd <= 0x100000000UL) "Draw range overflow"
        record (uint64 count * uint64 instances)
        let pipeline = bindGroups p
        if indexed then
            match p.Index with
            | ValueSome(struct (size, available)) -> require (vertexEnd * size <= available) "Draw exceeds index buffer"
            | ValueNone -> invalidOp "Missing index buffer"
        let vLayouts = pipeline.VertexLayouts
        let vExtents = pipeline.VertexExtents
        let mutable i = 0
        while i < vLayouts.Length do
            let bit = 1UL <<< i
            if (p.VertexMask &&& bit) <> 0UL then
                if count > 0u && instances > 0u then
                    let layout = vLayouts.[i]
                    let available = p.VertexBytes.[i]
                    let last =
                        match layout.StepMode with
                        | VertexStepMode.Instance -> instanceEnd - 1UL
                        | VertexStepMode.Vertex -> if indexed then 0UL else vertexEnd - 1UL
                    require (inRange available (last * layout.ArrayStride) vExtents.[i]) "Draw exceeds vertex buffer"
            else invalidOp "Missing vertex buffer"
            i <- i + 1
        count > 0u && instances > 0u

    /// Vertices reached through an index buffer depend on GPU data, so for indexed
    /// draws only the index range and per-instance buffers are checked in full.
    let draw indexed (count: uint32) (instances: uint32) (first: uint32) (firstInstance: uint32) (op: unit -> unit) =
        if validateDraw indexed count instances first firstInstance then emit op

    // --- resource creation ---

    let createView (h: GpuTextureView) (source: GpuTexture) (d: TextureViewDescriptor) =
        let image = texture source TextureUsage.None
        let info = image.Info
        let layers = if info.Dimension = D3 then 1u else info.DepthOrArrayLayers
        require (d.BaseMipLevel < info.MipLevelCount && d.BaseArrayLayer < layers) "Invalid view base"
        // A zero count selects everything after the base; backends get it explicitly.
        let count requested available = if requested = 0u then available else requested
        let mipCount = count d.MipLevelCount (info.MipLevelCount - d.BaseMipLevel)
        let layerCount = count d.ArrayLayerCount (layers - d.BaseArrayLayer)
        require (mipCount <= info.MipLevelCount - d.BaseMipLevel && layerCount <= layers - d.BaseArrayLayer) "Invalid view range"
        let format = defaultArg d.Format info.Format
        require (withoutSrgb format = withoutSrgb info.Format) "Incompatible view format"
        let level = int d.BaseMipLevel
        let viewInfo =
            { Image = image; ViewFormat = format
              ViewWidth = mipExtent info.Width level; ViewHeight = mipExtent info.Height level
              Attachable = (info.Dimension = D2 && mipCount = 1u && layerCount = 1u) }
        let desc: TextureViewDescriptor =
            { Format = d.Format; BaseMipLevel = d.BaseMipLevel; MipLevelCount = mipCount
              BaseArrayLayer = d.BaseArrayLayer; ArrayLayerCount = layerCount }
        require (info.Dimension <> TextureDimension.Cube || CubeRules.validView info desc) "Invalid cube view"
        create views h.Id (metadata "" 0) [| image.Node |] (viewOf >> device.DestroyTextureView) viewInfo (fun () ->
            let real = device.CreateTextureView(textureOf image.Node, desc)
            real.Id)

    let resolve (kind: BindingType) (resource: BindGroupResource) : Bound =
        let sampler (h: GpuSampler) = find samplers h.Id
        let image h usage =
            let v = view h usage
            v.Node, [| v.Info.Image.Node |], v.Info.Image.Info.Dimension = TextureDimension.Cube
        match kind, resource with
        | (BindingType.UniformBuffer | BindingType.StorageBuffer _), BufferBinding(h, offset, size) ->
            let usage = match kind with BindingType.UniformBuffer -> BufferUsage.Uniform | _ -> BufferUsage.Storage
            let b = buffer h usage
            require (offset < b.Info.Size && offset % 4UL = 0UL) "Invalid buffer binding offset"
            // A zero size selects the rest of the buffer; backends get it explicitly.
            let size = if size = 0UL then b.Info.Size - offset else size
            require (inRange b.Info.Size offset size) "Buffer binding out of bounds"
            { Nodes = [| b.Node |]; Sampled = [||]; CubeView = false; CubeSampler = false
              Make = fun () -> BufferBinding(bufferOf b.Node, offset, size) }
        | BindingType.Sampler, SamplerBinding h ->
            let s = sampler h
            { Nodes = [| s.Node |]; Sampled = [||]; CubeView = false; CubeSampler = s.Info
              Make = fun () -> SamplerBinding(samplerOf s.Node) }
        | (BindingType.SampledTexture | BindingType.StorageTexture), TextureViewBinding h ->
            let usage = match kind with BindingType.StorageTexture -> TextureUsage.StorageBinding | _ -> TextureUsage.TextureBinding
            let v, sampled, cube = image h usage
            { Nodes = [| v |]; Sampled = sampled; CubeView = cube; CubeSampler = false
              Make = fun () -> TextureViewBinding(viewOf v) }
        | BindingType.CombinedImageSampler, CombinedImageSamplerBinding(h, samplerHandle) ->
            let v, sampled, cube = image h TextureUsage.TextureBinding
            require (not cube) "Cube textures require a separate sampler"
            let s = (sampler samplerHandle).Node
            { Nodes = [| v; s |]; Sampled = sampled; CubeView = false; CubeSampler = false
              Make = fun () -> CombinedImageSamplerBinding(viewOf v, samplerOf s) }
        | _ -> invalidOp "Resource does not match bind group layout"

    let createGroup (h: GpuBindGroup) (d: BindGroupDescriptor) =
        let layout = find layouts d.Layout.Id
        // Layout bindings are unique, so equal counts plus a match for each leaves no extras.
        require (d.Entries.Length = layout.Info.Length) "Wrong number of bindings"
        let bound =
            layout.Info |> Array.map (fun (slot: BindGroupLayoutEntry) ->
                match d.Entries |> Array.tryFind (fun (e: BindGroupEntry) -> e.Binding = slot.Binding) with
                | Some e -> resolve slot.Type e.Resource
                | Option.None -> invalidOp "Missing binding")
        let nodes =
            let mutable total = 1
            for b in bound do total <- total + b.Nodes.Length
            let out = Array.zeroCreate<Node> total
            out.[0] <- layout.Node
            let mutable k = 1
            for b in bound do
                for n in b.Nodes do
                    out.[k] <- n
                    k <- k + 1
            out
        let bindings = layout.Info |> Array.map (fun (slot: BindGroupLayoutEntry) -> slot.Binding)
        let cubes: CubeSlots =
            if bound |> Array.exists (fun b -> b.CubeView) then
                let having (test: Bound -> bool) =
                    let mutable s = Set.empty<int>
                    for i = 0 to bindings.Length - 1 do
                        if test bound.[i] then s <- Set.add (int bindings.[i]) s
                    s
                { CubeTextures = having (fun b -> b.CubeView); CubeSamplers = having (fun b -> b.CubeSampler) }
            else noCubes
        let info =
            let mutable imgTotal = 0
            for b in bound do imgTotal <- imgTotal + b.Sampled.Length
            let imgs = Array.zeroCreate<Node> imgTotal
            let mutable ik = 0
            for b in bound do
                for img in b.Sampled do
                    imgs.[ik] <- img
                    ik <- ik + 1
            { GroupLayout = layout.Node; Images = imgs
              ProvidedCubes = cubes }
        create groups h.Id (metadata d.Label nodes.Length + cubeSlotBytes cubes) nodes (groupOf >> device.DestroyBindGroup) info (fun () ->
            let entries = arrayMap2 (fun binding (b: Bound) -> ({ Binding = binding; Resource = b.Make() } : BindGroupEntry)) bindings bound
            let desc: BindGroupDescriptor = { Layout = layoutOf layout.Node; Entries = entries; Label = d.Label }
            let real = device.CreateBindGroup desc
            real.Id)

    let createShader (h: GpuShaderModule) (d: ShaderModuleDescriptor) =
        // The codec yields decoded, validated kernels; raw bytes get the same treatment.
        let kernel: Gpu.Ir.Kernel =
            match d.Source with
            | IrKernel kernel -> kernel
            | IrBytes bytes -> unwrap (Gpu.IrBinary.decode bytes)
        checkKernel kernel
        charge CompileWork
        let info: ShaderInfo =
            { Stage = kernel.Stage; Declared = kernel.Textures; CubeSamples = Gpu.Ir.TextureOps.cubeSamples kernel }
        let cost = metadata d.Label 0 + kernelBytes kernel + CubeSlotBytes * uint64 info.CubeSamples.Count
        let desc: ShaderModuleDescriptor = { Source = IrKernel kernel; Label = d.Label }
        create shaders h.Id cost [||] (shaderOf >> device.DestroyShaderModule) info (fun () ->
            let real: GpuShaderModule = unwrap (device.CreateShaderModule desc)
            real.Id)

#if !RBT
    /// The backend's stencil extension. Planning calls this, so a device without it
    /// rejects the batch before any backend work runs.
    let stencilDevice () : IStencilDevice =
        match box device with
        | :? IStencilDevice as extension -> extension
        | _ -> invalidOp "Device does not support stencil"

    /// The backend's layer upload extension, likewise resolved while planning.
    let layerWriter () : ITextureLayerWriter =
        match box device with
        | :? ITextureLayerWriter as extension -> extension
        | _ -> invalidOp "Device does not support cube textures"
#endif

    let createRenderPipeline (h: GpuRenderPipeline) (d: RenderPipelineDescriptor) (stencil: StencilState option) =
        checkRenderPipeline d
        let stencilBytes, build =
            match stencil with
            | Some state ->
                match d.DepthStencil with
                | Some depth when depth.Format = Depth24PlusStencil8 -> ()
                | _ -> invalidOp "Stencil pipeline requires a Depth24PlusStencil8 depth-stencil state"
#if RBT
                StencilStateBytes, (fun (desc: RenderPipelineDescriptor) -> device.CreateStencilRenderPipeline(desc, state))
#else
                let extension = stencilDevice ()
                StencilStateBytes, (fun (desc: RenderPipelineDescriptor) -> extension.CreateStencilRenderPipeline(desc, state))
#endif
            | Option.None -> 0UL, (fun (desc: RenderPipelineDescriptor) -> device.CreateRenderPipeline desc)
        let groupLayouts = findLayouts d.BindGroupLayouts
        let shader (s: GpuShaderModule) (stage: Gpu.Ir.Stage) =
            let entry = find shaders s.Id
            require (entry.Info.Stage = stage) "Shader stage does not match the pipeline"
            entry
        let vertexEntry = shader d.VertexShader Gpu.Ir.Stage.Vertex
        let fragmentEntry = d.FragmentShader |> Option.map (fun s -> shader s Gpu.Ir.Stage.Fragment)
        let cubes =
            match fragmentEntry with
            | Some f -> checkCubePipeline groupLayouts vertexEntry.Info f.Info
            | Option.None -> noCubes
        let vertex = vertexEntry.Node
        let fragment = fragmentEntry |> Option.map (fun f -> f.Node)
        let layoutNodes = groupLayouts |> Array.map (fun l -> l.Node)
        let nodes =
            let extra = match fragment with Some f -> [| vertex; f |] | Option.None -> [| vertex |]
            Array.append layoutNodes extra
        let vertexExtents =
            d.VertexBuffers |> Array.map (fun layout ->
                let mutable extent = 0UL
                for a in layout.Attributes do extent <- max extent (a.Offset + vertexBytes a.Format)
                extent)
        let mutable bindingCount = d.VertexBuffers.Length
        for l in groupLayouts do bindingCount <- bindingCount + l.Info.Length
        let info =
            { Layouts = groupLayouts; ExpectedCubes = cubes; VertexLayouts = d.VertexBuffers
              VertexExtents = vertexExtents
              BindingChargeBytes = ReferenceBytes * uint64 bindingCount
              ColorFormats = d.Targets |> Array.map (fun (t: ColorTargetState) -> t.Format)
              DepthFormat = d.DepthStencil |> Option.map (fun (s: DepthStencilState) -> s.Format)
              Invocations = 0UL }
        charge CompileWork
        let cost =
            metadata (d.Label + d.VertexEntryPoint + d.FragmentEntryPoint) (nodes.Length + MaxVertexAttributes)
            + stencilBytes + cubeSlotBytes cubes
        create renderPipelines h.Id cost nodes (renderPipelineOf >> device.DestroyRenderPipeline) info (fun () ->
            let desc: RenderPipelineDescriptor =
                { d with
                    BindGroupLayouts = Array.map layoutOf layoutNodes
                    VertexShader = shaderOf vertex
                    FragmentShader = Option.map shaderOf fragment }
            let real: GpuRenderPipeline = unwrap (build desc)
            real.Id)

    let createComputePipeline (h: GpuComputePipeline) (d: ComputePipelineDescriptor) =
        let groupLayouts = findLayouts d.BindGroupLayouts
        let entry = find shaders d.Shader.Id
        let invocations = localInvocations entry.Info.Stage
        require (invocations > 0UL) "Shader stage does not match the pipeline"
        let shader = entry.Node
        let layoutNodes = groupLayouts |> Array.map (fun l -> l.Node)
        let nodes = Array.append layoutNodes [| shader |]
        let mutable bindingCount = 0
        for l in groupLayouts do bindingCount <- bindingCount + l.Info.Length
        let info =
            { Layouts = groupLayouts; ExpectedCubes = noCubes; VertexLayouts = [||]; VertexExtents = [||]
              BindingChargeBytes = ReferenceBytes * uint64 bindingCount
              ColorFormats = [||]
              DepthFormat = Option.None; Invocations = invocations }
        charge CompileWork
        let cost = metadata (d.Label + d.EntryPoint) nodes.Length
        create computePipelines h.Id cost nodes (computePipelineOf >> device.DestroyComputePipeline) info (fun () ->
            let desc: ComputePipelineDescriptor =
                { BindGroupLayouts = Array.map layoutOf layoutNodes; Shader = shaderOf shader
                  EntryPoint = d.EntryPoint; Label = d.Label }
            let real: GpuComputePipeline = unwrap (device.CreateComputePipeline desc)
            real.Id)

    // --- host transfers and queue ---

#if RBT
    /// Each write consumes the next grant, so none can be repeated or skipped.
    let grant index : byte[] =
        require (index = nextGrant && index < grants.Length) "Invalid or out of order grant index"
        nextGrant <- nextGrant + 1
        grants[index]

    /// Zero-copy slice grant lookup for freestanding RBT-OS raw wire frames.
    let grantSlice index : struct (byte[] * int * int) =
        if not (isNull rawFrame) then
            require (index = nextGrant && index < rawGrantLens.Length) "Invalid or out of order grant index"
            nextGrant <- nextGrant + 1
            struct (rawFrame, rawGrantOffs.[index], rawGrantLens.[index])
        else
            let g = grant index
            struct (g, 0, g.Length)

    let totalGrantsCount () =
        if not (isNull rawFrame) then rawGrantLens.Length else grants.Length
#else
    let sliceTransfer =
        match device with
        | :? ISliceTransferDevice as st -> Some st
        | _ -> Option.None

    let asFullArray (mem: ReadOnlyMemory<byte>) : byte[] =
        let mutable seg = ArraySegment<byte>()
        if System.Runtime.InteropServices.MemoryMarshal.TryGetArray(mem, &seg)
           && seg.Offset = 0 && seg.Count = seg.Array.Length then
            seg.Array
        else
            mem.ToArray()

    /// Each write consumes the next grant, so none can be repeated or skipped.
    let grant index : ReadOnlyMemory<byte> =
        require (index = nextGrant && index < grants.Length) "Invalid or out of order grant index"
        nextGrant <- nextGrant + 1
        grants[index]
#endif

    let submit (handles: GpuCommandBuffer array) =
        let batch =
            handles |> Array.map (fun h ->
                match commandBuffers.TryGetValue h.Id with
                | true, r ->
                    // Removing here also rejects a buffer repeated within the array.
                    commandBuffers.Remove h.Id |> ignore
                    r
                | _ -> invalidOp "Unknown or already submitted command buffer")
        for r in batch do
            pendingWork <- pendingWork - r.Work
            charge r.Work
        if batch.Length > 0 then
            submitted.AddRange batch
            emit (fun () ->
                let real = batch |> Array.map (fun r -> ({ Id = r.Real } : GpuCommandBuffer))
                fences.Enqueue(device.Submit real))

    // --- planning ---

    let plan (command: Command) (isLast: bool) =
        match command with
        | Command.CreateBuffer(h, d) ->
            require (d.Usage <> BufferUsage.None && uint32 d.Usage <= 127u) "Invalid buffer usage"
            require (d.Size > 0UL && d.Size <= MaxResourceBytes) "Invalid buffer size"
            charge (d.Size / 4UL)
            create buffers h.Id (d.Size + metadata d.Label 0) [||] (bufferOf >> device.DestroyBuffer) d (fun () ->
                let real = device.CreateBuffer d
                real.Id)
        | Command.DestroyBuffer h -> destroy buffers h.Id
        | Command.WriteBuffer(h, offset, index) ->
            let b = buffer h BufferUsage.CopyDst
#if RBT
            let struct (data, srcOff, srcLen) = grantSlice index
            let size = uint64 srcLen
            require (inRange b.Info.Size offset size) "Buffer write out of bounds"
            charge (size / 4UL)
            if size > 0UL then
                settle ()
                match sliceTransferRbt with
                | Some st -> emit (fun () -> st.WriteBufferSlice(bufferOf b.Node, offset, data, srcOff, srcLen))
                | Option.None ->
                    let arr = if srcOff = 0 && srcLen = data.Length then data else Array.sub data srcOff srcLen
                    emit (fun () -> device.WriteBuffer(bufferOf b.Node, offset, arr))
#else
            let data = grant index
            let size = uint64 data.Length
            require (inRange b.Info.Size offset size) "Buffer write out of bounds"
            charge (size / 4UL)
            if size > 0UL then
                settle ()
                match sliceTransfer with
                | Some st -> emit (fun () -> st.WriteBufferMemory(bufferOf b.Node, offset, data))
                | Option.None ->
                    let arr = asFullArray data
                    emit (fun () -> device.WriteBuffer(bufferOf b.Node, offset, arr))
#endif
        | Command.ReadBuffer(h, offset, length) ->
            require isLast "ReadBuffer must be the last command of a batch"
            require (length >= 0 && length <= MaxGrantBytes) "Invalid read length"
            let b = buffer h BufferUsage.None
            require (inRange b.Info.Size offset (uint64 length)) "Buffer read out of bounds"
            settle ()
            emit (fun () ->
                let data = Array.zeroCreate<byte> length
                if length > 0 then device.ReadBuffer(bufferOf b.Node, offset, data)
                readback <- Some data)

        | Command.CreateTexture(h, d) ->
            let bytes = checkTexture d
#if !RBT
            if d.Dimension = TextureDimension.Cube then layerWriter () |> ignore
#endif
            charge (bytes / 4UL)
            create textures h.Id (bytes + metadata d.Label 0) [||] (textureOf >> device.DestroyTexture) d (fun () ->
                let real = device.CreateTexture d
                real.Id)
        | Command.DestroyTexture h -> destroy textures h.Id
        | Command.WriteTexture(h, index, pitch, w, height) ->
            let t = texture h TextureUsage.CopyDst
#if RBT
            let struct (data, srcOff, srcLen) = grantSlice index
            let bytes = checkRegion t.Info 0u 0u w height
            let pitch = checkRows (uint64 srcLen) 0UL pitch t.Info.Format w height
            charge (max bytes (uint64 srcLen) / 4UL)
            if bytes > 0UL then
                settle ()
                match sliceTransferRbt with
                | Some st -> emit (fun () -> st.WriteTextureSlice(textureOf t.Node, data, srcOff, srcLen, pitch, w, height))
                | Option.None ->
                    let arr = if srcOff = 0 && srcLen = data.Length then data else Array.sub data srcOff srcLen
                    emit (fun () -> device.WriteTexture(textureOf t.Node, arr, pitch, w, height))
#else
            let data = grant index
            let bytes = checkRegion t.Info 0u 0u w height
            let pitch = checkRows (uint64 data.Length) 0UL pitch t.Info.Format w height
            // Backends may stage the whole grant, not only the addressed rows.
            charge (max bytes (uint64 data.Length) / 4UL)
            if bytes > 0UL then
                settle ()
                match sliceTransfer with
                | Some st -> emit (fun () -> st.WriteTextureMemory(textureOf t.Node, data, pitch, w, height))
                | Option.None ->
                    let arr = asFullArray data
                    emit (fun () -> device.WriteTexture(textureOf t.Node, arr, pitch, w, height))
#endif
        | Command.WriteTextureLayer(h, layer, index, offset, pitch, x, y, w, height) ->
            let t = texture h TextureUsage.CopyDst
#if RBT
            let struct (data, srcOff, srcLen) = grantSlice index
            let size = uint64 srcLen
            require (CubeRules.validWrite t.Info layer size offset pitch x y w height) "Invalid cube texture write"
            charge (size / 4UL)
            settle ()
            match sliceTransferRbt with
            | Some st -> emit (fun () -> st.WriteTextureLayerSlice(textureOf t.Node, layer, data, srcOff, srcLen, offset, pitch, x, y, w, height))
            | Option.None ->
                let arr = if srcOff = 0 && srcLen = data.Length then data else Array.sub data srcOff srcLen
                emit (fun () -> device.WriteTextureLayer(textureOf t.Node, layer, arr, offset, pitch, x, y, w, height))
#else
            let data = grant index
            let size = uint64 data.Length
            require (CubeRules.validWrite t.Info layer size offset pitch x y w height) "Invalid cube texture write"
            let writer = layerWriter ()
            // As for WriteTexture, charge the whole grant.
            charge (size / 4UL)
            settle ()
            match sliceTransfer with
            | Some st -> emit (fun () -> st.WriteTextureLayerMemory(textureOf t.Node, layer, data, offset, pitch, x, y, w, height))
            | Option.None ->
                let arr = asFullArray data
                emit (fun () -> writer.WriteTextureLayer(textureOf t.Node, layer, arr, offset, pitch, x, y, w, height))
#endif
        | Command.CreateTextureView(h, source, d) -> createView h source d
        | Command.DestroyTextureView h -> destroy views h.Id
        | Command.CreateSampler(h, d) ->
            require (d.MaxAnisotropy >= 0.f && d.MaxAnisotropy <= 16.f) "Invalid sampler anisotropy"
            create samplers h.Id (metadata "" 0) [||] (samplerOf >> device.DestroySampler) (CubeRules.validSampler d) (fun () ->
                let real = device.CreateSampler d
                real.Id)
        | Command.DestroySampler h -> destroy samplers h.Id
        | Command.CreateShaderModule(h, d) -> createShader h d
        | Command.DestroyShaderModule h -> destroy shaders h.Id
        | Command.CreateBindGroupLayout(h, d) ->
            checkLayout d
            create layouts h.Id (metadata d.Label d.Entries.Length) [||] (layoutOf >> device.DestroyBindGroupLayout) d.Entries (fun () ->
                let real = device.CreateBindGroupLayout d
                real.Id)
        | Command.DestroyBindGroupLayout h -> destroy layouts h.Id
        | Command.CreateBindGroup(h, d) -> createGroup h d
        | Command.DestroyBindGroup h -> destroy groups h.Id
        | Command.CreateRenderPipeline(h, d) -> createRenderPipeline h d Option.None
        | Command.CreateStencilRenderPipeline(h, d, stencil) -> createRenderPipeline h d (Some stencil)
        | Command.DestroyRenderPipeline h -> destroy renderPipelines h.Id
        | Command.CreateComputePipeline(h, d) -> createComputePipeline h d
        | Command.DestroyComputePipeline h -> destroy computePipelines h.Id

        | Command.BeginEncoder ->
            require recording.IsNone "An encoder is already active"
            recording <- ValueSome(Recording())
            record 0UL
            emit (fun () -> encoder <- device.CreateCommandEncoder())
        | Command.Finish h ->
            outsidePass ()
            claim h.Id
            let r = current ()
            commandBuffers.Add(h.Id, r)
            recording <- ValueNone
            emit (fun () ->
                let real = encoder.Finish()
                r.Real <- real.Id)
        | Command.BeginRenderPass d -> beginRenderPass d
        | Command.BeginComputePass label ->
            outsidePass ()
            record 0UL
            recordBytes (metadata label 0)
            pass <- ValueSome(Pass(true, 0u, 0u, [||], Option.None, HashSet<Node>()))
            emit (fun () -> computePass <- encoder.BeginComputePass label)
        | Command.EndRenderPass ->
            insidePass false |> ignore
            pass <- ValueNone
            emit (fun () -> renderPass.End())
        | Command.EndComputePass ->
            insidePass true |> ignore
            pass <- ValueNone
            emit (fun () -> computePass.End())
        | Command.PrepareSampledTexture h ->
            outsidePass ()
            let t = texture h TextureUsage.TextureBinding
            record 0UL
            hold t.Node
            emit (fun () -> encoder.PrepareSampledTexture(textureOf t.Node))
        | Command.CopyBufferToBuffer(source, sourceOffset, target, targetOffset, size) ->
            outsidePass ()
            let s = buffer source BufferUsage.CopySrc
            let t = buffer target BufferUsage.CopyDst
            require (inRange s.Info.Size sourceOffset size && inRange t.Info.Size targetOffset size) "Buffer copy out of bounds"
            require (source.Id <> target.Id || sourceOffset + size <= targetOffset || targetOffset + size <= sourceOffset) "Overlapping buffer copy"
            record (size / 4UL)
            if size > 0UL then
                hold s.Node
                hold t.Node
                emit (fun () -> encoder.CopyBufferToBuffer(bufferOf s.Node, sourceOffset, bufferOf t.Node, targetOffset, size))
        | Command.CopyBufferToTexture(source, offset, pitch, target, x, y, w, height) ->
            outsidePass ()
            let s = buffer source BufferUsage.CopySrc
            let t = texture target TextureUsage.CopyDst
            let bytes = checkRegion t.Info x y w height
            let pitch = checkRows s.Info.Size offset pitch t.Info.Format w height
            record (bytes / 4UL)
            if bytes > 0UL then
                hold s.Node
                hold t.Node
                emit (fun () -> encoder.CopyBufferToTexture(bufferOf s.Node, offset, pitch, textureOf t.Node, x, y, w, height))
        | Command.CopyTextureToBuffer(source, x, y, w, height, target, offset, pitch) ->
            outsidePass ()
            let s = texture source TextureUsage.CopySrc
            let t = buffer target BufferUsage.CopyDst
            let bytes = checkRegion s.Info x y w height
            let pitch = checkRows t.Info.Size offset pitch s.Info.Format w height
            record (bytes / 4UL)
            if bytes > 0UL then
                hold s.Node
                hold t.Node
                emit (fun () -> encoder.CopyTextureToBuffer(textureOf s.Node, x, y, w, height, bufferOf t.Node, offset, pitch))
        | Command.CopyTextureToTexture(source, target, w, height) ->
            outsidePass ()
            let s = texture source TextureUsage.CopySrc
            let t = texture target TextureUsage.CopyDst
            require (source.Id <> target.Id && s.Info.Format = t.Info.Format) "Incompatible texture copy"
            let bytes = checkRegion s.Info 0u 0u w height
            checkRegion t.Info 0u 0u w height |> ignore
            record (bytes / 4UL)
            if bytes > 0UL then
                hold s.Node
                hold t.Node
                emit (fun () -> encoder.CopyTextureToTexture(textureOf s.Node, textureOf t.Node, w, height))

        | Command.SetRenderPipeline h ->
            let p = insidePass false
            let pipeline = find renderPipelines h.Id
            require (pipeline.Info.ColorFormats = p.Colors) "Pipeline color targets do not match the pass"
            require (pipeline.Info.DepthFormat.IsNone || pipeline.Info.DepthFormat = p.Depth) "Pipeline depth format does not match the pass"
            setPipeline p pipeline
            emit (fun () -> renderPass.SetPipeline(renderPipelineOf pipeline.Node))
        | Command.SetComputePipeline h ->
            let p = insidePass true
            let pipeline = find computePipelines h.Id
            setPipeline p pipeline
            emit (fun () -> computePass.SetPipeline(computePipelineOf pipeline.Node))
        | Command.SetBindGroup(slot, h) ->
            match pass with
            | ValueNone -> invalidOp "SetBindGroup requires an active pass"
            | ValueSome p ->
                require (slot < uint32 MaxBindGroups) "Invalid bind group slot"
                let group = find groups h.Id
                record 0UL
                hold group.Node
                p.Groups.[int slot] <- group
                p.GroupsMask <- p.GroupsMask ||| (1UL <<< int slot)
        | Command.SetVertexBuffer(slot, h, offset) ->
            let p = insidePass false
            require (slot < uint32 MaxVertexBuffers) "Invalid vertex buffer slot"
            let b = buffer h BufferUsage.Vertex
            require (offset < b.Info.Size) "Vertex buffer offset out of bounds"
            record 0UL
            hold b.Node
            p.VertexBytes.[int slot] <- b.Info.Size - offset
            p.VertexMask <- p.VertexMask ||| (1UL <<< int slot)
            emit (fun () -> renderPass.SetVertexBuffer(slot, bufferOf b.Node, offset))
        | Command.SetIndexBuffer(h, format, offset) ->
            let p = insidePass false
            let b = buffer h BufferUsage.Index
            let size = match format with IndexFormat.Uint16 -> 2UL | IndexFormat.Uint32 -> 4UL
            require (offset < b.Info.Size && offset % size = 0UL) "Invalid index buffer offset"
            record 0UL
            hold b.Node
            p.Index <- ValueSome(struct (size, b.Info.Size - offset))
            emit (fun () -> renderPass.SetIndexBuffer(bufferOf b.Node, format, offset))
        | Command.SetViewport(x, y, w, height, near, far) ->
            insidePass false |> ignore
            require (singleIsFinite x && singleIsFinite y && singleIsFinite w && singleIsFinite height
                     && w >= 0.f && height >= 0.f && unit01 near && unit01 far) "Invalid viewport"
            record 0UL
            emit (fun () -> renderPass.SetViewport(x, y, w, height, near, far))
        | Command.SetScissorRect(x, y, w, height) ->
            let p = insidePass false
            require (inRange (uint64 p.Width) (uint64 x) (uint64 w) && inRange (uint64 p.Height) (uint64 y) (uint64 height)) "Scissor exceeds render target"
            record 0UL
            emit (fun () -> renderPass.SetScissorRect(x, y, w, height))
        | Command.SetBlendConstant c ->
            insidePass false |> ignore
            require (singleIsFinite c.R && singleIsFinite c.G && singleIsFinite c.B && singleIsFinite c.A) "Invalid blend constant"
            record 0UL
            emit (fun () -> renderPass.SetBlendConstant c)
        | Command.SetStencilReference value ->
            insidePass false |> ignore
            record 0UL
            emit (fun () -> renderPass.SetStencilReference value)
        | Command.SetStencilReferences(front, back) ->
            let p = insidePass false
            require (p.Depth = Some Depth24PlusStencil8) "Stencil references require a Depth24PlusStencil8 attachment"
#if !RBT
            stencilDevice () |> ignore
#endif
            record 0UL
            // The backend pass exists only during execution, so it is tested there.
            emit (fun () ->
#if RBT
                renderPass.SetStencilReferences(front, back)
#else
                match box renderPass with
                | :? IStencilRenderPass as extension -> extension.SetStencilReferences(front, back)
                | _ -> invalidOp "Render pass does not support separate stencil references"
#endif
                )
        | Command.Draw(count, instances, first, firstInstance) ->
            draw false count instances first firstInstance (fun () ->
                renderPass.Draw(count, instances, first, firstInstance))
        | Command.DrawIndexed(count, instances, first, baseVertex, firstInstance) ->
            draw true count instances first firstInstance (fun () ->
                renderPass.DrawIndexed(count, instances, first, baseVertex, firstInstance))
        | Command.DispatchWorkgroups(x, y, z) ->
            let p = insidePass true
            require (x <= 65535u && y <= 65535u && z <= 65535u) "Dispatch dimensions too large"
            let pipeline = bindGroups p
            // Under 2^48 workgroups of at most 2^10 invocations, so this cannot overflow.
            let invocations = uint64 x * uint64 y * uint64 z * pipeline.Invocations
            record invocations
            if invocations > 0UL then emit (fun () -> computePass.DispatchWorkgroups(x, y, z))

        | Command.Submit handles -> submit handles
        | Command.WaitIdle ->
            settle ()
            emit (fun () -> device.WaitIdle())

    let dropEncoder () =
        encoder <- Unchecked.defaultof<IGpuCommandEncoder>
        renderPass <- Unchecked.defaultof<IGpuRenderPass>
        computePass <- Unchecked.defaultof<IGpuComputePass>

#if !RBT
    let runView (view: BatchView) (present: uint64 voption) : byte[] option * (GpuTexture * TextureDescriptor) option =
        // The nonzero check also stops the expected serial from wrapping.
        require (view.Serial <> 0UL && view.Serial = lastSerial + 1UL) "Unexpected batch serial"
        lastSerial <- view.Serial
        require (view.Commands.Length <= MaxCommandBytes) "Invalid command stream"
        require (not (isNull view.Grants) && view.Grants.Length <= MaxGrants) "Invalid grant table"
        grants <- view.Grants
        nextGrant <- 0
        let mutable granted = 0UL
        for data in grants do
            granted <- granted + uint64 data.Length
        require (granted <= uint64 MaxGrantBytes) "Grants too large"
        let commands: Command array =
            unwrap (Codec.decodeMemoryWithShaders decodeDxbc decodeSpirV view.Commands)
        require (commands.Length <= MaxCommands) "Too many commands"

        batchWork <- 0UL
        fenceBudget <- FenceBudgetNs
        readback <- Option.None
        for i in 0 .. commands.Length - 1 do plan (commands[i]) (i = commands.Length - 1)
        require (recording.IsNone && pass.IsNone) "Batch ends with an open encoder or pass"
        require (nextGrant = grants.Length) "Unused grant"
        let target =
            match present with
            | ValueSome id when id <> 0UL ->
                if commands.Length > 0 then
                    match commands.[commands.Length - 1] with
                    | Command.ReadBuffer _ -> invalidOp "Cannot read back and present in the same batch"
                    | _ -> ()
                Some(texture ({ Id = id } : GpuTexture) TextureUsage.RenderAttachment)
            | _ -> Option.None
        settle ()
        if present.IsSome then emit (fun () -> device.WaitIdle())

        for op in ops do op ()
        ops.Clear()
        dropEncoder ()
        grants <- [||]
        let result = readback
        readback <- Option.None
        result, (target |> Option.map (fun t -> (textureOf t.Node, t.Info)))
#endif

    /// With present set, also idle the device before returning and, for a nonzero
    /// ID, resolve the texture that is live under it once the batch has run.
    let run (batch: Batch) (present: uint64 voption) : byte[] option * (GpuTexture * TextureDescriptor) option =
        require (not (isNull (box batch))) "Missing batch"
        require (not (isNull batch.Commands) && batch.Commands.Length <= MaxCommandBytes) "Invalid command stream"
        require (not (isNull batch.Grants) && batch.Grants.Length <= MaxGrants) "Invalid grant table"
#if RBT
        require (batch.Serial <> 0UL && batch.Serial = lastSerial + 1UL) "Unexpected batch serial"
        lastSerial <- batch.Serial
        let mutable granted = 0UL
        for g in batch.Grants do
            require (not (isNull g)) "Missing grant"
            granted <- granted + uint64 g.Length
        require (granted <= uint64 MaxGrantBytes) "Grants too large"
        grants <- batch.Grants
        nextGrant <- 0
        let commands: Command array =
            unwrap (Codec.decodeWithShaders decodeDxbc decodeSpirV batch.Commands)
        require (commands.Length <= MaxCommands) "Too many commands"

        batchWork <- 0UL
        fenceBudget <- FenceBudgetNs
        readback <- Option.None
        for i in 0 .. commands.Length - 1 do plan (commands[i]) (i = commands.Length - 1)
        require (recording.IsNone && pass.IsNone) "Batch ends with an open encoder or pass"
        require (nextGrant = grants.Length) "Unused grant"
        let target =
            match present with
            | ValueSome id when id <> 0UL ->
                if commands.Length > 0 then
                    match commands.[commands.Length - 1] with
                    | Command.ReadBuffer _ -> invalidOp "Cannot read back and present in the same batch"
                    | _ -> ()
                Some(texture ({ Id = id } : GpuTexture) TextureUsage.RenderAttachment)
            | _ -> Option.None
        settle ()
        if present.IsSome then emit (fun () -> device.WaitIdle())

        for op in ops do op ()
        ops.Clear()
        dropEncoder ()
        grants <- [||]
        let result = readback
        readback <- Option.None
        result, (target |> Option.map (fun t -> (textureOf t.Node, t.Info)))
#else
        let mems = Array.zeroCreate<ReadOnlyMemory<byte>> batch.Grants.Length
        for i in 0 .. batch.Grants.Length - 1 do
            let g = batch.Grants.[i]
            require (not (isNull g)) "Missing grant"
            mems.[i] <- ReadOnlyMemory<byte>(g)
        let view: BatchView =
            { Serial = batch.Serial
              Commands = ReadOnlyMemory<byte>(batch.Commands)
              Grants = mems }
        runView view present
#endif

    /// Drop all connection state, then idle and dispose the device exactly once.
    /// This blocks for as long as the backend's WaitIdle and Dispose do. It never
    /// throws: cleanup failures are appended to the closed reason and returned, but
    /// only by the call that did the cleanup. cleanupFailed records them for good.
    let close (reason: string) : exn option =
        if not (isNull closed) then Option.None
        else
            // Set before cleaning up, so that a reentrant close does nothing.
            closed <- (if String.IsNullOrEmpty reason then "Unknown failure" else reason)
            ops.Clear()
            submitted.Clear()
            fences.Clear()
            buffers.Clear()
            textures.Clear()
            views.Clear()
            samplers.Clear()
            shaders.Clear()
            layouts.Clear()
            groups.Clear()
            renderPipelines.Clear()
            computePipelines.Clear()
            commandBuffers.Clear()
            objects <- 0
            liveBytes <- 0UL
            pendingWork <- 0UL
            grants <- [||]
            readback <- Option.None
            recording <- ValueNone
            pass <- ValueNone
            dropEncoder ()
            let errors = ResizeArray<exn>()
            try device.WaitIdle() with error -> errors.Add error
#if !RBT
            try device.Dispose() with error -> errors.Add error
#endif
            if errors.Count = 0 then Option.None
            else
                cleanupFailed <- true
                // The message includes those of the inner exceptions.
#if RBT
                let failure = InvalidOperationException("Device cleanup failed")
#else
                let failure = AggregateException("Device cleanup failed", errors)
#endif
                closed <- closed + "; " + failure.Message
                Some(failure :> exn)

    /// Single-pass fused execution over raw byte[] command stream: streams, validates,
    /// and dispatches directly to the backend device with zero Command[] and zero ops closures.
    let runFusedBytes (serial: uint64) (cmdBytes: byte[]) (cmdOffset: int) (cmdLen: int) (present: uint64 voption)
        : byte[] option * (GpuTexture * TextureDescriptor) option =
        require (serial <> 0UL && serial = lastSerial + 1UL) "Unexpected batch serial"
        lastSerial <- serial
        require (cmdLen <= MaxCommandBytes) "Invalid command stream"
        nextGrant <- 0
        batchWork <- 0UL
        fenceBudget <- FenceBudgetNs
        readback <- Option.None
        sawReadBuffer <- false
        fusedDirect <- true
        try
            let count = unwrap (Codec.streamDecodeRange decodeDxbc decodeSpirV cmdBytes cmdOffset cmdLen (self :> Codec.ICommandSink))
            require (count <= MaxCommands) "Too many commands"
            require (recording.IsNone && pass.IsNone) "Batch ends with an open encoder or pass"
#if RBT
            require (nextGrant = totalGrantsCount ()) "Unused grant"
#else
            require (nextGrant = grants.Length) "Unused grant"
#endif
            let target =
                match present with
                | ValueSome id when id <> 0UL ->
                    if sawReadBuffer then invalidOp "Cannot read back and present in the same batch"
                    Some(texture ({ Id = id } : GpuTexture) TextureUsage.RenderAttachment)
                | _ -> Option.None
            settle ()
            if present.IsSome then device.WaitIdle()
            dropEncoder ()
            grants <- [||]
#if RBT
            rawFrame <- null
            rawGrantOffs <- [||]
            rawGrantLens <- [||]
#endif
            let result = readback
            readback <- Option.None
            result, (target |> Option.map (fun t -> (textureOf t.Node, t.Info)))
        finally
            fusedDirect <- false
#if RBT
            rawFrame <- null
            rawGrantOffs <- [||]
            rawGrantLens <- [||]
#endif

#if RBT
    let runRawFused (serial: uint64) (frame: byte[]) (cmdOff: int) (cmdLen: int) (gOffs: int[]) (gLens: int[]) (present: uint64 voption)
        : byte[] option * (GpuTexture * TextureDescriptor) option =
        require (not (isNull frame) && cmdOff >= 0 && cmdLen >= 0 && cmdOff + cmdLen <= frame.Length) "Invalid raw command slice"
        require (gOffs.Length = gLens.Length && gLens.Length <= MaxGrants) "Invalid grant table"
        let mutable granted = 0UL
        for i = 0 to gLens.Length - 1 do
            let l = gLens.[i]
            require (l >= 0 && gOffs.[i] >= 0 && gOffs.[i] + l <= frame.Length) "Grant slice out of bounds"
            granted <- granted + uint64 l
        require (granted <= uint64 MaxGrantBytes) "Grants too large"
        rawFrame <- frame
        rawGrantOffs <- gOffs
        rawGrantLens <- gLens
        runFusedBytes serial frame cmdOff cmdLen present
#endif

#if !RBT
    let runViewFused (view: BatchView) (present: uint64 voption) : byte[] option * (GpuTexture * TextureDescriptor) option =
        require (not (isNull view.Grants) && view.Grants.Length <= MaxGrants) "Invalid grant table"
        grants <- view.Grants
        let mutable granted = 0UL
        for i = 0 to grants.Length - 1 do
            granted <- granted + uint64 grants.[i].Length
        require (granted <= uint64 MaxGrantBytes) "Grants too large"
        let mutable seg = ArraySegment<byte>()
        if System.Runtime.InteropServices.MemoryMarshal.TryGetArray(view.Commands, &seg) then
            runFusedBytes view.Serial seg.Array seg.Offset seg.Count present
        else
            let arr = view.Commands.ToArray()
            runFusedBytes view.Serial arr 0 arr.Length present
#endif

    let runFused (batch: Batch) (present: uint64 voption) : byte[] option * (GpuTexture * TextureDescriptor) option =
        require (not (isNull (box batch))) "Missing batch"
        require (not (isNull batch.Commands) && batch.Commands.Length <= MaxCommandBytes) "Invalid command stream"
        require (not (isNull batch.Grants) && batch.Grants.Length <= MaxGrants) "Invalid grant table"
#if RBT
        let mutable granted = 0UL
        for g in batch.Grants do
            require (not (isNull g)) "Missing grant"
            granted <- granted + uint64 g.Length
        require (granted <= uint64 MaxGrantBytes) "Grants too large"
        rawFrame <- null
        grants <- batch.Grants
        runFusedBytes batch.Serial batch.Commands 0 batch.Commands.Length present
#else
        let mems = Array.zeroCreate<ReadOnlyMemory<byte>> batch.Grants.Length
        for i in 0 .. batch.Grants.Length - 1 do
            let g = batch.Grants.[i]
            require (not (isNull g)) "Missing grant"
            mems.[i] <- ReadOnlyMemory<byte>(g)
        let view: BatchView =
            { Serial = batch.Serial
              Commands = ReadOnlyMemory<byte>(batch.Commands)
              Grants = mems }
        runViewFused view present
#endif

#if !RBT
    let executeView (view: BatchView) (present: uint64 voption) =
        lock gate (fun () ->
            if not (isNull closed) then Error("Connection closed: " + closed)
            else
                try Ok(runView view present)
                with error ->
                    close error.Message |> ignore // closed includes any cleanup failure
                    Error closed)

    let executeViewFused (view: BatchView) (present: uint64 voption) =
        lock gate (fun () ->
            if not (isNull closed) then Error("Connection closed: " + closed)
            else
                try Ok(runViewFused view present)
                with error ->
                    close error.Message |> ignore
                    Error closed)
#endif

    let execute (batch: Batch) (present: uint64 voption) =
        withLock gate (fun () ->
            if not (isNull closed) then Error("Connection closed: " + closed)
            else
                try Ok(run batch present)
                with error ->
                    close error.Message |> ignore // closed includes any cleanup failure
                    Error closed)

    let executeFused (batch: Batch) (present: uint64 voption) =
        withLock gate (fun () ->
            if not (isNull closed) then Error("Connection closed: " + closed)
            else
                try Ok(runFused batch present)
                with error ->
                    close error.Message |> ignore
                    Error closed)

    /// Validate and run one batch, returning after its backend work has completed.
    /// Any error closes the connection, and every later batch is refused. The error
    /// is the original failure, followed by any failure to clean up the device.
    member _.Execute(batch: Batch) : Completion =
        let serial = if isNull (box batch) then 0UL else batch.Serial
        let outcome = execute batch ValueNone |> resultMap fst
        { Serial = serial; Outcome = outcome }

    /// Single-pass fused streaming Execute: decodes, validates, and dispatches
    /// directly to the backend device without intermediate Command[] or ops closures.
    /// Any error still fails closed and disposes the connection.
    member _.ExecuteFused(batch: Batch) : Completion =
        let serial = if isNull (box batch) then 0UL else batch.Serial
        let outcome = executeFused batch ValueNone |> resultMap fst
        { Serial = serial; Outcome = outcome }

#if !RBT
    /// Zero-copy slice-based Execute over ReadOnlyMemory<byte> commands and grants.
    member _.ExecuteView(view: BatchView) : Completion =
        let outcome = executeView view ValueNone |> Result.map fst
        { Serial = view.Serial; Outcome = outcome }

    /// Zero-copy single-pass fused streaming Execute over ReadOnlyMemory<byte>.
    member _.ExecuteViewFused(view: BatchView) : Completion =
        let outcome = executeViewFused view ValueNone |> Result.map fst
        { Serial = view.Serial; Outcome = outcome }
#endif

    /// Execute, then idle the device. A nonzero presentId names a client texture
    /// that must be live after the batch and have RenderAttachment usage; its
    /// backend texture and descriptor are returned. Such a batch cannot read back.
    /// The texture is borrowed: use it before the next batch or Dispose, either of
    /// which may destroy it. Errors close the connection, as in Execute.
    member internal _.ExecuteForPresent(batch: Batch, presentId: uint64)
        : Result<(byte[] option * (GpuTexture * TextureDescriptor) option), string> =
        execute batch (ValueSome presentId)

    member internal _.ExecuteFusedForPresent(batch: Batch, presentId: uint64)
        : Result<(byte[] option * (GpuTexture * TextureDescriptor) option), string> =
        executeFused batch (ValueSome presentId)

#if RBT
    member _.SetSliceTransferRbt(st: ISliceTransferRbt option) : unit =
        sliceTransferRbt <- st

    member internal _.ExecuteRawFusedForPresent
        (serial: uint64, frame: byte[], cmdOff: int, cmdLen: int, gOffs: int[], gLens: int[], presentId: uint64)
        : Result<(byte[] option * (GpuTexture * TextureDescriptor) option), string> =
        withLock gate (fun () ->
            if not (isNull closed) then Error("Connection closed: " + closed)
            else
                try Ok(runRawFused serial frame cmdOff cmdLen gOffs gLens (ValueSome presentId))
                with error ->
                    close error.Message |> ignore
                    Error closed)
#endif

#if !RBT
    /// Zero-copy slice-based ExecuteForPresent over ReadOnlyMemory<byte>.
    member internal _.ExecuteViewForPresent(view: BatchView, presentId: uint64)
        : Result<(byte[] option * (GpuTexture * TextureDescriptor) option), string> =
        executeView view (ValueSome presentId)

    /// Zero-copy single-pass fused ExecuteViewForPresent.
    member internal _.ExecuteViewFusedForPresent(view: BatchView, presentId: uint64)
        : Result<(byte[] option * (GpuTexture * TextureDescriptor) option), string> =
        executeViewFused view (ValueSome presentId)
#endif

    /// Whether idling or disposing the device raised when the connection closed, on
    /// its own or by Dispose. The device may then still hold resources. Never reset;
    /// false while the connection is open.
    member _.CleanupFailed : bool = withLock gate (fun () -> cleanupFailed)

    member internal _.Close() = withLock gate (fun () -> close "Disposed" |> Option.iter raise)

    interface Codec.ICommandSink with
        member _.OnWriteBuffer(bufId, offset, index, _isLast) =
            let b = buffer ({ Id = bufId } : GpuBuffer) BufferUsage.CopyDst
#if RBT
            let struct (data, srcOff, srcLen) = grantSlice index
            let size = uint64 srcLen
            require (inRange b.Info.Size offset size) "Buffer write out of bounds"
            charge (size / 4UL)
            if size > 0UL then
                settle ()
                match sliceTransferRbt with
                | Some st -> st.WriteBufferSlice(bufferOf b.Node, offset, data, srcOff, srcLen)
                | Option.None ->
                    let arr = if srcOff = 0 && srcLen = data.Length then data else Array.sub data srcOff srcLen
                    device.WriteBuffer(bufferOf b.Node, offset, arr)
#else
            let data = grant index
            let size = uint64 data.Length
            require (inRange b.Info.Size offset size) "Buffer write out of bounds"
            charge (size / 4UL)
            if size > 0UL then
                settle ()
                match sliceTransfer with
                | Some st -> st.WriteBufferMemory(bufferOf b.Node, offset, data)
                | Option.None -> device.WriteBuffer(bufferOf b.Node, offset, asFullArray data)
#endif
        member _.OnBeginEncoder(_isLast) =
            require recording.IsNone "An encoder is already active"
            recording <- ValueSome(Recording())
            record 0UL
            encoder <- device.CreateCommandEncoder()
        member _.OnFinish(cmdBufId, _isLast) =
            outsidePass ()
            claim cmdBufId
            let r = current ()
            commandBuffers.Add(cmdBufId, r)
            recording <- ValueNone
            let real = encoder.Finish()
            r.Real <- real.Id
        member _.OnEndRenderPass(_isLast) =
            insidePass false |> ignore
            pass <- ValueNone
            renderPass.End()
        member _.OnEndComputePass(_isLast) =
            insidePass true |> ignore
            pass <- ValueNone
            computePass.End()
        member _.OnSetRenderPipeline(pipeId, _isLast) =
            let p = insidePass false
            if p.PipelineId = pipeId then
                record 0UL
            else
                let pipeline = find renderPipelines pipeId
                require (sameFormats pipeline.Info.ColorFormats p.Colors) "Pipeline color targets do not match the pass"
                require (sameDepthOpt pipeline.Info.DepthFormat p.Depth) "Pipeline depth format does not match the pass"
                setPipeline p pipeline
                p.PipelineId <- pipeId
                renderPass.SetPipeline(renderPipelineOf pipeline.Node)
        member _.OnSetComputePipeline(pipeId, _isLast) =
            let p = insidePass true
            if p.PipelineId = pipeId then
                record 0UL
            else
                let pipeline = find computePipelines pipeId
                setPipeline p pipeline
                p.PipelineId <- pipeId
                computePass.SetPipeline(computePipelineOf pipeline.Node)
        member _.OnSetBindGroup(slot, groupId, _isLast) =
            match pass with
            | ValueNone -> invalidOp "SetBindGroup requires an active pass"
            | ValueSome p ->
                require (slot < uint32 MaxBindGroups) "Invalid bind group slot"
                let idx = int slot
                let bit = 1UL <<< idx
                let group = find groups groupId
                record 0UL
                if (p.GroupsMask &&& bit) = 0UL || not (Object.ReferenceEquals(p.Groups.[idx].Node, group.Node)) then
                    hold group.Node
                    p.Groups.[idx] <- group
                    p.GroupsMask <- p.GroupsMask ||| bit
        member _.OnSetVertexBuffer(slot, bufId, offset, _isLast) =
            let p = insidePass false
            require (slot < uint32 MaxVertexBuffers) "Invalid vertex buffer slot"
            let idx = int slot
            let bit = 1UL <<< idx
            if (p.VertexMask &&& bit) <> 0UL && p.LastVbId.[idx] = bufId && p.LastVbOff.[idx] = offset then
                record 0UL
            else
                let b = buffer ({ Id = bufId } : GpuBuffer) BufferUsage.Vertex
                require (offset < b.Info.Size) "Vertex buffer offset out of bounds"
                record 0UL
                hold b.Node
                p.VertexBytes.[idx] <- b.Info.Size - offset
                p.VertexMask <- p.VertexMask ||| bit
                p.LastVbId.[idx] <- bufId
                p.LastVbOff.[idx] <- offset
                renderPass.SetVertexBuffer(slot, bufferOf b.Node, offset)
        member _.OnSetIndexBuffer(bufId, format, offset, _isLast) =
            let p = insidePass false
            if p.Index.IsSome && p.LastIbId = bufId && p.LastIbFmt = format && p.LastIbOff = offset then
                record 0UL
            else
                let b = buffer ({ Id = bufId } : GpuBuffer) BufferUsage.Index
                let size = match format with IndexFormat.Uint16 -> 2UL | IndexFormat.Uint32 -> 4UL
                require (offset < b.Info.Size && offset % size = 0UL) "Invalid index buffer offset"
                record 0UL
                hold b.Node
                p.Index <- ValueSome(struct (size, b.Info.Size - offset))
                p.LastIbId <- bufId
                p.LastIbFmt <- format
                p.LastIbOff <- offset
                renderPass.SetIndexBuffer(bufferOf b.Node, format, offset)
        member _.OnSetViewport(x, y, w, height, near, far, _isLast) =
            let p = insidePass false
            require (singleIsFinite x && singleIsFinite y && singleIsFinite w && singleIsFinite height
                     && w >= 0.f && height >= 0.f && unit01 near && unit01 far) "Invalid viewport"
            record 0UL
            if not p.HasVp || p.LastVpX <> x || p.LastVpY <> y || p.LastVpW <> w || p.LastVpH <> height || p.LastVpNear <> near || p.LastVpFar <> far then
                p.HasVp <- true
                p.LastVpX <- x; p.LastVpY <- y; p.LastVpW <- w; p.LastVpH <- height; p.LastVpNear <- near; p.LastVpFar <- far
                renderPass.SetViewport(x, y, w, height, near, far)
        member _.OnSetScissorRect(x, y, w, height, _isLast) =
            let p = insidePass false
            require (inRange (uint64 p.Width) (uint64 x) (uint64 w) && inRange (uint64 p.Height) (uint64 y) (uint64 height)) "Scissor exceeds render target"
            record 0UL
            if not p.HasScissor || p.LastScX <> x || p.LastScY <> y || p.LastScW <> w || p.LastScH <> height then
                p.HasScissor <- true
                p.LastScX <- x; p.LastScY <- y; p.LastScW <- w; p.LastScH <- height
                renderPass.SetScissorRect(x, y, w, height)
        member _.OnSetBlendConstant(r, g, b, a, _isLast) =
            insidePass false |> ignore
            require (singleIsFinite r && singleIsFinite g && singleIsFinite b && singleIsFinite a) "Invalid blend constant"
            record 0UL
            renderPass.SetBlendConstant { R = r; G = g; B = b; A = a }
        member _.OnSetStencilReference(value, _isLast) =
            insidePass false |> ignore
            record 0UL
            renderPass.SetStencilReference value
        member _.OnSetStencilReferences(front, back, _isLast) =
            let p = insidePass false
            require (p.Depth = Some Depth24PlusStencil8) "Stencil references require a Depth24PlusStencil8 attachment"
#if !RBT
            stencilDevice () |> ignore
#endif
            record 0UL
#if RBT
            renderPass.SetStencilReferences(front, back)
#else
            match box renderPass with
            | :? IStencilRenderPass as extension -> extension.SetStencilReferences(front, back)
            | _ -> invalidOp "Render pass does not support separate stencil references"
#endif
        member _.OnDraw(count, instances, first, firstInstance, _isLast) =
            if validateDraw false count instances first firstInstance then
                renderPass.Draw(count, instances, first, firstInstance)
        member _.OnDrawIndexed(count, instances, first, baseVertex, firstInstance, _isLast) =
            if validateDraw true count instances first firstInstance then
                renderPass.DrawIndexed(count, instances, first, baseVertex, firstInstance)
        member _.OnDispatchWorkgroups(x, y, z, _isLast) =
            let p = insidePass true
            require (x <= 65535u && y <= 65535u && z <= 65535u) "Dispatch dimensions too large"
            let pipeline = bindGroups p
            let invocations = uint64 x * uint64 y * uint64 z * pipeline.Invocations
            record invocations
            if invocations > 0UL then computePass.DispatchWorkgroups(x, y, z)
        member _.OnWaitIdle(_isLast) =
            settle ()
            device.WaitIdle()
        member _.OnCommand(cmd, isLast) =
            match cmd with
            | Command.ReadBuffer _ -> sawReadBuffer <- true
            | _ -> ()
            plan cmd isLast

    interface IDisposable with
        /// Raises if this call closes the connection and device cleanup fails. The
        /// connection is closed regardless, and disposing it again does nothing.
        member this.Dispose() = this.Close()
