module Rbt.Gpu.Render.Codec

// Deterministic, bounded, fail-closed binary codec for Protocol.Command.
//
// Format (everything little-endian):
//   [4] "RGCS" magic
//   [2] uint16 version = 1
//   [2] uint16 reserved flags = 0
//   [4] int32 command count
//   ... per command: uint16 opcode, then its fields in declaration order
//
// Field encodings:
//   handle        uint64, never zero
//   union tag     uint8, unknown values rejected
//   bool, option  uint8, strictly 0 or 1
//   flags         uint32, unknown bits rejected
//   string        int32 byte length, strict UTF-8
//   array         int32 element count, elements
//   shader        int32 byte length, canonical RGIR (Gpu.IrBinary);
//                 decodeWithDxbc also accepts a DXBC container or raw D3D9
//                 shader model 2.0/3.0 token bytecode; decodeWithShaders
//                 accepts those and little-endian SPIR-V, each only if its
//                 decoder is supplied
//
// Opcodes and tags are wire-stable: append new ones, never renumber.
// Resource existence and encoder/pass state are the provider's concern.

open System
open System.Text
open Gpu.RbtCompat
open Rbt.Gpu.Device
open Rbt.Gpu.Render.Protocol

// Rbt.Gpu.Device.CullMode.None shadows Option.None: always qualify both.

[<Literal>]
let private Magic = 0x53434752u // "RGCS" read as little-endian uint32

[<Literal>]
let private FormatVersion = 1us

[<Literal>]
let private HeaderBytes = 12

/// Labels and entry points, in UTF-8 bytes (same limit as RGIR names).
[<Literal>]
let private MaxStringBytes = 4096

/// Elements in any one array field.
[<Literal>]
let private MaxArrayItems = 4096

/// Nesting limit for IR types, constants and blocks (same as RGIR decode).
[<Literal>]
let private MaxIrDepth = 128

exception private CodecError of string

let private bad (msg: string) : 'a = raise (CodecError msg)

let private badTag (what: string) (tag: byte) : 'a =
    bad ("unknown " + what + " tag " + tag.ToString())

let private encodeStrictUtf8 (s: string) : byte[] =
    if s.Length > MaxStringBytes then bad "string exceeds max length"
    match utf8BytesStrict s with
    | Error msg -> bad msg
    | Ok bs ->
        if bs.Length > MaxStringBytes then bad "string exceeds max length"
        bs

let private utf8Length (s: string) : int = (encodeStrictUtf8 s).Length

// --- primitive writer / reader ----------------------------------------------

type private Writer() =
    let mutable buf : byte[] = Array.zeroCreate<byte> 1024
    let mutable pos = 0

    /// Reserve n bytes and return their offset. The cap is checked before growth.
    member _.Reserve(n: int) : int =
        if n < 0 || n > MaxCommandBytes - pos then bad "command stream exceeds max size"
        let needed = pos + n
        if needed > buf.Length then
            let size = Math.Min(MaxCommandBytes, Math.Max(needed, buf.Length * 2))
            let grown = Array.zeroCreate<byte> size
            Array.blit buf 0 grown 0 pos
            buf <- grown
        let at = pos
        pos <- needed
        at

    member _.Remaining : int = MaxCommandBytes - pos

    member w.U8(v: byte) : unit =
        let at = w.Reserve(1)
        buf.[at] <- v

    member w.U16(v: uint16) : unit =
        let at = w.Reserve(2)
        writeU16LE buf at v

    member w.I32(v: int32) : unit =
        let at = w.Reserve(4)
        writeI32LE buf at v

    member w.U32(v: uint32) : unit =
        let at = w.Reserve(4)
        writeU32LE buf at v

    member w.U64(v: uint64) : unit =
        let at = w.Reserve(8)
        writeU64LE buf at v

    member w.F32(v: float32) : unit =
        let at = w.Reserve(4)
        writeF32LE buf at v

    member w.Bool(v: bool) : unit =
        w.U8(if v then 1uy else 0uy)

    member w.Handle(id: uint64) : unit =
        if id = 0UL then bad "zero handle"
        w.U64(id)

    member w.Flags(what: string, mask: uint32, v: uint32) : unit =
        if (v &&& ~~~mask) <> 0u then bad ("unknown " + what + " flag bits")
        w.U32(v)

    /// An int32 constrained to 0 .. maxValue.
    member w.Bounded(what: string, maxValue: int, v: int) : unit =
        if v < 0 || v > maxValue then bad (what + " out of range")
        w.I32(v)

    /// A null string is written as the empty string.
    member w.Str(value: string) : unit =
        let s = if isNull value then "" else value
        let bs = encodeStrictUtf8 s
        w.I32(bs.Length)
        let at = w.Reserve(bs.Length)
        Array.blit bs 0 buf at bs.Length

    member w.Blob(bytes: byte[]) : unit =
        w.I32(bytes.Length)
        let at = w.Reserve(bytes.Length)
        Array.blit bytes 0 buf at bytes.Length

    member _.ToArray() : byte[] =
        let result = Array.zeroCreate<byte> pos
        Array.blit buf 0 result 0 pos
        result

type private Reader(data: byte[], start: int, length: int) =
    let limit = start + length
    let mutable pos = start
    // SPIR-V can lower to RGIR much larger than its wire bytes, so a per-module limit
    // alone lets one stream expand to many times MaxCommandBytes before the provider
    // accounts for any work. All SPIR-V modules in a stream share this budget.
    let mutable spirvIrRemaining = MaxCommandBytes

    new(data: byte[]) = Reader(data, 0, data.Length)

    /// Canonical RGIR bytes that SPIR-V modules in this stream may still expand to.
    member _.SpirvIrRemaining : int = spirvIrRemaining

    member _.ChargeSpirvIr(n: int) : unit =
        if n < 0 || n > spirvIrRemaining then bad "shader IR exceeds max command stream size"
        spirvIrRemaining <- spirvIrRemaining - n

    /// Consume n bytes and return their offset.
    member _.Take(n: int) : int =
        if n < 0 || n > limit - pos then bad "truncated input"
        let at = pos
        pos <- pos + n
        at

    member _.Remaining : int = limit - pos

    member r.U8() : byte =
        let at = r.Take(1)
        data.[at]

    member r.U16() : uint16 =
        let at = r.Take(2)
        readU16LE data at

    member r.I32() : int32 =
        let at = r.Take(4)
        readI32LE data at

    member r.U32() : uint32 =
        let at = r.Take(4)
        readU32LE data at

    member r.U64() : uint64 =
        let at = r.Take(8)
        readU64LE data at

    member r.F32() : float32 =
        let at = r.Take(4)
        readF32LE data at

    member r.Bool() : bool =
        match r.U8() with
        | 0uy -> false
        | 1uy -> true
        | t -> badTag "bool/option" t

    member r.Handle() : uint64 =
        let id = r.U64()
        if id = 0UL then bad "zero handle"
        id

    member r.Flags(what: string, mask: uint32) : uint32 =
        let v = r.U32()
        if (v &&& ~~~mask) <> 0u then bad ("unknown " + what + " flag bits")
        v

    member r.Bounded(what: string, maxValue: int) : int =
        let v = r.I32()
        if v < 0 || v > maxValue then bad (what + " out of range")
        v

    /// Element count, proven to fit the remaining input before any allocation.
    member r.Count(what: string, maxCount: int, minItemBytes: int) : int =
        let n = r.Bounded(what + " count", maxCount)
        if int64 n * int64 minItemBytes > int64 r.Remaining then
            bad (what + " count exceeds remaining input")
        n

    member r.Str() : string =
        let n = r.Bounded("string length", MaxStringBytes)
        let at = r.Take(n)
        match utf8StringStrict data at n with
        | Ok s -> s
        | Error msg -> bad msg

    member r.Blob() : byte[] =
        let n = r.I32()
        let at = r.Take(n)
        let result = Array.zeroCreate<byte> n
        Array.blit data at result 0 n
        result

let private writeArray (w: Writer) (what: string) (items: 'a array) (item: Writer -> 'a -> unit) : unit =
    if isNull items then bad (what + " array is null")
    w.Bounded(what + " count", MaxArrayItems, items.Length)
    for i in 0 .. items.Length - 1 do
        item w items.[i]

let private readArray (r: Reader) (what: string) (minItemBytes: int) (item: Reader -> 'a) : 'a array =
    let n = r.Count(what, MaxArrayItems, minItemBytes)
    let items = Array.zeroCreate<'a> n
    for i in 0 .. n - 1 do
        items.[i] <- item r
    items

let private writeOption (w: Writer) (value: 'a option) (item: Writer -> 'a -> unit) : unit =
    match value with
    | Some v ->
        w.Bool(true)
        item w v
    | Option.None -> w.Bool(false)

let private readOption (r: Reader) (item: Reader -> 'a) : 'a option =
    if r.Bool() then Some(item r) else Option.None

// --- handles ----------------------------------------------------------------

let private writeBuffer (w: Writer) (h: GpuBuffer) : unit = w.Handle(h.Id)
let private writeTexture (w: Writer) (h: GpuTexture) : unit = w.Handle(h.Id)
let private writeView (w: Writer) (h: GpuTextureView) : unit = w.Handle(h.Id)
let private writeSampler (w: Writer) (h: GpuSampler) : unit = w.Handle(h.Id)
let private writeShader (w: Writer) (h: GpuShaderModule) : unit = w.Handle(h.Id)
let private writeLayout (w: Writer) (h: GpuBindGroupLayout) : unit = w.Handle(h.Id)
let private writeGroup (w: Writer) (h: GpuBindGroup) : unit = w.Handle(h.Id)
let private writeRenderPipeline (w: Writer) (h: GpuRenderPipeline) : unit = w.Handle(h.Id)
let private writeComputePipeline (w: Writer) (h: GpuComputePipeline) : unit = w.Handle(h.Id)
let private writeCommandBuffer (w: Writer) (h: GpuCommandBuffer) : unit = w.Handle(h.Id)

let private readBuffer (r: Reader) : GpuBuffer = { Id = r.Handle() }
let private readTexture (r: Reader) : GpuTexture = { Id = r.Handle() }
let private readView (r: Reader) : GpuTextureView = { Id = r.Handle() }
let private readSampler (r: Reader) : GpuSampler = { Id = r.Handle() }
let private readShader (r: Reader) : GpuShaderModule = { Id = r.Handle() }
let private readLayout (r: Reader) : GpuBindGroupLayout = { Id = r.Handle() }
let private readGroup (r: Reader) : GpuBindGroup = { Id = r.Handle() }
let private readRenderPipeline (r: Reader) : GpuRenderPipeline = { Id = r.Handle() }
let private readComputePipeline (r: Reader) : GpuComputePipeline = { Id = r.Handle() }
let private readCommandBuffer (r: Reader) : GpuCommandBuffer = { Id = r.Handle() }

// --- flags ------------------------------------------------------------------

[<Literal>]
let private BufferUsageMask = 127u

[<Literal>]
let private TextureUsageMask = 31u

[<Literal>]
let private ShaderStageMask = 7u

[<Literal>]
let private ColorWriteMaskBits = 15u

let private writeBufferUsage (w: Writer) (v: BufferUsage) : unit =
    w.Flags("buffer usage", BufferUsageMask, uint32 v)

let private readBufferUsage (r: Reader) : BufferUsage =
    LanguagePrimitives.EnumOfValue<uint32, BufferUsage>(r.Flags("buffer usage", BufferUsageMask))

let private writeTextureUsage (w: Writer) (v: TextureUsage) : unit =
    w.Flags("texture usage", TextureUsageMask, uint32 v)

let private readTextureUsage (r: Reader) : TextureUsage =
    LanguagePrimitives.EnumOfValue<uint32, TextureUsage>(r.Flags("texture usage", TextureUsageMask))

let private writeShaderStage (w: Writer) (v: ShaderStage) : unit =
    w.Flags("shader stage", ShaderStageMask, uint32 v)

let private readShaderStage (r: Reader) : ShaderStage =
    LanguagePrimitives.EnumOfValue<uint32, ShaderStage>(r.Flags("shader stage", ShaderStageMask))

let private writeColorWriteMask (w: Writer) (v: ColorWriteMask) : unit =
    w.Flags("color write mask", ColorWriteMaskBits, uint32 v)

let private readColorWriteMask (r: Reader) : ColorWriteMask =
    LanguagePrimitives.EnumOfValue<uint32, ColorWriteMask>(r.Flags("color write mask", ColorWriteMaskBits))

// --- enum-like unions -------------------------------------------------------

let private writeTextureFormat (w: Writer) (v: TextureFormat) : unit =
    let tag =
        match v with
        | TextureFormat.RGBA8Unorm -> 0uy
        | TextureFormat.RGBA8UnormSrgb -> 1uy
        | TextureFormat.BGRA8Unorm -> 2uy
        | TextureFormat.BGRA8UnormSrgb -> 3uy
        | TextureFormat.R8Unorm -> 4uy
        | TextureFormat.RG8Unorm -> 5uy
        | TextureFormat.RGBA16Float -> 6uy
        | TextureFormat.RGBA32Float -> 7uy
        | TextureFormat.Depth16Unorm -> 8uy
        | TextureFormat.Depth24Plus -> 9uy
        | TextureFormat.Depth32Float -> 10uy
        | TextureFormat.Depth24PlusStencil8 -> 11uy
    w.U8(tag)

let private readTextureFormat (r: Reader) : TextureFormat =
    match r.U8() with
    | 0uy -> TextureFormat.RGBA8Unorm
    | 1uy -> TextureFormat.RGBA8UnormSrgb
    | 2uy -> TextureFormat.BGRA8Unorm
    | 3uy -> TextureFormat.BGRA8UnormSrgb
    | 4uy -> TextureFormat.R8Unorm
    | 5uy -> TextureFormat.RG8Unorm
    | 6uy -> TextureFormat.RGBA16Float
    | 7uy -> TextureFormat.RGBA32Float
    | 8uy -> TextureFormat.Depth16Unorm
    | 9uy -> TextureFormat.Depth24Plus
    | 10uy -> TextureFormat.Depth32Float
    | 11uy -> TextureFormat.Depth24PlusStencil8
    | t -> badTag "texture format" t

let private writeTextureDimension (w: Writer) (v: TextureDimension) : unit =
    let tag =
        match v with
        | TextureDimension.D1 -> 0uy
        | TextureDimension.D2 -> 1uy
        | TextureDimension.D3 -> 2uy
        | TextureDimension.Cube -> 3uy
    w.U8(tag)

let private readTextureDimension (r: Reader) : TextureDimension =
    match r.U8() with
    | 0uy -> TextureDimension.D1
    | 1uy -> TextureDimension.D2
    | 2uy -> TextureDimension.D3
    | 3uy -> TextureDimension.Cube
    | t -> badTag "texture dimension" t

let private writeVertexFormat (w: Writer) (v: VertexFormat) : unit =
    let tag =
        match v with
        | VertexFormat.Float32 -> 0uy
        | VertexFormat.Float32x2 -> 1uy
        | VertexFormat.Float32x3 -> 2uy
        | VertexFormat.Float32x4 -> 3uy
        | VertexFormat.Int32 -> 4uy
        | VertexFormat.Int32x2 -> 5uy
        | VertexFormat.Int32x3 -> 6uy
        | VertexFormat.Int32x4 -> 7uy
        | VertexFormat.Uint32 -> 8uy
        | VertexFormat.Uint32x2 -> 9uy
        | VertexFormat.Uint32x3 -> 10uy
        | VertexFormat.Uint32x4 -> 11uy
        | VertexFormat.Unorm8x4 -> 12uy
    w.U8(tag)

let private readVertexFormat (r: Reader) : VertexFormat =
    match r.U8() with
    | 0uy -> VertexFormat.Float32
    | 1uy -> VertexFormat.Float32x2
    | 2uy -> VertexFormat.Float32x3
    | 3uy -> VertexFormat.Float32x4
    | 4uy -> VertexFormat.Int32
    | 5uy -> VertexFormat.Int32x2
    | 6uy -> VertexFormat.Int32x3
    | 7uy -> VertexFormat.Int32x4
    | 8uy -> VertexFormat.Uint32
    | 9uy -> VertexFormat.Uint32x2
    | 10uy -> VertexFormat.Uint32x3
    | 11uy -> VertexFormat.Uint32x4
    | 12uy -> VertexFormat.Unorm8x4
    | t -> badTag "vertex format" t

let private writeStepMode (w: Writer) (v: VertexStepMode) : unit =
    let tag =
        match v with
        | VertexStepMode.Vertex -> 0uy
        | VertexStepMode.Instance -> 1uy
    w.U8(tag)

let private readStepMode (r: Reader) : VertexStepMode =
    match r.U8() with
    | 0uy -> VertexStepMode.Vertex
    | 1uy -> VertexStepMode.Instance
    | t -> badTag "vertex step mode" t

let private writeTopology (w: Writer) (v: PrimitiveTopology) : unit =
    let tag =
        match v with
        | PrimitiveTopology.PointList -> 0uy
        | PrimitiveTopology.LineList -> 1uy
        | PrimitiveTopology.LineStrip -> 2uy
        | PrimitiveTopology.TriangleList -> 3uy
        | PrimitiveTopology.TriangleStrip -> 4uy
    w.U8(tag)

let private readTopology (r: Reader) : PrimitiveTopology =
    match r.U8() with
    | 0uy -> PrimitiveTopology.PointList
    | 1uy -> PrimitiveTopology.LineList
    | 2uy -> PrimitiveTopology.LineStrip
    | 3uy -> PrimitiveTopology.TriangleList
    | 4uy -> PrimitiveTopology.TriangleStrip
    | t -> badTag "primitive topology" t

let private writeFrontFace (w: Writer) (v: FrontFace) : unit =
    let tag =
        match v with
        | FrontFace.CCW -> 0uy
        | FrontFace.CW -> 1uy
    w.U8(tag)

let private readFrontFace (r: Reader) : FrontFace =
    match r.U8() with
    | 0uy -> FrontFace.CCW
    | 1uy -> FrontFace.CW
    | t -> badTag "front face" t

let private writeCullMode (w: Writer) (v: CullMode) : unit =
    let tag =
        match v with
        | CullMode.None -> 0uy
        | CullMode.Front -> 1uy
        | CullMode.Back -> 2uy
    w.U8(tag)

let private readCullMode (r: Reader) : CullMode =
    match r.U8() with
    | 0uy -> CullMode.None
    | 1uy -> CullMode.Front
    | 2uy -> CullMode.Back
    | t -> badTag "cull mode" t

let private writeCompare (w: Writer) (v: CompareFunction) : unit =
    let tag =
        match v with
        | CompareFunction.Never -> 0uy
        | CompareFunction.Less -> 1uy
        | CompareFunction.Equal -> 2uy
        | CompareFunction.LessEqual -> 3uy
        | CompareFunction.Greater -> 4uy
        | CompareFunction.NotEqual -> 5uy
        | CompareFunction.GreaterEqual -> 6uy
        | CompareFunction.Always -> 7uy
    w.U8(tag)

let private readCompare (r: Reader) : CompareFunction =
    match r.U8() with
    | 0uy -> CompareFunction.Never
    | 1uy -> CompareFunction.Less
    | 2uy -> CompareFunction.Equal
    | 3uy -> CompareFunction.LessEqual
    | 4uy -> CompareFunction.Greater
    | 5uy -> CompareFunction.NotEqual
    | 6uy -> CompareFunction.GreaterEqual
    | 7uy -> CompareFunction.Always
    | t -> badTag "compare function" t

let private writeStencilOperation (w: Writer) (v: StencilOperation) : unit =
    let tag =
        match v with
        | StencilOperation.Keep -> 0uy
        | StencilOperation.Zero -> 1uy
        | StencilOperation.Replace -> 2uy
        | StencilOperation.IncrementClamp -> 3uy
        | StencilOperation.DecrementClamp -> 4uy
        | StencilOperation.Invert -> 5uy
        | StencilOperation.IncrementWrap -> 6uy
        | StencilOperation.DecrementWrap -> 7uy
    w.U8(tag)

let private readStencilOperation (r: Reader) : StencilOperation =
    match r.U8() with
    | 0uy -> StencilOperation.Keep
    | 1uy -> StencilOperation.Zero
    | 2uy -> StencilOperation.Replace
    | 3uy -> StencilOperation.IncrementClamp
    | 4uy -> StencilOperation.DecrementClamp
    | 5uy -> StencilOperation.Invert
    | 6uy -> StencilOperation.IncrementWrap
    | 7uy -> StencilOperation.DecrementWrap
    | t -> badTag "stencil operation" t

let private writeBlendFactor (w: Writer) (v: BlendFactor) : unit =
    let tag =
        match v with
        | BlendFactor.Zero -> 0uy
        | BlendFactor.One -> 1uy
        | BlendFactor.Src -> 2uy
        | BlendFactor.OneMinusSrc -> 3uy
        | BlendFactor.SrcAlpha -> 4uy
        | BlendFactor.OneMinusSrcAlpha -> 5uy
        | BlendFactor.Dst -> 6uy
        | BlendFactor.OneMinusDst -> 7uy
        | BlendFactor.DstAlpha -> 8uy
        | BlendFactor.OneMinusDstAlpha -> 9uy
        | BlendFactor.Constant -> 10uy
        | BlendFactor.OneMinusConstant -> 11uy
    w.U8(tag)

let private readBlendFactor (r: Reader) : BlendFactor =
    match r.U8() with
    | 0uy -> BlendFactor.Zero
    | 1uy -> BlendFactor.One
    | 2uy -> BlendFactor.Src
    | 3uy -> BlendFactor.OneMinusSrc
    | 4uy -> BlendFactor.SrcAlpha
    | 5uy -> BlendFactor.OneMinusSrcAlpha
    | 6uy -> BlendFactor.Dst
    | 7uy -> BlendFactor.OneMinusDst
    | 8uy -> BlendFactor.DstAlpha
    | 9uy -> BlendFactor.OneMinusDstAlpha
    | 10uy -> BlendFactor.Constant
    | 11uy -> BlendFactor.OneMinusConstant
    | t -> badTag "blend factor" t

let private writeBlendOperation (w: Writer) (v: BlendOperation) : unit =
    let tag =
        match v with
        | BlendOperation.Add -> 0uy
        | BlendOperation.Subtract -> 1uy
        | BlendOperation.ReverseSubtract -> 2uy
        | BlendOperation.Min -> 3uy
        | BlendOperation.Max -> 4uy
    w.U8(tag)

let private readBlendOperation (r: Reader) : BlendOperation =
    match r.U8() with
    | 0uy -> BlendOperation.Add
    | 1uy -> BlendOperation.Subtract
    | 2uy -> BlendOperation.ReverseSubtract
    | 3uy -> BlendOperation.Min
    | 4uy -> BlendOperation.Max
    | t -> badTag "blend operation" t

let private writeFilter (w: Writer) (v: FilterMode) : unit =
    let tag =
        match v with
        | FilterMode.Nearest -> 0uy
        | FilterMode.Linear -> 1uy
    w.U8(tag)

let private readFilter (r: Reader) : FilterMode =
    match r.U8() with
    | 0uy -> FilterMode.Nearest
    | 1uy -> FilterMode.Linear
    | t -> badTag "filter mode" t

let private writeAddress (w: Writer) (v: AddressMode) : unit =
    let tag =
        match v with
        | AddressMode.ClampToEdge -> 0uy
        | AddressMode.Repeat -> 1uy
        | AddressMode.MirrorRepeat -> 2uy
    w.U8(tag)

let private readAddress (r: Reader) : AddressMode =
    match r.U8() with
    | 0uy -> AddressMode.ClampToEdge
    | 1uy -> AddressMode.Repeat
    | 2uy -> AddressMode.MirrorRepeat
    | t -> badTag "address mode" t

let private writeLoadOp (w: Writer) (v: LoadOp) : unit =
    let tag =
        match v with
        | LoadOp.Load -> 0uy
        | LoadOp.Clear -> 1uy
    w.U8(tag)

let private readLoadOp (r: Reader) : LoadOp =
    match r.U8() with
    | 0uy -> LoadOp.Load
    | 1uy -> LoadOp.Clear
    | t -> badTag "load op" t

let private writeStoreOp (w: Writer) (v: StoreOp) : unit =
    let tag =
        match v with
        | StoreOp.Store -> 0uy
        | StoreOp.Discard -> 1uy
    w.U8(tag)

let private readStoreOp (r: Reader) : StoreOp =
    match r.U8() with
    | 0uy -> StoreOp.Store
    | 1uy -> StoreOp.Discard
    | t -> badTag "store op" t

let private writeIndexFormat (w: Writer) (v: IndexFormat) : unit =
    let tag =
        match v with
        | IndexFormat.Uint16 -> 0uy
        | IndexFormat.Uint32 -> 1uy
    w.U8(tag)

let private readIndexFormat (r: Reader) : IndexFormat =
    match r.U8() with
    | 0uy -> IndexFormat.Uint16
    | 1uy -> IndexFormat.Uint32
    | t -> badTag "index format" t

let private writeBindingType (w: Writer) (v: BindingType) : unit =
    match v with
    | BindingType.UniformBuffer -> w.U8(0uy)
    | BindingType.StorageBuffer readOnly ->
        w.U8(1uy)
        w.Bool(readOnly)
    | BindingType.Sampler -> w.U8(2uy)
    | BindingType.SampledTexture -> w.U8(3uy)
    | BindingType.CombinedImageSampler -> w.U8(4uy)
    | BindingType.StorageTexture -> w.U8(5uy)

let private readBindingType (r: Reader) : BindingType =
    match r.U8() with
    | 0uy -> BindingType.UniformBuffer
    | 1uy -> BindingType.StorageBuffer(r.Bool())
    | 2uy -> BindingType.Sampler
    | 3uy -> BindingType.SampledTexture
    | 4uy -> BindingType.CombinedImageSampler
    | 5uy -> BindingType.StorageTexture
    | t -> badTag "binding type" t

// --- shader IR --------------------------------------------------------------

/// Accumulates the exact RGIR size of a kernel and stops at the limit, so an
/// oversized kernel is rejected before IrBinary.encode buffers it.
type private IrBudget(limit: int) =
    let mutable used = 0
    member _.Add(n: int) : unit =
        if n < 0 || n > limit - used then bad "shader IR exceeds max command stream size"
        used <- used + n
    member b.AddStr(s: string) : unit =
        b.Add(4)
        if not (isNull s) then b.Add(utf8Length s)

let rec private measureTy (b: IrBudget) (depth: int) (t: Gpu.Ir.Ty) : unit =
    if depth > MaxIrDepth then bad "shader IR type nesting exceeds max depth"
    match t with
    | Gpu.Ir.Ty.Scalar _ -> b.Add(2)
    | Gpu.Ir.Ty.Vec _ -> b.Add(3)
    | Gpu.Ir.Ty.Ptr inner ->
        b.Add(1)
        measureTy b (depth + 1) inner

let rec private measureConst (b: IrBudget) (depth: int) (c: Gpu.Ir.Const) : unit =
    if depth > MaxIrDepth then bad "shader IR constant nesting exceeds max depth"
    match c with
    | Gpu.Ir.CF32 _
    | Gpu.Ir.CI32 _
    | Gpu.Ir.CU32 _ -> b.Add(5)
    | Gpu.Ir.CBool _ -> b.Add(2)
    | Gpu.Ir.CVec items ->
        b.Add(5)
        for item in items do measureConst b (depth + 1) item

/// Fixed-size part of an instruction that carries a result type.
let private measureTyped (b: IrBudget) (t: Gpu.Ir.Ty) (fixedBytes: int) : unit =
    b.Add(fixedBytes)
    measureTy b 0 t

let rec private measureBlock (b: IrBudget) (depth: int) (block: Gpu.Ir.Block) : unit =
    if depth > MaxIrDepth then bad "shader IR block nesting exceeds max depth"
    b.Add(4)
    for instr in block.Instrs do measureInstr b depth instr

and private measureInstr (b: IrBudget) (depth: int) (instr: Gpu.Ir.Instr) : unit =
    match instr with
    | Gpu.Ir.Instr.Const(_, t, c) ->
        measureTyped b t 5
        measureConst b 0 c
    | Gpu.Ir.Instr.Compose(_, t, xs) ->
        measureTyped b t 9
        for _ in xs do b.Add(4)
    | Gpu.Ir.Instr.MatrixTimesVector(_, t, columns, _) ->
        measureTyped b t 13
        for _ in columns do b.Add(4)
    | Gpu.Ir.Instr.AllocLocal(_, t) -> measureTyped b t 5
    | Gpu.Ir.Instr.LoadBuiltin(_, t, _) -> measureTyped b t 6
    | Gpu.Ir.Instr.LoadLocal(_, t, _)
    | Gpu.Ir.Instr.LoadInput(_, t, _)
    | Gpu.Ir.Instr.Dfdx(_, t, _)
    | Gpu.Ir.Instr.Dfdy(_, t, _)
    | Gpu.Ir.Instr.LoadShared(_, t, _)
    | Gpu.Ir.Instr.SubgroupAdd(_, t, _)
    | Gpu.Ir.Instr.SubgroupMax(_, t, _) -> measureTyped b t 9
    | Gpu.Ir.Instr.Un(_, t, _, _) -> measureTyped b t 10
    | Gpu.Ir.Instr.Extract(_, t, _, _)
    | Gpu.Ir.Instr.LoadUniform(_, t, _, _)
    | Gpu.Ir.Instr.LoadBuffer(_, t, _, _)
    | Gpu.Ir.Instr.SampleTexture(_, t, _, _)
    | Gpu.Ir.Instr.TextureSize(_, t, _, _)
    | Gpu.Ir.Instr.LoadImage(_, t, _, _)
    | Gpu.Ir.Instr.SubgroupBroadcast(_, t, _, _) -> measureTyped b t 13
    | Gpu.Ir.Instr.Bin(_, t, _, _, _)
    | Gpu.Ir.Instr.AtomicShared(_, t, _, _, _)
    | Gpu.Ir.Instr.SubgroupShuffle(_, t, _, _, _) -> measureTyped b t 14
    | Gpu.Ir.Instr.MatrixMulAcc(_, t, _, _, _, _, _) -> measureTyped b t 30
    | Gpu.Ir.Instr.Insert(_, t, _, _, _)
    | Gpu.Ir.Instr.Select(_, t, _, _, _)
    | Gpu.Ir.Instr.LoadUniformOffset(_, t, _, _, _)
    | Gpu.Ir.Instr.SampleTextureLod(_, t, _, _, _)
    | Gpu.Ir.Instr.TexelFetch(_, t, _, _, _)
    | Gpu.Ir.Instr.SampleTextureWithSampler(_, t, _, _, _)
    | Gpu.Ir.Instr.SampleCubeWithSampler(_, t, _, _, _) -> measureTyped b t 17
    | Gpu.Ir.Instr.AtomicBuffer(_, t, _, _, _, _) -> measureTyped b t 18
    | Gpu.Ir.Instr.SampleTextureLodWithSampler(_, t, _, _, _, _) -> measureTyped b t 21
    | Gpu.Ir.Instr.StoreBuiltin _ -> b.Add(6)
    | Gpu.Ir.Instr.StoreLocal _
    | Gpu.Ir.Instr.StoreOutput _
    | Gpu.Ir.Instr.StoreShared _ -> b.Add(9)
    | Gpu.Ir.Instr.StoreBuffer _
    | Gpu.Ir.Instr.StoreImage _ -> b.Add(13)
    | Gpu.Ir.Instr.If(_, thenBlock, elseBlock) ->
        b.Add(5)
        measureBlock b (depth + 1) thenBlock
        measureBlock b (depth + 1) elseBlock
    | Gpu.Ir.Instr.Loop body ->
        b.Add(1)
        measureBlock b (depth + 1) body
    | Gpu.Ir.Instr.Discard
    | Gpu.Ir.Instr.Barrier
    | Gpu.Ir.Instr.Break
    | Gpu.Ir.Instr.Continue
    | Gpu.Ir.Instr.Return -> b.Add(1)

let private measureKernel (limit: int) (k: Gpu.Ir.Kernel) : unit =
    let b = IrBudget(limit)
    // Header 8, five declaration counts 20, NextId 4, SharedBytes 4.
    b.Add(36)
    b.AddStr(k.Name)
    match k.Stage with
    | Gpu.Ir.Stage.Vertex
    | Gpu.Ir.Stage.Fragment -> b.Add(1)
    | Gpu.Ir.Stage.Compute _ -> b.Add(13)
    for d in k.Inputs do
        measureTyped b d.Ty 4
        b.AddStr(d.Name)
    for d in k.Outputs do
        measureTyped b d.Ty 4
        b.AddStr(d.Name)
    for d in k.Uniforms do
        measureTyped b d.Ty 8
        b.AddStr(d.Name)
    for d in k.Buffers do
        measureTyped b d.ElementTy 4
        b.AddStr(d.Name)
    for d in k.Textures do
        b.Add(4)
        b.AddStr(d.Name)
    measureBlock b 0 k.Body

/// Decode and validate RGIR. Re-encoding must reproduce the input, which
/// rejects what IrBinary.decode tolerates: reserved flags and malformed UTF-8.
let private checkedKernel (bytes: byte[]) : Gpu.Ir.Kernel =
    match Gpu.IrBinary.decode bytes with
    | Error e -> bad e
    | Ok kernel ->
        if Gpu.IrBinary.encode kernel <> bytes then bad "shader IR is not canonical RGIR"
        kernel

let private writeShaderSource (w: Writer) (source: ShaderModuleSource) : unit =
    let limit = w.Remaining - 4
    let bytes =
        match source with
        | ShaderModuleSource.IrKernel kernel ->
            measureKernel limit kernel
            Gpu.IrBinary.encode kernel
        | ShaderModuleSource.IrBytes bytes ->
            if isNull bytes then bad "shader IR bytes are null"
            if bytes.Length > limit then bad "shader IR exceeds max command stream size"
            bytes
    checkedKernel bytes |> ignore
    w.Blob(bytes)

/// Optional bytecode decoders supplied by the caller, one per format: Dxbc takes
/// FXC bytecode (DXBC and D3D9 tokens), Spirv takes little-endian SPIR-V.
type private ShaderDecoders =
    { Dxbc: (byte[] -> Result<Gpu.Ir.Kernel, string>) option
      Spirv: (byte[] -> Result<Gpu.Ir.Kernel, string>) option }

[<Literal>]
let private DxbcMagic = 0x43425844u // "DXBC" read as little-endian uint32

/// "RD9A": a private 12-byte prefix (magic, D3DCMPFUNC, reference 0..255) which
/// adds a D3D9 alpha test to the raw pixel shader after it. The decoder checks it.
[<Literal>]
let private AlphaTestMagic = 0x41394452u

/// SPIR-V magic number read as little-endian uint32. Byte-swapped modules are not
/// recognized.
[<Literal>]
let private SpirvMagic = 0x07230203u

/// Lower bytecode to canonical RGIR of at most limit bytes, measured before encoding.
let private lowerShader (limit: int) (decodeShader: byte[] -> Result<Gpu.Ir.Kernel, string>) (bytes: byte[]) : byte[] =
    match decodeShader bytes with
    | Error e -> bad e
    | Ok kernel ->
        measureKernel limit kernel
        Gpu.IrBinary.encode kernel

/// The leading word selects the format: a DXBC container; raw D3D9 bytecode, which has
/// no container and starts with its version token (vs_2_0, vs_3_0, ps_2_0 or ps_3_0) or
/// an RD9A prefix; or SPIR-V. Without its decoder, a format is rejected as any other
/// non-RGIR blob is; no other decoder is tried. Decoder output is held to the same
/// size, nesting and validity rules as wire RGIR; SPIR-V output also shares one size
/// budget across the stream.
let private readShaderSource (decoders: ShaderDecoders) (r: Reader) : ShaderModuleSource =
    let bytes = r.Blob()
    // Zero matches no format, so a blob too short for a magic is treated as RGIR.
    let leading =
        if bytes.Length < 4 then 0u
        else readU32LE bytes 0
    let canonical =
        match leading with
        | DxbcMagic
        | AlphaTestMagic
        | 0xFFFE0200u
        | 0xFFFE0300u
        | 0xFFFF0200u
        | 0xFFFF0300u ->
            match decoders.Dxbc with
            | Some decodeShader -> lowerShader MaxCommandBytes decodeShader bytes
            | Option.None -> bytes
        | SpirvMagic ->
            match decoders.Spirv with
            | Some decodeShader ->
                let encoded = lowerShader r.SpirvIrRemaining decodeShader bytes
                r.ChargeSpirvIr(encoded.Length)
                encoded
            | Option.None -> bytes
        | _ -> bytes
    ShaderModuleSource.IrKernel(checkedKernel canonical)

// --- descriptors ------------------------------------------------------------

let private writeBufferDescriptor (w: Writer) (d: BufferDescriptor) : unit =
    w.U64(d.Size)
    writeBufferUsage w d.Usage
    w.Str(d.Label)

let private readBufferDescriptor (r: Reader) : BufferDescriptor =
    let size = r.U64()
    let usage = readBufferUsage r
    let label = r.Str()
    { Size = size; Usage = usage; Label = label }

let private writeTextureDescriptor (w: Writer) (d: TextureDescriptor) : unit =
    w.U32(d.Width)
    w.U32(d.Height)
    w.U32(d.DepthOrArrayLayers)
    w.U32(d.MipLevelCount)
    writeTextureDimension w d.Dimension
    writeTextureFormat w d.Format
    writeTextureUsage w d.Usage
    w.Str(d.Label)

let private readTextureDescriptor (r: Reader) : TextureDescriptor =
    let width = r.U32()
    let height = r.U32()
    let layers = r.U32()
    let mips = r.U32()
    let dimension = readTextureDimension r
    let format = readTextureFormat r
    let usage = readTextureUsage r
    let label = r.Str()
    { Width = width
      Height = height
      DepthOrArrayLayers = layers
      MipLevelCount = mips
      Dimension = dimension
      Format = format
      Usage = usage
      Label = label }

let private writeViewDescriptor (w: Writer) (d: TextureViewDescriptor) : unit =
    writeOption w d.Format writeTextureFormat
    w.U32(d.BaseMipLevel)
    w.U32(d.MipLevelCount)
    w.U32(d.BaseArrayLayer)
    w.U32(d.ArrayLayerCount)

let private readViewDescriptor (r: Reader) : TextureViewDescriptor =
    let format = readOption r readTextureFormat
    let baseMip = r.U32()
    let mips = r.U32()
    let baseLayer = r.U32()
    let layers = r.U32()
    { Format = format
      BaseMipLevel = baseMip
      MipLevelCount = mips
      BaseArrayLayer = baseLayer
      ArrayLayerCount = layers }

let private writeSamplerDescriptor (w: Writer) (d: SamplerDescriptor) : unit =
    writeAddress w d.AddressModeU
    writeAddress w d.AddressModeV
    writeAddress w d.AddressModeW
    writeFilter w d.MagFilter
    writeFilter w d.MinFilter
    writeFilter w d.MipmapFilter
    w.F32(d.MaxAnisotropy)
    writeOption w d.Compare writeCompare

let private readSamplerDescriptor (r: Reader) : SamplerDescriptor =
    let u = readAddress r
    let v = readAddress r
    let addressW = readAddress r
    let mag = readFilter r
    let minFilter = readFilter r
    let mip = readFilter r
    let anisotropy = r.F32()
    let compareFn = readOption r readCompare
    { AddressModeU = u
      AddressModeV = v
      AddressModeW = addressW
      MagFilter = mag
      MinFilter = minFilter
      MipmapFilter = mip
      MaxAnisotropy = anisotropy
      Compare = compareFn }

let private writeShaderDescriptor (w: Writer) (d: ShaderModuleDescriptor) : unit =
    writeShaderSource w d.Source
    w.Str(d.Label)

let private readShaderDescriptor (decoders: ShaderDecoders) (r: Reader) : ShaderModuleDescriptor =
    let source = readShaderSource decoders r
    let label = r.Str()
    { Source = source; Label = label }

let private writeLayoutEntry (w: Writer) (e: BindGroupLayoutEntry) : unit =
    w.U32(e.Binding)
    writeShaderStage w e.Visibility
    writeBindingType w e.Type

let private readLayoutEntry (r: Reader) : BindGroupLayoutEntry =
    let binding = r.U32()
    let visibility = readShaderStage r
    let bindingType = readBindingType r
    { Binding = binding; Visibility = visibility; Type = bindingType }

let private writeLayoutDescriptor (w: Writer) (d: BindGroupLayoutDescriptor) : unit =
    writeArray w "bind group layout entry" d.Entries writeLayoutEntry
    w.Str(d.Label)

let private readLayoutDescriptor (r: Reader) : BindGroupLayoutDescriptor =
    let entries = readArray r "bind group layout entry" 9 readLayoutEntry
    let label = r.Str()
    { Entries = entries; Label = label }

let private writeBindGroupResource (w: Writer) (v: BindGroupResource) : unit =
    match v with
    | BindGroupResource.BufferBinding(buffer, offset, size) ->
        w.U8(0uy)
        writeBuffer w buffer
        w.U64(offset)
        w.U64(size)
    | BindGroupResource.SamplerBinding sampler ->
        w.U8(1uy)
        writeSampler w sampler
    | BindGroupResource.TextureViewBinding view ->
        w.U8(2uy)
        writeView w view
    | BindGroupResource.CombinedImageSamplerBinding(view, sampler) ->
        w.U8(3uy)
        writeView w view
        writeSampler w sampler

let private readBindGroupResource (r: Reader) : BindGroupResource =
    match r.U8() with
    | 0uy ->
        let buffer = readBuffer r
        let offset = r.U64()
        let size = r.U64()
        BindGroupResource.BufferBinding(buffer, offset, size)
    | 1uy -> BindGroupResource.SamplerBinding(readSampler r)
    | 2uy -> BindGroupResource.TextureViewBinding(readView r)
    | 3uy ->
        let view = readView r
        let sampler = readSampler r
        BindGroupResource.CombinedImageSamplerBinding(view, sampler)
    | t -> badTag "bind group resource" t

let private writeBindGroupEntry (w: Writer) (e: BindGroupEntry) : unit =
    w.U32(e.Binding)
    writeBindGroupResource w e.Resource

let private readBindGroupEntry (r: Reader) : BindGroupEntry =
    let binding = r.U32()
    let resource = readBindGroupResource r
    { Binding = binding; Resource = resource }

let private writeBindGroupDescriptor (w: Writer) (d: BindGroupDescriptor) : unit =
    writeLayout w d.Layout
    writeArray w "bind group entry" d.Entries writeBindGroupEntry
    w.Str(d.Label)

let private readBindGroupDescriptor (r: Reader) : BindGroupDescriptor =
    let layout = readLayout r
    let entries = readArray r "bind group entry" 13 readBindGroupEntry
    let label = r.Str()
    { Layout = layout; Entries = entries; Label = label }

let private writeVertexAttribute (w: Writer) (a: VertexAttribute) : unit =
    writeVertexFormat w a.Format
    w.U64(a.Offset)
    w.U32(a.ShaderLocation)

let private readVertexAttribute (r: Reader) : VertexAttribute =
    let format = readVertexFormat r
    let offset = r.U64()
    let location = r.U32()
    { Format = format; Offset = offset; ShaderLocation = location }

let private writeVertexLayout (w: Writer) (l: VertexBufferLayout) : unit =
    w.U64(l.ArrayStride)
    writeStepMode w l.StepMode
    writeArray w "vertex attribute" l.Attributes writeVertexAttribute

let private readVertexLayout (r: Reader) : VertexBufferLayout =
    let stride = r.U64()
    let stepMode = readStepMode r
    let attributes = readArray r "vertex attribute" 13 readVertexAttribute
    { ArrayStride = stride; StepMode = stepMode; Attributes = attributes }

let private writeBlendComponent (w: Writer) (c: BlendComponent) : unit =
    writeBlendFactor w c.SrcFactor
    writeBlendFactor w c.DstFactor
    writeBlendOperation w c.Operation

let private readBlendComponent (r: Reader) : BlendComponent =
    let src = readBlendFactor r
    let dst = readBlendFactor r
    let operation = readBlendOperation r
    { SrcFactor = src; DstFactor = dst; Operation = operation }

let private writeBlendState (w: Writer) (b: BlendState) : unit =
    writeBlendComponent w b.Color
    writeBlendComponent w b.Alpha

let private readBlendState (r: Reader) : BlendState =
    let color = readBlendComponent r
    let alpha = readBlendComponent r
    { Color = color; Alpha = alpha }

let private writeColorTarget (w: Writer) (t: ColorTargetState) : unit =
    writeTextureFormat w t.Format
    writeOption w t.Blend writeBlendState
    writeColorWriteMask w t.WriteMask

let private readColorTarget (r: Reader) : ColorTargetState =
    let format = readTextureFormat r
    let blend = readOption r readBlendState
    let mask = readColorWriteMask r
    { Format = format; Blend = blend; WriteMask = mask }

let private writeDepthStencil (w: Writer) (d: DepthStencilState) : unit =
    writeTextureFormat w d.Format
    w.Bool(d.DepthWriteEnabled)
    writeCompare w d.DepthCompare

let private readDepthStencil (r: Reader) : DepthStencilState =
    let format = readTextureFormat r
    let writeEnabled = r.Bool()
    let compareFn = readCompare r
    { Format = format; DepthWriteEnabled = writeEnabled; DepthCompare = compareFn }

let private writeStencilFace (w: Writer) (f: StencilFaceState) : unit =
    writeCompare w f.Compare
    writeStencilOperation w f.FailOp
    writeStencilOperation w f.DepthFailOp
    writeStencilOperation w f.PassOp
    w.U8(f.ReadMask)
    w.U8(f.WriteMask)

let private readStencilFace (r: Reader) : StencilFaceState =
    let compareFn = readCompare r
    let failOp = readStencilOperation r
    let depthFailOp = readStencilOperation r
    let passOp = readStencilOperation r
    let readMask = r.U8()
    let writeMask = r.U8()
    { Compare = compareFn
      FailOp = failOp
      DepthFailOp = depthFailOp
      PassOp = passOp
      ReadMask = readMask
      WriteMask = writeMask }

let private writeStencilState (w: Writer) (s: StencilState) : unit =
    writeStencilFace w s.Front
    writeStencilFace w s.Back

let private readStencilState (r: Reader) : StencilState =
    let front = readStencilFace r
    let back = readStencilFace r
    { Front = front; Back = back }

let private writePrimitive (w: Writer) (p: PrimitiveState) : unit =
    writeTopology w p.Topology
    writeFrontFace w p.FrontFace
    writeCullMode w p.CullMode

let private readPrimitive (r: Reader) : PrimitiveState =
    let topology = readTopology r
    let frontFace = readFrontFace r
    let cullMode = readCullMode r
    { Topology = topology; FrontFace = frontFace; CullMode = cullMode }

let private writeRenderPipelineDescriptor (w: Writer) (d: RenderPipelineDescriptor) : unit =
    writeArray w "bind group layout" d.BindGroupLayouts writeLayout
    writeShader w d.VertexShader
    w.Str(d.VertexEntryPoint)
    writeArray w "vertex buffer" d.VertexBuffers writeVertexLayout
    writeOption w d.FragmentShader writeShader
    w.Str(d.FragmentEntryPoint)
    writeArray w "color target" d.Targets writeColorTarget
    writePrimitive w d.Primitive
    writeOption w d.DepthStencil writeDepthStencil
    w.Str(d.Label)

let private readRenderPipelineDescriptor (r: Reader) : RenderPipelineDescriptor =
    let layouts = readArray r "bind group layout" 8 readLayout
    let vertexShader = readShader r
    let vertexEntry = r.Str()
    let vertexBuffers = readArray r "vertex buffer" 13 readVertexLayout
    let fragmentShader = readOption r readShader
    let fragmentEntry = r.Str()
    let targets = readArray r "color target" 6 readColorTarget
    let primitive = readPrimitive r
    let depthStencil = readOption r readDepthStencil
    let label = r.Str()
    { BindGroupLayouts = layouts
      VertexShader = vertexShader
      VertexEntryPoint = vertexEntry
      VertexBuffers = vertexBuffers
      FragmentShader = fragmentShader
      FragmentEntryPoint = fragmentEntry
      Targets = targets
      Primitive = primitive
      DepthStencil = depthStencil
      Label = label }

let private writeComputePipelineDescriptor (w: Writer) (d: ComputePipelineDescriptor) : unit =
    writeArray w "bind group layout" d.BindGroupLayouts writeLayout
    writeShader w d.Shader
    w.Str(d.EntryPoint)
    w.Str(d.Label)

let private readComputePipelineDescriptor (r: Reader) : ComputePipelineDescriptor =
    let layouts = readArray r "bind group layout" 8 readLayout
    let shader = readShader r
    let entry = r.Str()
    let label = r.Str()
    { BindGroupLayouts = layouts; Shader = shader; EntryPoint = entry; Label = label }

let private writeColor (w: Writer) (c: Color4) : unit =
    w.F32(c.R)
    w.F32(c.G)
    w.F32(c.B)
    w.F32(c.A)

let private readColor (r: Reader) : Color4 =
    let red = r.F32()
    let green = r.F32()
    let blue = r.F32()
    let alpha = r.F32()
    { R = red; G = green; B = blue; A = alpha }

let private writeColorAttachment (w: Writer) (a: RenderPassColorAttachment) : unit =
    writeView w a.View
    writeLoadOp w a.LoadOp
    writeStoreOp w a.StoreOp
    writeColor w a.ClearValue

let private readColorAttachment (r: Reader) : RenderPassColorAttachment =
    let view = readView r
    let loadOp = readLoadOp r
    let storeOp = readStoreOp r
    let clear = readColor r
    { View = view; LoadOp = loadOp; StoreOp = storeOp; ClearValue = clear }

let private writeDepthAttachment (w: Writer) (a: RenderPassDepthStencilAttachment) : unit =
    writeView w a.View
    writeLoadOp w a.DepthLoadOp
    writeStoreOp w a.DepthStoreOp
    w.F32(a.DepthClearValue)
    writeLoadOp w a.StencilLoadOp
    writeStoreOp w a.StencilStoreOp
    w.U32(a.StencilClearValue)

let private readDepthAttachment (r: Reader) : RenderPassDepthStencilAttachment =
    let view = readView r
    let depthLoad = readLoadOp r
    let depthStore = readStoreOp r
    let depthClear = r.F32()
    let stencilLoad = readLoadOp r
    let stencilStore = readStoreOp r
    let stencilClear = r.U32()
    { View = view
      DepthLoadOp = depthLoad
      DepthStoreOp = depthStore
      DepthClearValue = depthClear
      StencilLoadOp = stencilLoad
      StencilStoreOp = stencilStore
      StencilClearValue = stencilClear }

let private writeRenderPass (w: Writer) (d: RenderPassDescriptor) : unit =
    writeArray w "color attachment" d.ColorAttachments writeColorAttachment
    writeOption w d.DepthStencilAttachment writeDepthAttachment
    w.Str(d.Label)

let private readRenderPass (r: Reader) : RenderPassDescriptor =
    let colors = readArray r "color attachment" 26 readColorAttachment
    let depth = readOption r readDepthAttachment
    let label = r.Str()
    { ColorAttachments = colors; DepthStencilAttachment = depth; Label = label }

// --- commands ---------------------------------------------------------------

let private writeGrantIndex (w: Writer) (index: int) : unit =
    w.Bounded("grant index", MaxGrants - 1, index)

let private readGrantIndex (r: Reader) : int =
    r.Bounded("grant index", MaxGrants - 1)

let private writeCommand (w: Writer) (command: Command) : unit =
    match command with
    // resources: 0x00xx
    | Command.CreateBuffer(h, d) ->
        w.U16(0x0001us)
        writeBuffer w h
        writeBufferDescriptor w d
    | Command.DestroyBuffer h ->
        w.U16(0x0002us)
        writeBuffer w h
    | Command.WriteBuffer(h, offset, grant) ->
        w.U16(0x0003us)
        writeBuffer w h
        w.U64(offset)
        writeGrantIndex w grant
    | Command.ReadBuffer(h, offset, length) ->
        w.U16(0x0004us)
        writeBuffer w h
        w.U64(offset)
        w.Bounded("read length", MaxGrantBytes, length)
    | Command.CreateTexture(h, d) ->
        w.U16(0x0005us)
        writeTexture w h
        writeTextureDescriptor w d
    | Command.DestroyTexture h ->
        w.U16(0x0006us)
        writeTexture w h
    | Command.WriteTexture(h, grant, a, b, c) ->
        w.U16(0x0007us)
        writeTexture w h
        writeGrantIndex w grant
        w.U32(a)
        w.U32(b)
        w.U32(c)
    | Command.CreateTextureView(h, texture, d) ->
        w.U16(0x0008us)
        writeView w h
        writeTexture w texture
        writeViewDescriptor w d
    | Command.DestroyTextureView h ->
        w.U16(0x0009us)
        writeView w h
    | Command.CreateSampler(h, d) ->
        w.U16(0x000Aus)
        writeSampler w h
        writeSamplerDescriptor w d
    | Command.DestroySampler h ->
        w.U16(0x000Bus)
        writeSampler w h
    | Command.CreateShaderModule(h, d) ->
        w.U16(0x000Cus)
        writeShader w h
        writeShaderDescriptor w d
    | Command.DestroyShaderModule h ->
        w.U16(0x000Dus)
        writeShader w h
    | Command.CreateBindGroupLayout(h, d) ->
        w.U16(0x000Eus)
        writeLayout w h
        writeLayoutDescriptor w d
    | Command.DestroyBindGroupLayout h ->
        w.U16(0x000Fus)
        writeLayout w h
    | Command.CreateBindGroup(h, d) ->
        w.U16(0x0010us)
        writeGroup w h
        writeBindGroupDescriptor w d
    | Command.DestroyBindGroup h ->
        w.U16(0x0011us)
        writeGroup w h
    | Command.CreateRenderPipeline(h, d) ->
        w.U16(0x0012us)
        writeRenderPipeline w h
        writeRenderPipelineDescriptor w d
    | Command.DestroyRenderPipeline h ->
        w.U16(0x0013us)
        writeRenderPipeline w h
    | Command.CreateComputePipeline(h, d) ->
        w.U16(0x0014us)
        writeComputePipeline w h
        writeComputePipelineDescriptor w d
    | Command.DestroyComputePipeline h ->
        w.U16(0x0015us)
        writeComputePipeline w h
    | Command.CreateStencilRenderPipeline(h, d, stencil) ->
        w.U16(0x0016us)
        writeRenderPipeline w h
        writeRenderPipelineDescriptor w d
        writeStencilState w stencil
    | Command.WriteTextureLayer(h, layer, grant, offset, pitch, x, y, width, height) ->
        w.U16(0x0017us)
        writeTexture w h
        w.U32(layer)
        writeGrantIndex w grant
        w.U64(offset)
        w.U32(pitch)
        w.U32(x)
        w.U32(y)
        w.U32(width)
        w.U32(height)
    // encoder: 0x01xx
    | Command.BeginEncoder -> w.U16(0x0101us)
    | Command.Finish h ->
        w.U16(0x0102us)
        writeCommandBuffer w h
    | Command.BeginRenderPass d ->
        w.U16(0x0103us)
        writeRenderPass w d
    | Command.BeginComputePass label ->
        w.U16(0x0104us)
        w.Str(label)
    | Command.EndRenderPass -> w.U16(0x0105us)
    | Command.EndComputePass -> w.U16(0x0106us)
    | Command.PrepareSampledTexture h ->
        w.U16(0x0107us)
        writeTexture w h
    | Command.CopyBufferToBuffer(src, srcOffset, dst, dstOffset, size) ->
        w.U16(0x0108us)
        writeBuffer w src
        w.U64(srcOffset)
        writeBuffer w dst
        w.U64(dstOffset)
        w.U64(size)
    | Command.CopyBufferToTexture(src, offset, a, dst, b, c, d, e) ->
        w.U16(0x0109us)
        writeBuffer w src
        w.U64(offset)
        w.U32(a)
        writeTexture w dst
        w.U32(b)
        w.U32(c)
        w.U32(d)
        w.U32(e)
    | Command.CopyTextureToBuffer(src, a, b, c, d, dst, offset, e) ->
        w.U16(0x010Aus)
        writeTexture w src
        w.U32(a)
        w.U32(b)
        w.U32(c)
        w.U32(d)
        writeBuffer w dst
        w.U64(offset)
        w.U32(e)
    | Command.CopyTextureToTexture(src, dst, a, b) ->
        w.U16(0x010Bus)
        writeTexture w src
        writeTexture w dst
        w.U32(a)
        w.U32(b)
    // passes: 0x02xx
    | Command.SetRenderPipeline h ->
        w.U16(0x0201us)
        writeRenderPipeline w h
    | Command.SetComputePipeline h ->
        w.U16(0x0202us)
        writeComputePipeline w h
    | Command.SetBindGroup(index, h) ->
        w.U16(0x0203us)
        w.U32(index)
        writeGroup w h
    | Command.SetVertexBuffer(slot, h, offset) ->
        w.U16(0x0204us)
        w.U32(slot)
        writeBuffer w h
        w.U64(offset)
    | Command.SetIndexBuffer(h, format, offset) ->
        w.U16(0x0205us)
        writeBuffer w h
        writeIndexFormat w format
        w.U64(offset)
    | Command.SetViewport(a, b, c, d, e, f) ->
        w.U16(0x0206us)
        w.F32(a)
        w.F32(b)
        w.F32(c)
        w.F32(d)
        w.F32(e)
        w.F32(f)
    | Command.SetScissorRect(a, b, c, d) ->
        w.U16(0x0207us)
        w.U32(a)
        w.U32(b)
        w.U32(c)
        w.U32(d)
    | Command.SetBlendConstant color ->
        w.U16(0x0208us)
        writeColor w color
    | Command.SetStencilReference value ->
        w.U16(0x0209us)
        w.U32(value)
    | Command.Draw(a, b, c, d) ->
        w.U16(0x020Aus)
        w.U32(a)
        w.U32(b)
        w.U32(c)
        w.U32(d)
    | Command.DrawIndexed(a, b, c, baseVertex, d) ->
        w.U16(0x020Bus)
        w.U32(a)
        w.U32(b)
        w.U32(c)
        w.I32(baseVertex)
        w.U32(d)
    | Command.DispatchWorkgroups(x, y, z) ->
        w.U16(0x020Cus)
        w.U32(x)
        w.U32(y)
        w.U32(z)
    | Command.SetStencilReferences(front, back) ->
        w.U16(0x020Dus)
        w.U8(front)
        w.U8(back)
    // queue: 0x03xx
    | Command.Submit buffers ->
        w.U16(0x0301us)
        writeArray w "command buffer" buffers writeCommandBuffer
    | Command.WaitIdle -> w.U16(0x0302us)

let private readCommand (decoders: ShaderDecoders) (r: Reader) : Command =
    match r.U16() with
    // resources
    | 0x0001us ->
        let h = readBuffer r
        Command.CreateBuffer(h, readBufferDescriptor r)
    | 0x0002us -> Command.DestroyBuffer(readBuffer r)
    | 0x0003us ->
        let h = readBuffer r
        let offset = r.U64()
        Command.WriteBuffer(h, offset, readGrantIndex r)
    | 0x0004us ->
        let h = readBuffer r
        let offset = r.U64()
        let length = r.Bounded("read length", MaxGrantBytes)
        Command.ReadBuffer(h, offset, length)
    | 0x0005us ->
        let h = readTexture r
        Command.CreateTexture(h, readTextureDescriptor r)
    | 0x0006us -> Command.DestroyTexture(readTexture r)
    | 0x0007us ->
        let h = readTexture r
        let grant = readGrantIndex r
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        Command.WriteTexture(h, grant, a, b, c)
    | 0x0008us ->
        let h = readView r
        let texture = readTexture r
        Command.CreateTextureView(h, texture, readViewDescriptor r)
    | 0x0009us -> Command.DestroyTextureView(readView r)
    | 0x000Aus ->
        let h = readSampler r
        Command.CreateSampler(h, readSamplerDescriptor r)
    | 0x000Bus -> Command.DestroySampler(readSampler r)
    | 0x000Cus ->
        let h = readShader r
        Command.CreateShaderModule(h, readShaderDescriptor decoders r)
    | 0x000Dus -> Command.DestroyShaderModule(readShader r)
    | 0x000Eus ->
        let h = readLayout r
        Command.CreateBindGroupLayout(h, readLayoutDescriptor r)
    | 0x000Fus -> Command.DestroyBindGroupLayout(readLayout r)
    | 0x0010us ->
        let h = readGroup r
        Command.CreateBindGroup(h, readBindGroupDescriptor r)
    | 0x0011us -> Command.DestroyBindGroup(readGroup r)
    | 0x0012us ->
        let h = readRenderPipeline r
        Command.CreateRenderPipeline(h, readRenderPipelineDescriptor r)
    | 0x0013us -> Command.DestroyRenderPipeline(readRenderPipeline r)
    | 0x0014us ->
        let h = readComputePipeline r
        Command.CreateComputePipeline(h, readComputePipelineDescriptor r)
    | 0x0015us -> Command.DestroyComputePipeline(readComputePipeline r)
    | 0x0016us ->
        let h = readRenderPipeline r
        let d = readRenderPipelineDescriptor r
        Command.CreateStencilRenderPipeline(h, d, readStencilState r)
    | 0x0017us ->
        let h = readTexture r
        let layer = r.U32()
        let grant = readGrantIndex r
        let offset = r.U64()
        let pitch = r.U32()
        let x = r.U32()
        let y = r.U32()
        let width = r.U32()
        let height = r.U32()
        Command.WriteTextureLayer(h, layer, grant, offset, pitch, x, y, width, height)
    // encoder
    | 0x0101us -> Command.BeginEncoder
    | 0x0102us -> Command.Finish(readCommandBuffer r)
    | 0x0103us -> Command.BeginRenderPass(readRenderPass r)
    | 0x0104us -> Command.BeginComputePass(r.Str())
    | 0x0105us -> Command.EndRenderPass
    | 0x0106us -> Command.EndComputePass
    | 0x0107us -> Command.PrepareSampledTexture(readTexture r)
    | 0x0108us ->
        let src = readBuffer r
        let srcOffset = r.U64()
        let dst = readBuffer r
        let dstOffset = r.U64()
        let size = r.U64()
        Command.CopyBufferToBuffer(src, srcOffset, dst, dstOffset, size)
    | 0x0109us ->
        let src = readBuffer r
        let offset = r.U64()
        let a = r.U32()
        let dst = readTexture r
        let b = r.U32()
        let c = r.U32()
        let d = r.U32()
        let e = r.U32()
        Command.CopyBufferToTexture(src, offset, a, dst, b, c, d, e)
    | 0x010Aus ->
        let src = readTexture r
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        let d = r.U32()
        let dst = readBuffer r
        let offset = r.U64()
        let e = r.U32()
        Command.CopyTextureToBuffer(src, a, b, c, d, dst, offset, e)
    | 0x010Bus ->
        let src = readTexture r
        let dst = readTexture r
        let a = r.U32()
        let b = r.U32()
        Command.CopyTextureToTexture(src, dst, a, b)
    // passes
    | 0x0201us -> Command.SetRenderPipeline(readRenderPipeline r)
    | 0x0202us -> Command.SetComputePipeline(readComputePipeline r)
    | 0x0203us ->
        let index = r.U32()
        Command.SetBindGroup(index, readGroup r)
    | 0x0204us ->
        let slot = r.U32()
        let h = readBuffer r
        let offset = r.U64()
        Command.SetVertexBuffer(slot, h, offset)
    | 0x0205us ->
        let h = readBuffer r
        let format = readIndexFormat r
        let offset = r.U64()
        Command.SetIndexBuffer(h, format, offset)
    | 0x0206us ->
        let a = r.F32()
        let b = r.F32()
        let c = r.F32()
        let d = r.F32()
        let e = r.F32()
        let f = r.F32()
        Command.SetViewport(a, b, c, d, e, f)
    | 0x0207us ->
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        let d = r.U32()
        Command.SetScissorRect(a, b, c, d)
    | 0x0208us -> Command.SetBlendConstant(readColor r)
    | 0x0209us -> Command.SetStencilReference(r.U32())
    | 0x020Aus ->
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        let d = r.U32()
        Command.Draw(a, b, c, d)
    | 0x020Bus ->
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        let baseVertex = r.I32()
        let d = r.U32()
        Command.DrawIndexed(a, b, c, baseVertex, d)
    | 0x020Cus ->
        let x = r.U32()
        let y = r.U32()
        let z = r.U32()
        Command.DispatchWorkgroups(x, y, z)
    | 0x020Dus ->
        let front = r.U8()
        let back = r.U8()
        Command.SetStencilReferences(front, back)
    // queue
    | 0x0301us -> Command.Submit(readArray r "command buffer" 8 readCommandBuffer)
    | 0x0302us -> Command.WaitIdle
    | opcode -> bad ("unknown opcode " + opcode.ToString())

// --- Streaming Zero-Alloc Decoder (Phase 1 Single-Pass Fused Fast Path) -----

/// Typed callback sink for zero-alloc streaming decode: hot draw/state opcodes
/// dispatch directly without allocating Command[] or Command DU instances.
type ICommandSink =
    abstract OnWriteBuffer : bufId: uint64 * offset: uint64 * grantIndex: int * isLast: bool -> unit
    abstract OnBeginEncoder : isLast: bool -> unit
    abstract OnFinish : cmdBufId: uint64 * isLast: bool -> unit
    abstract OnEndRenderPass : isLast: bool -> unit
    abstract OnEndComputePass : isLast: bool -> unit
    abstract OnSetRenderPipeline : pipeId: uint64 * isLast: bool -> unit
    abstract OnSetComputePipeline : pipeId: uint64 * isLast: bool -> unit
    abstract OnSetBindGroup : slot: uint32 * groupId: uint64 * isLast: bool -> unit
    abstract OnSetVertexBuffer : slot: uint32 * bufId: uint64 * offset: uint64 * isLast: bool -> unit
    abstract OnSetIndexBuffer : bufId: uint64 * format: IndexFormat * offset: uint64 * isLast: bool -> unit
    abstract OnSetViewport : x: float32 * y: float32 * w: float32 * h: float32 * near: float32 * far: float32 * isLast: bool -> unit
    abstract OnSetScissorRect : x: uint32 * y: uint32 * w: uint32 * h: uint32 * isLast: bool -> unit
    abstract OnSetBlendConstant : r: float32 * g: float32 * b: float32 * a: float32 * isLast: bool -> unit
    abstract OnSetStencilReference : value: uint32 * isLast: bool -> unit
    abstract OnSetStencilReferences : front: byte * back: byte * isLast: bool -> unit
    abstract OnDraw : count: uint32 * instances: uint32 * first: uint32 * firstInstance: uint32 * isLast: bool -> unit
    abstract OnDrawIndexed : count: uint32 * instances: uint32 * first: uint32 * baseVertex: int32 * firstInstance: uint32 * isLast: bool -> unit
    abstract OnDispatchWorkgroups : x: uint32 * y: uint32 * z: uint32 * isLast: bool -> unit
    abstract OnWaitIdle : isLast: bool -> unit
    /// Cold / resource-lifecycle commands fall back to Command DU dispatch.
    abstract OnCommand : cmd: Command * isLast: bool -> unit

let private streamDispatchOne (decoders: ShaderDecoders) (r: Reader) (sink: ICommandSink) (isLast: bool) : unit =
    let opcode = r.U16()
    match opcode with
    // hot path: zero Command DU allocation!
    | 0x0003us ->
        let bufId = r.Handle()
        let offset = r.U64()
        let g = readGrantIndex r
        sink.OnWriteBuffer(bufId, offset, g, isLast)
    | 0x0101us -> sink.OnBeginEncoder(isLast)
    | 0x0102us -> sink.OnFinish(r.Handle(), isLast)
    | 0x0105us -> sink.OnEndRenderPass(isLast)
    | 0x0106us -> sink.OnEndComputePass(isLast)
    | 0x0201us -> sink.OnSetRenderPipeline(r.Handle(), isLast)
    | 0x0202us -> sink.OnSetComputePipeline(r.Handle(), isLast)
    | 0x0203us ->
        let index = r.U32()
        let groupId = r.Handle()
        sink.OnSetBindGroup(index, groupId, isLast)
    | 0x0204us ->
        let slot = r.U32()
        let bufId = r.Handle()
        let offset = r.U64()
        sink.OnSetVertexBuffer(slot, bufId, offset, isLast)
    | 0x0205us ->
        let bufId = r.Handle()
        let fmt = readIndexFormat r
        let offset = r.U64()
        sink.OnSetIndexBuffer(bufId, fmt, offset, isLast)
    | 0x0206us ->
        let x = r.F32()
        let y = r.F32()
        let w = r.F32()
        let h = r.F32()
        let near = r.F32()
        let far = r.F32()
        sink.OnSetViewport(x, y, w, h, near, far, isLast)
    | 0x0207us ->
        let x = r.U32()
        let y = r.U32()
        let w = r.U32()
        let h = r.U32()
        sink.OnSetScissorRect(x, y, w, h, isLast)
    | 0x0208us ->
        let cr = r.F32()
        let cg = r.F32()
        let cb = r.F32()
        let ca = r.F32()
        sink.OnSetBlendConstant(cr, cg, cb, ca, isLast)
    | 0x0209us -> sink.OnSetStencilReference(r.U32(), isLast)
    | 0x020Aus ->
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        let d = r.U32()
        sink.OnDraw(a, b, c, d, isLast)
    | 0x020Bus ->
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        let baseVertex = r.I32()
        let d = r.U32()
        sink.OnDrawIndexed(a, b, c, baseVertex, d, isLast)
    | 0x020Cus ->
        let x = r.U32()
        let y = r.U32()
        let z = r.U32()
        sink.OnDispatchWorkgroups(x, y, z, isLast)
    | 0x020Dus ->
        let front = r.U8()
        let back = r.U8()
        sink.OnSetStencilReferences(front, back, isLast)
    | 0x0302us -> sink.OnWaitIdle(isLast)
    // cold resource / pass-begin / copy / submit commands
    | 0x0001us ->
        let h = readBuffer r
        sink.OnCommand(Command.CreateBuffer(h, readBufferDescriptor r), isLast)
    | 0x0002us -> sink.OnCommand(Command.DestroyBuffer(readBuffer r), isLast)
    | 0x0004us ->
        let h = readBuffer r
        let offset = r.U64()
        let length = r.Bounded("read length", MaxGrantBytes)
        sink.OnCommand(Command.ReadBuffer(h, offset, length), isLast)
    | 0x0005us ->
        let h = readTexture r
        sink.OnCommand(Command.CreateTexture(h, readTextureDescriptor r), isLast)
    | 0x0006us -> sink.OnCommand(Command.DestroyTexture(readTexture r), isLast)
    | 0x0007us ->
        let h = readTexture r
        let grant = readGrantIndex r
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        sink.OnCommand(Command.WriteTexture(h, grant, a, b, c), isLast)
    | 0x0008us ->
        let h = readView r
        let texture = readTexture r
        sink.OnCommand(Command.CreateTextureView(h, texture, readViewDescriptor r), isLast)
    | 0x0009us -> sink.OnCommand(Command.DestroyTextureView(readView r), isLast)
    | 0x000Aus ->
        let h = readSampler r
        sink.OnCommand(Command.CreateSampler(h, readSamplerDescriptor r), isLast)
    | 0x000Bus -> sink.OnCommand(Command.DestroySampler(readSampler r), isLast)
    | 0x000Cus ->
        let h = readShader r
        sink.OnCommand(Command.CreateShaderModule(h, readShaderDescriptor decoders r), isLast)
    | 0x000Dus -> sink.OnCommand(Command.DestroyShaderModule(readShader r), isLast)
    | 0x000Eus ->
        let h = readLayout r
        sink.OnCommand(Command.CreateBindGroupLayout(h, readLayoutDescriptor r), isLast)
    | 0x000Fus -> sink.OnCommand(Command.DestroyBindGroupLayout(readLayout r), isLast)
    | 0x0010us ->
        let h = readGroup r
        sink.OnCommand(Command.CreateBindGroup(h, readBindGroupDescriptor r), isLast)
    | 0x0011us -> sink.OnCommand(Command.DestroyBindGroup(readGroup r), isLast)
    | 0x0012us ->
        let h = readRenderPipeline r
        sink.OnCommand(Command.CreateRenderPipeline(h, readRenderPipelineDescriptor r), isLast)
    | 0x0013us -> sink.OnCommand(Command.DestroyRenderPipeline(readRenderPipeline r), isLast)
    | 0x0014us ->
        let h = readComputePipeline r
        sink.OnCommand(Command.CreateComputePipeline(h, readComputePipelineDescriptor r), isLast)
    | 0x0015us -> sink.OnCommand(Command.DestroyComputePipeline(readComputePipeline r), isLast)
    | 0x0016us ->
        let h = readRenderPipeline r
        let d = readRenderPipelineDescriptor r
        sink.OnCommand(Command.CreateStencilRenderPipeline(h, d, readStencilState r), isLast)
    | 0x0017us ->
        let h = readTexture r
        let layer = r.U32()
        let grant = readGrantIndex r
        let offset = r.U64()
        let pitch = r.U32()
        let x = r.U32()
        let y = r.U32()
        let width = r.U32()
        let height = r.U32()
        sink.OnCommand(Command.WriteTextureLayer(h, layer, grant, offset, pitch, x, y, width, height), isLast)
    | 0x0103us -> sink.OnCommand(Command.BeginRenderPass(readRenderPass r), isLast)
    | 0x0104us -> sink.OnCommand(Command.BeginComputePass(r.Str()), isLast)
    | 0x0107us -> sink.OnCommand(Command.PrepareSampledTexture(readTexture r), isLast)
    | 0x0108us ->
        let src = readBuffer r
        let srcOffset = r.U64()
        let dst = readBuffer r
        let dstOffset = r.U64()
        let size = r.U64()
        sink.OnCommand(Command.CopyBufferToBuffer(src, srcOffset, dst, dstOffset, size), isLast)
    | 0x0109us ->
        let src = readBuffer r
        let offset = r.U64()
        let a = r.U32()
        let dst = readTexture r
        let b = r.U32()
        let c = r.U32()
        let d = r.U32()
        let e = r.U32()
        sink.OnCommand(Command.CopyBufferToTexture(src, offset, a, dst, b, c, d, e), isLast)
    | 0x010Aus ->
        let src = readTexture r
        let a = r.U32()
        let b = r.U32()
        let c = r.U32()
        let d = r.U32()
        let dst = readBuffer r
        let offset = r.U64()
        let e = r.U32()
        sink.OnCommand(Command.CopyTextureToBuffer(src, a, b, c, d, dst, offset, e), isLast)
    | 0x010Bus ->
        let src = readTexture r
        let dst = readTexture r
        let a = r.U32()
        let b = r.U32()
        sink.OnCommand(Command.CopyTextureToTexture(src, dst, a, b), isLast)
    | 0x0301us -> sink.OnCommand(Command.Submit(readArray r "command buffer" 8 readCommandBuffer), isLast)
    | other -> bad ("unknown opcode " + other.ToString())

// --- public API -------------------------------------------------------------

let private failure (index: int) (message: string) : string =
    if index < 0 then "Render codec: " + message
    else "Render codec: command " + index.ToString() + ": " + message

/// Stream-decode a command buffer range directly into `sink` without allocating a Command[].
/// Returns the number of commands decoded, or Error on malformed wire input.
let streamDecodeRange
    (decodeDxbc: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (decodeSpirV: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (bytes: byte[])
    (offset: int)
    (length: int)
    (sink: ICommandSink)
    : Result<int, string> =
    let decoders = { Dxbc = decodeDxbc; Spirv = decodeSpirV }
    let mutable index = -1
    try
        if isNull bytes then bad "input is null"
        if offset < 0 || length < 0 || offset > bytes.Length - length then bad "slice out of bounds"
        if length > MaxCommandBytes then bad "command stream exceeds max size"
        if length < HeaderBytes then bad "input too short for header"
        let r = Reader(bytes, offset, length)
        if r.U32() <> Magic then bad "invalid RGCS magic"
        if r.U16() <> FormatVersion then bad "unsupported version"
        if r.U16() <> 0us then bad "reserved flags are not zero"
        let count = r.Count("command", MaxCommands, 2)
        let lastIdx = count - 1
        let mutable i = 0
        while i < count do
            index <- i
            streamDispatchOne decoders r sink (i = lastIdx)
            i <- i + 1
        index <- -1
        if r.Remaining <> 0 then bad "trailing bytes after last command"
        Ok count
    with
    | CodecError message -> Error(failure index message)
    | ex -> Error(failure index ex.Message)

#if !RBT
/// Zero-copy streaming decode from ReadOnlyMemory<byte> into `sink`.
let streamDecodeMemoryWithShaders
    (decodeDxbc: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (decodeSpirV: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (bytes: ReadOnlyMemory<byte>)
    (sink: ICommandSink)
    : Result<int, string> =
    let mutable seg = ArraySegment<byte>()
    if System.Runtime.InteropServices.MemoryMarshal.TryGetArray(bytes, &seg) then
        streamDecodeRange decodeDxbc decodeSpirV seg.Array seg.Offset seg.Count sink
    else
        let arr = bytes.ToArray()
        streamDecodeRange decodeDxbc decodeSpirV arr 0 arr.Length sink
#endif

/// Encode a command stream. Every limit decode enforces is enforced here too.
let encode (commands: Command array) : Result<byte[], string> =
    let mutable index = -1
    try
        if isNull commands then bad "command array is null"
        if commands.Length > MaxCommands then bad "too many commands"
        let w = Writer()
        w.U32(Magic)
        w.U16(FormatVersion)
        w.U16(0us)
        w.I32(commands.Length)
        for i in 0 .. commands.Length - 1 do
            index <- i
            writeCommand w commands.[i]
        Ok(w.ToArray())
    with
    | CodecError message -> Error(failure index message)
    // Null descriptors and kernels IrBinary refuses to encode.
    | ex -> Error(failure index ex.Message)

let private decodeStreamRange (decoders: ShaderDecoders) (bytes: byte[]) (offset: int) (length: int) : Result<Command array, string> =
    let mutable index = -1
    try
        if isNull bytes then bad "input is null"
        if offset < 0 || length < 0 || offset > bytes.Length - length then bad "slice out of bounds"
        if length > MaxCommandBytes then bad "command stream exceeds max size"
        if length < HeaderBytes then bad "input too short for header"
        let r = Reader(bytes, offset, length)
        if r.U32() <> Magic then bad "invalid RGCS magic"
        if r.U16() <> FormatVersion then bad "unsupported version"
        if r.U16() <> 0us then bad "reserved flags are not zero"
        let count = r.Count("command", MaxCommands, 2)
        let commands = Array.zeroCreate<Command> count
        for i in 0 .. count - 1 do
            index <- i
            commands.[i] <- readCommand decoders r
        index <- -1
        if r.Remaining <> 0 then bad "trailing bytes after last command"
        Ok commands
    with
    | CodecError message -> Error(failure index message)
    // Fail closed if shader decoding or validation throws on hostile input.
    | ex -> Error(failure index ex.Message)

let private decodeStream (decoders: ShaderDecoders) (bytes: byte[]) : Result<Command array, string> =
    if isNull bytes then Error "Render codec: input is null"
    else decodeStreamRange decoders bytes 0 bytes.Length

#if !RBT
/// Decode an untrusted command stream directly from a ReadOnlyMemory<byte> slice (0 copies when array-backed).
let decodeMemoryWithShaders
    (decodeDxbc: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (decodeSpirV: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (bytes: ReadOnlyMemory<byte>)
    : Result<Command array, string> =
    let mutable seg = ArraySegment<byte>()
    if System.Runtime.InteropServices.MemoryMarshal.TryGetArray(bytes, &seg) then
        decodeStreamRange { Dxbc = decodeDxbc; Spirv = decodeSpirV } seg.Array seg.Offset seg.Count
    else
        decodeStream { Dxbc = decodeDxbc; Spirv = decodeSpirV } (bytes.ToArray())
#endif

/// Decode an untrusted command stream. Shader modules must be canonical RGIR and
/// always decode to IrKernel.
let decode (bytes: byte[]) : Result<Command array, string> =
    decodeStream { Dxbc = Option.None; Spirv = Option.None } bytes

/// As decode, but shader blobs starting with "DXBC", "RD9A" or a D3D9 vs/ps 2.0 or
/// 3.0 version token go through decodeDxbc, which must tell them apart itself.
let decodeWithDxbc (decodeDxbc: byte[] -> Result<Gpu.Ir.Kernel, string>) (bytes: byte[]) : Result<Command array, string> =
    decodeStream { Dxbc = Some decodeDxbc; Spirv = Option.None } bytes

/// As decode, with an independent optional decoder per bytecode format. decodeDxbc is
/// as for decodeWithDxbc; decodeSpirV receives only shader blobs starting with the
/// little-endian SPIR-V magic. A format without a decoder is rejected, as in decode.
let decodeWithShaders
    (decodeDxbc: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (decodeSpirV: (byte[] -> Result<Gpu.Ir.Kernel, string>) option)
    (bytes: byte[])
    : Result<Command array, string> =
    decodeStream { Dxbc = decodeDxbc; Spirv = decodeSpirV } bytes
