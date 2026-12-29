/// Render/1 and RGIR encoding for producers that have neither .NET nor floating point,
/// such as RBT-OS. Only arrays, integers and loops; no dependencies.
///
/// Service.fs defines the RND1 envelope, Codec.fs the RGCS commands and Core/IrBinary.fs
/// the RGIR shaders; this writes the subset that native producers use. Provider.fs has
/// the rules for a valid batch: nothing here checks them.
module Rbt.Gpu.Render.Portable

// --- limits, from Protocol.fs --------------------------------------------------

let MaxCommandBytes = 4194304
let MaxCommands = 65536
let MaxGrants = 1024
let MaxGrantBytes = 67108864

// --- enumerations, as encoded --------------------------------------------------

let BufferCopyDst = 2
let BufferVertex = 8

let TextureCopySrc = 1
let TextureCopyDst = 2
let TextureBinding = 4
let TextureRenderAttachment = 16

let VertexFloat32x2 = 1
let VertexFloat32x4 = 3
let VertexUnorm8x4 = 12

let StageVertex = 0
let StageFragment = 1

// --- writer --------------------------------------------------------------------

/// Counts bytes and commands, and stores what fits. With no data it only measures.
type Writer = { Data: byte[]; mutable At: int; mutable Commands: int }

let newWriter (data: byte[]) : Writer = { Data = data; At = 0; Commands = 0 }

let u8 (w: Writer) (value: int) : unit =
    if w.At < w.Data.Length then w.Data.[w.At] <- byte (value &&& 255)
    w.At <- w.At + 1

let u32 (w: Writer) (value: int) : unit =
    u8 w value
    u8 w (value >>> 8)
    u8 w (value >>> 16)
    u8 w (value >>> 24)

let private low (value: int64) : int = int (value &&& 0xFFFFFFFFL)
let private high (value: int64) : int = int ((value >>> 32) &&& 0xFFFFFFFFL)

let u64 (w: Writer) (value: int64) : unit =
    u32 w (low value)
    u32 w (high value)

/// The string "main".
let mainName (w: Writer) : unit =
    u32 w 4
    u32 w 0x6E69616D

let private noLabel (w: Writer) : unit = u32 w 0

// --- float32 bits --------------------------------------------------------------

/// 1.0
let One = 0x3F800000

/// The float32 bits of value / scale, rounded to nearest, for a positive scale. The
/// magnitudes of both must be below 2^38.
let ratio (value: int64) (scale: int64) : int =
    if value = 0L then 0
    else
        let mutable n = if value < 0L then 0L - value else value
        let mutable d = scale
        let mutable exponent = 127
        while n < d do
            n <- n * 2L
            exponent <- exponent - 1
        while n >= 2L * d do
            d <- d * 2L
            exponent <- exponent + 1
        // 2^23 .. 2^24. The leading bit adds one to the exponent field.
        let bits = int (((n <<< 23) + d / 2L) / d)
        (if value < 0L then 1 <<< 31 else 0) ||| (((exponent - 1) <<< 23) + bits)

// --- envelope ------------------------------------------------------------------

/// Bytes before the grant lengths. Present ids from 2^32 need one more word.
let private headerBytes (presentId: int64) : int = if high presentId = 0 then 16 else 20

/// Bytes before the commands.
let envelopeBytes (presentId: int64) (grants: int) : int = headerBytes presentId + 4 * grants

/// Write up to the grant lengths. The caller continues with a u32 length per grant,
/// the commands, the grants, and zeros up to a multiple of 4. Present id 0 is none.
let beginEnvelope (w: Writer) (commandBytes: int) (grants: int) (presentId: int64) : unit =
    let wide = high presentId <> 0
    u32 w 0x31444E52 // "RND1"
    u32 w commandBytes
    u32 w (if wide then grants ||| (1 <<< 31) else grants)
    u32 w (low presentId)
    if wide then u32 w (high presentId)

// --- commands ------------------------------------------------------------------

let beginCommands (w: Writer) (count: int) : unit =
    u32 w 0x53434752 // "RGCS"
    u32 w 1 // Version 1, no flags
    u32 w count

let private command (w: Writer) (opcode: int) : unit =
    u8 w opcode
    u8 w (opcode >>> 8)
    w.Commands <- w.Commands + 1

let private handleCommand (w: Writer) (opcode: int) (id: int64) : unit =
    command w opcode
    u64 w id

let createBuffer (w: Writer) (id: int64) (size: int) (usage: int) : unit =
    handleCommand w 0x0001 id
    u64 w (int64 size)
    u32 w usage
    noLabel w

let destroyBuffer (w: Writer) (id: int64) : unit = handleCommand w 0x0002 id

/// Write a whole grant at the start of a buffer.
let writeBuffer (w: Writer) (id: int64) (grant: int) : unit =
    handleCommand w 0x0003 id
    u64 w 0L
    u32 w grant

/// Return the first bytes of a buffer. Only valid as the last command of a frame that
/// presents nothing.
let readBuffer (w: Writer) (id: int64) (length: int) : unit =
    handleCommand w 0x0004 id
    u64 w 0L
    u32 w length

/// A single-level 2D BGRA8 texture. The label is `label` spaces, which can pad the
/// command stream.
let createTexture (w: Writer) (id: int64) (width: int) (height: int) (usage: int) (label: int) : unit =
    handleCommand w 0x0005 id
    u32 w width
    u32 w height
    u32 w 1 // Layers
    u32 w 1 // Mip levels
    u8 w 1 // D2
    u8 w 2 // BGRA8Unorm
    u32 w usage
    u32 w label
    for i = 1 to label do u8 w 32

let destroyTexture (w: Writer) (id: int64) : unit = handleCommand w 0x0006 id

/// Write a grant of tightly packed rows.
let writeTexture (w: Writer) (id: int64) (grant: int) (width: int) (height: int) : unit =
    handleCommand w 0x0007 id
    u32 w grant
    u32 w 0 // Tightly packed
    u32 w width
    u32 w height

/// View a single-level texture in its own format.
let createView (w: Writer) (id: int64) (texture: int64) : unit =
    handleCommand w 0x0008 id
    u64 w texture
    u8 w 0 // The texture's format
    u32 w 0
    u32 w 1
    u32 w 0
    u32 w 1

let destroyView (w: Writer) (id: int64) : unit = handleCommand w 0x0009 id

/// Nearest filtering, clamped to the edge.
let createNearestSampler (w: Writer) (id: int64) : unit =
    handleCommand w 0x000A id
    for i = 1 to 6 do u8 w 0 // Clamp u, v, w; nearest mag, min, mip
    u32 w One // Anisotropy
    u8 w 0 // No comparison

let destroySampler (w: Writer) (id: int64) : unit = handleCommand w 0x000B id

let destroyShader (w: Writer) (id: int64) : unit = handleCommand w 0x000D id

/// Binding 0 is a texture with its sampler, for fragment shaders.
let createImageLayout (w: Writer) (id: int64) : unit =
    handleCommand w 0x000E id
    u32 w 1
    u32 w 0 // Binding
    u32 w 2 // Fragment
    u8 w 4 // CombinedImageSampler
    noLabel w

let destroyLayout (w: Writer) (id: int64) : unit = handleCommand w 0x000F id

/// A bind group for createImageLayout.
let createImageGroup (w: Writer) (id: int64) (layout: int64) (view: int64) (sampler: int64) : unit =
    handleCommand w 0x0010 id
    u64 w layout
    u32 w 1
    u32 w 0 // Binding
    u8 w 3 // View and sampler
    u64 w view
    u64 w sampler
    noLabel w

let destroyGroup (w: Writer) (id: int64) : unit = handleCommand w 0x0011 id

/// Begin a pipeline with one buffer of per-vertex data. The caller continues with
/// `attributes` calls to vertexAttribute, then endPipeline. Layout 0 is none.
let beginPipeline (w: Writer) (id: int64) (layout: int64) (vertexShader: int64) (stride: int) (attributes: int) : unit =
    handleCommand w 0x0012 id
    if layout = 0L then u32 w 0
    else
        u32 w 1
        u64 w layout
    u64 w vertexShader
    mainName w
    u32 w 1 // One vertex buffer
    u64 w (int64 stride)
    u8 w 0 // Per vertex
    u32 w attributes

let vertexAttribute (w: Writer) (format: int) (offset: int) (location: int) : unit =
    u8 w format
    u64 w (int64 offset)
    u32 w location

// Blend factors.
let private FactorZero = 0
let private FactorOne = 1
let private FactorOneMinusSrcAlpha = 5

let private beginTarget (w: Writer) (fragmentShader: int64) : unit =
    u8 w 1
    u64 w fragmentShader
    mainName w
    u32 w 1 // One target
    u8 w 2 // BGRA8Unorm

let private endTarget (w: Writer) (mask: int) : unit =
    u32 w mask
    u8 w 3 // TriangleList
    u8 w 0 // CCW
    u8 w 0 // No culling
    u8 w 0 // No depth
    noLabel w

/// Add source * `source` to target * `target` in all four channels.
let private endBlendedPipeline (w: Writer) (fragmentShader: int64) (source: int) (target: int) : unit =
    beginTarget w fragmentShader
    u8 w 1
    for i = 1 to 2 do // Color, alpha
        u8 w source
        u8 w target
        u8 w 0 // Add
    endTarget w 15 // RGBA

/// Draw triangles of either winding into one BGRA8 target. Blending is premultiplied
/// source over; without it, RGB is replaced and the target's alpha is kept.
let endPipeline (w: Writer) (fragmentShader: int64) (blended: bool) : unit =
    if blended then endBlendedPipeline w fragmentShader FactorOne FactorOneMinusSrcAlpha
    else
        beginTarget w fragmentShader
        u8 w 0
        endTarget w 7 // RGB

/// As endPipeline, but replace all four channels.
let endReplacePipeline (w: Writer) (fragmentShader: int64) : unit =
    beginTarget w fragmentShader
    u8 w 0
    endTarget w 15 // RGBA

/// As endPipeline, but only scale the target by one minus the source's alpha.
let endErasePipeline (w: Writer) (fragmentShader: int64) : unit =
    endBlendedPipeline w fragmentShader FactorZero FactorOneMinusSrcAlpha

/// As endPipeline, but add the source to the target.
let endAddPipeline (w: Writer) (fragmentShader: int64) : unit =
    endBlendedPipeline w fragmentShader FactorOne FactorOne

let destroyPipeline (w: Writer) (id: int64) : unit = handleCommand w 0x0013 id

let beginEncoder (w: Writer) : unit = command w 0x0101

/// Finish the encoder and submit it. `id` names its command buffer.
let submitEncoder (w: Writer) (id: int64) : unit =
    handleCommand w 0x0102 id // Finish
    command w 0x0301 // Submit
    u32 w 1
    u64 w id

let private channel (w: Writer) (value: uint32) : unit = u32 w (ratio (int64 (value &&& 255u)) 255L)

/// Draw to one color view, cleared to an ARGB color or else keeping its contents.
let beginRenderPass (w: Writer) (view: int64) (clear: bool) (argb: uint32) : unit =
    command w 0x0103
    u32 w 1
    u64 w view
    u8 w (if clear then 1 else 0)
    u8 w 0 // Store
    channel w (argb >>> 16)
    channel w (argb >>> 8)
    channel w argb
    channel w (argb >>> 24)
    u8 w 0 // No depth
    noLabel w

let endRenderPass (w: Writer) : unit = command w 0x0105

/// Make earlier rendering to a texture visible to the shaders of later passes. Must be
/// recorded in an encoder, outside its passes, before a pass that samples the texture.
let prepareSampledTexture (w: Writer) (texture: int64) : unit = handleCommand w 0x0107 texture

/// Copy from the top left of a texture into tightly packed rows at the start of a buffer.
let copyTextureToBuffer (w: Writer) (texture: int64) (width: int) (height: int) (buffer: int64) : unit =
    handleCommand w 0x010A texture
    u32 w 0
    u32 w 0
    u32 w width
    u32 w height
    u64 w buffer
    u64 w 0L
    u32 w 0 // Tightly packed

let setPipeline (w: Writer) (id: int64) : unit = handleCommand w 0x0201 id

/// Set bind group 0.
let setGroup (w: Writer) (id: int64) : unit =
    command w 0x0203
    u32 w 0
    u64 w id

/// Set vertex buffer 0.
let setVertexBuffer (w: Writer) (id: int64) : unit =
    command w 0x0204
    u32 w 0
    u64 w id
    u64 w 0L

let setScissor (w: Writer) (x: int) (y: int) (width: int) (height: int) : unit =
    command w 0x0207
    u32 w x
    u32 w y
    u32 w width
    u32 w height

let draw (w: Writer) (count: int) (first: int) : unit =
    command w 0x020A
    u32 w count
    u32 w 1 // Instances
    u32 w first
    u32 w 0

// --- shaders -------------------------------------------------------------------

/// The type f32.
let scalar (w: Writer) : unit =
    u8 w 0
    u8 w 0

/// The type vec2<f32> .. vec4<f32>.
let vec (w: Writer) (size: int) : unit =
    u8 w 1
    u8 w 0
    u8 w size

/// An unnamed vector input or output.
let slot (w: Writer) (index: int) (size: int) : unit =
    u32 w index
    vec w size
    u32 w 0

/// CreateShaderModule up to its declarations. The caller continues with a count of
/// inputs, a slot for each, a count of outputs and a slot for each, then beginBody,
/// the instructions and endShader. Returns the start, which endShader needs.
let beginShader (w: Writer) (id: int64) (stage: int) : int =
    handleCommand w 0x000C id
    let start = w.At
    u32 w 0 // Length, set by endShader
    u32 w 0x52494752 // "RGIR"
    u32 w 1 // Version 1, no flags
    mainName w
    u8 w stage
    start

/// `textures` is 0, or 1 for an unnamed texture at binding 0. Values are numbered
/// below `values`. `instructions` includes the return that endShader adds.
let beginBody (w: Writer) (textures: int) (values: int) (instructions: int) : unit =
    u32 w 0 // Uniforms
    u32 w 0 // Buffers
    u32 w textures
    if textures > 0 then
        u32 w 0
        u32 w 0
    u32 w values
    u32 w 0 // Shared bytes
    u32 w instructions

let endShader (w: Writer) (start: int) : unit =
    u8 w 36 // Return
    let finish = w.At
    w.At <- start
    u32 w (finish - start - 4)
    w.At <- finish
    noLabel w

/// CreateShaderModule from a complete RGIR kernel.
let createShader (w: Writer) (id: int64) (kernel: byte[]) : unit =
    handleCommand w 0x000C id
    u32 w kernel.Length
    for i = 0 to kernel.Length - 1 do u8 w (int kernel.[i])
    noLabel w

/// The arguments of an instruction start with the value it defines, if any.
let constant (w: Writer) (value: int) (bits: int) : unit =
    u8 w 0
    u32 w value
    scalar w
    u8 w 0 // f32
    u32 w bits

/// f32 for size 1, else a vector.
let private floats (w: Writer) (size: int) : unit = if size = 1 then scalar w else vec w size

let private binary (w: Writer) (op: int) (value: int) (size: int) (a: int) (b: int) : unit =
    u8 w 1
    u32 w value
    floats w size
    u8 w op
    u32 w a
    u32 w b

// Componentwise, on two scalars (size 1) or two vectors.
let add (w: Writer) (value: int) (size: int) (a: int) (b: int) : unit = binary w 0 value size a b
let multiply (w: Writer) (value: int) (size: int) (a: int) (b: int) : unit = binary w 2 value size a b
let divide (w: Writer) (value: int) (size: int) (a: int) (b: int) : unit = binary w 3 value size a b

/// One component of a vector.
let extract (w: Writer) (value: int) (vector: int) (index: int) : unit =
    u8 w 3
    u32 w value
    scalar w
    u32 w vector
    u32 w index

/// A vec4 of four scalars.
let compose4 (w: Writer) (value: int) (x: int) (y: int) (z: int) (a: int) : unit =
    u8 w 5
    u32 w value
    vec w 4
    u32 w 4
    u32 w x
    u32 w y
    u32 w z
    u32 w a

let loadInput (w: Writer) (value: int) (size: int) (index: int) : unit =
    u8 w 10
    u32 w value
    vec w size
    u32 w index

let storeOutput (w: Writer) (index: int) (value: int) : unit =
    u8 w 12
    u32 w index
    u32 w value

let storePosition (w: Writer) (value: int) : unit =
    u8 w 13
    u8 w 16
    u32 w value

/// Sample the texture at binding 0.
let sampleTexture (w: Writer) (value: int) (uv: int) : unit =
    u8 w 18
    u32 w value
    vec w 4
    u32 w 0
    u32 w uv

/// As sampleTexture, at an explicit mip level. Unlike that, it may be used in loops.
let sampleTextureLod (w: Writer) (value: int) (uv: int) (lod: int) : unit =
    u8 w 19
    u32 w value
    vec w 4
    u32 w 0
    u32 w uv
    u32 w lod

/// Whether scalar a > b, as a bool.
let isGreater (w: Writer) (value: int) (a: int) (b: int) : unit =
    u8 w 1
    u32 w value
    u8 w 0
    u8 w 3 // bool
    u8 w 15
    u32 w a
    u32 w b

/// Round a scalar (size 1) or vector down.
let roundDown (w: Writer) (value: int) (size: int) (x: int) : unit =
    u8 w 2
    u32 w value
    floats w size
    u8 w 6
    u32 w x

/// A vec2 of two scalars.
let compose2 (w: Writer) (value: int) (x: int) (y: int) : unit =
    u8 w 5
    u32 w value
    vec w 2
    u32 w 2
    u32 w x
    u32 w y

/// A variable. Its value id names the variable itself, for loadLocal and storeLocal.
let allocLocal (w: Writer) (local: int) (size: int) : unit =
    u8 w 7
    u32 w local
    floats w size

let loadLocal (w: Writer) (value: int) (size: int) (local: int) : unit =
    u8 w 8
    u32 w value
    floats w size
    u32 w local

let storeLocal (w: Writer) (local: int) (value: int) : unit =
    u8 w 9
    u32 w local
    u32 w value

/// Repeat the next `instructions` instructions. The whole loop counts as one
/// instruction of the block around it, and so does breakIf.
let beginLoop (w: Writer) (instructions: int) : unit =
    u8 w 33
    u32 w instructions

/// Leave the loop if a bool holds.
let breakIf (w: Writer) (condition: int) : unit =
    u8 w 32
    u32 w condition
    u32 w 1 // Then: one instruction
    u8 w 34 // Break
    u32 w 0 // Else: none

// --- reading kernel declarations -----------------------------------------------

/// Reads zeros once Valid is false.
type private Reader = { Bytes: byte[]; mutable Next: int; mutable Valid: bool }

let private read8 (r: Reader) : int =
    if r.Valid && r.Next < r.Bytes.Length then
        let value = int r.Bytes.[r.Next]
        r.Next <- r.Next + 1
        value
    else
        r.Valid <- false
        0

let private read32 (r: Reader) : int =
    let a = read8 r
    let b = read8 r
    let c = read8 r
    let d = read8 r
    a ||| (b <<< 8) ||| (c <<< 16) ||| (d <<< 24)

let private expect8 (r: Reader) (value: int) : unit = if read8 r <> value then r.Valid <- false
let private expect32 (r: Reader) (value: int) : unit = if read32 r <> value then r.Valid <- false

let private skipString (r: Reader) : unit =
    let length = read32 r
    if length < 0 || length > 4096 || length > r.Bytes.Length - r.Next then r.Valid <- false
    else r.Next <- r.Next + length

/// Location 0, vec4<f32>.
let private expectVec4 (r: Reader) : unit =
    expect32 r 0
    expect8 r 1
    expect8 r 0
    expect8 r 4
    skipString r

/// Does RGIR declare a fragment shader whose only input, if any, and only output are
/// vec4<f32> at location 0, with no bindings? The instructions are not checked.
let isVec4Fragment (kernel: byte[]) : bool =
    let r : Reader = { Bytes = kernel; Next = 0; Valid = true }
    expect32 r 0x52494752 // "RGIR"
    expect32 r 1 // Version 1, no flags
    skipString r
    expect8 r StageFragment
    let inputs = read32 r
    if inputs = 1 then expectVec4 r
    elif inputs <> 0 then r.Valid <- false
    expect32 r 1
    expectVec4 r
    expect32 r 0 // Uniforms
    expect32 r 0 // Buffers
    expect32 r 0 // Textures
    let values = read32 r
    if values < 1 || values > 1048576 then r.Valid <- false
    expect32 r 0 // Shared bytes
    if read32 r < 1 then r.Valid <- false // Instructions
    r.Valid && r.Next < kernel.Length
