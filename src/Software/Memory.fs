module internal Rbt.Gpu.Software.Memory

open System
open System.Buffers.Binary
open System.Numerics
open Rbt.Gpu.Device
open Gpu.Ir

let require valid message = if not valid then invalidOp message
let range length offset size =
    require (offset <= uint64 length && size <= uint64 length - offset) "Out of bounds memory range"

let width = function
    | Scalar _ -> 1
    | Vec(_, n) when n >= 2 && n <= 4 -> n
    | _ -> invalidOp "Expected a scalar or a vector of 2 to 4 components"
let kind = function Scalar t | Vec(t, _) -> t | Ptr _ -> invalidOp "Unexpected pointer"

// Registers carry four raw 32-bit words. Only floating-point operations interpret them as numbers.
let bits = BitConverter.SingleToUInt32Bits
let word = BitConverter.UInt32BitsToSingle
let integer (x: float32) = int (bits x)
let scalar (x: float32) = Vector4(x,0f,0f,0f)
let boolean b = word (if b then 1u else 0u)
let color (c: Color4) = Vector4(c.R,c.G,c.B,c.A)
let read16 (bytes: byte[]) i = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i,2))
let read32 (bytes: byte[]) i = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(i,4))
let write16 (bytes: byte[]) i v = BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i,2),v)
let write32 (bytes: byte[]) i v = BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(i,4),v)

[<Struct>]
type Slice =
    { Bytes: byte[]; Start: int; Size: int }
    member s.Read(off,n) =
        range s.Size (uint64 off) (uint64 (4*n))
        let mutable v = Vector4.Zero
        for i = 0 to n-1 do v[i] <- word (read32 s.Bytes (s.Start+off+i*4))
        v
    member s.Write(off,n,v:Vector4) =
        range s.Size (uint64 off) (uint64 (4*n))
        for i = 0 to n-1 do write32 s.Bytes (s.Start+off+i*4) (bits v[i])

let depthFormat = function
    | Depth16Unorm | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> true
    | _ -> false
let pixelBytes = function
    | R8Unorm -> 1
    | RG8Unorm | Depth16Unorm -> 2
    | RGBA16Float -> 8
    | RGBA32Float -> 16
    | _ -> 4
let srgb = function RGBA8UnormSrgb | BGRA8UnormSrgb -> true | _ -> false
let unorm8 = function R8Unorm | RG8Unorm | RGBA8Unorm | BGRA8Unorm -> true | _ -> false
// Like sampler hardware, normalize integer UNORM8 channels by multiplying by the rounded reciprocal.
// Dividing by 255 can differ in the last bit.
let unorm8Scale = 1f/255f
let private bgra = function BGRA8Unorm | BGRA8UnormSrgb -> true | _ -> false
let private decode x = if x <= 0.04045f then x/12.92f else MathF.Pow((x+0.055f)/1.055f,2.4f)
let private encode x = if x <= 0.0031308f then x*12.92f else 1.055f*MathF.Pow(x,1f/2.4f)-0.055f
let private quantize n x = uint32 (MathF.Round(n * Math.Clamp(x,0f,1f)))
let private channel f i = if bgra f && i < 3 then 2-i else i

type Image =
    { Width: int; Height: int; Format: TextureFormat; Data: byte[] }
    member t.Offset(x,y) =
        require (uint32 x < uint32 t.Width && uint32 y < uint32 t.Height) "Image coordinate out of range"
        (y*t.Width+x)*pixelBytes t.Format
    member t.Read(x,y) =
        let off = t.Offset(x,y)
        let mutable c = Vector4.UnitW
        match t.Format with
        | Depth16Unorm -> c.X <- float32 (read16 t.Data off)/65535f
        | Depth24Plus | Depth24PlusStencil8 -> c.X <- float32 (read32 t.Data off &&& 0xffffffu)/16777215f
        | Depth32Float -> c.X <- word (read32 t.Data off)
        | RGBA32Float -> for i = 0 to 3 do c[i] <- word (read32 t.Data (off+4*i))
        | RGBA16Float -> for i = 0 to 3 do c[i] <- float32 (BitConverter.UInt16BitsToHalf(read16 t.Data (off+2*i)))
        | f ->
            for i = 0 to pixelBytes f-1 do
                let v = float32 t.Data[off+channel f i]*unorm8Scale
                c[i] <- if srgb f && i < 3 then decode v else v
        c
    /// Linear UNORM8 texel as exact integers in 0..255; absent channels read as (0,0,0,255).
    member t.ReadUnorm8(x,y) =
        let off = t.Offset(x,y)
        let d = t.Data
        match t.Format with
        | RGBA8Unorm -> Vector4(float32 d[off],float32 d[off+1],float32 d[off+2],float32 d[off+3])
        | BGRA8Unorm -> Vector4(float32 d[off+2],float32 d[off+1],float32 d[off],float32 d[off+3])
        | RG8Unorm -> Vector4(float32 d[off],float32 d[off+1],0f,255f)
        | R8Unorm -> Vector4(float32 d[off],0f,0f,255f)
        | _ -> invalidOp "Expected a linear UNORM8 image"
    member t.Write(x,y,c:Vector4,mask:ColorWriteMask) =
        let off = t.Offset(x,y)
        match t.Format with
        | Depth16Unorm -> write16 t.Data off (uint16 (quantize 65535f c.X))
        | Depth24Plus | Depth24PlusStencil8 ->
            let stencil = read32 t.Data off &&& 0xff000000u
            write32 t.Data off (stencil ||| quantize 16777215f c.X)
        | Depth32Float -> write32 t.Data off (bits c.X)
        | f ->
            for i = 0 to min 4 (pixelBytes f)-1 do
                if (uint32 mask &&& (1u <<< i)) <> 0u then
                    match f with
                    | RGBA32Float -> write32 t.Data (off+4*i) (bits c[i])
                    | RGBA16Float -> write16 t.Data (off+2*i) (BitConverter.HalfToUInt16Bits(Half.op_Explicit c[i]))
                    | _ ->
                        let v = if srgb f && i < 3 then encode c[i] else c[i]
                        t.Data[off+channel f i] <- byte (quantize 255f v)
    member t.Clear(v:Vector4) =
        for y = 0 to t.Height-1 do
            for x = 0 to t.Width-1 do t.Write(x,y,v,ColorWriteMask.All)

let image (d: TextureDescriptor) =
    require (d.Width > 0u && d.Height > 0u && d.DepthOrArrayLayers >= 1u && d.DepthOrArrayLayers <= 256u && d.MipLevelCount >= 1u &&
             (d.Dimension = D2 || (d.Dimension = D1 && d.Height = 1u && d.DepthOrArrayLayers = 1u))) "Expected a valid 1D or 2D/2D-array texture"
    let pixels = uint64 d.Width * uint64 d.Height
    let stride = pixelBytes d.Format
    require (pixels <= uint64 (Array.MaxLength / stride)) "Texture too large"
    { Width = int d.Width; Height = int d.Height; Format = d.Format; Data = Array.zeroCreate (int pixels * stride) }

let arrayImages (d: TextureDescriptor) =
    require (d.Dimension = D2 && d.Width > 0u && d.Height > 0u && d.DepthOrArrayLayers >= 1u && d.DepthOrArrayLayers <= 256u && d.MipLevelCount >= 1u) "Expected a valid 2D array texture"
    let single = { d with DepthOrArrayLayers = 1u }
    Array.init (int d.DepthOrArrayLayers) (fun _ -> image single)

let cubeFaces (d: TextureDescriptor) =
    require (CubeRules.validTexture d) "Unsupported cube texture"
    require (uint64 d.Width * uint64 d.Height <= uint64 (Array.MaxLength / 24)) "Texture too large"
    let face = { d with Dimension=D2; DepthOrArrayLayers=1u }
    Array.init 6 (fun _ -> image face)

let region (t:Image) (x:uint32) (y:uint32) (w:uint32) (h:uint32) =
    require (uint64 x + uint64 w <= uint64 t.Width && uint64 y + uint64 h <= uint64 t.Height) "Invalid copy extent"

// Validate and freeze the region while recording, but read source bytes only on submission.
let transfer upload (t:Image) x y w h (data:byte[]) offset pitch =
    region t x y w h
    let row = int w * pixelBytes t.Format
    let stride = if pitch = 0u then uint64 row else uint64 pitch
    require (stride >= uint64 row) "Row pitch too small"
    let size = if w = 0u || h = 0u then 0UL else stride * uint64 (h-1u) + uint64 row
    range data.Length offset size
    fun () ->
        if size <> 0UL then
            for r = 0 to int h-1 do
                let a,b = int offset + r*int stride, t.Offset(int x,int y+r)
                if upload then Buffer.BlockCopy(data,a,t.Data,b,row)
                else Buffer.BlockCopy(t.Data,b,data,a,row)

let private wrap mode size n =
    match mode with
    | ClampToEdge -> max 0 (min (size-1) n)
    | Repeat -> let r = n % size in if r < 0 then r+size else r
    | MirrorRepeat ->
        let p = int64 size * 2L
        let r = (int64 n % p + p) % p
        int (min r (p-r-1L))

// Inputs are integers in 0..255 and weight is in 1/256ths, so every step is exact in float32.
// Nonnegative values make truncation after adding one half round to nearest, ties up.
let private lerpUnorm8 (a:Vector4) (b:Vector4) (weight:float32) =
    Vector4.Truncate((a*(256f-weight)+b*weight+Vector4(128f))/256f)

// Fixed-point bilinear filter: 8 fractional coordinate bits, rounding to UNORM8 after each axis.
let private linearUnorm8 (t:Image) (s:SamplerDescriptor) (u:float32) (v:float32) =
    let fu,fv = MathF.Round(u*256f)-128f, MathF.Round(v*256f)-128f
    let x,y = floor (fu/256f), floor (fv/256f)
    let wu,wv = fu-x*256f, fv-y*256f
    let x0,x1 = wrap s.AddressModeU t.Width (int x), wrap s.AddressModeU t.Width (int x+1)
    let y0,y1 = wrap s.AddressModeV t.Height (int y), wrap s.AddressModeV t.Height (int y+1)
    let top = lerpUnorm8 (t.ReadUnorm8(x0,y0)) (t.ReadUnorm8(x1,y0)) wu
    let bottom = lerpUnorm8 (t.ReadUnorm8(x0,y1)) (t.ReadUnorm8(x1,y1)) wu
    lerpUnorm8 top bottom wv * unorm8Scale

let sample (t:Image) (s:SamplerDescriptor) (uv:Vector4) lod =
    let u,v = uv.X * float32 t.Width, uv.Y * float32 t.Height
    match if lod > 0f then s.MinFilter else s.MagFilter with
    | Nearest -> t.Read(wrap s.AddressModeU t.Width (int (floor u)),wrap s.AddressModeV t.Height (int (floor v)))
    | Linear when unorm8 t.Format -> linearUnorm8 t s u v
    | Linear ->
        let fetch x y = t.Read(wrap s.AddressModeU t.Width x,wrap s.AddressModeV t.Height y)
        let x,y = floor (u-0.5f), floor (v-0.5f)
        let row j = Vector4.Lerp(fetch (int x) j,fetch (int x+1) j,u-0.5f-x)
        Vector4.Lerp(row (int y),row (int y+1),v-0.5f-y)

// Nearest texel of faces ordered +X, -X, +Y, -Y, +Z, -Z. Ties for the major axis prefer Z, then Y.
// Clamping after integer conversion keeps zero and nonfinite directions in range.
let sampleCube (faces:Image[]) (d:Vector4) =
    let ax,ay,az = abs d.X,abs d.Y,abs d.Z
    let struct(index,major,s,t) =
        if az >= ax && az >= ay then
            if d.Z < 0f then struct(5,az,-d.X,-d.Y) else struct(4,az,d.X,-d.Y)
        elif ay >= ax then
            if d.Y < 0f then struct(3,ay,d.X,-d.Z) else struct(2,ay,d.X,d.Z)
        elif d.X < 0f then struct(1,ax,d.Z,-d.Y)
        else struct(0,ax,-d.Z,-d.Y)
    let face = faces[index]
    let inline texel v size = wrap ClampToEdge size (int (floor ((v/major+1f)*0.5f*float32 size)))
    face.Read(texel s face.Width,texel t face.Height)

type Resource =
    | Storage of Slice
    | Texture of Image * SamplerDescriptor option
    | ArrayTexture of Image[] * SamplerDescriptor option
    | CubeMap of Image[]
    | Filter of SamplerDescriptor

type Bindings = System.Collections.Generic.Dictionary<struct(int*int),Resource>
