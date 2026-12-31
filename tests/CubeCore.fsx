// Direct FSI fixture: dotnet fsi tests/CubeCore.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "../src/Core/IrBinary.fs"
#load "../src/Core/Device.fs"
#load "Rbt.Gpu.Tests/IrBinaryTests.fs"

open System
open Rbt.Gpu.Device

let irTests: (string * (unit -> Result<unit, string>)) list = Gpu.IrBinaryTests.tests

for name, run in irTests do
    match run () with
    | Ok() -> printfn "PASS %s" name
    | Error message -> failwithf "FAIL %s: %s" name message

let check name expected actual =
    if actual <> expected then
        failwithf "FAIL %s: expected %b, got %b" name expected actual
    printfn "PASS %s" name

let accept name actual = check name true actual
let reject name actual = check name false actual

// --- textures ---------------------------------------------------------------

let cube: TextureDescriptor =
    { Width = 8u
      Height = 8u
      DepthOrArrayLayers = 6u
      MipLevelCount = 1u
      Dimension = TextureDimension.Cube
      Format = TextureFormat.RGBA8Unorm
      Usage = TextureUsage.TextureBinding ||| TextureUsage.CopyDst
      Label = "cube" }

let bgra: TextureDescriptor = { cube with Format = TextureFormat.BGRA8Unorm }
let flat: TextureDescriptor = { cube with Dimension = TextureDimension.D2 }

let validTexture = Rbt.Gpu.Device.CubeRules.validTexture

accept "texture rgba" (validTexture cube)
accept "texture bgra" (validTexture bgra)
accept "texture 1x1" (validTexture { cube with Width = 1u; Height = 1u })

let badTextures: (string * TextureDescriptor) list =
    [ "D2", flat
      "D3", { cube with Dimension = TextureDimension.D3 }
      "zero size", { cube with Width = 0u; Height = 0u }
      "not square", { cube with Height = 4u }
      "5 layers", { cube with DepthOrArrayLayers = 5u }
      "12 layers", { cube with DepthOrArrayLayers = 12u }
      "0 mips", { cube with MipLevelCount = 0u }
      "2 mips", { cube with MipLevelCount = 2u }
      "srgb", { cube with Format = TextureFormat.RGBA8UnormSrgb }
      "float format", { cube with Format = TextureFormat.RGBA16Float }
      "no usage", { cube with Usage = TextureUsage.None }
      "binding only", { cube with Usage = TextureUsage.TextureBinding }
      "copy only", { cube with Usage = TextureUsage.CopyDst }
      "extra usage", { cube with Usage = cube.Usage ||| TextureUsage.RenderAttachment } ]

for name, d in badTextures do
    reject ("texture " + name) (validTexture d)

// --- views ------------------------------------------------------------------

// Device's CullMode.None shadows the option case, hence Option.None below.
let fullView: TextureViewDescriptor =
    { Format = Option.None
      BaseMipLevel = 0u
      MipLevelCount = 1u
      BaseArrayLayer = 0u
      ArrayLayerCount = 6u }

let validView = Rbt.Gpu.Device.CubeRules.validView

accept "view inherited format" (validView cube fullView)
accept "view same format" (validView bgra { fullView with Format = Some TextureFormat.BGRA8Unorm })
reject "view of non-cube" (validView flat fullView)

let badViews: (string * TextureViewDescriptor) list =
    [ "other format", { fullView with Format = Some TextureFormat.BGRA8Unorm }
      "base mip", { fullView with BaseMipLevel = 1u }
      "0 mips", { fullView with MipLevelCount = 0u }
      "2 mips", { fullView with MipLevelCount = 2u }
      "base layer", { fullView with BaseArrayLayer = 1u }
      "1 layer", { fullView with ArrayLayerCount = 1u }
      "7 layers", { fullView with ArrayLayerCount = 7u } ]

for name, view in badViews do
    reject ("view " + name) (validView cube view)

// --- samplers ---------------------------------------------------------------

let nearest: SamplerDescriptor =
    { AddressModeU = AddressMode.ClampToEdge
      AddressModeV = AddressMode.ClampToEdge
      AddressModeW = AddressMode.ClampToEdge
      MagFilter = FilterMode.Nearest
      MinFilter = FilterMode.Nearest
      MipmapFilter = FilterMode.Nearest
      MaxAnisotropy = 1.0f
      Compare = Option.None }

let validSampler = Rbt.Gpu.Device.CubeRules.validSampler

accept "sampler anisotropy 1" (validSampler nearest)
accept "sampler anisotropy 0" (validSampler { nearest with MaxAnisotropy = 0.0f })

let badSamplers: (string * SamplerDescriptor) list =
    [ "mag linear", { nearest with MagFilter = FilterMode.Linear }
      "min linear", { nearest with MinFilter = FilterMode.Linear }
      "mip linear", { nearest with MipmapFilter = FilterMode.Linear }
      "repeat U", { nearest with AddressModeU = AddressMode.Repeat }
      "repeat V", { nearest with AddressModeV = AddressMode.Repeat }
      "mirror W", { nearest with AddressModeW = AddressMode.MirrorRepeat }
      "compare", { nearest with Compare = Some CompareFunction.Always }
      "anisotropy 2", { nearest with MaxAnisotropy = 2.0f }
      "anisotropy negative", { nearest with MaxAnisotropy = -1.0f }
      "anisotropy NaN", { nearest with MaxAnisotropy = Single.NaN } ]

for name, s in badSamplers do
    reject ("sampler " + name) (validSampler s)

// --- writes -----------------------------------------------------------------
// Arguments: d layer dataLength offset pitch x y width height

let validWrite = Rbt.Gpu.Device.CubeRules.validWrite
let maxU32 = UInt32.MaxValue
let maxU64 = UInt64.MaxValue

// 3x4 texels at (1, 2): 7 + 17 * 3 + 12 = 70 bytes, no trailing row padding.
accept "write partial exact final byte" (validWrite cube 5u 70UL 7UL 17u 1u 2u 3u 4u)
reject "write truncated by one byte" (validWrite cube 5u 69UL 7UL 17u 1u 2u 3u 4u)
accept "write full face tight" (validWrite bgra 0u 256UL 0UL 32u 0u 0u 8u 8u)
accept "write far corner texel" (validWrite cube 5u 4UL 0UL 4u 7u 7u 1u 1u)

reject "write face 6" (validWrite cube 6u 70UL 7UL 17u 1u 2u 3u 4u)
reject "write face max" (validWrite cube maxU32 70UL 7UL 17u 1u 2u 3u 4u)
reject "write short pitch" (validWrite cube 5u 70UL 7UL 11u 1u 2u 3u 4u)
reject "write short pitch, single row" (validWrite cube 5u 70UL 7UL 11u 1u 2u 3u 1u)
reject "write zero pitch" (validWrite cube 5u 70UL 7UL 0u 1u 2u 3u 4u)
reject "write zero width" (validWrite cube 5u 70UL 7UL 17u 1u 2u 0u 4u)
reject "write zero height" (validWrite cube 5u 70UL 7UL 17u 1u 2u 3u 0u)
reject "write empty data" (validWrite cube 5u 0UL 0UL 4u 0u 0u 1u 1u)
reject "write offset at end" (validWrite cube 5u 70UL 70UL 4u 0u 0u 1u 1u)
reject "write offset past end" (validWrite cube 5u 70UL 71UL 4u 0u 0u 1u 1u)

reject "write x past edge" (validWrite cube 5u 4096UL 0UL 32u 6u 0u 3u 1u)
reject "write y past edge" (validWrite cube 5u 4096UL 0UL 32u 0u 6u 1u 3u)
reject "write x+width overflow, large x" (validWrite cube 5u maxU64 0UL maxU32 maxU32 0u 2u 1u)
reject "write y+height overflow, large y" (validWrite cube 5u maxU64 0UL maxU32 0u maxU32 1u 2u)
reject "write x+width overflow, large width" (validWrite cube 5u maxU64 0UL maxU32 1u 0u maxU32 1u)
reject "write y+height overflow, large height" (validWrite cube 5u maxU64 0UL maxU32 0u 1u 1u maxU32)

// The partial write above spans 63 bytes from its offset.
accept "write ending at uint64 max" (validWrite cube 5u maxU64 (maxU64 - 63UL) 17u 1u 2u 3u 4u)
reject "write offset+span overflow" (validWrite cube 5u maxU64 (maxU64 - 62UL) 17u 1u 2u 3u 4u)
reject "write offset at uint64 max" (validWrite cube 5u maxU64 maxU64 17u 1u 2u 3u 4u)

// These products wrap in 32-bit arithmetic: 4 * 0x40000001 = 4 and 0x80000000 * 2 = 0.
let huge: TextureDescriptor = { cube with Width = 0x40000001u; Height = 0x40000001u }
reject "write rowBytes 32-bit overflow" (validWrite huge 0u maxU64 0UL 4u 0u 0u 0x40000001u 1u)
reject "write row span 32-bit overflow" (validWrite cube 0u 4096UL 0UL 0x80000000u 0u 0u 1u 3u)

reject "write D2 texture" (validWrite flat 0u 4096UL 0UL 32u 0u 0u 8u 8u)
reject "write srgb cube" (validWrite { cube with Format = TextureFormat.RGBA8UnormSrgb } 0u 4096UL 0UL 32u 0u 0u 8u 8u)

printfn "CubeCore: all passed"
