module Rbt.Gpu.BlockCompression

// Also built by the restricted no-heap F# to Win64 compiler: keep to curried int64
// functions (at most four arguments), let and if/elif/else. Right shifts of a block
// are arithmetic, so every extracted field is masked after shifting.

let expand5 (v: int64) : int64 = (v <<< 3) ||| (v >>> 2)

let expand6 (v: int64) : int64 = (v <<< 2) ||| (v >>> 4)

// Channel value for a 2-bit index; thirds = 1L selects the four-color table.
let blendColor (a: int64) (b: int64) (index: int64) (thirds: int64) : int64 =
    if index = 0L then a
    elif index = 1L then b
    elif thirds = 1L then
        if index = 2L then (2L * a + b + 1L) / 3L
        else (a + 2L * b + 1L) / 3L
    elif index = 2L then (a + b + 1L) / 2L
    else 0L

let colorIndex (color: int64) (pixel: int64) : int64 =
    (color >>> int (32L + pixel * 2L)) &&& 3L

// BC2 and BC3 always use the four-color table; BC1 selects it by unsigned endpoint order.
let usesThirds (mode: int64) (color: int64) : int64 =
    let c0 = color &&& 65535L
    let c1 = (color >>> 16) &&& 65535L
    if mode <> 1L then 1L
    elif c0 > c1 then 1L
    else 0L

let decodeColor (color: int64) (index: int64) (thirds: int64) : int64 =
    let r0 = expand5 ((color >>> 11) &&& 31L)
    let g0 = expand6 ((color >>> 5) &&& 63L)
    let b0 = expand5 (color &&& 31L)
    let r1 = expand5 ((color >>> 27) &&& 31L)
    let g1 = expand6 ((color >>> 21) &&& 63L)
    let b1 = expand5 ((color >>> 16) &&& 31L)
    let r = blendColor r0 r1 index thirds
    let g = blendColor g0 g1 index thirds
    let b = blendColor b0 b1 index thirds
    r ||| (g <<< 8) ||| (b <<< 16)

let decodeAlpha1 (index: int64) (thirds: int64) : int64 =
    if thirds = 1L then 255L
    elif index = 3L then 0L
    else 255L

let decodeAlpha2 (alpha: int64) (pixel: int64) : int64 =
    ((alpha >>> int (pixel * 4L)) &&& 15L) * 17L

let decodeAlpha3 (alpha: int64) (pixel: int64) : int64 =
    let a0 = alpha &&& 255L
    let a1 = (alpha >>> 8) &&& 255L
    let index = (alpha >>> int (16L + pixel * 3L)) &&& 7L
    if index = 0L then a0
    elif index = 1L then a1
    elif a0 > a1 then ((8L - index) * a0 + (index - 1L) * a1 + 3L) / 7L
    elif index = 6L then 0L
    elif index = 7L then 255L
    else ((6L - index) * a0 + (index - 1L) * a1 + 2L) / 5L

/// Decode one texel to RGBA8 (red in the low byte). mode: 1=BC1, 2=BC2, 3=BC3, otherwise 0L.
/// pixel is 0..15 in row-major order; alpha is ignored for BC1.
let decode (mode: int64) (color: int64) (alpha: int64) (pixel: int64) : int64 =
    let index = colorIndex color pixel
    let thirds = usesThirds mode color
    let rgb = decodeColor color index thirds
    if mode = 1L then rgb ||| ((decodeAlpha1 index thirds) <<< 24)
    elif mode = 2L then rgb ||| ((decodeAlpha2 alpha pixel) <<< 24)
    elif mode = 3L then rgb ||| ((decodeAlpha3 alpha pixel) <<< 24)
    else 0L
