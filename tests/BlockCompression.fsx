// dotnet fsi tests/BlockCompression.fsx
#load "../src/Core/BlockCompression.fs"

open Rbt.Gpu

// Expected texels are literal RGBA8 values with red in the low byte (0xAABBGGRR).
let check (name: string) (mode: int64) (color: int64) (alpha: int64) (expected: int64[]) =
    if expected.Length <> 16 then failwithf "%s: expected table has %d texels" name expected.Length
    for pixel in 0 .. 15 do
        let actual = BlockCompression.decode mode color alpha (int64 pixel)
        if actual <> expected[pixel] then
            failwithf "%s pixel %d: expected 0x%08X, got 0x%08X" name pixel expected[pixel] actual

let rows (row: int64[]) = Array.init 16 (fun pixel -> row[pixel % 4])

// Color blocks are indices:c1:c0. Index byte 0xE4 selects 0, 1, 2, 3 across a row.
let redBlue = 0xE4E4E4E4001FF800L // c0 > c1
let blueRed = 0xE4E4E4E4F800001FL // c0 < c1

// BC1: c0 > c1 is four-color and opaque; the alpha argument is ignored.
let bc1Four = rows [| 0xFF0000FFL; 0xFFFF0000L; 0xFF5500AAL; 0xFFAA0055L |]
check "BC1 four-color" 1L redBlue 0L bc1Four
check "BC1 ignores alpha block" 1L redBlue -1L bc1Four

// BC1: c0 <= c1 has a midpoint at index 2 and transparent black at index 3.
check "BC1 three-color" 1L blueRed 0L
    (rows [| 0xFFFF0000L; 0xFF0000FFL; 0xFF800080L; 0x00000000L |])
check "BC1 equal endpoints" 1L 0xE4E4E4E4FFFFFFFFL 0L
    (rows [| 0xFFFFFFFFL; 0xFFFFFFFFL; 0xFFFFFFFFL; 0x00000000L |])

// c0 = 0x8421 (r16 g33 b1): 5/6-bit replication and rounding in all three channels.
check "BC1 expansion and rounding" 1L 0xE4E4E4E400008421L 0L
    (rows [| 0xFF088684L; 0xFF000000L; 0xFF055958L; 0xFF032D2CL |])

// Only pixels 0 (index 1) and 15 (index 3, the sign bits) differ from c0.
check "BC1 first and last pixel" 1L 0xC0000001001FF800L 0L
    [| 0xFFFF0000L; 0xFF0000FFL; 0xFF0000FFL; 0xFF0000FFL
       0xFF0000FFL; 0xFF0000FFL; 0xFF0000FFL; 0xFF0000FFL
       0xFF0000FFL; 0xFF0000FFL; 0xFF0000FFL; 0xFF0000FFL
       0xFF0000FFL; 0xFF0000FFL; 0xFF0000FFL; 0xFFAA0055L |]

// BC2: four-color despite c0 < c1; nibble alpha, low nibble first, scaled by 17.
check "BC2 forced four-color, packed alpha" 2L blueRed 0xFEDCBA9876543210L
    [| 0x00FF0000L; 0x110000FFL; 0x22AA0055L; 0x335500AAL
       0x44FF0000L; 0x550000FFL; 0x66AA0055L; 0x775500AAL
       0x88FF0000L; 0x990000FFL; 0xAAAA0055L; 0xBB5500AAL
       0xCCFF0000L; 0xDD0000FFL; 0xEEAA0055L; 0xFF5500AAL |]

// BC3: also four-color despite c0 < c1, so RGB repeats this row under each alpha.
let bc3 (name: string) (alphaBlock: int64) (alphas: int64[]) =
    let rgb = [| 0xFF0000L; 0x0000FFL; 0xAA0055L; 0x5500AAL |]
    check name 3L blueRed alphaBlock (alphas |> Array.mapi (fun pixel a -> rgb[pixel % 4] ||| (a <<< 24)))

// Alpha blocks are indices:a1:a0. Indices 0xFAC688FAC688 select 0..7 twice, so
// pixels 2, 5, 10 and 13 straddle bytes and pixel 15 uses bits 61..63.
bc3 "BC3 eight-alpha table" 0xFAC688FAC68800FFL
    [| 255L; 0L; 219L; 182L; 146L; 109L; 73L; 36L
       255L; 0L; 219L; 182L; 146L; 109L; 73L; 36L |]
bc3 "BC3 six-alpha table" 0xFAC688FAC688FF00L
    [| 0L; 255L; 51L; 102L; 153L; 204L; 0L; 255L
       0L; 255L; 51L; 102L; 153L; 204L; 0L; 255L |]
bc3 "BC3 equal alpha endpoints" 0xFAC688FAC6888080L
    [| 128L; 128L; 128L; 128L; 128L; 128L; 0L; 255L
       128L; 128L; 128L; 128L; 128L; 128L; 0L; 255L |]

// One nonzero index at a time: every other pixel must stay at a0 = 255.
let single (pixel: int) (value: int64) = Array.init 16 (fun p -> if p = pixel then value else 255L)
bc3 "BC3 pixel 15 index 7" 0xE0000000000000FFL (single 15 36L)
bc3 "BC3 pixel 15 index 4 (bit 63 only)" 0x80000000000000FFL (single 15 146L)
bc3 "BC3 pixel 2 crosses bytes 2-3" 0x0000000001C000FFL (single 2 36L)
bc3 "BC3 pixel 5 crosses bytes 3-4" 0x00000003800000FFL (single 5 36L)

check "Unknown mode" 0L redBlue -1L (Array.zeroCreate 16)

printfn "BlockCompression: all checks passed"
