module internal Gpu.Intel.Compat

open System

// Standalone dual-target (.NET 10 + rbtc) compat helpers for Rbt.Gpu.Intel
// so Rbt.Gpu.Intel keeps zero project references on .NET 10.

let inline readU16LE (b: byte[]) (off: int) : uint16 =
    uint16 b.[off] ||| (uint16 b.[off + 1] <<< 8)

let inline readU32LE (b: byte[]) (off: int) : uint32 =
    uint32 b.[off]
    ||| (uint32 b.[off + 1] <<< 8)
    ||| (uint32 b.[off + 2] <<< 16)
    ||| (uint32 b.[off + 3] <<< 24)

let inline readU64LE (b: byte[]) (off: int) : uint64 =
    uint64 (readU32LE b off) ||| (uint64 (readU32LE b (off + 4)) <<< 32)

let inline writeU16LE (b: byte[]) (off: int) (v: uint16) : unit =
    b.[off] <- byte (v &&& 0xFFus)
    b.[off + 1] <- byte ((v >>> 8) &&& 0xFFus)

let inline writeU32LE (b: byte[]) (off: int) (v: uint32) : unit =
    b.[off] <- byte (v &&& 0xFFu)
    b.[off + 1] <- byte ((v >>> 8) &&& 0xFFu)
    b.[off + 2] <- byte ((v >>> 16) &&& 0xFFu)
    b.[off + 3] <- byte ((v >>> 24) &&& 0xFFu)

let inline writeU64LE (b: byte[]) (off: int) (v: uint64) : unit =
    writeU32LE b off (uint32 v)
    writeU32LE b (off + 4) (uint32 (v >>> 32))

let addU64LE (out: System.Collections.Generic.List<byte>) (v: uint64) : unit =
    for s in 0 .. 7 do
        out.Add(byte ((v >>> (s * 8)) &&& 0xFFUL))

let singleToInt32Bits (x: float32) : int32 =
#if RBT
    let dBits = uint64 (BitConverter.DoubleToInt64Bits(float x))
    let sign = uint32 ((dBits >>> 63) &&& 1UL) <<< 31
    let exp = int ((dBits >>> 52) &&& 0x7FFUL)
    let frac = dBits &&& 0xFFFFFFFFFFFFFUL
    let u =
        if exp = 0x7FF then
            if frac = 0UL then sign ||| 0x7F800000u
            else sign ||| 0x7FC00000u ||| uint32 (frac >>> 29)
        else
            let e32 = exp - 1023 + 127
            if e32 >= 255 then sign ||| 0x7F800000u
            elif e32 <= 0 then
                if e32 < -24 then sign
                else
                    let mant = (1UL <<< 52) ||| frac
                    let shift = 29 + (1 - e32)
                    let q = mant >>> shift
                    let rem = mant &&& ((1UL <<< shift) - 1UL)
                    let half = 1UL <<< (shift - 1)
                    let rounded = if rem > half || (rem = half && (q &&& 1UL) <> 0UL) then q + 1UL else q
                    sign ||| uint32 rounded
            else
                let q = frac >>> 29
                let rem = frac &&& ((1UL <<< 29) - 1UL)
                let half = 1UL <<< 28
                let rounded = if rem > half || (rem = half && (q &&& 1UL) <> 0UL) then q + 1UL else q
                if rounded >= 0x800000UL then
                    if e32 + 1 >= 255 then sign ||| 0x7F800000u
                    else sign ||| (uint32 (e32 + 1) <<< 23)
                else
                    sign ||| (uint32 e32 <<< 23) ||| uint32 rounded
    int32 u
#else
    BitConverter.SingleToInt32Bits x
#endif

let int32BitsToSingle (bits: int32) : float32 =
#if RBT
    let u = uint32 bits
    let sign = uint64 (u >>> 31) <<< 63
    let exp = int ((u >>> 23) &&& 0xFFu)
    let frac = u &&& 0x7FFFFFu
    let dBits =
        if exp = 0 then
            if frac = 0u then sign
            else
                let mutable f = frac
                let mutable e = 1023 - 126
                while (f &&& 0x800000u) = 0u do
                    f <- f <<< 1
                    e <- e - 1
                sign ||| (uint64 e <<< 52) ||| (uint64 (f &&& 0x7FFFFFu) <<< 29)
        elif exp = 0xFF then
            sign ||| (0x7FFUL <<< 52) ||| (uint64 frac <<< 29)
        else
            sign ||| (uint64 (exp - 127 + 1023) <<< 52) ||| (uint64 frac <<< 29)
    float32 (BitConverter.Int64BitsToDouble(int64 dBits))
#else
    BitConverter.Int32BitsToSingle bits
#endif

let halfBitsToSingle (h: uint16) : float32 =
    let u = uint32 h
    let sign = (u &&& 0x8000u) <<< 16
    let exp = int ((u >>> 10) &&& 0x1Fu)
    let frac = u &&& 0x3FFu
    let bits =
        if exp = 0 then
            if frac = 0u then sign
            else
                let mutable f = frac
                let mutable e = 127 - 14
                while (f &&& 0x400u) = 0u do
                    f <- f <<< 1
                    e <- e - 1
                sign ||| (uint32 e <<< 23) ||| ((f &&& 0x3FFu) <<< 13)
        elif exp = 31 then sign ||| 0x7F800000u ||| (frac <<< 13)
        else sign ||| (uint32 (exp - 15 + 127) <<< 23) ||| (frac <<< 13)
    int32BitsToSingle (int32 bits)

let singleToHalfBits (x: float32) : uint16 =
    let u = uint32 (singleToInt32Bits x)
    let sign = uint16 ((u >>> 16) &&& 0x8000u)
    let exp = int ((u >>> 23) &&& 0xFFu)
    let frac = u &&& 0x7FFFFFu
    if exp = 0xFF then
        if frac = 0u then sign ||| 0x7C00us
        else sign ||| 0x7E00us ||| uint16 (frac >>> 13)
    else
        let e16 = exp - 127 + 15
        if e16 >= 31 then sign ||| 0x7C00us
        elif e16 <= 0 then
            if e16 < -10 then sign
            else
                let mant = 0x800000u ||| frac
                let shift = 14 - e16
                let q = mant >>> shift
                let rem = mant &&& ((1u <<< shift) - 1u)
                let half = 1u <<< (shift - 1)
                let rounded = if rem > half || (rem = half && (q &&& 1u) <> 0u) then q + 1u else q
                sign ||| uint16 rounded
        else
            let q = frac >>> 13
            let rem = frac &&& 0x1FFFu
            let rounded = if rem > 0x1000u || (rem = 0x1000u && (q &&& 1u) <> 0u) then q + 1u else q
            if rounded >= 0x400u then
                if e16 + 1 >= 31 then sign ||| 0x7C00us
                else sign ||| uint16 ((e16 + 1) <<< 10)
            else
                sign ||| uint16 (e16 <<< 10) ||| uint16 rounded

let singleIsNaN (x: float32) : bool = let d = float x in d <> d
let singleIsInfinity (x: float32) : bool = (uint32 (singleToInt32Bits x) &&& 0x7FFFFFFFu) = 0x7F800000u
let singleIsPosInf (x: float32) : bool = uint32 (singleToInt32Bits x) = 0x7F800000u
let singleIsNegInf (x: float32) : bool = uint32 (singleToInt32Bits x) = 0xFF800000u
let singlePosInf : float32 = int32BitsToSingle 0x7F800000
let singleNegInf : float32 = int32BitsToSingle (int32 0xFF800000u)
let singleNaN : float32 = int32BitsToSingle 0x7FC00000
let singleMaxVal : float32 = int32BitsToSingle 0x7F7FFFFF

let log2U32 (v: uint32) : int =
    let mutable x = v
    let mutable r = 0
    while x > 1u do x <- x >>> 1; r <- r + 1
    r

let popCount32 (v: uint32) : int =
    let mutable x = v
    let mutable c = 0
    while x <> 0u do x <- x &&& (x - 1u); c <- c + 1
    c

let popCount64 (v: uint64) : int =
    let mutable x = v
    let mutable c = 0
    while x <> 0UL do x <- x &&& (x - 1UL); c <- c + 1
    c

let trailingZeroCount32 (v: uint32) : int =
    if v = 0u then 32
    else
        let mutable x = v
        let mutable c = 0
        while (x &&& 1u) = 0u do x <- x >>> 1; c <- c + 1
        c

let leadingZeroCount32 (v: uint32) : int =
    if v = 0u then 32
    else
        let mutable x = v
        let mutable c = 0
        while (x &&& 0x80000000u) = 0u do x <- x <<< 1; c <- c + 1
        c

let bitIncrement (x: float32) : float32 =
    let bits = singleToInt32Bits x
    if singleIsNaN x then x
    elif bits = 0x7F800000 then x
    elif bits = int32 0x80000000u || bits = 0 then int32BitsToSingle 1
    elif bits > 0 then int32BitsToSingle (bits + 1)
    else int32BitsToSingle (bits - 1)

let bitDecrement (x: float32) : float32 =
    let bits = singleToInt32Bits x
    if singleIsNaN x then x
    elif bits = int32 0xFF800000u then x
    elif bits = 0 || bits = int32 0x80000000u then int32BitsToSingle (int32 0x80000001u)
    elif bits > 0 then int32BitsToSingle (bits - 1)
    else int32BitsToSingle (bits + 1)

#if RBT && ARM64
let mathFLog2 (x: float32) : float32 =
    if x <= 0.0f then -3.4028235e38f
    else
        let bits = singleToInt32Bits x
        let exp = float32 (((bits >>> 23) &&& 0xFF) - 127)
        let mant = int32BitsToSingle ((bits &&& 0x007FFFFF) ||| 0x3F800000)
        let t = (mant - 1.0f) / (mant + 1.0f)
        let t2 = t * t
        let lnM = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * 0.14285715f)))
        exp + lnM * 1.44269504f

let mathFExp2 (x: float32) : float32 =
    if x < -126.0f then 0.0f
    elif x > 127.0f then 3.4028235e38f
    else
        let xi = int (Math.Floor(float x))
        let f = x - float32 xi
        let z = f * 0.69314718f
        let p = 1.0f + z * (1.0f + z * (0.5f + z * (0.16666667f + z * (0.041666668f + z * 0.008333334f))))
        int32BitsToSingle ((xi + 127) <<< 23) * p

let mathFPow (a: float32) (b: float32) : float32 =
    if b = 0.0f then 1.0f elif a <= 0.0f then 0.0f else mathFExp2 (b * mathFLog2 a)

let mathFSin (x: float32) : float32 =
    let k = float32 (Math.Round(float (x * 0.15915494f)))
    let mutable r = x - k * 6.2831855f
    if r > 1.5707964f then r <- 3.1415927f - r
    elif r < -1.5707964f then r <- -3.1415927f - r
    let r2 = r * r
    r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333334f - r2 * 0.0001984127f)))

let mathFCos (x: float32) : float32 = mathFSin (x + 1.5707964f)
#else
let mathFPow (a: float32) (b: float32) : float32 = float32 (Math.Pow(float a, float b))
let mathFLog2 (a: float32) : float32 = float32 (Math.Log2(float a))
let mathFExp2 (a: float32) : float32 = float32 (Math.Pow(2.0, float a))
let mathFSin (a: float32) : float32 = float32 (Math.Sin(float a))
let mathFCos (a: float32) : float32 = float32 (Math.Cos(float a))
#endif
let mathFAbs (a: float32) : float32 = float32 (Math.Abs(float a))
let mathFFloor (a: float32) : float32 = float32 (Math.Floor(float a))
let mathFCeiling (a: float32) : float32 = float32 (Math.Ceiling(float a))
let mathFTruncate (a: float32) : float32 = float32 (Math.Truncate(float a))
let mathFRound (a: float32) : float32 = float32 (Math.Round(float a))
let mathFRoundToEven (a: float32) : float32 = float32 (Math.Round(float a))
let mathFMin (a: float32) (b: float32) : float32 = if a < b then a else b
let mathFMax (a: float32) (b: float32) : float32 = if a > b then a else b
let mathFFma (a: float32) (b: float32) (c: float32) : float32 =
#if RBT
    float32 (float a * float b + float c)
#else
    MathF.FusedMultiplyAdd(a, b, c)
#endif

let utf8Bytes (s: string) : byte[] =
    if isNull s || s.Length = 0 then [||]
    else
        let out = ResizeArray<byte>(s.Length)
        for i = 0 to s.Length - 1 do
            let c = int s.[i]
            if c < 0x80 then out.Add(byte c)
            elif c < 0x800 then
                out.Add(byte (0xC0 ||| (c >>> 6)))
                out.Add(byte (0x80 ||| (c &&& 0x3F)))
            else
                out.Add(byte (0xE0 ||| (c >>> 12)))
                out.Add(byte (0x80 ||| ((c >>> 6) &&& 0x3F)))
                out.Add(byte (0x80 ||| (c &&& 0x3F)))
        out.ToArray()

let utf8StringSlice (bytes: byte[]) (offset: int) (count: int) : string =
    let sb = System.Text.StringBuilder(count)
    let mutable i = offset
    let stop = offset + count
    while i < stop do
        let b0 = int bytes.[i]
        if b0 < 0x80 then sb.Append(char b0) |> ignore; i <- i + 1
        elif (b0 &&& 0xE0) = 0xC0 && i + 1 < stop then
            sb.Append(char (((b0 &&& 0x1F) <<< 6) ||| (int bytes.[i + 1] &&& 0x3F))) |> ignore
            i <- i + 2
        elif (b0 &&& 0xF0) = 0xE0 && i + 2 < stop then
            sb.Append(char (((b0 &&& 0x0F) <<< 12) ||| ((int bytes.[i + 1] &&& 0x3F) <<< 6) ||| (int bytes.[i + 2] &&& 0x3F))) |> ignore
            i <- i + 3
        else sb.Append('\uFFFD') |> ignore; i <- i + 1
    sb.ToString()

let clampInt64 (x: int64) (lo: int64) (hi: int64) : int64 =
    if x < lo then lo elif x > hi then hi else x

let clampFloat (x: float) (lo: float) (hi: float) : float =
    if x < lo then lo elif x > hi then hi else x

#if RBT
// Portable 128-bit signed accumulator for Gen12Emu under rbtc.
[<Struct>]
type WideInt =
    val Lo: uint64
    val Hi: int64
    new(lo: uint64, hi: int64) = { Lo = lo; Hi = hi }
    static member OfInt64(v: int64) = WideInt(uint64 v, if v < 0L then -1L else 0L)
    static member ToInt64(w: WideInt) = int64 w.Lo
    static member Add(a: WideInt, b: WideInt) =
        let lo = a.Lo + b.Lo
        let carry = if lo < a.Lo then 1L else 0L
        WideInt(lo, a.Hi + b.Hi + carry)
    static member Shl(a: WideInt, n: int) =
        if n = 0 then a
        elif n >= 64 then WideInt(0UL, int64 (a.Lo <<< (n - 64)))
        else WideInt(a.Lo <<< n, (a.Hi <<< n) ||| int64 (a.Lo >>> (64 - n)))
    static member Shr(a: WideInt, n: int) =
        if n = 0 then a
        elif n >= 64 then WideInt(uint64 (a.Hi >>> (n - 64)), if a.Hi < 0L then -1L else 0L)
        else WideInt((a.Lo >>> n) ||| (uint64 a.Hi <<< (64 - n)), a.Hi >>> n)
    static member Mul64(a: int64, b: int64) : WideInt =
        let neg = (a < 0L) <> (b < 0L)
        let ua = if a < 0L then uint64 (-a) else uint64 a
        let ub = if b < 0L then uint64 (-b) else uint64 b
        let a0, a1 = ua &&& 0xFFFFFFFFUL, ua >>> 32
        let b0, b1 = ub &&& 0xFFFFFFFFUL, ub >>> 32
        let p00 = a0 * b0
        let p01 = a0 * b1
        let p10 = a1 * b0
        let p11 = a1 * b1
        let mid = (p00 >>> 32) + (p01 &&& 0xFFFFFFFFUL) + (p10 &&& 0xFFFFFFFFUL)
        let lo = (p00 &&& 0xFFFFFFFFUL) ||| (mid <<< 32)
        let hi = p11 + (p01 >>> 32) + (p10 >>> 32) + (mid >>> 32)
        if not neg then WideInt(lo, int64 hi)
        else
            let nlo = (~~~lo) + 1UL
            let nhi = (~~~hi) + (if nlo = 0UL then 1UL else 0UL)
            WideInt(nlo, int64 nhi)
#endif
