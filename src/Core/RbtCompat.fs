module Gpu.RbtCompat

open System

// Dual-target (.NET 10 + rbtc) pure-F# compatibility primitives.
// Zero reflection, zero System.IO streams, zero Span/BinaryPrimitives dependencies.

let inline readU16LE (b: byte[]) (off: int) : uint16 =
    uint16 b.[off] ||| (uint16 b.[off + 1] <<< 8)

let inline readI16LE (b: byte[]) (off: int) : int16 =
    int16 (readU16LE b off)

let inline readI32LE (b: byte[]) (off: int) : int32 =
    int32 b.[off]
    ||| (int32 b.[off + 1] <<< 8)
    ||| (int32 b.[off + 2] <<< 16)
    ||| (int32 b.[off + 3] <<< 24)

let inline readU32LE (b: byte[]) (off: int) : uint32 =
    uint32 (readI32LE b off)

let inline readI64LE (b: byte[]) (off: int) : int64 =
    (int64 (readU32LE b off)) ||| (int64 (readI32LE b (off + 4)) <<< 32)

let inline readU64LE (b: byte[]) (off: int) : uint64 =
    uint64 (readI64LE b off)

let inline writeU16LE (b: byte[]) (off: int) (v: uint16) : unit =
    b.[off] <- byte (v &&& 0xFFus)
    b.[off + 1] <- byte ((v >>> 8) &&& 0xFFus)

let inline writeI16LE (b: byte[]) (off: int) (v: int16) : unit =
    writeU16LE b off (uint16 v)

let inline writeI32LE (b: byte[]) (off: int) (v: int32) : unit =
    b.[off] <- byte (v &&& 0xFF)
    b.[off + 1] <- byte ((v >>> 8) &&& 0xFF)
    b.[off + 2] <- byte ((v >>> 16) &&& 0xFF)
    b.[off + 3] <- byte ((v >>> 24) &&& 0xFF)

let inline writeU32LE (b: byte[]) (off: int) (v: uint32) : unit =
    writeI32LE b off (int32 v)

let inline writeI64LE (b: byte[]) (off: int) (v: int64) : unit =
    writeI32LE b off (int32 v)
    writeI32LE b (off + 4) (int32 (v >>> 32))

let inline writeU64LE (b: byte[]) (off: int) (v: uint64) : unit =
    writeI64LE b off (int64 v)

// Exact IEEE-754 binary64 <-> binary32 bit conversions using DoubleToInt64Bits / Int64BitsToDouble.
// On .NET 10, BitConverter.SingleToInt32Bits / Int32BitsToSingle are direct hardware instructions.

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
            if e32 >= 255 then
                sign ||| 0x7F800000u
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

let singleToUInt32Bits (x: float32) : uint32 =
    uint32 (singleToInt32Bits x)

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

let uint32BitsToSingle (bits: uint32) : float32 =
    int32BitsToSingle (int32 bits)

/// Exact IEEE-754 binary16 (FP16) bits -> binary32 float32.
let f16BitsToF32 (h: uint16) : float32 =
    let sign = uint32 (h >>> 15) <<< 31
    let exp = int ((h >>> 10) &&& 0x1Fus)
    let frac = uint32 (h &&& 0x3FFus)
    let u =
        if exp = 0 then
            if frac = 0u then sign
            else
                let mutable f = frac
                let mutable e = 127 - 14
                while (f &&& 0x400u) = 0u do
                    f <- f <<< 1
                    e <- e - 1
                sign ||| (uint32 e <<< 23) ||| ((f &&& 0x3FFu) <<< 13)
        elif exp = 31 then
            if frac = 0u then sign ||| 0x7F800000u
            else sign ||| 0x7FC00000u ||| (frac <<< 13)
        else
            sign ||| (uint32 (exp - 15 + 127) <<< 23) ||| (frac <<< 13)
    uint32BitsToSingle u

/// Exact binary32 float32 -> IEEE-754 binary16 (FP16) bits (round-to-nearest-even).
let f32ToF16Bits (x: float32) : uint16 =
    let u = singleToUInt32Bits x
    let sign = uint16 ((u >>> 16) &&& 0x8000u)
    let exp = int ((u >>> 23) &&& 0xFFu)
    let frac = u &&& 0x7FFFFFu
    if exp = 0xFF then
        if frac = 0u then sign ||| 0x7C00us
        else sign ||| 0x7E00us ||| uint16 (frac >>> 13)
    else
        let e16 = exp - 127 + 15
        if e16 >= 31 then
            sign ||| 0x7C00us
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
                else sign ||| (uint16 (e16 + 1) <<< 10)
            else
                sign ||| (uint16 e16 <<< 10) ||| uint16 rounded

/// Exact bfloat16 (BF16) bits -> binary32 float32.
let bf16BitsToF32 (b: uint16) : float32 =
    uint32BitsToSingle (uint32 b <<< 16)

/// Exact binary32 float32 -> bfloat16 (BF16) bits (round-to-nearest-even).
let f32ToBf16Bits (x: float32) : uint16 =
    let u = singleToUInt32Bits x
    if ((u >>> 23) &&& 0xFFu) = 0xFFu && (u &&& 0x7FFFFFu) <> 0u then
        uint16 ((u >>> 16) ||| 0x40u) // preserve NaN
    else
        let lsb = (u >>> 16) &&& 1u
        let rounding = 0x7FFFu + lsb
        uint16 ((u + rounding) >>> 16)

let readF32LE (b: byte[]) (off: int) : float32 =
    int32BitsToSingle (readI32LE b off)

let writeF32LE (b: byte[]) (off: int) (v: float32) : unit =
    writeI32LE b off (singleToInt32Bits v)

let getBytesI32 (v: int32) : byte[] =
    let b = Array.zeroCreate<byte> 4
    writeI32LE b 0 v
    b

let getBytesU32 (v: uint32) : byte[] =
    let b = Array.zeroCreate<byte> 4
    writeU32LE b 0 v
    b

let getBytesF32 (v: float32) : byte[] =
    let b = Array.zeroCreate<byte> 4
    writeF32LE b 0 v
    b

let getBytesU64 (v: uint64) : byte[] =
    let b = Array.zeroCreate<byte> 8
    writeU64LE b 0 v
    b

/// Growable little-endian byte writer replacing MemoryStream + BinaryWriter.
type ByteWriter() =
    let buf = ResizeArray<byte>()
    member _.Position : int = buf.Count
    member _.Write(v: byte) : unit = buf.Add v
    member _.Write(bs: byte[]) : unit =
        for i = 0 to bs.Length - 1 do buf.Add bs.[i]
    member _.Write(v: uint16) : unit =
        buf.Add(byte (v &&& 0xFFus))
        buf.Add(byte ((v >>> 8) &&& 0xFFus))
    member _.Write(v: int32) : unit =
        buf.Add(byte (v &&& 0xFF))
        buf.Add(byte ((v >>> 8) &&& 0xFF))
        buf.Add(byte ((v >>> 16) &&& 0xFF))
        buf.Add(byte ((v >>> 24) &&& 0xFF))
    member _.Write(v: uint32) : unit =
        buf.Add(byte (v &&& 0xFFu))
        buf.Add(byte ((v >>> 8) &&& 0xFFu))
        buf.Add(byte ((v >>> 16) &&& 0xFFu))
        buf.Add(byte ((v >>> 24) &&& 0xFFu))
    member _.Write(v: float32) : unit =
        let bits = singleToInt32Bits v
        buf.Add(byte (bits &&& 0xFF))
        buf.Add(byte ((bits >>> 8) &&& 0xFF))
        buf.Add(byte ((bits >>> 16) &&& 0xFF))
        buf.Add(byte ((bits >>> 24) &&& 0xFF))
    member _.ToArray() : byte[] = buf.ToArray()

let inline isAsciiDigit (c: char) : bool = c >= '0' && c <= '9'
let inline isAsciiLetterUpper (c: char) : bool = c >= 'A' && c <= 'Z'
let inline isAsciiLetterLower (c: char) : bool = c >= 'a' && c <= 'z'
let inline isAsciiLetter (c: char) : bool = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
let inline isAsciiHexDigit (c: char) : bool =
    (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')

let compareOrdinalSlice (a: string) (ai: int) (b: string) (bi: int) (len: int) : int =
    let mutable i = 0
    let mutable diff = 0
    while i < len && diff = 0 do
        let ca = if ai + i < a.Length then int a.[ai + i] else -1
        let cb = if bi + i < b.Length then int b.[bi + i] else -1
        diff <- ca - cb
        i <- i + 1
    diff

#if RBT
let private parseFloatRbt (s: string) : bool * float =
    if isNull s then false, 0.0
    else
        let n = s.Length
        let mutable i = 0
        while i < n && (s.[i] = ' ' || s.[i] = '\t' || s.[i] = '\r' || s.[i] = '\n') do i <- i + 1
        let mutable e = n
        while e > i && (s.[e - 1] = ' ' || s.[e - 1] = '\t' || s.[e - 1] = '\r' || s.[e - 1] = '\n') do e <- e - 1
        if i >= e then false, 0.0
        else
            let mutable neg = false
            if s.[i] = '-' then neg <- true; i <- i + 1
            elif s.[i] = '+' then i <- i + 1
            let mutable acc = 0.0
            let mutable digits = 0
            while i < e && s.[i] >= '0' && s.[i] <= '9' do
                acc <- acc * 10.0 + float (int s.[i] - int '0')
                digits <- digits + 1
                i <- i + 1
            if i < e && s.[i] = '.' then
                i <- i + 1
                let mutable scale = 0.1
                while i < e && s.[i] >= '0' && s.[i] <= '9' do
                    acc <- acc + float (int s.[i] - int '0') * scale
                    scale <- scale * 0.1
                    digits <- digits + 1
                    i <- i + 1
            if digits = 0 then false, 0.0
            else
                let mutable ok = true
                if i < e && (s.[i] = 'e' || s.[i] = 'E') then
                    i <- i + 1
                    let mutable expNeg = false
                    if i < e && s.[i] = '-' then expNeg <- true; i <- i + 1
                    elif i < e && s.[i] = '+' then i <- i + 1
                    let mutable expVal = 0
                    let mutable expDigits = 0
                    while i < e && s.[i] >= '0' && s.[i] <= '9' do
                        if expVal < 10000 then expVal <- expVal * 10 + (int s.[i] - int '0')
                        expDigits <- expDigits + 1
                        i <- i + 1
                    if expDigits = 0 then ok <- false
                    else
                        let mutable p = if expNeg then -expVal else expVal
                        while p > 0 do acc <- acc * 10.0; p <- p - 1
                        while p < 0 do acc <- acc * 0.1; p <- p + 1
                if not ok || i <> e then false, 0.0
                else true, (if neg then -acc else acc)
#endif

let parseSingleInvariant (s: string) : float32 =
#if RBT
    match parseFloatRbt s with
    | true, v -> float32 v
    | false, _ -> invalidArg "s" "invalid float"
#else
    Single.Parse(s, System.Globalization.CultureInfo.InvariantCulture)
#endif

let tryParseSingleInvariant (s: string) : bool * float32 =
#if RBT
    match parseFloatRbt s with
    | true, v -> true, float32 v
    | false, _ -> false, 0.0f
#else
    Single.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture)
#endif

let singleIsNaN (x: float32) : bool =
    let d = float x
    d <> d

let singleIsInfinity (x: float32) : bool =
    let bits = uint32 (singleToInt32Bits x)
    (bits &&& 0x7FFFFFFFu) = 0x7F800000u

let singleIsFinite (x: float32) : bool =
    let bits = uint32 (singleToInt32Bits x)
    (bits &&& 0x7F800000u) <> 0x7F800000u

let singleMinNumber (a: float32) (b: float32) : float32 =
    if singleIsNaN a then b
    elif singleIsNaN b then a
    elif a < b then a
    elif b < a then b
    elif a = 0f && b = 0f then if (singleToUInt32Bits a &&& 0x80000000u) <> 0u then a else b
    else a

let singleMaxNumber (a: float32) (b: float32) : float32 =
    if singleIsNaN a then b
    elif singleIsNaN b then a
    elif a > b then a
    elif b > a then b
    elif a = 0f && b = 0f then if (singleToUInt32Bits a &&& 0x80000000u) = 0u then a else b
    else a

let doubleIsFinite (x: float) : bool =
    let bits = uint64 (BitConverter.DoubleToInt64Bits x)
    (bits &&& 0x7FF0000000000000UL) <> 0x7FF0000000000000UL

let uint64BitsToDouble (bits: uint64) : float =
    BitConverter.Int64BitsToDouble (int64 bits)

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
        elif exp = 31 then
            sign ||| 0x7F800000u ||| (frac <<< 13)
        else
            sign ||| (uint32 (exp - 15 + 127) <<< 23) ||| (frac <<< 13)
    uint32BitsToSingle bits

let singleToHalfBits (x: float32) : uint16 =
    let u = singleToUInt32Bits x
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

let log2U32 (v: uint32) : int =
    let mutable x = v
    let mutable r = 0
    while x > 1u do
        x <- x >>> 1
        r <- r + 1
    r

let popCount64 (v: uint64) : int =
    let mutable x = v
    let mutable c = 0
    while x <> 0UL do
        x <- x &&& (x - 1UL)
        c <- c + 1
    c

let parseHexUInt32 (s: string) : uint32 =
    let mutable acc = 0u
    for i = 0 to s.Length - 1 do
        let c = s.[i]
        let d =
            if c >= '0' && c <= '9' then uint32 (int c - int '0')
            elif c >= 'a' && c <= 'f' then uint32 (int c - int 'a' + 10)
            elif c >= 'A' && c <= 'F' then uint32 (int c - int 'A' + 10)
            else invalidArg "s" "invalid hex digit"
        acc <- (acc <<< 4) ||| d
    acc

let parseHexUInt64 (s: string) : uint64 =
    let mutable acc = 0UL
    for i = 0 to s.Length - 1 do
        let c = s.[i]
        let d =
            if c >= '0' && c <= '9' then uint64 (int c - int '0')
            elif c >= 'a' && c <= 'f' then uint64 (int c - int 'a' + 10)
            elif c >= 'A' && c <= 'F' then uint64 (int c - int 'A' + 10)
            else invalidArg "s" "invalid hex digit"
        acc <- (acc <<< 4) ||| d
    acc

let parseUInt32Invariant (s: string) : uint32 =
#if RBT
    let mutable i = 0
    while i < s.Length && (s.[i] = ' ' || s.[i] = '\t') do i <- i + 1
    if i < s.Length && s.[i] = '+' then i <- i + 1
    if i >= s.Length then invalidArg "s" "empty uint32"
    let mutable acc = 0UL
    while i < s.Length && s.[i] >= '0' && s.[i] <= '9' do
        acc <- acc * 10UL + uint64 (int s.[i] - int '0')
        if acc > 0xFFFFFFFFUL then invalidArg "s" "uint32 overflow"
        i <- i + 1
    while i < s.Length && (s.[i] = ' ' || s.[i] = '\t') do i <- i + 1
    if i <> s.Length then invalidArg "s" "invalid uint32"
    uint32 acc
#else
    UInt32.Parse(s, System.Globalization.CultureInfo.InvariantCulture)
#endif

let parseInt64Invariant (s: string) : int64 =
#if RBT
    let mutable i = 0
    while i < s.Length && (s.[i] = ' ' || s.[i] = '\t') do i <- i + 1
    let mutable neg = false
    if i < s.Length && s.[i] = '-' then neg <- true; i <- i + 1
    elif i < s.Length && s.[i] = '+' then i <- i + 1
    if i >= s.Length then invalidArg "s" "empty int64"
    let mutable acc = 0UL
    while i < s.Length && s.[i] >= '0' && s.[i] <= '9' do
        acc <- acc * 10UL + uint64 (int s.[i] - int '0')
        i <- i + 1
    while i < s.Length && (s.[i] = ' ' || s.[i] = '\t') do i <- i + 1
    if i <> s.Length then invalidArg "s" "invalid int64"
    if neg then 0L - int64 acc else int64 acc
#else
    Int64.Parse(s, System.Globalization.CultureInfo.InvariantCulture)
#endif

let tryParseInt32Invariant (s: string) : bool * int32 =
#if RBT
    if isNull s then false, 0
    else
        let mutable i = 0
        while i < s.Length && (s.[i] = ' ' || s.[i] = '\t') do i <- i + 1
        let mutable neg = false
        if i < s.Length && s.[i] = '-' then neg <- true; i <- i + 1
        elif i < s.Length && s.[i] = '+' then i <- i + 1
        if i >= s.Length || not (s.[i] >= '0' && s.[i] <= '9') then false, 0
        else
            let mutable acc = 0L
            let mutable ok = true
            while ok && i < s.Length && s.[i] >= '0' && s.[i] <= '9' do
                acc <- acc * 10L + int64 (int s.[i] - int '0')
                if acc > 2147483648L then ok <- false
                i <- i + 1
            while i < s.Length && (s.[i] = ' ' || s.[i] = '\t') do i <- i + 1
            if not ok || i <> s.Length then false, 0
            else
                let v = if neg then -acc else acc
                if v < int64 Int32.MinValue || v > int64 Int32.MaxValue then false, 0
                else true, int32 v
#else
    Int32.TryParse(s, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture)
#endif

let listIndexed (xs: 'a list) : (int * 'a) list =
    let mutable i = 0
    let out = ResizeArray<int * 'a>()
    for x in xs do
        out.Add(i, x)
        i <- i + 1
    List.ofSeq out

let rec listIter2 (f: 'a -> 'b -> unit) (xs: 'a list) (ys: 'b list) : unit =
    match xs, ys with
    | x :: xr, y :: yr -> f x y; listIter2 f xr yr
    | _ -> ()

let rec listMap2 (f: 'a -> 'b -> 'c) (xs: 'a list) (ys: 'b list) : 'c list =
    match xs, ys with
    | x :: xr, y :: yr -> f x y :: listMap2 f xr yr
    | _ -> []

let rec listZip (xs: 'a list) (ys: 'b list) : ('a * 'b) list =
    match xs, ys with
    | x :: xr, y :: yr -> (x, y) :: listZip xr yr
    | _ -> []

let arrayIter2 (f: 'a -> 'b -> unit) (xs: 'a[]) (ys: 'b[]) : unit =
    let n = min xs.Length ys.Length
    for i = 0 to n - 1 do f xs.[i] ys.[i]

let arrayMap2 (f: 'a -> 'b -> 'c) (xs: 'a[]) (ys: 'b[]) : 'c[] =
    let n = min xs.Length ys.Length
    Array.init n (fun i -> f xs.[i] ys.[i])

let arrayForall2 (f: 'a -> 'b -> bool) (xs: 'a[]) (ys: 'b[]) : bool =
    if xs.Length <> ys.Length then false
    else
        let mutable i = 0
        let mutable ok = true
        while i < xs.Length && ok do
            ok <- f xs.[i] ys.[i]
            i <- i + 1
        ok

let arrayZip (xs: 'a[]) (ys: 'b[]) : ('a * 'b)[] =
    let n = min xs.Length ys.Length
    Array.init n (fun i -> xs.[i], ys.[i])

let resultMap (f: 'a -> 'b) (r: Result<'a, 'e>) : Result<'b, 'e> =
    match r with Ok x -> Ok (f x) | Error e -> Error e

let resultBind (f: 'a -> Result<'b, 'e>) (r: Result<'a, 'e>) : Result<'b, 'e> =
    match r with Ok x -> f x | Error e -> Error e

let resultDefaultWith (f: 'e -> 'a) (r: Result<'a, 'e>) : 'a =
    match r with Ok x -> x | Error e -> f e

let dictTryAdd (d: System.Collections.Generic.Dictionary<'k, 'v>) (k: 'k) (v: 'v) : bool =
    if d.ContainsKey k then false
    else
        d.Add(k, v)
        true

let listReduce (f: 'a -> 'a -> 'a) (xs: 'a list) : 'a =
    match xs with
    | [] -> invalidArg "xs" "empty list"
    | h :: t -> List.fold f h t

let arrayReduce (f: 'a -> 'a -> 'a) (xs: 'a[]) : 'a =
    if xs.Length = 0 then invalidArg "xs" "empty array"
    let mutable acc = xs.[0]
    for i = 1 to xs.Length - 1 do acc <- f acc xs.[i]
    acc

let arraySortInPlaceInt (a: int[]) : unit =
    for i = 1 to a.Length - 1 do
        let key = a.[i]
        let mutable j = i - 1
        while j >= 0 && a.[j] > key do
            a.[j + 1] <- a.[j]
            j <- j - 1
        a.[j + 1] <- key

let copySinglesToBytes (src: float32[]) (dst: byte[]) (dstOff: int) : unit =
    for i = 0 to src.Length - 1 do
        writeF32LE dst (dstOff + i * 4) src.[i]

let copyIntsToBytes (src: int32[]) (dst: byte[]) (dstOff: int) : unit =
    for i = 0 to src.Length - 1 do
        writeI32LE dst (dstOff + i * 4) src.[i]

let copyUIntsToBytes (src: uint32[]) (dst: byte[]) (dstOff: int) : unit =
    for i = 0 to src.Length - 1 do
        writeU32LE dst (dstOff + i * 4) src.[i]

let isAsciiSpace (c: char) : bool =
    c = ' ' || c = '\t' || c = '\r' || c = '\n' || c = '\f' || c = '\v'

let isAsciiAlphaNum (c: char) : bool =
    isAsciiLetter c || isAsciiDigit c

let trimStartWs (s: string) : string =
    let mutable i = 0
    while i < s.Length && isAsciiSpace s.[i] do
        i <- i + 1
    if i = 0 then s else s.Substring(i)

let trimWs (s: string) : string =
    let mutable i = 0
    while i < s.Length && isAsciiSpace s.[i] do i <- i + 1
    let mutable e = s.Length
    while e > i && isAsciiSpace s.[e - 1] do e <- e - 1
    if i = 0 && e = s.Length then s else s.Substring(i, e - i)

let isNullOrWs (s: string) : bool =
    if isNull s then true
    else
        let mutable i = 0
        while i < s.Length && isAsciiSpace s.[i] do i <- i + 1
        i = s.Length

let trimEndChars (chars: string) (s: string) : string =
    let mutable e = s.Length
    while e > 0 && chars.IndexOf(s.[e - 1]) >= 0 do
        e <- e - 1
    if e = s.Length then s else s.Substring(0, e)

let splitChar (sep: char) (s: string) : string[] =
    let out = ResizeArray<string>()
    let mutable start = 0
    for i = 0 to s.Length - 1 do
        if s.[i] = sep then
            out.Add(s.Substring(start, i - start))
            start <- i + 1
    out.Add(s.Substring(start))
    out.ToArray()

let splitSpaceTab (s: string) : string[] =
    let out = ResizeArray<string>()
    let mutable start = 0
    for i = 0 to s.Length - 1 do
        if s.[i] = ' ' || s.[i] = '\t' then
            out.Add(s.Substring(start, i - start))
            start <- i + 1
    out.Add(s.Substring(start))
    out.ToArray()

let equalsIgnoreCaseAscii (a: string) (b: string) : bool =
    if isNull a || isNull b then isNull a && isNull b
    elif a.Length <> b.Length then false
    else
        let mutable ok = true
        let mutable i = 0
        while ok && i < a.Length do
            let ca = int a.[i]
            let cb = int b.[i]
            let la = if ca >= int 'A' && ca <= int 'Z' then ca + 32 else ca
            let lb = if cb >= int 'A' && cb <= int 'Z' then cb + 32 else cb
            if la <> lb then ok <- false
            i <- i + 1
        ok

let bytesToUInt32Array (src: byte[]) : uint32[] =
    Array.init (src.Length / 4) (fun i -> readU32LE src (i * 4))

let mathFPi : float32 = 3.1415927f
#if RBT && ARM64
let private rbtLog2F (x: float32) : float32 =
    if x <= 0.0f then -3.4028235e38f
    else
        let bits = singleToInt32Bits x
        let exp = float32 (((bits >>> 23) &&& 0xFF) - 127)
        let mant = int32BitsToSingle ((bits &&& 0x007FFFFF) ||| 0x3F800000)
        // Minimax log2(m) on [1, 2) via t = (m - 1) / (m + 1)
        let t = (mant - 1.0f) / (mant + 1.0f)
        let t2 = t * t
        let lnM = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * 0.14285715f)))
        exp + lnM * 1.44269504f

let private rbtExp2F (x: float32) : float32 =
    if x < -126.0f then 0.0f
    elif x > 127.0f then 3.4028235e38f
    else
        let xi = int (Math.Floor(float x))
        let f = x - float32 xi
        let z = f * 0.69314718f
        let p = 1.0f + z * (1.0f + z * (0.5f + z * (0.16666667f + z * (0.041666668f + z * 0.008333334f))))
        let scale = int32BitsToSingle ((xi + 127) <<< 23)
        scale * p

let mathFPow (x: float32) (y: float32) : float32 =
    if y = 0.0f then 1.0f
    elif x <= 0.0f then 0.0f
    else rbtExp2F (y * rbtLog2F x)

let mathFLog2 (x: float32) : float32 = rbtLog2F x

let mathFAtan (x: float32) : float32 =
    let ax = if x < 0.0f then -x else x
    let z = if ax > 1.0f then 1.0f / ax else ax
    let z2 = z * z
    let r = z * (0.9998660f + z2 * (-0.3302995f + z2 * (0.1801410f + z2 * (-0.0851330f + z2 * 0.0208351f))))
    let a = if ax > 1.0f then 1.5707964f - r else r
    if x < 0.0f then -a else a

let mathFAtan2 (y: float32) (x: float32) : float32 =
    if x > 0.0f then mathFAtan (y / x)
    elif x < 0.0f && y >= 0.0f then mathFAtan (y / x) + 3.1415927f
    elif x < 0.0f && y < 0.0f then mathFAtan (y / x) - 3.1415927f
    elif y > 0.0f then 1.5707964f
    elif y < 0.0f then -1.5707964f
    else 0.0f

let mathFSin (x: float32) : float32 =
    let inv2Pi = 0.15915494f
    let twoPi = 6.2831855f
    let k = float32 (Math.Round(float (x * inv2Pi)))
    let mutable r = x - k * twoPi
    if r > 1.5707964f then r <- 3.1415927f - r
    elif r < -1.5707964f then r <- -3.1415927f - r
    let r2 = r * r
    r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333334f - r2 * 0.0001984127f)))

let mathFCos (x: float32) : float32 = mathFSin (x + 1.5707964f)

let mathFTan (x: float32) : float32 =
    let c = mathFCos x
    if c = 0.0f then 0.0f else mathFSin x / c

let mathFAsin (x: float32) : float32 =
    let c = if x < -1.0f then -1.0f elif x > 1.0f then 1.0f else x
    let d = float32 (Math.Sqrt(float (1.0f - c * c)))
    if d = 0.0f then (if c < 0.0f then -1.5707964f else 1.5707964f)
    else mathFAtan (c / d)

let mathFAcos (x: float32) : float32 = 1.5707964f - mathFAsin x
#else
let mathFPow (x: float32) (y: float32) : float32 = float32 (Math.Pow(float x, float y))
let mathFLog2 (x: float32) : float32 = float32 (Math.Log2(float x))
let mathFAtan2 (y: float32) (x: float32) : float32 = float32 (Math.Atan2(float y, float x))
let mathFSin (x: float32) : float32 = float32 (Math.Sin(float x))
let mathFCos (x: float32) : float32 = float32 (Math.Cos(float x))
let mathFTan (x: float32) : float32 = float32 (Math.Tan(float x))
let mathFAsin (x: float32) : float32 = float32 (Math.Asin(float x))
let mathFAcos (x: float32) : float32 = float32 (Math.Acos(float x))
let mathFAtan (x: float32) : float32 = float32 (Math.Atan(float x))
#endif
let mathFFloor (x: float32) : float32 = float32 (Math.Floor(float x))
let mathFCeiling (x: float32) : float32 = float32 (Math.Ceiling(float x))
let mathFTruncate (x: float32) : float32 = float32 (Math.Truncate(float x))
let mathFRound (x: float32) : float32 = float32 (Math.Round(float x))
let mathFRoundToEven (x: float32) : float32 = float32 (Math.Round(float x))
let mathFAbs (x: float32) : float32 = float32 (Math.Abs(float x))
let mathFMin (a: float32) (b: float32) : float32 = if a < b then a else b
let mathFMax (a: float32) (b: float32) : float32 = if a > b then a else b
let mathFClamp (x: float32) (lo: float32) (hi: float32) : float32 =
    if x < lo then lo elif x > hi then hi else x
let mathClampInt (x: int) (lo: int) (hi: int) : int =
    if x < lo then lo elif x > hi then hi else x

/// Exact comparison of 128-bit signed products a*b vs c*d.
let compareMul128 (a: int64) (b: int64) (c: int64) (d: int64) : int =
#if RBT
    let mul128 (x: int64) (y: int64) : int64 * uint64 =
        let neg = (x < 0L) <> (y < 0L)
        let ux = if x < 0L then uint64 (~~~x) + 1UL else uint64 x
        let uy = if y < 0L then uint64 (~~~y) + 1UL else uint64 y
        let x0, x1 = ux &&& 0xFFFFFFFFUL, ux >>> 32
        let y0, y1 = uy &&& 0xFFFFFFFFUL, uy >>> 32
        let p00 = x0 * y0
        let p01 = x0 * y1
        let p10 = x1 * y0
        let p11 = x1 * y1
        let mid1 = (p00 >>> 32) + (p01 &&& 0xFFFFFFFFUL) + (p10 &&& 0xFFFFFFFFUL)
        let lo = (p00 &&& 0xFFFFFFFFUL) ||| (mid1 <<< 32)
        let hi = p11 + (p01 >>> 32) + (p10 >>> 32) + (mid1 >>> 32)
        if neg then
            if lo = 0UL then (int64 (0UL - hi), 0UL)
            else (int64 (~~~hi), 0UL - lo)
        else (int64 hi, lo)
    let ah, al = mul128 a b
    let ch, cl = mul128 c d
    if ah < ch then -1
    elif ah > ch then 1
    elif al < cl then -1
    elif al > cl then 1
    else 0
#else
    Math.BigMul(a, b).CompareTo(Math.BigMul(c, d))
#endif
let mathFFma (a: float32) (b: float32) (c: float32) : float32 =
#if RBT
    float32 (float a * float b + float c)
#else
    MathF.FusedMultiplyAdd(a, b, c)
#endif
let mathFBitIncrement (x: float32) : float32 =
    let bits = singleToInt32Bits x
    if singleIsNaN x then x
    elif bits = 0x7F800000 then x
    elif bits = 0x80000000 || bits = 0 then int32BitsToSingle 1
    elif bits > 0 then int32BitsToSingle (bits + 1)
    else int32BitsToSingle (bits - 1)
let mathFBitDecrement (x: float32) : float32 =
    let bits = singleToInt32Bits x
    if singleIsNaN x then x
    elif bits = int32 0xFF800000u then x
    elif bits = 0 || bits = int32 0x80000000u then int32BitsToSingle (int32 0x80000001u)
    elif bits > 0 then int32BitsToSingle (bits - 1)
    else int32BitsToSingle (bits + 1)

let popCount32 (v: uint32) : int =
    let mutable x = v
    let mutable c = 0
    while x <> 0u do
        x <- x &&& (x - 1u)
        c <- c + 1
    c

let trailingZeroCount32 (v: uint32) : int =
    if v = 0u then 32
    else
        let mutable x = v
        let mutable c = 0
        while (x &&& 1u) = 0u do
            x <- x >>> 1
            c <- c + 1
        c

let leadingZeroCount32 (v: uint32) : int =
    if v = 0u then 32
    else
        let mutable x = v
        let mutable c = 0
        while (x &&& 0x80000000u) = 0u do
            x <- x <<< 1
            c <- c + 1
        c

let formatFloat32 (f: float32) : string =
#if RBT
    let bits = uint32 (singleToInt32Bits f)
    let neg = (bits &&& 0x80000000u) <> 0u
    let mag = bits &&& 0x7FFFFFFFu
    if mag > 0x7F800000u then "NaN"
    elif mag = 0x7F800000u then if neg then "-Infinity" else "Infinity"
    elif mag = 0u then if neg then "-0" else "0"
    else
        let d = float (uint32BitsToSingle mag)
        let prefix = if neg then "-" else ""
        if d >= 1e-4 && d < 1e7 then
            let scaled = int64 (d * 1000000.0 + 0.5)
            let ip = scaled / 1000000L
            let fp = scaled % 1000000L
            if fp = 0L then prefix + string ip
            else
                let mutable frac = fp
                let mutable width = 6
                while width > 0 && frac % 10L = 0L do
                    frac <- frac / 10L
                    width <- width - 1
                let fs = string frac
                let pad = if fs.Length < width then String.replicate (width - fs.Length) "0" else ""
                prefix + string ip + "." + pad + fs
        else
            let mutable v = d
            let mutable exp10 = 0
            while v >= 10.0 do
                v <- v / 10.0
                exp10 <- exp10 + 1
            while v < 1.0 && exp10 > -45 do
                v <- v * 10.0
                exp10 <- exp10 - 1
            let scaled = int64 (v * 1000000.0 + 0.5)
            let ip = scaled / 1000000L
            let fp = scaled % 1000000L
            let es = if exp10 >= 0 then "E+" + string exp10 else "E" + string exp10
            if fp = 0L then prefix + string ip + es
            else
                let mutable frac = fp
                let mutable width = 6
                while width > 0 && frac % 10L = 0L do
                    frac <- frac / 10L
                    width <- width - 1
                let fs = string frac
                let pad = if fs.Length < width then String.replicate (width - fs.Length) "0" else ""
                prefix + string ip + "." + pad + fs + es
#else
    sprintf "%g" f
#endif

let arrayPairwise (a: 'T[]) : ('T * 'T)[] =
    if a.Length < 2 then [||]
    else Array.init (a.Length - 1) (fun i -> a.[i], a.[i + 1])

let utf8Bytes (s: string) : byte[] =
    if isNull s || s.Length = 0 then [||]
    else
        let out = ResizeArray<byte>(s.Length)
        let mutable i = 0
        while i < s.Length do
            let c = int s.[i]
            if c < 0x80 then
                out.Add(byte c)
            elif c < 0x800 then
                out.Add(byte (0xC0 ||| (c >>> 6)))
                out.Add(byte (0x80 ||| (c &&& 0x3F)))
            elif c >= 0xD800 && c <= 0xDBFF && i + 1 < s.Length && int s.[i + 1] >= 0xDC00 && int s.[i + 1] <= 0xDFFF then
                let cp = 0x10000 + ((c - 0xD800) <<< 10) + (int s.[i + 1] - 0xDC00)
                out.Add(byte (0xF0 ||| (cp >>> 18)))
                out.Add(byte (0x80 ||| ((cp >>> 12) &&& 0x3F)))
                out.Add(byte (0x80 ||| ((cp >>> 6) &&& 0x3F)))
                out.Add(byte (0x80 ||| (cp &&& 0x3F)))
                i <- i + 1
            else
                out.Add(byte (0xE0 ||| (c >>> 12)))
                out.Add(byte (0x80 ||| ((c >>> 6) &&& 0x3F)))
                out.Add(byte (0x80 ||| (c &&& 0x3F)))
            i <- i + 1
        out.ToArray()

let utf8StringSlice (bytes: byte[]) (offset: int) (count: int) : string =
    if count <= 0 then ""
    else
        let sb = System.Text.StringBuilder(count)
        let endIdx = offset + count
        let mutable i = offset
        while i < endIdx do
            let b0 = int bytes.[i]
            if b0 < 0x80 then
                sb.Append(char b0) |> ignore
                i <- i + 1
            elif (b0 &&& 0xE0) = 0xC0 && i + 1 < endIdx then
                let b1 = int bytes.[i + 1]
                sb.Append(char (((b0 &&& 0x1F) <<< 6) ||| (b1 &&& 0x3F))) |> ignore
                i <- i + 2
            elif (b0 &&& 0xF0) = 0xE0 && i + 2 < endIdx then
                let b1 = int bytes.[i + 1]
                let b2 = int bytes.[i + 2]
                sb.Append(char (((b0 &&& 0x0F) <<< 12) ||| ((b1 &&& 0x3F) <<< 6) ||| (b2 &&& 0x3F))) |> ignore
                i <- i + 3
            elif (b0 &&& 0xF8) = 0xF0 && i + 3 < endIdx then
                let b1 = int bytes.[i + 1]
                let b2 = int bytes.[i + 2]
                let b3 = int bytes.[i + 3]
                let cp = ((b0 &&& 0x07) <<< 18) ||| ((b1 &&& 0x3F) <<< 12) ||| ((b2 &&& 0x3F) <<< 6) ||| (b3 &&& 0x3F)
                let v = cp - 0x10000
                sb.Append(char (0xD800 + (v >>> 10))) |> ignore
                sb.Append(char (0xDC00 + (v &&& 0x3FF))) |> ignore
                i <- i + 4
            else
                sb.Append('\uFFFD') |> ignore
                i <- i + 1
        sb.ToString()

let utf8String (bytes: byte[]) : string =
    if isNull bytes then "" else utf8StringSlice bytes 0 bytes.Length

let utf8BytesStrict (s: string) : Result<byte[], string> =
    if isNull s || s.Length = 0 then Ok [||]
    else
        let out = ResizeArray<byte>(s.Length)
        let mutable i = 0
        let mutable ok = true
        while i < s.Length && ok do
            let c = int s.[i]
            if c < 0x80 then
                out.Add(byte c)
            elif c < 0x800 then
                out.Add(byte (0xC0 ||| (c >>> 6)))
                out.Add(byte (0x80 ||| (c &&& 0x3F)))
            elif c >= 0xD800 && c <= 0xDBFF then
                if i + 1 < s.Length && int s.[i + 1] >= 0xDC00 && int s.[i + 1] <= 0xDFFF then
                    let cp = 0x10000 + ((c - 0xD800) <<< 10) + (int s.[i + 1] - 0xDC00)
                    out.Add(byte (0xF0 ||| (cp >>> 18)))
                    out.Add(byte (0x80 ||| ((cp >>> 12) &&& 0x3F)))
                    out.Add(byte (0x80 ||| ((cp >>> 6) &&& 0x3F)))
                    out.Add(byte (0x80 ||| (cp &&& 0x3F)))
                    i <- i + 1
                else
                    ok <- false
            elif c >= 0xDC00 && c <= 0xDFFF then
                ok <- false
            else
                out.Add(byte (0xE0 ||| (c >>> 12)))
                out.Add(byte (0x80 ||| ((c >>> 6) &&& 0x3F)))
                out.Add(byte (0x80 ||| (c &&& 0x3F)))
            i <- i + 1
        if ok then Ok (out.ToArray()) else Error "string is not valid Unicode"

let utf8StringStrict (bytes: byte[]) (offset: int) (count: int) : Result<string, string> =
    if count = 0 then Ok ""
    else
        let sb = System.Text.StringBuilder(count)
        let endIdx = offset + count
        let mutable i = offset
        let mutable ok = true
        while i < endIdx && ok do
            let b0 = int bytes.[i]
            if b0 < 0x80 then
                sb.Append(char b0) |> ignore
                i <- i + 1
            elif (b0 &&& 0xE0) = 0xC0 then
                if i + 1 >= endIdx then ok <- false
                else
                    let b1 = int bytes.[i + 1]
                    let cp = ((b0 &&& 0x1F) <<< 6) ||| (b1 &&& 0x3F)
                    if (b1 &&& 0xC0) <> 0x80 || cp < 0x80 then ok <- false
                    else
                        sb.Append(char cp) |> ignore
                        i <- i + 2
            elif (b0 &&& 0xF0) = 0xE0 then
                if i + 2 >= endIdx then ok <- false
                else
                    let b1 = int bytes.[i + 1]
                    let b2 = int bytes.[i + 2]
                    let cp = ((b0 &&& 0x0F) <<< 12) ||| ((b1 &&& 0x3F) <<< 6) ||| (b2 &&& 0x3F)
                    if (b1 &&& 0xC0) <> 0x80 || (b2 &&& 0xC0) <> 0x80 || cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF) then ok <- false
                    else
                        sb.Append(char cp) |> ignore
                        i <- i + 3
            elif (b0 &&& 0xF8) = 0xF0 then
                if i + 3 >= endIdx then ok <- false
                else
                    let b1 = int bytes.[i + 1]
                    let b2 = int bytes.[i + 2]
                    let b3 = int bytes.[i + 3]
                    let cp = ((b0 &&& 0x07) <<< 18) ||| ((b1 &&& 0x3F) <<< 12) ||| ((b2 &&& 0x3F) <<< 6) ||| (b3 &&& 0x3F)
                    if (b1 &&& 0xC0) <> 0x80 || (b2 &&& 0xC0) <> 0x80 || (b3 &&& 0xC0) <> 0x80 || cp < 0x10000 || cp > 0x10FFFF then ok <- false
                    else
                        let v = cp - 0x10000
                        sb.Append(char (0xD800 + (v >>> 10))) |> ignore
                        sb.Append(char (0xDC00 + (v &&& 0x3FF))) |> ignore
                        i <- i + 4
            else
                ok <- false
        if ok then Ok (sb.ToString()) else Error "string is not valid UTF-8"

#if RBT
#if !ARM64
[<AttributeUsage(AttributeTargets.Method, AllowMultiple = false)>]
type internal CompilerIntrinsicAttribute(name: string) =
    inherit Attribute()
    member _.Name = name

[<CompilerIntrinsic("cpu_rdtsc")>]
let private cpuRdtsc () : int64 = 0L
#else
let mutable private arm64Ticks = 0L
let mutable private arm64TimestampFn : (unit -> int64) option = Option.None
let mutable private arm64FreqHz = 24000000L

let setArm64TimestampProvider (readCounter: unit -> int64) (freqHz: int64) : unit =
    arm64TimestampFn <- Some readCounter
    if freqHz > 0L then arm64FreqHz <- freqHz

let private cpuRdtsc () : int64 =
    match arm64TimestampFn with
    | Some f -> f ()
    | Option.None ->
        arm64Ticks <- arm64Ticks + 1L
        arm64Ticks
#endif
#endif

let getTimestamp () : int64 =
#if RBT
    cpuRdtsc ()
#else
    System.Diagnostics.Stopwatch.GetTimestamp()
#endif

let elapsedNs (startTimestamp: int64) : uint64 =
#if RBT
    let delta = cpuRdtsc () - startTimestamp
#if ARM64
    if delta <= 0L then 0UL
    elif arm64FreqHz > 0L then uint64 ((delta * 1000000000L) / arm64FreqHz)
    else uint64 delta
#else
    if delta <= 0L then 0UL else uint64 delta
#endif
#else
    uint64 (System.Diagnostics.Stopwatch.GetElapsedTime(startTimestamp).Ticks) * 100UL
#endif

// Lightweight phase timing accumulators for freestanding RBT-OS profiling.
let mutable profDecTicks = 0L
let mutable profPlanTicks = 0L
let mutable profExecTicks = 0L
let mutable profDevSubTicks = 0L
let mutable profG1Ticks = 0L
let mutable profG1SubmitTicks = 0L
let mutable profBufTicks = 0L
let mutable profBgTicks = 0L
let profReset () =
    profDecTicks <- 0L
    profPlanTicks <- 0L
    profExecTicks <- 0L
    profDevSubTicks <- 0L
    profG1Ticks <- 0L
    profG1SubmitTicks <- 0L
    profBufTicks <- 0L
    profBgTicks <- 0L

let withLock (gate: obj) (f: unit -> 'a) : 'a =
#if RBT
    ignore gate
    f ()
#else
    lock gate f
#endif

type SimpleQueue<'T>() =
    let items = ResizeArray<'T>()
    let mutable head = 0
    member _.Count = items.Count - head
    member _.Enqueue(x: 'T) = items.Add x
    member _.Peek() =
        if head >= items.Count then invalidOp "Queue is empty"
        items.[head]
    member _.Dequeue() =
        if head >= items.Count then invalidOp "Queue is empty"
        let v = items.[head]
        head <- head + 1
        if head = items.Count then
            items.Clear()
            head <- 0
        elif head > 64 && head * 2 >= items.Count then
            let remaining = items.Count - head
            for i = 0 to remaining - 1 do items.[i] <- items.[head + i]
            let copy = Array.init remaining (fun i -> items.[i])
            items.Clear()
            for x in copy do items.Add x
            head <- 0
        v
    member _.Clear() =
        items.Clear()
        head <- 0

let maxArrayLength = 0x7FFFFFC7

#if RBT
type Vector4(x: float32, y: float32, z: float32, w: float32) =
    member val X = x with get, set
    member val Y = y with get, set
    member val Z = z with get, set
    member val W = w with get, set
    new(v: float32) = Vector4(v, v, v, v)
    new() = Vector4(0f, 0f, 0f, 0f)
    static member Zero = Vector4(0f, 0f, 0f, 0f)
    static member One = Vector4(1f, 1f, 1f, 1f)
    static member UnitW = Vector4(0f, 0f, 0f, 1f)
    member this.Item
        with get (i: int) =
            match i with
            | 0 -> this.X | 1 -> this.Y | 2 -> this.Z | _ -> this.W
        and set (i: int) (v: float32) =
            match i with
            | 0 -> this.X <- v | 1 -> this.Y <- v | 2 -> this.Z <- v | _ -> this.W <- v
    static member Add(a: Vector4, b: Vector4) = Vector4(a.X + b.X, a.Y + b.Y, a.Z + b.Z, a.W + b.W)
    static member Subtract(a: Vector4, b: Vector4) = Vector4(a.X - b.X, a.Y - b.Y, a.Z - b.Z, a.W - b.W)
    static member Multiply(a: Vector4, b: Vector4) = Vector4(a.X * b.X, a.Y * b.Y, a.Z * b.Z, a.W * b.W)
    static member Multiply(a: Vector4, s: float32) = Vector4(a.X * s, a.Y * s, a.Z * s, a.W * s)
    static member Multiply(s: float32, a: Vector4) = Vector4(a.X * s, a.Y * s, a.Z * s, a.W * s)
    static member Divide(a: Vector4, s: float32) = Vector4(a.X / s, a.Y / s, a.Z / s, a.W / s)
    static member Divide(a: Vector4, b: Vector4) = Vector4(a.X / b.X, a.Y / b.Y, a.Z / b.Z, a.W / b.W)
    static member Truncate(v: Vector4) = Vector4(mathFTruncate v.X, mathFTruncate v.Y, mathFTruncate v.Z, mathFTruncate v.W)
    static member Round(v: Vector4) = Vector4(mathFRound v.X, mathFRound v.Y, mathFRound v.Z, mathFRound v.W)
    static member Lerp(a: Vector4, b: Vector4, t: float32) =
        Vector4(a.X + (b.X - a.X) * t, a.Y + (b.Y - a.Y) * t, a.Z + (b.Z - a.Z) * t, a.W + (b.W - a.W) * t)
    static member Min(a: Vector4, b: Vector4) = Vector4(mathFMin a.X b.X, mathFMin a.Y b.Y, mathFMin a.Z b.Z, mathFMin a.W b.W)
    static member Max(a: Vector4, b: Vector4) = Vector4(mathFMax a.X b.X, mathFMax a.Y b.Y, mathFMax a.Z b.Z, mathFMax a.W b.W)
    static member MinNumber(a: Vector4, b: Vector4) =
        let mn x y = if singleIsNaN x then y elif singleIsNaN y then x else mathFMin x y
        Vector4(mn a.X b.X, mn a.Y b.Y, mn a.Z b.Z, mn a.W b.W)
    static member MaxNumber(a: Vector4, b: Vector4) =
        let mx x y = if singleIsNaN x then y elif singleIsNaN y then x else mathFMax x y
        Vector4(mx a.X b.X, mx a.Y b.Y, mx a.Z b.Z, mx a.W b.W)
    static member FusedMultiplyAdd(a: Vector4, b: Vector4, c: Vector4) =
        Vector4(mathFFma a.X b.X c.X, mathFFma a.Y b.Y c.Y, mathFFma a.Z b.Z c.Z, mathFFma a.W b.W c.W)
    member this.LengthSquared() = this.X * this.X + this.Y * this.Y + this.Z * this.Z + this.W * this.W
#endif
