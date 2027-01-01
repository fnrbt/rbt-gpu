module Gpu.ShaderCache

// =============================================================================
// Persistent Content-Addressed Shader Cache (Pure-F# SHA-256, Freestanding)
// =============================================================================
// Keyed by SHA-256(SHA-256(sourceIR), targetBackend, optProfile, pipelineKey).
//   - 100% pure F# FIPS 180-4 SHA-256 (zero external/crypto BCL deps).
//   - Freestanding #if RBT safe: core cache takes pluggable persistence hooks
//     (`Load: byte[] -> byte[] option`, `Save: byte[] -> byte[] -> unit`) with
//     an in-memory LRU + optional disk-backed store under `#if !RBT` (atomic
//     temp+rename in cacheDir, NEVER using /tmp) and OS blob-store friendly
//     memory store everywhere.
//   - Binary envelope (`RGSC` v1) stores compile time & trailing SHA-256
//     integrity tag so corrupt disk blobs fail closed and recompile cleanly.
//   - Telemetry: `Hits`, `Misses`, `DiskHits`, `Evictions`, `CompileTimeSavedUs`.

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat

// =============================================================================
// 1. Pure-F# FIPS 180-4 SHA-256 (Zero External Dependencies, #if RBT Clean)
// =============================================================================

module Sha256 =
    let private k : uint32[] = [|
        0x428a2f98u; 0x71374491u; 0xb5c0fbcfu; 0xe9b5dba5u; 0x3956c25bu; 0x59f111f1u; 0x923f82a4u; 0xab1c5ed5u
        0xd807aa98u; 0x12835b01u; 0x243185beu; 0x550c7dc3u; 0x72be5d74u; 0x80deb1feu; 0x9bdc06a7u; 0xc19bf174u
        0xe49b69c1u; 0xefbe4786u; 0x0fc19dc6u; 0x240ca1ccu; 0x2de92c6fu; 0x4a7484aau; 0x5cb0a9dcu; 0x76f988dau
        0x983e5152u; 0xa831c66du; 0xb00327c8u; 0xbf597fc7u; 0xc6e00bf3u; 0xd5a79147u; 0x06ca6351u; 0x14292967u
        0x27b70a85u; 0x2e1b2138u; 0x4d2c6dfcu; 0x53380d13u; 0x650a7354u; 0x766a0abbu; 0x81c2c92eu; 0x92722c85u
        0xa2bfe8a1u; 0xa81a664bu; 0xc24b8b70u; 0xc76c51a3u; 0xd192e819u; 0xd6990624u; 0xf40e3585u; 0x106aa070u
        0x19a4c116u; 0x1e376c08u; 0x2748774cu; 0x34b0bcb5u; 0x391c0cb3u; 0x4ed8aa4au; 0x5b9cca4fu; 0x682e6ff3u
        0x748f82eeu; 0x78a5636fu; 0x84c87814u; 0x8cc70208u; 0x90befffau; 0xa4506cebu; 0xbef9a3f7u; 0xc67178f2u
    |]

    let inline private rotr (x: uint32) (n: int) : uint32 =
        (x >>> n) ||| (x <<< (32 - n))

    let hashBytes (data: byte[]) : byte[] =
        let len = data.Length
        let bitLen = uint64 len * 8UL
        // Pad: 0x80, then zeros until (totalLen % 64 = 56), then 8-byte big-endian bit length
        let rem = (len + 9) % 64
        let padZeros = if rem = 0 then 0 else 64 - rem
        let total = len + 1 + padZeros + 8
        let buf = Array.zeroCreate<byte> total
        let mutable i = 0
        while i < len do
            buf.[i] <- data.[i]
            i <- i + 1
        buf.[len] <- 0x80uy
        buf.[total - 8] <- byte (bitLen >>> 56)
        buf.[total - 7] <- byte (bitLen >>> 48)
        buf.[total - 6] <- byte (bitLen >>> 40)
        buf.[total - 5] <- byte (bitLen >>> 32)
        buf.[total - 4] <- byte (bitLen >>> 24)
        buf.[total - 3] <- byte (bitLen >>> 16)
        buf.[total - 2] <- byte (bitLen >>> 8)
        buf.[total - 1] <- byte bitLen

        let mutable h0 = 0x6a09e667u
        let mutable h1 = 0xbb67ae85u
        let mutable h2 = 0x3c6ef372u
        let mutable h3 = 0xa54ff53au
        let mutable h4 = 0x510e527fu
        let mutable h5 = 0x9b05688cu
        let mutable h6 = 0x1f83d9abu
        let mutable h7 = 0x5be0cd19u

        let w = Array.zeroCreate<uint32> 64
        let mutable off = 0
        while off < total do
            let mutable j = 0
            while j < 16 do
                let p = off + j * 4
                w.[j] <-
                    (uint32 buf.[p] <<< 24)
                    ||| (uint32 buf.[p + 1] <<< 16)
                    ||| (uint32 buf.[p + 2] <<< 8)
                    ||| uint32 buf.[p + 3]
                j <- j + 1
            while j < 64 do
                let w15 = w.[j - 15]
                let w2 = w.[j - 2]
                let s0 = (rotr w15 7) ^^^ (rotr w15 18) ^^^ (w15 >>> 3)
                let s1 = (rotr w2 17) ^^^ (rotr w2 19) ^^^ (w2 >>> 10)
                w.[j] <- w.[j - 16] + s0 + w.[j - 7] + s1
                j <- j + 1

            let mutable a = h0
            let mutable b = h1
            let mutable c = h2
            let mutable d = h3
            let mutable e = h4
            let mutable f = h5
            let mutable g = h6
            let mutable h = h7

            j <- 0
            while j < 64 do
                let S1 = (rotr e 6) ^^^ (rotr e 11) ^^^ (rotr e 25)
                let ch = (e &&& f) ^^^ ((~~~e) &&& g)
                let temp1 = h + S1 + ch + k.[j] + w.[j]
                let S0 = (rotr a 2) ^^^ (rotr a 13) ^^^ (rotr a 22)
                let maj = (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)
                let temp2 = S0 + maj
                h <- g
                g <- f
                f <- e
                e <- d + temp1
                d <- c
                c <- b
                b <- a
                a <- temp1 + temp2
                j <- j + 1

            h0 <- h0 + a
            h1 <- h1 + b
            h2 <- h2 + c
            h3 <- h3 + d
            h4 <- h4 + e
            h5 <- h5 + f
            h6 <- h6 + g
            h7 <- h7 + h
            off <- off + 64

        let digest = Array.zeroCreate<byte> 32
        let writeBE (idx: int) (v: uint32) =
            digest.[idx] <- byte (v >>> 24)
            digest.[idx + 1] <- byte (v >>> 16)
            digest.[idx + 2] <- byte (v >>> 8)
            digest.[idx + 3] <- byte v
        writeBE 0 h0; writeBE 4 h1; writeBE 8 h2; writeBE 12 h3
        writeBE 16 h4; writeBE 20 h5; writeBE 24 h6; writeBE 28 h7
        digest

    let bytesEqual (a: byte[]) (b: byte[]) : bool =
        if a.Length <> b.Length then false
        else
            let mutable diff = 0uy
            let mutable i = 0
            while i < a.Length do
                diff <- diff ||| (a.[i] ^^^ b.[i])
                i <- i + 1
            diff = 0uy

    let toHex (digest: byte[]) : string =
        let hexChars = "0123456789abcdef"
        let chars = Array.zeroCreate<char> (digest.Length * 2)
        let mutable i = 0
        while i < digest.Length do
            let b = int digest.[i]
            chars.[i * 2] <- hexChars.[b >>> 4]
            chars.[i * 2 + 1] <- hexChars.[b &&& 0xF]
            i <- i + 1
        String(chars)

// =============================================================================
// 2. Content-Addressed Key & Binary Envelope (`RGSC` v1)
// =============================================================================

type ShaderCacheKey = {
    SourceHash: byte[]
    TargetBackend: string
    OptProfile: string
    PipelineKey: string
    CombinedHash: byte[]
    HexKey: string
}

/// Pluggable persistence backend (`Load: keyHash -> blob option`, `Save: keyHash -> blob -> unit`).
/// Works cleanly for both host filesystem (`diskStore`) and freestanding RBT-OS blob stores.
type CacheStore = {
    Load: byte[] -> byte[] option
    Save: byte[] -> byte[] -> unit
}

type ShaderCacheStats = {
    Hits: int64
    Misses: int64
    DiskHits: int64
    Evictions: int64
    Entries: int
    CompileTimeSavedUs: int64
    TotalCompileTimeUs: int64
}

let private appendUtf8 (buf: ResizeArray<byte>) (s: string) =
    let str = if isNull s then "" else s
    let n = str.Length
    buf.Add(byte (n &&& 0xFF))
    buf.Add(byte ((n >>> 8) &&& 0xFF))
    buf.Add(byte ((n >>> 16) &&& 0xFF))
    buf.Add(byte ((n >>> 24) &&& 0xFF))
    let mutable i = 0
    while i < n do
        let c = int str.[i]
        if c < 0x80 then
            buf.Add(byte c)
        elif c < 0x800 then
            buf.Add(byte (0xC0 ||| (c >>> 6)))
            buf.Add(byte (0x80 ||| (c &&& 0x3F)))
        else
            buf.Add(byte (0xE0 ||| (c >>> 12)))
            buf.Add(byte (0x80 ||| ((c >>> 6) &&& 0x3F)))
            buf.Add(byte (0x80 ||| (c &&& 0x3F)))
        i <- i + 1

/// Compute a deterministic SHA-256 content-addressed cache key from raw source/IR bytes
/// and compilation metadata `(targetBackend, optProfile, pipelineKey)`.
let computeKeyFromBytes
    (sourceBytes: byte[])
    (targetBackend: string)
    (optProfile: string)
    (pipelineKey: string) : ShaderCacheKey =
    let srcHash = Sha256.hashBytes sourceBytes
    let keyBuf = ResizeArray<byte>(64 + targetBackend.Length + optProfile.Length + pipelineKey.Length)
    // Domain tag "RBT-SHADER-CACHE-V1"
    let tag = "RBT-SHADER-CACHE-V1"
    let mutable ti = 0
    while ti < tag.Length do
        keyBuf.Add(byte tag.[ti])
        ti <- ti + 1
    let mutable i = 0
    while i < srcHash.Length do
        keyBuf.Add(srcHash.[i])
        i <- i + 1
    appendUtf8 keyBuf targetBackend
    appendUtf8 keyBuf optProfile
    appendUtf8 keyBuf pipelineKey
    let combined = Sha256.hashBytes (keyBuf.ToArray())
    {
        SourceHash = srcHash
        TargetBackend = targetBackend
        OptProfile = optProfile
        PipelineKey = pipelineKey
        CombinedHash = combined
        HexKey = Sha256.toHex combined
    }

/// Compute a deterministic SHA-256 content-addressed cache key for a `Gpu.Ir.Kernel`.
let computeKeyForKernel
    (kernel: Kernel)
    (targetBackend: string)
    (optProfile: string)
    (pipelineKey: string) : ShaderCacheKey =
    let irBytes = Gpu.IrBinary.encode kernel
    computeKeyFromBytes irBytes targetBackend optProfile pipelineKey

let [<Literal>] private EnvelopeMagic = 0x43534752u // "RGSC"
let [<Literal>] private EnvelopeVersion = 1u
let [<Literal>] private EnvelopeHeaderBytes = 20    // magic(4) + ver(4) + compileUs(8) + payloadLen(4)
let [<Literal>] private EnvelopeFooterBytes = 32    // sha256(header + payload)

let private packEnvelope (compileTimeUs: int64) (payload: byte[]) : byte[] =
    let bodyLen = EnvelopeHeaderBytes + payload.Length
    let total = bodyLen + EnvelopeFooterBytes
    let out = Array.zeroCreate<byte> total
    writeU32LE out 0 EnvelopeMagic
    writeU32LE out 4 EnvelopeVersion
    writeI64LE out 8 compileTimeUs
    writeI32LE out 16 payload.Length
    let mutable i = 0
    while i < payload.Length do
        out.[EnvelopeHeaderBytes + i] <- payload.[i]
        i <- i + 1
    let bodySlice = Array.zeroCreate<byte> bodyLen
    i <- 0
    while i < bodyLen do
        bodySlice.[i] <- out.[i]
        i <- i + 1
    let tag = Sha256.hashBytes bodySlice
    i <- 0
    while i < EnvelopeFooterBytes do
        out.[bodyLen + i] <- tag.[i]
        i <- i + 1
    out

let private tryUnpackEnvelope (blob: byte[]) : struct (int64 * byte[]) voption =
    if isNull blob || blob.Length < EnvelopeHeaderBytes + EnvelopeFooterBytes then
        ValueNone
    else
        let magic = readU32LE blob 0
        let ver = readU32LE blob 4
        let compileUs = readI64LE blob 8
        let payloadLen = readI32LE blob 16
        let bodyLen = EnvelopeHeaderBytes + payloadLen
        if magic <> EnvelopeMagic || ver <> EnvelopeVersion || payloadLen < 0 || bodyLen + EnvelopeFooterBytes <> blob.Length then
            ValueNone
        else
            let bodySlice = Array.zeroCreate<byte> bodyLen
            let mutable i = 0
            while i < bodyLen do
                bodySlice.[i] <- blob.[i]
                i <- i + 1
            let expectedTag = Sha256.hashBytes bodySlice
            let actualTag = Array.zeroCreate<byte> EnvelopeFooterBytes
            i <- 0
            while i < EnvelopeFooterBytes do
                actualTag.[i] <- blob.[bodyLen + i]
                i <- i + 1
            if not (Sha256.bytesEqual expectedTag actualTag) then
                ValueNone
            else
                let payload = Array.zeroCreate<byte> payloadLen
                i <- 0
                while i < payloadLen do
                    payload.[i] <- blob.[EnvelopeHeaderBytes + i]
                    i <- i + 1
                ValueSome (struct (compileUs, payload))

// =============================================================================
// 3. Built-in Persistence Stores (Freestanding Blob Store + Host Disk Store)
// =============================================================================

/// Freestanding in-memory backing blob store (works identically under `#if RBT`
/// and `.NET`, simulating persistent OS blob-store storage across cache instances).
let memoryBlobStore () : CacheStore =
    let blobs = Dictionary<string, byte[]>()
    {
        Load = fun keyHash ->
            let hex = Sha256.toHex keyHash
            match blobs.TryGetValue hex with
            | true, data ->
                let copy = Array.zeroCreate<byte> data.Length
                let mutable i = 0
                while i < data.Length do copy.[i] <- data.[i]; i <- i + 1
                Some copy
            | false, _ -> None
        Save = fun keyHash data ->
            let hex = Sha256.toHex keyHash
            let copy = Array.zeroCreate<byte> data.Length
            let mutable i = 0
            while i < data.Length do copy.[i] <- data.[i]; i <- i + 1
            blobs.[hex] <- copy
    }

#if !RBT
/// Host disk-backed persistent store using atomic write-and-rename inside `cacheDir`
/// (NEVER touches `/tmp`).
let diskStore (cacheDir: string) : CacheStore =
    if not (System.IO.Directory.Exists cacheDir) then
        System.IO.Directory.CreateDirectory cacheDir |> ignore
    let pathOf (keyHash: byte[]) =
        let hex = Sha256.toHex keyHash
        System.IO.Path.Combine(cacheDir, hex + ".rgsc")
    {
        Load = fun keyHash ->
            let p = pathOf keyHash
            try
                if System.IO.File.Exists p then Some (System.IO.File.ReadAllBytes p)
                else None
            with _ -> None
        Save = fun keyHash data ->
            let p = pathOf keyHash
            let tmpPath =
                System.IO.Path.Combine(
                    cacheDir,
                    sprintf ".tmp-%d-%d-%s.rgsc"
                        System.Environment.ProcessId
                        System.Environment.CurrentManagedThreadId
                        (Sha256.toHex keyHash))
            try
                System.IO.File.WriteAllBytes(tmpPath, data)
                System.IO.File.Move(tmpPath, p, true)
            with _ ->
                try if System.IO.File.Exists tmpPath then System.IO.File.Delete tmpPath with _ -> ()
    }
#endif

// =============================================================================
// 4. High-Resolution Timing Helper (Freestanding Safe)
// =============================================================================

let private nowUs () : int64 =
#if RBT
    // Freestanding monotonic counter fallback (microsecond-scaled ticks)
    0L
#else
    (System.Diagnostics.Stopwatch.GetTimestamp() * 1_000_000L) / System.Diagnostics.Stopwatch.Frequency
#endif

// =============================================================================
// 5. Persistent Content-Addressed LRU ShaderCache
// =============================================================================

type private CacheEntry = {
    KeyHex: string
    Payload: byte[]
    CompileTimeUs: int64
    mutable LastTouch: int64
}

type ShaderCache(maxEntries: int, store: CacheStore option) =
    let cap = if maxEntries < 1 then 1 else maxEntries
    let entries = Dictionary<string, CacheEntry>()
#if !RBT
    let gate = obj()
#endif
    let mutable clock = 0L
    let mutable hits = 0L
    let mutable misses = 0L
    let mutable diskHits = 0L
    let mutable evictions = 0L
    let mutable savedUs = 0L
    let mutable totalCompileUs = 0L

    let copyBytes (src: byte[]) : byte[] =
        let dst = Array.zeroCreate<byte> src.Length
        let mutable i = 0
        while i < src.Length do dst.[i] <- src.[i]; i <- i + 1
        dst

    let insertLru (hexKey: string) (payload: byte[]) (compileUs: int64) =
        if not (entries.ContainsKey hexKey) && entries.Count >= cap then
            // Evict least-recently-used entry
            let mutable victimKey = ""
            let mutable oldestTouch = Int64.MaxValue
            for kv in entries do
                if kv.Value.LastTouch < oldestTouch then
                    oldestTouch <- kv.Value.LastTouch
                    victimKey <- kv.Key
            if victimKey.Length > 0 then
                entries.Remove victimKey |> ignore
                evictions <- evictions + 1L
        clock <- clock + 1L
        entries.[hexKey] <- {
            KeyHex = hexKey
            Payload = copyBytes payload
            CompileTimeUs = compileUs
            LastTouch = clock
        }

    let tryGetUnlocked (key: ShaderCacheKey) : byte[] option =
        match entries.TryGetValue key.HexKey with
        | true, e ->
            clock <- clock + 1L
            e.LastTouch <- clock
            hits <- hits + 1L
            savedUs <- savedUs + (if e.CompileTimeUs > 0L then e.CompileTimeUs else 1L)
            Some (copyBytes e.Payload)
        | false, _ ->
            match store with
            | Some st ->
                match st.Load key.CombinedHash with
                | Some blob ->
                    match tryUnpackEnvelope blob with
                    | ValueSome (struct (compileUs, payload)) ->
                        insertLru key.HexKey payload compileUs
                        diskHits <- diskHits + 1L
                        savedUs <- savedUs + (if compileUs > 0L then compileUs else 1L)
                        Some (copyBytes payload)
                    | ValueNone -> None
                | None -> None
            | None -> None

    let putUnlocked (key: ShaderCacheKey) (artifact: byte[]) (compileTimeUs: int64) =
        let effectiveUs = if compileTimeUs > 0L then compileTimeUs else 1L
        insertLru key.HexKey artifact effectiveUs
        match store with
        | Some st ->
            let env = packEnvelope effectiveUs artifact
            st.Save key.CombinedHash env
        | None -> ()

    new() = ShaderCache(256, None)
    new(maxEntries: int) = ShaderCache(maxEntries, None)

    member _.TryGet(key: ShaderCacheKey) : byte[] option =
#if !RBT
        lock gate (fun () -> tryGetUnlocked key)
#else
        tryGetUnlocked key
#endif

    member _.Put(key: ShaderCacheKey, artifact: byte[], compileTimeUs: int64) : unit =
#if !RBT
        lock gate (fun () -> putUnlocked key artifact compileTimeUs)
#else
        putUnlocked key artifact compileTimeUs
#endif

    member _.GetOrCompile(key: ShaderCacheKey, compile: unit -> Result<byte[], string>) : Result<byte[], string> =
        let cached =
#if !RBT
            lock gate (fun () -> tryGetUnlocked key)
#else
            tryGetUnlocked key
#endif
        match cached with
        | Some bytes -> Ok bytes
        | None ->
            let t0 = nowUs ()
            match compile () with
            | Error e -> Error e
            | Ok artifact ->
                let t1 = nowUs ()
                let dt = let d = t1 - t0 in if d > 0L then d else 1L
#if !RBT
                lock gate (fun () ->
                    misses <- misses + 1L
                    totalCompileUs <- totalCompileUs + dt
                    putUnlocked key artifact dt)
#else
                misses <- misses + 1L
                totalCompileUs <- totalCompileUs + dt
                putUnlocked key artifact dt
#endif
                Ok artifact

    member this.GetOrCompileKernel
        (kernel: Kernel, targetBackend: string, optProfile: string, pipelineKey: string, compile: unit -> Result<byte[], string>)
        : Result<byte[], string> =
        let key = computeKeyForKernel kernel targetBackend optProfile pipelineKey
        this.GetOrCompile(key, compile)

    member _.ClearMemory() : unit =
#if !RBT
        lock gate (fun () -> entries.Clear())
#else
        entries.Clear()
#endif

    member _.ResetStats() : unit =
#if !RBT
        lock gate (fun () ->
            hits <- 0L; misses <- 0L; diskHits <- 0L; evictions <- 0L
            savedUs <- 0L; totalCompileUs <- 0L)
#else
        hits <- 0L; misses <- 0L; diskHits <- 0L; evictions <- 0L
        savedUs <- 0L; totalCompileUs <- 0L
#endif

    member _.Stats : ShaderCacheStats =
#if !RBT
        lock gate (fun () ->
            { Hits = hits
              Misses = misses
              DiskHits = diskHits
              Evictions = evictions
              Entries = entries.Count
              CompileTimeSavedUs = savedUs
              TotalCompileTimeUs = totalCompileUs })
#else
        { Hits = hits
          Misses = misses
          DiskHits = diskHits
          Evictions = evictions
          Entries = entries.Count
          CompileTimeSavedUs = savedUs
          TotalCompileTimeUs = totalCompileUs }
#endif
