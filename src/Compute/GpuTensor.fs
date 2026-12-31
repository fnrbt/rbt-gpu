module Rbt.Gpu.Compute.GpuTensor

// =============================================================================
// Zero-Copy Strided GpuTensor Views & Low-Precision Quantization Codecs
// =============================================================================
// Rbt.Pipe-style zero-copy strided tensor views with 64-bit byte offsets &
// strides (supporting multi-GB model weight slabs without redundant copies).
// 100% pure F# freestanding compatible (compiles under both .NET 10 and rbtc).

open System
open Gpu.RbtCompat
open Rbt.Gpu.Device

/// Supported tensor element / block storage formats.
[<RequireQualifiedAccess>]
type TensorDType =
    | FP32
    | FP16
    | BF16
    | INT8
    | INT32
    | UINT32
    /// GGML Q4_0 block format: 32 weights -> 18 bytes (fp16 scale + 16B nibbles).
    | Q4_0
    /// GGML Q8_0 block format: 32 weights -> 34 bytes (fp16 scale + 32B int8).
    | Q8_0

module TensorDType =
    let blockElements (dt: TensorDType) : int =
        match dt with
        | TensorDType.Q4_0 | TensorDType.Q8_0 -> 32
        | _ -> 1

    let blockBytes (dt: TensorDType) : int64 =
        match dt with
        | TensorDType.FP32 | TensorDType.INT32 | TensorDType.UINT32 -> 4L
        | TensorDType.FP16 | TensorDType.BF16 -> 2L
        | TensorDType.INT8 -> 1L
        | TensorDType.Q4_0 -> 18L
        | TensorDType.Q8_0 -> 34L

    let rowBytes (dt: TensorDType) (cols: int) : int64 =
        let be = blockElements dt
        let nb = int64 ((cols + be - 1) / be)
        nb * blockBytes dt

/// Zero-copy strided GPU tensor view over a GpuBuffer.
/// Multiple views (slices, rows, transposes, weight slabs) share the same
/// underlying GpuBuffer with 64-bit ByteOffset & ByteStrides and zero copies.
type GpuTensor = {
    Buffer: GpuBuffer
    DType: TensorDType
    Shape: int[]
    /// Byte stride along each dimension (64-bit for multi-GB slabs).
    Strides: int64[]
    /// Starting byte offset into Buffer (64-bit).
    ByteOffset: int64
    /// Total accessible byte span for this view.
    ByteSize: int64
    Label: string
}

module GpuTensor =

    let elementCount (shape: int[]) : int64 =
        let mutable n = 1L
        let mutable i = 0
        while i < shape.Length do
            n <- n * int64 shape.[i]
            i <- i + 1
        n

    let computeContiguousStrides (dt: TensorDType) (shape: int[]) : int64[] * int64 =
        let rank = shape.Length
        if rank = 0 then
            [||], TensorDType.blockBytes dt
        else
            let strides = Array.zeroCreate<int64> rank
            let lastCols = shape.[rank - 1]
            let rowB = TensorDType.rowBytes dt lastCols
            strides.[rank - 1] <- TensorDType.blockBytes dt
            if rank >= 2 then
                strides.[rank - 2] <- rowB
                let mutable d = rank - 3
                while d >= 0 do
                    strides.[d] <- strides.[d + 1] * int64 shape.[d + 1]
                    d <- d - 1
                let total = strides.[0] * int64 shape.[0]
                strides, total
            else
                strides, rowB

    /// Wrap an existing GpuBuffer (or slab slice) in a zero-copy GpuTensor view.
    let fromBuffer (buf: GpuBuffer) (dt: TensorDType) (shape: int[]) (byteOffset: int64) (label: string) : GpuTensor =
        let strides, total = computeContiguousStrides dt shape
        { Buffer = buf; DType = dt; Shape = Array.copy shape; Strides = strides
          ByteOffset = byteOffset; ByteSize = total; Label = label }

    /// Allocate a fresh device storage buffer and return its GpuTensor view.
    /// Pads storage buffer allocation to a multiple of 4 bytes (required by u32 SSBOs).
    let alloc (dev: IGpuDevice) (dt: TensorDType) (shape: int[]) (label: string) : GpuTensor =
        let strides, total = computeContiguousStrides dt shape
        let padded = max 4L (((total + 3L) / 4L) * 4L)
        let buf = dev.CreateBuffer {
            Size = uint64 padded
            Usage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
            Label = label
        }
        { Buffer = buf; DType = dt; Shape = Array.copy shape; Strides = strides
          ByteOffset = 0L; ByteSize = padded; Label = label }

    /// Zero-copy slice along dimension 0: rows [startRow .. startRow + count - 1].
    let sliceDim0 (t: GpuTensor) (startRow: int) (count: int) : GpuTensor =
        if t.Shape.Length = 0 || startRow < 0 || count < 0 || startRow + count > t.Shape.[0] then
            invalidArg "startRow" "sliceDim0 out of bounds"
        let newShape = Array.copy t.Shape
        newShape.[0] <- count
        let stride0 = t.Strides.[0]
        let newOff = t.ByteOffset + int64 startRow * stride0
        let newSize = int64 count * stride0
        { t with Shape = newShape; ByteOffset = newOff; ByteSize = newSize }

    /// Zero-copy 2D transpose view (swaps Shape and Strides with zero memory movement).
    let transpose2D (t: GpuTensor) : GpuTensor =
        if t.Shape.Length <> 2 then invalidArg "t" "transpose2D requires a 2D tensor"
        { t with
            Shape = [| t.Shape.[1]; t.Shape.[0] |]
            Strides = [| t.Strides.[1]; t.Strides.[0] |] }

    /// Zero-copy reshape of a contiguous tensor view.
    let reshape (t: GpuTensor) (newShape: int[]) : GpuTensor =
        if elementCount newShape <> elementCount t.Shape then
            invalidArg "newShape" "reshape element count mismatch"
        let strides, total = computeContiguousStrides t.DType newShape
        { t with Shape = Array.copy newShape; Strides = strides; ByteSize = total }

    /// Compute 64-bit byte offset of an N-dimensional index within the view.
    let offsetOf (t: GpuTensor) (indices: int[]) : int64 =
        if indices.Length <> t.Shape.Length then invalidArg "indices" "rank mismatch"
        let mutable off = t.ByteOffset
        let mutable i = 0
        while i < indices.Length do
            off <- off + int64 indices.[i] * t.Strides.[i]
            i <- i + 1
        off

    /// True if this view is tightly packed in row-major order.
    let isContiguous (t: GpuTensor) : bool =
        let expected, _ = computeContiguousStrides t.DType t.Shape
        let mutable ok = expected.Length = t.Strides.Length
        let mutable i = 0
        while ok && i < expected.Length do
            if expected.[i] <> t.Strides.[i] then ok <- false
            i <- i + 1
        ok

    /// Convert a GpuTensor view to a BindGroupResource (zero-copy subrange binding).
    let asBinding (t: GpuTensor) : BindGroupResource =
        let sz = max 4UL (uint64 (((t.ByteSize + 3L) / 4L) * 4L))
        BufferBinding(t.Buffer, uint64 t.ByteOffset, sz)

    // --- Pure-F# freestanding byte conversion & quantization codecs ----------

    let floatsToBytes (src: float32[]) : byte[] =
        let dst = Array.zeroCreate<byte> (src.Length * 4)
        let mutable i = 0
        while i < src.Length do
            writeF32LE dst (i * 4) src.[i]
            i <- i + 1
        dst

    let bytesToFloats (src: byte[]) : float32[] =
        let n = src.Length / 4
        let dst = Array.zeroCreate<float32> n
        let mutable i = 0
        while i < n do
            dst.[i] <- readF32LE src (i * 4)
            i <- i + 1
        dst

    let uintsToBytes (src: uint32[]) : byte[] =
        let dst = Array.zeroCreate<byte> (src.Length * 4)
        let mutable i = 0
        while i < src.Length do
            writeU32LE dst (i * 4) src.[i]
            i <- i + 1
        dst

    let bytesToUints (src: byte[]) : uint32[] =
        let n = src.Length / 4
        let dst = Array.zeroCreate<uint32> n
        let mutable i = 0
        while i < n do
            dst.[i] <- readU32LE src (i * 4)
            i <- i + 1
        dst

    /// Pack float32[] into IEEE-754 FP16 little-endian bytes (padded to 4B boundary).
    let packF16 (src: float32[]) : byte[] =
        let rawBytes = src.Length * 2
        let padded = ((rawBytes + 3) / 4) * 4
        let dst = Array.zeroCreate<byte> padded
        let mutable i = 0
        while i < src.Length do
            writeU16LE dst (i * 2) (f32ToF16Bits src.[i])
            i <- i + 1
        dst

    let unpackF16 (src: byte[]) (count: int) : float32[] =
        let dst = Array.zeroCreate<float32> count
        let mutable i = 0
        while i < count do
            dst.[i] <- f16BitsToF32 (readU16LE src (i * 2))
            i <- i + 1
        dst

    /// Pack float32[] into BF16 little-endian bytes (padded to 4B boundary).
    let packBf16 (src: float32[]) : byte[] =
        let rawBytes = src.Length * 2
        let padded = ((rawBytes + 3) / 4) * 4
        let dst = Array.zeroCreate<byte> padded
        let mutable i = 0
        while i < src.Length do
            writeU16LE dst (i * 2) (f32ToBf16Bits src.[i])
            i <- i + 1
        dst

    /// Quantize float32[] (length multiple of 32) into exact 18-byte GGML Q4_0 blocks.
    /// Layout per block (32 weights -> 18 bytes):
    ///   [0..1]   uint16 d (IEEE FP16 scale = maxAbs / -8.0f or maxAbs / 7.0f)
    ///   [2..17]  qs[16]: low nibble = weight j (0..15), high nibble = weight j+16 (16..31)
    ///   dequant(q) = (float32(q) - 8.0f) * d
    /// Output is 4-byte padded at the end for safe u32 SSBO reads.
    let quantizeQ4_0 (src: float32[]) : byte[] =
        if src.Length % 32 <> 0 then invalidArg "src" "Q4_0 length must be a multiple of 32"
        let nb = src.Length / 32
        let rawBytes = nb * 18
        let padded = ((rawBytes + 3) / 4) * 4
        let dst = Array.zeroCreate<byte> padded
        let mutable b = 0
        while b < nb do
            let sOff = b * 32
            let dOff = b * 18
            let mutable amax = 0.0f
            let mutable j = 0
            while j < 32 do
                let v = src.[sOff + j]
                let av = if v < 0.0f then -v else v
                if av > amax then amax <- av
                j <- j + 1
            let d = amax / 7.0f
            let dBits = f32ToF16Bits d
            let dQuant = f16BitsToF32 dBits
            let invD = if dQuant <> 0.0f then 1.0f / dQuant else 0.0f
            writeU16LE dst dOff dBits
            let quantNib (v: float32) : int =
                let q = int (mathFRound (v * invD)) + 8
                if q < 0 then 0 elif q > 15 then 15 else q
            j <- 0
            while j < 16 do
                let lo = quantNib src.[sOff + j]
                let hi = quantNib src.[sOff + j + 16]
                dst.[dOff + 2 + j] <- byte (lo ||| (hi <<< 4))
                j <- j + 1
            b <- b + 1
        dst

    /// Dequantize GGML Q4_0 bytes back to float32[] (exact reference).
    let dequantizeQ4_0 (src: byte[]) (count: int) : float32[] =
        let nb = count / 32
        let dst = Array.zeroCreate<float32> count
        let mutable b = 0
        while b < nb do
            let dOff = b * 18
            let sOff = b * 32
            let scale = f16BitsToF32 (readU16LE src dOff)
            let mutable j = 0
            while j < 16 do
                let packed = int src.[dOff + 2 + j]
                let lo = (packed &&& 0xF) - 8
                let hi = ((packed >>> 4) &&& 0xF) - 8
                dst.[sOff + j] <- float32 lo * scale
                dst.[sOff + j + 16] <- float32 hi * scale
                j <- j + 1
            b <- b + 1
        dst

    /// Quantize float32[] (length multiple of 32) into exact 34-byte GGML Q8_0 blocks.
    /// Layout per block (32 weights -> 34 bytes):
    ///   [0..1]   uint16 d (IEEE FP16 scale = maxAbs / 127.0f)
    ///   [2..33]  qs[32]: signed int8 weights
    let quantizeQ8_0 (src: float32[]) : byte[] =
        if src.Length % 32 <> 0 then invalidArg "src" "Q8_0 length must be a multiple of 32"
        let nb = src.Length / 32
        let rawBytes = nb * 34
        let padded = ((rawBytes + 3) / 4) * 4
        let dst = Array.zeroCreate<byte> padded
        let mutable b = 0
        while b < nb do
            let sOff = b * 32
            let dOff = b * 34
            let mutable amax = 0.0f
            let mutable j = 0
            while j < 32 do
                let v = src.[sOff + j]
                let av = if v < 0.0f then -v else v
                if av > amax then amax <- av
                j <- j + 1
            let d = amax / 127.0f
            let dBits = f32ToF16Bits d
            let dQuant = f16BitsToF32 dBits
            let invD = if dQuant <> 0.0f then 1.0f / dQuant else 0.0f
            writeU16LE dst dOff dBits
            j <- 0
            while j < 32 do
                let q = int (mathFRound (src.[sOff + j] * invD))
                let clamped = if q < -127 then -127 elif q > 127 then 127 else q
                dst.[dOff + 2 + j] <- byte (clamped &&& 0xFF)
                j <- j + 1
            b <- b + 1
        dst

    /// Dequantize GGML Q8_0 bytes back to float32[] (exact reference).
    let dequantizeQ8_0 (src: byte[]) (count: int) : float32[] =
        let nb = count / 32
        let dst = Array.zeroCreate<float32> count
        let mutable b = 0
        while b < nb do
            let dOff = b * 34
            let sOff = b * 32
            let scale = f16BitsToF32 (readU16LE src dOff)
            let mutable j = 0
            while j < 32 do
                let raw = int src.[dOff + 2 + j]
                let s8 = if raw >= 128 then raw - 256 else raw
                dst.[sOff + j] <- float32 s8 * scale
                j <- j + 1
            b <- b + 1
        dst

    // --- Device upload / readback helpers ------------------------------------

    let uploadF32 (dev: IGpuDevice) (shape: int[]) (data: float32[]) (label: string) : GpuTensor =
        let t = alloc dev TensorDType.FP32 shape label
        dev.WriteBuffer(t.Buffer, uint64 t.ByteOffset, floatsToBytes data)
        t

    let writeF32 (dev: IGpuDevice) (t: GpuTensor) (data: float32[]) : unit =
        dev.WriteBuffer(t.Buffer, uint64 t.ByteOffset, floatsToBytes data)

    let downloadF32 (dev: IGpuDevice) (t: GpuTensor) : float32[] =
        let count = int (elementCount t.Shape)
        let bytes = Array.zeroCreate<byte> (count * 4)
        dev.ReadBuffer(t.Buffer, uint64 t.ByteOffset, bytes)
        bytesToFloats bytes

    let uploadU32 (dev: IGpuDevice) (shape: int[]) (data: uint32[]) (label: string) : GpuTensor =
        let t = alloc dev TensorDType.UINT32 shape label
        dev.WriteBuffer(t.Buffer, uint64 t.ByteOffset, uintsToBytes data)
        t

    let downloadU32 (dev: IGpuDevice) (t: GpuTensor) : uint32[] =
        let count = int (elementCount t.Shape)
        let bytes = Array.zeroCreate<byte> (count * 4)
        dev.ReadBuffer(t.Buffer, uint64 t.ByteOffset, bytes)
        bytesToUints bytes

    let uploadF16 (dev: IGpuDevice) (shape: int[]) (data: float32[]) (label: string) : GpuTensor =
        let t = alloc dev TensorDType.FP16 shape label
        dev.WriteBuffer(t.Buffer, uint64 t.ByteOffset, packF16 data)
        t

    let uploadQ4_0 (dev: IGpuDevice) (shape: int[]) (data: float32[]) (label: string) : GpuTensor =
        let t = alloc dev TensorDType.Q4_0 shape label
        dev.WriteBuffer(t.Buffer, uint64 t.ByteOffset, quantizeQ4_0 data)
        t

    let uploadQ8_0 (dev: IGpuDevice) (shape: int[]) (data: float32[]) (label: string) : GpuTensor =
        let t = alloc dev TensorDType.Q8_0 shape label
        dev.WriteBuffer(t.Buffer, uint64 t.ByteOffset, quantizeQ8_0 data)
        t
