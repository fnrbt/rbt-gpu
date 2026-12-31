module Rbt.Gpu.Compute.MlKernels

// =============================================================================
// Pure-F# ML Compute Kernel Library (Gpu.Ir.Kernel Emitters)
// =============================================================================
// Emits portable, validated Gpu.Ir.Kernel compute shaders that execute
// identically on CPU Software, Intel Arrow Lake Vulkan (SPIR-V 1.3),
// NVIDIA SASS, AMD RDNA, and Intel Gen12/Xe-LPG:
//   - Tiled GEMM: FP32 (NN & NT), FP16 (UnpackHalf2x16), Q4_0, Q8_0
//   - Fast GEMV: FP32 NT (subgroup-reduced decode hotpath)
//   - Normalization & Position: RMSNorm, RoPE (Rotary Position Embeddings)
//   - Activations & Elementwise: Softmax, SiLU, SwiGLU, GeLU, ElemMul, ResidualAdd
//   - Attention & Decoding: Tiled Causal FlashAttention SDPA, KvCacheAppend,
//                           EmbeddingLookup, ArgMax
// 100% pure F# freestanding compatible (compiles cleanly into Rbt.Gpu.rbo).

open Gpu.Ir
open Rbt.Gpu.Compute.ComputeIr

/// Reusable subgroup-size-agnostic workgroup sum reduction (works for ANY HW SIMD width 8/16/32/64,
/// including Intel ANV SIMD16 where gl_SubgroupSize reports 32 while gl_SubgroupID spans 0..(wgSize/16 - 1)).
let private workgroupReduceAddF32 (b: ComputeBuilder) (wgSize: int) (scratchBase: int) (tid: ValueId) (localVal: ValueId) : ValueId =
    let maxSgs = max 1 (wgSize / 8)
    let sgSum = b.SubgroupAdd(Scalar F32, localVal)
    let sgId = b.SubgroupId()
    let sgLane = b.SubgroupLocalId()
    b.IfThen(b.LtU(tid, b.ConstU(uint32 maxSgs)), fun () ->
        b.StoreSharedF32(scratchBase, tid, b.ConstF 0.0f))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(sgLane, b.ConstU 0u), fun () ->
        b.StoreSharedF32(scratchBase, sgId, sgSum))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        let acc = b.Local(Scalar F32, b.ConstF 0.0f)
        b.ForRangeU(b.ConstU 0u, b.ConstU(uint32 maxSgs), b.ConstU 1u, fun i ->
            let v = b.LoadSharedF32(scratchBase, i)
            b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), v)))
        b.StoreSharedF32(scratchBase, b.ConstU 0u, b.LoadLocal(Scalar F32, acc)))
    b.WorkgroupBarrier()
    b.LoadSharedF32(scratchBase, b.ConstU 0u)

/// Reusable subgroup-size-agnostic workgroup max reduction (SIMD 8/16/32/64 safe).
let private workgroupReduceMaxF32 (b: ComputeBuilder) (wgSize: int) (scratchBase: int) (tid: ValueId) (localVal: ValueId) : ValueId =
    let maxSgs = max 1 (wgSize / 8)
    let sgMax = b.SubgroupMax(Scalar F32, localVal)
    let sgId = b.SubgroupId()
    let sgLane = b.SubgroupLocalId()
    b.IfThen(b.LtU(tid, b.ConstU(uint32 maxSgs)), fun () ->
        b.StoreSharedF32(scratchBase, tid, b.ConstF -1e38f))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(sgLane, b.ConstU 0u), fun () ->
        b.StoreSharedF32(scratchBase, sgId, sgMax))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        let acc = b.Local(Scalar F32, b.LoadSharedF32(scratchBase, b.ConstU 0u))
        b.ForRangeU(b.ConstU 1u, b.ConstU(uint32 maxSgs), b.ConstU 1u, fun i ->
            let v = b.LoadSharedF32(scratchBase, i)
            b.StoreLocal(acc, b.MaxF(b.LoadLocal(Scalar F32, acc), v)))
        b.StoreSharedF32(scratchBase, b.ConstU 0u, b.LoadLocal(Scalar F32, acc)))
    b.WorkgroupBarrier()
    b.LoadSharedF32(scratchBase, b.ConstU 0u)

/// Tiled FP32 GEMM (NN): C[M, N] = A[M, K] * B[K, N].
/// Local size: (16, 16, 1), Shared memory: 2048 bytes (two 16x16 f32 tiles).
/// Bindings: 0=params(u32[3]: M, N, K), 1=A(f32), 2=B(f32), 3=C(f32).
let gemmFp32 () : Kernel =
    let tile = 16u
    let b = ComputeBuilder("ml_gemm_fp32_nn", (16, 16, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "A")
    b.AddBuffer(2, Scalar F32, "B")
    b.AddBuffer(3, Scalar F32, "C")
    let sA = b.AllocSharedBytes(16 * 16 * 4)
    let sB = b.AllocSharedBytes(16 * 16 * 4)

    let M = b.LoadBufU32(0, b.ConstU 0u)
    let N = b.LoadBufU32(0, b.ConstU 1u)
    let K = b.LoadBufU32(0, b.ConstU 2u)

    let tx = b.WorkitemX()
    let ty = b.WorkitemY()
    let row = b.AddU(b.MulU(b.WorkgroupY(), b.ConstU tile), ty)
    let col = b.AddU(b.MulU(b.WorkgroupX(), b.ConstU tile), tx)
    let localIdx = b.AddU(b.MulU(ty, b.ConstU tile), tx)
    let numTiles = b.DivU(b.AddU(K, b.ConstU(tile - 1u)), b.ConstU tile)

    let acc = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(b.ConstU 0u, numTiles, b.ConstU 1u, fun t ->
        let kBase = b.MulU(t, b.ConstU tile)
        let aCol = b.AddU(kBase, tx)
        let aVal = b.Local(Scalar F32, b.ConstF 0.0f)
        b.IfThen(b.AndB(b.LtU(row, M), b.LtU(aCol, K)), fun () ->
            b.StoreLocal(aVal, b.LoadBufF32(1, b.AddU(b.MulU(row, K), aCol))))
        b.StoreSharedF32(sA, localIdx, b.LoadLocal(Scalar F32, aVal))

        let bRow = b.AddU(kBase, ty)
        let bVal = b.Local(Scalar F32, b.ConstF 0.0f)
        b.IfThen(b.AndB(b.LtU(bRow, K), b.LtU(col, N)), fun () ->
            b.StoreLocal(bVal, b.LoadBufF32(2, b.AddU(b.MulU(bRow, N), col))))
        b.StoreSharedF32(sB, localIdx, b.LoadLocal(Scalar F32, bVal))

        b.WorkgroupBarrier()
        b.ForRangeU(b.ConstU 0u, b.ConstU tile, b.ConstU 1u, fun kk ->
            let va = b.LoadSharedF32(sA, b.AddU(b.MulU(ty, b.ConstU tile), kk))
            let vb = b.LoadSharedF32(sB, b.AddU(b.MulU(kk, b.ConstU tile), tx))
            b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), b.MulF(va, vb))))
        b.WorkgroupBarrier())

    b.IfThen(b.AndB(b.LtU(row, M), b.LtU(col, N)), fun () ->
        b.StoreBufF32(3, b.AddU(b.MulU(row, N), col), b.LoadLocal(Scalar F32, acc)))
    b.Build()

/// Tiled FP32 GEMM (NT): C[M, N] = A[M, K] * W[N, K]^T (standard LLM linear layer).
/// Local size: (16, 16, 1), Shared memory: 2048 bytes.
/// Bindings: 0=params(u32[3]: M, N, K), 1=A(f32), 2=W(f32), 3=C(f32).
let gemmFp32NT () : Kernel =
    let tile = 16u
    let b = ComputeBuilder("ml_gemm_fp32_nt", (16, 16, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "A")
    b.AddBuffer(2, Scalar F32, "W")
    b.AddBuffer(3, Scalar F32, "C")
    let sA = b.AllocSharedBytes(16 * 16 * 4)
    let sW = b.AllocSharedBytes(16 * 16 * 4)

    let M = b.LoadBufU32(0, b.ConstU 0u)
    let N = b.LoadBufU32(0, b.ConstU 1u)
    let K = b.LoadBufU32(0, b.ConstU 2u)

    let tx = b.WorkitemX()
    let ty = b.WorkitemY()
    let row = b.AddU(b.MulU(b.WorkgroupY(), b.ConstU tile), ty)
    let col = b.AddU(b.MulU(b.WorkgroupX(), b.ConstU tile), tx)
    // Coalesced load of W: thread (tx, ty) loads W[wgX*16 + ty, kBase + tx]
    let wRow = b.AddU(b.MulU(b.WorkgroupX(), b.ConstU tile), ty)
    let localIdx = b.AddU(b.MulU(ty, b.ConstU tile), tx)
    let numTiles = b.DivU(b.AddU(K, b.ConstU(tile - 1u)), b.ConstU tile)

    let acc = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(b.ConstU 0u, numTiles, b.ConstU 1u, fun t ->
        let kBase = b.MulU(t, b.ConstU tile)
        let kIdx = b.AddU(kBase, tx)

        let aVal = b.Local(Scalar F32, b.ConstF 0.0f)
        b.IfThen(b.AndB(b.LtU(row, M), b.LtU(kIdx, K)), fun () ->
            b.StoreLocal(aVal, b.LoadBufF32(1, b.AddU(b.MulU(row, K), kIdx))))
        b.StoreSharedF32(sA, localIdx, b.LoadLocal(Scalar F32, aVal))

        let wVal = b.Local(Scalar F32, b.ConstF 0.0f)
        b.IfThen(b.AndB(b.LtU(wRow, N), b.LtU(kIdx, K)), fun () ->
            b.StoreLocal(wVal, b.LoadBufF32(2, b.AddU(b.MulU(wRow, K), kIdx))))
        b.StoreSharedF32(sW, localIdx, b.LoadLocal(Scalar F32, wVal))

        b.WorkgroupBarrier()
        b.ForRangeU(b.ConstU 0u, b.ConstU tile, b.ConstU 1u, fun kk ->
            let va = b.LoadSharedF32(sA, b.AddU(b.MulU(ty, b.ConstU tile), kk))
            let vw = b.LoadSharedF32(sW, b.AddU(b.MulU(tx, b.ConstU tile), kk))
            b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), b.MulF(va, vw))))
        b.WorkgroupBarrier())

    b.IfThen(b.AndB(b.LtU(row, M), b.LtU(col, N)), fun () ->
        b.StoreBufF32(3, b.AddU(b.MulU(row, N), col), b.LoadLocal(Scalar F32, acc)))
    b.Build()

/// Fast subgroup-reduced FP32 GEMV (NT): C[m, n] = sum_k A[m, k] * W[n, k].
/// Local size: (64, 1, 1), dispatch: (N, M, 1). Ideal for autoregressive decode (M = 1).
/// Bindings: 0=params(u32[3]: M, N, K), 1=A(f32), 2=W(f32), 3=C(f32).
let gemvFp32NT () : Kernel =
    let b = ComputeBuilder("ml_gemv_fp32_nt", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "A")
    b.AddBuffer(2, Scalar F32, "W")
    b.AddBuffer(3, Scalar F32, "C")
    let scratch = b.AllocSharedBytes(64 * 4)

    let N = b.LoadBufU32(0, b.ConstU 1u)
    let K = b.LoadBufU32(0, b.ConstU 2u)
    let n = b.WorkgroupX()
    let m = b.WorkgroupY()
    let tid = b.WorkitemX()

    let aBase = b.MulU(m, K)
    let wBase = b.MulU(n, K)
    let acc = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(tid, K, b.ConstU 64u, fun k ->
        let va = b.LoadBufF32(1, b.AddU(aBase, k))
        let vw = b.LoadBufF32(2, b.AddU(wBase, k))
        b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), b.MulF(va, vw))))

    let total = workgroupReduceAddF32 b 64 scratch tid (b.LoadLocal(Scalar F32, acc))
    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        b.StoreBufF32(3, b.AddU(b.MulU(m, N), n), total))
    b.Build()

/// Tiled FP16 GEMM (NT, FP32 accumulate): C[M, N] = A_f16[M, K] * W_f16[N, K]^T.
/// K must be even; inputs are packed 2x FP16 per u32 using UnpackHalf2x16.
/// Local size: (16, 16, 1), Shared memory: 2048 bytes (unpacked f32 tiles).
/// Bindings: 0=params(u32[3]: M, N, K), 1=A_f16(u32), 2=W_f16(u32), 3=C(f32).
let gemmFp16NT () : Kernel =
    let tile = 16u
    let b = ComputeBuilder("ml_gemm_fp16_nt", (16, 16, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar U32, "A_f16")
    b.AddBuffer(2, Scalar U32, "W_f16")
    b.AddBuffer(3, Scalar F32, "C")
    let sA = b.AllocSharedBytes(16 * 16 * 4)
    let sW = b.AllocSharedBytes(16 * 16 * 4)

    let M = b.LoadBufU32(0, b.ConstU 0u)
    let N = b.LoadBufU32(0, b.ConstU 1u)
    let K = b.LoadBufU32(0, b.ConstU 2u)

    let tx = b.WorkitemX()
    let ty = b.WorkitemY()
    let row = b.AddU(b.MulU(b.WorkgroupY(), b.ConstU tile), ty)
    let col = b.AddU(b.MulU(b.WorkgroupX(), b.ConstU tile), tx)
    let wRow = b.AddU(b.MulU(b.WorkgroupX(), b.ConstU tile), ty)
    let localIdx = b.AddU(b.MulU(ty, b.ConstU tile), tx)
    let numTiles = b.DivU(b.AddU(K, b.ConstU(tile - 1u)), b.ConstU tile)

    let acc = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(b.ConstU 0u, numTiles, b.ConstU 1u, fun t ->
        let kBase = b.MulU(t, b.ConstU tile)
        let kIdx = b.AddU(kBase, tx)

        let aVal = b.Local(Scalar F32, b.ConstF 0.0f)
        b.IfThen(b.AndB(b.LtU(row, M), b.LtU(kIdx, K)), fun () ->
            let byteOff = b.ShlU(b.AddU(b.MulU(row, K), kIdx), b.ConstU 1u)
            b.StoreLocal(aVal, b.LoadF16FromU32Buf(1, byteOff)))
        b.StoreSharedF32(sA, localIdx, b.LoadLocal(Scalar F32, aVal))

        let wVal = b.Local(Scalar F32, b.ConstF 0.0f)
        b.IfThen(b.AndB(b.LtU(wRow, N), b.LtU(kIdx, K)), fun () ->
            let byteOff = b.ShlU(b.AddU(b.MulU(wRow, K), kIdx), b.ConstU 1u)
            b.StoreLocal(wVal, b.LoadF16FromU32Buf(2, byteOff)))
        b.StoreSharedF32(sW, localIdx, b.LoadLocal(Scalar F32, wVal))

        b.WorkgroupBarrier()
        b.ForRangeU(b.ConstU 0u, b.ConstU tile, b.ConstU 1u, fun kk ->
            let va = b.LoadSharedF32(sA, b.AddU(b.MulU(ty, b.ConstU tile), kk))
            let vw = b.LoadSharedF32(sW, b.AddU(b.MulU(tx, b.ConstU tile), kk))
            b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), b.MulF(va, vw))))
        b.WorkgroupBarrier())

    b.IfThen(b.AndB(b.LtU(row, M), b.LtU(col, N)), fun () ->
        b.StoreBufF32(3, b.AddU(b.MulU(row, N), col), b.LoadLocal(Scalar F32, acc)))
    b.Build()

/// Quantized Q4_0 GEMM / GEMV (NT): C[M, N] = A_f32[M, K] * dequant(W_q4_0[N, K])^T.
/// Exact 18-byte GGML Q4_0 blocks (2B fp16 scale + 16B nibbles for 32 weights).
/// Local size: (32, 1, 1) — each lane handles 1 element per 32-weight block in lockstep!
/// Dispatch: (N, M, 1).
/// Bindings: 0=params(u32[3]: M, N, K), 1=A(f32), 2=W_q4_0(u32), 3=C(f32).
let gemmQ4_0 () : Kernel =
    let b = ComputeBuilder("ml_gemm_q4_0", (32, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "A")
    b.AddBuffer(2, Scalar U32, "W_q4_0")
    b.AddBuffer(3, Scalar F32, "C")
    let scratch = b.AllocSharedBytes(32 * 4)

    let N = b.LoadBufU32(0, b.ConstU 1u)
    let K = b.LoadBufU32(0, b.ConstU 2u)
    let n = b.WorkgroupX()
    let m = b.WorkgroupY()
    let tid = b.WorkitemX()

    let numBlocks = b.ShrU(K, b.ConstU 5u) // K / 32
    let rowBlockBase = b.MulU(n, numBlocks)
    let aRowBase = b.MulU(m, K)
    let byteInBlock = b.AddU(b.ConstU 2u, b.AndU(tid, b.ConstU 15u))
    let isHiNib = b.GeU(tid, b.ConstU 16u)
    let nibShift = b.Select(Scalar U32, isHiNib, b.ConstU 4u, b.ConstU 0u)

    let acc = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(b.ConstU 0u, numBlocks, b.ConstU 1u, fun blk ->
        let blkByteOff = b.MulU(b.AddU(rowBlockBase, blk), b.ConstU 18u)
        let scale = b.LoadF16FromU32Buf(2, blkByteOff)
        let qByteOff = b.AddU(blkByteOff, byteInBlock)
        let qWordOff = b.AndU(qByteOff, b.ConstU 0xFFFFFFFCu)
        let qShift = b.ShlU(b.AndU(qByteOff, b.ConstU 3u), b.ConstU 3u)
        let qWord = b.LoadBuf(Scalar U32, 2, qWordOff)
        let qByte = b.AndU(b.ShrU(qWord, qShift), b.ConstU 0xFFu)
        let nib = b.AndU(b.ShrU(qByte, nibShift), b.ConstU 0xFu)
        let w = b.MulF(b.SubF(b.UToF(nib), b.ConstF 8.0f), scale)
        let kIdx = b.AddU(b.ShlU(blk, b.ConstU 5u), tid)
        let aVal = b.LoadBufF32(1, b.AddU(aRowBase, kIdx))
        b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), b.MulF(w, aVal))))

    let total = workgroupReduceAddF32 b 32 scratch tid (b.LoadLocal(Scalar F32, acc))
    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        b.StoreBufF32(3, b.AddU(b.MulU(m, N), n), total))
    b.Build()

/// Quantized Q8_0 GEMM / GEMV (NT): C[M, N] = A_f32[M, K] * dequant(W_q8_0[N, K])^T.
/// Exact 34-byte GGML Q8_0 blocks (2B fp16 scale + 32B signed int8 weights).
/// Local size: (32, 1, 1), dispatch: (N, M, 1).
/// Bindings: 0=params(u32[3]: M, N, K), 1=A(f32), 2=W_q8_0(u32), 3=C(f32).
let gemmQ8_0 () : Kernel =
    let b = ComputeBuilder("ml_gemm_q8_0", (32, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "A")
    b.AddBuffer(2, Scalar U32, "W_q8_0")
    b.AddBuffer(3, Scalar F32, "C")
    let scratch = b.AllocSharedBytes(32 * 4)

    let N = b.LoadBufU32(0, b.ConstU 1u)
    let K = b.LoadBufU32(0, b.ConstU 2u)
    let n = b.WorkgroupX()
    let m = b.WorkgroupY()
    let tid = b.WorkitemX()

    let numBlocks = b.ShrU(K, b.ConstU 5u)
    let rowBlockBase = b.MulU(n, numBlocks)
    let aRowBase = b.MulU(m, K)
    let byteInBlock = b.AddU(b.ConstU 2u, tid)

    let acc = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(b.ConstU 0u, numBlocks, b.ConstU 1u, fun blk ->
        let blkByteOff = b.MulU(b.AddU(rowBlockBase, blk), b.ConstU 34u)
        let scale = b.LoadF16FromU32Buf(2, blkByteOff)
        let qByteOff = b.AddU(blkByteOff, byteInBlock)
        let qWordOff = b.AndU(qByteOff, b.ConstU 0xFFFFFFFCu)
        let qShift = b.ShlU(b.AndU(qByteOff, b.ConstU 3u), b.ConstU 3u)
        let qWord = b.LoadBuf(Scalar U32, 2, qWordOff)
        let qByte = b.AndU(b.ShrU(qWord, qShift), b.ConstU 0xFFu)
        // Sign-extend 8-bit unsigned to signed int32: (qByte >= 128) ? qByte - 256 : qByte
        let qF = b.UToF(qByte)
        let sF = b.Select(Scalar F32, b.GeU(qByte, b.ConstU 128u), b.SubF(qF, b.ConstF 256.0f), qF)
        let w = b.MulF(sF, scale)
        let kIdx = b.AddU(b.ShlU(blk, b.ConstU 5u), tid)
        let aVal = b.LoadBufF32(1, b.AddU(aRowBase, kIdx))
        b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), b.MulF(w, aVal))))

    let total = workgroupReduceAddF32 b 32 scratch tid (b.LoadLocal(Scalar F32, acc))
    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        b.StoreBufF32(3, b.AddU(b.MulU(m, N), n), total))
    b.Build()

/// RMSNorm: Y[row, i] = (X[row, i] / sqrt(mean(X[row]^2) + eps)) * W[i].
/// Local size: (64, 1, 1), dispatch: (numRows, 1, 1).
/// Bindings: 0=params(u32[2]: dim, epsBits), 1=X(f32), 2=W(f32), 3=Y(f32).
let rmsNorm () : Kernel =
    let b = ComputeBuilder("ml_rmsnorm", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "X")
    b.AddBuffer(2, Scalar F32, "W")
    b.AddBuffer(3, Scalar F32, "Y")
    let scratch = b.AllocSharedBytes(64 * 4)

    let dim = b.LoadBufU32(0, b.ConstU 0u)
    let eps = b.BitcastU2F(b.LoadBufU32(0, b.ConstU 1u))
    let row = b.WorkgroupX()
    let tid = b.WorkitemX()
    let rowBase = b.MulU(row, dim)

    let sumSq = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(tid, dim, b.ConstU 64u, fun i ->
        let x = b.LoadBufF32(1, b.AddU(rowBase, i))
        b.StoreLocal(sumSq, b.AddF(b.LoadLocal(Scalar F32, sumSq), b.MulF(x, x))))

    let totalSq = workgroupReduceAddF32 b 64 scratch tid (b.LoadLocal(Scalar F32, sumSq))
    let meanSq = b.DivF(totalSq, b.UToF(dim))
    let invRms = b.RsqrtF(b.AddF(meanSq, eps))

    b.ForRangeU(tid, dim, b.ConstU 64u, fun i ->
        let x = b.LoadBufF32(1, b.AddU(rowBase, i))
        let w = b.LoadBufF32(2, i)
        b.StoreBufF32(3, b.AddU(rowBase, i), b.MulF(b.MulF(x, invRms), w)))
    b.Build()

/// Rotary Position Embeddings (RoPE, Llama split-half convention).
/// Rotates pairs (i, i + headDim/2) in X[seqLen, nHeads * headDim] starting at startPos.
/// Local size: (64, 1, 1), dispatch: (((seqLen * nHeads * (headDim/2)) + 63) / 64, 1, 1).
/// Bindings: 0=params(u32[5]: seqLen, nHeads, headDim, startPos, log2ThetaBits), 1=X(f32), 2=Y(f32).
let rope () : Kernel =
    let b = ComputeBuilder("ml_rope", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "X")
    b.AddBuffer(2, Scalar F32, "Y")

    let seqLen = b.LoadBufU32(0, b.ConstU 0u)
    let nHeads = b.LoadBufU32(0, b.ConstU 1u)
    let headDim = b.LoadBufU32(0, b.ConstU 2u)
    let startPos = b.LoadBufU32(0, b.ConstU 3u)
    let log2Theta = b.BitcastU2F(b.LoadBufU32(0, b.ConstU 4u))

    let halfDim = b.ShrU(headDim, b.ConstU 1u)
    let totalPairs = b.MulU(b.MulU(seqLen, nHeads), halfDim)
    let gid = b.GlobalX()

    b.IfThen(b.LtU(gid, totalPairs), fun () ->
        let pairIdx = b.RemU(gid, halfDim)
        let headAndSeq = b.DivU(gid, halfDim)
        let headIdx = b.RemU(headAndSeq, nHeads)
        let seqIdx = b.DivU(headAndSeq, nHeads)

        let posF = b.UToF(b.AddU(startPos, seqIdx))
        // freq = theta^(-2*pairIdx/headDim) = exp2(-log2(theta) * (2*pairIdx / headDim))
        let expArg = b.NegF(b.MulF(log2Theta, b.DivF(b.UToF(b.ShlU(pairIdx, b.ConstU 1u)), b.UToF(headDim))))
        let freq = b.Exp2F(expArg)
        let angle = b.MulF(posF, freq)
        let c = b.CosF(angle)
        let s = b.SinF(angle)

        let rowDim = b.MulU(nHeads, headDim)
        let baseIdx = b.AddU(b.MulU(seqIdx, rowDim), b.MulU(headIdx, headDim))
        let i0 = b.AddU(baseIdx, pairIdx)
        let i1 = b.AddU(i0, halfDim)
        let x0 = b.LoadBufF32(1, i0)
        let x1 = b.LoadBufF32(1, i1)
        b.StoreBufF32(2, i0, b.SubF(b.MulF(x0, c), b.MulF(x1, s)))
        b.StoreBufF32(2, i1, b.AddF(b.MulF(x0, s), b.MulF(x1, c))))
    b.Build()

/// Numerically stable row-wise Softmax: Y[row, i] = exp(X[row, i] - max) / sum(exp(X[row] - max)).
/// Local size: (64, 1, 1), dispatch: (numRows, 1, 1).
/// Bindings: 0=params(u32[1]: rowLen), 1=X(f32), 2=Y(f32).
let softmax () : Kernel =
    let b = ComputeBuilder("ml_softmax", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "X")
    b.AddBuffer(2, Scalar F32, "Y")
    let scratch = b.AllocSharedBytes(64 * 4)

    let rowLen = b.LoadBufU32(0, b.ConstU 0u)
    let row = b.WorkgroupX()
    let tid = b.WorkitemX()
    let rowBase = b.MulU(row, rowLen)

    let localMax = b.Local(Scalar F32, b.ConstF -1e30f)
    b.ForRangeU(tid, rowLen, b.ConstU 64u, fun i ->
        let x = b.LoadBufF32(1, b.AddU(rowBase, i))
        b.StoreLocal(localMax, b.MaxF(b.LoadLocal(Scalar F32, localMax), x)))
    let rowMax = workgroupReduceMaxF32 b 64 scratch tid (b.LoadLocal(Scalar F32, localMax))

    let localSum = b.Local(Scalar F32, b.ConstF 0.0f)
    b.ForRangeU(tid, rowLen, b.ConstU 64u, fun i ->
        let x = b.LoadBufF32(1, b.AddU(rowBase, i))
        let e = b.ExpF(b.SubF(x, rowMax))
        b.StoreBufF32(2, b.AddU(rowBase, i), e)
        b.StoreLocal(localSum, b.AddF(b.LoadLocal(Scalar F32, localSum), e)))
    let rowSum = workgroupReduceAddF32 b 64 scratch tid (b.LoadLocal(Scalar F32, localSum))
    let invSum = b.DivF(b.ConstF 1.0f, rowSum)

    b.ForRangeU(tid, rowLen, b.ConstU 64u, fun i ->
        let e = b.LoadBufF32(2, b.AddU(rowBase, i))
        b.StoreBufF32(2, b.AddU(rowBase, i), b.MulF(e, invSum)))
    b.Build()

/// SiLU activation: Y[i] = X[i] / (1 + exp(-X[i])).
/// Local size: (64, 1, 1), dispatch: ((count + 63) / 64, 1, 1).
/// Bindings: 0=params(u32[1]: count), 1=X(f32), 2=Y(f32).
let silu () : Kernel =
    let b = ComputeBuilder("ml_silu", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "X")
    b.AddBuffer(2, Scalar F32, "Y")
    let count = b.LoadBufU32(0, b.ConstU 0u)
    let gid = b.GlobalX()
    b.IfThen(b.LtU(gid, count), fun () ->
        let x = b.LoadBufF32(1, gid)
        let denom = b.AddF(b.ConstF 1.0f, b.ExpF(b.NegF(x)))
        b.StoreBufF32(2, gid, b.DivF(x, denom)))
    b.Build()

/// Fused SwiGLU: Y[i] = silu(Gate[i]) * Up[i].
/// Local size: (64, 1, 1), dispatch: ((count + 63) / 64, 1, 1).
/// Bindings: 0=params(u32[1]: count), 1=Gate(f32), 2=Up(f32), 3=Y(f32).
let swiglu () : Kernel =
    let b = ComputeBuilder("ml_swiglu", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "Gate")
    b.AddBuffer(2, Scalar F32, "Up")
    b.AddBuffer(3, Scalar F32, "Y")
    let count = b.LoadBufU32(0, b.ConstU 0u)
    let gid = b.GlobalX()
    b.IfThen(b.LtU(gid, count), fun () ->
        let g = b.LoadBufF32(1, gid)
        let u = b.LoadBufF32(2, gid)
        let s = b.DivF(g, b.AddF(b.ConstF 1.0f, b.ExpF(b.NegF(g))))
        b.StoreBufF32(3, gid, b.MulF(s, u)))
    b.Build()

/// GeLU (tanh approximation): Y[i] = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
/// Local size: (64, 1, 1), dispatch: ((count + 63) / 64, 1, 1).
/// Bindings: 0=params(u32[1]: count), 1=X(f32), 2=Y(f32).
let gelu () : Kernel =
    let b = ComputeBuilder("ml_gelu", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "X")
    b.AddBuffer(2, Scalar F32, "Y")
    let count = b.LoadBufU32(0, b.ConstU 0u)
    let gid = b.GlobalX()
    b.IfThen(b.LtU(gid, count), fun () ->
        let x = b.LoadBufF32(1, gid)
        let x3 = b.MulF(b.MulF(x, x), x)
        let inner = b.MulF(b.ConstF 0.7978845608f, b.AddF(x, b.MulF(b.ConstF 0.044715f, x3)))
        let t = b.TanhF(inner)
        let y = b.MulF(b.MulF(b.ConstF 0.5f, x), b.AddF(b.ConstF 1.0f, t))
        b.StoreBufF32(2, gid, y))
    b.Build()

/// Elementwise multiply: C[i] = A[i] * B[i].
let elemMul () : Kernel =
    let b = ComputeBuilder("ml_elem_mul", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "A")
    b.AddBuffer(2, Scalar F32, "B")
    b.AddBuffer(3, Scalar F32, "C")
    let count = b.LoadBufU32(0, b.ConstU 0u)
    let gid = b.GlobalX()
    b.IfThen(b.LtU(gid, count), fun () ->
        b.StoreBufF32(3, gid, b.MulF(b.LoadBufF32(1, gid), b.LoadBufF32(2, gid))))
    b.Build()

/// Residual add: C[i] = A[i] + B[i].
let residualAdd () : Kernel =
    let b = ComputeBuilder("ml_residual_add", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "A")
    b.AddBuffer(2, Scalar F32, "B")
    b.AddBuffer(3, Scalar F32, "C")
    let count = b.LoadBufU32(0, b.ConstU 0u)
    let gid = b.GlobalX()
    b.IfThen(b.LtU(gid, count), fun () ->
        b.StoreBufF32(3, gid, b.AddF(b.LoadBufF32(1, gid), b.LoadBufF32(2, gid))))
    b.Build()

/// Append new K and V tokens into the persistent KV cache at row `startPos`.
/// Local size: (64, 1, 1), dispatch: (((seqLen * kvDim) + 63) / 64, 1, 1).
/// Bindings: 0=params(u32[3]: seqLen, kvDim, startPos), 1=K_new, 2=V_new, 3=K_cache, 4=V_cache.
let kvCacheAppend () : Kernel =
    let b = ComputeBuilder("ml_kv_cache_append", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "K_new")
    b.AddBuffer(2, Scalar F32, "V_new")
    b.AddBuffer(3, Scalar F32, "K_cache")
    b.AddBuffer(4, Scalar F32, "V_cache")

    let seqLen = b.LoadBufU32(0, b.ConstU 0u)
    let kvDim = b.LoadBufU32(0, b.ConstU 1u)
    let startPos = b.LoadBufU32(0, b.ConstU 2u)
    let total = b.MulU(seqLen, kvDim)
    let gid = b.GlobalX()

    b.IfThen(b.LtU(gid, total), fun () ->
        let dstOff = b.AddU(b.MulU(startPos, kvDim), gid)
        b.StoreBufF32(3, dstOff, b.LoadBufF32(1, gid))
        b.StoreBufF32(4, dstOff, b.LoadBufF32(2, gid)))
    b.Build()

/// Tiled Causal Scaled Dot-Product Attention (FlashAttention-style online softmax!).
/// Never materializes the [qLen, kvLen] attention score matrix in global memory.
/// Supports GQA (nHeads >= nKvHeads), arbitrary headDim <= 256, and both prefill & decode.
/// Local size: (64, 1, 1), dispatch: (nHeads, qLen, 1).
/// Bindings: 0=params(u32[7]: qLen, kvLen, startPos, nHeads, nKvHeads, headDim, scaleBits),
///           1=Q(f32), 2=K_cache(f32), 3=V_cache(f32), 4=O(f32).
let causalAttention () : Kernel =
    let tileK = 16u
    let maxHeadDim = 256
    let b = ComputeBuilder("ml_causal_flash_attention", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "Q")
    b.AddBuffer(2, Scalar F32, "K_cache")
    b.AddBuffer(3, Scalar F32, "V_cache")
    b.AddBuffer(4, Scalar F32, "O")

    let sQ = b.AllocSharedBytes(maxHeadDim * 4)
    let sOut = b.AllocSharedBytes(maxHeadDim * 4)
    let sScores = b.AllocSharedBytes(int tileK * 4)
    let sScratch = b.AllocSharedBytes(64 * 4)

    let kvLen = b.LoadBufU32(0, b.ConstU 1u)
    let startPos = b.LoadBufU32(0, b.ConstU 2u)
    let nHeads = b.LoadBufU32(0, b.ConstU 3u)
    let nKvHeads = b.LoadBufU32(0, b.ConstU 4u)
    let headDim = b.LoadBufU32(0, b.ConstU 5u)
    let scale = b.BitcastU2F(b.LoadBufU32(0, b.ConstU 6u))

    let head = b.WorkgroupX()
    let qIdx = b.WorkgroupY()
    let tid = b.WorkitemX()
    let qAbsPos = b.AddU(startPos, qIdx)

    let headsPerKv = b.DivU(nHeads, nKvHeads)
    let kvHead = b.DivU(head, headsPerKv)
    let qRowDim = b.MulU(nHeads, headDim)
    let kvRowDim = b.MulU(nKvHeads, headDim)
    let qBase = b.AddU(b.MulU(qIdx, qRowDim), b.MulU(head, headDim))
    let kvHeadOff = b.MulU(kvHead, headDim)

    // Load Q[qIdx, head, :] into shared memory and zero sOut[:]
    b.ForRangeU(tid, headDim, b.ConstU 64u, fun d ->
        b.StoreSharedF32(sQ, d, b.LoadBufF32(1, b.AddU(qBase, d)))
        b.StoreSharedF32(sOut, d, b.ConstF 0.0f))
    b.WorkgroupBarrier()

    // Online softmax running statistics: m_i (max logit) and l_i (normalizer)
    let mSlot = b.Local(Scalar F32, b.ConstF -1e30f)
    let lSlot = b.Local(Scalar F32, b.ConstF 0.0f)

    // Tile across K/V sequence in blocks of tileK = 16 (FlashAttention online softmax)
    b.ForRangeU(b.ConstU 0u, kvLen, b.ConstU tileK, fun tileStart ->
        let tileEnd = b.MinU(b.AddU(tileStart, b.ConstU tileK), kvLen)
        let tileCount = b.SubU(tileEnd, tileStart)

        // 1. Compute causal-masked scores sScores[0..tileCount-1]
        b.ForRangeU(b.ConstU 0u, tileCount, b.ConstU 1u, fun j ->
            let kPos = b.AddU(tileStart, j)
            let partial = b.Local(Scalar F32, b.ConstF 0.0f)
            b.IfThen(b.LeU(kPos, qAbsPos), fun () ->
                let kBase = b.AddU(b.MulU(kPos, kvRowDim), kvHeadOff)
                b.ForRangeU(tid, headDim, b.ConstU 64u, fun d ->
                    let vq = b.LoadSharedF32(sQ, d)
                    let vk = b.LoadBufF32(2, b.AddU(kBase, d))
                    b.StoreLocal(partial, b.AddF(b.LoadLocal(Scalar F32, partial), b.MulF(vq, vk)))))
            let dotVal = workgroupReduceAddF32 b 64 sScratch tid (b.LoadLocal(Scalar F32, partial))
            b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
                let score = b.Select(Scalar F32, b.LeU(kPos, qAbsPos), b.MulF(dotVal, scale), b.ConstF -1e30f)
                b.StoreSharedF32(sScores, j, score)))
        b.WorkgroupBarrier()

        // 2. Online softmax statistics update for this tile
        let mOld = b.LoadLocal(Scalar F32, mSlot)
        let lOld = b.LoadLocal(Scalar F32, lSlot)
        let mNewSlot = b.Local(Scalar F32, mOld)
        b.ForRangeU(b.ConstU 0u, tileCount, b.ConstU 1u, fun j ->
            let sc = b.LoadSharedF32(sScores, j)
            b.StoreLocal(mNewSlot, b.MaxF(b.LoadLocal(Scalar F32, mNewSlot), sc)))
        let mNew = b.LoadLocal(Scalar F32, mNewSlot)
        let alpha = b.Select(Scalar F32, b.GtF(lOld, b.ConstF 0.0f), b.ExpF(b.SubF(mOld, mNew)), b.ConstF 0.0f)

        let lTileSlot = b.Local(Scalar F32, b.ConstF 0.0f)
        b.ForRangeU(b.ConstU 0u, tileCount, b.ConstU 1u, fun j ->
            let kPos = b.AddU(tileStart, j)
            b.IfThen(b.LeU(kPos, qAbsPos), fun () ->
                let sc = b.LoadSharedF32(sScores, j)
                let pj = b.ExpF(b.SubF(sc, mNew))
                b.StoreLocal(lTileSlot, b.AddF(b.LoadLocal(Scalar F32, lTileSlot), pj))))
        let lNew = b.AddF(b.MulF(alpha, lOld), b.LoadLocal(Scalar F32, lTileSlot))

        // 3. Rescale running sOut and accumulate weighted V tile
        b.ForRangeU(tid, headDim, b.ConstU 64u, fun d ->
            let oAcc = b.Local(Scalar F32, b.MulF(b.LoadSharedF32(sOut, d), alpha))
            b.ForRangeU(b.ConstU 0u, tileCount, b.ConstU 1u, fun j ->
                let kPos = b.AddU(tileStart, j)
                b.IfThen(b.LeU(kPos, qAbsPos), fun () ->
                    let sc = b.LoadSharedF32(sScores, j)
                    let pj = b.ExpF(b.SubF(sc, mNew))
                    let vBase = b.AddU(b.MulU(kPos, kvRowDim), kvHeadOff)
                    let vv = b.LoadBufF32(3, b.AddU(vBase, d))
                    b.StoreLocal(oAcc, b.AddF(b.LoadLocal(Scalar F32, oAcc), b.MulF(pj, vv)))))
            b.StoreSharedF32(sOut, d, b.LoadLocal(Scalar F32, oAcc)))

        b.StoreLocal(mSlot, mNew)
        b.StoreLocal(lSlot, lNew)
        b.WorkgroupBarrier())

    // 4. Finalize O = sOut / l_i
    let lFinal = b.LoadLocal(Scalar F32, lSlot)
    let invL = b.Select(Scalar F32, b.GtF(lFinal, b.ConstF 0.0f), b.DivF(b.ConstF 1.0f, lFinal), b.ConstF 0.0f)
    b.ForRangeU(tid, headDim, b.ConstU 64u, fun d ->
        b.StoreBufF32(4, b.AddU(qBase, d), b.MulF(b.LoadSharedF32(sOut, d), invL)))
    b.Build()

/// Token embedding table lookup: Out[s, d] = Table[Tokens[s], d].
/// Local size: (64, 1, 1), dispatch: (((seqLen * hiddenDim) + 63) / 64, 1, 1).
/// Bindings: 0=params(u32[2]: seqLen, hiddenDim), 1=Tokens(u32), 2=Table(f32), 3=Out(f32).
let embeddingLookup () : Kernel =
    let b = ComputeBuilder("ml_embedding_lookup", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar U32, "Tokens")
    b.AddBuffer(2, Scalar F32, "Table")
    b.AddBuffer(3, Scalar F32, "Out")

    let seqLen = b.LoadBufU32(0, b.ConstU 0u)
    let hiddenDim = b.LoadBufU32(0, b.ConstU 1u)
    let total = b.MulU(seqLen, hiddenDim)
    let gid = b.GlobalX()

    b.IfThen(b.LtU(gid, total), fun () ->
        let s = b.DivU(gid, hiddenDim)
        let d = b.RemU(gid, hiddenDim)
        let tok = b.LoadBufU32(1, s)
        let v = b.LoadBufF32(2, b.AddU(b.MulU(tok, hiddenDim), d))
        b.StoreBufF32(3, gid, v))
    b.Build()

/// Parallel ArgMax over a 1D f32 logits array of length `count`.
/// Writes out[0] = bestIdx (u32), out[1] = bitcast_f2u(bestVal).
/// Local size: (64, 1, 1), dispatch: (1, 1, 1).
/// Bindings: 0=params(u32[2]: count, offsetElem), 1=Logits(f32), 2=Out(u32).
let argMax () : Kernel =
    let b = ComputeBuilder("ml_argmax", (64, 1, 1))
    b.AddBuffer(0, Scalar U32, "params")
    b.AddBuffer(1, Scalar F32, "Logits")
    b.AddBuffer(2, Scalar U32, "Out")
    let sVal = b.AllocSharedBytes(64 * 4)
    let sIdx = b.AllocSharedBytes(64 * 4)

    let count = b.LoadBufU32(0, b.ConstU 0u)
    let offElem = b.LoadBufU32(0, b.ConstU 1u)
    let tid = b.WorkitemX()

    let bestV = b.Local(Scalar F32, b.ConstF -1e38f)
    let bestI = b.Local(Scalar U32, b.ConstU 0u)
    b.ForRangeU(tid, count, b.ConstU 64u, fun i ->
        let v = b.LoadBufF32(1, b.AddU(offElem, i))
        b.IfThen(b.GtF(v, b.LoadLocal(Scalar F32, bestV)), fun () ->
            b.StoreLocal(bestV, v)
            b.StoreLocal(bestI, i)))

    b.StoreSharedF32(sVal, tid, b.LoadLocal(Scalar F32, bestV))
    b.StoreSharedU32(sIdx, tid, b.LoadLocal(Scalar U32, bestI))
    b.WorkgroupBarrier()

    // Deterministic tree reduction (ties broken by lowest index)
    let strideSlot = b.Local(Scalar U32, b.ConstU 32u)
    b.Loop(fun () ->
        let st = b.LoadLocal(Scalar U32, strideSlot)
        b.IfThen(b.EqU(st, b.ConstU 0u), fun () -> b.Break())
        b.IfThen(b.LtU(tid, st), fun () ->
            let other = b.AddU(tid, st)
            let vA = b.LoadSharedF32(sVal, tid)
            let iA = b.LoadSharedU32(sIdx, tid)
            let vB = b.LoadSharedF32(sVal, other)
            let iB = b.LoadSharedU32(sIdx, other)
            let takeB = b.OrB(b.GtF(vB, vA), b.AndB(b.GeF(vB, vA), b.LtU(iB, iA)))
            b.IfThen(takeB, fun () ->
                b.StoreSharedF32(sVal, tid, vB)
                b.StoreSharedU32(sIdx, tid, iB)))
        b.WorkgroupBarrier()
        b.StoreLocal(strideSlot, b.ShrU(st, b.ConstU 1u)))

    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        b.StoreBufU32(2, b.ConstU 0u, b.LoadSharedU32(sIdx, b.ConstU 0u))
        b.StoreBufU32(2, b.ConstU 1u, b.BitcastF2U(b.LoadSharedF32(sVal, b.ConstU 0u))))
    b.Build()
