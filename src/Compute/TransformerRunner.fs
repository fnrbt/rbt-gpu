module Rbt.Gpu.Compute.TransformerRunner

// =============================================================================
// End-to-End Multi-Layer Llama-Architecture Transformer Inference Engine
// =============================================================================
// Runs a real multi-layer Llama Transformer (Embedding -> N x [RMSNorm -> QKV
// GEMM -> RoPE -> KV-Cache -> Tiled Causal FlashAttention -> O-Proj -> Residual
// -> RMSNorm -> SwiGLU Gate/Up/Down GEMM -> Residual] -> Final RMSNorm -> LM
// Head -> ArgMax) in BOTH FP32 and Q4_0 quantized weights on ANY IGpuDevice
// (CPU SoftwareDevice OR real Intel Arrow Lake VulkanDevice!).
//
// Zero-copy weight uploads via GpuTensor, pre-compiled compute pipelines, and
// single-command-buffer batched execution per forward step for peak throughput.
// 100% pure F# freestanding compatible (rbtc-safe).

open System
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Device
open Rbt.Gpu.Compute.GpuTensor

[<RequireQualifiedAccess>]
type WeightFormat =
    | FP32
    | Q4_0

type LlamaConfig = {
    VocabSize: int
    HiddenDim: int
    IntermediateDim: int
    NumLayers: int
    NumHeads: int
    NumKvHeads: int
    MaxSeqLen: int
    RopeTheta: float32
    RmsEps: float32
} with
    member c.HeadDim = c.HiddenDim / c.NumHeads
    member c.KvDim = c.NumKvHeads * (c.HiddenDim / c.NumHeads)

    /// Exact FLOPs (2 * MACs) for one forward step of `seqLen` tokens at `startPos`.
    member c.ForwardFlops(seqLen: int, startPos: int) : float =
        let s = float seqLen
        let d = float c.HiddenDim
        let ff = float c.IntermediateDim
        let kv = float c.KvDim
        let v = float c.VocabSize
        let avgKvLen = float startPos + 0.5 * (float seqLen + 1.0)
        // Per layer: Q(d*d) + K(d*kv) + V(d*kv) + O(d*d) + Gate(d*ff) + Up(d*ff) + Down(ff*d)
        let projFlops = 2.0 * s * (2.0 * d * d + 2.0 * d * kv + 3.0 * d * ff)
        // Attention: Q*K^T (2*s*avgKvLen*d) + P*V (2*s*avgKvLen*d)
        let attnFlops = 4.0 * s * avgKvLen * d
        // LM Head (only last token needed for logits, or all seqLen tokens)
        let lmHeadFlops = 2.0 * s * d * v
        float c.NumLayers * (projFlops + attnFlops) + lmHeadFlops

/// Deterministic host weights for a Llama Transformer (identical across devices).
type LlamaLayerHostWeights = {
    AttnNorm: float32[]   // [HiddenDim]
    Wq: float32[]         // [HiddenDim, HiddenDim]
    Wk: float32[]         // [KvDim, HiddenDim]
    Wv: float32[]         // [KvDim, HiddenDim]
    Wo: float32[]         // [HiddenDim, HiddenDim]
    FfnNorm: float32[]    // [HiddenDim]
    Wgate: float32[]      // [IntermediateDim, HiddenDim]
    Wup: float32[]        // [IntermediateDim, HiddenDim]
    Wdown: float32[]      // [HiddenDim, IntermediateDim]
}

type LlamaHostWeights = {
    Config: LlamaConfig
    TokenEmb: float32[]   // [VocabSize, HiddenDim]
    Layers: LlamaLayerHostWeights[]
    FinalNorm: float32[]  // [HiddenDim]
    LmHead: float32[]     // [VocabSize, HiddenDim]
}

module LlamaWeights =
    /// Deterministic xorshift32 PRNG (pure F#, identical on .NET 10 and rbtc).
    let private makeRng (seed: uint32) =
        let mutable st = if seed = 0u then 0x9E3779B9u else seed
        fun () ->
            st <- st ^^^ (st <<< 13)
            st <- st ^^^ (st >>> 17)
            st <- st ^^^ (st <<< 5)
            // Uniform in [-1.0f, 1.0f]
            (float32 (st &&& 0xFFFFFFu) / 8388608.0f) - 1.0f

    /// Generate deterministic, well-conditioned Xavier-scaled Llama weights.
    let createDeterministic (cfg: LlamaConfig) (seed: uint32) : LlamaHostWeights =
        let nextF = makeRng seed
        let makeMat rows cols =
            let scale = 1.0f / sqrt (float32 cols)
            Array.init (rows * cols) (fun _ -> nextF () * scale * 0.75f)
        let makeNorm dim =
            Array.init dim (fun _ -> 0.9f + nextF () * 0.1f)
        let d = cfg.HiddenDim
        let kv = cfg.KvDim
        let ff = cfg.IntermediateDim
        let embScale = 0.5f
        let tokenEmb = Array.init (cfg.VocabSize * d) (fun _ -> nextF () * embScale)
        let layers =
            Array.init cfg.NumLayers (fun _ ->
                { AttnNorm = makeNorm d
                  Wq = makeMat d d
                  Wk = makeMat kv d
                  Wv = makeMat kv d
                  Wo = makeMat d d
                  FfnNorm = makeNorm d
                  Wgate = makeMat ff d
                  Wup = makeMat ff d
                  Wdown = makeMat d ff })
        let finalNorm = makeNorm d
        let lmHead = makeMat cfg.VocabSize d
        { Config = cfg; TokenEmb = tokenEmb; Layers = layers; FinalNorm = finalNorm; LmHead = lmHead }

type private CompiledOp = {
    Layout: GpuBindGroupLayout
    Pipeline: GpuComputePipeline
    Shader: GpuShaderModule
}

type private LayerGpuState = {
    AttnNorm: GpuTensor
    Wq: GpuTensor
    Wk: GpuTensor
    Wv: GpuTensor
    Wo: GpuTensor
    FfnNorm: GpuTensor
    Wgate: GpuTensor
    Wup: GpuTensor
    Wdown: GpuTensor
    KCache: GpuTensor
    VCache: GpuTensor
}

type GenerationResult = {
    GeneratedTokens: int[]
    LastLogits: float32[]
    PrefillMs: float
    DecodeMs: float
    TotalMs: float
    TotalFlops: float
    GflopsPerSec: float
    MsPerToken: float
}

/// Persistent GPU-resident Llama Transformer engine bound to an IGpuDevice.
type LlamaRunner(dev: IGpuDevice, weights: LlamaHostWeights, weightFormat: WeightFormat) =
    let cfg = weights.Config
    let d = cfg.HiddenDim
    let kv = cfg.KvDim
    let ff = cfg.IntermediateDim
    let v = cfg.VocabSize
    let maxS = cfg.MaxSeqLen

    let ownedBuffers = ResizeArray<GpuBuffer>()
    let ownedBindGroups = ResizeArray<GpuBindGroup>()
    let ownedOps = ResizeArray<CompiledOp>()

    let trackTensor (t: GpuTensor) =
        ownedBuffers.Add(t.Buffer)
        t

    let compileOp (kernel: Kernel) (bindingReadOnly: bool[]) : CompiledOp =
        let sm =
            match dev.CreateShaderModule { Source = IrKernel kernel; Label = kernel.Name } with
            | Ok s -> s
            | Error e -> failwithf "LlamaRunner shader %s failed: %s" kernel.Name e
        let entries =
            Array.init bindingReadOnly.Length (fun i ->
                { Binding = uint32 i
                  Visibility = ShaderStage.Compute
                  Type = BindingType.StorageBuffer bindingReadOnly.[i] })
        let bgl = dev.CreateBindGroupLayout { Entries = entries; Label = kernel.Name + "_bgl" }
        let pipe =
            match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = kernel.Name + "_pipe" } with
            | Ok p -> p
            | Error e -> failwithf "LlamaRunner pipeline %s failed: %s" kernel.Name e
        let op = { Layout = bgl; Pipeline = pipe; Shader = sm }
        ownedOps.Add op
        op

    let makeParamBuf (values: uint32[]) (label: string) : GpuTensor =
        GpuTensor.uploadU32 dev [| values.Length |] values label |> trackTensor

    let uploadWeightMat (rows: int) (cols: int) (data: float32[]) (label: string) : GpuTensor =
        match weightFormat with
        | WeightFormat.FP32 -> GpuTensor.uploadF32 dev [| rows; cols |] data label |> trackTensor
        | WeightFormat.Q4_0 -> GpuTensor.uploadQ4_0 dev [| rows; cols |] data label |> trackTensor

    // Compile all ML compute pipelines once
    let opEmb     = compileOp (MlKernels.embeddingLookup ()) [| true; true; true; false |]
    let opRms     = compileOp (MlKernels.rmsNorm ())         [| true; true; true; false |]
    let opGemm    = compileOp (MlKernels.gemmFp32NT ())      [| true; true; true; false |]
    let opGemv    = compileOp (MlKernels.gemvFp32NT ())      [| true; true; true; false |]
    let opGemmQ4  = compileOp (MlKernels.gemmQ4_0 ())        [| true; true; true; false |]
    let opRope    = compileOp (MlKernels.rope ())            [| true; true; false |]
    let opKvApp   = compileOp (MlKernels.kvCacheAppend ())   [| true; true; true; false; false |]
    let opAttn    = compileOp (MlKernels.causalAttention ()) [| true; true; true; true; false |]
    let opSwiglu  = compileOp (MlKernels.swiglu ())          [| true; true; true; false |]
    let opResAdd  = compileOp (MlKernels.residualAdd ())     [| true; true; true; false |]
    let opArgMax  = compileOp (MlKernels.argMax ())          [| true; true; false |]

    // Upload weights once
    let tokenEmb = GpuTensor.uploadF32 dev [| v; d |] weights.TokenEmb "tok_emb" |> trackTensor
    let finalNorm = GpuTensor.uploadF32 dev [| d |] weights.FinalNorm "final_norm" |> trackTensor
    let lmHead = uploadWeightMat v d weights.LmHead "lm_head"

    let layers =
        Array.init cfg.NumLayers (fun li ->
            let lw = weights.Layers.[li]
            let pfx = "L" + string li + "_"
            { AttnNorm = GpuTensor.uploadF32 dev [| d |] lw.AttnNorm (pfx + "anorm") |> trackTensor
              Wq       = uploadWeightMat d d lw.Wq (pfx + "wq")
              Wk       = uploadWeightMat kv d lw.Wk (pfx + "wk")
              Wv       = uploadWeightMat kv d lw.Wv (pfx + "wv")
              Wo       = uploadWeightMat d d lw.Wo (pfx + "wo")
              FfnNorm  = GpuTensor.uploadF32 dev [| d |] lw.FfnNorm (pfx + "fnorm") |> trackTensor
              Wgate    = uploadWeightMat ff d lw.Wgate (pfx + "wgate")
              Wup      = uploadWeightMat ff d lw.Wup (pfx + "wup")
              Wdown    = uploadWeightMat d ff lw.Wdown (pfx + "wdown")
              KCache   = GpuTensor.alloc dev TensorDType.FP32 [| maxS; kv |] (pfx + "kcache") |> trackTensor
              VCache   = GpuTensor.alloc dev TensorDType.FP32 [| maxS; kv |] (pfx + "vcache") |> trackTensor })

    // Persistent activation scratch tensors (sized for MaxSeqLen, reused every step!)
    let tokBuf    = GpuTensor.alloc dev TensorDType.UINT32 [| maxS |] "tokens" |> trackTensor
    let bufX      = GpuTensor.alloc dev TensorDType.FP32 [| maxS; d |] "x" |> trackTensor
    let bufXNorm  = GpuTensor.alloc dev TensorDType.FP32 [| maxS; d |] "xnorm" |> trackTensor
    let bufQ      = GpuTensor.alloc dev TensorDType.FP32 [| maxS; d |] "q" |> trackTensor
    let bufK      = GpuTensor.alloc dev TensorDType.FP32 [| maxS; kv |] "k" |> trackTensor
    let bufV      = GpuTensor.alloc dev TensorDType.FP32 [| maxS; kv |] "v" |> trackTensor
    let bufAttn   = GpuTensor.alloc dev TensorDType.FP32 [| maxS; d |] "attn" |> trackTensor
    let bufProj   = GpuTensor.alloc dev TensorDType.FP32 [| maxS; d |] "proj" |> trackTensor
    let bufX2     = GpuTensor.alloc dev TensorDType.FP32 [| maxS; d |] "x2" |> trackTensor
    let bufGate   = GpuTensor.alloc dev TensorDType.FP32 [| maxS; ff |] "gate" |> trackTensor
    let bufUp     = GpuTensor.alloc dev TensorDType.FP32 [| maxS; ff |] "up" |> trackTensor
    let bufAct    = GpuTensor.alloc dev TensorDType.FP32 [| maxS; ff |] "act" |> trackTensor
    let bufLogits = GpuTensor.alloc dev TensorDType.FP32 [| maxS; v |] "logits" |> trackTensor
    let bufArgMax = GpuTensor.alloc dev TensorDType.UINT32 [| 2 |] "argmax" |> trackTensor

    // Reusable dynamic parameter buffers (updated once before single batched Submit per step!)
    let pEmb     = makeParamBuf [| 1u; uint32 d |] "p_emb"
    let pRms     = makeParamBuf [| uint32 d; singleToUInt32Bits cfg.RmsEps |] "p_rms"
    let pMatDD   = makeParamBuf [| 1u; uint32 d; uint32 d |] "p_dd"
    let pMatDKv  = makeParamBuf [| 1u; uint32 kv; uint32 d |] "p_dkv"
    let pMatDFf  = makeParamBuf [| 1u; uint32 ff; uint32 d |] "p_dff"
    let pMatFfD  = makeParamBuf [| 1u; uint32 d; uint32 ff |] "p_ffd"
    let pMatLm   = makeParamBuf [| 1u; uint32 v; uint32 d |] "p_lm"
    let pRopeQ   = makeParamBuf [| 1u; uint32 cfg.NumHeads; uint32 cfg.HeadDim; 0u; singleToUInt32Bits (mathFLog2 cfg.RopeTheta) |] "p_rq"
    let pRopeK   = makeParamBuf [| 1u; uint32 cfg.NumKvHeads; uint32 cfg.HeadDim; 0u; singleToUInt32Bits (mathFLog2 cfg.RopeTheta) |] "p_rk"
    let pKvApp   = makeParamBuf [| 1u; uint32 kv; 0u |] "p_kv"
    let pAttn    = makeParamBuf [| 1u; 1u; 0u; uint32 cfg.NumHeads; uint32 cfg.NumKvHeads; uint32 cfg.HeadDim; singleToUInt32Bits (1.0f / sqrt (float32 cfg.HeadDim)) |] "p_attn"
    let pElemD   = makeParamBuf [| uint32 d |] "p_ed"
    let pElemFf  = makeParamBuf [| uint32 ff |] "p_eff"
    let pArgMax  = makeParamBuf [| uint32 v; 0u |] "p_am"

    let mkBindGroup (op: CompiledOp) (tensors: GpuTensor[]) (label: string) : GpuBindGroup =
        let entries =
            Array.init tensors.Length (fun i ->
                { Binding = uint32 i; Resource = GpuTensor.asBinding tensors.[i] })
        let bg = dev.CreateBindGroup { Layout = op.Layout; Entries = entries; Label = label }
        ownedBindGroups.Add bg
        bg

    // Pre-build ALL BindGroups once (zero per-token descriptor allocation!)
    let bgEmb = mkBindGroup opEmb [| pEmb; tokBuf; tokenEmb; bufX |] "bg_emb"
    let bgRopeQ = mkBindGroup opRope [| pRopeQ; bufQ; bufQ |] "bg_rq"
    let bgRopeK = mkBindGroup opRope [| pRopeK; bufK; bufK |] "bg_rk"
    let bgRes1 = mkBindGroup opResAdd [| pElemD; bufX; bufProj; bufX2 |] "bg_r1"
    let bgSwiglu = mkBindGroup opSwiglu [| pElemFf; bufGate; bufUp; bufAct |] "bg_swi"
    let bgRes2 = mkBindGroup opResAdd [| pElemD; bufX2; bufProj; bufX |] "bg_r2"
    let bgFinalNorm = mkBindGroup opRms [| pRms; bufX; finalNorm; bufXNorm |] "bg_fnorm"
    let bgArgMax = mkBindGroup opArgMax [| pArgMax; bufLogits; bufArgMax |] "bg_am"

    let matOpFor (isDecode: bool) =
        match weightFormat with
        | WeightFormat.Q4_0 -> opGemmQ4
        | WeightFormat.FP32 -> if isDecode then opGemv else opGemm

    // Note: opGemm, opGemv, opGemmQ4 all share identical 4-binding layout (0=params, 1=A, 2=W, 3=C).
    // Create bind groups per pipeline layout cleanly!
    let matPrefillOp = matOpFor false
    let matDecodeOp = matOpFor true
    let shareMatLayout = (weightFormat = WeightFormat.Q4_0)

    let bgLmPrefill = mkBindGroup matPrefillOp [| pMatLm; bufXNorm; lmHead; bufLogits |] "bg_lm_p"
    let bgLmDecode =
        if shareMatLayout then bgLmPrefill
        else mkBindGroup matDecodeOp [| pMatLm; bufXNorm; lmHead; bufLogits |] "bg_lm_d"

    let layerBgs =
        Array.init cfg.NumLayers (fun li ->
            let lg = layers.[li]
            let pfx = "L" + string li + "_"
            let bgAN = mkBindGroup opRms [| pRms; bufX; lg.AttnNorm; bufXNorm |] (pfx + "an")
            let bgFN = mkBindGroup opRms [| pRms; bufX2; lg.FfnNorm; bufXNorm |] (pfx + "fn")
            let bgKv = mkBindGroup opKvApp [| pKvApp; bufK; bufV; lg.KCache; lg.VCache |] (pfx + "kv")
            let bgAt = mkBindGroup opAttn [| pAttn; bufQ; lg.KCache; lg.VCache; bufAttn |] (pfx + "at")
            let makeMatBgs (op: CompiledOp) (tag: string) =
                ( mkBindGroup op [| pMatDD;  bufXNorm; lg.Wq;    bufQ    |] (pfx + "q_" + tag),
                  mkBindGroup op [| pMatDKv; bufXNorm; lg.Wk;    bufK    |] (pfx + "k_" + tag),
                  mkBindGroup op [| pMatDKv; bufXNorm; lg.Wv;    bufV    |] (pfx + "v_" + tag),
                  mkBindGroup op [| pMatDD;  bufAttn;  lg.Wo;    bufProj |] (pfx + "o_" + tag),
                  mkBindGroup op [| pMatDFf; bufXNorm; lg.Wgate; bufGate |] (pfx + "g_" + tag),
                  mkBindGroup op [| pMatDFf; bufXNorm; lg.Wup;   bufUp   |] (pfx + "u_" + tag),
                  mkBindGroup op [| pMatFfD; bufAct;   lg.Wdown; bufProj |] (pfx + "d_" + tag) )
            let mp = makeMatBgs matPrefillOp "p"
            let md = if shareMatLayout then mp else makeMatBgs matDecodeOp "d"
            (bgAN, bgFN, bgKv, bgAt, mp, md))

    let writeU32s (t: GpuTensor) (vals: uint32[]) =
        dev.WriteBuffer(t.Buffer, uint64 t.ByteOffset, GpuTensor.uintsToBytes vals)

    /// Execute one batched forward step (prefill seqLen >= 1 OR decode seqLen = 1) at `startPos`.
    /// Returns (nextTokenId, lastTokenLogits[VocabSize]).
    member _.ForwardStep(tokens: int[], startPos: int) : int * float32[] =
        let seqLen = tokens.Length
        if seqLen <= 0 || startPos + seqLen > maxS then
            invalidArg "tokens" "sequence exceeds MaxSeqLen"
        let kvLen = startPos + seqLen
        let isDecode = (seqLen = 1)
        let log2ThetaBits = singleToUInt32Bits (mathFLog2 cfg.RopeTheta)
        let scaleBits = singleToUInt32Bits (1.0f / sqrt (float32 cfg.HeadDim))

        // Upload tokens & update parameter buffers
        writeU32s tokBuf (Array.init seqLen (fun i -> uint32 tokens.[i]))
        writeU32s pEmb    [| uint32 seqLen; uint32 d |]
        writeU32s pMatDD  [| uint32 seqLen; uint32 d; uint32 d |]
        writeU32s pMatDKv [| uint32 seqLen; uint32 kv; uint32 d |]
        writeU32s pMatDFf [| uint32 seqLen; uint32 ff; uint32 d |]
        writeU32s pMatFfD [| uint32 seqLen; uint32 d; uint32 ff |]
        writeU32s pMatLm  [| uint32 seqLen; uint32 v; uint32 d |]
        writeU32s pRopeQ  [| uint32 seqLen; uint32 cfg.NumHeads; uint32 cfg.HeadDim; uint32 startPos; log2ThetaBits |]
        writeU32s pRopeK  [| uint32 seqLen; uint32 cfg.NumKvHeads; uint32 cfg.HeadDim; uint32 startPos; log2ThetaBits |]
        writeU32s pKvApp  [| uint32 seqLen; uint32 kv; uint32 startPos |]
        writeU32s pAttn   [| uint32 seqLen; uint32 kvLen; uint32 startPos; uint32 cfg.NumHeads; uint32 cfg.NumKvHeads; uint32 cfg.HeadDim; scaleBits |]
        writeU32s pElemD  [| uint32 (seqLen * d) |]
        writeU32s pElemFf [| uint32 (seqLen * ff) |]
        writeU32s pArgMax [| uint32 v; uint32 ((seqLen - 1) * v) |]

        let matOp = if isDecode then matDecodeOp else matPrefillOp
        let dispatchMat (pass: IGpuComputePass) (bg: GpuBindGroup) (outCols: int) =
            pass.SetPipeline matOp.Pipeline
            pass.SetBindGroup(0u, bg)
            match weightFormat with
            | WeightFormat.Q4_0 ->
                pass.DispatchWorkgroups(uint32 outCols, uint32 seqLen, 1u)
            | WeightFormat.FP32 ->
                if isDecode then
                    pass.DispatchWorkgroups(uint32 outCols, uint32 seqLen, 1u)
                else
                    pass.DispatchWorkgroups(uint32 ((outCols + 15) / 16), uint32 ((seqLen + 15) / 16), 1u)

        let dispatch1D (pass: IGpuComputePass) (op: CompiledOp) (bg: GpuBindGroup) (count: int) =
            pass.SetPipeline op.Pipeline
            pass.SetBindGroup(0u, bg)
            pass.DispatchWorkgroups(uint32 ((count + 63) / 64), 1u, 1u)

        // Record entire multi-layer forward pass into ONE single command buffer!
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass("llama_forward")

        // 1. Embedding lookup
        dispatch1D pass opEmb bgEmb (seqLen * d)

        // 2. N Transformer layers
        for li = 0 to cfg.NumLayers - 1 do
            let (bgAN, bgFN, bgKv, bgAt, mp, md) = layerBgs.[li]
            let (bgQ, bgK, bgV, bgO, bgG, bgU, bgD) = if isDecode then md else mp

            // Pre-attention RMSNorm
            pass.SetPipeline opRms.Pipeline
            pass.SetBindGroup(0u, bgAN)
            pass.DispatchWorkgroups(uint32 seqLen, 1u, 1u)

            // Q, K, V projections
            dispatchMat pass bgQ d
            dispatchMat pass bgK kv
            dispatchMat pass bgV kv

            // RoPE on Q and K
            dispatch1D pass opRope bgRopeQ (seqLen * cfg.NumHeads * (cfg.HeadDim / 2))
            dispatch1D pass opRope bgRopeK (seqLen * cfg.NumKvHeads * (cfg.HeadDim / 2))

            // Append K, V to persistent KV cache
            dispatch1D pass opKvApp bgKv (seqLen * kv)

            // Tiled Causal FlashAttention SDPA
            pass.SetPipeline opAttn.Pipeline
            pass.SetBindGroup(0u, bgAt)
            pass.DispatchWorkgroups(uint32 cfg.NumHeads, uint32 seqLen, 1u)

            // Output projection + Residual Add
            dispatchMat pass bgO d
            dispatch1D pass opResAdd bgRes1 (seqLen * d)

            // Pre-FFN RMSNorm
            pass.SetPipeline opRms.Pipeline
            pass.SetBindGroup(0u, bgFN)
            pass.DispatchWorkgroups(uint32 seqLen, 1u, 1u)

            // SwiGLU FFN: Gate, Up -> SwiGLU -> Down -> Residual Add
            dispatchMat pass bgG ff
            dispatchMat pass bgU ff
            dispatch1D pass opSwiglu bgSwiglu (seqLen * ff)
            dispatchMat pass bgD d
            dispatch1D pass opResAdd bgRes2 (seqLen * d)

        // 3. Final RMSNorm
        pass.SetPipeline opRms.Pipeline
        pass.SetBindGroup(0u, bgFinalNorm)
        pass.DispatchWorkgroups(uint32 seqLen, 1u, 1u)

        // 4. LM Head projection -> Logits
        dispatchMat pass (if isDecode then bgLmDecode else bgLmPrefill) v

        // 5. GPU ArgMax over last token's logits
        pass.SetPipeline opArgMax.Pipeline
        pass.SetBindGroup(0u, bgArgMax)
        pass.DispatchWorkgroups(1u, 1u, 1u)

        pass.End()
        let fence = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(fence, 60_000_000_000UL)) then
            failwith "LlamaRunner: GPU forward step timed out"

        let amOut = GpuTensor.downloadU32 dev bufArgMax
        let nextTok = int amOut.[0]
        let logitBytes = Array.zeroCreate<byte> (v * 4)
        dev.ReadBuffer(bufLogits.Buffer, uint64 ((seqLen - 1) * v * 4), logitBytes)
        let lastLogits = GpuTensor.bytesToFloats logitBytes
        nextTok, lastLogits

    /// Run prompt prefill + `decodeSteps` autoregressive decode tokens, measuring FLOPS and latency.
    member this.Generate(promptTokens: int[], decodeSteps: int) : GenerationResult =
        let generated = Array.zeroCreate<int> (decodeSteps + 1)
        let mutable totalFlops = 0.0

        let t0 = getTimestamp ()
        let firstTok, firstLogits = this.ForwardStep(promptTokens, 0)
        let prefillNs = elapsedNs t0
        totalFlops <- totalFlops + cfg.ForwardFlops(promptTokens.Length, 0)
        generated.[0] <- firstTok

        let mutable curTok = firstTok
        let mutable lastLogits = firstLogits
        let mutable pos = promptTokens.Length

        let tDec = getTimestamp ()
        for step = 1 to decodeSteps do
            let nt, lg = this.ForwardStep([| curTok |], pos)
            totalFlops <- totalFlops + cfg.ForwardFlops(1, pos)
            generated.[step] <- nt
            curTok <- nt
            lastLogits <- lg
            pos <- pos + 1
        let decodeNs = elapsedNs tDec

        let prefillMs = float prefillNs / 1e6
        let decodeMs = float decodeNs / 1e6
        let totalMs = prefillMs + decodeMs
        let totalSec = max 1e-9 (totalMs / 1000.0)
        let gflops = (totalFlops / totalSec) / 1e9
        let msPerTok = if decodeSteps > 0 then decodeMs / float decodeSteps else prefillMs
        { GeneratedTokens = generated
          LastLogits = lastLogits
          PrefillMs = prefillMs
          DecodeMs = decodeMs
          TotalMs = totalMs
          TotalFlops = totalFlops
          GflopsPerSec = gflops
          MsPerToken = msPerTok }

    interface IDisposable with
        member _.Dispose() =
            for bg in ownedBindGroups do dev.DestroyBindGroup bg
            for op in ownedOps do
                dev.DestroyComputePipeline op.Pipeline
                dev.DestroyBindGroupLayout op.Layout
                dev.DestroyShaderModule op.Shader
            for buf in ownedBuffers do dev.DestroyBuffer buf
