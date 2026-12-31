module Gpu.ComputeMlTests

// =============================================================================
// Stream GPGPU-ML Verification Suite:
//  - Zero-copy GpuTensor views & FP16/BF16/Q4_0/Q8_0 codecs
//  - New Gpu.Ir primitives + IrBinary round-trip
//  - Hardware ISA lowering & emulation:
//      * NVIDIA SM80/SM89/SM120: HMMA.16816.F32 + SHFL.SYNC + LDS/STS + BAR.SYNC
//      * AMD RDNA2/3: v_wmma_f32_16x16x16_f16 + ds_swizzle_b32 + LDS + s_barrier
//      * Intel Gen12/Xe-LPG: dpas.8x8 + SLM + subgroup collectives
//  - Full Pure-F# ML Kernel Library differential oracle:
//      REAL Intel Arrow Lake Vulkan (/dev/dri/renderD128, vendor 0x8086 ONLY)
//      vs CPU SoftwareDevice reference
//  - End-to-End Multi-Layer Llama Transformer (FP32 + Q4_0) parity & live
//    Intel Arrow Lake GFLOPS + ms/token benchmark!
// =============================================================================

open System
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Vulkan
open Rbt.Gpu.Compute.GpuTensor
open Rbt.Gpu.Compute.ComputeIr
open Rbt.Gpu.Compute
open Rbt.Gpu.Compute.TransformerRunner

let private IntelVendorId = 0x8086u

/// Open ONLY Intel Arrow Lake Vulkan (vendor 0x8086, /dev/dri/renderD128).
/// Never touches NVIDIA (/dev/dri/renderD129).
let private withIntelVulkan (f: IGpuDevice -> Result<unit, string>) : Result<unit, string> =
    match VulkanDevice.createForVendor IntelVendorId with
    | Error e -> Error (sprintf "Intel Vulkan (0x8086) unavailable: %s" e)
    | Ok dev ->
        try
            if not (dev.DeviceName.Contains("Intel", StringComparison.OrdinalIgnoreCase)) then
                Error (sprintf "Refusing non-Intel Vulkan device: %s" dev.DeviceName)
            else
                f dev
        finally
            dev.Dispose()

let private withSoftware (f: IGpuDevice -> Result<unit, string>) : Result<unit, string> =
    match SoftwareDevice.create () with
    | Error e -> Error (sprintf "SoftwareDevice unavailable: %s" e)
    | Ok sw ->
        try f sw
        finally sw.Dispose()

let private withBothDevices (f: IGpuDevice -> IGpuDevice -> Result<unit, string>) : Result<unit, string> =
    withSoftware (fun sw -> withIntelVulkan (fun vk -> f sw vk))

let private maxAbsErr (a: float32[]) (b: float32[]) : float32 * int =
    let mutable m = 0.0f
    let mutable idx = -1
    for i = 0 to min a.Length b.Length - 1 do
        let d = abs (a.[i] - b.[i])
        if Single.IsNaN d || d > m then
            m <- if Single.IsNaN d then Single.PositiveInfinity else d
            idx <- i
    m, idx

let private detFloats (n: int) (seed: uint32) (scale: float32) : float32[] =
    let mutable s = if seed = 0u then 1u else seed
    Array.init n (fun _ ->
        s <- s ^^^ (s <<< 13)
        s <- s ^^^ (s >>> 17)
        s <- s ^^^ (s <<< 5)
        ((float32 (s &&& 0xFFFFu) / 32768.0f) - 1.0f) * scale)

/// Helper: dispatch a single compute kernel on `dev` with storage buffer bindings.
let private runCompute
    (dev: IGpuDevice)
    (kernel: Kernel)
    (bindings: (GpuTensor * bool)[])
    (gx: uint32, gy: uint32, gz: uint32) : Result<unit, string> =
    match dev.CreateShaderModule { Source = IrKernel kernel; Label = kernel.Name } with
    | Error e -> Error (sprintf "%s shader(%s): %s" dev.DeviceName kernel.Name e)
    | Ok sm ->
    let bgl = dev.CreateBindGroupLayout {
        Label = kernel.Name + "_bgl"
        Entries = Array.init bindings.Length (fun i ->
            { Binding = uint32 i; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer (snd bindings.[i]) })
    }
    match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = kernel.Name + "_pipe" } with
    | Error e ->
        dev.DestroyBindGroupLayout bgl
        dev.DestroyShaderModule sm
        Error (sprintf "%s pipeline(%s): %s" dev.DeviceName kernel.Name e)
    | Ok pipe ->
    let bg = dev.CreateBindGroup {
        Layout = bgl; Label = kernel.Name + "_bg"
        Entries = Array.init bindings.Length (fun i ->
            { Binding = uint32 i; Resource = GpuTensor.asBinding (fst bindings.[i]) })
    }
    try
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass(kernel.Name)
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.DispatchWorkgroups(gx, gy, gz)
        pass.End()
        let fence = dev.Submit [| enc.Finish() |]
        if not (dev.WaitFence(fence, 15_000_000_000UL)) then
            Error (sprintf "%s timeout in %s" dev.DeviceName kernel.Name)
        else Ok ()
    finally
        dev.DestroyBindGroup bg
        dev.DestroyComputePipeline pipe
        dev.DestroyBindGroupLayout bgl
        dev.DestroyShaderModule sm

// =============================================================================
// Group A: Zero-copy GpuTensor, IrBinary, Subgroup Collectives, Unpack & MMA
// =============================================================================

let private testGpuTensorZeroCopyAndQuant () : Result<unit, string> =
    withSoftware (fun sw ->
    let slab = GpuTensor.alloc sw TensorDType.FP32 [| 8; 16 |] "slab"
    let slice = GpuTensor.sliceDim0 slab 2 4
    let transposed = GpuTensor.transpose2D slice
    let reshaped = GpuTensor.reshape slice [| 2; 32 |]
    if slice.Buffer.Id <> slab.Buffer.Id || transposed.Buffer.Id <> slab.Buffer.Id || reshaped.Buffer.Id <> slab.Buffer.Id then
        Error "GpuTensor view broke zero-copy buffer sharing"
    elif slice.ByteOffset <> 2L * 16L * 4L then
        Error (sprintf "slice ByteOffset expected 128 got %d" slice.ByteOffset)
    elif GpuTensor.offsetOf transposed [| 5; 1 |] <> slice.ByteOffset + 1L * 16L * 4L + 5L * 4L then
        Error "transpose2D strided offset mismatch"
    elif GpuTensor.isContiguous transposed then
        Error "transpose2D should not be contiguous"
    elif not (GpuTensor.isContiguous reshaped) then
        Error "reshape should be contiguous"
    else
        // FP16 / BF16 / Q4_0 / Q8_0 round-trip
        let xs = detFloats 128 12345u 2.5f
        let f16Err, _ = maxAbsErr xs (GpuTensor.unpackF16 (GpuTensor.packF16 xs) xs.Length)
        let q8Err, _ = maxAbsErr xs (GpuTensor.dequantizeQ8_0 (GpuTensor.quantizeQ8_0 xs) xs.Length)
        let q4Bytes = GpuTensor.quantizeQ4_0 xs
        let q4Deq = GpuTensor.dequantizeQ4_0 q4Bytes xs.Length
        let q4Err, _ = maxAbsErr xs q4Deq
        if f16Err > 5e-3f then Error (sprintf "FP16 roundtrip err %g" f16Err)
        elif q8Err > 0.05f then Error (sprintf "Q8_0 roundtrip err %g" q8Err)
        elif q4Bytes.Length <> ((128 / 32 * 18 + 3) / 4) * 4 then Error "Q4_0 byte size wrong"
        elif q4Err > 0.4f then Error (sprintf "Q4_0 roundtrip err %g" q4Err)
        else Ok ())

let private testIrBinaryRoundTripGpgpuOps () : Result<unit, string> =
    let b = ComputeBuilder("gpgpu_ir_rt", (32, 1, 1))
    b.AddBuffer(0, Scalar U32, "inU")
    b.AddBuffer(1, Scalar F32, "outF")
    let sgId = b.SubgroupId()
    let sgLane = b.SubgroupLocalId()
    let sgSz = b.SubgroupSize()
    let u = b.LoadBufU32(0, b.AddU(sgId, sgLane))
    let f2h = b.UnpackHalf2x16(u)
    let pk = b.PackHalf2x16(f2h)
    let bf2 = b.UnpackBfloat2x16(pk)
    let i8 = b.UnpackInt8x4(u)
    let x0 = b.AddF(b.Extract(Scalar F32, bf2, 0), b.Extract(Scalar F32, i8, 0))
    let shuf = b.SubgroupShuffle(Scalar F32, ShuffleMode.Xor, x0, b.ConstU 1u)
    let sAdd = b.SubgroupAdd(Scalar F32, shuf)
    let sMax = b.SubgroupMax(Scalar F32, sAdd)
    let bcast = b.SubgroupBroadcast(Scalar F32, sMax, b.ConstU 0u)
    let mmaRes = b.MatrixMulAcc(Scalar F32, MmaPrecision.F16F32, { M = 1; N = 1; K = 2 }, u, pk, bcast)
    b.StoreBufF32(1, b.RemU(sgLane, sgSz), mmaRes)
    let k = b.Build()
    let enc = Gpu.IrBinary.encode k
    match Gpu.IrBinary.decode enc with
    | Error e -> Error (sprintf "IrBinary decode failed: %s" e)
    | Ok k2 ->
        if k2.Body.Instrs <> k.Body.Instrs then Error "IrBinary roundtrip instruction mismatch"
        else Ok ()

let private testSubgroupCollectivesVulkanVsSw () : Result<unit, string> =
    // Subgroup-size-agnostic test: workgroup of 32 lanes computes full workgroup sum & max
    // via SubgroupAdd/SubgroupMax + shared-mem cross-subgroup reduction, plus SubgroupShuffle(Xor 1) & Broadcast(0) within 8-lane quad!
    let b = ComputeBuilder("test_subgroup_collectives", (32, 1, 1))
    b.AddBuffer(0, Scalar F32, "inData")
    b.AddBuffer(1, Scalar F32, "outData")
    let sScratch = b.AllocSharedBytes(32 * 4)
    let tid = b.WorkitemX()
    let sgId = b.SubgroupId()
    let sgLane = b.SubgroupLocalId()
    let sgSz = b.SubgroupSize()
    let x = b.LoadBufF32(0, tid)

    // 1. SubgroupShuffle.Xor(x, 1): pairs (0<->1, 2<->3, ...) valid for any subgroup size >= 2!
    let shufXor1 = b.SubgroupShuffle(Scalar F32, ShuffleMode.Xor, x, b.ConstU 1u)
    b.StoreBufF32(1, tid, shufXor1)

    // 2. SubgroupAdd + cross-subgroup reduction = exact sum of all 32 lanes (SIMD 8/16/32 safe!)
    let sgSum = b.SubgroupAdd(Scalar F32, x)
    b.IfThen(b.LtU(tid, b.ConstU 4u), fun () -> b.StoreSharedF32(sScratch, tid, b.ConstF 0.0f))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(sgLane, b.ConstU 0u), fun () -> b.StoreSharedF32(sScratch, sgId, sgSum))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        let acc = b.Local(Scalar F32, b.ConstF 0.0f)
        b.ForRangeU(b.ConstU 0u, b.ConstU 4u, b.ConstU 1u, fun i ->
            b.StoreLocal(acc, b.AddF(b.LoadLocal(Scalar F32, acc), b.LoadSharedF32(sScratch, i))))
        b.StoreBufF32(1, b.ConstU 32u, b.LoadLocal(Scalar F32, acc)))
    b.WorkgroupBarrier()

    // 3. SubgroupMax + cross-subgroup reduction = exact max of all 32 lanes (SIMD 8/16/32 safe!)
    let sgMax = b.SubgroupMax(Scalar F32, x)
    b.IfThen(b.LtU(tid, b.ConstU 4u), fun () -> b.StoreSharedF32(sScratch, tid, b.ConstF -1e38f))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(sgLane, b.ConstU 0u), fun () -> b.StoreSharedF32(sScratch, sgId, sgMax))
    b.WorkgroupBarrier()
    b.IfThen(b.EqU(tid, b.ConstU 0u), fun () ->
        let acc = b.Local(Scalar F32, b.LoadSharedF32(sScratch, b.ConstU 0u))
        b.ForRangeU(b.ConstU 1u, b.ConstU 4u, b.ConstU 1u, fun i ->
            b.StoreLocal(acc, b.MaxF(b.LoadLocal(Scalar F32, acc), b.LoadSharedF32(sScratch, i))))
        b.StoreBufF32(1, b.ConstU 33u, b.LoadLocal(Scalar F32, acc)))

    // 4. SubgroupBroadcast from lane 0 (tested on lane 0..7 which are always in subgroup 0)
    let bc0 = b.SubgroupBroadcast(Scalar F32, x, b.ConstU 0u)
    b.IfThen(b.LtU(tid, b.ConstU 8u), fun () ->
        b.StoreBufF32(1, b.AddU(b.ConstU 34u, tid), bc0))

    let k = b.Build()
    let inp = Array.init 32 (fun i -> float32 (i + 1) * 0.5f - 4.0f)
    withBothDevices (fun sw vk ->
        let runOn (dev: IGpuDevice) =
            let tIn = GpuTensor.uploadF32 dev [| 32 |] inp "in"
            let tOut = GpuTensor.alloc dev TensorDType.FP32 [| 42 |] "out"
            match runCompute dev k [| (tIn, true); (tOut, false) |] (1u, 1u, 1u) with
            | Error e -> Error e
            | Ok () -> Ok (GpuTensor.downloadF32 dev tOut)
        match runOn sw, runOn vk with
        | Error e, _ | _, Error e -> Error e
        | Ok swOut, Ok vkOut ->
            let err, idx = maxAbsErr swOut vkOut
            if err > 1e-4f then
                Error (sprintf "subgroup mismatch at [%d]: sw=%g vk=%g (err=%g)" idx swOut.[idx] vkOut.[idx] err)
            else Ok ())

let private testLowPrecUnpackAndMmaVulkanVsSw () : Result<unit, string> =
    // Tests UnpackHalf2x16, PackHalf2x16, UnpackBfloat2x16, UnpackInt8x4, per-lane MMA, and cooperative 16x8x16 MMA!
    let b = ComputeBuilder("test_mma_16x8x16", (32, 1, 1))
    b.AddBuffer(0, Scalar U32, "aBuf")   // 32 lanes * 4 u32 = 128 u32 (16x16 fp16)
    b.AddBuffer(1, Scalar U32, "bBuf")   // 32 lanes * 2 u32 = 64 u32  (16x8 fp16)
    b.AddBuffer(2, Scalar F32, "cBuf")   // 32 lanes * 4 f32 = 128 f32 (16x8 f32)
    b.AddBuffer(3, Scalar F32, "dBuf")   // 32 lanes * 4 f32 = 128 f32 (16x8 f32)
    b.AddBuffer(4, Scalar F32, "miscOut") // 32 * 4 f32 (unpack & dp4a tests)
    let lane = b.WorkitemX()
    let aBase = b.MulU(lane, b.ConstU 4u)
    let aVec = b.Compose(Vec(U32, 4), [
        b.LoadBufU32(0, aBase)
        b.LoadBufU32(0, b.AddU(aBase, b.ConstU 1u))
        b.LoadBufU32(0, b.AddU(aBase, b.ConstU 2u))
        b.LoadBufU32(0, b.AddU(aBase, b.ConstU 3u))
    ])
    let bBase = b.MulU(lane, b.ConstU 2u)
    let bVec = b.Compose(Vec(U32, 2), [
        b.LoadBufU32(1, bBase)
        b.LoadBufU32(1, b.AddU(bBase, b.ConstU 1u))
    ])
    let cVec = b.Compose(Vec(F32, 4), [
        b.LoadBufF32(2, aBase)
        b.LoadBufF32(2, b.AddU(aBase, b.ConstU 1u))
        b.LoadBufF32(2, b.AddU(aBase, b.ConstU 2u))
        b.LoadBufF32(2, b.AddU(aBase, b.ConstU 3u))
    ])
    let dVec = b.MatrixMulAcc(Vec(F32, 4), MmaPrecision.F16F32, { M = 16; N = 8; K = 16 }, aVec, bVec, cVec)
    for j = 0 to 3 do
        b.StoreBufF32(3, b.AddU(aBase, b.ConstU(uint32 j)), b.Extract(Scalar F32, dVec, j))

    // Also test UnpackHalf2x16 + PackHalf2x16 + UnpackBfloat2x16 + UnpackInt8x4 + dp4a MMA
    let u0 = b.LoadBufU32(0, aBase)
    let u1 = b.LoadBufU32(1, bBase)
    let h2 = b.UnpackHalf2x16(u0)
    let pk = b.PackHalf2x16(h2)
    let h2b = b.UnpackHalf2x16(pk)
    let bf2 = b.UnpackBfloat2x16(u0)
    let i8 = b.UnpackInt8x4(u1)
    let dp4a = b.MatrixMulAcc(Scalar I32, MmaPrecision.Int8I32, { M = 1; N = 1; K = 4 }, u0, u1, b.ConstI 7)
    b.StoreBufF32(4, aBase, b.AddF(b.Extract(Scalar F32, h2b, 0), b.Extract(Scalar F32, h2b, 1)))
    b.StoreBufF32(4, b.AddU(aBase, b.ConstU 1u), b.AddF(b.Extract(Scalar F32, bf2, 0), b.Extract(Scalar F32, bf2, 1)))
    b.StoreBufF32(4, b.AddU(aBase, b.ConstU 2u), b.AddF(b.Extract(Scalar F32, i8, 0), b.Extract(Scalar F32, i8, 3)))
    b.StoreBufF32(4, b.AddU(aBase, b.ConstU 3u), b.IToF(dp4a))
    let k = b.Build()

    let packPair (x: float32) (y: float32) = uint32 (f32ToF16Bits x) ||| (uint32 (f32ToF16Bits y) <<< 16)
    let aF = detFloats (16 * 16) 77u 1.0f
    let bF = detFloats (16 * 8) 88u 1.0f
    let cF = detFloats (16 * 8) 99u 0.5f
    let aU = Array.init 128 (fun i -> packPair aF.[i * 2] aF.[i * 2 + 1])
    let bU = Array.init 64 (fun i -> packPair bF.[i * 2] bF.[i * 2 + 1])

    withBothDevices (fun sw vk ->
        let runOn (dev: IGpuDevice) =
            let tA = GpuTensor.uploadU32 dev [| 128 |] aU "a"
            let tB = GpuTensor.uploadU32 dev [| 64 |] bU "b"
            let tC = GpuTensor.uploadF32 dev [| 128 |] cF "c"
            let tD = GpuTensor.alloc dev TensorDType.FP32 [| 128 |] "d"
            let tM = GpuTensor.alloc dev TensorDType.FP32 [| 128 |] "misc"
            match runCompute dev k [| (tA, true); (tB, true); (tC, true); (tD, false); (tM, false) |] (1u, 1u, 1u) with
            | Error e -> Error e
            | Ok () -> Ok (GpuTensor.downloadF32 dev tD, GpuTensor.downloadF32 dev tM)
        match runOn sw, runOn vk with
        | Error e, _ | _, Error e -> Error e
        | Ok (swD, swM), Ok (vkD, vkM) ->
            let eD, iD = maxAbsErr swD vkD
            let eM, iM = maxAbsErr swM vkM
            if eD > 1e-4f then Error (sprintf "MMA 16x8x16 mismatch at [%d]: sw=%g vk=%g" iD swD.[iD] vkD.[iD])
            elif eM > 1e-4f then Error (sprintf "Unpack/dp4a mismatch at [%d]: sw=%g vk=%g" iM swM.[iM] vkM.[iM])
            else Ok ())

// =============================================================================
// Group B: Bare-Metal Hardware ISA Lowering & Emulation Tests
// =============================================================================

let private testHwNvidiaSassHmmaShflLdsBar () : Result<unit, string> =
    // Build a compute kernel using HMMA.16816.F32 + SHFL.SYNC (SubgroupAdd) + LDS/STS + BAR.SYNC!
    let b = ComputeBuilder("nv_tensor_shfl_lds", (32, 1, 1))
    b.AddBuffer(0, Scalar U32, "aBuf")
    b.AddBuffer(1, Scalar U32, "bBuf")
    b.AddBuffer(2, Scalar F32, "cBuf")
    b.AddBuffer(3, Scalar F32, "outD")
    b.AddBuffer(4, Scalar F32, "outReduce")
    let sMem = b.AllocSharedBytes(32 * 4)

    let lane = b.SubgroupLocalId()
    let aBase = b.MulU(lane, b.ConstU 4u)
    let aVec = b.Compose(Vec(U32, 4), [
        b.LoadBufU32(0, aBase)
        b.LoadBufU32(0, b.AddU(aBase, b.ConstU 1u))
        b.LoadBufU32(0, b.AddU(aBase, b.ConstU 2u))
        b.LoadBufU32(0, b.AddU(aBase, b.ConstU 3u))
    ])
    let bBase = b.MulU(lane, b.ConstU 2u)
    let bVec = b.Compose(Vec(U32, 2), [
        b.LoadBufU32(1, bBase)
        b.LoadBufU32(1, b.AddU(bBase, b.ConstU 1u))
    ])
    let cVec = b.Compose(Vec(F32, 4), [
        b.LoadBufF32(2, aBase)
        b.LoadBufF32(2, b.AddU(aBase, b.ConstU 1u))
        b.LoadBufF32(2, b.AddU(aBase, b.ConstU 2u))
        b.LoadBufF32(2, b.AddU(aBase, b.ConstU 3u))
    ])
    // 1. Tensor Core HMMA.16816.F32
    let dVec = b.MatrixMulAcc(Vec(F32, 4), MmaPrecision.F16F32, { M = 16; N = 8; K = 16 }, aVec, bVec, cVec)
    for j = 0 to 3 do
        b.StoreBufF32(3, b.AddU(aBase, b.ConstU(uint32 j)), b.Extract(Scalar F32, dVec, j))

    // 2. LDS/STS + BAR.SYNC + SHFL.SYNC (SubgroupAdd)
    let d0 = b.Extract(Scalar F32, dVec, 0)
    b.StoreSharedF32(sMem, lane, d0)
    b.WorkgroupBarrier()
    let revLane = b.SubU(b.ConstU 31u, lane)
    let swapped = b.LoadSharedF32(sMem, revLane)
    let warpSum = b.SubgroupAdd(Scalar F32, swapped)
    b.StoreBufF32(4, lane, warpSum)
    let k = b.Build()

    // Compile for SM80, SM89, and SM120 (Blackwell RTX 5090 ISA) and verify encode/decode + scoreboard!
    let mutable compiledOpt : Gpu.NvidiaSassBackend.CompiledSassKernel option = Option.None
    let mutable compileErr : string option = Option.None
    for arch in [ Gpu.Nvidia.SassTypes.Sm80; Gpu.Nvidia.SassTypes.Sm89; Gpu.Nvidia.SassTypes.Sm120 ] do
        if compileErr.IsNone then
            match Gpu.NvidiaSassBackend.compileKernel arch k with
            | Error e -> compileErr <- Some (sprintf "NVIDIA %A compile failed: %s" arch e)
            | Ok ck ->
                let hasHmma = ck.Insts |> Array.exists (fun i -> match i.Op with Gpu.Nvidia.SassTypes.Hmma _ -> true | _ -> false)
                let hasShfl = ck.Insts |> Array.exists (fun i -> match i.Op with Gpu.Nvidia.SassTypes.Shfl _ -> true | _ -> false)
                let hasLds  = ck.Insts |> Array.exists (fun i -> match i.Op with Gpu.Nvidia.SassTypes.Lds _ -> true | _ -> false)
                let hasSts  = ck.Insts |> Array.exists (fun i -> match i.Op with Gpu.Nvidia.SassTypes.Sts _ -> true | _ -> false)
                let hasBar  = ck.Insts |> Array.exists (fun i -> match i.Op with Gpu.Nvidia.SassTypes.BarSync _ -> true | _ -> false)
                if not (hasHmma && hasShfl && hasLds && hasSts && hasBar) then
                    compileErr <- Some (sprintf "NVIDIA %A missing expected ops (hmma=%b shfl=%b lds=%b sts=%b bar=%b)" arch hasHmma hasShfl hasLds hasSts hasBar)
                else
                    match Gpu.Nvidia.SassDecode.decodeProgram arch ck.Code with
                    | Error (idx, de) -> compileErr <- Some (sprintf "NVIDIA %A decode failed at %d: %A" arch idx de)
                    | Ok _ -> compiledOpt <- Some ck
    match compileErr with
    | Some e -> Error e
    | Option.None ->
    let ck = compiledOpt.Value
    // Execute encoded 128-bit SM120 SASS binary in SassEmu vs CPU SoftwareDevice!
    let packPair (x: float32) (y: float32) = uint32 (f32ToF16Bits x) ||| (uint32 (f32ToF16Bits y) <<< 16)
    let aF = detFloats (16 * 16) 101u 1.0f
    let bF = detFloats (16 * 8) 202u 1.0f
    let cF = detFloats (16 * 8) 303u 0.5f
    let aU = Array.init 128 (fun i -> packPair aF.[i * 2] aF.[i * 2 + 1])
    let bU = Array.init 64 (fun i -> packPair bF.[i * 2] bF.[i * 2 + 1])

    withSoftware (fun sw ->
    let swA = GpuTensor.uploadU32 sw [| 128 |] aU "a"
    let swB = GpuTensor.uploadU32 sw [| 64 |] bU "b"
    let swC = GpuTensor.uploadF32 sw [| 128 |] cF "c"
    let swD = GpuTensor.alloc sw TensorDType.FP32 [| 128 |] "d"
    let swR = GpuTensor.alloc sw TensorDType.FP32 [| 32 |] "r"
    match runCompute sw k [| (swA, true); (swB, true); (swC, true); (swD, false); (swR, false) |] (1u, 1u, 1u) with
    | Error e -> Error e
    | Ok () ->
    let expD = GpuTensor.downloadF32 sw swD
    let expR = GpuTensor.downloadF32 sw swR

    let bufA = GpuTensor.uintsToBytes aU
    let bufB = GpuTensor.uintsToBytes bU
    let bufC = GpuTensor.floatsToBytes cF
    let bufD = Array.zeroCreate<byte> (128 * 4)
    let bufR = Array.zeroCreate<byte> (32 * 4)
    let addrs = [| (0x10000UL, uint64 bufA.Length); (0x20000UL, uint64 bufB.Length); (0x30000UL, uint64 bufC.Length); (0x40000UL, uint64 bufD.Length); (0x50000UL, uint64 bufR.Length) |]
    let cb0 = Gpu.NvidiaSassBackend.buildConstBank0 ck.LocalSize (1, 1, 1) addrs
    let cfg : Gpu.Nvidia.SassEmu.CtaLaunchConfig = {
        Arch = ck.Target; LocalSize = ck.LocalSize; GridSize = (1, 1, 1)
        SharedBytes = ck.SharedBytes
        GlobalRegions = [|
            { BaseAddr = 0x10000UL; Data = bufA }
            { BaseAddr = 0x20000UL; Data = bufB }
            { BaseAddr = 0x30000UL; Data = bufC }
            { BaseAddr = 0x40000UL; Data = bufD }
            { BaseAddr = 0x50000UL; Data = bufR }
        |]
        ConstBanks = [| cb0 |]
        MaxStepsPerWarp = 50000
    }
    match Gpu.Nvidia.SassEmu.runGrid cfg ck.Code with
    | Gpu.Nvidia.SassEmu.EmuOk _ ->
        let gotD = GpuTensor.bytesToFloats bufD
        let gotR = GpuTensor.bytesToFloats bufR
        let eD, iD = maxAbsErr expD gotD
        let eR, iR = maxAbsErr expR gotR
        if eD > 1e-4f then Error (sprintf "SassEmu HMMA mismatch at [%d]: sw=%g sass=%g" iD expD.[iD] gotD.[iD])
        elif eR > 1e-4f then Error (sprintf "SassEmu SHFL+LDS mismatch at [%d]: sw=%g sass=%g" iR expR.[iR] gotR.[iR])
        else Ok ()
    | other -> Error (sprintf "SassEmu failed: %A" other))

let private testHwAmdRdnaWmmaSwizzleLdsBarrier () : Result<unit, string> =
    // 1. Test binary encode/decode + AmdEmu execution of v_wmma_f32_16x16x16_f16, ds_swizzle_b32, ds_write/read_b32, s_barrier!
    let insts = [|
        Gpu.AmdGcn3.Instr.DsWriteB32(0, 1, 0)              // LDS[v0] = v1
        Gpu.AmdGcn3.Instr.SBarrier                         // s_barrier
        Gpu.AmdGcn3.Instr.DsReadB32(2, 0, 0)               // v2 = LDS[v0]
        Gpu.AmdGcn3.Instr.DsSwizzleB32(3, 2, 0x841F)       // butterfly XOR 1: bitmode 0x8000 | (1<<10) | 0x1F
        Gpu.AmdGcn3.Instr.VWmmaF32_16x16x16_F16(24, 8, 16, 24) // v[24:31] = v[8:15] * v[16:23] + v[24:31]
        Gpu.AmdGcn3.Instr.SEndpgm
    |]
    let words = Gpu.AmdGcn3.encode insts
    let decoded = Gpu.AmdGcn3.decode words
    if decoded.Instrs <> insts then
        Error "AMD RDNA encode/decode round-trip mismatch"
    else
        let dis = Gpu.AmdGcn3.disassemble decoded
        if not (dis.Contains "v_wmma_f32_16x16x16_f16" && dis.Contains "ds_swizzle_b32" && dis.Contains "ds_read_b32" && dis.Contains "s_barrier") then
            Error (sprintf "AMD disasm missing expected mnemonics:\n%s" dis)
        else
            let w = Gpu.AmdEmu.initWave ()
            w.Exec <- 0xFFFFFFFFUL // Wave32 active mask (lanes 0..31)
            // Set up LDS write/read + butterfly swizzle + 16x16x16 identity-like FP16 matrices
            let oneF16 = uint32 (f32ToF16Bits 1.0f)
            let twoF16 = uint32 (f32ToF16Bits 2.0f)
            let pair11 = oneF16 ||| (oneF16 <<< 16)
            let pair22 = twoF16 ||| (twoF16 <<< 16)
            for lane = 0 to 31 do
                w.Vgpr.[lane, 0] <- uint32 (lane * 4)
                w.Vgpr.[lane, 1] <- uint32 (100 + lane)
                for k = 0 to 7 do
                    w.Vgpr.[lane, 8 + k] <- pair11  // A = all 1.0
                    w.Vgpr.[lane, 16 + k] <- pair22 // B = all 2.0
                    w.Vgpr.[lane, 24 + k] <- singleToUInt32Bits 0.5f // C = 0.5
            let mem = { Gpu.AmdEmu.Bytes = Array.zeroCreate 4096; Gpu.AmdEmu.Base = 0UL }
            match Gpu.AmdEmu.run w mem decoded 1000 with
            | Error e -> Error (sprintf "AmdEmu failed: %s" e)
            | Ok _ ->
                // Check ds_swizzle_b32 XOR 1: lane 0 got lane 1's value (101), lane 1 got lane 0's (100)
                if w.Vgpr.[0, 3] <> 101u || w.Vgpr.[1, 3] <> 100u then
                    Error (sprintf "AMD ds_swizzle_b32 mismatch: l0=%u l1=%u" w.Vgpr.[0, 3] w.Vgpr.[1, 3])
                else
                    // Check WMMA: dot(16 ones, 16 twos) + 0.5 = 32.5f
                    let got = uint32BitsToSingle w.Vgpr.[0, 24]
                    if abs (got - 32.5f) > 1e-4f then
                        Error (sprintf "AMD WMMA expected 32.5f got %g" got)
                    else
                        // 2. Verify Rdna.emitLlvmIr emits AMDGPU LLVM intrinsics for WMMA + ds.swizzle + s.barrier!
                        let b = ComputeBuilder("rdna3_wmma_test", (32, 1, 1))
                        b.AddBuffer(0, Scalar U32, "a")
                        b.AddBuffer(1, Scalar U32, "b")
                        b.AddBuffer(2, Scalar F32, "out")
                        let sLds = b.AllocSharedBytes(128)
                        let lid = b.WorkitemX()
                        let uA = b.LoadBufU32(0, lid)
                        let uB = b.LoadBufU32(1, lid)
                        let a4 = b.Compose(Vec(U32, 4), [ uA; uA; uA; uA ])
                        let b4 = b.Compose(Vec(U32, 4), [ uB; uB; uB; uB ])
                        let c4 = b.Compose(Vec(F32, 4), [ b.ConstF 0.0f; b.ConstF 0.0f; b.ConstF 0.0f; b.ConstF 0.0f ])
                        let mma = b.MatrixMulAcc(Vec(F32, 4), MmaPrecision.F16F32, { M = 16; N = 16; K = 16 }, a4, b4, c4)
                        let red = b.SubgroupAdd(Scalar F32, b.Extract(Scalar F32, mma, 0))
                        b.StoreSharedF32(sLds, lid, red)
                        b.WorkgroupBarrier()
                        b.StoreBufF32(2, lid, b.LoadSharedF32(sLds, lid))
                        match Gpu.Rdna.emitLlvmIr (b.Build()) with
                        | Error e -> Error (sprintf "Rdna.emitLlvmIr failed: %s" e)
                        | Ok irText ->
                            if not (irText.Contains "llvm.amdgcn.wmma.f32.16x16x16.f16" && irText.Contains "llvm.amdgcn.ds.swizzle" && irText.Contains "llvm.amdgcn.s.barrier") then
                                Error "RDNA LLVM IR missing wmma/ds.swizzle/s.barrier intrinsics"
                            else Ok ()

let private testHwIntelGen12DpasSlmSubgroup () : Result<unit, string> =
    // 1. Verify Gen12 dpas.8x8 binary encode/decode round-trip + Gen12Emu systolic execution!
    let dpas = Gpu.Intel.Gen12Types.Inst(
        Op = Gpu.Intel.Gen12Decode.Ops.DPAS,
        ExecSize = 8,
        DpasSDepth = 8,
        DpasRCount = 1,
        Dst  = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Grf, Nr = 20, Type = Gpu.Intel.Gen12Types.Ty.F),
        Src0 = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Grf, Nr = 10, Type = Gpu.Intel.Gen12Types.Ty.F),
        Src1 = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Grf, Nr = 12, Type = Gpu.Intel.Gen12Types.Ty.HF),
        Src2 = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Grf, Nr = 24, Type = Gpu.Intel.Gen12Types.Ty.HF))
    let (w0, w1) = Gpu.Intel.Gen12Encode.encodeInst dpas
    let errs = System.Collections.Generic.List<string>()
    let dec = Gpu.Intel.Gen12Decode.decodeInst Gpu.Intel.Gen12Types.gfx12 w0 w1 errs
    if errs.Count > 0 || dec.Op <> Gpu.Intel.Gen12Decode.Ops.DPAS || dec.DpasSDepth <> 8 || dec.DpasRCount <> 1 || dec.Dst.Nr <> 20 || dec.Src1.Nr <> 12 || dec.Src2.Nr <> 24 then
        Error (sprintf "Gen12 DPAS encode/decode mismatch (errs=%d, sdepth=%d, rcount=%d)" errs.Count dec.DpasSDepth dec.DpasRCount)
    else
        // Build tiny Gen12 program: DPAS + EOT send, execute in Gen12Emu!
        let eotMov = Gpu.Intel.Gen12Types.Inst(
            Op = Gpu.Intel.Gen12Decode.Ops.MOV, ExecSize = 8, NoMask = true,
            Dst = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Grf, Nr = 127, Type = Gpu.Intel.Gen12Types.Ty.UD, HStride = 1),
            Src0 = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Grf, Nr = 0, Type = Gpu.Intel.Gen12Types.Ty.UD, VStride = 8, Width = 8, HStride = 1))
        let eotSend = Gpu.Intel.Gen12Types.Inst(
            Op = Gpu.Intel.Gen12Decode.Ops.SEND, ExecSize = 8, NoMask = true, Eot = true,
            SendSfid = Gpu.Intel.Gen12Types.Sfid.ThreadSpawner, DescImm = 0x02000000u,
            Dst = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Arf, Nr = Gpu.Intel.Gen12Types.Arf.Null, Type = Gpu.Intel.Gen12Types.Ty.UD),
            Src0 = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Grf, Nr = 127, Type = Gpu.Intel.Gen12Types.Ty.UD),
            Src1 = Gpu.Intel.Gen12Types.Operand(File = Gpu.Intel.Gen12Types.File.Arf, Nr = Gpu.Intel.Gen12Types.Arf.Null, Type = Gpu.Intel.Gen12Types.Ty.UD))
        let sched = Gpu.Intel.Gen12Swsb.schedule [| dpas; eotMov; eotSend |]
        let codeBytes = Gpu.Intel.Gen12Encode.encodeProgramArray sched
        let mem = { new Gpu.Intel.Gen12Emu.IEuMemory with
            member _.Read(va, dst, off, len) =
                let start = int va
                if start >= 0 && start + len <= codeBytes.Length then
                    Array.blit codeBytes start dst off len
                    true
                else false
            member _.Write(_, _, _, _) = false }
        let state = Gpu.Intel.Gen12Emu.EuState(InstructionBase = 0UL, KernelStartOffset = 0UL, SimdWidth = 8, StrictSwsb = true)
        let grf = Array.zeroCreate<byte> (128 * 32)
        // Fill r10 (acc) = 1.0f, r12..r19 (src1 A) = 1.5f (fp16), r24 (src2 B, 8 u32s = 16 fp16s) = 2.0f
        let h15 = uint32 (f32ToF16Bits 1.5f)
        let h20 = uint32 (f32ToF16Bits 2.0f)
        let pairA = h15 ||| (h15 <<< 16)
        let pairB = h20 ||| (h20 <<< 16)
        for lane = 0 to 7 do
            writeU32LE grf (10 * 32 + lane * 4) (singleToUInt32Bits 1.0f)
            for k = 0 to 7 do
                writeU32LE grf ((12 + k) * 32 + lane * 4) pairA
            writeU32LE grf (24 * 32 + lane * 4) pairB
        let thInit : Gpu.Intel.Gen12Emu.EuThreadInit = { Grf = grf; ChannelMask = 0xFFu }
        let mutable finalR20 = 0.0f
        Gpu.Intel.Gen12Emu.grfHook <- Action<int, byte[]>(fun _ g ->
            finalR20 <- readF32LE g (20 * 32))
        let runRes =
            try Gpu.Intel.Gen12Emu.runThreadGroup mem state [| thInit |] 1000L
            finally Gpu.Intel.Gen12Emu.grfHook <- null
        match runRes with
        | Gpu.Intel.Gen12Emu.Completed _ ->
            // Expected: 1.0 + 16 * (1.5 * 2.0) = 49.0f across all 8 lanes!
            let got = finalR20
            if abs (got - 49.0f) > 1e-4f then
                Error (sprintf "Gen12Emu DPAS expected 49.0f got %g" got)
            else
                // 2. Verify IntelBackend compiles SLM + SubgroupAdd + MatrixMulAcc (dpas) cleanly!
                let b = ComputeBuilder("intel_dpas_slm_sg", (16, 1, 1))
                b.AddBuffer(0, Scalar U32, "a")
                b.AddBuffer(1, Scalar U32, "b")
                b.AddBuffer(2, Scalar F32, "out")
                let slm = b.AllocSharedBytes(64)
                let tid = b.WorkitemX()
                let va = b.LoadBufU32(0, tid)
                let vb = b.LoadBufU32(1, tid)
                let mm = b.MatrixMulAcc(Scalar F32, MmaPrecision.F16F32, { M = 8; N = 8; K = 8 }, va, vb, b.ConstF 0.0f)
                let s = b.SubgroupAdd(Scalar F32, mm)
                b.StoreSharedF32(slm, tid, s)
                b.WorkgroupBarrier()
                b.StoreBufF32(2, tid, b.LoadSharedF32(slm, tid))
                match Gpu.IntelBackend.compileKernel (b.Build()) with
                | Error e -> Error (sprintf "IntelBackend compile (DPAS+SLM+Subgroup) failed: %s" e)
                | Ok gk ->
                    let (insts, _, derrs) = Gpu.Intel.Gen12Decode.decodeProgram Gpu.Intel.Gen12Types.gfx12 gk.Code 0 gk.Code.Length false
                    let hasDpas = insts |> Array.exists (fun i -> i.Op = Gpu.Intel.Gen12Decode.Ops.DPAS)
                    if not derrs.IsEmpty || not hasDpas || gk.SharedBytes <> 64 || not gk.UsesBarrier then
                        Error (sprintf "IntelBackend DPAS/SLM check failed (hasDpas=%b, derrs=%d, shared=%d)" hasDpas derrs.Length gk.SharedBytes)
                    else Ok ()
        | other -> Error (sprintf "Gen12Emu DPAS run failed: %A" other)

// =============================================================================
// Group C: Pure-F# ML Kernel Library — Differential Parity (Intel Vulkan vs SW)
// =============================================================================

let private testMlGemmFp32VulkanVsSw () : Result<unit, string> =
    let M, N, K = 37, 45, 51 // non-multiples of 16 to prove tile bounds handling!
    let A = detFloats (M * K) 11u 1.0f
    let B = detFloats (K * N) 22u 1.0f
    let W = detFloats (N * K) 33u 1.0f
    let kNN = MlKernels.gemmFp32 ()
    let kNT = MlKernels.gemmFp32NT ()
    withBothDevices (fun sw vk ->
        let runPair (dev: IGpuDevice) =
            let p = GpuTensor.uploadU32 dev [| 3 |] [| uint32 M; uint32 N; uint32 K |] "p"
            let tA = GpuTensor.uploadF32 dev [| M; K |] A "A"
            let tB = GpuTensor.uploadF32 dev [| K; N |] B "B"
            let tW = GpuTensor.uploadF32 dev [| N; K |] W "W"
            let tC1 = GpuTensor.alloc dev TensorDType.FP32 [| M; N |] "C1"
            let tC2 = GpuTensor.alloc dev TensorDType.FP32 [| M; N |] "C2"
            let gx, gy = uint32 ((N + 15) / 16), uint32 ((M + 15) / 16)
            match runCompute dev kNN [| (p, true); (tA, true); (tB, true); (tC1, false) |] (gx, gy, 1u),
                  runCompute dev kNT [| (p, true); (tA, true); (tW, true); (tC2, false) |] (gx, gy, 1u) with
            | Error e, _ | _, Error e -> Error e
            | Ok (), Ok () -> Ok (GpuTensor.downloadF32 dev tC1, GpuTensor.downloadF32 dev tC2)
        match runPair sw, runPair vk with
        | Error e, _ | _, Error e -> Error e
        | Ok (s1, s2), Ok (v1, v2) ->
            let e1, i1 = maxAbsErr s1 v1
            let e2, i2 = maxAbsErr s2 v2
            if e1 > 1e-4f then Error (sprintf "GEMM FP32 NN err=%g at [%d]" e1 i1)
            elif e2 > 1e-4f then Error (sprintf "GEMM FP32 NT err=%g at [%d]" e2 i2)
            else Ok ())

let private testMlGemvFp32VulkanVsSw () : Result<unit, string> =
    let M, N, K = 1, 96, 128
    let A = detFloats (M * K) 41u 1.0f
    let W = detFloats (N * K) 42u 1.0f
    let k = MlKernels.gemvFp32NT ()
    withBothDevices (fun sw vk ->
        let runOn (dev: IGpuDevice) =
            let p = GpuTensor.uploadU32 dev [| 3 |] [| uint32 M; uint32 N; uint32 K |] "p"
            let tA = GpuTensor.uploadF32 dev [| M; K |] A "A"
            let tW = GpuTensor.uploadF32 dev [| N; K |] W "W"
            let tC = GpuTensor.alloc dev TensorDType.FP32 [| M; N |] "C"
            match runCompute dev k [| (p, true); (tA, true); (tW, true); (tC, false) |] (uint32 N, uint32 M, 1u) with
            | Error e -> Error e
            | Ok () -> Ok (GpuTensor.downloadF32 dev tC)
        match runOn sw, runOn vk with
        | Error e, _ | _, Error e -> Error e
        | Ok s, Ok v ->
            let e, i = maxAbsErr s v
            if e > 1e-4f then Error (sprintf "GEMV FP32 err=%g at [%d]" e i) else Ok ())

let private testMlGemmFp16Q4Q8VulkanVsSw () : Result<unit, string> =
    let M, N, K = 8, 32, 64
    let A = detFloats (M * K) 51u 0.8f
    let W = detFloats (N * K) 52u 0.8f
    let kF16 = MlKernels.gemmFp16NT ()
    let kQ4  = MlKernels.gemmQ4_0 ()
    let kQ8  = MlKernels.gemmQ8_0 ()
    withBothDevices (fun sw vk ->
        let runOn (dev: IGpuDevice) =
            let p = GpuTensor.uploadU32 dev [| 3 |] [| uint32 M; uint32 N; uint32 K |] "p"
            let tAf32 = GpuTensor.uploadF32 dev [| M; K |] A "Af32"
            let tAf16 = GpuTensor.uploadF16 dev [| M; K |] A "Af16"
            let tWf16 = GpuTensor.uploadF16 dev [| N; K |] W "Wf16"
            let tWq4  = GpuTensor.uploadQ4_0 dev [| N; K |] W "Wq4"
            let tWq8  = GpuTensor.uploadQ8_0 dev [| N; K |] W "Wq8"
            let tC16  = GpuTensor.alloc dev TensorDType.FP32 [| M; N |] "C16"
            let tCq4  = GpuTensor.alloc dev TensorDType.FP32 [| M; N |] "Cq4"
            let tCq8  = GpuTensor.alloc dev TensorDType.FP32 [| M; N |] "Cq8"
            let gx, gy = uint32 ((N + 15) / 16), uint32 ((M + 15) / 16)
            match runCompute dev kF16 [| (p, true); (tAf16, true); (tWf16, true); (tC16, false) |] (gx, gy, 1u),
                  runCompute dev kQ4  [| (p, true); (tAf32, true); (tWq4, true);  (tCq4, false) |] (uint32 N, uint32 M, 1u),
                  runCompute dev kQ8  [| (p, true); (tAf32, true); (tWq8, true);  (tCq8, false) |] (uint32 N, uint32 M, 1u) with
            | Error e, _, _ | _, Error e, _ | _, _, Error e -> Error e
            | Ok (), Ok (), Ok () -> Ok (GpuTensor.downloadF32 dev tC16, GpuTensor.downloadF32 dev tCq4, GpuTensor.downloadF32 dev tCq8)
        match runOn sw, runOn vk with
        | Error e, _ | _, Error e -> Error e
        | Ok (s16, sq4, sq8), Ok (v16, vq4, vq8) ->
            let e16, _ = maxAbsErr s16 v16
            let eq4, _ = maxAbsErr sq4 vq4
            let eq8, _ = maxAbsErr sq8 vq8
            if e16 > 1e-4f then Error (sprintf "GEMM FP16 Vulkan vs SW err=%g" e16)
            elif eq4 > 1e-4f then Error (sprintf "GEMM Q4_0 Vulkan vs SW err=%g" eq4)
            elif eq8 > 1e-4f then Error (sprintf "GEMM Q8_0 Vulkan vs SW err=%g" eq8)
            else Ok ())

let private testMlNormRopeSoftmaxActivationsVulkanVsSw () : Result<unit, string> =
    let rows, dim = 6, 128
    let X = detFloats (rows * dim) 61u 2.0f
    let Y = detFloats (rows * dim) 62u 2.0f
    let W = detFloats dim 63u 1.0f
    let kRms = MlKernels.rmsNorm ()
    let kRope = MlKernels.rope ()
    let kSm = MlKernels.softmax ()
    let kSilu = MlKernels.silu ()
    let kSwi = MlKernels.swiglu ()
    let kGelu = MlKernels.gelu ()
    let kMul = MlKernels.elemMul ()
    let kAdd = MlKernels.residualAdd ()
    withBothDevices (fun sw vk ->
        let runOn (dev: IGpuDevice) =
            let tX = GpuTensor.uploadF32 dev [| rows; dim |] X "X"
            let tY = GpuTensor.uploadF32 dev [| rows; dim |] Y "Y"
            let tW = GpuTensor.uploadF32 dev [| dim |] W "W"
            let mkOut n = GpuTensor.alloc dev TensorDType.FP32 [| rows * dim |] n
            let oRms, oRope, oSm, oSilu, oSwi, oGelu, oMul, oAdd =
                mkOut "oRms", mkOut "oRope", mkOut "oSm", mkOut "oSilu", mkOut "oSwi", mkOut "oGelu", mkOut "oMul", mkOut "oAdd"
            let pRms = GpuTensor.uploadU32 dev [| 2 |] [| uint32 dim; singleToUInt32Bits 1e-5f |] "pRms"
            let pRope = GpuTensor.uploadU32 dev [| 5 |] [| uint32 rows; 4u; 32u; 3u; singleToUInt32Bits (mathFLog2 10000.0f) |] "pRope"
            let pSm = GpuTensor.uploadU32 dev [| 1 |] [| uint32 dim |] "pSm"
            let pN = GpuTensor.uploadU32 dev [| 1 |] [| uint32 (rows * dim) |] "pN"
            let g1 = uint32 ((rows * dim + 63) / 64)
            let gRope = uint32 ((rows * 4 * 16 + 63) / 64)
            let steps = [
                runCompute dev kRms  [| (pRms, true); (tX, true); (tW, true); (oRms, false) |] (uint32 rows, 1u, 1u)
                runCompute dev kRope [| (pRope, true); (tX, true); (oRope, false) |] (gRope, 1u, 1u)
                runCompute dev kSm   [| (pSm, true); (tX, true); (oSm, false) |] (uint32 rows, 1u, 1u)
                runCompute dev kSilu [| (pN, true); (tX, true); (oSilu, false) |] (g1, 1u, 1u)
                runCompute dev kSwi  [| (pN, true); (tX, true); (tY, true); (oSwi, false) |] (g1, 1u, 1u)
                runCompute dev kGelu [| (pN, true); (tX, true); (oGelu, false) |] (g1, 1u, 1u)
                runCompute dev kMul  [| (pN, true); (tX, true); (tY, true); (oMul, false) |] (g1, 1u, 1u)
                runCompute dev kAdd  [| (pN, true); (tX, true); (tY, true); (oAdd, false) |] (g1, 1u, 1u)
            ]
            match steps |> List.tryPick (function Error e -> Some e | Ok () -> Option.None) with
            | Some e -> Error e
            | Option.None ->
                Ok [|
                    "RMSNorm", GpuTensor.downloadF32 dev oRms
                    "RoPE", GpuTensor.downloadF32 dev oRope
                    "Softmax", GpuTensor.downloadF32 dev oSm
                    "SiLU", GpuTensor.downloadF32 dev oSilu
                    "SwiGLU", GpuTensor.downloadF32 dev oSwi
                    "GeLU", GpuTensor.downloadF32 dev oGelu
                    "ElemMul", GpuTensor.downloadF32 dev oMul
                    "ResidualAdd", GpuTensor.downloadF32 dev oAdd
                |]
        match runOn sw, runOn vk with
        | Error e, _ | _, Error e -> Error e
        | Ok swArr, Ok vkArr ->
            let mutable err : string option = Option.None
            for i = 0 to swArr.Length - 1 do
                if err.IsNone then
                    let name, s = swArr.[i]
                    let _, v = vkArr.[i]
                    let e, idx = maxAbsErr s v
                    if e > 1e-4f then
                        err <- Some (sprintf "%s mismatch at [%d]: sw=%g vk=%g (err=%g)" name idx s.[idx] v.[idx] e)
            match err with Some e -> Error e | Option.None -> Ok ())

let private testMlCausalFlashAttentionKvCacheArgMaxVulkanVsSw () : Result<unit, string> =
    let qLen, startPos, nHeads, nKvHeads, headDim = 6, 14, 4, 2, 32
    let kvLen = startPos + qLen // 20 > tileK(16), exercises multi-tile online softmax rescaling!
    let maxSeq = 32
    let kvDim = nKvHeads * headDim
    let qData = detFloats (qLen * nHeads * headDim) 71u 1.0f
    let kHist = detFloats (startPos * kvDim) 72u 1.0f
    let vHist = detFloats (startPos * kvDim) 73u 1.0f
    let kNew  = detFloats (qLen * kvDim) 74u 1.0f
    let vNew  = detFloats (qLen * kvDim) 75u 1.0f
    let kApp  = MlKernels.kvCacheAppend ()
    let kAttn = MlKernels.causalAttention ()
    let kAm   = MlKernels.argMax ()
    let scaleBits = singleToUInt32Bits (1.0f / sqrt (float32 headDim))

    withBothDevices (fun sw vk ->
        let runOn (dev: IGpuDevice) =
            let tQ = GpuTensor.uploadF32 dev [| qLen; nHeads * headDim |] qData "Q"
            let tKNew = GpuTensor.uploadF32 dev [| qLen; kvDim |] kNew "Kn"
            let tVNew = GpuTensor.uploadF32 dev [| qLen; kvDim |] vNew "Vn"
            let tKCache = GpuTensor.alloc dev TensorDType.FP32 [| maxSeq; kvDim |] "Kc"
            let tVCache = GpuTensor.alloc dev TensorDType.FP32 [| maxSeq; kvDim |] "Vc"
            dev.WriteBuffer(tKCache.Buffer, 0UL, GpuTensor.floatsToBytes kHist)
            dev.WriteBuffer(tVCache.Buffer, 0UL, GpuTensor.floatsToBytes vHist)
            let tO = GpuTensor.alloc dev TensorDType.FP32 [| qLen; nHeads * headDim |] "O"
            let tAm = GpuTensor.alloc dev TensorDType.UINT32 [| 2 |] "Am"
            let pKv = GpuTensor.uploadU32 dev [| 3 |] [| uint32 qLen; uint32 kvDim; uint32 startPos |] "pKv"
            let pAt = GpuTensor.uploadU32 dev [| 7 |] [| uint32 qLen; uint32 kvLen; uint32 startPos; uint32 nHeads; uint32 nKvHeads; uint32 headDim; scaleBits |] "pAt"
            let pAm = GpuTensor.uploadU32 dev [| 2 |] [| uint32 (qLen * nHeads * headDim); 0u |] "pAm"
            match runCompute dev kApp [| (pKv, true); (tKNew, true); (tVNew, true); (tKCache, false); (tVCache, false) |] (uint32 ((qLen * kvDim + 63) / 64), 1u, 1u),
                  runCompute dev kAttn [| (pAt, true); (tQ, true); (tKCache, true); (tVCache, true); (tO, false) |] (uint32 nHeads, uint32 qLen, 1u),
                  runCompute dev kAm [| (pAm, true); (tO, true); (tAm, false) |] (1u, 1u, 1u) with
            | Error e, _, _ | _, Error e, _ | _, _, Error e -> Error e
            | Ok (), Ok (), Ok () -> Ok (GpuTensor.downloadF32 dev tO, GpuTensor.downloadU32 dev tAm)
        match runOn sw, runOn vk with
        | Error e, _ | _, Error e -> Error e
        | Ok (sO, sAm), Ok (vO, vAm) ->
            let e, i = maxAbsErr sO vO
            if e > 1e-4f then Error (sprintf "Causal FlashAttention err=%g at [%d] (sw=%g vk=%g)" e i sO.[i] vO.[i])
            elif sAm.[0] <> vAm.[0] then Error (sprintf "ArgMax mismatch: sw=%u vk=%u" sAm.[0] vAm.[0])
            else Ok ())

// =============================================================================
// Group D: End-to-End Multi-Layer Llama Transformer (FP32 + Q4_0) & Benchmark
// =============================================================================

let private runLlamaParity (fmt: WeightFormat) (tol: float32) : Result<unit, string> =
    let cfg : LlamaConfig = {
        VocabSize = 128
        HiddenDim = 64
        IntermediateDim = 128
        NumLayers = 2
        NumHeads = 4
        NumKvHeads = 2
        MaxSeqLen = 32
        RopeTheta = 10000.0f
        RmsEps = 1e-5f
    }
    let weights = LlamaWeights.createDeterministic cfg 0xC0FFEE11u
    let prompt = [| 1; 17; 42; 99 |]
    let decodeSteps = 4

    withBothDevices (fun sw vk ->
        use swRunner = new LlamaRunner(sw, weights, fmt)
        use vkRunner = new LlamaRunner(vk, weights, fmt)
        let swRes = swRunner.Generate(prompt, decodeSteps)
        let vkRes = vkRunner.Generate(prompt, decodeSteps)
        let err, idx = maxAbsErr swRes.LastLogits vkRes.LastLogits
        if swRes.GeneratedTokens <> vkRes.GeneratedTokens then
            Error (sprintf "Llama %A token mismatch: sw=%A vk=%A (logit_err=%g)" fmt swRes.GeneratedTokens vkRes.GeneratedTokens err)
        elif err > tol then
            Error (sprintf "Llama %A logit max_abs_err=%g > %g at [%d]" fmt err tol idx)
        else
            printfn "    [Llama %A parity] dev=%s tokens=%A max_abs_err=%.2e (SW %.1fms vs IntelARL %.2fms)"
                fmt vk.DeviceName vkRes.GeneratedTokens err swRes.TotalMs vkRes.TotalMs
            Ok ())

let private testLlamaTransformerFp32Parity () = runLlamaParity WeightFormat.FP32 1e-4f
let private testLlamaTransformerQ4Parity () = runLlamaParity WeightFormat.Q4_0 1e-4f

let private testLlamaIntelArlBenchmark () : Result<unit, string> =
    // Live Intel Arrow Lake (/dev/dri/renderD128, 0x8086) multi-layer Llama benchmark (FP32 + Q4_0)
    let cfg : LlamaConfig = {
        VocabSize = 512
        HiddenDim = 256
        IntermediateDim = 640
        NumLayers = 4
        NumHeads = 8
        NumKvHeads = 4
        MaxSeqLen = 64
        RopeTheta = 10000.0f
        RmsEps = 1e-5f
    }
    let weights = LlamaWeights.createDeterministic cfg 0xBEEF2026u
    let prompt = [| 3; 14; 15; 92; 65; 35; 89; 79 |] // 8-token prefill
    let decodeSteps = 16 // 16 autoregressive decode steps

    withIntelVulkan (fun vk ->
        // 1. Llama FP32 benchmark
        use fp32Runner = new LlamaRunner(vk, weights, WeightFormat.FP32)
        let _ = fp32Runner.Generate([| 1; 2 |], 1) // warmup
        let fp32Res = fp32Runner.Generate(prompt, decodeSteps)

        // 2. Llama Q4_0 benchmark
        use q4Runner = new LlamaRunner(vk, weights, WeightFormat.Q4_0)
        let _ = q4Runner.Generate([| 1; 2 |], 1) // warmup
        let q4Res = q4Runner.Generate(prompt, decodeSteps)

        // 3. Peak tiled FP32 GEMM 512x512x512 GFLOPS benchmark on Intel Arrow Lake
        let M, N, K = 512, 512, 512
        let tP = GpuTensor.uploadU32 vk [| 3 |] [| uint32 M; uint32 N; uint32 K |] "p512"
        let tA = GpuTensor.uploadF32 vk [| M; K |] (detFloats (M * K) 1u 0.5f) "A512"
        let tW = GpuTensor.uploadF32 vk [| N; K |] (detFloats (N * K) 2u 0.5f) "W512"
        let tC = GpuTensor.alloc vk TensorDType.FP32 [| M; N |] "C512"
        let kGemm = MlKernels.gemmFp32NT ()
        let gx, gy = uint32 ((N + 15) / 16), uint32 ((M + 15) / 16)
        match runCompute vk kGemm [| (tP, true); (tA, true); (tW, true); (tC, false) |] (gx, gy, 1u) with
        | Error e -> Error e
        | Ok () ->
            let iters = 5
            let t0 = getTimestamp ()
            let mutable gemmErr : string option = Option.None
            for _ = 1 to iters do
                if gemmErr.IsNone then
                    match runCompute vk kGemm [| (tP, true); (tA, true); (tW, true); (tC, false) |] (gx, gy, 1u) with
                    | Error e -> gemmErr <- Some e
                    | Ok () -> ()
            let gemmSec = float (elapsedNs t0) / 1e9
            let gemmGflops = (float iters * 2.0 * float M * float N * float K) / (max 1e-9 gemmSec) / 1e9
            match gemmErr with
            | Some e -> Error e
            | Option.None ->
                printfn "    [Intel ARL Vulkan %s] 4L Llama (d=%d ff=%d h=%d/%d v=%d):" vk.DeviceName cfg.HiddenDim cfg.IntermediateDim cfg.NumHeads cfg.NumKvHeads cfg.VocabSize
                printfn "      FP32 : prefill=%.2fms decode=%.2fms (%.2f ms/tok) %.2f GFLOPS | tokens=%A"
                    fp32Res.PrefillMs fp32Res.DecodeMs fp32Res.MsPerToken fp32Res.GflopsPerSec fp32Res.GeneratedTokens.[0..5]
                printfn "      Q4_0 : prefill=%.2fms decode=%.2fms (%.2f ms/tok) %.2f GFLOPS | tokens=%A"
                    q4Res.PrefillMs q4Res.DecodeMs q4Res.MsPerToken q4Res.GflopsPerSec q4Res.GeneratedTokens.[0..5]
                printfn "      GEMM 512x512x512 FP32 tiled: %.2f GFLOPS (%.2f ms/iter)" gemmGflops (gemmSec * 1000.0 / float iters)
                Ok ())

let tests : (string * (unit -> Result<unit, string>)) list = [
    "compute_gputensor_zerocopy_views_and_quant", testGpuTensorZeroCopyAndQuant
    "compute_ir_binary_roundtrip_gpgpu_ops", testIrBinaryRoundTripGpgpuOps
    "compute_subgroup_collectives_vulkan_vs_sw", testSubgroupCollectivesVulkanVsSw
    "compute_lowprec_unpack_and_mma_vulkan_vs_sw", testLowPrecUnpackAndMmaVulkanVsSw
    "compute_hw_nvidia_sass_hmma_shfl_lds_bar", testHwNvidiaSassHmmaShflLdsBar
    "compute_hw_amd_rdna_wmma_swizzle_lds_barrier", testHwAmdRdnaWmmaSwizzleLdsBarrier
    "compute_hw_intel_gen12_dpas_slm_subgroup", testHwIntelGen12DpasSlmSubgroup
    "compute_ml_gemm_fp32_nn_and_nt_vulkan_vs_sw", testMlGemmFp32VulkanVsSw
    "compute_ml_gemv_fp32_nt_vulkan_vs_sw", testMlGemvFp32VulkanVsSw
    "compute_ml_gemm_fp16_q4_q8_vulkan_vs_sw", testMlGemmFp16Q4Q8VulkanVsSw
    "compute_ml_norm_rope_softmax_acts_vulkan_vs_sw", testMlNormRopeSoftmaxActivationsVulkanVsSw
    "compute_ml_causal_flash_attn_kv_argmax_vulkan_vs_sw", testMlCausalFlashAttentionKvCacheArgMaxVulkanVsSw
    "compute_llama_transformer_fp32_vulkan_vs_sw", testLlamaTransformerFp32Parity
    "compute_llama_transformer_q4_0_vulkan_vs_sw", testLlamaTransformerQ4Parity
    "compute_llama_transformer_intel_arl_benchmark", testLlamaIntelArlBenchmark
]
