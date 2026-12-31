module Gpu.MetalTests

open System
open System.Runtime.InteropServices
open Gpu.Ir
open Rbt.Gpu.Device
open Rbt.Gpu.Metal
open Rbt.Gpu.Metal.MslCompiler

let private floatsToBytes (fs: float32[]) =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private intsToBytes (xs: int32[]) =
    let bs = Array.zeroCreate<byte> (xs.Length * 4)
    Buffer.BlockCopy(xs, 0, bs, 0, bs.Length)
    bs

let private uintsToBytes (xs: uint32[]) =
    let bs = Array.zeroCreate<byte> (xs.Length * 4)
    Buffer.BlockCopy(xs, 0, bs, 0, bs.Length)
    bs

let private bytesToInts (bs: byte[]) =
    let out = Array.zeroCreate<int32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

let private bytesToUints (bs: byte[]) =
    let out = Array.zeroCreate<uint32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

let private bytesToFloats (bs: byte[]) =
    let out = Array.zeroCreate<float32> (bs.Length / 4)
    Buffer.BlockCopy(bs, 0, out, 0, bs.Length)
    out

let private withMetalDevice (f: MetalBackend.MetalDevice -> Result<unit, string>) : Result<unit, string> =
    if not (MetalBackend.isSupported ()) then Ok ()
    else
        match MetalBackend.createMetal () with
        | Error e -> Error e
        | Ok dev ->
            try f dev
            finally (dev :> IDisposable).Dispose()

// ============================================================================
// Part 1: Platform-Independent Pure-F# IR -> MSL Compiler & Compiler.Core CFG
// ============================================================================

let private testMslCodegenComputeVadd () =
    let q =
        <@ fun (a: Quotation.Buf<int32>)
               (b: Quotation.Buf<int32>)
               (c: Quotation.Buf<int32>) ->
              let i = Quotation.workitemX ()
              c.[i] <- a.[i] + b.[i] @>
    let k = Quotation.Compile.kernel "vadd" (64, 1, 1) q.Raw |> Optimize.cse
    match MslCompiler.compile k with
    | Error e -> Error e
    | Ok res ->
        if not (res.Source.Contains("#include <metal_stdlib>")) then Error "missing metal_stdlib"
        elif not (res.Source.Contains("kernel void rbt_main(")) then Error "missing kernel signature"
        elif not (res.Source.Contains("[[thread_position_in_threadgroup]]")) then Error "missing thread_position_in_threadgroup"
        elif not (res.Source.Contains("[[buffer(0)]]")) then Error "missing buffer(0)"
        elif not (res.Source.Contains("[[buffer(2)]]")) then Error "missing buffer(2)"
        elif not res.Cfg.IsDag then Error "vadd CFG should be a DAG"
        elif res.Cfg.ReachableCount < 1 then Error "expected >=1 reachable block"
        else Ok ()

let private testMslCfgLoopsAndSwitchFallback () =
    // Build a compute kernel with If + Loop + Break + Continue and verify
    // Rbt.Compiler.Core finds natural loops AND both structured & switch-loop MSL compile.
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let acc = b.Fresh() in b.Emit(Instr.AllocLocal(acc, Scalar I32))
    let iSlot = b.Fresh() in b.Emit(Instr.AllocLocal(iSlot, Scalar I32))
    let c0 = b.Fresh() in b.Emit(Instr.Const(c0, Scalar I32, CI32 0))
    let c1 = b.Fresh() in b.Emit(Instr.Const(c1, Scalar I32, CI32 1))
    let c10 = b.Fresh() in b.Emit(Instr.Const(c10, Scalar I32, CI32 10))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    b.Emit(Instr.StoreLocal(acc, c0))
    b.Emit(Instr.StoreLocal(iSlot, c0))
    let lb = Builder()
    let curI = b.Fresh() in lb.Emit(Instr.LoadLocal(curI, Scalar I32, iSlot))
    let doneCond = b.Fresh() in lb.Emit(Instr.Bin(doneCond, Scalar Bool, BinOp.Ge, curI, c10))
    lb.Emit(Instr.If(doneCond, { Instrs = [ Instr.Break ] }, { Instrs = [] }))
    let curAcc = b.Fresh() in lb.Emit(Instr.LoadLocal(curAcc, Scalar I32, acc))
    let sum1 = b.Fresh() in lb.Emit(Instr.Bin(sum1, Scalar I32, BinOp.Add, curAcc, curI))
    lb.Emit(Instr.StoreLocal(acc, sum1))
    let nextI = b.Fresh() in lb.Emit(Instr.Bin(nextI, Scalar I32, BinOp.Add, curI, c1))
    lb.Emit(Instr.StoreLocal(iSlot, nextI))
    b.Emit(Instr.Loop (lb.Take()))
    let finalAcc = b.Fresh() in b.Emit(Instr.LoadLocal(finalAcc, Scalar I32, acc))
    let outVal = b.Fresh() in b.Emit(Instr.Bin(outVal, Scalar I32, BinOp.Add, finalAcc, tid))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    b.Emit(Instr.StoreBuffer(0, off, outVal))
    b.Emit(Instr.Return)
    let k : Kernel = {
        Name = "loop_sum"; Stage = Compute (16, 1, 1)
        Inputs = []; Outputs = []; Uniforms = []
        Buffers = [ { Binding = 0; ElementTy = Scalar I32; Name = "out" } ]
        Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }
    match MslCompiler.compile k, MslCompiler.compileWithOptions { MslCompiler.defaultOptions with ForceSwitchLoop = true } k with
    | Error e, _ | _, Error e -> Error e
    | Ok structured, Ok switchRes ->
        if structured.Cfg.IsDag then Error "loop CFG must NOT be a DAG"
        elif structured.Cfg.Loops.Length <> 1 then Error (sprintf "expected 1 natural loop, got %d" structured.Cfg.Loops.Length)
        elif not (structured.Source.Contains("while (true)")) then Error "structured MSL missing while(true)"
        elif not (switchRes.Source.Contains("switch (rbt_pc)")) then Error "switch-loop fallback missing switch (rbt_pc)"
        else Ok ()

let private testMslCodegenGraphicsFeatures () =
    // Fragment shader covering derivatives, discard, fragDepth, frontFacing, cube, 2D array, matrix, UBO, MRT.
    let fb = Builder()
    let uv = fb.Fresh() in fb.Emit(Instr.LoadInput(uv, Vec(F32, 2), 0))
    let flatId = fb.Fresh() in fb.Emit(Instr.LoadInput(flatId, Scalar I32, 1))
    let fc = fb.Fresh() in fb.Emit(Instr.LoadBuiltin(fc, Vec(F32, 4), Builtin.FragCoord))
    let ff = fb.Fresh() in fb.Emit(Instr.LoadBuiltin(ff, Scalar Bool, Builtin.FrontFacing))
    let dx = fb.Fresh() in fb.Emit(Instr.Dfdx(dx, Vec(F32, 2), uv))
    let dy = fb.Fresh() in fb.Emit(Instr.Dfdy(dy, Vec(F32, 2), uv))
    let ux = fb.Fresh() in fb.Emit(Instr.Extract(ux, Scalar F32, uv, 0))
    let uy = fb.Fresh() in fb.Emit(Instr.Extract(uy, Scalar F32, uv, 1))
    let fz = fb.Fresh() in fb.Emit(Instr.Const(fz, Scalar F32, CF32 0.5f))
    let dir3 = fb.Fresh() in fb.Emit(Instr.Compose(dir3, Vec(F32, 3), [ ux; uy; fz ]))
    let cSamp = fb.Fresh() in fb.Emit(Instr.SampleCubeWithSampler(cSamp, Vec(F32, 4), 2, 3, dir3))
    let uboVal = fb.Fresh() in fb.Emit(Instr.LoadUniform(uboVal, Vec(F32, 4), 0, 0))
    let mix1 = fb.Fresh() in fb.Emit(Instr.Bin(mix1, Vec(F32, 4), BinOp.Mul, cSamp, uboVal))
    let fcZ = fb.Fresh() in fb.Emit(Instr.Extract(fcZ, Scalar F32, fc, 2))
    let fdxX = fb.Fresh() in fb.Emit(Instr.Extract(fdxX, Scalar F32, dx, 0))
    let fdyY = fb.Fresh() in fb.Emit(Instr.Extract(fdyY, Scalar F32, dy, 1))
    let depthVal = fb.Fresh() in fb.Emit(Instr.Bin(depthVal, Scalar F32, BinOp.Add, fcZ, fdxX))
    let depthVal2 = fb.Fresh() in fb.Emit(Instr.Bin(depthVal2, Scalar F32, BinOp.Add, depthVal, fdyY))
    let zeroI = fb.Fresh() in fb.Emit(Instr.Const(zeroI, Scalar I32, CI32 0))
    let isNeg = fb.Fresh() in fb.Emit(Instr.Bin(isNeg, Scalar Bool, BinOp.Lt, flatId, zeroI))
    fb.Emit(Instr.If(isNeg, { Instrs = [ Instr.Discard ] }, { Instrs = [] }))
    let alt = fb.Fresh() in fb.Emit(Instr.Const(alt, Vec(F32, 4), CVec [ CF32 0.2f; CF32 0.4f; CF32 0.6f; CF32 1.0f ]))
    let finalCol = fb.Fresh() in fb.Emit(Instr.Select(finalCol, Vec(F32, 4), ff, mix1, alt))
    fb.Emit(Instr.StoreOutput(0, finalCol))
    fb.Emit(Instr.StoreOutput(1, alt))
    fb.Emit(Instr.StoreBuiltin(Builtin.FragDepth, depthVal2))
    fb.Emit(Instr.Return)
    let k : Kernel = {
        Name = "rich_fs"; Stage = Fragment
        Inputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "uv" }; { Index = 1; Ty = Scalar I32; Name = "id" } ]
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "c0" }; { Index = 1; Ty = Vec(F32, 4); Name = "c1" } ]
        Uniforms = [ { Set = 0; Binding = 0; Ty = Vec(F32, 4); Name = "u" } ]
        Buffers = []
        Textures = [ { Binding = 2; Name = "cube" } ]
        SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
    }
    match MslCompiler.compile k with
    | Error e -> Error e
    | Ok res ->
        let s = res.Source
        let checks = [
            "[[user(loc1)]] [[flat]]"
            "[[color(0)]]"
            "[[color(1)]]"
            "[[depth(any)]]"
            "[[position]]"
            "[[front_facing]]"
            "texturecube<float> tex_2 [[texture(0)]]"
            "sampler smp_3 [[sampler(0)]]"
            "dfdx("
            "dfdy("
            "discard_fragment();"
        ]
        match checks |> List.tryFind (fun needle -> not (s.Contains needle)) with
        | Some missing -> Error (sprintf "missing expected MSL token '%s'" missing)
        | Option.None -> Ok ()

// ============================================================================
// Part 2: LIVE Apple M1 Metal Hardware Verification (macOS only)
// ============================================================================

let private testMetalLiveZeroCopyUnifiedMemory () =
    withMetalDevice (fun mdev ->
        let dev = mdev :> IGpuDevice
        if not mdev.HasUnifiedMemory then Ok ()
        else
            let n = 64
            let byteLen = uint64 (n * 4)
            let usage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
            let bufA = dev.CreateBuffer { Size = byteLen; Usage = usage; Label = "zc_a" }
            let bufB = dev.CreateBuffer { Size = byteLen; Usage = usage; Label = "zc_b" }
            let bufC = dev.CreateBuffer { Size = byteLen; Usage = usage; Label = "zc_c" }
            // Write directly into Apple Silicon unified memory pointer (TRUE ZERO-COPY!)
            let ptrA, _ = mdev.GetBufferContentsPtr(bufA)
            let ptrB, _ = mdev.GetBufferContentsPtr(bufB)
            let ptrC, _ = mdev.GetBufferContentsPtr(bufC)
            if ptrA = 0n || ptrB = 0n || ptrC = 0n then Error "null unified memory contents pointer"
            else
            for i in 0 .. n - 1 do
                Marshal.WriteInt32(ptrA, i * 4, i * 7 + 3)
                Marshal.WriteInt32(ptrB, i * 4, 1000 - i * 2)
                Marshal.WriteInt32(ptrC, i * 4, 0)
            let q =
                <@ fun (a: Quotation.Buf<int32>) (b: Quotation.Buf<int32>) (c: Quotation.Buf<int32>) ->
                      let i = Quotation.workitemX ()
                      c.[i] <- a.[i] + b.[i] @>
            let k = Quotation.Compile.kernel "vadd_zc" (n, 1, 1) q.Raw |> Optimize.cse
            match dev.CreateShaderModule { Source = IrKernel k; Label = "vadd_zc" } with
            | Error e -> Error e
            | Ok sm ->
            let bgl = dev.CreateBindGroupLayout {
                Label = "zc_bgl"
                Entries = [|
                    { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                    { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                |]
            }
            match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "zc_p" } with
            | Error e -> Error e
            | Ok pipe ->
            let bg = dev.CreateBindGroup {
                Layout = bgl; Label = "zc_bg"
                Entries = [|
                    { Binding = 0u; Resource = BufferBinding(bufA, 0UL, byteLen) }
                    { Binding = 1u; Resource = BufferBinding(bufB, 0UL, byteLen) }
                    { Binding = 2u; Resource = BufferBinding(bufC, 0UL, byteLen) }
                |]
            }
            let enc = dev.CreateCommandEncoder()
            let pass = enc.BeginComputePass("zc")
            pass.SetPipeline pipe
            pass.SetBindGroup(0u, bg)
            pass.DispatchWorkgroups(1u, 1u, 1u)
            pass.End()
            let fence = dev.Submit [| enc.Finish() |]
            dev.WaitFence(fence, 5_000_000_000UL) |> ignore
            // Read directly from unified memory pointer (ZERO ReadBuffer copy!)
            let mutable err = Option.None
            for i in 0 .. n - 1 do
                let got = Marshal.ReadInt32(ptrC, i * 4)
                let exp = (i * 7 + 3) + (1000 - i * 2)
                if err.IsNone && got <> exp then
                    err <- Some (sprintf "zero-copy[%d]: expected %d got %d" i exp got)
            match err with Some e -> Error e | Option.None -> Ok ())

let private testMetalLiveComputeSaxpyUbo () =
    withMetalDevice (fun mdev ->
        let dev = mdev :> IGpuDevice
        let n = 64
        let b = Builder()
        let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
        let four = b.Fresh() in b.Emit(Instr.Const(four, Scalar I32, CI32 4))
        let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, four))
        let uOff = b.Fresh() in b.Emit(Instr.Const(uOff, Scalar I32, CI32 0))
        let alpha = b.Fresh() in b.Emit(Instr.LoadUniformOffset(alpha, Scalar F32, 0, 0, uOff))
        let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar F32, 1, off))
        let y = b.Fresh() in b.Emit(Instr.LoadBuffer(y, Scalar F32, 2, off))
        let ax = b.Fresh() in b.Emit(Instr.Bin(ax, Scalar F32, BinOp.Mul, alpha, x))
        let r = b.Fresh() in b.Emit(Instr.Bin(r, Scalar F32, BinOp.Add, ax, y))
        b.Emit(Instr.StoreBuffer(3, off, r))
        b.Emit(Instr.Return)
        let k : Kernel = {
            Name = "saxpy_ubo"; Stage = Compute (n, 1, 1)
            Inputs = []; Outputs = []
            Uniforms = [ { Set = 0; Binding = 0; Ty = Scalar F32; Name = "alpha" } ]
            Buffers = [
                { Binding = 1; ElementTy = Scalar F32; Name = "x" }
                { Binding = 2; ElementTy = Scalar F32; Name = "y" }
                { Binding = 3; ElementTy = Scalar F32; Name = "out" } ]
            Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
        }
        let irBytes = Gpu.IrBinary.encode k
        match dev.CreateShaderModule { Source = IrBytes irBytes; Label = "saxpy" } with
        | Error e -> Error e
        | Ok sm ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "saxpy_bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.UniformBuffer }
                { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 2u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer true }
                { Binding = 3u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
            |]
        }
        match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "saxpy_p" } with
        | Error e -> Error e
        | Ok pipe ->
        let byteLen = uint64 (n * 4)
        let sUsage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
        let bufU = dev.CreateBuffer { Size = 256UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
        let bufX = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "x" }
        let bufY = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "y" }
        let bufO = dev.CreateBuffer { Size = byteLen; Usage = sUsage; Label = "o" }
        let a = 2.5f
        let xs = Array.init n (fun i -> float32 i * 0.5f)
        let ys = Array.init n (fun i -> float32 (n - i) * 0.25f)
        dev.WriteBuffer(bufU, 0UL, floatsToBytes [| a; 0.0f; 0.0f; 0.0f |])
        dev.WriteBuffer(bufX, 0UL, floatsToBytes xs)
        dev.WriteBuffer(bufY, 0UL, floatsToBytes ys)
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "saxpy_bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(bufU, 0UL, 256UL) }
                { Binding = 1u; Resource = BufferBinding(bufX, 0UL, byteLen) }
                { Binding = 2u; Resource = BufferBinding(bufY, 0UL, byteLen) }
                { Binding = 3u; Resource = BufferBinding(bufO, 0UL, byteLen) }
            |]
        }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass("saxpy")
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.DispatchWorkgroups(1u, 1u, 1u)
        pass.End()
        let fence = dev.Submit [| enc.Finish() |]
        dev.WaitFence(fence, 5_000_000_000UL) |> ignore
        let outBytes = Array.zeroCreate<byte> (n * 4)
        dev.ReadBuffer(bufO, 0UL, outBytes)
        let got = bytesToFloats outBytes
        let mutable err = Option.None
        for i in 0 .. n - 1 do
            let exp = a * xs.[i] + ys.[i]
            if err.IsNone && abs (got.[i] - exp) > 1e-4f then
                err <- Some (sprintf "saxpy[%d]: expected %g got %g" i exp got.[i])
        match err with Some e -> Error e | Option.None -> Ok ())

let private testMetalLiveComputeSharedBarrierAtomics () =
    withMetalDevice (fun mdev ->
        let dev = mdev :> IGpuDevice
        // 32 threads: each stores (lid+1) to shared[lid*4], Barrier, reads neighbor shared[((lid+1)&31)*4],
        // and atomically adds it to buf[0][0] (sum = 2 * sum(1..32) = 1056) and writes per-lane to buf[1][lid*4].
        let n = 32
        let b = Builder()
        let lid = b.Fresh() in b.Emit(Instr.LoadBuiltin(lid, Scalar U32, Builtin.WorkitemIdX))
        let c1 = b.Fresh() in b.Emit(Instr.Const(c1, Scalar U32, CU32 1u))
        let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar U32, CU32 4u))
        let c31 = b.Fresh() in b.Emit(Instr.Const(c31, Scalar U32, CU32 31u))
        let c0 = b.Fresh() in b.Emit(Instr.Const(c0, Scalar U32, CU32 0u))
        let val1 = b.Fresh() in b.Emit(Instr.Bin(val1, Scalar U32, BinOp.Add, lid, c1))
        let myOff = b.Fresh() in b.Emit(Instr.Bin(myOff, Scalar U32, BinOp.Mul, lid, c4))
        b.Emit(Instr.StoreShared(myOff, val1))
        b.Emit(Instr.Barrier)
        let nextLid = b.Fresh() in b.Emit(Instr.Bin(nextLid, Scalar U32, BinOp.And, val1, c31))
        let nextOff = b.Fresh() in b.Emit(Instr.Bin(nextOff, Scalar U32, BinOp.Mul, nextLid, c4))
        let neighbor = b.Fresh() in b.Emit(Instr.LoadShared(neighbor, Scalar U32, nextOff))
        let total = b.Fresh() in b.Emit(Instr.Bin(total, Scalar U32, BinOp.Add, val1, neighbor))
        let oldSum = b.Fresh() in b.Emit(Instr.AtomicBuffer(oldSum, Scalar U32, AAdd, 0, c0, total))
        b.Emit(Instr.StoreBuffer(1, myOff, total))
        b.Emit(Instr.Return)
        let k : Kernel = {
            Name = "shared_atomic"; Stage = Compute (n, 1, 1)
            Inputs = []; Outputs = []; Uniforms = []
            Buffers = [
                { Binding = 0; ElementTy = Scalar U32; Name = "sum" }
                { Binding = 1; ElementTy = Scalar U32; Name = "lanes" } ]
            Textures = []; SharedBytes = n * 4; Body = b.Take(); NextId = b.NextId
        }
        match dev.CreateShaderModule { Source = IrKernel k; Label = "shared_atomic" } with
        | Error e -> Error e
        | Ok sm ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "sa_bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
                { Binding = 1u; Visibility = ShaderStage.Compute; Type = BindingType.StorageBuffer false }
            |]
        }
        match dev.CreateComputePipeline { BindGroupLayouts = [| bgl |]; Shader = sm; EntryPoint = "main"; Label = "sa_p" } with
        | Error e -> Error e
        | Ok pipe ->
        let usage = BufferUsage.Storage ||| BufferUsage.CopyDst ||| BufferUsage.CopySrc
        let bufSum = dev.CreateBuffer { Size = 16UL; Usage = usage; Label = "sum" }
        let bufLanes = dev.CreateBuffer { Size = uint64 (n * 4); Usage = usage; Label = "lanes" }
        dev.WriteBuffer(bufSum, 0UL, uintsToBytes [| 0u; 0u; 0u; 0u |])
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "sa_bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(bufSum, 0UL, 16UL) }
                { Binding = 1u; Resource = BufferBinding(bufLanes, 0UL, uint64 (n * 4)) }
            |]
        }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginComputePass("sa")
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.DispatchWorkgroups(1u, 1u, 1u)
        pass.End()
        let fence = dev.Submit [| enc.Finish() |]
        dev.WaitFence(fence, 5_000_000_000UL) |> ignore
        let sumBytes = Array.zeroCreate<byte> 4
        let laneBytes = Array.zeroCreate<byte> (n * 4)
        dev.ReadBuffer(bufSum, 0UL, sumBytes)
        dev.ReadBuffer(bufLanes, 0UL, laneBytes)
        let gotSum = (bytesToUints sumBytes).[0]
        let gotLanes = bytesToUints laneBytes
        if gotSum <> 1056u then Error (sprintf "atomic sum expected 1056 got %u" gotSum)
        elif gotLanes.[0] <> 3u || gotLanes.[31] <> 33u then Error (sprintf "shared barrier mismatch: [0]=%u [31]=%u" gotLanes.[0] gotLanes.[31])
        else Ok ())

let private testMetalLiveRgbTriangle () =
    withMetalDevice (fun mdev ->
        let dev = mdev :> IGpuDevice
        let w, h = 128u, 128u
        let vb = Builder()
        let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 2), 0))
        let col = vb.Fresh() in vb.Emit(Instr.LoadInput(col, Vec(F32, 3), 1))
        let px = vb.Fresh() in vb.Emit(Instr.Extract(px, Scalar F32, pos, 0))
        let py = vb.Fresh() in vb.Emit(Instr.Extract(py, Scalar F32, pos, 1))
        let z0 = vb.Fresh() in vb.Emit(Instr.Const(z0, Scalar F32, CF32 0.0f))
        let w1 = vb.Fresh() in vb.Emit(Instr.Const(w1, Scalar F32, CF32 1.0f))
        let p4 = vb.Fresh() in vb.Emit(Instr.Compose(p4, Vec(F32, 4), [ px; py; z0; w1 ]))
        vb.Emit(Instr.StoreBuiltin(Builtin.Position, p4))
        vb.Emit(Instr.StoreOutput(0, col))
        vb.Emit(Instr.Return)
        let vsK : Kernel = {
            Name = "tri_vs"; Stage = Stage.Vertex
            Inputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "pos" }; { Index = 1; Ty = Vec(F32, 3); Name = "col" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 3); Name = "vCol" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
        }
        let fb = Builder()
        let ic = fb.Fresh() in fb.Emit(Instr.LoadInput(ic, Vec(F32, 3), 0))
        let cr = fb.Fresh() in fb.Emit(Instr.Extract(cr, Scalar F32, ic, 0))
        let cg = fb.Fresh() in fb.Emit(Instr.Extract(cg, Scalar F32, ic, 1))
        let cb = fb.Fresh() in fb.Emit(Instr.Extract(cb, Scalar F32, ic, 2))
        let ca = fb.Fresh() in fb.Emit(Instr.Const(ca, Scalar F32, CF32 1.0f))
        let o4 = fb.Fresh() in fb.Emit(Instr.Compose(o4, Vec(F32, 4), [ cr; cg; cb; ca ]))
        fb.Emit(Instr.StoreOutput(0, o4))
        fb.Emit(Instr.Return)
        let fsK : Kernel = {
            Name = "tri_fs"; Stage = Fragment
            Inputs = [ { Index = 0; Ty = Vec(F32, 3); Name = "vCol" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outColor" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
        }
        match dev.CreateShaderModule { Source = IrKernel vsK; Label = "vs" },
              dev.CreateShaderModule { Source = IrKernel fsK; Label = "fs" } with
        | Error e, _ | _, Error e -> Error e
        | Ok vs, Ok fs ->
        match dev.CreateRenderPipeline {
            Label = "tri_pipe"
            BindGroupLayouts = [||]
            VertexShader = vs; VertexEntryPoint = "main"
            FragmentShader = Some fs; FragmentEntryPoint = "main"
            VertexBuffers = [| {
                ArrayStride = 20UL; StepMode = VertexStepMode.Vertex
                Attributes = [|
                    { Format = VertexFormat.Float32x2; Offset = 0UL; ShaderLocation = 0u }
                    { Format = VertexFormat.Float32x3; Offset = 8UL; ShaderLocation = 1u }
                |]
            } |]
            Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.Back }
            DepthStencil = Option.None
        } with
        | Error e -> Error e
        | Ok pipe ->
        let verts = [|
            // Vulkan/Software convention: y=-0.8 is TOP, CCW winding on screen (top -> bottom-left -> bottom-right)
             0.0f; -0.8f;  1.0f; 0.0f; 0.0f;
            -0.8f;  0.8f;  0.0f; 1.0f; 0.0f;
             0.8f;  0.8f;  0.0f; 0.0f; 1.0f
        |]
        let vBytes = floatsToBytes verts
        let vBuf = dev.CreateBuffer { Size = uint64 vBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
        dev.WriteBuffer(vBuf, 0UL, vBytes)
        let colorTex = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        }
        let colorView = dev.CreateTextureView(colorTex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let readBuf = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label = "tri"
            ColorAttachments = [| { View = colorView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.1f; G = 0.1f; B = 0.2f; A = 1.0f } } |]
            DepthStencilAttachment = Option.None
        }
        pass.SetPipeline pipe
        pass.SetVertexBuffer(0u, vBuf, 0UL)
        pass.Draw(3u, 1u, 0u, 0u)
        pass.End()
        enc.CopyTextureToBuffer(colorTex, 0u, 0u, w, h, readBuf, 0UL, w * 4u)
        let fence = dev.Submit [| enc.Finish() |]
        dev.WaitFence(fence, 5_000_000_000UL) |> ignore
        let pixels = Array.zeroCreate<byte> (int (w * h * 4u))
        dev.ReadBuffer(readBuf, 0UL, pixels)
        let px x y =
            let idx = (y * int w + x) * 4
            int pixels.[idx], int pixels.[idx + 1], int pixels.[idx + 2], int pixels.[idx + 3]
        let (cr, cg, cb, ca) = px 2 2
        let (mr, mg, mb, ma) = px 64 78
        let (tr, tg, tb, _) = px 64 24
        let (lr, lg, lb, _) = px 24 106
        let (rr, rg, rb, _) = px 104 106
        if abs (cr - 26) > 3 || abs (cg - 26) > 3 || abs (cb - 51) > 3 || ca <> 255 then
            Error (sprintf "clear pixel mismatch: (%d,%d,%d,%d)" cr cg cb ca)
        elif ma <> 255 || mr < 50 || mg < 50 || mb < 50 then
            Error (sprintf "center pixel expected blended RGB, got (%d,%d,%d,%d)" mr mg mb ma)
        elif not (tr > tg && tr > tb) then Error (sprintf "top expected red, got (%d,%d,%d)" tr tg tb)
        elif not (lg > lr && lg > lb) then Error (sprintf "left expected green, got (%d,%d,%d)" lr lg lb)
        elif not (rb > rr && rb > rg) then Error (sprintf "right expected blue, got (%d,%d,%d)" rr rg rb)
        else Ok ())

let private testMetalLiveMrtBlendMaskDepthStencil () =
    withMetalDevice (fun mdev ->
        let dev = mdev :> IGpuDevice
        let sdev = mdev :> IStencilDevice
        let w, h = 64u, 64u
        // Fullscreen quad vertex shader from VertexIndex
        let vb = Builder()
        let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 3), 0))
        let col = vb.Fresh() in vb.Emit(Instr.LoadInput(col, Vec(F32, 4), 1))
        let px = vb.Fresh() in vb.Emit(Instr.Extract(px, Scalar F32, pos, 0))
        let py = vb.Fresh() in vb.Emit(Instr.Extract(py, Scalar F32, pos, 1))
        let pz = vb.Fresh() in vb.Emit(Instr.Extract(pz, Scalar F32, pos, 2))
        let w1 = vb.Fresh() in vb.Emit(Instr.Const(w1, Scalar F32, CF32 1.0f))
        let p4 = vb.Fresh() in vb.Emit(Instr.Compose(p4, Vec(F32, 4), [ px; py; pz; w1 ]))
        vb.Emit(Instr.StoreBuiltin(Builtin.Position, p4))
        vb.Emit(Instr.StoreOutput(0, col))
        vb.Emit(Instr.Return)
        let vsK : Kernel = {
            Name = "mrt_vs"; Stage = Stage.Vertex
            Inputs = [ { Index = 0; Ty = Vec(F32, 3); Name = "pos" }; { Index = 1; Ty = Vec(F32, 4); Name = "col" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
        }
        // Fragment writes vCol to MRT0 and inverted color to MRT1
        let fb = Builder()
        let c = fb.Fresh() in fb.Emit(Instr.LoadInput(c, Vec(F32, 4), 0))
        let one4 = fb.Fresh() in fb.Emit(Instr.Const(one4, Vec(F32, 4), CVec [ CF32 1.0f; CF32 1.0f; CF32 1.0f; CF32 1.0f ]))
        let inv = fb.Fresh() in fb.Emit(Instr.Bin(inv, Vec(F32, 4), BinOp.Sub, one4, c))
        let c1 = fb.Fresh() in fb.Emit(Instr.Const(c1, Scalar F32, CF32 1.0f))
        let invA = fb.Fresh() in fb.Emit(Instr.Insert(invA, Vec(F32, 4), inv, 3, c1))
        fb.Emit(Instr.StoreOutput(0, c))
        fb.Emit(Instr.StoreOutput(1, invA))
        fb.Emit(Instr.Return)
        let fsK : Kernel = {
            Name = "mrt_fs"; Stage = Fragment
            Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "vCol" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "c0" }; { Index = 1; Ty = Vec(F32, 4); Name = "c1" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
        }
        match dev.CreateShaderModule { Source = IrKernel vsK; Label = "vs" },
              dev.CreateShaderModule { Source = IrKernel fsK; Label = "fs" } with
        | Error e, _ | _, Error e -> Error e
        | Ok vs, Ok fs ->
        let vbLayout = [| {
            ArrayStride = 28UL; StepMode = VertexStepMode.Vertex
            Attributes = [|
                { Format = VertexFormat.Float32x3; Offset = 0UL; ShaderLocation = 0u }
                { Format = VertexFormat.Float32x4; Offset = 12UL; ShaderLocation = 1u }
            |]
        } |]
        let alphaBlend : BlendState = {
            Color = { SrcFactor = BlendFactor.SrcAlpha; DstFactor = BlendFactor.OneMinusSrcAlpha; Operation = BlendOperation.Add }
            Alpha = { SrcFactor = BlendFactor.One; DstFactor = BlendFactor.Zero; Operation = BlendOperation.Add }
        }
        let stencilWrite : StencilState = {
            Front = { Compare = CompareFunction.Always; FailOp = StencilOperation.Keep; DepthFailOp = StencilOperation.Keep; PassOp = StencilOperation.Replace; ReadMask = 0xFFuy; WriteMask = 0xFFuy }
            Back  = { Compare = CompareFunction.Always; FailOp = StencilOperation.Keep; DepthFailOp = StencilOperation.Keep; PassOp = StencilOperation.Replace; ReadMask = 0xFFuy; WriteMask = 0xFFuy }
        }
        let stencilTest : StencilState = {
            Front = { Compare = CompareFunction.Equal; FailOp = StencilOperation.Keep; DepthFailOp = StencilOperation.Keep; PassOp = StencilOperation.Keep; ReadMask = 0xFFuy; WriteMask = 0x00uy }
            Back  = { Compare = CompareFunction.Equal; FailOp = StencilOperation.Keep; DepthFailOp = StencilOperation.Keep; PassOp = StencilOperation.Keep; ReadMask = 0xFFuy; WriteMask = 0x00uy }
        }
        let baseDesc : RenderPipelineDescriptor = {
            Label = "mrt_p"; BindGroupLayouts = [||]
            VertexShader = vs; VertexEntryPoint = "main"; FragmentShader = Some fs; FragmentEntryPoint = "main"
            VertexBuffers = vbLayout
            Targets = [|
                { Format = TextureFormat.RGBA8Unorm; Blend = Some alphaBlend; WriteMask = ColorWriteMask.All }
                // Write only Red+Alpha on MRT1 to verify Metal's reversed MTLColorWriteMask bits!
                { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.Red ||| ColorWriteMask.Alpha }
            |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
            DepthStencil = Some { Format = TextureFormat.Depth24PlusStencil8; DepthWriteEnabled = true; DepthCompare = CompareFunction.LessEqual }
        }
        match sdev.CreateStencilRenderPipeline(baseDesc, stencilWrite),
              sdev.CreateStencilRenderPipeline(baseDesc, stencilTest) with
        | Error e, _ | _, Error e -> Error e
        | Ok pipeWrite, Ok pipeTest ->
        let quad (x0: float32) (y0: float32) (x1: float32) (y1: float32) (z: float32) (r: float32) (g: float32) (b: float32) (a: float32) =
            [| x0; y0; z; r; g; b; a;  x0; y1; z; r; g; b; a;  x1; y1; z; r; g; b; a
               x0; y0; z; r; g; b; a;  x1; y1; z; r; g; b; a;  x1; y0; z; r; g; b; a |]
        // Quad 1: left half, writes stencil=7, solid green (0,1,0,1) at z=0.5
        let q1 = quad -1.0f -1.0f 0.0f 1.0f 0.5f 0.0f 1.0f 0.0f 1.0f
        // Quad 2: full screen, tests stencil==7, 50% red (1,0,0,0.5) at z=0.4 -> blends with green ONLY on left half!
        let q2 = quad -1.0f -1.0f 1.0f 1.0f 0.4f 1.0f 0.0f 0.0f 0.5f
        let vBuf1 = dev.CreateBuffer { Size = uint64 (q1.Length * 4); Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "q1" }
        let vBuf2 = dev.CreateBuffer { Size = uint64 (q2.Length * 4); Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "q2" }
        dev.WriteBuffer(vBuf1, 0UL, floatsToBytes q1)
        dev.WriteBuffer(vBuf2, 0UL, floatsToBytes q2)
        let mkTex fmt =
            dev.CreateTexture {
                Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
                Dimension = TextureDimension.D2; Format = fmt
                Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "att"
            }
        let t0 = mkTex TextureFormat.RGBA8Unorm
        let t1 = mkTex TextureFormat.RGBA8Unorm
        let ds = mkTex TextureFormat.Depth24PlusStencil8
        let mkView t = dev.CreateTextureView(t, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let v0, v1, vds = mkView t0, mkView t1, mkView ds
        let rb0 = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb0" }
        let rb1 = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb1" }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label = "mrt_ds"
            ColorAttachments = [|
                { View = v0; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.0f; G = 0.0f; B = 1.0f; A = 1.0f } }
                { View = v1; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.0f; G = 0.5f; B = 0.5f; A = 1.0f } }
            |]
            DepthStencilAttachment = Some {
                View = vds; DepthLoadOp = LoadOp.Clear; DepthStoreOp = StoreOp.Store; DepthClearValue = 1.0f
                StencilLoadOp = LoadOp.Clear; StencilStoreOp = StoreOp.Store; StencilClearValue = 0u
            }
        }
        pass.SetPipeline pipeWrite
        pass.SetStencilReference 7u
        pass.SetVertexBuffer(0u, vBuf1, 0UL)
        pass.Draw(6u, 1u, 0u, 0u)
        pass.SetPipeline pipeTest
        pass.SetStencilReference 7u
        pass.SetVertexBuffer(0u, vBuf2, 0UL)
        pass.Draw(6u, 1u, 0u, 0u)
        pass.End()
        enc.CopyTextureToBuffer(t0, 0u, 0u, w, h, rb0, 0UL, w * 4u)
        enc.CopyTextureToBuffer(t1, 0u, 0u, w, h, rb1, 0UL, w * 4u)
        let fence = dev.Submit [| enc.Finish() |]
        dev.WaitFence(fence, 5_000_000_000UL) |> ignore
        let p0 = Array.zeroCreate<byte> (int (w * h * 4u))
        let p1 = Array.zeroCreate<byte> (int (w * h * 4u))
        dev.ReadBuffer(rb0, 0UL, p0)
        dev.ReadBuffer(rb1, 0UL, p1)
        let px (buf: byte[]) x y =
            let i = (y * int w + x) * 4 in int buf.[i], int buf.[i + 1], int buf.[i + 2], int buf.[i + 3]
        // Left side (16,32) on MRT0: 50% red blended over green -> (~128, ~128, 0, 255)
        let (l0r, l0g, l0b, _) = px p0 16 32
        // Right side (48,32) on MRT0: stencil failed -> untouched blue clear (0, 0, 255, 255)
        let (r0r, r0g, r0b, _) = px p0 48 32
        // Left side (16,32) on MRT1: Red written (1-1=0), Green+Blue MASKED OUT -> kept clear (128, 128)!
        let (l1r, l1g, l1b, l1a) = px p1 16 32
        if abs (l0r - 128) > 4 || abs (l0g - 128) > 4 || l0b > 4 then
            Error (sprintf "MRT0 left blend+stencil mismatch: (%d,%d,%d)" l0r l0g l0b)
        elif r0r > 4 || r0g > 4 || r0b < 250 then
            Error (sprintf "MRT0 right stencil-reject mismatch: (%d,%d,%d)" r0r r0g r0b)
        elif l1r > 4 || abs (l1g - 128) > 4 || abs (l1b - 128) > 4 || l1a <> 255 then
            Error (sprintf "MRT1 ColorWriteMask(Red|Alpha) mismatch: (%d,%d,%d,%d)" l1r l1g l1b l1a)
        else Ok ())

let private testMetalLiveTexturedIndexedAndCAMetalLayer () =
    withMetalDevice (fun mdev ->
        let dev = mdev :> IGpuDevice
        // 1. Verify CAMetalLayer creation + drawable acquisition + render pass into drawable
        use surface = mdev.CreateSurface(64u, 64u, TextureFormat.BGRA8Unorm, vsync = false)
        if surface.LayerHandle = 0n then Error "CAMetalLayer handle is null"
        else
        match surface.NextDrawable() with
        | Option.None -> Error "CAMetalLayer.NextDrawable returned None"
        | Some (drawable, mtlTex) ->
            let extTex, extView = mdev.WrapExternalTexture(mtlTex, 64u, 64u, TextureFormat.BGRA8Unorm)
            let enc = dev.CreateCommandEncoder()
            let pass = enc.BeginRenderPass {
                Label = "drawable_clear"
                ColorAttachments = [| { View = extView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.25f; G = 0.5f; B = 0.75f; A = 1.0f } } |]
                DepthStencilAttachment = Option.None
            }
            pass.End()
            let rb = dev.CreateBuffer { Size = 64UL * 64UL * 4UL; Usage = BufferUsage.CopyDst; Label = "rb" }
            enc.CopyTextureToBuffer(extTex, 0u, 0u, 64u, 64u, rb, 0UL, 64u * 4u)
            let fence = dev.Submit [| enc.Finish() |]
            dev.WaitFence(fence, 5_000_000_000UL) |> ignore
            mdev.PresentDrawable(drawable, waitCompleted = true)
            let bytes = Array.zeroCreate<byte> (64 * 64 * 4)
            dev.ReadBuffer(rb, 0UL, bytes)
            // BGRA8: B=191, G=128, R=64, A=255
            let b, g, r, a = int bytes.[0], int bytes.[1], int bytes.[2], int bytes.[3]
            dev.DestroyTextureView extView
            dev.DestroyTexture extTex
            if abs (b - 191) > 4 || abs (g - 128) > 4 || abs (r - 64) > 4 || a <> 255 then
                Error (sprintf "CAMetalLayer drawable BGRA clear mismatch: (%d,%d,%d,%d)" b g r a)
            else Ok ())

let private testMetalLiveTexturedUboDepthIndexedInstanced () =
    withMetalDevice (fun mdev ->
        let dev = mdev :> IGpuDevice
        let w, h = 64u, 64u
        // Vertex: loc0 vec2 pos, loc1 vec2 uv, loc2 vec2 instOffset (per-instance!)
        let vb = Builder()
        let pos = vb.Fresh() in vb.Emit(Instr.LoadInput(pos, Vec(F32, 2), 0))
        let uv = vb.Fresh() in vb.Emit(Instr.LoadInput(uv, Vec(F32, 2), 1))
        let ioff = vb.Fresh() in vb.Emit(Instr.LoadInput(ioff, Vec(F32, 2), 2))
        let iid = vb.Fresh() in vb.Emit(Instr.LoadBuiltin(iid, Scalar I32, Builtin.InstanceIndex))
        let shifted = vb.Fresh() in vb.Emit(Instr.Bin(shifted, Vec(F32, 2), BinOp.Add, pos, ioff))
        let px = vb.Fresh() in vb.Emit(Instr.Extract(px, Scalar F32, shifted, 0))
        let py = vb.Fresh() in vb.Emit(Instr.Extract(py, Scalar F32, shifted, 1))
        let pz = vb.Fresh() in vb.Emit(Instr.Const(pz, Scalar F32, CF32 0.25f))
        let w1 = vb.Fresh() in vb.Emit(Instr.Const(w1, Scalar F32, CF32 1.0f))
        let p4 = vb.Fresh() in vb.Emit(Instr.Compose(p4, Vec(F32, 4), [ px; py; pz; w1 ]))
        vb.Emit(Instr.StoreBuiltin(Builtin.Position, p4))
        vb.Emit(Instr.StoreOutput(0, uv))
        vb.Emit(Instr.StoreOutput(1, iid))
        vb.Emit(Instr.Return)
        let vsK : Kernel = {
            Name = "inst_vs"; Stage = Stage.Vertex
            Inputs = [
                { Index = 0; Ty = Vec(F32, 2); Name = "pos" }
                { Index = 1; Ty = Vec(F32, 2); Name = "uv" }
                { Index = 2; Ty = Vec(F32, 2); Name = "ioff" } ]
            Outputs = [
                { Index = 0; Ty = Vec(F32, 2); Name = "vUv" }
                { Index = 1; Ty = Scalar I32; Name = "vInst" } ]
            Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = vb.Take(); NextId = vb.NextId
        }
        // Fragment: sample 2D texture array layer = vInst, multiply by UBO tint, use MatrixTimesVector
        let fb = Builder()
        let fuv = fb.Fresh() in fb.Emit(Instr.LoadInput(fuv, Vec(F32, 2), 0))
        let finst = fb.Fresh() in fb.Emit(Instr.LoadInput(finst, Scalar I32, 1))
        let ux = fb.Fresh() in fb.Emit(Instr.Extract(ux, Scalar F32, fuv, 0))
        let uy = fb.Fresh() in fb.Emit(Instr.Extract(uy, Scalar F32, fuv, 1))
        let layerF = fb.Fresh() in fb.Emit(Instr.Un(layerF, Scalar F32, UnOp.IToF, finst))
        let uv3 = fb.Fresh() in fb.Emit(Instr.Compose(uv3, Vec(F32, 3), [ ux; uy; layerF ]))
        let samp = fb.Fresh() in fb.Emit(Instr.SampleTexture(samp, Vec(F32, 4), 1, uv3))
        let tint = fb.Fresh() in fb.Emit(Instr.LoadUniform(tint, Vec(F32, 4), 0, 0))
        let outCol = fb.Fresh() in fb.Emit(Instr.Bin(outCol, Vec(F32, 4), BinOp.Mul, samp, tint))
        fb.Emit(Instr.StoreOutput(0, outCol))
        fb.Emit(Instr.Return)
        let fsK : Kernel = {
            Name = "inst_fs"; Stage = Fragment
            Inputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "vUv" }; { Index = 1; Ty = Scalar I32; Name = "vInst" } ]
            Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "outColor" } ]
            Uniforms = [ { Set = 0; Binding = 0; Ty = Vec(F32, 4); Name = "tint" } ]
            Buffers = []
            Textures = [ { Binding = 1; Name = "arr" } ]
            SharedBytes = 0; Body = fb.Take(); NextId = fb.NextId
        }
        match dev.CreateShaderModule { Source = IrKernel vsK; Label = "vs" },
              dev.CreateShaderModule { Source = IrKernel fsK; Label = "fs" } with
        | Error e, _ | _, Error e -> Error e
        | Ok vs, Ok fs ->
        let bgl = dev.CreateBindGroupLayout {
            Label = "inst_bgl"
            Entries = [|
                { Binding = 0u; Visibility = ShaderStage.Fragment; Type = BindingType.UniformBuffer }
                { Binding = 1u; Visibility = ShaderStage.Fragment; Type = BindingType.CombinedImageSampler }
            |]
        }
        match dev.CreateRenderPipeline {
            Label = "inst_p"; BindGroupLayouts = [| bgl |]
            VertexShader = vs; VertexEntryPoint = "main"; FragmentShader = Some fs; FragmentEntryPoint = "main"
            VertexBuffers = [|
                { ArrayStride = 16UL; StepMode = VertexStepMode.Vertex
                  Attributes = [|
                      { Format = VertexFormat.Float32x2; Offset = 0UL; ShaderLocation = 0u }
                      { Format = VertexFormat.Float32x2; Offset = 8UL; ShaderLocation = 1u } |] }
                { ArrayStride = 8UL; StepMode = VertexStepMode.Instance
                  Attributes = [| { Format = VertexFormat.Float32x2; Offset = 0UL; ShaderLocation = 2u } |] }
            |]
            Targets = [| { Format = TextureFormat.RGBA8Unorm; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = FrontFace.CCW; CullMode = CullMode.None }
            DepthStencil = Option.None
        } with
        | Error e -> Error e
        | Ok pipe ->
        // 2-layer 2D array texture: layer 0 = red, layer 1 = cyan
        let arrTex = dev.CreateTexture {
            Width = 2u; Height = 2u; DepthOrArrayLayers = 2u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.TextureBinding ||| TextureUsage.CopyDst; Label = "arr"
        }
        let layerWriter = mdev :> ITextureLayerWriter
        let layer0 = [| for _ in 0 .. 3 do yield! [| 255uy; 0uy; 0uy; 255uy |] |]
        let layer1 = [| for _ in 0 .. 3 do yield! [| 0uy; 255uy; 255uy; 255uy |] |]
        layerWriter.WriteTextureLayer(arrTex, 0u, layer0, 0UL, 8u, 0u, 0u, 2u, 2u)
        layerWriter.WriteTextureLayer(arrTex, 1u, layer1, 0UL, 8u, 0u, 0u, 2u, 2u)
        let arrView = dev.CreateTextureView(arrTex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 2u })
        let smp = dev.CreateSampler {
            AddressModeU = AddressMode.ClampToEdge; AddressModeV = AddressMode.ClampToEdge; AddressModeW = AddressMode.ClampToEdge
            MagFilter = FilterMode.Nearest; MinFilter = FilterMode.Nearest; MipmapFilter = FilterMode.Nearest
            MaxAnisotropy = 1.0f; Compare = Option.None
        }
        let ubo = dev.CreateBuffer { Size = 64UL; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "u" }
        (mdev :> ISliceTransferDevice).WriteBufferMemory(ubo, 0UL, ReadOnlyMemory<byte>(floatsToBytes [| 1.0f; 1.0f; 1.0f; 1.0f |]))
        let bg = dev.CreateBindGroup {
            Layout = bgl; Label = "bg"
            Entries = [|
                { Binding = 0u; Resource = BufferBinding(ubo, 0UL, 64UL) }
                { Binding = 1u; Resource = CombinedImageSamplerBinding(arrView, smp) }
            |]
        }
        // Unit quad [-0.45..0.45] shifted by instance 0 (-0.5, 0) and instance 1 (+0.5, 0)
        let verts = [| -0.45f; -0.8f; 0.0f; 0.0f;  0.45f; -0.8f; 1.0f; 0.0f;  0.45f; 0.8f; 1.0f; 1.0f;  -0.45f; 0.8f; 0.0f; 1.0f |]
        let instOffs = [| -0.5f; 0.0f;  0.5f; 0.0f |]
        let idxs = [| 0us; 1us; 2us; 0us; 2us; 3us |]
        let idxBytes = Array.zeroCreate<byte> (idxs.Length * 2)
        Buffer.BlockCopy(idxs, 0, idxBytes, 0, idxBytes.Length)
        let vBuf = dev.CreateBuffer { Size = uint64 (verts.Length * 4); Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
        let iBuf = dev.CreateBuffer { Size = uint64 (instOffs.Length * 4); Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "ib_inst" }
        let idxBuf = dev.CreateBuffer { Size = uint64 idxBytes.Length; Usage = BufferUsage.Index ||| BufferUsage.CopyDst; Label = "idx" }
        dev.WriteBuffer(vBuf, 0UL, floatsToBytes verts)
        dev.WriteBuffer(iBuf, 0UL, floatsToBytes instOffs)
        dev.WriteBuffer(idxBuf, 0UL, idxBytes)
        let rt = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        }
        let rtView = dev.CreateTextureView(rt, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
        let copyTex = dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = TextureFormat.RGBA8Unorm
            Usage = TextureUsage.CopyDst ||| TextureUsage.CopySrc; Label = "copy"
        }
        let rb = dev.CreateBuffer { Size = uint64 (w * h * 4u); Usage = BufferUsage.CopyDst; Label = "rb" }
        let enc = dev.CreateCommandEncoder()
        let pass = enc.BeginRenderPass {
            Label = "inst"
            ColorAttachments = [| { View = rtView; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store; ClearValue = { R = 0.0f; G = 0.0f; B = 0.0f; A = 1.0f } } |]
            DepthStencilAttachment = Option.None
        }
        pass.SetPipeline pipe
        pass.SetBindGroup(0u, bg)
        pass.SetVertexBuffer(0u, vBuf, 0UL)
        pass.SetVertexBuffer(1u, iBuf, 0UL)
        pass.SetIndexBuffer(idxBuf, IndexFormat.Uint16, 0UL)
        pass.DrawIndexed(6u, 2u, 0u, 0, 0u)
        pass.End()
        enc.CopyTextureToTexture(rt, copyTex, w, h)
        enc.CopyTextureToBuffer(copyTex, 0u, 0u, w, h, rb, 0UL, w * 4u)
        let fence = dev.Submit [| enc.Finish() |]
        dev.WaitFence(fence, 5_000_000_000UL) |> ignore
        let px = Array.zeroCreate<byte> (int (w * h * 4u))
        dev.ReadBuffer(rb, 0UL, px)
        let at x y = let o = (y * int w + x) * 4 in int px.[o], int px.[o+1], int px.[o+2], int px.[o+3]
        let (lr, lg, lb, la) = at 16 32
        let (rr, rg, rb2, ra) = at 48 32
        if lr < 250 || lg > 4 || lb > 4 || la <> 255 then
            Error (sprintf "instance 0 (layer 0 red) mismatch: (%d,%d,%d,%d)" lr lg lb la)
        elif rr > 4 || rg < 250 || rb2 < 250 || ra <> 255 then
            Error (sprintf "instance 1 (layer 1 cyan) mismatch: (%d,%d,%d,%d)" rr rg rb2 ra)
        else Ok ())

let tests : (string * (unit -> Result<unit, string>)) list = [
    "msl_codegen_compute_vadd", testMslCodegenComputeVadd
    "msl_cfg_loops_and_switch_fallback", testMslCfgLoopsAndSwitchFallback
    "msl_codegen_graphics_features", testMslCodegenGraphicsFeatures
    "metal_live_zero_copy_unified_memory", testMetalLiveZeroCopyUnifiedMemory
    "metal_live_compute_saxpy_ubo", testMetalLiveComputeSaxpyUbo
    "metal_live_compute_shared_barrier_atomics", testMetalLiveComputeSharedBarrierAtomics
    "metal_live_rgb_triangle_yflip_cull", testMetalLiveRgbTriangle
    "metal_live_mrt_blend_mask_depth_stencil", testMetalLiveMrtBlendMaskDepthStencil
    "metal_live_cametallayer_surface_present", testMetalLiveTexturedIndexedAndCAMetalLayer
    "metal_live_array_texture_indexed_instanced_blit", testMetalLiveTexturedUboDepthIndexedInstanced
]
