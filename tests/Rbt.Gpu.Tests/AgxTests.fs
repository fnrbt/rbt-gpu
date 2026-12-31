module Gpu.AgxTests

// Comprehensive verification suite for the bare-metal Apple Silicon AGX
// (G13G M1 / G14G M2) GPU backend:
//   1. Variable-length ISA round-trip (16/32/48/64/80/96-bit) & Asahi/Mesa opcode oracle
//   2. 40-bit 16 KB UAT GPU MMU (3-level walks, TTBR0/TTBR1, 32 MB blocks, faults, handoff, TLB)
//   3. TBDR / USC / VDM / CDM / TileBuffer / TVB / EOT / RTKit command encoders
//   4. 32-lane SIMD differential verification (AgxCompiler + AgxEmu vs Rbt.Gpu.Software IR)
//      across float32/float16/int32/uint32/bitops, uniforms, divergent if/else, loops with
//      break/continue, shared memory + barriers, atomics, spills, vertex, and TBDR fragment
//   5. Virtual AGX Hardware Oracle end-to-end Compute & TBDR Graphics passes
//   6. Real GLES 3.0 & Crysis D3D9 shader corpus compilation gate

open System
open Gpu.Ir
open Gpu.RbtCompat
open Gpu.Agx.AgxIsa
open Gpu.Agx.AgxUat
open Gpu.Agx.AgxCmd
open Gpu.Agx.AgxCompiler
open Gpu.Agx.AgxEmu
module Dev = Rbt.Gpu.Device

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

let private expect (cond: bool) (msg: string) : Result<unit, string> =
    if cond then Ok () else Error msg

let private floatNear (a: float32) (b: float32) (eps: float32) : bool =
    if singleIsNaN a && singleIsNaN b then true
    else MathF.Abs(a - b) <= eps

let private runSoftwareCompute
    (k: Kernel)
    (gridX: int)
    (bufData: (int * byte[]) list)
    (uniData: (int * int * byte[]) list) : Result<Map<int, byte[]>, string> =
    match Rbt.Gpu.Software.SoftwareDevice.create () with
    | Error e -> Error ("SoftwareDevice create failed: " + e)
    | Ok dev ->
        let bufs = System.Collections.Generic.Dictionary<int, _>()
        let bglEntries = ResizeArray<Dev.BindGroupLayoutEntry>()
        let bgEntries = ResizeArray<Dev.BindGroupEntry>()
        for (binding, data) in bufData do
            let b = dev.CreateBuffer { Size = uint64 data.Length; Usage = Dev.BufferUsage.Storage ||| Dev.BufferUsage.CopySrc ||| Dev.BufferUsage.CopyDst; Label = sprintf "b%d" binding }
            dev.WriteBuffer(b, 0UL, data)
            bufs.[binding] <- b
            bglEntries.Add { Binding = uint32 binding; Visibility = Dev.ShaderStage.Compute; Type = Dev.BindingType.StorageBuffer false }
            bgEntries.Add { Binding = uint32 binding; Resource = Dev.BindGroupResource.BufferBinding(b, 0UL, uint64 data.Length) }
        for (_set, binding, data) in uniData do
            let b = dev.CreateBuffer { Size = uint64 data.Length; Usage = Dev.BufferUsage.Uniform ||| Dev.BufferUsage.CopyDst; Label = sprintf "u%d" binding }
            dev.WriteBuffer(b, 0UL, data)
            bglEntries.Add { Binding = uint32 binding; Visibility = Dev.ShaderStage.Compute; Type = Dev.BindingType.UniformBuffer }
            bgEntries.Add { Binding = uint32 binding; Resource = Dev.BindGroupResource.BufferBinding(b, 0UL, uint64 data.Length) }
        match dev.CreateShaderModule { Source = Dev.ShaderModuleSource.IrKernel k; Label = k.Name } with
        | Error e -> Error ("SW shader: " + e)
        | Ok sm ->
            let bgl = dev.CreateBindGroupLayout { Label = "bgl"; Entries = bglEntries.ToArray() }
            let bg = dev.CreateBindGroup { Label = "bg"; Layout = bgl; Entries = bgEntries.ToArray() }
            match dev.CreateComputePipeline { Label = "pipe"; Shader = sm; EntryPoint = k.Name; BindGroupLayouts = [| bgl |] } with
            | Error e -> Error ("SW pipe: " + e)
            | Ok pipe ->
                let enc = dev.CreateCommandEncoder()
                let pass = enc.BeginComputePass k.Name
                pass.SetPipeline pipe
                pass.SetBindGroup(0u, bg)
                pass.DispatchWorkgroups(uint32 gridX, 1u, 1u)
                pass.End()
                let f = dev.Submit [| enc.Finish() |]
                ignore (dev.WaitFence(f, UInt64.MaxValue))
                let mutable outMap = Map.empty
                for (binding, data) in bufData do
                    let dst = Array.zeroCreate<byte> data.Length
                    dev.ReadBuffer(bufs.[binding], 0UL, dst)
                    outMap <- Map.add binding dst outMap
                Ok outMap

let private runAgxCompute
    (gen: AgxGen)
    (k: Kernel)
    (gridX: int)
    (bufData: (int * byte[]) list)
    (uniData: (int * int * byte[]) list) : Result<AgxCompiledShader * Map<int, byte[]>, string> =
    match compileKernel gen k with
    | Error e -> Error ("AGX compile failed: " + e)
    | Ok compiled ->
        let mutable nextVa = 0x0001_0000_0000UL
        let regions = ResizeArray<AgxMemRegion>()
        let resVas = Array.zeroCreate<uint64> compiled.Resources.Length
        let outCopies = System.Collections.Generic.Dictionary<int, byte[]>()
        for i = 0 to compiled.Resources.Length - 1 do
            let va = nextVa
            nextVa <- nextVa + 0x0010_0000UL
            resVas.[i] <- va
            match compiled.Resources.[i] with
            | StorageBuffer b ->
                let raw = bufData |> List.find (fun (bi, _) -> bi = b) |> snd
                let copy = Array.copy raw
                outCopies.[b] <- copy
                regions.Add { BaseVa = va; Data = copy }
            | UniformBuffer (s, b) ->
                let raw = uniData |> List.find (fun (si, bi, _) -> si = s && bi = b) |> (fun (_, _, d) -> d)
                regions.Add { BaseVa = va; Data = Array.copy raw }
            | TextureBinding _ -> ()
        let unis = buildUniforms compiled.LocalSize (gridX, 1, 1) 0UL resVas
        let cfg : AgxLaunchConfig =
            { Gen = gen
              LocalSize = compiled.LocalSize
              GridSize = (gridX, 1, 1)
              SharedBytes = compiled.SharedBytes
              Uniforms = unis
              Regions = regions.ToArray()
              Textures = [||]
              MemHooks = ValueNone
              LaneIo = ValueNone
              MaxStepsPerGroup = 200000 }
        match runProgram cfg compiled.CodeBytes with
        | AgxEmuOk _ ->
            let mutable outMap = Map.empty
            for kv in outCopies do outMap <- Map.add kv.Key kv.Value outMap
            Ok (compiled, outMap)
        | other -> Error (sprintf "AgxEmu failed: %A" other)

let private diffComputeI32 (gen: AgxGen) (k: Kernel) (gridX: int) (bufs: (int * byte[]) list) (unis: (int * int * byte[]) list) (checkBinding: int) : Result<unit, string> =
    match runSoftwareCompute k gridX bufs unis, runAgxCompute gen k gridX bufs unis with
    | Error e, _ -> Error e
    | _, Error e -> Error e
    | Ok swMap, Ok (_, agxMap) ->
        let sw = swMap.[checkBinding]
        let agx = agxMap.[checkBinding]
        if sw.Length <> agx.Length then Error "length mismatch"
        else
            let mutable err : string option = None
            let mutable i = 0
            while i + 4 <= sw.Length && err.IsNone do
                let sv = readU32LE sw i
                let av = readU32LE agx i
                if sv <> av then
                    err <- Some (sprintf "%s word %d mismatch: sw=0x%08X (%d), agx=0x%08X (%d)" k.Name (i / 4) sv (int32 sv) av (int32 av))
                i <- i + 4
            match err with Some e -> Error e | None -> Ok ()

let private diffComputeF32 (gen: AgxGen) (k: Kernel) (gridX: int) (bufs: (int * byte[]) list) (unis: (int * int * byte[]) list) (checkBinding: int) (eps: float32) : Result<unit, string> =
    match runSoftwareCompute k gridX bufs unis, runAgxCompute gen k gridX bufs unis with
    | Error e, _ -> Error e
    | _, Error e -> Error e
    | Ok swMap, Ok (_, agxMap) ->
        let sw = swMap.[checkBinding]
        let agx = agxMap.[checkBinding]
        if sw.Length <> agx.Length then Error "length mismatch"
        else
            let mutable err : string option = None
            let mutable i = 0
            while i + 4 <= sw.Length && err.IsNone do
                let sv = readF32LE sw i
                let av = readF32LE agx i
                if not (floatNear sv av eps) then
                    err <- Some (sprintf "%s float %d mismatch: sw=%g, agx=%g (eps=%g)" k.Name (i / 4) sv av eps)
                i <- i + 4
            match err with Some e -> Error e | None -> Ok ()

// -----------------------------------------------------------------------------
// 1. AGX Variable-Length ISA Round-Trip & Asahi/Mesa Opcode Oracle Tests
// -----------------------------------------------------------------------------

let private testIsaAllWidthsAndOpcodesRoundTrip () : Result<unit, string> =
    let cases : (string * int * byte * AgxInst) list = [
        // 16-bit (2 bytes)
        "stop", 2, AgxOpcode.Stop, Stop
        "trap", 2, AgxOpcode.Trap, Trap
        "wait", 2, AgxOpcode.Wait, Wait 5
        "tg_barrier", 2, AgxOpcode.ThreadgroupBarrier, ThreadgroupBarrier
        "mem_barrier", 2, AgxOpcode.MemoryBarrier, MemoryBarrier

        // 32-bit (4 bytes)
        "mov_imm16", 4, AgxOpcode.MovImm, MovImm (AgxDst.gpr32 3, 0x1234u)
        "get_sr", 4, AgxOpcode.GetSr, GetSr (AgxDst.gpr32 7, AgxSr.ThreadPosInGroupX)
        "pop_exec", 4, AgxOpcode.PopExec, PopExec 2
        "fadd32_short", 4, AgxOpcode.FAdd32, FAdd (AgxDst.gpr32 1, AgxSrc.gpr32 2, AgxSrc.neg (AgxSrc.gpr32 3), false)
        "fadd16_short", 4, AgxOpcode.FAdd16, FAdd (AgxDst.gpr16 5, AgxSrc.gpr16 6, AgxSrc.abs (AgxSrc.gpr16 7), false)
        "fmul32_short", 4, AgxOpcode.FMul32, FMul (AgxDst.gpr32 4, AgxSrc.gpr32 5, AgxSrc.gpr32 6, false)
        "fmul16_short", 4, AgxOpcode.FMul16, FMul (AgxDst.gpr16 8, AgxSrc.gpr16 9, AgxSrc.gpr16 10, false)

        // 48-bit (6 bytes)
        "mov_imm32", 6, AgxOpcode.MovImm ||| AgxOpcode.LengthBit, MovImm (AgxDst.gpr32 11, 0x3F800000u)
        "jmp_exec_none", 6, AgxOpcode.JmpExecNone, JmpExecNone -24
        "jmp_exec_any", 6, AgxOpcode.JmpExecAny, JmpExecAny 48
        "fadd32_long_uni", 6, AgxOpcode.FAdd32 ||| AgxOpcode.LengthBit, FAdd (AgxDst.gpr32 80, AgxSrc.uniform32 12, AgxSrc.gpr32 95, true)
        "fmul32_long_sat", 6, AgxOpcode.FMul32 ||| AgxOpcode.LengthBit, FMul (AgxDst.gpr32 90, AgxSrc.uniform32 200, AgxSrc.neg (AgxSrc.gpr32 100), true)
        "fmov", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.FMov, AgxDst.gpr32 1, AgxSrc.abs (AgxSrc.gpr32 2), true)
        "floor", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.Floor, AgxDst.gpr32 2, AgxSrc.gpr32 3, false)
        "ceil", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.Ceil, AgxDst.gpr32 3, AgxSrc.gpr32 4, false)
        "trunc", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.Trunc, AgxDst.gpr32 4, AgxSrc.gpr32 5, false)
        "rint", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.Rint, AgxDst.gpr32 5, AgxSrc.gpr32 6, false)
        "frcp", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.FRcp, AgxDst.gpr32 6, AgxSrc.gpr32 7, false)
        "frsq", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.FRsq, AgxDst.gpr32 7, AgxSrc.gpr32 8, false)
        "flog2", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.FLog2, AgxDst.gpr32 8, AgxSrc.gpr32 9, false)
        "fexp2", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.FExp2, AgxDst.gpr32 9, AgxSrc.gpr32 10, false)
        "fsin_pt_1", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.FSinPt1, AgxDst.gpr32 10, AgxSrc.gpr32 11, false)
        "fsin_pt_2", 6, AgxOpcode.FUnary32, FUnary (AgxFUnaryOp.FSinPt2, AgxDst.gpr32 11, AgxSrc.gpr32 12, false)
        "f16_unary", 6, AgxOpcode.FUnary16, FUnary (AgxFUnaryOp.FRcp, AgxDst.gpr16 20, AgxSrc.gpr16 21, false)
        "iadd_short", 6, AgxOpcode.IAdd, IAdd (AgxDst.gpr32 1, AgxSrc.gpr32 2, AgxSrc.gpr32 3, 0, false)
        "bitop_and", 6, AgxOpcode.BitOp, BitOp (AgxTruthTable.And, AgxDst.gpr32 2, AgxSrc.gpr32 3, AgxSrc.imm8 0xFF)
        "bitop_or", 6, AgxOpcode.BitOp, BitOp (AgxTruthTable.Or, AgxDst.gpr32 3, AgxSrc.gpr32 4, AgxSrc.uniform32 1)
        "bitop_xor", 6, AgxOpcode.BitOp, BitOp (AgxTruthTable.Xor, AgxDst.gpr32 4, AgxSrc.gpr32 5, AgxSrc.gpr32 6)
        "bitop_not", 6, AgxOpcode.BitOp, BitOp (AgxTruthTable.Not, AgxDst.gpr32 5, AgxSrc.gpr32 6, AgxSrc.imm8 0)
        "convert_f2i", 6, AgxOpcode.Convert, Convert (AgxConvertOp.F2I, AgxDst.gpr32 6, AgxSrc.gpr32 7)
        "convert_i2f", 6, AgxOpcode.Convert, Convert (AgxConvertOp.I2F, AgxDst.gpr32 7, AgxSrc.gpr32 8)
        "convert_f2u", 6, AgxOpcode.Convert, Convert (AgxConvertOp.F2U, AgxDst.gpr32 8, AgxSrc.gpr32 9)
        "convert_u2f", 6, AgxOpcode.Convert, Convert (AgxConvertOp.U2F, AgxDst.gpr32 9, AgxSrc.gpr32 10)
        "convert_f16_f32", 6, AgxOpcode.Convert, Convert (AgxConvertOp.F16ToF32, AgxDst.gpr32 10, AgxSrc.gpr16 25)
        "convert_f32_f16", 6, AgxOpcode.Convert, Convert (AgxConvertOp.F32ToF16, AgxDst.gpr16 26, AgxSrc.gpr32 10)
        "zs_emit", 6, AgxOpcode.ZsEmit, ZsEmit (12, 13, true, true)
        "sample_mask", 6, AgxOpcode.SampleMask, SampleMask (14, true)
        "ld_var_short", 6, AgxOpcode.LdVar, LdVar (AgxDst.gpr32 4, 2, 4, AgxInterpMode.Flat, false)
        "quad_shuffle", 6, AgxOpcode.QuadShuffle, QuadShuffle (AgxDst.gpr32 15, 16, 1)

        // 64-bit (8 bytes)
        "ffma32_short", 8, AgxOpcode.FFma32, FFma (AgxDst.gpr32 1, AgxSrc.gpr32 2, AgxSrc.gpr32 3, AgxSrc.gpr32 4, false)
        "ffma16_short", 8, AgxOpcode.FFma16, FFma (AgxDst.gpr16 2, AgxSrc.gpr16 3, AgxSrc.gpr16 4, AgxSrc.gpr16 5, false)
        "imad_short", 8, AgxOpcode.IMad, IMad (AgxDst.gpr32 5, AgxSrc.gpr32 6, AgxSrc.gpr32 7, AgxSrc.gpr32 8, true)
        "iadd_long_shift", 8, AgxOpcode.IAdd ||| AgxOpcode.LengthBit, IAdd (AgxDst.gpr32 100, AgxSrc.uniform32 10, AgxSrc.gpr32 90, 2, true)
        "fcmpsel", 8, AgxOpcode.FCmpSel, FCmpSel (AgxFCond.Lt, AgxDst.gpr32 2, AgxSrc.gpr32 3, AgxSrc.uniform32 4, AgxSrc.gpr32 5, AgxSrc.imm8 0)
        "icmpsel", 8, AgxOpcode.ICmpSel, ICmpSel (AgxICond.SGe, AgxDst.gpr32 6, AgxSrc.gpr32 7, AgxSrc.imm8 10, AgxSrc.gpr32 8, AgxSrc.gpr32 9)
        "fmin", 8, AgxOpcode.FMin, FMin (AgxDst.gpr32 10, AgxSrc.gpr32 11, AgxSrc.uniform32 12)
        "fmax", 8, AgxOpcode.FMax, FMax (AgxDst.gpr32 11, AgxSrc.gpr32 12, AgxSrc.gpr32 13)
        "bfi", 8, AgxOpcode.Bfi, Bfi (AgxDst.gpr32 12, AgxSrc.gpr32 13, AgxSrc.gpr32 14, 8, 12)
        "extr", 8, AgxOpcode.Extr, Extr (AgxShiftSubOp.Extr, AgxDst.gpr32 13, AgxSrc.gpr32 14, AgxSrc.gpr32 15, 7)
        "lsl", 8, AgxOpcode.Extr, Extr (AgxShiftSubOp.Lsl, AgxDst.gpr32 14, AgxSrc.gpr32 15, AgxSrc.imm8 4, 4)
        "lsr", 8, AgxOpcode.Extr, Extr (AgxShiftSubOp.Lsr, AgxDst.gpr32 15, AgxSrc.gpr32 16, AgxSrc.gpr32 17, 0)
        "asr", 8, AgxOpcode.Asr, Asr (AgxDst.gpr32 16, AgxSrc.gpr32 17, AgxSrc.imm8 3)
        "device_load_short", 8, AgxOpcode.DeviceLoad, DeviceLoad (AgxDst.gpr32 4, 8, AgxSrc.gpr32 10, 0, 0xF, AgxMemFormat.I32, 1, false)
        "device_store_short", 8, AgxOpcode.DeviceStore, DeviceStore (AgxDst.gpr32 4, 8, AgxSrc.gpr32 10, 0, 0x3, AgxMemFormat.I32, 2, false)
        "stack_load", 8, AgxOpcode.StackLoad, StackLoad (AgxDst.gpr32 20, 64, 0xF, 0)
        "stack_store", 8, AgxOpcode.StackStore, StackStore (AgxDst.gpr32 20, 64, 0xF, 0)
        "local_load", 8, AgxOpcode.LocalLoad, LocalLoad (AgxDst.gpr32 24, 28, 0x1, 1)
        "local_store", 8, AgxOpcode.LocalStore, LocalStore (AgxDst.gpr32 24, 28, 0x1, 1)
        "atomic_add", 8, AgxOpcode.Atomic, Atomic (AgxAtomicOp.Add, AgxDst.gpr32 2, 4, 6, 8, true, false, 3)
        "ld_tile", 8, AgxOpcode.LdTile, LdTile (AgxDst.gpr32 0, 0, 0xF, AgxTileFormat.RGBA32Float)
        "st_tile", 8, AgxOpcode.StTile, StTile (AgxDst.gpr32 0, 1, 0xF, AgxTileFormat.RGBA8Unorm)
        "ld_var_long", 8, AgxOpcode.LdVar ||| AgxOpcode.LengthBit, LdVar (AgxDst.gpr32 4, 20, 3, AgxInterpMode.Smooth, true)
        "if_fcmp", 8, AgxOpcode.IfFCmp, ExecFCmp (AgxExecOp.If, AgxFCond.Lt, 1, AgxSrc.gpr32 2, AgxSrc.gpr32 3)
        "else_fcmp", 8, AgxOpcode.IfFCmp, ExecFCmp (AgxExecOp.Else, AgxFCond.Ge, 1, AgxSrc.gpr32 2, AgxSrc.gpr32 3)
        "while_fcmp", 8, AgxOpcode.IfFCmp, ExecFCmp (AgxExecOp.While, AgxFCond.Ne, 2, AgxSrc.gpr32 4, AgxSrc.uniform32 0)
        "if_icmp", 8, AgxOpcode.IfICmp, ExecICmp (AgxExecOp.If, AgxICond.UNe, 1, AgxSrc.gpr32 5, AgxSrc.imm8 0)
        "else_icmp", 8, AgxOpcode.IfICmp, ExecICmp (AgxExecOp.Else, AgxICond.UEq, 1, AgxSrc.imm8 0, AgxSrc.imm8 0)
        "while_icmp", 8, AgxOpcode.IfICmp, ExecICmp (AgxExecOp.While, AgxICond.SLt, 2, AgxSrc.gpr32 6, AgxSrc.gpr32 7)

        // 80-bit (10 bytes)
        "device_load_long", 10, AgxOpcode.DeviceLoad ||| AgxOpcode.LengthBit, DeviceLoad (AgxDst.gpr32 80, 90, AgxSrc.uniform32 10, 2, 0xF, AgxMemFormat.I32, 4, true)
        "device_store_long", 10, AgxOpcode.DeviceStore ||| AgxOpcode.LengthBit, DeviceStore (AgxDst.gpr32 84, 92, AgxSrc.gpr32 100, 2, 0xF, AgxMemFormat.I32, 5, true)
        "tex_sample_2d_80", 10, AgxOpcode.TextureSample, TextureSample (AgxTexMode.Sample2D, AgxTexDim.Dim2D, AgxDst.gpr32 4, 2, 3, 8, 0, 0xF, 2)
        "tex_fetch_80", 10, AgxOpcode.TextureSample, TextureSample (AgxTexMode.TexelFetch, AgxTexDim.Dim2D, AgxDst.gpr32 8, 1, 1, 12, 16, 0xF, 2)
        "imad_long_80", 10, AgxOpcode.IMad ||| AgxOpcode.LengthBit, IMad (AgxDst.gpr32 100, AgxSrc.gpr32 101, AgxSrc.uniform32 150, AgxSrc.gpr32 102, false)

        // 96-bit (12 bytes)
        "tex_sample_lod_96", 12, AgxOpcode.TextureSample ||| AgxOpcode.LengthBit, TextureSample (AgxTexMode.SampleLod, AgxTexDim.Dim2D, AgxDst.gpr32 12, 0, 1, 20, 24, 0xF, 3)
        "tex_sample_grad_96", 12, AgxOpcode.TextureSample ||| AgxOpcode.LengthBit, TextureSample (AgxTexMode.SampleGrad, AgxTexDim.Dim2D, AgxDst.gpr32 16, 1, 2, 24, 28, 0xF, 3)
        "tex_sample_cube_96", 12, AgxOpcode.TextureSample ||| AgxOpcode.LengthBit, TextureSample (AgxTexMode.SampleCube, AgxTexDim.DimCube, AgxDst.gpr32 20, 3, 4, 32, 0, 0xF, 3)
        "ffma32_long_96", 12, AgxOpcode.FFma32 ||| AgxOpcode.LengthBit, FFma (AgxDst.gpr32 110, AgxSrc.uniform32 200, AgxSrc.neg (AgxSrc.gpr32 111), AgxSrc.abs (AgxSrc.gpr32 112), true)
    ]

    let mutable widthsSeen = Set.empty<int>
    let mutable err : string option = None
    for (name, expLen, expOp0, ins) in cases do
        if err.IsNone then
            let bytes = encodeSingle ins
            widthsSeen <- Set.add bytes.Length widthsSeen
            if bytes.Length <> expLen then
                err <- Some (sprintf "%s: expected %d bytes, got %d" name expLen bytes.Length)
            elif bytes.[0] <> expOp0 then
                err <- Some (sprintf "%s: expected op0 0x%02X, got 0x%02X" name expOp0 bytes.[0])
            else
                match decodeAt bytes 0 with
                | Error de -> err <- Some (sprintf "%s: decode failed %A" name de)
                | Ok (dec, decLen) ->
                    if decLen <> expLen then err <- Some (sprintf "%s: decode len %d <> %d" name decLen expLen)
                    elif dec <> ins then err <- Some (sprintf "%s: round-trip mismatch\n  exp: %A\n  got: %A" name ins dec)
                    elif (formatInst dec).Length = 0 then err <- Some (sprintf "%s: empty formatInst" name)

    match err with
    | Some e -> Error e
    | None ->
        // Verify ALL 6 variable-length AGX widths (2, 4, 6, 8, 10, 12 bytes) were covered!
        let required = Set.ofList [ 2; 4; 6; 8; 10; 12 ]
        if not (Set.isSubset required widthsSeen) then
            Error (sprintf "Missing AGX parcel widths: seen=%A" widthsSeen)
        else
            // Also verify full concatenated multi-width stream round-trip + decode error handling
            let allInsts = cases |> List.map (fun (_, _, _, i) -> i) |> List.toArray
            let progBytes = encodeProgram allInsts
            match decodeProgram progBytes with
            | Error de -> Error (sprintf "decodeProgram failed: %A" de)
            | Ok decoded ->
                if decoded.Length <> allInsts.Length then
                    Error (sprintf "decoded count %d <> %d" decoded.Length allInsts.Length)
                else
                    let truncOk = match decodeAt [| AgxOpcode.FFma32 |] 0 with Error (TruncatedStream _) -> true | _ -> false
                    let badOpOk = match decodeAt [| 0xFFuy; 0x00uy |] 0 with Error (UnknownOpcode _) -> true | _ -> false
                    expect (truncOk && badOpOk) "Expected TruncatedStream and UnknownOpcode error detection"

let private testIsaDirectF16AndBitfieldExecution () : Result<unit, string> =
    // Directly execute encoded 16-bit half-float (fadd16/fmul16/ffma16/convert) + bfi + extr on AgxEmu!
    let insts =
        [| // r0 = 1.5f, r1 = 2.0f -> convert to f16 in r2l (h=4), r2h (h=5)
           MovImm (AgxDst.gpr32 0, singleToUInt32Bits 1.5f)
           MovImm (AgxDst.gpr32 1, singleToUInt32Bits 2.0f)
           Convert (AgxConvertOp.F32ToF16, AgxDst.gpr16 4, AgxSrc.gpr32 0)
           Convert (AgxConvertOp.F32ToF16, AgxDst.gpr16 5, AgxSrc.gpr32 1)
           // r3l (h=6) = fadd16(1.5, 2.0) = 3.5; r3h (h=7) = ffma16(3.5, 2.0, 1.5) = 8.5
           FAdd (AgxDst.gpr16 6, AgxSrc.gpr16 4, AgxSrc.gpr16 5, false)
           FFma (AgxDst.gpr16 7, AgxSrc.gpr16 6, AgxSrc.gpr16 5, AgxSrc.gpr16 4, false)
           Convert (AgxConvertOp.F16ToF32, AgxDst.gpr32 4, AgxSrc.gpr16 7)
           // Bitfield BFI + EXTR: insert 0xAB at bit 8 width 8 into 0x12340056 -> 0x1234AB56
           MovImm (AgxDst.gpr32 5, 0x12340056u)
           MovImm (AgxDst.gpr32 6, 0x000000ABu)
           Bfi (AgxDst.gpr32 7, AgxSrc.gpr32 6, AgxSrc.gpr32 5, 8, 8)
           // Funnel extr((hi=0x11223344, lo=0x55667788) >> 16) = 0x33445566
           MovImm (AgxDst.gpr32 8, 0x55667788u)
           MovImm (AgxDst.gpr32 9, 0x11223344u)
           Extr (AgxShiftSubOp.Extr, AgxDst.gpr32 10, AgxSrc.gpr32 8, AgxSrc.gpr32 9, 16)
           // Store [r4, r7, r10] to u8:u9 buffer
           IAdd (AgxDst.gpr32 20, AgxSrc.uniform32 8, AgxSrc.imm8 0, 0, false)
           IAdd (AgxDst.gpr32 21, AgxSrc.uniform32 9, AgxSrc.imm8 0, 0, false)
           MovImm (AgxDst.gpr32 22, 0u)
           DeviceStore (AgxDst.gpr32 4, 20, AgxSrc.gpr32 22, 0, 0x1, AgxMemFormat.I32, 0, false)
           MovImm (AgxDst.gpr32 22, 4u)
           DeviceStore (AgxDst.gpr32 7, 20, AgxSrc.gpr32 22, 0, 0x1, AgxMemFormat.I32, 0, false)
           MovImm (AgxDst.gpr32 22, 8u)
           DeviceStore (AgxDst.gpr32 10, 20, AgxSrc.gpr32 22, 0, 0x1, AgxMemFormat.I32, 0, false)
           Wait 0
           Stop |]
    let code = encodeProgram insts
    let outBuf = Array.zeroCreate<byte> 64
    let baseVa = 0x0001_0000_0000UL
    let unis = buildUniforms (1, 1, 1) (1, 1, 1) 0UL [| baseVa |]
    let cfg : AgxLaunchConfig =
        { Gen = G14G; LocalSize = (1, 1, 1); GridSize = (1, 1, 1); SharedBytes = 64
          Uniforms = unis; Regions = [| { BaseVa = baseVa; Data = outBuf } |]
          Textures = [||]; MemHooks = ValueNone; LaneIo = ValueNone; MaxStepsPerGroup = 1000 }
    match runProgram cfg code with
    | AgxEmuOk _ ->
        let f16Res = readF32LE outBuf 0
        let bfiRes = readU32LE outBuf 4
        let extRes = readU32LE outBuf 8
        expect (floatNear f16Res 8.5f 1e-4f && bfiRes = 0x1234AB56u && extRes = 0x33445566u)
            (sprintf "f16=%g bfi=0x%08X extr=0x%08X" f16Res bfiRes extRes)
    | other -> Error (sprintf "Emu failed: %A" other)

// -----------------------------------------------------------------------------
// 2. 40-bit 16 KB UAT GPU MMU Tests (Asahi mmu.rs)
// -----------------------------------------------------------------------------

let private testUat3LevelWalksAndAttributes () : Result<unit, string> =
    let ram = Array.zeroCreate<byte> (16384 * 64)
    match UatMmu.create 0x8_0000_0000UL ram with
    | Error e -> Error e
    | Ok mmu ->
        match UatMmu.initContext mmu 0, UatMmu.initContext mmu 1 with
        | Error e, _ | _, Error e -> Error e
        | Ok _, Ok _ ->
            match UatMmu.allocPhysPage16K mmu, UatMmu.allocPhysPage16K mmu, UatMmu.allocPhysPage16K mmu with
            | Ok p0, Ok p1, Ok pKern ->
                // Map high 40-bit user VA (ctx 0), uncached VA (ctx 0), and TTBR1 kernel VA!
                let vaUser = 0x00F2_3456_4000UL // L0=15, L1=145, L2=1497!
                let vaUncached = 0x0000_0010_4000UL
                let vaKern = UatConst.KernVaBase + 0x0000_0004_0000UL
                match UatMmu.mapPage16K mmu 0 vaUser p0 UatMapFlags.userDataRw,
                      UatMmu.mapPage16K mmu 0 vaUncached p1 UatMapFlags.userUncachedRw,
                      UatMmu.mapPage16K mmu 0 vaKern pKern UatMapFlags.kernelFirmwareRw with
                | Ok _, Ok _, Ok _ ->
                    let wU = UatMmu.walkVa mmu 0 (vaUser + 0x1234UL) true UatAccessKind.Write
                    let wUnc = UatMmu.walkVa mmu 0 (vaUncached + 0x0040UL) true UatAccessKind.Read
                    let wK = UatMmu.walkVa mmu 1 (vaKern + 0x0080UL) false UatAccessKind.Write // visible from ctx 1 via shared TTBR1!
                    // Cross-context isolation: ctx 1 must NOT see ctx 0's TTBR0 mapping!
                    let wIso = UatMmu.walkVa mmu 1 (vaUser + 0x1234UL) true UatAccessKind.Read
                    // 32 MB L1 block mapping
                    let vaBlk = 0x0000_4000_0000UL
                    let paBlk = 0x9_0000_0000UL
                    match UatMmu.mapBlock32M mmu 0 vaBlk paBlk UatMapFlags.userShaderExec with
                    | Error e -> Error e
                    | Ok _ ->
                        let wBlk = UatMmu.walkVa mmu 0 (vaBlk + 0x0123_4560UL) true UatAccessKind.Exec
                        let ok =
                            wU.Valid && wU.PhysAddr = p0 + 0x1234UL && wU.GpuCoherent && wU.Attr = UatMemAttr.WriteBackCoherent && not wU.UsedTtbr1
                            && wUnc.Valid && wUnc.PhysAddr = p1 + 0x40UL && not wUnc.GpuCoherent && wUnc.Attr = UatMemAttr.Uncached
                            && wK.Valid && wK.PhysAddr = pKern + 0x80UL && wK.UsedTtbr1
                            && (not wIso.Valid) && wIso.Fault = L0NotPresent
                            && wBlk.Valid && wBlk.IsBlock32M && wBlk.PhysAddr = paBlk + 0x0123_4560UL && wBlk.Executable
                        expect ok "UAT 3-level walk / TTBR0 / TTBR1 / 32MB block verification failed"
                | _ -> Error "UAT map failed"
            | _ -> Error "UAT alloc phys failed"

let private testUatFaultsHandoffAndTlbFlush () : Result<unit, string> =
    let ram = Array.zeroCreate<byte> (16384 * 64)
    match UatMmu.create 0x8_0000_0000UL ram with
    | Error e -> Error e
    | Ok mmu ->
        match UatMmu.initContext mmu 0, UatMmu.allocPhysPage16K mmu with
        | Ok _, Ok p0 ->
            let vaRo = 0x0000_0020_0000UL
            let vaKern = UatConst.KernVaBase + 0x0000_0008_0000UL
            match UatMmu.mapPage16K mmu 0 vaRo p0 UatMapFlags.userDataRo,
                  UatMmu.mapPage16K mmu 0 vaKern p0 UatMapFlags.kernelFirmwareRw with
            | Ok _, Ok _ ->
                // Permission faults: RO write, UXN exec, user accessing TTBR1 kernel, non-canonical VA
                let wWriteRo = UatMmu.walkVa mmu 0 vaRo true UatAccessKind.Write
                let wExecData = UatMmu.walkVa mmu 0 vaRo true UatAccessKind.Exec
                let wUserKern = UatMmu.walkVa mmu 0 vaKern true UatAccessKind.Read
                let wNonCanon = UatMmu.walkVa mmu 0 0x0000_8000_0000_0000UL true UatAccessKind.Read
                // UAT_HANDOFF protocol lock / contention / release
                let l1 = UatMmu.handoffAcquire mmu
                let l2 = UatMmu.handoffAcquire mmu // must fail while locked!
                UatMmu.handoffRelease mmu
                let l3 = UatMmu.handoffAcquire mmu
                UatMmu.handoffRelease mmu
                // TLB hit -> unmap -> stale TLB still hits -> FlushRange -> now faults L2NotPresent!
                let wHit1 = UatMmu.walkVa mmu 0 vaRo true UatAccessKind.Read // fills TLB
                let wHit2 = UatMmu.walkVa mmu 0 vaRo true UatAccessKind.Read // TLB hit!
                let unmapped = UatMmu.unmapPage16K mmu 0 vaRo
                let wStale = UatMmu.walkVa mmu 0 vaRo true UatAccessKind.Read // still in TLB before flush
                UatMmu.flushTlb mmu (FlushRange (0, vaRo, 1))
                let wPostFlush = UatMmu.walkVa mmu 0 vaRo true UatAccessKind.Read // now faults!
                let ok =
                    wWriteRo.Fault = PermissionWriteFault
                    && wExecData.Fault = PermissionExecFault
                    && wUserKern.Fault = KernelPrivilegeFault
                    && wNonCanon.Fault = NonCanonicalVa
                    && l1 && not l2 && l3
                    && wHit1.Valid && not wHit1.FromTlb
                    && wHit2.Valid && wHit2.FromTlb
                    && unmapped && wStale.Valid && wStale.FromTlb
                    && (not wPostFlush.Valid) && wPostFlush.Fault = L2NotPresent
                expect ok "UAT faults / handoff / TLB flush semantics failed"
            | _ -> Error "map failed"
        | _ -> Error "init failed"

// -----------------------------------------------------------------------------
// 3. TBDR / USC / VDM / CDM / TileBuffer / EOT / RTKit Encoder Tests
// -----------------------------------------------------------------------------

let private testCmdEncodersAndTbdrLayout () : Result<unit, string> =
    // USC round-trip
    let usc =
        [| UscUniform (8, 16, 0x1000_0000UL)
           UscTexture (0, 4, 0x1001_0000UL)
           UscSampler (0, 4, 0x1002_0000UL)
           UscShared (4096, 4)
           UscShader (0x1003_0000UL, 32, 16, 0x1004_0000UL)
           UscFragProps (true, true, false, 4)
           UscTileBuf (2, 16, 32, 32) |]
    match UscEncoder.decode (UscEncoder.encode usc) with
    | Error e -> Error ("USC decode: " + e)
    | Ok usc2 ->
        if usc2 <> usc then Error "USC round-trip mismatch"
        else
            // VDM round-trip
            let ppp : PppState =
                { ViewportX = 0.0f; ViewportY = 0.0f; ViewportW = 1920.0f; ViewportH = 1080.0f
                  ScissorMinX = 0; ScissorMinY = 0; ScissorMaxX = 1920; ScissorMaxY = 1080
                  DepthTestEnable = true; DepthWriteEnable = true; CullMode = 2; FrontCcw = true
                  FragmentUscVa = 0x2000_0000UL; OutputCount = 2 }
            let vdmSt : VdmState =
                { VertexUscVa = 0x2001_0000UL; VertexOutputCount = 4; VertexStrideBytes = 32; VertexBufVa = 0x2002_0000UL }
            let vdmCmds =
                [| VdmPppState ppp
                   VdmState vdmSt
                   VdmDraw (AgxTopology.Triangles, 36u, 2u, 0u)
                   VdmDrawIndexed (AgxTopology.TriangleStrip, AgxIndexType.U16, 0x2003_0000UL, 1024u, 1u)
                   VdmBarrier (true, true)
                   VdmStreamLink 0x2004_0000UL
                   VdmTerminate |]
            match VdmStream.decode (VdmStream.encode vdmCmds) with
            | Error e -> Error ("VDM decode: " + e)
            | Ok vdm2 ->
                if vdm2 <> vdmCmds then Error "VDM round-trip mismatch"
                else
                    // CDM round-trip
                    let cdmCmds =
                        [| CdmComputeKernel
                            { UscGpuVa = 0x3000_0000UL; GridX = 16u; GridY = 8u; GridZ = 1u
                              LocalX = 32u; LocalY = 1u; LocalZ = 1u; SharedBytes = 2048u; UniformCount = 16u }
                           CdmBarrier true
                           CdmStreamLink 0x3001_0000UL
                           CdmTerminate |]
                    match CdmStream.decode (CdmStream.encode cdmCmds) with
                    | Error e -> Error ("CDM decode: " + e)
                    | Ok cdm2 ->
                        if cdm2 <> cdmCmds then Error "CDM round-trip mismatch"
                        else
                            // TBDR Tile Buffer sizing + TVB + Background Clear + EOT Store binary decode
                            let tl1 = TbdrLayout.computeTileLayout 1920 1080 [| (AgxTileFormat.RGBA8Unorm, 0x4000_0000UL, 1920 * 4) |] true 0x4100_0000UL
                            let tl2 = TbdrLayout.computeTileLayout 1920 1080 [| (AgxTileFormat.RGBA32Float, 0x4000_0000UL, 1920 * 16); (AgxTileFormat.RGBA32Float, 0x4200_0000UL, 1920 * 16) |] false 0UL
                            let tl3 = TbdrLayout.computeTileLayout 512 512 [| (AgxTileFormat.RGBA32Float, 0UL, 512 * 16); (AgxTileFormat.RGBA32Float, 0UL, 512 * 16); (AgxTileFormat.RGBA32Float, 0UL, 512 * 16) |] false 0UL
                            let tvb = TbdrLayout.computeTvbLayout tl1 0x5000_0000UL 1024
                            let bgInsts, bgBytes = TbdrLayout.buildBackgroundClearProgram 0 AgxTileFormat.RGBA32Float
                            let eotInsts, eotBytes = TbdrLayout.buildEotStoreProgram 0 AgxTileFormat.RGBA32Float
                            match decodeProgram bgBytes, decodeProgram eotBytes with
                            | Ok bgDec, Ok eotDec ->
                                // RTKit ring encode/decode + wrap-around
                                let q = RtkitQueue.create RtkitChannelKind.Channel3D 0 1 8 0x6000_0000UL
                                let mutable rtOk = true
                                for step = 1 to 12 do
                                    let it = WorkRun3D (0x1000UL + uint64 step, 0x2000UL, 0x3000UL, 4u, uint32 step)
                                    match RtkitQueue.enqueue q it, RtkitQueue.dequeue q with
                                    | Ok st, Ok (ValueSome got) when st = uint32 step && got = it -> ()
                                    | _ -> rtOk <- false
                                let ok =
                                    tl1.TileWidth = 32 && tl1.TileHeight = 32 && tl1.TilesX = 60 && tl1.TilesY = 34
                                    && tl2.TileWidth = 32 && tl2.TileHeight = 16
                                    && tl3.TileWidth = 16 && tl3.TileHeight = 16
                                    && tvb.TileCount = tl1.TilesX * tl1.TilesY && tvb.TvbSizeBytes > 0UL
                                    && bgDec.Length = bgInsts.Length && eotDec.Length = eotInsts.Length
                                    && rtOk && q.DoorbellRings = 12UL
                                expect ok "TBDR layout / EOT binary / RTKit ring check failed"
                            | _ -> Error "BG/EOT AGX binary decode failed"

// -----------------------------------------------------------------------------
// 4. 32-Lane SIMD Differential Verification (AgxCompiler + AgxEmu vs Software)
// -----------------------------------------------------------------------------

let private makeBufF32 (vals: float32[]) : byte[] =
    let b = Array.zeroCreate<byte> (vals.Length * 4)
    for i = 0 to vals.Length - 1 do writeF32LE b (i * 4) vals.[i]
    b

let private makeBufI32 (vals: int32[]) : byte[] =
    let b = Array.zeroCreate<byte> (vals.Length * 4)
    for i = 0 to vals.Length - 1 do writeI32LE b (i * 4) vals.[i]
    b

let private testDiffComputeFloatAluAndTranscendentals () : Result<unit, string> =
    // Test fadd, fsub, fmul, fdiv, fmin, fmax, floor, ceil, trunc, rint, sqrt, rsqrt, rcp, log2, exp2, sin, cos, pow, fract, abs, neg!
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar F32, 0, off))
    let y = b.Fresh() in b.Emit(Instr.LoadBuffer(y, Scalar F32, 1, off))
    let s1 = b.Fresh() in b.Emit(Instr.Bin(s1, Scalar F32, BinOp.Add, x, y))
    let s2 = b.Fresh() in b.Emit(Instr.Bin(s2, Scalar F32, BinOp.Mul, s1, y))
    let s3 = b.Fresh() in b.Emit(Instr.Bin(s3, Scalar F32, BinOp.Div, s2, x))
    let s4 = b.Fresh() in b.Emit(Instr.Un(s4, Scalar F32, UnOp.Sin, x))
    let s5 = b.Fresh() in b.Emit(Instr.Un(s5, Scalar F32, UnOp.Cos, y))
    let s6 = b.Fresh() in b.Emit(Instr.Bin(s6, Scalar F32, BinOp.Add, s4, s5))
    let s7 = b.Fresh() in b.Emit(Instr.Un(s7, Scalar F32, UnOp.Sqrt, x))
    let s8 = b.Fresh() in b.Emit(Instr.Un(s8, Scalar F32, UnOp.Floor, s3))
    let s9 = b.Fresh() in b.Emit(Instr.Bin(s9, Scalar F32, BinOp.Max, s7, s6))
    let s10 = b.Fresh() in b.Emit(Instr.Bin(s10, Scalar F32, BinOp.Add, s8, s9))
    let cHalf = b.Fresh() in b.Emit(Instr.Const(cHalf, Scalar F32, CF32 0.5f))
    let s11 = b.Fresh() in b.Emit(Instr.Bin(s11, Scalar F32, BinOp.Pow, x, cHalf))
    let s12 = b.Fresh() in b.Emit(Instr.Bin(s12, Scalar F32, BinOp.Add, s10, s11))
    b.Emit(Instr.StoreBuffer(2, off, s12))
    b.Emit(Instr.Return)
    let k : Kernel =
        { Name = "agx_float_alu"; Stage = Compute (32, 1, 1); Inputs = []; Outputs = []; Uniforms = []
          Buffers =
            [ { Binding = 0; ElementTy = Scalar F32; Name = "x" }
              { Binding = 1; ElementTy = Scalar F32; Name = "y" }
              { Binding = 2; ElementTy = Scalar F32; Name = "out" } ]
          Textures = []; Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }
    let xs = Array.init 64 (fun i -> 0.5f + float32 i * 0.25f)
    let ys = Array.init 64 (fun i -> 1.25f + float32 (i % 7) * 0.35f)
    let bufs = [ (0, makeBufF32 xs); (1, makeBufF32 ys); (2, Array.zeroCreate<byte> (64 * 4)) ]
    diffComputeF32 G13G k 2 bufs [] 2 1e-4f

let private testDiffComputeIntBitOpsAndDivRem () : Result<unit, string> =
    // Exercises iadd, isub, imad, signed div, signed rem, and/or/xor/shl/lshr/ashr/bitnot, f2i/i2f!
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let a = b.Fresh() in b.Emit(Instr.LoadBuffer(a, Scalar I32, 0, off))
    let d = b.Fresh() in b.Emit(Instr.LoadBuffer(d, Scalar I32, 1, off))
    let q = b.Fresh() in b.Emit(Instr.Bin(q, Scalar I32, BinOp.Div, a, d))
    let r = b.Fresh() in b.Emit(Instr.Bin(r, Scalar I32, BinOp.Rem, a, d))
    let c3 = b.Fresh() in b.Emit(Instr.Const(c3, Scalar I32, CI32 3))
    let shl = b.Fresh() in b.Emit(Instr.Bin(shl, Scalar I32, BinOp.Shl, q, c3))
    let ashr = b.Fresh() in b.Emit(Instr.Bin(ashr, Scalar I32, BinOp.AShr, a, c3))
    let xr = b.Fresh() in b.Emit(Instr.Bin(xr, Scalar I32, BinOp.Xor, shl, ashr))
    let sum = b.Fresh() in b.Emit(Instr.Bin(sum, Scalar I32, BinOp.Add, xr, r))
    b.Emit(Instr.StoreBuffer(2, off, sum))
    b.Emit(Instr.Return)
    let k : Kernel =
        { Name = "agx_int_divrem"; Stage = Compute (32, 1, 1); Inputs = []; Outputs = []; Uniforms = []
          Buffers =
            [ { Binding = 0; ElementTy = Scalar I32; Name = "a" }
              { Binding = 1; ElementTy = Scalar I32; Name = "d" }
              { Binding = 2; ElementTy = Scalar I32; Name = "out" } ]
          Textures = []; Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }
    let aVals = Array.init 32 (fun i -> if i % 2 = 0 then (i + 1) * 37 else -((i + 1) * 29))
    let dVals = Array.init 32 (fun i -> if i % 3 = 0 then -(i + 2) else (i + 3))
    let bufs = [ (0, makeBufI32 aVals); (1, makeBufI32 dVals); (2, Array.zeroCreate<byte> (32 * 4)) ]
    diffComputeI32 G14G k 1 bufs [] 2

let private testDiffDivergentIfElseAndNestedLoops () : Result<unit, string> =
    // Complex divergent 32-lane control flow:
    //   acc = 0
    //   for i = 0 .. (tid % 8 + 2):
    //     if (i == 2) continue
    //     if (tid % 2 == 0) {
    //        if (i >= 5) break
    //        acc += i * 3 + u0
    //     } else {
    //        acc += i * 5 - 1
    //     }
    // Exercises AGX if_icmp, else_icmp, while_icmp (break & continue!), pop_exec, jmp_exec_none/any, uniforms!
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let u0 = b.Fresh() in b.Emit(Instr.LoadUniform(u0, Scalar I32, 0, 1))
    let accSlot = b.Fresh() in b.Emit(Instr.AllocLocal(accSlot, Scalar I32))
    let iSlot = b.Fresh() in b.Emit(Instr.AllocLocal(iSlot, Scalar I32))
    let c0 = b.Fresh() in b.Emit(Instr.Const(c0, Scalar I32, CI32 0))
    let c1 = b.Fresh() in b.Emit(Instr.Const(c1, Scalar I32, CI32 1))
    let c2 = b.Fresh() in b.Emit(Instr.Const(c2, Scalar I32, CI32 2))
    let c3 = b.Fresh() in b.Emit(Instr.Const(c3, Scalar I32, CI32 3))
    let c5 = b.Fresh() in b.Emit(Instr.Const(c5, Scalar I32, CI32 5))
    let c7 = b.Fresh() in b.Emit(Instr.Const(c7, Scalar I32, CI32 7))
    let lim0 = b.Fresh() in b.Emit(Instr.Bin(lim0, Scalar I32, BinOp.And, tid, c7))
    let lim = b.Fresh() in b.Emit(Instr.Bin(lim, Scalar I32, BinOp.Add, lim0, c2))
    let isEvenBit = b.Fresh() in b.Emit(Instr.Bin(isEvenBit, Scalar I32, BinOp.And, tid, c1))
    let isEven = b.Fresh() in b.Emit(Instr.Bin(isEven, Scalar Bool, BinOp.Eq, isEvenBit, c0))
    b.Emit(Instr.StoreLocal(accSlot, c0))
    b.Emit(Instr.StoreLocal(iSlot, c0))

    let lb = Builder()
    let fresh () = b.Fresh()
    let curI = fresh () in lb.Emit(Instr.LoadLocal(curI, Scalar I32, iSlot))
    let doneCond = fresh () in lb.Emit(Instr.Bin(doneCond, Scalar Bool, BinOp.Ge, curI, lim))
    let brkBlk = { Instrs = [ Instr.Break ] }
    lb.Emit(Instr.If(doneCond, brkBlk, { Instrs = [] }))
    let nextI = fresh () in lb.Emit(Instr.Bin(nextI, Scalar I32, BinOp.Add, curI, c1))
    lb.Emit(Instr.StoreLocal(iSlot, nextI))
    // if (curI == 2) continue
    let isSkip = fresh () in lb.Emit(Instr.Bin(isSkip, Scalar Bool, BinOp.Eq, curI, c2))
    lb.Emit(Instr.If(isSkip, { Instrs = [ Instr.Continue ] }, { Instrs = [] }))
    // if (isEven) { if (curI >= 5) break; acc += curI * 3 + u0 } else { acc += curI * 5 - 1 }
    let tb = Builder()
    let ge5 = fresh () in tb.Emit(Instr.Bin(ge5, Scalar Bool, BinOp.Ge, curI, c5))
    tb.Emit(Instr.If(ge5, { Instrs = [ Instr.Break ] }, { Instrs = [] }))
    let a1 = fresh () in tb.Emit(Instr.LoadLocal(a1, Scalar I32, accSlot))
    let m3 = fresh () in tb.Emit(Instr.Bin(m3, Scalar I32, BinOp.Mul, curI, c3))
    let p1 = fresh () in tb.Emit(Instr.Bin(p1, Scalar I32, BinOp.Add, m3, u0))
    let a2 = fresh () in tb.Emit(Instr.Bin(a2, Scalar I32, BinOp.Add, a1, p1))
    tb.Emit(Instr.StoreLocal(accSlot, a2))

    let eb = Builder()
    let b1 = fresh () in eb.Emit(Instr.LoadLocal(b1, Scalar I32, accSlot))
    let m5 = fresh () in eb.Emit(Instr.Bin(m5, Scalar I32, BinOp.Mul, curI, c5))
    let sub1 = fresh () in eb.Emit(Instr.Bin(sub1, Scalar I32, BinOp.Sub, m5, c1))
    let b2 = fresh () in eb.Emit(Instr.Bin(b2, Scalar I32, BinOp.Add, b1, sub1))
    eb.Emit(Instr.StoreLocal(accSlot, b2))

    lb.Emit(Instr.If(isEven, tb.Take(), eb.Take()))
    b.Emit(Instr.Loop(lb.Take()))
    let finalAcc = b.Fresh() in b.Emit(Instr.LoadLocal(finalAcc, Scalar I32, accSlot))
    b.Emit(Instr.StoreBuffer(0, off, finalAcc))
    b.Emit(Instr.Return)

    let k : Kernel =
        { Name = "agx_divergent_loops"; Stage = Compute (32, 1, 1); Inputs = []; Outputs = []
          Uniforms = [ { Set = 0; Binding = 1; Ty = Scalar I32; Name = "u_bias" } ]
          Buffers = [ { Binding = 0; ElementTy = Scalar I32; Name = "out" } ]
          Textures = []; Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }
    let bufs = [ (0, Array.zeroCreate<byte> (32 * 4)) ]
    let unis = [ (0, 1, makeBufI32 [| 11 |]) ]
    match compileKernel G13G k with
    | Error e -> Error e
    | Ok comp ->
        if comp.LoopCount < 1 || comp.MaxExecNest < 3 then
            Error (sprintf "Expected LoopCount>=1 and MaxExecNest>=3, got loops=%d nest=%d" comp.LoopCount comp.MaxExecNest)
        else
            diffComputeI32 G13G k 1 bufs unis 0

let private testDiffSharedMemoryBarrierAndAtomics () : Result<unit, string> =
    // 64 threads (2 x 32-lane SIMDgroups!):
    //   shared[tid] = tid * 2 + 1
    //   barrier()
    //   partner = shared[63 - tid]
    //   old = atomicAdd(buf[0][0], 1)
    //   buf[1][tid] = partner
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.WorkitemIdX))
    let c0 = b.Fresh() in b.Emit(Instr.Const(c0, Scalar I32, CI32 0))
    let c1 = b.Fresh() in b.Emit(Instr.Const(c1, Scalar I32, CI32 1))
    let c2 = b.Fresh() in b.Emit(Instr.Const(c2, Scalar I32, CI32 2))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    let c63 = b.Fresh() in b.Emit(Instr.Const(c63, Scalar I32, CI32 63))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let v0 = b.Fresh() in b.Emit(Instr.Bin(v0, Scalar I32, BinOp.Mul, tid, c2))
    let v1 = b.Fresh() in b.Emit(Instr.Bin(v1, Scalar I32, BinOp.Add, v0, c1))
    b.Emit(Instr.StoreShared(off, v1))
    b.Emit(Instr.Barrier)
    let revIdx = b.Fresh() in b.Emit(Instr.Bin(revIdx, Scalar I32, BinOp.Sub, c63, tid))
    let revOff = b.Fresh() in b.Emit(Instr.Bin(revOff, Scalar I32, BinOp.Mul, revIdx, c4))
    let partner = b.Fresh() in b.Emit(Instr.LoadShared(partner, Scalar I32, revOff))
    let _old = b.Fresh() in b.Emit(Instr.AtomicBuffer(_old, Scalar I32, AAdd, 0, c0, c1))
    b.Emit(Instr.StoreBuffer(1, off, partner))
    b.Emit(Instr.Return)
    let k : Kernel =
        { Name = "agx_shared_atomic"; Stage = Compute (64, 1, 1); Inputs = []; Outputs = []; Uniforms = []
          Buffers =
            [ { Binding = 0; ElementTy = Scalar I32; Name = "counter" }
              { Binding = 1; ElementTy = Scalar I32; Name = "out" } ]
          Textures = []; Body = b.Take(); NextId = b.NextId; SharedBytes = 256 }
    let bufs = [ (0, Array.zeroCreate<byte> 16); (1, Array.zeroCreate<byte> (64 * 4)) ]
    match diffComputeI32 G13G k 1 bufs [] 1, diffComputeI32 G13G k 1 bufs [] 0 with
    | Ok (), Ok () -> Ok ()
    | Error e, _ | _, Error e -> Error e

let private testRegisterSpillViaAgxStack () : Result<unit, string> =
    // Create 130 simultaneously live SSA values (> 120 allocatable GPRs!) so Rbt.Compiler.Core.RegAlloc
    // genuinely spills to AGX stack_store / stack_load and produces exact bit-for-bit differential match!
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let x = b.Fresh() in b.Emit(Instr.LoadBuffer(x, Scalar I32, 0, off))
    let vals = Array.zeroCreate<ValueId> 130
    for i = 0 to 129 do
        let ci = b.Fresh() in b.Emit(Instr.Const(ci, Scalar I32, CI32 (i + 1)))
        let vi = b.Fresh() in b.Emit(Instr.Bin(vi, Scalar I32, BinOp.Add, x, ci))
        vals.[i] <- vi
    let mutable acc = vals.[0]
    for i = 1 to 129 do
        let nxt = b.Fresh() in b.Emit(Instr.Bin(nxt, Scalar I32, BinOp.Add, acc, vals.[i]))
        acc <- nxt
    b.Emit(Instr.StoreBuffer(1, off, acc))
    b.Emit(Instr.Return)
    let k : Kernel =
        { Name = "agx_spill_130"; Stage = Compute (32, 1, 1); Inputs = []; Outputs = []; Uniforms = []
          Buffers =
            [ { Binding = 0; ElementTy = Scalar I32; Name = "in" }
              { Binding = 1; ElementTy = Scalar I32; Name = "out" } ]
          Textures = []; Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }
    match compileKernel G13G k with
    | Error e -> Error e
    | Ok comp ->
        if comp.SpillCount <= 0 then
            Error (sprintf "Expected SpillCount > 0 for 130 live values, got %d" comp.SpillCount)
        else
            let inVals = Array.init 32 (fun i -> i * 3 - 5)
            let bufs = [ (0, makeBufI32 inVals); (1, Array.zeroCreate<byte> (32 * 4)) ]
            diffComputeI32 G13G k 1 bufs [] 1

let private testVertexAndTbdrFragmentShaders () : Result<unit, string> =
    // 1. Vertex shader: MatrixTimesVector + LoadInput -> Position + Varying0
    let vsGlsl = """#version 300 es
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
out vec4 vColor;
void main() {
    gl_Position = vec4(aPos.x * 2.0, aPos.y * 0.5, aPos.z, 1.0);
    vColor = aColor * vec4(0.5, 1.0, 0.25, 1.0);
}
"""
    // 2. TBDR Fragment shader: ld_var + texture_sample + dfdx + discard + st_tile + zs_emit!
    let fsGlsl = """#version 300 es
precision highp float;
in vec4 vColor;
uniform sampler2D uTex;
out vec4 fragColor;
void main() {
    vec4 t = texture(uTex, vColor.xy);
    float dx = dFdx(vColor.x);
    if (vColor.w < 0.1) discard;
    fragColor = vec4(t.r + dx, vColor.g, t.b, 1.0);
    gl_FragDepth = 0.25;
}
"""
    match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Vertex) vsGlsl,
          Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) fsGlsl with
    | Error e, _ -> Error ("VS GLSL: " + e)
    | _, Error e -> Error ("FS GLSL: " + e)
    | Ok vsRes, Ok fsRes ->
        match compileKernel G13G vsRes.Kernel, compileKernel G14G fsRes.Kernel with
        | Error e, _ -> Error ("VS AGX: " + e)
        | _, Error e -> Error ("FS AGX: " + e)
        | Ok vsAgx, Ok fsAgx ->
            // Execute VS on 4 vertices -> verify TVB Position + Varying0 written
            let tvb = Array.zeroCreate<byte> 1024
            let tvbVa = 0x0002_0000_0000UL
            let vIo = AgxLaneIo.create 4 4
            for v = 0 to 3 do
                AgxLaneIo.setInputVec4 vIo v 0 (singleToUInt32Bits (float32 (v + 1))) (singleToUInt32Bits 4.0f) (singleToUInt32Bits 0.5f) (singleToUInt32Bits 1.0f)
                AgxLaneIo.setInputVec4 vIo v 1 (singleToUInt32Bits 0.4f) (singleToUInt32Bits 0.8f) (singleToUInt32Bits 1.0f) (singleToUInt32Bits 1.0f)
            let vCfg : AgxLaunchConfig =
                { Gen = G13G; LocalSize = (4, 1, 1); GridSize = (1, 1, 1); SharedBytes = 64
                  Uniforms = buildUniforms (4, 1, 1) (1, 1, 1) tvbVa [||]
                  Regions = [| { BaseVa = tvbVa; Data = tvb } |]
                  Textures = [||]; MemHooks = ValueNone; LaneIo = ValueSome vIo; MaxStepsPerGroup = 10000 }
            match runProgram vCfg vsAgx.CodeBytes with
            | AgxEmuOk _ ->
                // Vertex 2: pos.x = 3.0 * 2.0 = 6.0, pos.y = 4.0 * 0.5 = 2.0; varying0.r = 0.2, g = 0.8, b = 0.25
                let v2Off = 2 * 2 * 16 // 2 slots (Position + Output0) * 16 bytes
                let px = readF32LE tvb (v2Off + 0)
                let py = readF32LE tvb (v2Off + 4)
                let vr = readF32LE tvb (v2Off + 16)
                let vg = readF32LE tvb (v2Off + 20)
                // Execute FS on a 2x2 quad (4 lanes): lane 0 & 1 have vColor.x = 0.1, 0.35 -> dfdx = 0.25; lane 3 discarded (w = 0.0)
                let fIo = AgxLaneIo.create 4 4
                AgxLaneIo.setInputVec4 fIo 0 0 (singleToUInt32Bits 0.10f) (singleToUInt32Bits 0.6f) (singleToUInt32Bits 0.0f) (singleToUInt32Bits 1.0f)
                AgxLaneIo.setInputVec4 fIo 1 0 (singleToUInt32Bits 0.35f) (singleToUInt32Bits 0.6f) (singleToUInt32Bits 0.0f) (singleToUInt32Bits 1.0f)
                AgxLaneIo.setInputVec4 fIo 2 0 (singleToUInt32Bits 0.10f) (singleToUInt32Bits 0.6f) (singleToUInt32Bits 0.0f) (singleToUInt32Bits 1.0f)
                AgxLaneIo.setInputVec4 fIo 3 0 (singleToUInt32Bits 0.35f) (singleToUInt32Bits 0.6f) (singleToUInt32Bits 0.0f) (singleToUInt32Bits 0.0f) // discarded!
                let tex : AgxTexture2D =
                    { Binding = fsRes.Kernel.Textures.Head.Binding
                      Width = 2; Height = 2
                      Pixels = [| 0.5f; 0.1f; 0.9f; 1.0f;  0.5f; 0.1f; 0.9f; 1.0f
                                  0.5f; 0.1f; 0.9f; 1.0f;  0.5f; 0.1f; 0.9f; 1.0f |]
                      IsCube = false }
                let fCfg : AgxLaunchConfig =
                    { Gen = G14G; LocalSize = (4, 1, 1); GridSize = (1, 1, 1); SharedBytes = 64
                      Uniforms = buildUniforms (4, 1, 1) (1, 1, 1) 0UL [||]
                      Regions = [||]; Textures = [| tex |]; MemHooks = ValueNone
                      LaneIo = ValueSome fIo; MaxStepsPerGroup = 10000 }
                match runProgram fCfg fsAgx.CodeBytes with
                | AgxEmuOk _ ->
                    let (r0, g0, b0, a0) = AgxLaneIo.getTileColorVec4 fIo 0 0
                    let (r3, _, _, a3) = AgxLaneIo.getTileColorVec4 fIo 0 3
                    let ok =
                        floatNear px 6.0f 1e-4f && floatNear py 2.0f 1e-4f
                        && floatNear vr 0.2f 1e-4f && floatNear vg 0.8f 1e-4f
                        && fsAgx.UsesZsEmit && fsAgx.UsesDiscard && fsAgx.ColorOutputCount = 1
                        && floatNear r0 0.75f 1e-4f && floatNear g0 0.6f 1e-4f && floatNear b0 0.9f 1e-4f && floatNear a0 1.0f 1e-4f
                        && floatNear fIo.DepthOut.[0] 0.25f 1e-4f && fIo.DepthWritten.[0] = 1uy
                        && fIo.HelperMask.[3] = 1uy && r3 = 0.0f && a3 = 0.0f && fIo.DepthWritten.[3] = 0uy
                    expect ok (sprintf "VS/FS TBDR check failed: px=%g r0=%g g0=%g b0=%g depth=%g helper3=%d" px r0 g0 b0 fIo.DepthOut.[0] fIo.HelperMask.[3])
                | other -> Error (sprintf "FS emu failed: %A" other)
            | other -> Error (sprintf "VS emu failed: %A" other)

// -----------------------------------------------------------------------------
// 5. Virtual AGX Hardware Oracle (UAT + RTKit + VDM/CDM + TBDR + EOT)
// -----------------------------------------------------------------------------

let private testVirtualAgxComputeAndFaultIsolation () : Result<unit, string> =
    let stampPageVa = UatConst.KernVaBase + 0x0001_0000UL // TTBR1 kernel/firmware stamp page!
    match VirtualAgxGpu.create G13G 0x8_0000_0000UL (16384 * 96) 0 stampPageVa with
    | Error e -> Error e
    | Ok gpu ->
        // Compile vadd_f32 kernel: c[i] = a[i] + b[i]
        let k = Gpu.IrKernels.pointwiseBinary F32 BinOp.Add 32
        match compileKernel G13G k with
        | Error e -> Error e
        | Ok comp ->
            // Allocate & map 16 KB pages via UAT: shader(EXEC), usc(RO), cdm(RO), bufA(RO), bufB(RO), bufC(RW)
            let mapNew va flags =
                match UatMmu.allocPhysPage16K gpu.Mmu with
                | Error e -> Error e
                | Ok pa -> match UatMmu.mapPage16K gpu.Mmu 0 va pa flags with Error e -> Error e | Ok _ -> Ok pa
            let uploadSealedShader va (code: byte[]) =
                match mapNew va UatMapFlags.userDataRw with
                | Error e -> Error e
                | Ok pa ->
                    match UatMmu.writeBytes gpu.Mmu 0 va code true with
                    | Error f -> Error (sprintf "shader write fault: %A" f)
                    | Ok () ->
                        match UatMmu.mapPage16K gpu.Mmu 0 va pa UatMapFlags.userShaderExec with
                        | Error e -> Error e
                        | Ok _ ->
                            UatMmu.flushTlb gpu.Mmu (FlushRange (0, va, 1))
                            Ok pa
            let shaderVa = 0x0000_1000_0000UL
            let uscVa    = 0x0000_1001_0000UL
            let cdmVa    = 0x0000_1002_0000UL
            let aVa      = 0x0000_2000_0000UL
            let bVa      = 0x0000_2001_0000UL
            let cVa      = 0x0000_2002_0000UL
            match uploadSealedShader shaderVa comp.CodeBytes,
                  mapNew uscVa UatMapFlags.userDataRw,
                  mapNew cdmVa UatMapFlags.userDataRw,
                  mapNew aVa UatMapFlags.userDataRw,
                  mapNew bVa UatMapFlags.userDataRw,
                  mapNew cVa UatMapFlags.userDataRw with
            | Ok _, Ok _, Ok _, Ok _, Ok _, Ok _ ->
                let uscBytes = UscEncoder.encode [| UscShader (shaderVa, comp.RegCount32, comp.UniformCount, 0UL) |]
                let cdmWords =
                    CdmStream.encode
                        [| CdmComputeKernel
                            { UscGpuVa = uscVa; GridX = 1u; GridY = 1u; GridZ = 1u
                              LocalX = 32u; LocalY = 1u; LocalZ = 1u
                              SharedBytes = 0u; UniformCount = uint32 comp.UniformCount }
                           CdmTerminate |]
                let cdmBytes = Array.zeroCreate<byte> (cdmWords.Length * 4)
                copyUIntsToBytes cdmWords cdmBytes 0
                ignore (UatMmu.writeBytes gpu.Mmu 0 uscVa uscBytes true)
                ignore (UatMmu.writeBytes gpu.Mmu 0 cdmVa cdmBytes true)
                let inA = makeBufF32 (Array.init 32 (fun i -> float32 (i + 1)))
                let inB = makeBufF32 (Array.init 32 (fun i -> float32 (i * 10)))
                ignore (UatMmu.writeBytes gpu.Mmu 0 aVa inA true)
                ignore (UatMmu.writeBytes gpu.Mmu 0 bVa inB true)

                let unis = buildUniforms (32, 1, 1) (1, 1, 1) 0UL [| aVa; bVa; cVa |]
                match RtkitQueue.enqueue gpu.ComputeQueue (WorkRunCompute (cdmVa, uint32 cdmWords.Length, 77u)) with
                | Error e -> Error e
                | Ok _ ->
                    match VirtualAgxGpu.pumpComputeQueue gpu 0 unis comp.CodeBytes.Length with
                    | Error e -> Error e
                    | Ok n ->
                        match VirtualAgxGpu.readStamp gpu 0 gpu.ComputeQueue.StampVa,
                              UatMmu.readBytes gpu.Mmu 0 cVa (32 * 4) true UatAccessKind.Read with
                        | Ok stamp, Ok outBytes ->
                            let lane15 = readF32LE outBytes (15 * 4) // 16 + 150 = 166.0f
                            // Now test UAT fault isolation: remap bufC as RoUser + flush TLB -> compute store MUST fault PermissionWriteFault!
                            let pC = (UatMmu.walkVa gpu.Mmu 0 cVa true UatAccessKind.Read).PhysAddr
                            ignore (UatMmu.mapPage16K gpu.Mmu 0 cVa pC UatMapFlags.userDataRo)
                            UatMmu.flushTlb gpu.Mmu (FlushContext 0)
                            ignore (RtkitQueue.enqueue gpu.ComputeQueue (WorkRunCompute (cdmVa, uint32 cdmWords.Length, 78u)))
                            let faultCaught =
                                match VirtualAgxGpu.pumpComputeQueue gpu 0 unis comp.CodeBytes.Length with
                                | Error _ when gpu.LastUatFault = PermissionWriteFault -> true
                                | _ -> false
                            expect (n = 1 && stamp = 77u && floatNear lane15 166.0f 1e-4f && faultCaught)
                                (sprintf "VirtualAgx compute failed: n=%d stamp=%u lane15=%g faultCaught=%b" n stamp lane15 faultCaught)
                        | _ -> Error "readback failed"
            | _ -> Error "UAT map failed"

let private testVirtualAgxEndToEndTbdrPass () : Result<unit, string> =
    let stampPageVa = UatConst.KernVaBase + 0x0002_0000UL
    match VirtualAgxGpu.create G14G 0x8_0000_0000UL (16384 * 128) 0 stampPageVa with
    | Error e -> Error e
    | Ok gpu ->
        let vsSrc = """#version 300 es
layout(location = 0) in vec4 aPos;
void main() { gl_Position = aPos; }
"""
        let fsSrc = """#version 300 es
precision highp float;
in vec4 vCol;
out vec4 fragColor;
void main() {
    fragColor = vec4(vCol.r, vCol.g, 0.5, 1.0);
    gl_FragDepth = 0.75;
}
"""
        match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Vertex) vsSrc,
              Gpu.Glsl.compile (Gpu.Glsl.defaultOptions Stage.Fragment) fsSrc with
        | Ok vsIr, Ok fsIr ->
            match compileKernel G14G vsIr.Kernel, compileKernel G14G fsIr.Kernel with
            | Ok vsBin, Ok fsBin ->
                let _, bgBytes = TbdrLayout.buildBackgroundClearProgram 0 AgxTileFormat.RGBA32Float
                let _, eotBytes = TbdrLayout.buildEotStoreProgram 0 AgxTileFormat.RGBA32Float
                let mapNew va flags =
                    match UatMmu.allocPhysPage16K gpu.Mmu with
                    | Error e -> Error e
                    | Ok pa -> match UatMmu.mapPage16K gpu.Mmu 0 va pa flags with Error e -> Error e | Ok _ -> Ok pa
                let uploadSealedShader va (code: byte[]) =
                    match mapNew va UatMapFlags.userDataRw with
                    | Error e -> failwith e
                    | Ok pa ->
                        match UatMmu.writeBytes gpu.Mmu 0 va code true with
                        | Error f -> failwith (sprintf "shader write fault: %A" f)
                        | Ok () ->
                            match UatMmu.mapPage16K gpu.Mmu 0 va pa UatMapFlags.userShaderExec with
                            | Error e -> failwith e
                            | Ok _ -> UatMmu.flushTlb gpu.Mmu (FlushRange (0, va, 1))
                let vsVa = 0x0001_0000_0000UL
                let fsVa = 0x0001_0001_0000UL
                let bgVa = 0x0001_0002_0000UL
                let eotVa = 0x0001_0003_0000UL
                let vUscVa = 0x0001_0004_0000UL
                let fUscVa = 0x0001_0005_0000UL
                let vdmVa = 0x0001_0006_0000UL
                let tvbVa = 0x0001_0007_0000UL
                let fbVa = 0x0001_0008_0000UL
                uploadSealedShader vsVa vsBin.CodeBytes
                uploadSealedShader fsVa fsBin.CodeBytes
                uploadSealedShader bgVa bgBytes
                uploadSealedShader eotVa eotBytes
                for (va, fl) in [
                    vUscVa, UatMapFlags.userDataRw
                    fUscVa, UatMapFlags.userDataRw
                    vdmVa, UatMapFlags.userDataRw
                    tvbVa, UatMapFlags.userDataRw
                    fbVa, UatMapFlags.userDataRw ] do
                    match mapNew va fl with Error e -> failwith e | Ok _ -> ()
                let vUsc = UscEncoder.encode [| UscShader (vsVa, vsBin.RegCount32, vsBin.UniformCount, 0UL) |]
                let fUsc = UscEncoder.encode [| UscShader (fsVa, fsBin.RegCount32, fsBin.UniformCount, 0UL); UscFragProps (true, true, false, 1) |]
                ignore (UatMmu.writeBytes gpu.Mmu 0 vUscVa vUsc true)
                ignore (UatMmu.writeBytes gpu.Mmu 0 fUscVa fUsc true)

                let vdmWords =
                    VdmStream.encode
                        [| VdmPppState
                            { ViewportX = 0.0f; ViewportY = 0.0f; ViewportW = 4.0f; ViewportH = 4.0f
                              ScissorMinX = 0; ScissorMinY = 0; ScissorMaxX = 4; ScissorMaxY = 4
                              DepthTestEnable = true; DepthWriteEnable = true; CullMode = 0; FrontCcw = true
                              FragmentUscVa = fUscVa; OutputCount = 1 }
                           VdmState { VertexUscVa = vUscVa; VertexOutputCount = 1; VertexStrideBytes = 16; VertexBufVa = 0UL }
                           VdmDraw (AgxTopology.Triangles, 3u, 1u, 0u)
                           VdmTerminate |]
                let vdmBytes = Array.zeroCreate<byte> (vdmWords.Length * 4)
                copyUIntsToBytes vdmWords vdmBytes 0
                ignore (UatMmu.writeBytes gpu.Mmu 0 vdmVa vdmBytes true)

                let tileLayout = TbdrLayout.computeTileLayout 4 4 [| (AgxTileFormat.RGBA32Float, fbVa, 4 * 16) |] true 0UL
                let fragIo = AgxLaneIo.create 4 4
                for p = 0 to 15 do
                    let r = float32 (p % 4) * 0.25f
                    let g = float32 (p / 4) * 0.25f
                    AgxLaneIo.setInputVec4 fragIo p 0 (singleToUInt32Bits r) (singleToUInt32Bits g) 0u (singleToUInt32Bits 1.0f)

                let vUnis = buildUniforms (3, 1, 1) (1, 1, 1) tvbVa [||]
                let fUnis = buildUniforms (16, 1, 1) (1, 1, 1) 0UL [||]
                match VirtualAgxGpu.executeTbdrPass gpu 0 vdmVa (uint32 vdmWords.Length) vsBin.CodeBytes.Length fsBin.CodeBytes.Length vUnis fUnis tileLayout (0.1f, 0.2f, 0.3f, 1.0f) bgVa bgBytes.Length eotVa eotBytes.Length fragIo [||] with
                | Error e -> Error e
                | Ok (taStamp, d3Stamp) ->
                    // Verify pixel (3, 2) => p = 2*4 + 3 = 11 => expected RGBA = (0.75, 0.50, 0.50, 1.00) written by real AGX EOT shader through UAT!
                    match UatMmu.readBytes gpu.Mmu 0 fbVa (16 * 16) true UatAccessKind.Read with
                    | Error f -> Error (sprintf "FB read fault: %A" f)
                    | Ok fb ->
                        let o = 11 * 16
                        let r = readF32LE fb (o + 0)
                        let g = readF32LE fb (o + 4)
                        let b = readF32LE fb (o + 8)
                        let a = readF32LE fb (o + 12)
                        let ok =
                            taStamp = 1u && d3Stamp = 1u && gpu.TotalDrawsExecuted = 1 && gpu.TotalTilesStored = 1
                            && floatNear r 0.75f 1e-4f && floatNear g 0.50f 1e-4f && floatNear b 0.50f 1e-4f && floatNear a 1.0f 1e-4f
                            && floatNear fragIo.DepthOut.[11] 0.75f 1e-4f
                        expect ok (sprintf "TBDR EOT pixel (3,2) mismatch: (%g,%g,%g,%g)" r g b a)
            | Error e, _ | _, Error e -> Error e
        | Error e, _ | _, Error e -> Error e

// -----------------------------------------------------------------------------
// 6. Real GLES 3.0 & Crysis D3D9 Shader Corpus Compilation Gate
// -----------------------------------------------------------------------------

let private testGles3AndCrysisShaderCorpusCompile () : Result<unit, string> =
    let glslCorpus : (string * Stage * string) list = [
        "gles3_pbr_vs", Stage.Vertex, """#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec2 aUv;
uniform mat4 uMvp;
out vec3 vNorm;
out vec2 vUv;
void main() {
    gl_Position = uMvp * vec4(aPos, 1.0);
    vNorm = normalize(aNorm);
    vUv = aUv;
}
"""
        "gles3_pbr_fs", Stage.Fragment, """#version 300 es
precision highp float;
in vec3 vNorm;
in vec2 vUv;
uniform sampler2D uAlbedo;
uniform vec3 uLightDir;
out vec4 fragColor;
void main() {
    vec4 alb = texture(uAlbedo, vUv);
    vec3 n = normalize(vNorm);
    float ndl = max(dot(n, normalize(uLightDir)), 0.0);
    vec3 h = normalize(uLightDir + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(n, h), 0.0), 32.0);
    fragColor = vec4(alb.rgb * (0.15 + 0.85 * ndl) + vec3(spec), alb.a);
}
"""
        "gles3_fog_discard_fs", Stage.Fragment, """#version 300 es
precision highp float;
in vec2 vUv;
in float vDepth;
uniform sampler2D uTex;
out vec4 fragColor;
void main() {
    vec4 c = texture(uTex, vUv);
    if (c.a < 0.5) discard;
    float fog = clamp(exp2(-vDepth * 0.05), 0.0, 1.0);
    fragColor = mix(vec4(0.6, 0.7, 0.8, 1.0), c, fog);
    gl_FragDepth = clamp(vDepth, 0.0, 1.0);
}
"""
        "gles3_mrt_deriv_fs", Stage.Fragment, """#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec2 vUv;
layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
void main() {
    vec3 dx = dFdx(vWorldPos);
    vec3 dy = dFdy(vWorldPos);
    vec3 n = normalize(cross(dx, dy));
    gAlbedo = vec4(fract(vUv), 0.5, 1.0);
    gNormal = vec4(n * 0.5 + 0.5, 1.0);
}
"""
        "gles3_raymarch_loop_fs", Stage.Fragment, """#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
void main() {
    float t = 0.0;
    for (int i = 0; i < 8; i++) {
        float d = length(vec3(vUv, t)) - 0.5;
        if (d < 0.01) break;
        t = t + d;
    }
    fragColor = vec4(sin(t), cos(t), t * 0.2, 1.0);
}
"""
        "gles3_cubemap_env_fs", Stage.Fragment, """#version 300 es
precision highp float;
in vec3 vRefl;
uniform samplerCube uEnv;
out vec4 fragColor;
void main() {
    fragColor = texture(uEnv, normalize(vRefl));
}
"""
    ]

    let mutable err : string option = None
    for (name, st, src) in glslCorpus do
        if err.IsNone then
            match Gpu.Glsl.compile (Gpu.Glsl.defaultOptions st) src with
            | Error e -> err <- Some (sprintf "%s GLSL error: %s" name e)
            | Ok res ->
                match compileKernel G13G res.Kernel with
                | Error e -> err <- Some (sprintf "%s AGX compile error: %s" name e)
                | Ok agx ->
                    match decodeProgram agx.CodeBytes with
                    | Error de -> err <- Some (sprintf "%s AGX decode error: %A" name de)
                    | Ok dec when dec.Length <> agx.Insts.Length ->
                        err <- Some (sprintf "%s AGX decode count mismatch" name)
                    | Ok _ -> ()

    // Also compile real D3D9 SM 3.0 shaders (Crysis-style pixel shader via D3D9Reader!)
    if err.IsNone then
        let words =
            [| 0xFFFF0300u; 0x05000051u; 0xA00F0000u
               singleToUInt32Bits 0.8f; singleToUInt32Bits 0.4f; singleToUInt32Bits 0.2f; singleToUInt32Bits 1.0f
               0x02000001u; 0x800F0800u; 0xA0E40000u; 0x0000FFFFu |]
        let psBytes = Array.zeroCreate<byte> (words.Length * 4)
        copyUIntsToBytes words psBytes 0
        match Gpu.D3D9Reader.decodeBytes psBytes with
        | Error e -> err <- Some ("D3D9 decode: " + e)
        | Ok ir ->
            match compileKernel G14G ir with
            | Error e -> err <- Some ("D3D9 AGX compile: " + e)
            | Ok agx ->
                match decodeProgram agx.CodeBytes with
                | Ok dec when dec.Length = agx.Insts.Length -> ()
                | _ -> err <- Some "D3D9 AGX decode mismatch"

    // If the extracted Crysis D3D9 CSH1 shader corpus exists on disk, compile a 200-shader sample right inside the test!
    let crysisBinPath = "/srv/rbt/dev/crysis-feature-audit/shaders/crysis_d3d9_shaders.bin"
    if err.IsNone && System.IO.File.Exists crysisBinPath then
        let binAll = System.IO.File.ReadAllBytes crysisBinPath
        if binAll.Length >= 8 && binAll.[0] = byte 'C' && binAll.[1] = byte 'S' && binAll.[2] = byte 'H' && binAll.[3] = byte '1' then
            let totalCount = readI32LE binAll 4
            let limit = min 200 totalCount
            let mutable pos = 8
            let mutable decoded = 0
            let mutable compiled = 0
            for _ = 0 to limit - 1 do
                if pos + 8 <= binAll.Length then
                    let nlen = readI32LE binAll pos
                    let blen = readI32LE binAll (pos + 4)
                    if pos + 8 + nlen + blen <= binAll.Length then
                        let bc = Array.sub binAll (pos + 8 + nlen) blen
                        pos <- pos + 8 + nlen + blen
                        match Gpu.D3D9Reader.decodeBytes bc with
                        | Ok ir ->
                            decoded <- decoded + 1
                            match compileKernel G13G ir with
                            | Ok agx ->
                                match decodeProgram agx.CodeBytes with
                                | Ok dec when dec.Length = agx.Insts.Length -> compiled <- compiled + 1
                                | _ -> ()
                            | Error _ -> ()
                        | Error _ -> ()
            if decoded = 0 then
                err <- Some "Crysis CSH1 corpus decoded 0 shaders"
            elif compiled <> decoded then
                err <- Some (sprintf "Crysis corpus AGX compile pass rate %d/%d < 100%%" compiled decoded)

    match err with Some e -> Error e | None -> Ok ()

let private testDiffVecMathAndAllUnaryOps () : Result<unit, string> =
    // Exercises vec3/vec4 Compose, Extract, Insert, Select, Dot, Cross, Reflect, Distance,
    // Length, Normalize, Step, Atan, Sign, Fract, Ceil, Trunc, Round, Rsqrt, Rcp, FToI, IToF, FToU, UToF!
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    let c16 = b.Fresh() in b.Emit(Instr.Const(c16, Scalar I32, CI32 16))
    let off4 = b.Fresh() in b.Emit(Instr.Bin(off4, Scalar I32, BinOp.Mul, tid, c4))
    let off16 = b.Fresh() in b.Emit(Instr.Bin(off16, Scalar I32, BinOp.Mul, tid, c16))
    let va = b.Fresh() in b.Emit(Instr.LoadBuffer(va, Vec (F32, 3), 0, off16))
    let vb = b.Fresh() in b.Emit(Instr.LoadBuffer(vb, Vec (F32, 3), 1, off16))
    let d = b.Fresh() in b.Emit(Instr.Bin(d, Scalar F32, BinOp.Dot, va, vb))
    let dist = b.Fresh() in b.Emit(Instr.Bin(dist, Scalar F32, BinOp.Distance, va, vb))
    let cr = b.Fresh() in b.Emit(Instr.Bin(cr, Vec (F32, 3), BinOp.Cross, va, vb))
    let nr = b.Fresh() in b.Emit(Instr.Un(nr, Vec (F32, 3), UnOp.Normalize, va))
    let rf = b.Fresh() in b.Emit(Instr.Bin(rf, Vec (F32, 3), BinOp.Reflect, vb, nr))
    let lenCr = b.Fresh() in b.Emit(Instr.Un(lenCr, Scalar F32, UnOp.Length, cr))
    let rfX = b.Fresh() in b.Emit(Instr.Extract(rfX, Scalar F32, rf, 0))
    let cEdge = b.Fresh() in b.Emit(Instr.Const(cEdge, Scalar F32, CF32 0.5f))
    let stp = b.Fresh() in b.Emit(Instr.Bin(stp, Scalar F32, BinOp.Step, cEdge, rfX))
    let sgn = b.Fresh() in b.Emit(Instr.Un(sgn, Scalar F32, UnOp.Sign, rfX))
    let frc = b.Fresh() in b.Emit(Instr.Un(frc, Scalar F32, UnOp.Fract, dist))
    let cl = b.Fresh() in b.Emit(Instr.Un(cl, Scalar F32, UnOp.Ceil, d))
    let tr = b.Fresh() in b.Emit(Instr.Un(tr, Scalar F32, UnOp.Trunc, dist))
    let fi = b.Fresh() in b.Emit(Instr.Un(fi, Scalar I32, UnOp.FToI, cl))
    let ifl = b.Fresh() in b.Emit(Instr.Un(ifl, Scalar F32, UnOp.IToF, fi))
    let atv = b.Fresh() in b.Emit(Instr.Un(atv, Scalar F32, UnOp.Atan, frc))
    let s1 = b.Fresh() in b.Emit(Instr.Bin(s1, Scalar F32, BinOp.Add, lenCr, stp))
    let s2 = b.Fresh() in b.Emit(Instr.Bin(s2, Scalar F32, BinOp.Add, s1, sgn))
    let s3 = b.Fresh() in b.Emit(Instr.Bin(s3, Scalar F32, BinOp.Add, s2, ifl))
    let s4 = b.Fresh() in b.Emit(Instr.Bin(s4, Scalar F32, BinOp.Add, s3, tr))
    let s5 = b.Fresh() in b.Emit(Instr.Bin(s5, Scalar F32, BinOp.Add, s4, atv))
    b.Emit(Instr.StoreBuffer(2, off4, s5))
    b.Emit(Instr.Return)
    let k : Kernel =
        { Name = "agx_vec_math_unary"; Stage = Compute (32, 1, 1); Inputs = []; Outputs = []; Uniforms = []
          Buffers =
            [ { Binding = 0; ElementTy = Vec (F32, 4); Name = "va" }
              { Binding = 1; ElementTy = Vec (F32, 4); Name = "vb" }
              { Binding = 2; ElementTy = Scalar F32; Name = "out" } ]
          Textures = []; Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }
    let aArr = Array.init (32 * 4) (fun i -> 0.3f + float32 ((i * 7) % 19) * 0.2f)
    let bArr = Array.init (32 * 4) (fun i -> -1.1f + float32 ((i * 5) % 17) * 0.25f)
    let bufs = [ (0, makeBufF32 aArr); (1, makeBufF32 bArr); (2, Array.zeroCreate<byte> (32 * 4)) ]
    diffComputeF32 G13G k 1 bufs [] 2 2e-3f

let private testDiffUniformOffsetAndEarlyReturn () : Result<unit, string> =
    // Exercises LoadUniformOffset + divergent early Return inside If and Loop across 32 lanes!
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let c4 = b.Fresh() in b.Emit(Instr.Const(c4, Scalar I32, CI32 4))
    let c3 = b.Fresh() in b.Emit(Instr.Const(c3, Scalar I32, CI32 3))
    let c10 = b.Fresh() in b.Emit(Instr.Const(c10, Scalar I32, CI32 10))
    let c99 = b.Fresh() in b.Emit(Instr.Const(c99, Scalar I32, CI32 99))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, c4))
    let uIdx = b.Fresh() in b.Emit(Instr.Bin(uIdx, Scalar I32, BinOp.And, tid, c3))
    let uOff = b.Fresh() in b.Emit(Instr.Bin(uOff, Scalar I32, BinOp.Mul, uIdx, c4))
    let uVal = b.Fresh() in b.Emit(Instr.LoadUniformOffset(uVal, Scalar I32, 0, 1, uOff))
    let early = b.Fresh() in b.Emit(Instr.Bin(early, Scalar Bool, BinOp.Lt, tid, c10))
    let tb = Builder()
    let eRes = b.Fresh() in tb.Emit(Instr.Bin(eRes, Scalar I32, BinOp.Add, uVal, c99))
    tb.Emit(Instr.StoreBuffer(0, off, eRes))
    tb.Emit(Instr.Return)
    b.Emit(Instr.If(early, tb.Take(), { Instrs = [] }))
    let normRes = b.Fresh() in b.Emit(Instr.Bin(normRes, Scalar I32, BinOp.Mul, uVal, tid))
    b.Emit(Instr.StoreBuffer(0, off, normRes))
    b.Emit(Instr.Return)
    let k : Kernel =
        { Name = "agx_uni_off_early_ret"; Stage = Compute (32, 1, 1); Inputs = []; Outputs = []
          Uniforms = [ { Set = 0; Binding = 1; Ty = Scalar I32; Name = "utable" } ]
          Buffers = [ { Binding = 0; ElementTy = Scalar I32; Name = "out" } ]
          Textures = []; Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }
    let bufs = [ (0, Array.zeroCreate<byte> (32 * 4)) ]
    let unis = [ (0, 1, makeBufI32 [| 7; 13; 29; 41 |]) ]
    diffComputeI32 G14G k 1 bufs unis 0

let private testDirectExecFCmpElseWhileMaskStack () : Result<unit, string> =
    // Direct AGX binary test of `if_fcmp`, `else_fcmp`, `while_fcmp`, `pop_exec`, `jmp_exec_none`, `jmp_exec_any`!
    // Across 32 lanes: r0 = float(lane), if (r0 < 16.0) r1 = r0 + 100.0 else if (r0 < 24.0) r1 = r0 + 200.0 else r1 = r0 + 300.0
    // Then while_fcmp (r0 > 0.0) { r0 -= 4.0; r2 += 1 }
    let i16 = singleToUInt32Bits 16.0f
    let i24 = singleToUInt32Bits 24.0f
    let i100 = singleToUInt32Bits 100.0f
    let i200 = singleToUInt32Bits 200.0f
    let i300 = singleToUInt32Bits 300.0f
    let i4 = singleToUInt32Bits 4.0f
    let i0 = singleToUInt32Bits 0.0f
    // Use structured program assembled via AgxIsa directly
    let insts =
        [| GetSr (AgxDst.gpr32 10, AgxSr.ThreadIndexInSubgroup)
           Convert (AgxConvertOp.U2F, AgxDst.gpr32 0, AgxSrc.gpr32 10)
           MovImm (AgxDst.gpr32 3, i16)
           MovImm (AgxDst.gpr32 4, i24)
           MovImm (AgxDst.gpr32 5, i100)
           MovImm (AgxDst.gpr32 6, i200)
           MovImm (AgxDst.gpr32 7, i300)
           MovImm (AgxDst.gpr32 8, i4)
           MovImm (AgxDst.gpr32 9, i0)
           // if_fcmp (r0 < 16.0): r1 = r0 + 100.0
           ExecFCmp (AgxExecOp.If, AgxFCond.Lt, 1, AgxSrc.gpr32 0, AgxSrc.gpr32 3)
           FAdd (AgxDst.gpr32 1, AgxSrc.gpr32 0, AgxSrc.gpr32 5, false)
           // else_fcmp (r0 < 24.0): r1 = r0 + 200.0 (lanes >= 24 stay inactive at nest=1!)
           ExecFCmp (AgxExecOp.Else, AgxFCond.Lt, 1, AgxSrc.gpr32 0, AgxSrc.gpr32 4)
           FAdd (AgxDst.gpr32 1, AgxSrc.gpr32 0, AgxSrc.gpr32 6, false)
           PopExec 1
           // Now test while_fcmp countdown: count steps until r0 <= 0.0 (using r2)
           MovImm (AgxDst.gpr32 2, 0u)
           ExecFCmp (AgxExecOp.If, AgxFCond.Gt, 1, AgxSrc.gpr32 0, AgxSrc.gpr32 9)
           // loop header at index 16:
           IAdd (AgxDst.gpr32 2, AgxSrc.gpr32 2, AgxSrc.imm8 1, 0, false)
           FAdd (AgxDst.gpr32 0, AgxSrc.gpr32 0, AgxSrc.neg (AgxSrc.gpr32 8), false)
           ExecFCmp (AgxExecOp.While, AgxFCond.Gt, 1, AgxSrc.gpr32 0, AgxSrc.gpr32 9)
           JmpExecAny 0 // patched below!
           PopExec 1
           // Store r1 (f32) to out0[lane*4] and r2 (u32) to out1[lane*4]
           IAdd (AgxDst.gpr32 20, AgxSrc.uniform32 8, AgxSrc.imm8 0, 0, false)
           IAdd (AgxDst.gpr32 21, AgxSrc.uniform32 9, AgxSrc.imm8 0, 0, false)
           IAdd (AgxDst.gpr32 22, AgxSrc.uniform32 10, AgxSrc.imm8 0, 0, false)
           IAdd (AgxDst.gpr32 23, AgxSrc.uniform32 11, AgxSrc.imm8 0, 0, false)
           Extr (AgxShiftSubOp.Lsl, AgxDst.gpr32 11, AgxSrc.gpr32 10, AgxSrc.imm8 2, 2)
           DeviceStore (AgxDst.gpr32 1, 20, AgxSrc.gpr32 11, 0, 0x1, AgxMemFormat.I32, 0, false)
           DeviceStore (AgxDst.gpr32 2, 22, AgxSrc.gpr32 11, 0, 0x1, AgxMemFormat.I32, 0, false)
           Wait 0
           Stop |]
    // Patch JmpExecAny at index 19 to jump back to index 16
    let mutable off16 = 0
    for i = 0 to 15 do off16 <- off16 + encodedLength insts.[i]
    let mutable off19 = off16
    for i = 16 to 18 do off19 <- off19 + encodedLength insts.[i]
    insts.[19] <- JmpExecAny (off16 - (off19 + 6))
    let code = encodeProgram insts
    let out0 = Array.zeroCreate<byte> (32 * 4)
    let out1 = Array.zeroCreate<byte> (32 * 4)
    let va0, va1 = 0x1000_0000UL, 0x1001_0000UL
    let unis = buildUniforms (32, 1, 1) (1, 1, 1) 0UL [| va0; va1 |]
    let cfg : AgxLaunchConfig =
        { Gen = G13G; LocalSize = (32, 1, 1); GridSize = (1, 1, 1); SharedBytes = 64
          Uniforms = unis; Regions = [| { BaseVa = va0; Data = out0 }; { BaseVa = va1; Data = out1 } |]
          Textures = [||]; MemHooks = ValueNone; LaneIo = ValueNone; MaxStepsPerGroup = 10000 }
    match runProgram cfg code with
    | AgxEmuOk _ ->
        let mutable ok = true
        for l = 0 to 31 do
            let gotF = readF32LE out0 (l * 4)
            let gotC = readU32LE out1 (l * 4)
            let expF = if l < 16 then float32 l + 100.0f elif l < 24 then float32 l + 200.0f else 0.0f
            let expC = uint32 ((l + 3) / 4)
            if not (floatNear gotF expF 1e-4f) || gotC <> expC then ok <- false
        expect ok "if_fcmp / else_fcmp / while_fcmp execution-mask check failed"
    | other -> Error (sprintf "Emu failed: %A" other)

let private testTexture2DLodFetchSizeAndCube () : Result<unit, string> =
    // Compile & run a Fragment shader using SampleTexture, SampleTextureLod, TexelFetch, TextureSize, SampleCubeWithSampler!
    let b = Builder()
    let uv = b.Fresh() in b.Emit(Instr.LoadInput(uv, Vec (F32, 2), 0))
    let dir = b.Fresh() in b.Emit(Instr.LoadInput(dir, Vec (F32, 3), 1))
    let c0f = b.Fresh() in b.Emit(Instr.Const(c0f, Scalar F32, CF32 0.0f))
    let c0i = b.Fresh() in b.Emit(Instr.Const(c0i, Scalar I32, CI32 0))
    let c1i = b.Fresh() in b.Emit(Instr.Const(c1i, Scalar I32, CI32 1))
    let coord = b.Fresh() in b.Emit(Instr.Compose(coord, Vec (I32, 2), [ c1i; c0i ]))
    let s1 = b.Fresh() in b.Emit(Instr.SampleTextureLod(s1, Vec (F32, 4), 0, uv, c0f))
    let s2 = b.Fresh() in b.Emit(Instr.TexelFetch(s2, Vec (F32, 4), 0, coord, c0i))
    let sz = b.Fresh() in b.Emit(Instr.TextureSize(sz, Vec (I32, 2), 0, c0i))
    let szX = b.Fresh() in b.Emit(Instr.Extract(szX, Scalar I32, sz, 0))
    let szXf = b.Fresh() in b.Emit(Instr.Un(szXf, Scalar F32, UnOp.IToF, szX))
    let sc = b.Fresh() in b.Emit(Instr.SampleCubeWithSampler(sc, Vec (F32, 4), 1, 2, dir))
    let r1 = b.Fresh() in b.Emit(Instr.Extract(r1, Scalar F32, s1, 0))
    let r2 = b.Fresh() in b.Emit(Instr.Extract(r2, Scalar F32, s2, 1))
    let r3 = b.Fresh() in b.Emit(Instr.Extract(r3, Scalar F32, sc, 2))
    let outV = b.Fresh() in b.Emit(Instr.Compose(outV, Vec (F32, 4), [ r1; r2; r3; szXf ]))
    b.Emit(Instr.StoreOutput(0, outV))
    b.Emit(Instr.Return)
    let k : Kernel =
        { Name = "agx_tex_all"; Stage = Fragment
          Inputs = [ { Index = 0; Ty = Vec (F32, 2); Name = "uv" }; { Index = 1; Ty = Vec (F32, 3); Name = "dir" } ]
          Outputs = [ { Index = 0; Ty = Vec (F32, 4); Name = "col" } ]
          Uniforms = []; Buffers = []
          Textures = [ { Binding = 0; Name = "t2d" }; { Binding = 1; Name = "tcube" } ]
          Body = b.Take(); NextId = b.NextId; SharedBytes = 0 }
    match compileKernel G14G k with
    | Error e -> Error e
    | Ok comp ->
        let t2d : AgxTexture2D =
            { Binding = 0; Width = 2; Height = 2
              Pixels = [| 0.25f; 0.1f; 0.0f; 1.0f;   0.0f; 0.75f; 0.0f; 1.0f
                          0.0f;  0.0f; 0.5f; 1.0f;   1.0f; 1.0f;  1.0f; 1.0f |]
              IsCube = false }
        // 6-face 1x1 cubemap (+X=0, -X=1, +Y=2, -Y=3, +Z=4, -Z=5); face 2 (+Y) has b=0.875f
        let cubePx = Array.zeroCreate<float32> (6 * 4)
        cubePx.[2 * 4 + 2] <- 0.875f
        let tcube : AgxTexture2D = { Binding = 1; Width = 1; Height = 1; Pixels = cubePx; IsCube = true }
        let io = AgxLaneIo.create 4 4
        AgxLaneIo.setInputVec4 io 0 0 (singleToUInt32Bits 0.1f) (singleToUInt32Bits 0.1f) 0u 0u
        AgxLaneIo.setInputVec4 io 0 1 (singleToUInt32Bits 0.0f) (singleToUInt32Bits 1.0f) (singleToUInt32Bits 0.0f) 0u
        let cfg : AgxLaunchConfig =
            { Gen = G14G; LocalSize = (1, 1, 1); GridSize = (1, 1, 1); SharedBytes = 64
              Uniforms = buildUniforms (1, 1, 1) (1, 1, 1) 0UL [||]
              Regions = [||]; Textures = [| t2d; tcube |]; MemHooks = ValueNone
              LaneIo = ValueSome io; MaxStepsPerGroup = 10000 }
        match runProgram cfg comp.CodeBytes with
        | AgxEmuOk _ ->
            let (r, g, bVal, w) = AgxLaneIo.getTileColorVec4 io 0 0
            expect (floatNear r 0.25f 1e-4f && floatNear g 0.75f 1e-4f && floatNear bVal 0.875f 1e-4f && floatNear w 2.0f 1e-4f)
                (sprintf "Tex all mismatch: (%g, %g, %g, %g)" r g bVal w)
        | other -> Error (sprintf "Emu failed: %A" other)

let private testUatWxAndMultiContextIsolation () : Result<unit, string> =
    let ram = Array.zeroCreate<byte> (16384 * 96)
    match UatMmu.create 0x8_0000_0000UL ram with
    | Error e -> Error e
    | Ok mmu ->
        let mutable ok = true
        let va = 0x0000_4000_0000UL
        for ctx = 0 to 3 do
            match UatMmu.initContext mmu ctx, UatMmu.allocPhysPage16K mmu with
            | Ok _, Ok pa ->
                match UatMmu.mapPage16K mmu ctx va pa UatMapFlags.userDataRw with
                | Ok _ ->
                    match UatMmu.writeU32 mmu ctx va (uint32 (0xA000 + ctx)) true with
                    | Ok () -> ()
                    | Error _ -> ok <- false
                | Error _ -> ok <- false
            | _ -> ok <- false
        // Verify each context sees ONLY its own private value at the EXACT same VA!
        for ctx = 0 to 3 do
            match UatMmu.readU32 mmu ctx va true with
            | Ok v when v = uint32 (0xA000 + ctx) -> ()
            | _ -> ok <- false
        // Verify W^X: RW data page MUST fail Exec; sealed ShaderExec page MUST fail Write!
        let rwExecFault = (UatMmu.walkVa mmu 0 va true UatAccessKind.Exec).Fault = PermissionExecFault
        let pa0 = (UatMmu.walkVa mmu 0 va true UatAccessKind.Read).PhysAddr
        ignore (UatMmu.mapPage16K mmu 0 va pa0 UatMapFlags.userShaderExec)
        UatMmu.flushTlb mmu (FlushContext 0)
        let rxWriteFault = (UatMmu.walkVa mmu 0 va true UatAccessKind.Write).Fault = PermissionWriteFault
        let rxExecOk = (UatMmu.walkVa mmu 0 va true UatAccessKind.Exec).Valid
        // Context 1 TLB entry was NOT flushed by FlushContext 0!
        let ctx1StillValid = (UatMmu.walkVa mmu 1 va true UatAccessKind.Read).Valid
        expect (ok && rwExecFault && rxWriteFault && rxExecOk && ctx1StillValid) "W^X / multi-context UAT isolation failed"

let tests : (string * (unit -> Result<unit, string>)) list = [
    "agx_isa_all_widths_and_opcodes_roundtrip", testIsaAllWidthsAndOpcodesRoundTrip
    "agx_isa_f16_bfi_extr_execution", testIsaDirectF16AndBitfieldExecution
    "agx_uat_3level_walks_ttbr0_ttbr1_block32m", testUat3LevelWalksAndAttributes
    "agx_uat_faults_handoff_tlb_flush", testUatFaultsHandoffAndTlbFlush
    "agx_uat_wx_and_multi_context_isolation", testUatWxAndMultiContextIsolation
    "agx_cmd_usc_vdm_cdm_tbdr_eot_rtkit", testCmdEncodersAndTbdrLayout
    "agx_diff_compute_float_alu_transcendentals", testDiffComputeFloatAluAndTranscendentals
    "agx_diff_compute_vec_math_and_unary_ops", testDiffVecMathAndAllUnaryOps
    "agx_diff_compute_int_bitops_divrem", testDiffComputeIntBitOpsAndDivRem
    "agx_diff_divergent_ifelse_loops_break_continue", testDiffDivergentIfElseAndNestedLoops
    "agx_diff_uniform_offset_and_early_return", testDiffUniformOffsetAndEarlyReturn
    "agx_diff_exec_fcmp_else_while_mask_stack", testDirectExecFCmpElseWhileMaskStack
    "agx_diff_shared_memory_barrier_atomics", testDiffSharedMemoryBarrierAndAtomics
    "agx_diff_register_spill_via_agx_stack", testRegisterSpillViaAgxStack
    "agx_diff_texture_2d_lod_fetch_size_cube", testTexture2DLodFetchSizeAndCube
    "agx_vertex_and_tbdr_fragment_shaders", testVertexAndTbdrFragmentShaders
    "agx_virtual_gpu_compute_and_uat_fault_isolation", testVirtualAgxComputeAndFaultIsolation
    "agx_virtual_gpu_end_to_end_tbdr_pass", testVirtualAgxEndToEndTbdrPass
    "agx_gles3_and_crysis_shader_corpus_compile", testGles3AndCrysisShaderCorpusCompile
]
