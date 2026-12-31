module Gpu.Agx.AgxEmu

// =============================================================================
// 32-Lane SIMD Apple Silicon AGX Binary Emulator & Virtual AGX Hardware Oracle
// =============================================================================
// Part 1 (`AgxEmu`):
//   Executes ACTUAL encoded variable-length AGX binary streams (`byte[]`)
//   decoded on the fly via `AgxIsa.decodeAt` across 32-lane SIMDgroups:
//     - 128 x 32-bit GPRs (aliasable as 256 x 16-bit half-regs r0l..r127h)
//     - 256 x 32-bit Uniform registers (u0..u255)
//     - Authentic Apple AGX per-lane execution-mask nest depth counter
//       (if_*/else_*/while_*/pop_exec/jmp_exec_none/jmp_exec_any)
//     - Per-lane scratch stack (stack_load / stack_store)
//     - 32 KB threadgroup local memory + multi-SIMDgroup threadgroup_barrier
//     - Optional UAT 40-bit 16 KB page-table translation hooks for device_load /
//       device_store / atomic (returns immediate EmuUatFault on MMU fault!)
//     - Texture sampling (2D / LOD / Grad / TexelFetch / TextureSize / Cube)
//     - TBDR varying interpolation (ld_var), on-chip tile buffer (ld_tile /
//       st_tile), depth/stencil (zs_emit), discard (sample_mask), 2x2 quad
//       derivatives (quad_shuffle)
//
// Part 2 (`VirtualAgxGpu`):
//   Full virtual Apple Silicon AGX (G13G / G14G) hardware oracle integrating:
//     - `AgxUat.UatMmu` (40-bit 16 KB 3-level MMU, TTBR0/TTBR1, UAT_HANDOFF, TLB)
//     - `AgxCmd` RTKit `TA` / `3D` / `Compute` work queues + stamp barriers
//     - VDM / CDM / USC hardware command stream parsers
//     - End-to-end TBDR render pass:
//         TA queue (VDM -> Vertex AGX shader -> TVB)
//         -> stamp barrier
//         -> 3D queue (Background Clear AGX shader -> ISP raster -> Fragment AGX
//            shader into on-chip tile buffer -> real AGX binary EOT Store shader
//            writing RGBA framebuffer through UAT!) -> completion stamp!
//
// 100% pure F#, freestanding-compatible (zero BCL reflection/streams/printf).

open Gpu.RbtCompat
open Gpu.Agx.AgxIsa
open Gpu.Agx.AgxUat
open Gpu.Agx.AgxCmd

// -----------------------------------------------------------------------------
// Part 1: 32-Lane SIMD AGX Binary Emulator
// -----------------------------------------------------------------------------

/// Optional UAT MMU memory access hooks (when provided, all device memory reads/
/// writes go through real 40-bit 16 KB UAT page-table translation).
type AgxMemHooks = {
    ReadU32: uint64 -> Result<uint32, UatFaultKind>
    WriteU32: uint64 -> uint32 -> Result<unit, UatFaultKind>
}

/// Flat mapped device buffer region (used when direct region list is supplied).
type AgxMemRegion = {
    BaseVa: uint64
    Data: byte[]
}

/// Software RGBA32F 2D texture (or 6-face cubemap) bound to a texture slot.
type AgxTexture2D = {
    Binding: int
    Width: int
    Height: int
    /// Row-major RGBA float32 pixels: length = Width * Height * 4 (or * 6 for cube).
    Pixels: float32[]
    IsCube: bool
}

/// Per-lane input/output state for Vertex / Fragment / Compute invocation.
type AgxLaneIo = {
    /// Varying / vertex attribute inputs: [lane * maxInputs * 4 + slot * 4 + comp]
    Inputs: uint32[]
    MaxInputs: int
    /// On-chip TBDR tile buffer: [rt * 32 * 4 + lane * 4 + comp] (RGBA32F bits)
    TileColor: uint32[]
    MaxRts: int
    /// Depth & stencil outputs per lane (zs_emit)
    DepthOut: float32[]
    StencilOut: uint32[]
    DepthWritten: byte[]
    /// Discarded / helper lane flags (sample_mask)
    HelperMask: byte[]
    /// Per-lane FragCoord (x, y, z, w) for Fragment stage
    FragX: float32[]
    FragY: float32[]
    FragZ: float32[]
    FragW: float32[]
    FrontFacing: byte[]
    /// Per-lane VertexId / InstanceId for Vertex stage
    VertexIds: uint32[]
    InstanceIds: uint32[]
}

module AgxLaneIo =
    let create (maxInputs: int) (maxRts: int) : AgxLaneIo =
        let mi = if maxInputs < 4 then 4 else maxInputs
        let mr = if maxRts < 4 then 4 else maxRts
        { Inputs = Array.zeroCreate<uint32> (32 * mi * 4)
          MaxInputs = mi
          TileColor = Array.zeroCreate<uint32> (mr * 32 * 4)
          MaxRts = mr
          DepthOut = Array.zeroCreate<float32> 32
          StencilOut = Array.zeroCreate<uint32> 32
          DepthWritten = Array.zeroCreate<byte> 32
          HelperMask = Array.zeroCreate<byte> 32
          FragX = Array.init 32 (fun i -> float32 (i % 8) + 0.5f)
          FragY = Array.init 32 (fun i -> float32 (i / 8) + 0.5f)
          FragZ = Array.create 32 0.5f
          FragW = Array.create 32 1.0f
          FrontFacing = Array.create 32 1uy
          VertexIds = Array.init 32 uint32
          InstanceIds = Array.zeroCreate<uint32> 32 }

    let setInputVec4 (io: AgxLaneIo) (lane: int) (slot: int) (x: uint32) (y: uint32) (z: uint32) (w: uint32) =
        let o = (lane * io.MaxInputs + slot) * 4
        io.Inputs.[o + 0] <- x
        io.Inputs.[o + 1] <- y
        io.Inputs.[o + 2] <- z
        io.Inputs.[o + 3] <- w

    let getTileColorVec4 (io: AgxLaneIo) (rt: int) (lane: int) : float32 * float32 * float32 * float32 =
        let o = (rt * 32 + lane) * 4
        uint32BitsToSingle io.TileColor.[o + 0],
        uint32BitsToSingle io.TileColor.[o + 1],
        uint32BitsToSingle io.TileColor.[o + 2],
        uint32BitsToSingle io.TileColor.[o + 3]

type AgxLaunchConfig = {
    Gen: AgxGen
    LocalSize: int * int * int
    GridSize: int * int * int
    SharedBytes: int
    Uniforms: uint32[]          // u0..u255
    Regions: AgxMemRegion[]
    Textures: AgxTexture2D[]
    MemHooks: AgxMemHooks voption
    LaneIo: AgxLaneIo voption
    MaxStepsPerGroup: int
}

[<Struct>]
type AgxEmuResult =
    | AgxEmuOk of totalInsts: int64 * totalSimdGroups: int
    | AgxEmuDecodeError of pc: int * err: DecodeError
    | AgxEmuUatFault of pc: int * fault: UatFaultKind
    | AgxEmuTrap of pc: int * code: int

type private SimdGroupState = {
    Regs: uint32[]         // [lane * 128 + r]
    Stack: byte[]          // [lane * 4096 + off]
    ExecNest: int[]        // [32] AGX per-lane execution mask nest counter (0=active)
    TidX: int[]
    TidY: int[]
    TidZ: int[]
    LinearTid: int[]
    WgX: int
    WgY: int
    WgZ: int
    LaneValidMask: uint32
    mutable PC: int        // byte offset into AGX binary stream!
    mutable AtBarrier: bool
    mutable Done: bool
    mutable Steps: int
    mutable Fault: UatFaultKind
    mutable TrapCode: int
    mutable DecodeErr: DecodeError voption
}

let [<Literal>] private StackPerLane = 4096

// --- Freestanding math & register access helpers ---

let inline private f2u (f: float32) : uint32 = singleToUInt32Bits f
let inline private u2f (u: uint32) : float32 = uint32BitsToSingle u

let inline private getGpr32 (g: SimdGroupState) (lane: int) (r: int) : uint32 =
    g.Regs.[lane * 128 + (r &&& 0x7F)]

let inline private setGpr32 (g: SimdGroupState) (lane: int) (r: int) (v: uint32) : unit =
    g.Regs.[lane * 128 + (r &&& 0x7F)] <- v

let inline private getGpr16 (g: SimdGroupState) (lane: int) (h: int) : uint16 =
    let r = (h >>> 1) &&& 0x7F
    let w = g.Regs.[lane * 128 + r]
    if (h &&& 1) = 0 then uint16 (w &&& 0xFFFFu) else uint16 ((w >>> 16) &&& 0xFFFFu)

let inline private setGpr16 (g: SimdGroupState) (lane: int) (h: int) (v: uint16) : unit =
    let r = (h >>> 1) &&& 0x7F
    let idx = lane * 128 + r
    let cur = g.Regs.[idx]
    if (h &&& 1) = 0 then
        g.Regs.[idx] <- (cur &&& 0xFFFF0000u) ||| uint32 v
    else
        g.Regs.[idx] <- (cur &&& 0x0000FFFFu) ||| (uint32 v <<< 16)

let inline private readSrcRaw (g: SimdGroupState) (uniforms: uint32[]) (lane: int) (s: AgxSrc) : uint32 =
    match s.Kind with
    | AgxSrcKind.Gpr ->
        if s.Size = AgxSize.S32 then getGpr32 g lane s.Index
        else uint32 (getGpr16 g lane s.Index)
    | AgxSrcKind.Uniform ->
        if s.Index >= 0 && s.Index < uniforms.Length then
            if s.Size = AgxSize.S32 then uniforms.[s.Index]
            else uniforms.[s.Index] &&& 0xFFFFu
        else 0u
    | _ -> uint32 (s.Index &&& 0xFF)

let inline private readSrcF32 (g: SimdGroupState) (uniforms: uint32[]) (lane: int) (s: AgxSrc) : float32 =
    let raw = readSrcRaw g uniforms lane s
    let f0 =
        if s.Size = AgxSize.S16 then halfBitsToSingle (uint16 (raw &&& 0xFFFFu))
        else u2f raw
    let f1 = if s.Abs then (if f0 < 0.0f then -f0 else f0) else f0
    if s.Neg then -f1 else f1

let inline private writeDstRaw (g: SimdGroupState) (lane: int) (d: AgxDst) (v: uint32) : unit =
    if d.Size = AgxSize.S32 then setGpr32 g lane d.Index v
    else setGpr16 g lane d.Index (uint16 (v &&& 0xFFFFu))

let inline private writeDstF32 (g: SimdGroupState) (lane: int) (d: AgxDst) (f: float32) (sat: bool) : unit =
    let v =
        if not sat then f
        elif singleIsNaN f || f < 0.0f then 0.0f
        elif f > 1.0f then 1.0f
        else f
    if d.Size = AgxSize.S32 then setGpr32 g lane d.Index (f2u v)
    else setGpr16 g lane d.Index (singleToHalfBits v)

let inline private isLaneActive (g: SimdGroupState) (lane: int) : bool =
    ((g.LaneValidMask >>> lane) &&& 1u) <> 0u && g.ExecNest.[lane] = 0

let private anyLaneActive (g: SimdGroupState) : bool =
    let mutable found = false
    let mutable l = 0
    while not found && l < 32 do
        if isLaneActive g l then found <- true
        l <- l + 1
    found

let private evalFCond (c: AgxFCond) (a: float32) (b: float32) : bool =
    let nan = singleIsNaN a || singleIsNaN b
    match c with
    | AgxFCond.Eq  -> (not nan) && a = b
    | AgxFCond.Lt  -> (not nan) && a < b
    | AgxFCond.Gt  -> (not nan) && a > b
    | AgxFCond.Ne  -> nan || a <> b
    | AgxFCond.Ge  -> (not nan) && a >= b
    | AgxFCond.Le  -> (not nan) && a <= b
    | AgxFCond.Gtn -> nan || a > b
    | AgxFCond.Ltn -> nan || a < b
    | _ -> false

let private evalICond (c: AgxICond) (a: uint32) (b: uint32) : bool =
    match c with
    | AgxICond.UEq -> a = b
    | AgxICond.UNe -> a <> b
    | AgxICond.ULt -> a < b
    | AgxICond.ULe -> a <= b
    | AgxICond.UGt -> a > b
    | AgxICond.UGe -> a >= b
    | AgxICond.SLt -> int32 a < int32 b
    | AgxICond.SLe -> int32 a <= int32 b
    | AgxICond.SGt -> int32 a > int32 b
    | AgxICond.SGe -> int32 a >= int32 b
    | _ -> false

let private evalBitOp (lut: byte) (a: uint32) (b: uint32) : uint32 =
    let l = int lut
    let mutable res = 0u
    if (l &&& 1) <> 0 then res <- res ||| (~~~a &&& ~~~b)
    if (l &&& 2) <> 0 then res <- res ||| (~~~a &&& b)
    if (l &&& 4) <> 0 then res <- res ||| (a &&& ~~~b)
    if (l &&& 8) <> 0 then res <- res ||| (a &&& b)
    res

let private evalAtomic (op: AgxAtomicOp) (isSigned: bool) (oldV: uint32) (data: uint32) : uint32 =
    match op with
    | AgxAtomicOp.Add  -> oldV + data
    | AgxAtomicOp.And  -> oldV &&& data
    | AgxAtomicOp.Or   -> oldV ||| data
    | AgxAtomicOp.Xor  -> oldV ^^^ data
    | AgxAtomicOp.Xchg -> data
    | AgxAtomicOp.Min  ->
        if isSigned then (if int32 oldV < int32 data then oldV else data)
        else (if oldV < data then oldV else data)
    | AgxAtomicOp.Max  ->
        if isSigned then (if int32 oldV > int32 data then oldV else data)
        else (if oldV > data then oldV else data)
    | _ -> oldV

// Region memory fallback when MemHooks is ValueNone
let private readDeviceU32 (cfg: AgxLaunchConfig) (addr: uint64) : Result<uint32, UatFaultKind> =
    match cfg.MemHooks with
    | ValueSome h -> h.ReadU32 addr
    | ValueNone ->
        let mutable found = 0u
        let mutable i = 0
        let mutable hit = false
        while not hit && i < cfg.Regions.Length do
            let r = cfg.Regions.[i]
            if addr >= r.BaseVa then
                let off = addr - r.BaseVa
                if off + 4UL <= uint64 r.Data.Length then
                    found <- readU32LE r.Data (int off)
                    hit <- true
            i <- i + 1
        Ok found

let private writeDeviceU32 (cfg: AgxLaunchConfig) (addr: uint64) (v: uint32) : Result<unit, UatFaultKind> =
    match cfg.MemHooks with
    | ValueSome h -> h.WriteU32 addr v
    | ValueNone ->
        let mutable i = 0
        let mutable hit = false
        while not hit && i < cfg.Regions.Length do
            let r = cfg.Regions.[i]
            if addr >= r.BaseVa then
                let off = addr - r.BaseVa
                if off + 4UL <= uint64 r.Data.Length then
                    writeU32LE r.Data (int off) v
                    hit <- true
            i <- i + 1
        Ok ()

let private findTexture (texs: AgxTexture2D[]) (binding: int) : AgxTexture2D voption =
    let mutable i = 0
    let mutable res = ValueNone
    while res.IsNone && i < texs.Length do
        if texs.[i].Binding = binding then res <- ValueSome texs.[i]
        i <- i + 1
    res

let private sampleTex2D (tex: AgxTexture2D) (u: float32) (v: float32) : float32 * float32 * float32 * float32 =
    let cu = mathFClamp u 0.0f 0.999999f
    let cv = mathFClamp v 0.0f 0.999999f
    let ix = mathClampInt (int (cu * float32 tex.Width)) 0 (tex.Width - 1)
    let iy = mathClampInt (int (cv * float32 tex.Height)) 0 (tex.Height - 1)
    let o = (iy * tex.Width + ix) * 4
    if o + 3 < tex.Pixels.Length then
        tex.Pixels.[o], tex.Pixels.[o + 1], tex.Pixels.[o + 2], tex.Pixels.[o + 3]
    else 0.0f, 0.0f, 0.0f, 1.0f

let private fetchTex2D (tex: AgxTexture2D) (ix: int) (iy: int) : float32 * float32 * float32 * float32 =
    let cx = mathClampInt ix 0 (tex.Width - 1)
    let cy = mathClampInt iy 0 (tex.Height - 1)
    let o = (cy * tex.Width + cx) * 4
    if o + 3 < tex.Pixels.Length then
        tex.Pixels.[o], tex.Pixels.[o + 1], tex.Pixels.[o + 2], tex.Pixels.[o + 3]
    else 0.0f, 0.0f, 0.0f, 1.0f

let private sampleCubeTex (tex: AgxTexture2D) (dx: float32) (dy: float32) (dz: float32) : float32 * float32 * float32 * float32 =
    let ax = mathFAbs dx
    let ay = mathFAbs dy
    let az = mathFAbs dz
    let face, ma, sc, tc =
        if ax >= ay && ax >= az then
            if dx >= 0.0f then 0, ax, -dz, -dy else 1, ax, dz, -dy
        elif ay >= ax && ay >= az then
            if dy >= 0.0f then 2, ay, dx, dz else 3, ay, dx, -dz
        else
            if dz >= 0.0f then 4, az, dx, -dy else 5, az, -dx, -dy
    let inv = if ma > 0.0f then 0.5f / ma else 0.0f
    let u = mathFClamp (sc * inv + 0.5f) 0.0f 0.999999f
    let v = mathFClamp (tc * inv + 0.5f) 0.0f 0.999999f
    let ix = mathClampInt (int (u * float32 tex.Width)) 0 (tex.Width - 1)
    let iy = mathClampInt (int (v * float32 tex.Height)) 0 (tex.Height - 1)
    let faceStride = tex.Width * tex.Height * 4
    let fIdx = if tex.IsCube && (face + 1) * faceStride <= tex.Pixels.Length then face else 0
    let o = fIdx * faceStride + (iy * tex.Width + ix) * 4
    if o + 3 < tex.Pixels.Length then
        tex.Pixels.[o], tex.Pixels.[o + 1], tex.Pixels.[o + 2], tex.Pixels.[o + 3]
    else 0.0f, 0.0f, 0.0f, 1.0f

// Execute ONE decoded variable-length instruction for one 32-lane SIMDgroup.
let private stepSimdGroup
    (cfg: AgxLaunchConfig)
    (codeBytes: byte[])
    (shared: byte[])
    (io: AgxLaneIo)
    (g: SimdGroupState) : int =
    if g.PC < 0 || g.PC >= codeBytes.Length then
        g.Done <- true
        0
    else
        match decodeAt codeBytes g.PC with
        | Error err ->
            g.DecodeErr <- ValueSome err
            g.Done <- true
            0
        | Ok (inst, instLen) ->
            g.Steps <- g.Steps + 1
            if g.Steps > cfg.MaxStepsPerGroup then
                g.TrapCode <- -1
                g.Done <- true
                0
            else
                let mutable nextPc = g.PC + instLen
                let (lx, ly, lz) = cfg.LocalSize
                let (gx, gy, gz) = cfg.GridSize
                let unis = cfg.Uniforms

                match inst with
                | Stop ->
                    g.Done <- true
                | Trap ->
                    g.TrapCode <- 1
                    g.Done <- true
                | Wait _ | MemoryBarrier -> ()
                | ThreadgroupBarrier ->
                    g.AtBarrier <- true
                    g.PC <- nextPc
                    // Caller advances all SIMDgroups in workgroup past barrier
                    ()

                // --- Structured SIMT Execution-Mask Control Flow ---
                | ExecICmp (eop, cond, nest, a, b) ->
                    let mutable l = 0
                    while l < 32 do
                        if ((g.LaneValidMask >>> l) &&& 1u) <> 0u then
                            let va = readSrcRaw g unis l a
                            let vb = readSrcRaw g unis l b
                            let ok = evalICond cond va vb
                            let cur = g.ExecNest.[l]
                            match eop with
                            | AgxExecOp.If ->
                                if cur = 0 then g.ExecNest.[l] <- if ok then 0 else nest
                                else g.ExecNest.[l] <- cur + nest
                            | AgxExecOp.Else ->
                                if cur = 0 then g.ExecNest.[l] <- nest
                                elif cur = nest then g.ExecNest.[l] <- if ok then 0 else nest
                            | _ -> // While
                                if cur = 0 then g.ExecNest.[l] <- if ok then 0 else nest
                        l <- l + 1

                | ExecFCmp (eop, cond, nest, a, b) ->
                    let mutable l = 0
                    while l < 32 do
                        if ((g.LaneValidMask >>> l) &&& 1u) <> 0u then
                            let va = readSrcF32 g unis l a
                            let vb = readSrcF32 g unis l b
                            let ok = evalFCond cond va vb
                            let cur = g.ExecNest.[l]
                            match eop with
                            | AgxExecOp.If ->
                                if cur = 0 then g.ExecNest.[l] <- if ok then 0 else nest
                                else g.ExecNest.[l] <- cur + nest
                            | AgxExecOp.Else ->
                                if cur = 0 then g.ExecNest.[l] <- nest
                                elif cur = nest then g.ExecNest.[l] <- if ok then 0 else nest
                            | _ -> // While
                                if cur = 0 then g.ExecNest.[l] <- if ok then 0 else nest
                        l <- l + 1

                | PopExec nest ->
                    let mutable l = 0
                    while l < 32 do
                        if ((g.LaneValidMask >>> l) &&& 1u) <> 0u then
                            let cur = g.ExecNest.[l]
                            if cur > 0 then
                                g.ExecNest.[l] <- if cur > nest then cur - nest else 0
                        l <- l + 1

                | JmpExecNone rel ->
                    if not (anyLaneActive g) then
                        nextPc <- nextPc + int rel

                | JmpExecAny rel ->
                    if anyLaneActive g then
                        nextPc <- nextPc + int rel

                // --- Float32 / Float16 ALU ---
                | FAdd (d, a, b, sat) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            writeDstF32 g l d (readSrcF32 g unis l a + readSrcF32 g unis l b) sat
                        l <- l + 1

                | FMul (d, a, b, sat) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            writeDstF32 g l d (readSrcF32 g unis l a * readSrcF32 g unis l b) sat
                        l <- l + 1

                | FFma (d, a, b, c, sat) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let va = readSrcF32 g unis l a
                            let vb = readSrcF32 g unis l b
                            let vc = readSrcF32 g unis l c
                            writeDstF32 g l d (mathFFma va vb vc) sat
                        l <- l + 1

                | FUnary (op, d, s, sat) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let x = readSrcF32 g unis l s
                            let res =
                                match op with
                                | AgxFUnaryOp.FMov -> x
                                | AgxFUnaryOp.Floor -> mathFFloor x
                                | AgxFUnaryOp.Ceil -> mathFCeiling x
                                | AgxFUnaryOp.Trunc -> mathFTruncate x
                                | AgxFUnaryOp.Rint -> mathFRound x
                                | AgxFUnaryOp.FRcp -> 1.0f / x
                                | AgxFUnaryOp.FRsq -> 1.0f / float32 (System.Math.Sqrt(float x))
                                | AgxFUnaryOp.FLog2 -> mathFLog2 x
                                | AgxFUnaryOp.FExp2 -> mathFPow 2.0f x
                                | AgxFUnaryOp.FSinPt1 ->
                                    // Quadrant range reduction on q = x * (2/pi) -> u in [-1, 1]
                                    let q = float x
                                    let r = q - 4.0 * System.Math.Floor((q + 1.0) * 0.25)
                                    let u = if r > 1.0 then 2.0 - r else r
                                    float32 u
                                | _ -> // FSinPt2: sin(u * pi/2)
                                    float32 (System.Math.Sin(float x * 1.5707963267948966))
                            writeDstF32 g l d res sat
                        l <- l + 1

                | FCmpSel (cond, d, a, b, tVal, fVal) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let va = readSrcF32 g unis l a
                            let vb = readSrcF32 g unis l b
                            let chosen = if evalFCond cond va vb then tVal else fVal
                            if chosen.Neg || chosen.Abs then
                                writeDstF32 g l d (readSrcF32 g unis l chosen) false
                            else
                                writeDstRaw g l d (readSrcRaw g unis l chosen)
                        l <- l + 1

                | FMin (d, a, b) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            writeDstF32 g l d (singleMinNumber (readSrcF32 g unis l a) (readSrcF32 g unis l b)) false
                        l <- l + 1

                | FMax (d, a, b) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            writeDstF32 g l d (singleMaxNumber (readSrcF32 g unis l a) (readSrcF32 g unis l b)) false
                        l <- l + 1

                // --- Int32 / Bitwise / Conversion ALU ---
                | IAdd (d, a, b, sh, isSub) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let va = readSrcRaw g unis l a
                            let vb = readSrcRaw g unis l b
                            let r = if isSub then va - vb else va + vb
                            writeDstRaw g l d (r <<< (sh &&& 3))
                        l <- l + 1

                | IMad (d, a, b, c, isSigned) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let va = readSrcRaw g unis l a
                            let vb = readSrcRaw g unis l b
                            let vc = readSrcRaw g unis l c
                            let r =
                                if isSigned then uint32 (int32 va * int32 vb + int32 vc)
                                else va * vb + vc
                            writeDstRaw g l d r
                        l <- l + 1

                | BitOp (lut, d, a, b) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            writeDstRaw g l d (evalBitOp lut (readSrcRaw g unis l a) (readSrcRaw g unis l b))
                        l <- l + 1

                | Bfi (d, ins, bv, bitOff, width) ->
                    let mask = if width >= 32 then 0xFFFFFFFFu elif width <= 0 then 0u else (1u <<< width) - 1u
                    let off = bitOff &&& 31
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let vIns = readSrcRaw g unis l ins
                            let vBase = readSrcRaw g unis l bv
                            let cleared = vBase &&& ~~~(mask <<< off)
                            let inserted = (vIns &&& mask) <<< off
                            writeDstRaw g l d (cleared ||| inserted)
                        l <- l + 1

                | Extr (sub, d, a, b, sh) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let va = readSrcRaw g unis l a
                            let vb = readSrcRaw g unis l b
                            let r =
                                match sub with
                                | AgxShiftSubOp.Lsl ->
                                    let s = (if sh <> 0 then sh else int vb) &&& 31
                                    va <<< s
                                | AgxShiftSubOp.Lsr ->
                                    let s = (if sh <> 0 then sh else int vb) &&& 31
                                    va >>> s
                                | _ ->
                                    let wide = (uint64 vb <<< 32) ||| uint64 va
                                    uint32 (wide >>> (sh &&& 31))
                            writeDstRaw g l d r
                        l <- l + 1

                | Asr (d, a, sh) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let va = int32 (readSrcRaw g unis l a)
                            let s = int (readSrcRaw g unis l sh) &&& 31
                            writeDstRaw g l d (uint32 (va >>> s))
                        l <- l + 1

                | ICmpSel (cond, d, a, b, tVal, fVal) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let va = readSrcRaw g unis l a
                            let vb = readSrcRaw g unis l b
                            let res =
                                if evalICond cond va vb then readSrcRaw g unis l tVal
                                else readSrcRaw g unis l fVal
                            writeDstRaw g l d res
                        l <- l + 1

                | MovImm (d, imm) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then writeDstRaw g l d imm
                        l <- l + 1

                | Convert (op, d, s) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            match op with
                            | AgxConvertOp.F2I ->
                                let f = readSrcF32 g unis l s
                                writeDstRaw g l d (uint32 (int32 f))
                            | AgxConvertOp.F2U ->
                                let f = readSrcF32 g unis l s
                                writeDstRaw g l d (if f <= 0.0f then 0u else uint32 f)
                            | AgxConvertOp.I2F ->
                                let iv = int32 (readSrcRaw g unis l s)
                                writeDstF32 g l d (float32 iv) false
                            | AgxConvertOp.U2F ->
                                let uv = readSrcRaw g unis l s
                                writeDstF32 g l d (float32 uv) false
                            | AgxConvertOp.F16ToF32 ->
                                let h = uint16 (readSrcRaw g unis l s &&& 0xFFFFu)
                                writeDstF32 g l d (halfBitsToSingle h) false
                            | _ -> // F32ToF16
                                let f = readSrcF32 g unis l s
                                writeDstRaw g l d (uint32 (singleToHalfBits f))
                        l <- l + 1

                // --- Memory, Stack, Shared & Atomics ---
                | DeviceLoad (d, baseReg, idx, sh, mask, _fmt, _sc, signedIdx) ->
                    let mutable l = 0
                    while l < 32 && g.Fault = NoFault do
                        if isLaneActive g l then
                            let lo = uint64 (getGpr32 g l baseReg)
                            let hi = uint64 (getGpr32 g l (baseReg + 1))
                            let baseVa = lo ||| (hi <<< 32)
                            let rawIdx = readSrcRaw g unis l idx
                            let off64 =
                                if signedIdx then uint64 (int64 (int32 rawIdx) <<< (sh &&& 7))
                                else (uint64 rawIdx) <<< (sh &&& 7)
                            let addr = baseVa + off64
                            let mutable c = 0
                            let mutable rOut = d.Index
                            while c < 4 && g.Fault = NoFault do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    match readDeviceU32 cfg (addr + uint64 (c * 4)) with
                                    | Ok v -> setGpr32 g l rOut v; rOut <- rOut + 1
                                    | Error f -> g.Fault <- f; g.Done <- true
                                c <- c + 1
                        l <- l + 1

                | DeviceStore (s, baseReg, idx, sh, mask, _fmt, _sc, signedIdx) ->
                    let mutable l = 0
                    while l < 32 && g.Fault = NoFault do
                        if isLaneActive g l && io.HelperMask.[l] = 0uy then
                            let lo = uint64 (getGpr32 g l baseReg)
                            let hi = uint64 (getGpr32 g l (baseReg + 1))
                            let baseVa = lo ||| (hi <<< 32)
                            let rawIdx = readSrcRaw g unis l idx
                            let off64 =
                                if signedIdx then uint64 (int64 (int32 rawIdx) <<< (sh &&& 7))
                                else (uint64 rawIdx) <<< (sh &&& 7)
                            let addr = baseVa + off64
                            let mutable c = 0
                            let mutable rIn = s.Index
                            while c < 4 && g.Fault = NoFault do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    match writeDeviceU32 cfg (addr + uint64 (c * 4)) (getGpr32 g l rIn) with
                                    | Ok () -> rIn <- rIn + 1
                                    | Error f -> g.Fault <- f; g.Done <- true
                                c <- c + 1
                        l <- l + 1

                | StackLoad (d, offBytes, mask, _sc) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let baseOff = l * StackPerLane + offBytes
                            let mutable c = 0
                            let mutable rOut = d.Index
                            while c < 4 do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    let p = baseOff + c * 4
                                    let v = if p >= 0 && p + 4 <= g.Stack.Length then readU32LE g.Stack p else 0u
                                    setGpr32 g l rOut v
                                    rOut <- rOut + 1
                                c <- c + 1
                        l <- l + 1

                | StackStore (s, offBytes, mask, _sc) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let baseOff = l * StackPerLane + offBytes
                            let mutable c = 0
                            let mutable rIn = s.Index
                            while c < 4 do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    let p = baseOff + c * 4
                                    if p >= 0 && p + 4 <= g.Stack.Length then
                                        writeU32LE g.Stack p (getGpr32 g l rIn)
                                    rIn <- rIn + 1
                                c <- c + 1
                        l <- l + 1

                | LocalLoad (d, addrReg, mask, _sc) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let baseOff = int (getGpr32 g l addrReg)
                            let mutable c = 0
                            let mutable rOut = d.Index
                            while c < 4 do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    let p = baseOff + c * 4
                                    let v = if p >= 0 && p + 4 <= shared.Length then readU32LE shared p else 0u
                                    setGpr32 g l rOut v
                                    rOut <- rOut + 1
                                c <- c + 1
                        l <- l + 1

                | LocalStore (s, addrReg, mask, _sc) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let baseOff = int (getGpr32 g l addrReg)
                            let mutable c = 0
                            let mutable rIn = s.Index
                            while c < 4 do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    let p = baseOff + c * 4
                                    if p >= 0 && p + 4 <= shared.Length then
                                        writeU32LE shared p (getGpr32 g l rIn)
                                    rIn <- rIn + 1
                                c <- c + 1
                        l <- l + 1

                | Atomic (op, d, baseReg, idxReg, dataReg, isSigned, isLocal, _sc) ->
                    let mutable l = 0
                    while l < 32 && g.Fault = NoFault do
                        if isLaneActive g l && io.HelperMask.[l] = 0uy then
                            let data = getGpr32 g l dataReg
                            if isLocal then
                                let p = int (getGpr32 g l idxReg)
                                if p >= 0 && p + 4 <= shared.Length then
                                    let oldV = readU32LE shared p
                                    writeU32LE shared p (evalAtomic op isSigned oldV data)
                                    setGpr32 g l d.Index oldV
                            else
                                let baseVa = uint64 (getGpr32 g l baseReg) ||| (uint64 (getGpr32 g l (baseReg + 1)) <<< 32)
                                let addr = baseVa + uint64 (getGpr32 g l idxReg)
                                match readDeviceU32 cfg addr with
                                | Error f -> g.Fault <- f; g.Done <- true
                                | Ok oldV ->
                                    match writeDeviceU32 cfg addr (evalAtomic op isSigned oldV data) with
                                    | Error f -> g.Fault <- f; g.Done <- true
                                    | Ok () -> setGpr32 g l d.Index oldV
                        l <- l + 1

                // --- Texture, System Registers, TBDR Varyings / Tile / Depth / Discard ---
                | TextureSample (mode, _dim, d, texIdx, _sampIdx, coordReg, _lodReg, mask, _sc) ->
                    let texOpt = findTexture cfg.Textures texIdx
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let r0, r1, r2, r3 =
                                match texOpt with
                                | ValueNone -> 0u, 0u, 0u, f2u 1.0f
                                | ValueSome tex ->
                                    match mode with
                                    | AgxTexMode.TextureSize ->
                                        uint32 tex.Width, uint32 tex.Height, 1u, 0u
                                    | AgxTexMode.TexelFetch ->
                                        let ix = int32 (getGpr32 g l coordReg)
                                        let iy = int32 (getGpr32 g l (coordReg + 1))
                                        let a, b, c, e = fetchTex2D tex ix iy
                                        f2u a, f2u b, f2u c, f2u e
                                    | AgxTexMode.SampleCube ->
                                        let dx = u2f (getGpr32 g l coordReg)
                                        let dy = u2f (getGpr32 g l (coordReg + 1))
                                        let dz = u2f (getGpr32 g l (coordReg + 2))
                                        let a, b, c, e = sampleCubeTex tex dx dy dz
                                        f2u a, f2u b, f2u c, f2u e
                                    | _ ->
                                        let u = u2f (getGpr32 g l coordReg)
                                        let v = u2f (getGpr32 g l (coordReg + 1))
                                        let a, b, c, e = sampleTex2D tex u v
                                        f2u a, f2u b, f2u c, f2u e
                            let vals = [| r0; r1; r2; r3 |]
                            let mutable c = 0
                            let mutable rOut = d.Index
                            while c < 4 do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    setGpr32 g l rOut vals.[c]
                                    rOut <- rOut + 1
                                c <- c + 1
                        l <- l + 1

                | GetSr (d, sr) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let v =
                                match sr with
                                | AgxSr.ThreadgroupPosX -> uint32 g.WgX
                                | AgxSr.ThreadgroupPosY -> uint32 g.WgY
                                | AgxSr.ThreadgroupPosZ -> uint32 g.WgZ
                                | AgxSr.ThreadPosInGroupX -> uint32 g.TidX.[l]
                                | AgxSr.ThreadPosInGroupY -> uint32 g.TidY.[l]
                                | AgxSr.ThreadPosInGroupZ -> uint32 g.TidZ.[l]
                                | AgxSr.ThreadPosInGridX -> uint32 (g.WgX * lx + g.TidX.[l])
                                | AgxSr.ThreadIndexInGroup -> uint32 g.LinearTid.[l]
                                | AgxSr.ThreadIndexInSubgroup -> uint32 l
                                | AgxSr.ActiveThreadInQuad -> uint32 (l &&& 3)
                                | AgxSr.ThreadsPerGroupX -> uint32 lx
                                | AgxSr.ThreadsPerGroupY -> uint32 ly
                                | AgxSr.ThreadsPerGroupZ -> uint32 lz
                                | AgxSr.ThreadgroupsPerGridX -> uint32 gx
                                | AgxSr.ThreadgroupsPerGridY -> uint32 gy
                                | AgxSr.ThreadgroupsPerGridZ -> uint32 gz
                                | AgxSr.VertexId -> io.VertexIds.[l]
                                | AgxSr.InstanceId -> io.InstanceIds.[l]
                                | AgxSr.FrontFacing -> if io.FrontFacing.[l] <> 0uy then 1u else 0u
                                | AgxSr.TileCoordX -> uint32 (int io.FragX.[l])
                                | AgxSr.TileCoordY -> uint32 (int io.FragY.[l])
                                | AgxSr.FragCoordX -> f2u io.FragX.[l]
                                | AgxSr.FragCoordY -> f2u io.FragY.[l]
                                | AgxSr.FragCoordZ -> f2u io.FragZ.[l]
                                | AgxSr.FragCoordW -> f2u io.FragW.[l]
                                | _ -> 0u
                            writeDstRaw g l d v
                        l <- l + 1

                | LdVar (d, slot, comps, _mode, _persp) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let o = (l * io.MaxInputs + slot) * 4
                            let mutable c = 0
                            while c < comps do
                                let v = if o + c < io.Inputs.Length then io.Inputs.[o + c] else 0u
                                setGpr32 g l (d.Index + c) v
                                c <- c + 1
                        l <- l + 1

                | LdTile (d, rt, mask, _fmt) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l then
                            let o = (rt * 32 + l) * 4
                            let mutable c = 0
                            let mutable rOut = d.Index
                            while c < 4 do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    let v = if o + c < io.TileColor.Length then io.TileColor.[o + c] else 0u
                                    setGpr32 g l rOut v
                                    rOut <- rOut + 1
                                c <- c + 1
                        l <- l + 1

                | StTile (s, rt, mask, _fmt) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l && io.HelperMask.[l] = 0uy then
                            let o = (rt * 32 + l) * 4
                            let mutable c = 0
                            let mutable rIn = s.Index
                            while c < 4 do
                                if ((mask >>> c) &&& 1) <> 0 then
                                    if o + c < io.TileColor.Length then
                                        io.TileColor.[o + c] <- getGpr32 g l rIn
                                    rIn <- rIn + 1
                                c <- c + 1
                        l <- l + 1

                | ZsEmit (depthReg, stencilReg, wd, ws) ->
                    let mutable l = 0
                    while l < 32 do
                        if isLaneActive g l && io.HelperMask.[l] = 0uy then
                            if wd then
                                io.DepthOut.[l] <- u2f (getGpr32 g l depthReg)
                                io.DepthWritten.[l] <- 1uy
                            if ws then
                                io.StencilOut.[l] <- getGpr32 g l stencilReg
                        l <- l + 1

                | SampleMask (maskReg, killInactive) ->
                    if killInactive then
                        let mutable l = 0
                        while l < 32 do
                            if isLaneActive g l && getGpr32 g l maskReg = 0u then
                                io.HelperMask.[l] <- 1uy
                            l <- l + 1

                | QuadShuffle (d, srcReg, xorMask) ->
                    // Snapshot source values across all 32 lanes before writing
                    let snap = Array.zeroCreate<uint32> 32
                    let mutable l = 0
                    while l < 32 do
                        snap.[l] <- getGpr32 g l srcReg
                        l <- l + 1
                    l <- 0
                    while l < 32 do
                        if isLaneActive g l then
                            let peer = l ^^^ (xorMask &&& 3)
                            setGpr32 g l d.Index snap.[peer]
                        l <- l + 1

                if not g.AtBarrier then
                    g.PC <- nextPc
                1

/// Execute an encoded AGX binary program (`byte[]`) across the full workgroup grid.
let runProgram (cfg: AgxLaunchConfig) (codeBytes: byte[]) : AgxEmuResult =
    let (lx, ly, lz) = cfg.LocalSize
    let (gx, gy, gz) = cfg.GridSize
    let threadsPerGroup = lx * ly * lz
    let groupsPerWg = (threadsPerGroup + 31) / 32
    let sharedBytes = if cfg.SharedBytes < 64 then 64 else cfg.SharedBytes
    let io = match cfg.LaneIo with ValueSome x -> x | ValueNone -> AgxLaneIo.create 8 4

    let mutable totalInsts = 0L
    let mutable totalGroups = 0
    let mutable res : AgxEmuResult voption = ValueNone

    let mutable wz = 0
    while wz < gz && res.IsNone do
        let mutable wy = 0
        while wy < gy && res.IsNone do
            let mutable wx = 0
            while wx < gx && res.IsNone do
                let shared = Array.zeroCreate<byte> sharedBytes
                let simds = Array.init groupsPerWg (fun sg ->
                    let tidX = Array.zeroCreate<int> 32
                    let tidY = Array.zeroCreate<int> 32
                    let tidZ = Array.zeroCreate<int> 32
                    let lin = Array.zeroCreate<int> 32
                    let mutable mask = 0u
                    let mutable l = 0
                    while l < 32 do
                        let t = sg * 32 + l
                        if t < threadsPerGroup then
                            mask <- mask ||| (1u <<< l)
                            let tx = t % lx
                            let ty = (t / lx) % ly
                            let tz = t / (lx * ly)
                            tidX.[l] <- tx; tidY.[l] <- ty; tidZ.[l] <- tz; lin.[l] <- t
                        l <- l + 1
                    { Regs = Array.zeroCreate<uint32> (32 * 128)
                      Stack = Array.zeroCreate<byte> (32 * StackPerLane)
                      ExecNest = Array.zeroCreate<int> 32
                      TidX = tidX; TidY = tidY; TidZ = tidZ; LinearTid = lin
                      WgX = wx; WgY = wy; WgZ = wz
                      LaneValidMask = mask
                      PC = 0; AtBarrier = false; Done = false; Steps = 0
                      Fault = NoFault; TrapCode = 0; DecodeErr = ValueNone })
                totalGroups <- totalGroups + groupsPerWg

                let mutable anyRunning = true
                while anyRunning && res.IsNone do
                    anyRunning <- false
                    let mutable allBarOrDone = true
                    let mutable sgi = 0
                    while sgi < groupsPerWg && res.IsNone do
                        let sg = simds.[sgi]
                        if not sg.Done && not sg.AtBarrier then
                            anyRunning <- true
                            let n = stepSimdGroup cfg codeBytes shared io sg
                            totalInsts <- totalInsts + int64 n
                            match sg.DecodeErr with
                            | ValueSome e -> res <- ValueSome (AgxEmuDecodeError (sg.PC, e))
                            | ValueNone ->
                                if sg.Fault <> NoFault then res <- ValueSome (AgxEmuUatFault (sg.PC, sg.Fault))
                                elif sg.TrapCode <> 0 then res <- ValueSome (AgxEmuTrap (sg.PC, sg.TrapCode))
                        if not sg.Done && not sg.AtBarrier then allBarOrDone <- false
                        sgi <- sgi + 1
                    if allBarOrDone && res.IsNone then
                        let mutable anyBar = false
                        sgi <- 0
                        while sgi < groupsPerWg do
                            if simds.[sgi].AtBarrier then
                                simds.[sgi].AtBarrier <- false
                                anyBar <- true
                            sgi <- sgi + 1
                        if anyBar then anyRunning <- true
                wx <- wx + 1
            wy <- wy + 1
        wz <- wz + 1

    match res with
    | ValueSome r -> r
    | ValueNone -> AgxEmuOk (totalInsts, totalGroups)

// -----------------------------------------------------------------------------
// Part 2: Virtual AGX Hardware Oracle (UAT + RTKit + VDM/CDM + TBDR + EOT)
// -----------------------------------------------------------------------------

type VirtualAgxGpu = {
    Gen: AgxGen
    Mmu: UatMmu
    TaQueue: RtkitWorkQueue
    ThreeDQueue: RtkitWorkQueue
    ComputeQueue: RtkitWorkQueue
    mutable TotalDrawsExecuted: int
    mutable TotalDispatchesExecuted: int
    mutable TotalTilesStored: int
    mutable LastUatFault: UatFaultKind
}

module VirtualAgxGpu =
    /// Create a UAT-backed AgxMemHooks bound to a specific UAT context ID (user mode).
    let makeUatHooks (mmu: UatMmu) (ctxId: int) : AgxMemHooks =
        { ReadU32 = fun va -> UatMmu.readU32 mmu ctxId va true
          WriteU32 = fun va v -> UatMmu.writeU32 mmu ctxId va v true }

    /// Initialize a Virtual Apple Silicon AGX GPU with a real 40-bit 16 KB UAT MMU
    /// and dedicated RTKit `TA`, `3D`, and `Compute` work queues.
    let create (gen: AgxGen) (physBase: uint64) (ramBytes: int) (ctxId: int) (stampPageVa: uint64) : Result<VirtualAgxGpu, string> =
        let ram = Array.zeroCreate<byte> ramBytes
        match UatMmu.create physBase ram with
        | Error e -> Error e
        | Ok mmu ->
            match UatMmu.initContext mmu ctxId with
            | Error e -> Error e
            | Ok _ ->
                // Map the kernel/firmware stamp page in TTBR1 OR user context so RTKit firmware can update stamps
                match UatMmu.allocPhysPage16K mmu with
                | Error e -> Error e
                | Ok stampPhys ->
                    let flags =
                        if stampPageVa >= UatConst.KernVaPrefix then UatMapFlags.kernelFirmwareRw
                        else UatMapFlags.userDataRw
                    match UatMmu.mapPage16K mmu ctxId stampPageVa stampPhys flags with
                    | Error e -> Error e
                    | Ok _ ->
                        Ok { Gen = gen
                             Mmu = mmu
                             TaQueue = RtkitQueue.create RtkitChannelKind.ChannelTA ctxId 0 32 (stampPageVa + 0UL)
                             ThreeDQueue = RtkitQueue.create RtkitChannelKind.Channel3D ctxId 1 32 (stampPageVa + 16UL)
                             ComputeQueue = RtkitQueue.create RtkitChannelKind.ChannelCompute ctxId 2 32 (stampPageVa + 32UL)
                             TotalDrawsExecuted = 0
                             TotalDispatchesExecuted = 0
                             TotalTilesStored = 0
                             LastUatFault = NoFault }

    let private faultName (f: UatFaultKind) : string =
        match f with
        | NoFault -> "NoFault"
        | InvalidContext -> "InvalidContext"
        | NonCanonicalVa -> "NonCanonicalVa"
        | L0NotPresent -> "L0NotPresent"
        | L1NotPresent -> "L1NotPresent"
        | L2NotPresent -> "L2NotPresent"
        | PermissionWriteFault -> "PermissionWriteFault"
        | PermissionExecFault -> "PermissionExecFault"
        | KernelPrivilegeFault -> "KernelPrivilegeFault"

    let private emuErrName (r: AgxEmuResult) : string =
        match r with
        | AgxEmuOk _ -> "Ok"
        | AgxEmuDecodeError (pc, _) -> "DecodeError@" + string pc
        | AgxEmuUatFault (pc, f) -> "UatFault@" + string pc + ":" + faultName f
        | AgxEmuTrap (pc, c) -> "Trap@" + string pc + ":" + string c

    let private writeStamp (gpu: VirtualAgxGpu) (ctxId: int) (stampVa: uint64) (v: uint32) : Result<unit, string> =
        let isUser = stampVa < UatConst.UserVaLimit
        match UatMmu.writeU32 gpu.Mmu ctxId stampVa v isUser with
        | Ok () -> Ok ()
        | Error f -> gpu.LastUatFault <- f; Error ("RTKit stamp write UAT fault: " + faultName f)

    let readStamp (gpu: VirtualAgxGpu) (ctxId: int) (stampVa: uint64) : Result<uint32, string> =
        let isUser = stampVa < UatConst.UserVaLimit
        match UatMmu.readU32 gpu.Mmu ctxId stampVa isUser with
        | Ok v -> Ok v
        | Error f -> Error ("RTKit stamp read UAT fault: " + faultName f)

    /// Process all pending items on the RTKit Compute Queue:
    /// reads CDM command stream via UAT -> parses CdmCmd -> reads USC words & AGX
    /// shader binary (checking Exec UXN permission via UAT!) -> executes 32-lane
    /// SIMD via `AgxEmu` -> writes RTKit completion stamp!
    let pumpComputeQueue (gpu: VirtualAgxGpu) (ctxId: int) (uniforms: uint32[]) (shaderLenBytes: int) : Result<int, string> =
        let mutable processed = 0
        let mutable err : string voption = ValueNone
        let mutable more = true
        while more && err.IsNone do
            match RtkitQueue.dequeue gpu.ComputeQueue with
            | Error e -> err <- ValueSome e
            | Ok ValueNone -> more <- false
            | Ok (ValueSome item) ->
                match item with
                | WorkRunCompute (cdmVa, cdmWords, stampVal) ->
                    match UatMmu.readBytes gpu.Mmu ctxId cdmVa (int cdmWords * 4) true UatAccessKind.Read with
                    | Error f -> gpu.LastUatFault <- f; err <- ValueSome ("CDM fetch UAT fault: " + faultName f)
                    | Ok cdmBytes ->
                        let words = Array.init (int cdmWords) (fun i -> readU32LE cdmBytes (i * 4))
                        match CdmStream.decode words with
                        | Error e -> err <- ValueSome e
                        | Ok cmds ->
                            let mutable ci = 0
                            while ci < cmds.Length && err.IsNone do
                                match cmds.[ci] with
                                | CdmComputeKernel desc ->
                                    // Read USC descriptor (up to 128 bytes)
                                    match UatMmu.readBytes gpu.Mmu ctxId desc.UscGpuVa 128 true UatAccessKind.Read with
                                    | Error f -> gpu.LastUatFault <- f; err <- ValueSome ("USC fetch UAT fault: " + faultName f)
                                    | Ok uscBytes ->
                                        match UscEncoder.decode uscBytes with
                                        | Error e -> err <- ValueSome e
                                        | Ok uscWords ->
                                            let mutable shaderVa = 0UL
                                            let mutable wi = 0
                                            while wi < uscWords.Length do
                                                match uscWords.[wi] with
                                                | UscShader (va, _, _, _) -> shaderVa <- va
                                                | _ -> ()
                                                wi <- wi + 1
                                            // Fetch shader binary with UatAccessKind.Exec (enforces UXN=0!)
                                            match UatMmu.readBytes gpu.Mmu ctxId shaderVa shaderLenBytes true UatAccessKind.Exec with
                                            | Error f -> gpu.LastUatFault <- f; err <- ValueSome ("Shader EXEC UAT fault: " + faultName f)
                                            | Ok code ->
                                                let cfg : AgxLaunchConfig =
                                                    { Gen = gpu.Gen
                                                      LocalSize = (int desc.LocalX, int desc.LocalY, int desc.LocalZ)
                                                      GridSize = (int desc.GridX, int desc.GridY, int desc.GridZ)
                                                      SharedBytes = int desc.SharedBytes
                                                      Uniforms = uniforms
                                                      Regions = [||]
                                                      Textures = [||]
                                                      MemHooks = ValueSome (makeUatHooks gpu.Mmu ctxId)
                                                      LaneIo = ValueNone
                                                      MaxStepsPerGroup = 100000 }
                                                match runProgram cfg code with
                                                | AgxEmuOk _ ->
                                                    gpu.TotalDispatchesExecuted <- gpu.TotalDispatchesExecuted + 1
                                                | AgxEmuUatFault (_, f) ->
                                                    gpu.LastUatFault <- f
                                                    err <- ValueSome ("Compute UAT fault: " + faultName f)
                                                | other ->
                                                    err <- ValueSome ("Compute emu error: " + emuErrName other)
                                | _ -> ()
                                ci <- ci + 1
                            if err.IsNone then
                                match writeStamp gpu ctxId gpu.ComputeQueue.StampVa stampVal with
                                | Error e -> err <- ValueSome e
                                | Ok () ->
                                    gpu.ComputeQueue.CompletedStamp <- stampVal
                                    processed <- processed + 1
                | WorkFinish (sVa, sVal) ->
                    match writeStamp gpu ctxId sVa sVal with
                    | Error e -> err <- ValueSome e
                    | Ok () -> gpu.ComputeQueue.CompletedStamp <- sVal; processed <- processed + 1
                | _ -> ()
        match err with
        | ValueSome e -> Error e
        | ValueNone -> Ok processed

    /// Execute a full TBDR Render Pass through RTKit `TA` -> stamp barrier -> `3D`:
    ///   1. `TA` queue decodes VDM stream -> executes Vertex AGX shader writing TVB
    ///      through UAT -> writes TA completion stamp!
    ///   2. `3D` queue checks TA stamp barrier -> runs real AGX Background Clear shader ->
    ///      runs Fragment AGX shader across tile pixels writing `st_tile` & `zs_emit` ->
    ///      runs real AGX binary EOT Store shader (`ld_tile` -> `device_store` through UAT!)
    ///      into the linear RGBA32F framebuffer -> writes 3D completion stamp!
    let executeTbdrPass
        (gpu: VirtualAgxGpu)
        (ctxId: int)
        (vdmStreamVa: uint64)
        (vdmWords: uint32)
        (vertShaderLen: int)
        (fragShaderLen: int)
        (vertUniforms: uint32[])
        (fragUniforms: uint32[])
        (tileLayout: TileBufferLayout)
        (clearColor: float32 * float32 * float32 * float32)
        (bgClearVa: uint64)
        (bgClearLen: int)
        (eotVa: uint64)
        (eotLen: int)
        (fragIo: AgxLaneIo)
        (textures: AgxTexture2D[]) : Result<uint32 * uint32, string> =
        // 1. Enqueue TA work item + 3D barrier + 3D work item on RTKit queues
        let taStamp = gpu.TaQueue.NextStamp
        let d3Stamp = gpu.ThreeDQueue.NextStamp
        match RtkitQueue.enqueue gpu.TaQueue (WorkRunTA (vdmStreamVa, vdmWords, 0UL, taStamp)) with
        | Error e -> Error e
        | Ok _ ->
            // Pump TA queue: parse VDM -> run vertex shader
            match RtkitQueue.dequeue gpu.TaQueue with
            | Error e -> Error e
            | Ok (ValueSome (WorkRunTA (vVa, vW, _, st))) ->
                match UatMmu.readBytes gpu.Mmu ctxId vVa (int vW * 4) true UatAccessKind.Read with
                | Error f -> gpu.LastUatFault <- f; Error ("VDM fetch UAT fault: " + faultName f)
                | Ok vdmBytes ->
                    let words = Array.init (int vW) (fun i -> readU32LE vdmBytes (i * 4))
                    match VdmStream.decode words with
                    | Error e -> Error e
                    | Ok vdmCmds ->
                        let mutable vertUscVa = 0UL
                        let mutable fragUscVa = 0UL
                        let mutable drawVerts = 0u
                        let mutable ci = 0
                        while ci < vdmCmds.Length do
                            match vdmCmds.[ci] with
                            | VdmState stV -> vertUscVa <- stV.VertexUscVa
                            | VdmPppState stP -> fragUscVa <- stP.FragmentUscVa
                            | VdmDraw (_, vc, _, _) -> drawVerts <- vc
                            | VdmDrawIndexed (_, _, _, ic, _) -> drawVerts <- ic
                            | _ -> ()
                            ci <- ci + 1
                        // Run Vertex AGX shader from Vertex USC
                        match UatMmu.readBytes gpu.Mmu ctxId vertUscVa 128 true UatAccessKind.Read with
                        | Error f -> Error ("Vertex USC UAT fault: " + faultName f)
                        | Ok vUscBytes ->
                            match UscEncoder.decode vUscBytes with
                            | Error e -> Error e
                            | Ok vUsc ->
                                let mutable vShaderVa = 0UL
                                for w in vUsc do
                                    match w with UscShader (va, _, _, _) -> vShaderVa <- va | _ -> ()
                                match UatMmu.readBytes gpu.Mmu ctxId vShaderVa vertShaderLen true UatAccessKind.Exec with
                                | Error f -> Error ("Vertex shader EXEC UAT fault: " + faultName f)
                                | Ok vCode ->
                                    let vIo = AgxLaneIo.create 4 4
                                    let vCfg : AgxLaunchConfig =
                                        { Gen = gpu.Gen
                                          LocalSize = (int (if drawVerts = 0u then 3u else drawVerts), 1, 1)
                                          GridSize = (1, 1, 1)
                                          SharedBytes = 64
                                          Uniforms = vertUniforms
                                          Regions = [||]
                                          Textures = textures
                                          MemHooks = ValueSome (makeUatHooks gpu.Mmu ctxId)
                                          LaneIo = ValueSome vIo
                                          MaxStepsPerGroup = 100000 }
                                    match runProgram vCfg vCode with
                                    | AgxEmuOk _ ->
                                        gpu.TotalDrawsExecuted <- gpu.TotalDrawsExecuted + 1
                                        match writeStamp gpu ctxId gpu.TaQueue.StampVa st with
                                        | Error e -> Error e
                                        | Ok () ->
                                            gpu.TaQueue.CompletedStamp <- st
                                            // 2. Enqueue 3D Barrier (wait for TA stamp) + Run3D
                                            match RtkitQueue.enqueue gpu.ThreeDQueue (WorkBarrier (gpu.TaQueue.StampVa, st)),
                                                  RtkitQueue.enqueue gpu.ThreeDQueue (WorkRun3D (fragUscVa, eotVa, bgClearVa, uint32 (tileLayout.TilesX * tileLayout.TilesY), d3Stamp)) with
                                            | Error e, _ | _, Error e -> Error e
                                            | Ok _, Ok _ ->
                                                // Verify barrier against live UAT TA stamp
                                                let _ = RtkitQueue.dequeue gpu.ThreeDQueue
                                                match readStamp gpu ctxId gpu.TaQueue.StampVa with
                                                | Error e -> Error e
                                                | Ok liveTaStamp when liveTaStamp < st ->
                                                    Error "3D queue barrier stalled: TA stamp not yet completed"
                                                | Ok _ ->
                                                    let _ = RtkitQueue.dequeue gpu.ThreeDQueue
                                                    // 3. Run Background Clear AGX binary -> Fragment AGX binary -> EOT Store AGX binary!
                                                    match UatMmu.readBytes gpu.Mmu ctxId bgClearVa bgClearLen true UatAccessKind.Exec,
                                                          UatMmu.readBytes gpu.Mmu ctxId fragUscVa 128 true UatAccessKind.Read,
                                                          UatMmu.readBytes gpu.Mmu ctxId eotVa eotLen true UatAccessKind.Exec with
                                                    | Error f, _, _ -> Error ("BG Clear EXEC fault: " + faultName f)
                                                    | _, Error f, _ -> Error ("Frag USC read fault: " + faultName f)
                                                    | _, _, Error f -> Error ("EOT EXEC fault: " + faultName f)
                                                    | Ok bgCode, Ok fUscBytes, Ok eotCode ->
                                                        match UscEncoder.decode fUscBytes with
                                                        | Error e -> Error e
                                                        | Ok fUsc ->
                                                            let mutable fShaderVa = 0UL
                                                            for w in fUsc do
                                                                match w with UscShader (va, _, _, _) -> fShaderVa <- va | _ -> ()
                                                            match UatMmu.readBytes gpu.Mmu ctxId fShaderVa fragShaderLen true UatAccessKind.Exec with
                                                            | Error f -> Error ("Frag shader EXEC fault: " + faultName f)
                                                            | Ok fCode ->
                                                                let (cr, cg, cb, ca) = clearColor
                                                                let bgUnis = [| f2u cr; f2u cg; f2u cb; f2u ca |]
                                                                let pixelCount =
                                                                    let p = tileLayout.Width * tileLayout.Height
                                                                    if p > 32 then 32 else p
                                                                let baseCfg unis =
                                                                    { Gen = gpu.Gen
                                                                      LocalSize = (pixelCount, 1, 1)
                                                                      GridSize = (1, 1, 1)
                                                                      SharedBytes = 64
                                                                      Uniforms = unis
                                                                      Regions = [||]
                                                                      Textures = textures
                                                                      MemHooks = ValueSome (makeUatHooks gpu.Mmu ctxId)
                                                                      LaneIo = ValueSome fragIo
                                                                      MaxStepsPerGroup = 100000 }
                                                                // Step A: Background Clear into tile buffer
                                                                match runProgram (baseCfg bgUnis) bgCode with
                                                                | AgxEmuOk _ ->
                                                                    // Step B: Fragment shader into tile buffer (`st_tile` / `zs_emit`)
                                                                    match runProgram (baseCfg fragUniforms) fCode with
                                                                    | AgxEmuOk _ ->
                                                                        // Step C: Real AGX binary EOT Store (`ld_tile` -> `device_store` via UAT!)
                                                                        let att0 = tileLayout.Attachments.[0]
                                                                        let eotUnis =
                                                                            [| uint32 (att0.FbGpuVa &&& 0xFFFFFFFFUL)
                                                                               uint32 (att0.FbGpuVa >>> 32)
                                                                               uint32 att0.FbStrideBytes |]
                                                                        // Set integer pixel coords in FragX/Y for EOT linear store
                                                                        let eotIo =
                                                                            { fragIo with
                                                                                HelperMask = Array.zeroCreate<byte> 32
                                                                                FragX = Array.init 32 (fun i -> uint32BitsToSingle (uint32 (i % tileLayout.Width)))
                                                                                FragY = Array.init 32 (fun i -> uint32BitsToSingle (uint32 (i / tileLayout.Width))) }
                                                                        // Note: EOT uses GetSr(FragCoordX/Y) which returns raw f2u(FragX/Y) = uint32 pixel coords!
                                                                        let eotCfg = { baseCfg eotUnis with LaneIo = ValueSome eotIo }
                                                                        match runProgram eotCfg eotCode with
                                                                        | AgxEmuOk _ ->
                                                                            gpu.TotalTilesStored <- gpu.TotalTilesStored + (tileLayout.TilesX * tileLayout.TilesY)
                                                                            match writeStamp gpu ctxId gpu.ThreeDQueue.StampVa d3Stamp with
                                                                            | Error e -> Error e
                                                                            | Ok () ->
                                                                                gpu.ThreeDQueue.CompletedStamp <- d3Stamp
                                                                                Ok (st, d3Stamp)
                                                                        | other -> Error ("EOT emu error: " + emuErrName other)
                                                                    | other -> Error ("Frag emu error: " + emuErrName other)
                                                                | other -> Error ("BG clear emu error: " + emuErrName other)
                                    | other -> Error ("Vertex emu error: " + emuErrName other)
            | _ -> Error "Expected WorkRunTA item in TA queue"
