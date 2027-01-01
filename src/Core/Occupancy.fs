module Gpu.Occupancy

// =============================================================================
// Target GPU Occupancy & Latency Cost Models (AmdGcn3, AgxIsa, IntelGen12)
// =============================================================================
// Explicit hardware register-file occupancy cliffs & latency tables shared across
// SimtOpt (pressure-aware Schedule + SGPR scalarization), GpuPeephole (fp16 packing),
// and backend RegAlloc (AmdBackend, AgxCompiler, IntelBackend).
//
// 100% pure F#, freestanding (#if RBT clean, zero external deps).

[<Struct; RequireQualifiedAccess>]
type OccupancyTarget =
    | AmdGcn3
    | AgxIsa
    | IntelGen12
    | GenericGpu

[<Struct; RequireQualifiedAccess>]
type IntelGrfMode =
    | Grf128
    | Grf256

type TargetProfile = {
    Target: OccupancyTarget
    Name: string
    WaveSize: int
    MaxPhysicalRegs: int
    AllocatableRegs: int
    MaxScalarRegs: int
    /// Target live-value pressure limit passed into `Rbt.Compiler.Core.Schedule`
    /// so latency-hiding hoists stay beneath the backend's occupancy cliff.
    SchedulePressureLimit: int
    /// Hardware latency estimates (in cycles) for `CostModel`.
    TextureLatency: int
    BufferLatency: int
    SharedLatency: int
    UniformLatency: int
    TranscendentalLatency: int
    AluLatency: int
    SupportsFp16Packing: bool
    SupportsFreeAbsNeg: bool
    SupportsFreeSat: bool
    SupportsFma: bool
}

type OccupancyReport = {
    Target: OccupancyTarget
    BeforeRegs: int
    AfterRegs: int
    BeforeScalarRegs: int
    AfterScalarRegs: int
    BeforeOccupancy: int
    AfterOccupancy: int
    OccupancyUnit: string
    RegBucketLabel: string
    SpillsBefore: int
    SpillsAfter: int
    HalfRegPairsPacked: int
}

// -----------------------------------------------------------------------------
// AMD GCN3 / Polaris / Vega (Wave64, 256 VGPRs/SIMD, 800 SGPRs/SIMD)
// -----------------------------------------------------------------------------

/// VGPR-limited wave64 occupancy per SIMD on AMD GCN3/4/5 (4-VGPR granules):
///   <= 24 -> 10 waves, <= 32 -> 8 waves, <= 40 -> 6 waves,
///   <= 48 -> 5 waves,  <= 64 -> 4 waves, <= 84 -> 3 waves,
///   <= 128 -> 2 waves, > 128 -> 1 wave.
let amdGcn3VgprWaves (vgprs: int) : int =
    let v = if vgprs < 1 then 1 else vgprs
    let gran = ((v + 3) / 4) * 4
    if gran <= 24 then 10
    elif gran <= 32 then 8
    elif gran <= 40 then 6
    elif gran <= 48 then 5
    elif gran <= 64 then 4
    elif gran <= 84 then 3
    elif gran <= 128 then 2
    else 1

/// SGPR-limited wave64 occupancy per SIMD on AMD GCN3/4/5 (8-SGPR granules, 800 SGPRs/SIMD).
let amdGcn3SgprWaves (sgprs: int) : int =
    let s = if sgprs < 8 then 8 else sgprs
    let gran = ((s + 7) / 8) * 8
    let w = 800 / gran
    if w > 10 then 10 elif w < 1 then 1 else w

/// Combined AMD GCN3 wave occupancy per SIMD (`min vgprWaves sgprWaves`).
let amdGcn3Occupancy (vgprs: int) (sgprs: int) : int =
    let vw = amdGcn3VgprWaves vgprs
    let sw = amdGcn3SgprWaves sgprs
    if vw < sw then vw else sw

/// VGPR ceiling for the occupancy tier containing `vgprs`.
let amdGcn3TierCeiling (vgprs: int) : int =
    if vgprs <= 24 then 24
    elif vgprs <= 32 then 32
    elif vgprs <= 48 then 48
    elif vgprs <= 64 then 64
    elif vgprs <= 84 then 84
    elif vgprs <= 128 then 128
    else 256

/// Next tighter AMD GCN3 occupancy cliff below `vgprs` (used to guide pressure-aware scheduling).
let amdGcn3TargetCliff (vgprs: int) : int =
    if vgprs <= 24 then 24
    elif vgprs <= 32 then 24
    elif vgprs <= 48 then 32
    elif vgprs <= 64 then 48
    else 64

let amdGcn3BucketLabel (vgprs: int) (sgprs: int) : string =
    let w = amdGcn3Occupancy vgprs sgprs
    let ceil = amdGcn3TierCeiling vgprs
    sprintf "<=%d VGPR / %d SGPR (%d waves/SIMD)" ceil sgprs w

// -----------------------------------------------------------------------------
// Apple Silicon AGX (G13G M1 / G14G M2, 32-lane SIMD, 128x32-bit GPR file)
// -----------------------------------------------------------------------------

/// AGX hardware GPR allocation bucket (`<=48`, `<=64`, `<=96`, `<=128` 32-bit GPRs).
let agxGprBucket (gprs32: int) : int =
    if gprs32 <= 48 then 48
    elif gprs32 <= 64 then 64
    elif gprs32 <= 96 then 96
    else 128

/// Effective 32-bit GPR count after accounting for packed 16-bit half-register pairs.
let agxEffectiveGprs (gprs32: int) (halfRegPairsPacked: int) : int =
    let eff = gprs32 - (if halfRegPairsPacked > 0 then halfRegPairsPacked else 0)
    if eff < 1 then 1 else eff

/// Achieved AGX threadgroup occupancy (threads/SIMD) for `gprs32` and `halfRegPairsPacked`:
///   <= 48 GPRs  (96 half-regs)  -> 16 threads/SIMD
///   <= 64 GPRs  (128 half-regs) -> 12 threads/SIMD
///   <= 96 GPRs  (192 half-regs) -> 8 threads/SIMD
///   <= 128 GPRs (256 half-regs) -> 6 threads/SIMD
let agxOccupancyThreads (gprs32: int) (halfRegPairsPacked: int) : int =
    let eff = agxEffectiveGprs gprs32 halfRegPairsPacked
    if eff <= 48 then 16
    elif eff <= 64 then 12
    elif eff <= 96 then 8
    else 6

let agxBucketLabel (gprs32: int) (halfRegPairsPacked: int) : string =
    let eff = agxEffectiveGprs gprs32 halfRegPairsPacked
    let b = agxGprBucket eff
    let t = agxOccupancyThreads gprs32 halfRegPairsPacked
    sprintf "<=%d GPR / %d half (%d threads/SIMD)" b (eff * 2) t

// -----------------------------------------------------------------------------
// Intel Gen12 / Xe-LP / Xe-LPG Arrow Lake (128-GRF vs 256-GRF mode)
// -----------------------------------------------------------------------------

/// Select Intel Gen12 GRF mode (`Grf128` -> 8 threads/EU, `Grf256` -> 4 threads/EU).
/// Prefers 128-GRF whenever peak register usage fits inside 128 GRFs without spilling.
let intelGen12ModeAndThreads (peakGrf: int) (spillsAt128: int) (allow256: bool) : IntelGrfMode * int =
    if peakGrf <= 126 && spillsAt128 = 0 then
        IntelGrfMode.Grf128, 8
    elif allow256 then
        IntelGrfMode.Grf256, 4
    else
        IntelGrfMode.Grf128, 8

let intelGen12BucketLabel (mode: IntelGrfMode) (peakGrf: int) : string =
    match mode with
    | IntelGrfMode.Grf128 -> sprintf "128-GRF (peak %d, 8 threads/EU)" peakGrf
    | IntelGrfMode.Grf256 -> sprintf "256-GRF (peak %d, 4 threads/EU)" peakGrf

// -----------------------------------------------------------------------------
// Standard Target Profiles
// -----------------------------------------------------------------------------

let amdGcn3Profile : TargetProfile = {
    Target = OccupancyTarget.AmdGcn3
    Name = "AmdGcn3"
    WaveSize = 64
    MaxPhysicalRegs = 256
    AllocatableRegs = 256
    MaxScalarRegs = 102
    SchedulePressureLimit = 24
    TextureLatency = 200
    BufferLatency = 100
    SharedLatency = 20
    UniformLatency = 20
    TranscendentalLatency = 16
    AluLatency = 4
    SupportsFp16Packing = true
    SupportsFreeAbsNeg = true
    SupportsFreeSat = true
    SupportsFma = true
}

let agxIsaProfile : TargetProfile = {
    Target = OccupancyTarget.AgxIsa
    Name = "AgxIsa"
    WaveSize = 32
    MaxPhysicalRegs = 128
    AllocatableRegs = 120
    MaxScalarRegs = 256
    SchedulePressureLimit = 44
    TextureLatency = 200
    BufferLatency = 100
    SharedLatency = 20
    UniformLatency = 16
    TranscendentalLatency = 16
    AluLatency = 4
    SupportsFp16Packing = true
    SupportsFreeAbsNeg = true
    SupportsFreeSat = true
    SupportsFma = true
}

let intelGen12Profile : TargetProfile = {
    Target = OccupancyTarget.IntelGen12
    Name = "IntelGen12"
    WaveSize = 16
    MaxPhysicalRegs = 128
    AllocatableRegs = 124
    MaxScalarRegs = 0
    SchedulePressureLimit = 96
    TextureLatency = 200
    BufferLatency = 100
    SharedLatency = 24
    UniformLatency = 20
    TranscendentalLatency = 16
    AluLatency = 4
    SupportsFp16Packing = true
    SupportsFreeAbsNeg = true
    SupportsFreeSat = true
    SupportsFma = true
}

let genericGpuProfile : TargetProfile = {
    Target = OccupancyTarget.GenericGpu
    Name = "GenericGpu"
    WaveSize = 32
    MaxPhysicalRegs = 128
    AllocatableRegs = 120
    MaxScalarRegs = 64
    SchedulePressureLimit = 32
    TextureLatency = 200
    BufferLatency = 100
    SharedLatency = 20
    UniformLatency = 20
    TranscendentalLatency = 16
    AluLatency = 4
    SupportsFp16Packing = true
    SupportsFreeAbsNeg = true
    SupportsFreeSat = true
    SupportsFma = true
}

let profileFor (target: OccupancyTarget) : TargetProfile =
    match target with
    | OccupancyTarget.AmdGcn3 -> amdGcn3Profile
    | OccupancyTarget.AgxIsa -> agxIsaProfile
    | OccupancyTarget.IntelGen12 -> intelGen12Profile
    | OccupancyTarget.GenericGpu -> genericGpuProfile

let estimateOccupancy (target: OccupancyTarget) (regs: int) (scalarRegs: int) (halfPairsPacked: int) : int * string * string =
    match target with
    | OccupancyTarget.AmdGcn3 ->
        let w = amdGcn3Occupancy regs scalarRegs
        w, "waves/SIMD", amdGcn3BucketLabel regs scalarRegs
    | OccupancyTarget.AgxIsa ->
        let t = agxOccupancyThreads regs halfPairsPacked
        t, "threads/SIMD", agxBucketLabel regs halfPairsPacked
    | OccupancyTarget.IntelGen12 ->
        let mode, t = intelGen12ModeAndThreads regs (if regs > 126 then 1 else 0) true
        t, "threads/EU", intelGen12BucketLabel mode regs
    | OccupancyTarget.GenericGpu ->
        let w = amdGcn3Occupancy regs scalarRegs
        w, "waves/SIMD", amdGcn3BucketLabel regs scalarRegs
