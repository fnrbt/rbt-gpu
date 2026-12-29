/// Linux amdgpu compute-ring packets (soc15d.h, nvd.h). Code and arguments
/// share an immutable, per-submission mapping. No user-supplied PM4.
module internal Rbt.Gpu.AmdLaunch

open System
open Gpu.Rdna
open Rbt.Gpu.Hardware

let argsOffset = 4096
let codeOffset = 8192

let identify did family major (discovery:uint32) =
    match did,family,major,discovery with
    | (0x15dd | 0x15d8),142,9,(0u | 0x090100u) -> Gfx902 // Raven / Picasso, GC 9.1.0
    | 0x73df,143,10,(0u | 0x0a0302u) -> Gfx1031 // Navi 22, GC 10.3.2
    | _ -> raise (NotSupportedException(sprintf "unsupported amdgpu PCI ID 1002:%04x family %d GC %06x" did family discovery))

let size target (desc: RdnaDispatchDesc) =
    let p = desc.Program
    let x,y,z = desc.Workgroups
    let lx,ly,lz = p.LocalSize
    if (target <> Gfx902 && target <> Gfx1031) || target <> p.Target ||
       min x (min y z) < 1 || min lx (min ly lz) < 1 || max lx (max ly lz) > 1024 || lx*ly*lz > 1024 ||
       p.Code.Length = 0 || p.Code.Length % 4 <> 0 || p.Code.Length > 16*1024*1024 ||
       p.GroupSegmentBytes < 0 || p.GroupSegmentBytes > 65536 || p.ComputePgmRsrc3 <> 0u ||
       p.ComputePgmRsrc2 &&& 1u <> 0u || (p.ComputePgmRsrc2 >>> 1 &&& 31u) <> uint32 (p.KernargSgpr+2) ||
       p.KernargSize <> desc.Kernargs.Length || p.KernargSize > codeOffset-argsOffset || p.KernargSize < 8*p.Arguments.Length+12 then
        invalidArg "desc" "unsupported amdgpu launch layout"
    uint64 (codeOffset + p.Code.Length)

let commands (desc: RdnaDispatchDesc) (baseVa:uint64) alignment =
    let p = desc.Program
    let wave32 = waveSize p.Target = 32
    let pgm = baseVa + uint64 codeOffset
    let args = baseVa + uint64 argsOffset
    let gx,gy,gz = desc.Workgroups
    let lx,ly,lz = p.LocalSize
    let words = ResizeArray<uint32>(64)
    let put x = words.Add x
    // Type 3, compute SHADER_TYPE, count = body length minus one.
    let packet op count = put (0xc0000002u ||| (uint32 (count-1) <<< 16) ||| (op <<< 8))
    let sh reg count = packet 0x76u (count+1); put reg
    // Invalidate instruction, scalar and vector caches before observing CPU
    // uploads. Kernel-managed submission fences flush completed shader writes.
    packet 0x58u (if wave32 then 7 else 6)
    put (if wave32 then 0u else 0x28c40000u)
    put 0xffffffffu; put 0xffffffu; put 0u; put 0u; put 0x20u
    if wave32 then put 0xc381u // GLI, GLK, GLV, GL1, GL2 invalidate + GL2 writeback
    sh 0x20cu 2; put (uint32 (pgm >>> 8)); put (uint32 (pgm >>> 40))
    sh 0x212u 2; put p.ComputePgmRsrc1; put p.DispatchRsrc2
    sh 0x215u 1; put 0u // no wave limit
    sh 0x207u 3; put (uint32 lx); put (uint32 ly); put (uint32 lz)
    sh 0x240u (p.KernargSgpr+2)
    for _ in 1 .. p.KernargSgpr do put 0u
    put (uint32 args); put (uint32 (args >>> 32))
    packet 0x15u 4; put (uint32 gx); put (uint32 gy); put (uint32 gz); put p.DispatchInitiator
    while words.Count * 4 % alignment <> 0 do put 0xffff1000u
    words.ToArray()
