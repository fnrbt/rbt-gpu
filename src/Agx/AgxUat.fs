module Gpu.Agx.AgxUat

// =============================================================================
// Apple Silicon AGX 40-bit 16 KB UAT (Unified Address Translation) GPU MMU
// =============================================================================
// Grounded in Asahi Linux `drivers/gpu/drm/asahi/mmu.rs` & Apple ARM64 16 KB
// stage-1 page tables used by AGX G13G (M1) & G14G (M2) + ASC/RTKit firmware.
//
// Hardware geometry:
//   - Page granule: 16 KB (16,384 bytes; offset bits [13:0])
//   - Table entries: 2,048 x 8-byte descriptors per 16 KB table (11 bits/level)
//   - 40-bit GPU VA split into 3 hardware levels:
//       * L0 (root): bits [39:36] (4 bits  -> 16 entries x 64 GB = 1 TB)
//       * L1:        bits [35:25] (11 bits -> 2048 entries x 32 MB = 64 GB)
//       * L2 (PTE):  bits [24:14] (11 bits -> 2048 entries x 16 KB = 32 MB)
//       * Offset:    bits [13:0]  (14 bits -> 16 KB page)
//   - Dual translation bases:
//       * TTBR0: per-context user GPU VA space (bits [63:40] = 0, ctx 0..63)
//       * TTBR1: kernel / ASC firmware VA space (high canonical, 0xFFFFFF80_00000000+)
//   - Real 16 KB page tables stored directly in physical RAM (`byte[]`) with
//     exact little-endian 64-bit ARM64/UAT descriptor encodings, plus UAT_HANDOFF
//     protocol, 64-slot TTB table, and TLB cache + invalidation model.
//
// 100% pure F#, freestanding-compatible (zero BCL reflection/collections).

open Gpu.RbtCompat

// -----------------------------------------------------------------------------
// UAT Architectural Constants & Descriptor Bits (Asahi mmu.rs)
// -----------------------------------------------------------------------------

module UatConst =
    let [<Literal>] PageShift       = 14
    let [<Literal>] PageSize        = 16384UL          // 16 KB
    let [<Literal>] PageMask        = 0x3FFFUL
    let [<Literal>] Block32MSize    = 33554432UL       // 32 MB (L1 block)
    let [<Literal>] Block32MMask    = 0x1FFFFFFUL
    let [<Literal>] EntriesPerTable = 2048             // 16 KB / 8 bytes
    let [<Literal>] L0Entries       = 16               // 40-bit VA: bits [39:36]
    let [<Literal>] VaBits          = 40
    let [<Literal>] MaxContexts     = 64               // 64 UAT TTB slots
    let [<Literal>] TtbEntryBytes   = 16               // 8B ttbr0 + 8B ttbr1

    let [<Literal>] KernVaBase      = 0xFFFFFF80_00000000UL
    let [<Literal>] KernVaPrefix    = 0xFFFFFF00_00000000UL
    let [<Literal>] UserVaLimit     = 0x00000100_00000000UL // 1 TB (2^40)

    // Descriptor bits (ARM64 16 KB stage-1 / Apple UAT)
    let [<Literal>] DescValid       = 0x1UL            // bit 0
    let [<Literal>] DescTableOrPage = 0x2UL            // bit 1 (L0/L1: Table, L2: Page)
    let [<Literal>] AttrIndexShift  = 2
    let [<Literal>] AttrIndexMask   = 0x7UL
    let [<Literal>] NonSecureBit    = 0x20UL           // bit 5 (NS)
    let [<Literal>] ApShift         = 6
    let [<Literal>] ApMask          = 0x3UL
    let [<Literal>] ShShift         = 8
    let [<Literal>] ShMask          = 0x3UL
    let [<Literal>] AccessFlagBit   = 0x400UL          // bit 10 (AF)
    let [<Literal>] NotGlobalBit    = 0x800UL          // bit 11 (nG)
    let [<Literal>] AddrMask48      = 0x0000_FFFF_FFFF_C000UL // bits [47:14]
    let [<Literal>] BlockAddrMask48 = 0x0000_FFFF_FE00_0000UL // bits [47:25]
    let [<Literal>] PxnBit          = 1UL <<< 53       // Privileged Execute-Never
    let [<Literal>] UxnBit          = 1UL <<< 54       // User Execute-Never
    let [<Literal>] GpuCoherentBit  = 1UL <<< 55       // Apple UAT coherent marker

    // TTB table valid bit (bit 0 of ttbr0/ttbr1 in UAT TTB array)
    let [<Literal>] TtbValidBit     = 0x1UL

    // UAT_HANDOFF MMIO control register bits (Asahi UAT handoff protocol)
    let [<Literal>] HandoffMagic    = 0x48414E44u      // 'HAND'
    let [<Literal>] HandoffLockBit  = 0x1u
    let [<Literal>] HandoffGpuReady = 0x2u
    let [<Literal>] HandoffCpuOwn   = 0x4u

/// Memory attribute index (MAIR / PTE bits [4:2]).
type UatMemAttr =
    | WriteBackCoherent = 0 // Normal WB-RWA, GPU-coherent with CPU
    | Uncached          = 1 // Device-nGnRE / uncached MMIO
    | WriteCombined     = 2 // Normal Non-Cacheable
    | FirmwareShared    = 3 // ASC / RTKit shared ring & heap

/// Shareability domain (PTE bits [9:8]).
type UatShareability =
    | NonShareable   = 0
    | OuterShareable = 2
    | InnerShareable = 3

/// Access permissions (PTE bits [7:6]).
type UatPerm =
    | RwKernel = 0 // EL1 RW, EL0 none
    | RwUser   = 1 // EL1 RW, EL0 RW
    | RoKernel = 2 // EL1 RO, EL0 none
    | RoUser   = 3 // EL1 RO, EL0 RO

/// Mapping flags for `mapPage16K` / `mapBlock32M`.
[<Struct>]
type UatMapFlags = {
    Attr: UatMemAttr
    Share: UatShareability
    Perm: UatPerm
    GpuCoherent: bool
    Executable: bool // false => sets UXN (and PXN for user mappings)
    Kernel: bool     // true => TTBR1 (nG=0), false => TTBR0 (nG=1)
}

module UatMapFlags =
    let userDataRw =
        { Attr = UatMemAttr.WriteBackCoherent
          Share = UatShareability.InnerShareable
          Perm = UatPerm.RwUser
          GpuCoherent = true
          Executable = false
          Kernel = false }

    let userDataRo =
        { userDataRw with Perm = UatPerm.RoUser }

    let userShaderExec =
        { Attr = UatMemAttr.WriteBackCoherent
          Share = UatShareability.InnerShareable
          Perm = UatPerm.RoUser
          GpuCoherent = true
          Executable = true
          Kernel = false }

    let userUncachedRw =
        { Attr = UatMemAttr.Uncached
          Share = UatShareability.NonShareable
          Perm = UatPerm.RwUser
          GpuCoherent = false
          Executable = false
          Kernel = false }

    let kernelFirmwareRw =
        { Attr = UatMemAttr.FirmwareShared
          Share = UatShareability.OuterShareable
          Perm = UatPerm.RwKernel
          GpuCoherent = true
          Executable = false
          Kernel = true }

/// Requested memory access type for UAT permission checks.
type UatAccessKind =
    | Read  = 0
    | Write = 1
    | Exec  = 2

/// Fault reason returned by a failed UAT hardware page-table walk.
[<Struct>]
type UatFaultKind =
    | NoFault
    | InvalidContext
    | NonCanonicalVa
    | L0NotPresent
    | L1NotPresent
    | L2NotPresent
    | PermissionWriteFault
    | PermissionExecFault
    | KernelPrivilegeFault

/// Result of translating a 40-bit GPU VA through the 3-level 16 KB UAT MMU.
[<Struct>]
type UatWalkResult = {
    Valid: bool
    PhysAddr: uint64
    RawPte: uint64
    IsBlock32M: bool
    UsedTtbr1: bool
    Attr: UatMemAttr
    Share: UatShareability
    Perm: UatPerm
    GpuCoherent: bool
    Executable: bool
    FromTlb: bool
    Fault: UatFaultKind
}

/// TLB invalidation request descriptor (sent to UAT / ASC firmware).
type UatTlbFlush =
    | FlushAll
    | FlushContext of ctxId: int
    | FlushRange of ctxId: int * vaStart: uint64 * pageCount: int

/// UAT_HANDOFF shared control state between host CPU driver and ASC/RTKit firmware.
type UatHandoffState = {
    mutable Magic: uint32
    mutable Flags: uint32
    mutable LockAcquireCount: uint64
    mutable TlbFlushCount: uint64
    mutable TtbBasePhys: uint64
}

[<Struct>]
type TlbEntry = {
    mutable Valid: bool
    mutable CtxId: int
    mutable IsKernel: bool
    mutable VaPage: uint64 // va >>> 14
    mutable PhysPage: uint64
    mutable RawPte: uint64
    mutable IsBlock32M: bool
}

// -----------------------------------------------------------------------------
// Exact Descriptor Encoding / Decoding
// -----------------------------------------------------------------------------

module UatPte =
    let encodeTable (nextTablePhys: uint64) : uint64 =
        (nextTablePhys &&& UatConst.AddrMask48)
        ||| UatConst.DescValid
        ||| UatConst.DescTableOrPage

    let encodePage16K (physAddr: uint64) (f: UatMapFlags) : uint64 =
        let attr = (uint64 (int f.Attr) &&& UatConst.AttrIndexMask) <<< UatConst.AttrIndexShift
        let ap = (uint64 (int f.Perm) &&& UatConst.ApMask) <<< UatConst.ApShift
        let sh = (uint64 (int f.Share) &&& UatConst.ShMask) <<< UatConst.ShShift
        let ng = if f.Kernel then 0UL else UatConst.NotGlobalBit
        let xn =
            if f.Executable then
                if f.Kernel then UatConst.UxnBit else UatConst.PxnBit
            else
                UatConst.UxnBit ||| UatConst.PxnBit
        let coh = if f.GpuCoherent then UatConst.GpuCoherentBit else 0UL
        (physAddr &&& UatConst.AddrMask48)
        ||| UatConst.DescValid
        ||| UatConst.DescTableOrPage
        ||| attr
        ||| UatConst.NonSecureBit
        ||| ap
        ||| sh
        ||| UatConst.AccessFlagBit
        ||| ng
        ||| xn
        ||| coh

    let encodeBlock32M (physAddr: uint64) (f: UatMapFlags) : uint64 =
        // L1 32 MB block: VALID=1, TABLE=0!
        let p = encodePage16K physAddr f
        (p &&& ~~~UatConst.DescTableOrPage &&& ~~~UatConst.AddrMask48)
        ||| (physAddr &&& UatConst.BlockAddrMask48)

    let decodeAttr (pte: uint64) : UatMemAttr =
        match int ((pte >>> UatConst.AttrIndexShift) &&& UatConst.AttrIndexMask) with
        | 0 -> UatMemAttr.WriteBackCoherent
        | 1 -> UatMemAttr.Uncached
        | 2 -> UatMemAttr.WriteCombined
        | _ -> UatMemAttr.FirmwareShared

    let decodeShare (pte: uint64) : UatShareability =
        match int ((pte >>> UatConst.ShShift) &&& UatConst.ShMask) with
        | 0 -> UatShareability.NonShareable
        | 2 -> UatShareability.OuterShareable
        | _ -> UatShareability.InnerShareable

    let decodePerm (pte: uint64) : UatPerm =
        match int ((pte >>> UatConst.ApShift) &&& UatConst.ApMask) with
        | 0 -> UatPerm.RwKernel
        | 1 -> UatPerm.RwUser
        | 2 -> UatPerm.RoKernel
        | _ -> UatPerm.RoUser

    let isValid (pte: uint64) : bool = (pte &&& UatConst.DescValid) <> 0UL
    let isTable (pte: uint64) : bool = (pte &&& 0x3UL) = 0x3UL
    let isBlock (pte: uint64) : bool = (pte &&& 0x3UL) = 0x1UL

// -----------------------------------------------------------------------------
// Live 16 KB Physical Page-Table UAT MMU Instance
// -----------------------------------------------------------------------------

/// Complete 40-bit 16 KB UAT GPU MMU backed by a real physical RAM byte array.
/// Page tables (L0/L1/L2) and the 64-slot TTB array are encoded as authentic
/// little-endian 64-bit descriptors directly inside `PhysRam`.
type UatMmu = {
    PhysBase: uint64
    PhysRam: byte[]
    mutable NextPageOff: int
    TtbOff: int                    // byte offset of 64 x 16B UAT TTB table in PhysRam
    Ttbr1RootPhys: uint64          // shared kernel/firmware L0 root table
    ContextTtbr0Phys: uint64[]     // per-context L0 root tables (0UL = inactive)
    Handoff: UatHandoffState
    Tlb: TlbEntry[]                // 128-entry simulated hardware UAT TLB
    mutable TlbEnabled: bool
    mutable TlbHits: uint64
    mutable TlbMisses: uint64
}

module UatMmu =
    let [<Literal>] private TlbSize = 128

    let inline private physToOff (mmu: UatMmu) (phys: uint64) : int =
        if phys < mmu.PhysBase then -1
        else
            let d = phys - mmu.PhysBase
            if d >= uint64 mmu.PhysRam.Length then -1 else int d

    let private allocTablePage (mmu: UatMmu) : Result<uint64, string> =
        let aligned = (mmu.NextPageOff + 16383) &&& ~~~16383
        if aligned + 16384 > mmu.PhysRam.Length then
            Error "UAT out of 16 KB page-table physical memory"
        else
            let mutable i = 0
            while i < 16384 do
                mmu.PhysRam.[aligned + i] <- 0uy
                i <- i + 1
            mmu.NextPageOff <- aligned + 16384
            Ok (mmu.PhysBase + uint64 aligned)

    let inline private readDesc (mmu: UatMmu) (tablePhys: uint64) (idx: int) : uint64 =
        let off = physToOff mmu tablePhys + idx * 8
        if off < 0 || off + 8 > mmu.PhysRam.Length then 0UL
        else readU64LE mmu.PhysRam off

    let inline private writeDesc (mmu: UatMmu) (tablePhys: uint64) (idx: int) (desc: uint64) : unit =
        let off = physToOff mmu tablePhys + idx * 8
        if off >= 0 && off + 8 <= mmu.PhysRam.Length then
            writeU64LE mmu.PhysRam off desc

    let private writeTtbEntry (mmu: UatMmu) (ctxId: int) (ttbr0: uint64) (ttbr1: uint64) =
        let off = mmu.TtbOff + ctxId * UatConst.TtbEntryBytes
        writeU64LE mmu.PhysRam off ttbr0
        writeU64LE mmu.PhysRam (off + 8) ttbr1

    /// Read a raw 16-byte UAT TTB entry (ttbr0, ttbr1) from physical memory.
    let readTtbEntry (mmu: UatMmu) (ctxId: int) : uint64 * uint64 =
        if ctxId < 0 || ctxId >= UatConst.MaxContexts then 0UL, 0UL
        else
            let off = mmu.TtbOff + ctxId * UatConst.TtbEntryBytes
            readU64LE mmu.PhysRam off, readU64LE mmu.PhysRam (off + 8)

    /// Create a UAT MMU backed by `physRam` (at physical base `physBase`, >= 16 KB aligned).
    let create (physBase: uint64) (physRam: byte[]) : Result<UatMmu, string> =
        if physRam.Length < 16384 * 8 then
            Error "UAT requires at least 128 KB physical RAM for TTB + root tables"
        else
            let mmu =
                { PhysBase = physBase
                  PhysRam = physRam
                  NextPageOff = 0
                  TtbOff = 0
                  Ttbr1RootPhys = 0UL
                  ContextTtbr0Phys = Array.zeroCreate<uint64> UatConst.MaxContexts
                  Handoff =
                    { Magic = UatConst.HandoffMagic
                      Flags = UatConst.HandoffGpuReady
                      LockAcquireCount = 0UL
                      TlbFlushCount = 0UL
                      TtbBasePhys = physBase }
                  Tlb = Array.init TlbSize (fun _ ->
                    { Valid = false; CtxId = -1; IsKernel = false; VaPage = 0UL
                      PhysPage = 0UL; RawPte = 0UL; IsBlock32M = false })
                  TlbEnabled = true
                  TlbHits = 0UL
                  TlbMisses = 0UL }
            // Page 0: 64-slot UAT TTB table (16 KB)
            match allocTablePage mmu with
            | Error e -> Error e
            | Ok ttbPhys ->
                // Page 1: shared TTBR1 kernel/firmware L0 root table (16 KB)
                match allocTablePage mmu with
                | Error e -> Error e
                | Ok ttbr1Root ->
                    let mmu2 =
                        { mmu with
                            TtbOff = physToOff mmu ttbPhys
                            Ttbr1RootPhys = ttbr1Root }
                    mmu2.Handoff.TtbBasePhys <- ttbPhys
                    // Install shared TTBR1 in every context slot (matching Asahi UAT)
                    let mutable c = 0
                    while c < UatConst.MaxContexts do
                        writeTtbEntry mmu2 c 0UL (ttbr1Root ||| UatConst.TtbValidBit)
                        c <- c + 1
                    Ok mmu2

    /// Acquire the UAT_HANDOFF lock (CPU takes ownership for TTB/TLB updates).
    let handoffAcquire (mmu: UatMmu) : bool =
        if (mmu.Handoff.Flags &&& UatConst.HandoffLockBit) <> 0u then false
        else
            mmu.Handoff.Flags <- mmu.Handoff.Flags ||| UatConst.HandoffLockBit ||| UatConst.HandoffCpuOwn
            mmu.Handoff.LockAcquireCount <- mmu.Handoff.LockAcquireCount + 1UL
            true

    /// Release the UAT_HANDOFF lock back to ASC/RTKit firmware.
    let handoffRelease (mmu: UatMmu) : unit =
        mmu.Handoff.Flags <- mmu.Handoff.Flags &&& ~~~(UatConst.HandoffLockBit ||| UatConst.HandoffCpuOwn)

    /// Allocate a fresh 16 KB physical backing data page from the UAT RAM pool.
    let allocPhysPage16K (mmu: UatMmu) : Result<uint64, string> =
        allocTablePage mmu

    /// Allocate & activate a per-context TTBR0 L0 root page table (ctxId in 0..63).
    let initContext (mmu: UatMmu) (ctxId: int) : Result<uint64, string> =
        if ctxId < 0 || ctxId >= UatConst.MaxContexts then
            Error "UAT context ID out of range (0..63)"
        elif mmu.ContextTtbr0Phys.[ctxId] <> 0UL then
            Ok mmu.ContextTtbr0Phys.[ctxId]
        else
            match allocTablePage mmu with
            | Error e -> Error e
            | Ok rootPhys ->
                mmu.ContextTtbr0Phys.[ctxId] <- rootPhys
                writeTtbEntry mmu ctxId (rootPhys ||| UatConst.TtbValidBit) (mmu.Ttbr1RootPhys ||| UatConst.TtbValidBit)
                Ok rootPhys

    /// Classify canonical 40-bit VA into (isKernel, va40) or Error.
    let inline private classifyVa (va: uint64) : Result<bool * uint64, UatFaultKind> =
        if va < UatConst.UserVaLimit then
            Ok (false, va)
        elif (va &&& 0xFFFFFF00_00000000UL) = UatConst.KernVaPrefix then
            Ok (true, va &&& 0x000000FF_FFFFFFFFUL)
        else
            Error NonCanonicalVa

    let private ensureSubTable (mmu: UatMmu) (parentPhys: uint64) (idx: int) : Result<uint64, string> =
        let cur = readDesc mmu parentPhys idx
        if UatPte.isTable cur then
            Ok (cur &&& UatConst.AddrMask48)
        elif UatPte.isBlock cur then
            Error "Cannot split existing 32 MB L1 block mapping"
        else
            match allocTablePage mmu with
            | Error e -> Error e
            | Ok childPhys ->
                writeDesc mmu parentPhys idx (UatPte.encodeTable childPhys)
                Ok childPhys

    /// Map a 16 KB page in the 3-level UAT page table (TTBR0 for user VA, TTBR1 for kernel VA).
    let mapPage16K (mmu: UatMmu) (ctxId: int) (va: uint64) (physAddr: uint64) (flags: UatMapFlags) : Result<uint64, string> =
        if (va &&& UatConst.PageMask) <> 0UL || (physAddr &&& UatConst.PageMask) <> 0UL then
            Error "UAT 16 KB mapping requires 16 KB-aligned VA and PA"
        else
            match classifyVa va with
            | Error _ -> Error "Non-canonical 40-bit UAT VA"
            | Ok (isKern, va40) ->
                if isKern <> flags.Kernel then
                    Error "VA canonical region does not match flags.Kernel (TTBR0 vs TTBR1)"
                else
                    let rootPhys =
                        if isKern then mmu.Ttbr1RootPhys
                        elif ctxId >= 0 && ctxId < UatConst.MaxContexts then mmu.ContextTtbr0Phys.[ctxId]
                        else 0UL
                    if rootPhys = 0UL then
                        Error "UAT context TTBR0 not initialized"
                    else
                        let l0i = int ((va40 >>> 36) &&& 0xFUL)
                        let l1i = int ((va40 >>> 25) &&& 0x7FFUL)
                        let l2i = int ((va40 >>> 14) &&& 0x7FFUL)
                        match ensureSubTable mmu rootPhys l0i with
                        | Error e -> Error e
                        | Ok l1Phys ->
                            match ensureSubTable mmu l1Phys l1i with
                            | Error e -> Error e
                            | Ok l2Phys ->
                                let pte = UatPte.encodePage16K physAddr flags
                                writeDesc mmu l2Phys l2i pte
                                Ok pte

    /// Map a 32 MB L1 block entry in the UAT page table.
    let mapBlock32M (mmu: UatMmu) (ctxId: int) (va: uint64) (physAddr: uint64) (flags: UatMapFlags) : Result<uint64, string> =
        if (va &&& UatConst.Block32MMask) <> 0UL || (physAddr &&& UatConst.Block32MMask) <> 0UL then
            Error "UAT 32 MB block mapping requires 32 MB-aligned VA and PA"
        else
            match classifyVa va with
            | Error _ -> Error "Non-canonical 40-bit UAT VA"
            | Ok (isKern, va40) ->
                let rootPhys =
                    if isKern then mmu.Ttbr1RootPhys
                    elif ctxId >= 0 && ctxId < UatConst.MaxContexts then mmu.ContextTtbr0Phys.[ctxId]
                    else 0UL
                if rootPhys = 0UL then Error "UAT context TTBR0 not initialized"
                else
                    let l0i = int ((va40 >>> 36) &&& 0xFUL)
                    let l1i = int ((va40 >>> 25) &&& 0x7FFUL)
                    match ensureSubTable mmu rootPhys l0i with
                    | Error e -> Error e
                    | Ok l1Phys ->
                        let pte = UatPte.encodeBlock32M physAddr flags
                        writeDesc mmu l1Phys l1i pte
                        Ok pte

    /// Unmap a 16 KB L2 page entry (note: caller must issue `flushTlb` for hardware coherence!).
    let unmapPage16K (mmu: UatMmu) (ctxId: int) (va: uint64) : bool =
        match classifyVa va with
        | Error _ -> false
        | Ok (isKern, va40) ->
            let rootPhys =
                if isKern then mmu.Ttbr1RootPhys
                elif ctxId >= 0 && ctxId < UatConst.MaxContexts then mmu.ContextTtbr0Phys.[ctxId]
                else 0UL
            if rootPhys = 0UL then false
            else
                let l0d = readDesc mmu rootPhys (int ((va40 >>> 36) &&& 0xFUL))
                if not (UatPte.isTable l0d) then false
                else
                    let l1d = readDesc mmu (l0d &&& UatConst.AddrMask48) (int ((va40 >>> 25) &&& 0x7FFUL))
                    if not (UatPte.isTable l1d) then false
                    else
                        let l2Phys = l1d &&& UatConst.AddrMask48
                        let l2i = int ((va40 >>> 14) &&& 0x7FFUL)
                        let old = readDesc mmu l2Phys l2i
                        writeDesc mmu l2Phys l2i 0UL
                        UatPte.isValid old

    /// Execute a UAT TLB invalidation command (all / per-context / VA range).
    let flushTlb (mmu: UatMmu) (req: UatTlbFlush) : unit =
        mmu.Handoff.TlbFlushCount <- mmu.Handoff.TlbFlushCount + 1UL
        let mutable i = 0
        while i < mmu.Tlb.Length do
            let e = mmu.Tlb.[i]
            if e.Valid then
                match req with
                | FlushAll ->
                    mmu.Tlb.[i].Valid <- false
                | FlushContext cid ->
                    if not e.IsKernel && e.CtxId = cid then mmu.Tlb.[i].Valid <- false
                | FlushRange (cid, vaStart, pageCount) ->
                    let p0 = vaStart >>> UatConst.PageShift
                    let p1 = p0 + uint64 (if pageCount < 1 then 1 else pageCount)
                    if (e.IsKernel || e.CtxId = cid) && e.VaPage >= p0 && e.VaPage < p1 then
                        mmu.Tlb.[i].Valid <- false
            i <- i + 1

    let private failWalk (fault: UatFaultKind) (usedTtbr1: bool) : UatWalkResult =
        { Valid = false; PhysAddr = 0UL; RawPte = 0UL; IsBlock32M = false; UsedTtbr1 = usedTtbr1
          Attr = UatMemAttr.Uncached; Share = UatShareability.NonShareable; Perm = UatPerm.RoKernel
          GpuCoherent = false; Executable = false; FromTlb = false; Fault = fault }

    let private checkAccess (pte: uint64) (isKernSpace: bool) (isUserCaller: bool) (access: UatAccessKind) : UatFaultKind =
        let perm = UatPte.decodePerm pte
        if isUserCaller && (isKernSpace || perm = UatPerm.RwKernel || perm = UatPerm.RoKernel) then
            KernelPrivilegeFault
        elif access = UatAccessKind.Write && (perm = UatPerm.RoUser || perm = UatPerm.RoKernel) then
            PermissionWriteFault
        elif access = UatAccessKind.Exec then
            let xn = if isUserCaller then (pte &&& UatConst.UxnBit) <> 0UL else (pte &&& UatConst.PxnBit) <> 0UL
            if xn then PermissionExecFault else NoFault
        else
            NoFault

    let private buildOkWalk (pa: uint64) (pte: uint64) (isBlock: bool) (isKern: bool) (fromTlb: bool) : UatWalkResult =
        let execOk = if isKern then (pte &&& UatConst.PxnBit) = 0UL else (pte &&& UatConst.UxnBit) = 0UL
        { Valid = true
          PhysAddr = pa
          RawPte = pte
          IsBlock32M = isBlock
          UsedTtbr1 = isKern
          Attr = UatPte.decodeAttr pte
          Share = UatPte.decodeShare pte
          Perm = UatPte.decodePerm pte
          GpuCoherent = (pte &&& UatConst.GpuCoherentBit) <> 0UL
          Executable = execOk
          FromTlb = fromTlb
          Fault = NoFault }

    /// Perform a hardware 3-level 16 KB UAT page-table walk (with optional TLB lookup).
    let walkVa (mmu: UatMmu) (ctxId: int) (va: uint64) (isUserCaller: bool) (access: UatAccessKind) : UatWalkResult =
        if ctxId < 0 || ctxId >= UatConst.MaxContexts then
            failWalk InvalidContext false
        else
            match classifyVa va with
            | Error f -> failWalk f false
            | Ok (isKern, va40) ->
                let vaPage = va >>> UatConst.PageShift
                let tlbIdx = int ((vaPage ^^^ (uint64 ctxId * 131UL)) &&& uint64 (TlbSize - 1))
                if mmu.TlbEnabled then
                    let te = mmu.Tlb.[tlbIdx]
                    if te.Valid && te.IsKernel = isKern && (isKern || te.CtxId = ctxId) && te.VaPage = vaPage then
                        mmu.TlbHits <- mmu.TlbHits + 1UL
                        let f = checkAccess te.RawPte isKern isUserCaller access
                        if f <> NoFault then failWalk f isKern
                        else
                            let pa = (te.PhysPage <<< UatConst.PageShift) ||| (va &&& UatConst.PageMask)
                            buildOkWalk pa te.RawPte te.IsBlock32M isKern true
                    else
                        mmu.TlbMisses <- mmu.TlbMisses + 1UL
                        let ttbr0, ttbr1 = readTtbEntry mmu ctxId
                        let rootRaw = if isKern then ttbr1 else ttbr0
                        if (rootRaw &&& UatConst.TtbValidBit) = 0UL then
                            failWalk L0NotPresent isKern
                        else
                            let rootPhys = rootRaw &&& UatConst.AddrMask48
                            let l0d = readDesc mmu rootPhys (int ((va40 >>> 36) &&& 0xFUL))
                            if not (UatPte.isTable l0d) then failWalk L0NotPresent isKern
                            else
                                let l1Phys = l0d &&& UatConst.AddrMask48
                                let l1d = readDesc mmu l1Phys (int ((va40 >>> 25) &&& 0x7FFUL))
                                if not (UatPte.isValid l1d) then failWalk L1NotPresent isKern
                                elif UatPte.isBlock l1d then
                                    let f = checkAccess l1d isKern isUserCaller access
                                    if f <> NoFault then failWalk f isKern
                                    else
                                        let pa = (l1d &&& UatConst.BlockAddrMask48) ||| (va40 &&& UatConst.Block32MMask)
                                        mmu.Tlb.[tlbIdx] <-
                                            { Valid = true; CtxId = ctxId; IsKernel = isKern; VaPage = vaPage
                                              PhysPage = pa >>> UatConst.PageShift; RawPte = l1d; IsBlock32M = true }
                                        buildOkWalk pa l1d true isKern false
                                else
                                    let l2Phys = l1d &&& UatConst.AddrMask48
                                    let l2d = readDesc mmu l2Phys (int ((va40 >>> 14) &&& 0x7FFUL))
                                    if not (UatPte.isTable l2d) then failWalk L2NotPresent isKern
                                    else
                                        let f = checkAccess l2d isKern isUserCaller access
                                        if f <> NoFault then failWalk f isKern
                                        else
                                            let pa = (l2d &&& UatConst.AddrMask48) ||| (va40 &&& UatConst.PageMask)
                                            mmu.Tlb.[tlbIdx] <-
                                                { Valid = true; CtxId = ctxId; IsKernel = isKern; VaPage = vaPage
                                                  PhysPage = pa >>> UatConst.PageShift; RawPte = l2d; IsBlock32M = false }
                                            buildOkWalk pa l2d false isKern false
                else
                    // TLB disabled: direct hardware walk
                    let ttbr0, ttbr1 = readTtbEntry mmu ctxId
                    let rootRaw = if isKern then ttbr1 else ttbr0
                    if (rootRaw &&& UatConst.TtbValidBit) = 0UL then failWalk L0NotPresent isKern
                    else
                        let l0d = readDesc mmu (rootRaw &&& UatConst.AddrMask48) (int ((va40 >>> 36) &&& 0xFUL))
                        if not (UatPte.isTable l0d) then failWalk L0NotPresent isKern
                        else
                            let l1d = readDesc mmu (l0d &&& UatConst.AddrMask48) (int ((va40 >>> 25) &&& 0x7FFUL))
                            if not (UatPte.isValid l1d) then failWalk L1NotPresent isKern
                            elif UatPte.isBlock l1d then
                                let f = checkAccess l1d isKern isUserCaller access
                                if f <> NoFault then failWalk f isKern
                                else buildOkWalk ((l1d &&& UatConst.BlockAddrMask48) ||| (va40 &&& UatConst.Block32MMask)) l1d true isKern false
                            else
                                let l2d = readDesc mmu (l1d &&& UatConst.AddrMask48) (int ((va40 >>> 14) &&& 0x7FFUL))
                                if not (UatPte.isTable l2d) then failWalk L2NotPresent isKern
                                else
                                    let f = checkAccess l2d isKern isUserCaller access
                                    if f <> NoFault then failWalk f isKern
                                    else buildOkWalk ((l2d &&& UatConst.AddrMask48) ||| (va40 &&& UatConst.PageMask)) l2d false isKern false

    /// Read a little-endian uint32 via UAT translation (returns Error fault on translation/perm fault).
    let readU32 (mmu: UatMmu) (ctxId: int) (va: uint64) (isUser: bool) : Result<uint32, UatFaultKind> =
        let w = walkVa mmu ctxId va isUser UatAccessKind.Read
        if not w.Valid then Error w.Fault
        else
            let off = physToOff mmu w.PhysAddr
            if off < 0 || off + 4 > mmu.PhysRam.Length then Error L2NotPresent
            else Ok (readU32LE mmu.PhysRam off)

    /// Write a little-endian uint32 via UAT translation (enforces RO/kernel permissions!).
    let writeU32 (mmu: UatMmu) (ctxId: int) (va: uint64) (v: uint32) (isUser: bool) : Result<unit, UatFaultKind> =
        let w = walkVa mmu ctxId va isUser UatAccessKind.Write
        if not w.Valid then Error w.Fault
        else
            let off = physToOff mmu w.PhysAddr
            if off < 0 || off + 4 > mmu.PhysRam.Length then Error L2NotPresent
            else
                writeU32LE mmu.PhysRam off v
                Ok ()

    /// Write a byte slice into UAT-mapped memory (spanning multiple 16 KB pages if needed).
    let writeBytes (mmu: UatMmu) (ctxId: int) (va: uint64) (src: byte[]) (isUser: bool) : Result<unit, UatFaultKind> =
        let mutable pos = 0
        let mutable fault = NoFault
        while pos < src.Length && fault = NoFault do
            let curVa = va + uint64 pos
            let w = walkVa mmu ctxId curVa isUser UatAccessKind.Write
            if not w.Valid then fault <- w.Fault
            else
                let off = physToOff mmu w.PhysAddr
                let pageRem = int (UatConst.PageSize - (curVa &&& UatConst.PageMask))
                let rem = src.Length - pos
                let chunk = if rem < pageRem then rem else pageRem
                if off < 0 || off + chunk > mmu.PhysRam.Length then fault <- L2NotPresent
                else
                    let mutable k = 0
                    while k < chunk do
                        mmu.PhysRam.[off + k] <- src.[pos + k]
                        k <- k + 1
                    pos <- pos + chunk
        if fault = NoFault then Ok () else Error fault

    /// Read a byte slice from UAT-mapped memory (with explicit access kind so Exec checks UXN!).
    let readBytes (mmu: UatMmu) (ctxId: int) (va: uint64) (len: int) (isUser: bool) (access: UatAccessKind) : Result<byte[], UatFaultKind> =
        let dst = Array.zeroCreate<byte> len
        let mutable pos = 0
        let mutable fault = NoFault
        while pos < len && fault = NoFault do
            let curVa = va + uint64 pos
            let w = walkVa mmu ctxId curVa isUser access
            if not w.Valid then fault <- w.Fault
            else
                let off = physToOff mmu w.PhysAddr
                let pageRem = int (UatConst.PageSize - (curVa &&& UatConst.PageMask))
                let rem = len - pos
                let chunk = if rem < pageRem then rem else pageRem
                if off < 0 || off + chunk > mmu.PhysRam.Length then fault <- L2NotPresent
                else
                    let mutable k = 0
                    while k < chunk do
                        dst.[pos + k] <- mmu.PhysRam.[off + k]
                        k <- k + 1
                    pos <- pos + chunk
        if fault = NoFault then Ok dst else Error fault
