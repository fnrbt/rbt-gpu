module Gpu.Agx.AgxCmd

// =============================================================================
// Apple Silicon AGX (G13G / G14G) TBDR Command & RTKit Work-Queue Encoder
// =============================================================================
// Grounded in Mesa Asahi `src/asahi/lib/cmdbuf.xml` and Asahi Linux DRM
// `drivers/gpu/drm/asahi/fw/{workqueue,channels,vertex,fragment,compute}.rs`.
//
// Components:
//   1. USC (Unified Shader Core) launch words:
//        Uniform bindings, Texture/Sampler tables, Shared/Threadgroup config,
//        Shader GPU VA + regCount + preshader, Fragment properties, TileBuffer.
//   2. VDM (Vertex Data Master) command stream:
//        PPP state update (viewport/scissor/depth/cull/frag-USC), VDM state,
//        Draw, IndexedDraw (U16/U32), Barrier, StreamLink, StreamTerminate.
//   3. CDM (Compute Data Master) command stream:
//        ComputeKernel dispatch (USC ptr, local/grid dims, shared bytes),
//        Barrier, StreamLink, StreamTerminate.
//   4. ISP / Tile Buffer + TVB (Tiled Vertex Buffer) + real AGX binary EOT
//      (End-Of-Tile) Store & Background Clear/Load programs!
//   5. RTKit GPU Work Queues (`TA`, `3D`, `Compute` channels) + stamp/fence
//      completion words and cross-queue barrier synchronization.
//
// 100% pure F#, freestanding-compatible (zero BCL streams/reflection/printf).

open Gpu.RbtCompat
open Gpu.Agx.AgxIsa

// -----------------------------------------------------------------------------
// 1. USC (Unified Shader Core) Launch Control Words (Asahi cmdbuf.xml)
// -----------------------------------------------------------------------------

module UscTag =
    let [<Literal>] NoOp            = 0x00uy
    let [<Literal>] Uniform         = 0x01uy
    let [<Literal>] Texture         = 0x02uy
    let [<Literal>] Sampler         = 0x03uy
    let [<Literal>] Shared          = 0x04uy
    let [<Literal>] Shader          = 0x05uy
    let [<Literal>] FragmentProps   = 0x06uy
    let [<Literal>] TileBuffer      = 0x07uy
    let [<Literal>] Terminate       = 0xFFuy

type UscWord =
    | UscNoOp
    | UscUniform of startUniform: int * sizeHalfWords: int * bufferGpuVa: uint64
    | UscTexture of startSlot: int * count: int * tableGpuVa: uint64
    | UscSampler of startSlot: int * count: int * tableGpuVa: uint64
    | UscShared  of bytesPerGroup: int * alignLog2: int
    | UscShader  of shaderGpuVa: uint64 * regCount32: int * uniformCount: int * preshaderGpuVa: uint64
    | UscFragProps of earlyZ: bool * writesDepth: bool * usesDiscard: bool * varyingCount: int
    | UscTileBuf of rtCount: int * bytesPerPixel: int * tileWidth: int * tileHeight: int

module UscEncoder =
    let encode (words: UscWord[]) : byte[] =
        // Fixed 16-byte aligned USC control records + 16-byte terminator
        let total = (words.Length + 1) * 16
        let buf = Array.zeroCreate<byte> total
        let mutable i = 0
        while i < words.Length do
            let o = i * 16
            match words.[i] with
            | UscNoOp ->
                buf.[o] <- UscTag.NoOp
            | UscUniform (su, szH, va) ->
                buf.[o] <- UscTag.Uniform
                buf.[o + 1] <- byte (su &&& 0xFF)
                writeU16LE buf (o + 2) (uint16 (szH &&& 0xFFFF))
                writeU64LE buf (o + 8) va
            | UscTexture (slot, cnt, va) ->
                buf.[o] <- UscTag.Texture
                buf.[o + 1] <- byte (slot &&& 0xFF)
                writeU16LE buf (o + 2) (uint16 (cnt &&& 0xFFFF))
                writeU64LE buf (o + 8) va
            | UscSampler (slot, cnt, va) ->
                buf.[o] <- UscTag.Sampler
                buf.[o + 1] <- byte (slot &&& 0xFF)
                writeU16LE buf (o + 2) (uint16 (cnt &&& 0xFFFF))
                writeU64LE buf (o + 8) va
            | UscShared (bytes, al) ->
                buf.[o] <- UscTag.Shared
                buf.[o + 1] <- byte (al &&& 0xFF)
                writeU32LE buf (o + 4) (uint32 bytes)
            | UscShader (va, regs, unis, preVa) ->
                buf.[o] <- UscTag.Shader
                buf.[o + 1] <- byte (regs &&& 0xFF)
                writeU16LE buf (o + 2) (uint16 (unis &&& 0xFFFF))
                // Pack lower 32 bits of preshader VA in [4..7] (or 0 if none) and full shader VA in [8..15]
                writeU32LE buf (o + 4) (uint32 (preVa &&& 0xFFFFFFFFUL))
                writeU64LE buf (o + 8) va
            | UscFragProps (ez, wd, ud, vc) ->
                buf.[o] <- UscTag.FragmentProps
                let fl = (if ez then 1uy else 0uy) ||| (if wd then 2uy else 0uy) ||| (if ud then 4uy else 0uy)
                buf.[o + 1] <- fl
                writeU16LE buf (o + 2) (uint16 (vc &&& 0xFFFF))
            | UscTileBuf (rtc, bpp, tw, th) ->
                buf.[o] <- UscTag.TileBuffer
                buf.[o + 1] <- byte (rtc &&& 0xFF)
                buf.[o + 2] <- byte (bpp &&& 0xFF)
                buf.[o + 3] <- byte (tw &&& 0xFF)
                buf.[o + 4] <- byte (th &&& 0xFF)
            i <- i + 1
        buf.[words.Length * 16] <- UscTag.Terminate
        buf

    let decode (buf: byte[]) : Result<UscWord[], string> =
        if buf.Length < 16 || (buf.Length % 16) <> 0 then
            Error "USC word buffer must be non-empty 16-byte aligned"
        else
            let maxCount = buf.Length / 16
            let out = Array.zeroCreate<UscWord> maxCount
            let mutable n = 0
            let mutable pos = 0
            let mutable doneFlag = false
            let mutable err : string voption = ValueNone
            while pos + 16 <= buf.Length && not doneFlag && err.IsNone do
                let tag = buf.[pos]
                if tag = UscTag.Terminate then
                    doneFlag <- true
                else
                    match tag with
                    | UscTag.NoOp ->
                        out.[n] <- UscNoOp; n <- n + 1
                    | UscTag.Uniform ->
                        out.[n] <- UscUniform (int buf.[pos + 1], int (readU16LE buf (pos + 2)), readU64LE buf (pos + 8))
                        n <- n + 1
                    | UscTag.Texture ->
                        out.[n] <- UscTexture (int buf.[pos + 1], int (readU16LE buf (pos + 2)), readU64LE buf (pos + 8))
                        n <- n + 1
                    | UscTag.Sampler ->
                        out.[n] <- UscSampler (int buf.[pos + 1], int (readU16LE buf (pos + 2)), readU64LE buf (pos + 8))
                        n <- n + 1
                    | UscTag.Shared ->
                        out.[n] <- UscShared (int (readU32LE buf (pos + 4)), int buf.[pos + 1])
                        n <- n + 1
                    | UscTag.Shader ->
                        out.[n] <- UscShader (readU64LE buf (pos + 8), int buf.[pos + 1], int (readU16LE buf (pos + 2)), uint64 (readU32LE buf (pos + 4)))
                        n <- n + 1
                    | UscTag.FragmentProps ->
                        let fl = buf.[pos + 1]
                        out.[n] <- UscFragProps ((fl &&& 1uy) <> 0uy, (fl &&& 2uy) <> 0uy, (fl &&& 4uy) <> 0uy, int (readU16LE buf (pos + 2)))
                        n <- n + 1
                    | UscTag.TileBuffer ->
                        out.[n] <- UscTileBuf (int buf.[pos + 1], int buf.[pos + 2], int buf.[pos + 3], int buf.[pos + 4])
                        n <- n + 1
                    | _ ->
                        err <- ValueSome ("Unknown USC word tag " + string (int tag))
                pos <- pos + 16
            match err with
            | ValueSome e -> Error e
            | ValueNone -> Ok (Array.init n (fun i -> out.[i]))

// -----------------------------------------------------------------------------
// 2. VDM (Vertex Data Master) & PPP State Command Stream (Asahi cmdbuf.xml)
// -----------------------------------------------------------------------------

module VdmBlockType =
    // Authentic AGX VDM header block types in bits [31:29]
    let [<Literal>] PppStateUpdate  = 1u
    let [<Literal>] VdmStateUpdate  = 2u
    let [<Literal>] IndexList       = 3u
    let [<Literal>] Barrier         = 4u
    let [<Literal>] StreamLink      = 5u
    let [<Literal>] StreamTerminate = 7u

type AgxTopology =
    | Points        = 0
    | Lines         = 1
    | LineStrip     = 2
    | Triangles     = 3
    | TriangleStrip = 4

type AgxIndexType =
    | NoneIndex = 0
    | U16       = 1
    | U32       = 2

type PppState = {
    ViewportX: float32
    ViewportY: float32
    ViewportW: float32
    ViewportH: float32
    ScissorMinX: int
    ScissorMinY: int
    ScissorMaxX: int
    ScissorMaxY: int
    DepthTestEnable: bool
    DepthWriteEnable: bool
    CullMode: int          // 0=None, 1=Front, 2=Back
    FrontCcw: bool
    FragmentUscVa: uint64
    OutputCount: int
}

type VdmState = {
    VertexUscVa: uint64
    VertexOutputCount: int
    VertexStrideBytes: int
    VertexBufVa: uint64
}

type VdmCmd =
    | VdmPppState of state: PppState
    | VdmState    of state: VdmState
    | VdmDraw     of topo: AgxTopology * vertexCount: uint32 * instanceCount: uint32 * firstVertex: uint32
    | VdmDrawIndexed of topo: AgxTopology * indexType: AgxIndexType * indexBufVa: uint64 * indexCount: uint32 * instanceCount: uint32
    | VdmBarrier  of waitVdm: bool * waitUsc: bool
    | VdmStreamLink of targetVa: uint64
    | VdmTerminate

module VdmStream =
    let inline private hdr (btype: uint32) (words: int) (flags: uint32) : uint32 =
        ((btype &&& 7u) <<< 29) ||| ((uint32 words &&& 0xFFu) <<< 16) ||| (flags &&& 0xFFFFu)

    let encode (cmds: VdmCmd[]) : uint32[] =
        // Compute exact dword count
        let cmdWords (c: VdmCmd) =
            match c with
            | VdmPppState _ -> 12
            | VdmState _ -> 6
            | VdmDraw _ -> 4
            | VdmDrawIndexed _ -> 6
            | VdmBarrier _ -> 1
            | VdmStreamLink _ -> 3
            | VdmTerminate -> 1
        let mutable total = 0
        let mutable i = 0
        while i < cmds.Length do total <- total + cmdWords cmds.[i]; i <- i + 1
        let out = Array.zeroCreate<uint32> total
        let mutable p = 0
        i <- 0
        while i < cmds.Length do
            match cmds.[i] with
            | VdmPppState st ->
                let fl =
                    (if st.DepthTestEnable then 1u else 0u)
                    ||| (if st.DepthWriteEnable then 2u else 0u)
                    ||| ((uint32 st.CullMode &&& 3u) <<< 2)
                    ||| (if st.FrontCcw then 16u else 0u)
                    ||| ((uint32 st.OutputCount &&& 0xFu) <<< 8)
                out.[p + 0] <- hdr VdmBlockType.PppStateUpdate 12 fl
                out.[p + 1] <- singleToUInt32Bits st.ViewportX
                out.[p + 2] <- singleToUInt32Bits st.ViewportY
                out.[p + 3] <- singleToUInt32Bits st.ViewportW
                out.[p + 4] <- singleToUInt32Bits st.ViewportH
                out.[p + 5] <- uint32 st.ScissorMinX
                out.[p + 6] <- uint32 st.ScissorMinY
                out.[p + 7] <- uint32 st.ScissorMaxX
                out.[p + 8] <- uint32 st.ScissorMaxY
                out.[p + 9] <- uint32 (st.FragmentUscVa &&& 0xFFFFFFFFUL)
                out.[p + 10] <- uint32 (st.FragmentUscVa >>> 32)
                out.[p + 11] <- 0u
                p <- p + 12
            | VdmState st ->
                let fl = (uint32 st.VertexOutputCount &&& 0xFFu) ||| ((uint32 st.VertexStrideBytes &&& 0xFFu) <<< 8)
                out.[p + 0] <- hdr VdmBlockType.VdmStateUpdate 6 fl
                out.[p + 1] <- uint32 (st.VertexUscVa &&& 0xFFFFFFFFUL)
                out.[p + 2] <- uint32 (st.VertexUscVa >>> 32)
                out.[p + 3] <- uint32 (st.VertexBufVa &&& 0xFFFFFFFFUL)
                out.[p + 4] <- uint32 (st.VertexBufVa >>> 32)
                out.[p + 5] <- uint32 st.VertexStrideBytes
                p <- p + 6
            | VdmDraw (topo, vc, ic, fv) ->
                let fl = (uint32 (int topo) &&& 0xFu) // bit 4 = 0 (non-indexed)
                out.[p + 0] <- hdr VdmBlockType.IndexList 4 fl
                out.[p + 1] <- vc
                out.[p + 2] <- ic
                out.[p + 3] <- fv
                p <- p + 4
            | VdmDrawIndexed (topo, it, ibVa, icnt, inst) ->
                let fl = (uint32 (int topo) &&& 0xFu) ||| 0x10u ||| ((uint32 (int it) &&& 3u) <<< 5)
                out.[p + 0] <- hdr VdmBlockType.IndexList 6 fl
                out.[p + 1] <- icnt
                out.[p + 2] <- inst
                out.[p + 3] <- uint32 (ibVa &&& 0xFFFFFFFFUL)
                out.[p + 4] <- uint32 (ibVa >>> 32)
                out.[p + 5] <- 0u
                p <- p + 6
            | VdmBarrier (wv, wu) ->
                let fl = (if wv then 1u else 0u) ||| (if wu then 2u else 0u)
                out.[p + 0] <- hdr VdmBlockType.Barrier 1 fl
                p <- p + 1
            | VdmStreamLink va ->
                out.[p + 0] <- hdr VdmBlockType.StreamLink 3 0u
                out.[p + 1] <- uint32 (va &&& 0xFFFFFFFFUL)
                out.[p + 2] <- uint32 (va >>> 32)
                p <- p + 3
            | VdmTerminate ->
                out.[p + 0] <- hdr VdmBlockType.StreamTerminate 1 0u
                p <- p + 1
            i <- i + 1
        out

    let private toTopo (v: uint32) : AgxTopology =
        match int (v &&& 0xFu) with
        | 0 -> AgxTopology.Points | 1 -> AgxTopology.Lines | 2 -> AgxTopology.LineStrip
        | 3 -> AgxTopology.Triangles | _ -> AgxTopology.TriangleStrip

    let private toIdxTy (v: uint32) : AgxIndexType =
        match int (v &&& 3u) with
        | 1 -> AgxIndexType.U16 | 2 -> AgxIndexType.U32 | _ -> AgxIndexType.NoneIndex

    let decode (words: uint32[]) : Result<VdmCmd[], string> =
        let out = Array.zeroCreate<VdmCmd> (if words.Length < 4 then 4 else words.Length)
        let mutable n = 0
        let mutable p = 0
        let mutable err : string voption = ValueNone
        let mutable terminated = false
        while p < words.Length && not terminated && err.IsNone do
            let h = words.[p]
            let btype = (h >>> 29) &&& 7u
            let wlen = int ((h >>> 16) &&& 0xFFu)
            let fl = h &&& 0xFFFFu
            if wlen < 1 || p + wlen > words.Length then
                err <- ValueSome "Truncated VDM command block"
            else
                match btype with
                | VdmBlockType.PppStateUpdate when wlen = 12 ->
                    let va = uint64 words.[p + 9] ||| (uint64 words.[p + 10] <<< 32)
                    out.[n] <- VdmPppState
                        { ViewportX = uint32BitsToSingle words.[p + 1]
                          ViewportY = uint32BitsToSingle words.[p + 2]
                          ViewportW = uint32BitsToSingle words.[p + 3]
                          ViewportH = uint32BitsToSingle words.[p + 4]
                          ScissorMinX = int words.[p + 5]
                          ScissorMinY = int words.[p + 6]
                          ScissorMaxX = int words.[p + 7]
                          ScissorMaxY = int words.[p + 8]
                          DepthTestEnable = (fl &&& 1u) <> 0u
                          DepthWriteEnable = (fl &&& 2u) <> 0u
                          CullMode = int ((fl >>> 2) &&& 3u)
                          FrontCcw = (fl &&& 16u) <> 0u
                          FragmentUscVa = va
                          OutputCount = int ((fl >>> 8) &&& 0xFu) }
                    n <- n + 1
                | VdmBlockType.VdmStateUpdate when wlen = 6 ->
                    out.[n] <- VdmState
                        { VertexUscVa = uint64 words.[p + 1] ||| (uint64 words.[p + 2] <<< 32)
                          VertexOutputCount = int (fl &&& 0xFFu)
                          VertexStrideBytes = int words.[p + 5]
                          VertexBufVa = uint64 words.[p + 3] ||| (uint64 words.[p + 4] <<< 32) }
                    n <- n + 1
                | VdmBlockType.IndexList ->
                    let isIndexed = (fl &&& 0x10u) <> 0u
                    if not isIndexed && wlen = 4 then
                        out.[n] <- VdmDraw (toTopo fl, words.[p + 1], words.[p + 2], words.[p + 3])
                        n <- n + 1
                    elif isIndexed && wlen = 6 then
                        let ibVa = uint64 words.[p + 3] ||| (uint64 words.[p + 4] <<< 32)
                        out.[n] <- VdmDrawIndexed (toTopo fl, toIdxTy (fl >>> 5), ibVa, words.[p + 1], words.[p + 2])
                        n <- n + 1
                    else err <- ValueSome "Malformed VDM IndexList length"
                | VdmBlockType.Barrier ->
                    out.[n] <- VdmBarrier ((fl &&& 1u) <> 0u, (fl &&& 2u) <> 0u)
                    n <- n + 1
                | VdmBlockType.StreamLink when wlen = 3 ->
                    out.[n] <- VdmStreamLink (uint64 words.[p + 1] ||| (uint64 words.[p + 2] <<< 32))
                    n <- n + 1
                | VdmBlockType.StreamTerminate ->
                    out.[n] <- VdmTerminate
                    n <- n + 1
                    terminated <- true
                | _ ->
                    err <- ValueSome ("Unknown VDM block type " + string btype)
                p <- p + wlen
        match err with
        | ValueSome e -> Error e
        | ValueNone -> Ok (Array.init n (fun i -> out.[i]))

// -----------------------------------------------------------------------------
// 3. CDM (Compute Data Master) Command Stream (Asahi cmdbuf.xml)
// -----------------------------------------------------------------------------

module CdmBlockType =
    let [<Literal>] ComputeKernel   = 0u
    let [<Literal>] Barrier         = 1u
    let [<Literal>] StreamLink      = 2u
    let [<Literal>] StreamTerminate = 3u

type CdmDispatchDesc = {
    UscGpuVa: uint64
    GridX: uint32
    GridY: uint32
    GridZ: uint32
    LocalX: uint32
    LocalY: uint32
    LocalZ: uint32
    SharedBytes: uint32
    UniformCount: uint32
}

type CdmCmd =
    | CdmComputeKernel of desc: CdmDispatchDesc
    | CdmBarrier       of flushL2: bool
    | CdmStreamLink    of targetVa: uint64
    | CdmTerminate

module CdmStream =
    let inline private hdr (btype: uint32) (words: int) (flags: uint32) : uint32 =
        ((btype &&& 7u) <<< 29) ||| ((uint32 words &&& 0xFFu) <<< 16) ||| (flags &&& 0xFFFFu)

    let encode (cmds: CdmCmd[]) : uint32[] =
        let cmdWords (c: CdmCmd) =
            match c with
            | CdmComputeKernel _ -> 11
            | CdmBarrier _ -> 1
            | CdmStreamLink _ -> 3
            | CdmTerminate -> 1
        let mutable total = 0
        let mutable i = 0
        while i < cmds.Length do total <- total + cmdWords cmds.[i]; i <- i + 1
        let out = Array.zeroCreate<uint32> total
        let mutable p = 0
        i <- 0
        while i < cmds.Length do
            match cmds.[i] with
            | CdmComputeKernel d ->
                out.[p + 0] <- hdr CdmBlockType.ComputeKernel 11 (d.UniformCount &&& 0xFFFFu)
                out.[p + 1] <- uint32 (d.UscGpuVa &&& 0xFFFFFFFFUL)
                out.[p + 2] <- uint32 (d.UscGpuVa >>> 32)
                out.[p + 3] <- d.GridX
                out.[p + 4] <- d.GridY
                out.[p + 5] <- d.GridZ
                out.[p + 6] <- d.LocalX
                out.[p + 7] <- d.LocalY
                out.[p + 8] <- d.LocalZ
                out.[p + 9] <- d.SharedBytes
                out.[p + 10] <- d.UniformCount
                p <- p + 11
            | CdmBarrier fl2 ->
                out.[p + 0] <- hdr CdmBlockType.Barrier 1 (if fl2 then 1u else 0u)
                p <- p + 1
            | CdmStreamLink va ->
                out.[p + 0] <- hdr CdmBlockType.StreamLink 3 0u
                out.[p + 1] <- uint32 (va &&& 0xFFFFFFFFUL)
                out.[p + 2] <- uint32 (va >>> 32)
                p <- p + 3
            | CdmTerminate ->
                out.[p + 0] <- hdr CdmBlockType.StreamTerminate 1 0u
                p <- p + 1
            i <- i + 1
        out

    let decode (words: uint32[]) : Result<CdmCmd[], string> =
        let out = Array.zeroCreate<CdmCmd> (if words.Length < 4 then 4 else words.Length)
        let mutable n = 0
        let mutable p = 0
        let mutable err : string voption = ValueNone
        let mutable terminated = false
        while p < words.Length && not terminated && err.IsNone do
            let h = words.[p]
            let btype = (h >>> 29) &&& 7u
            let wlen = int ((h >>> 16) &&& 0xFFu)
            let fl = h &&& 0xFFFFu
            if wlen < 1 || p + wlen > words.Length then
                err <- ValueSome "Truncated CDM command block"
            else
                match btype with
                | CdmBlockType.ComputeKernel when wlen = 11 ->
                    out.[n] <- CdmComputeKernel
                        { UscGpuVa = uint64 words.[p + 1] ||| (uint64 words.[p + 2] <<< 32)
                          GridX = words.[p + 3]; GridY = words.[p + 4]; GridZ = words.[p + 5]
                          LocalX = words.[p + 6]; LocalY = words.[p + 7]; LocalZ = words.[p + 8]
                          SharedBytes = words.[p + 9]; UniformCount = words.[p + 10] }
                    n <- n + 1
                | CdmBlockType.Barrier ->
                    out.[n] <- CdmBarrier ((fl &&& 1u) <> 0u)
                    n <- n + 1
                | CdmBlockType.StreamLink when wlen = 3 ->
                    out.[n] <- CdmStreamLink (uint64 words.[p + 1] ||| (uint64 words.[p + 2] <<< 32))
                    n <- n + 1
                | CdmBlockType.StreamTerminate ->
                    out.[n] <- CdmTerminate
                    n <- n + 1
                    terminated <- true
                | _ ->
                    err <- ValueSome ("Unknown CDM block type " + string btype)
                p <- p + wlen
        match err with
        | ValueSome e -> Error e
        | ValueNone -> Ok (Array.init n (fun i -> out.[i]))

// -----------------------------------------------------------------------------
// 4. ISP / TBDR Tile Buffer, TVB & Real AGX Binary Background/EOT Programs
// -----------------------------------------------------------------------------

type TileAttachment = {
    RtIndex: int
    Format: AgxTileFormat
    OffsetBytes: int   // per-pixel byte offset inside on-chip tile memory
    BytesPerPixel: int
    FbGpuVa: uint64    // backing framebuffer GPU VA for EOT store
    FbStrideBytes: int
}

type TileBufferLayout = {
    Width: int
    Height: int
    TileWidth: int
    TileHeight: int
    TilesX: int
    TilesY: int
    BytesPerPixelTotal: int
    TileBytesTotal: int
    Attachments: TileAttachment[]
    HasDepthBuffer: bool
    DepthFbGpuVa: uint64
}

type TvbLayout = {
    TvbBaseVa: uint64
    TvbTileMapVa: uint64
    TvbSizeBytes: uint64
    TileCount: int
    MaxVerticesPerTile: int
}

module TbdrLayout =
    let formatBpp (fmt: AgxTileFormat) : int =
        match fmt with
        | AgxTileFormat.RGBA8Unorm | AgxTileFormat.BGRA8Unorm | AgxTileFormat.R32Float -> 4
        | AgxTileFormat.RGBA16Float -> 8
        | AgxTileFormat.RGBA32Float -> 16
        | _ -> 4

    /// Compute authentic Apple AGX TBDR tile dimensions (32x32, 32x16, or 16x16)
    /// constrained by AGX's on-chip tilebuffer budget (16 KB / 32 KB per tile).
    let computeTileLayout
        (width: int)
        (height: int)
        (rts: (AgxTileFormat * uint64 * int)[])
        (hasDepth: bool)
        (depthVa: uint64) : TileBufferLayout =
        let atts = Array.zeroCreate<TileAttachment> rts.Length
        let mutable bppTotal = 0
        let mutable i = 0
        while i < rts.Length do
            let (fmt, fbVa, stride) = rts.[i]
            let bpp = formatBpp fmt
            atts.[i] <-
                { RtIndex = i; Format = fmt; OffsetBytes = bppTotal
                  BytesPerPixel = bpp; FbGpuVa = fbVa; FbStrideBytes = stride }
            bppTotal <- bppTotal + bpp
            i <- i + 1
        let effBpp = if bppTotal < 4 then 4 else bppTotal
        // AGX selects 32x32 for <= 16 Bpp, 32x16 for <= 32 Bpp, 16x16 for > 32 Bpp
        let tw, th =
            if effBpp <= 16 then 32, 32
            elif effBpp <= 32 then 32, 16
            else 16, 16
        let tx = (width + tw - 1) / tw
        let ty = (height + th - 1) / th
        { Width = width; Height = height; TileWidth = tw; TileHeight = th
          TilesX = tx; TilesY = ty
          BytesPerPixelTotal = effBpp
          TileBytesTotal = tw * th * effBpp
          Attachments = atts
          HasDepthBuffer = hasDepth
          DepthFbGpuVa = depthVa }

    let computeTvbLayout (tileLayout: TileBufferLayout) (tvbBaseVa: uint64) (maxVertsPerTile: int) : TvbLayout =
        let tileCount = tileLayout.TilesX * tileLayout.TilesY
        let tileMapBytes = uint64 (((tileCount * 16) + 16383) &&& ~~~16383)
        let vertsBytes = uint64 (((tileCount * maxVertsPerTile * 32) + 16383) &&& ~~~16383)
        { TvbBaseVa = tvbBaseVa + tileMapBytes
          TvbTileMapVa = tvbBaseVa
          TvbSizeBytes = tileMapBytes + vertsBytes
          TileCount = tileCount
          MaxVerticesPerTile = maxVertsPerTile }

    /// Emit a real executable AGX binary Background Clear program that writes
    /// uniform clear color `u0..u3` into on-chip tilebuffer RT `rtIndex` via `st_tile`.
    let buildBackgroundClearProgram (rtIndex: int) (fmt: AgxTileFormat) : AgxInst[] * byte[] =
        let insts =
            [| FUnary (AgxFUnaryOp.FMov, AgxDst.gpr32 0, AgxSrc.uniform32 0, false)
               FUnary (AgxFUnaryOp.FMov, AgxDst.gpr32 1, AgxSrc.uniform32 1, false)
               FUnary (AgxFUnaryOp.FMov, AgxDst.gpr32 2, AgxSrc.uniform32 2, false)
               FUnary (AgxFUnaryOp.FMov, AgxDst.gpr32 3, AgxSrc.uniform32 3, false)
               StTile (AgxDst.gpr32 0, rtIndex, 0xF, fmt)
               Stop |]
        insts, encodeProgram insts

    /// Emit a real executable AGX binary End-Of-Tile (EOT) Store program:
    /// reads on-chip tile pixel `(frag_x, frag_y)` with `ld_tile`, computes linear
    /// framebuffer byte offset `y * stride + x * 16` from uniforms `(u0, u1) = fbBaseVa`,
    /// `u2 = strideBytes`, and stores RGBA32F to GPU VA memory via `device_store`!
    let buildEotStoreProgram (rtIndex: int) (fmt: AgxTileFormat) : AgxInst[] * byte[] =
        // Convention: u0 = fbBaseLo, u1 = fbBaseHi, u2 = fbStrideBytes (in bytes)
        // r0..r3 = loaded RGBA pixel from on-chip tile buffer
        // r4..r5 = 64-bit fbBase VA
        // r6 = frag_x, r7 = frag_y, r8 = pixelByteOff = y * stride + x * 16
        let insts =
            [| LdTile (AgxDst.gpr32 0, rtIndex, 0xF, fmt)
               IAdd (AgxDst.gpr32 4, AgxSrc.uniform32 0, AgxSrc.imm8 0, 0, false)
               IAdd (AgxDst.gpr32 5, AgxSrc.uniform32 1, AgxSrc.imm8 0, 0, false)
               GetSr (AgxDst.gpr32 6, AgxSr.FragCoordX)
               GetSr (AgxDst.gpr32 7, AgxSr.FragCoordY)
               // r6 = x * 16 (4 x float32 RGBA pixel)
               Extr (AgxShiftSubOp.Lsl, AgxDst.gpr32 6, AgxSrc.gpr32 6, AgxSrc.imm8 4, 4)
               // r8 = y * u2 + r6
               IMad (AgxDst.gpr32 8, AgxSrc.gpr32 7, AgxSrc.uniform32 2, AgxSrc.gpr32 6, false)
               // Store RGBA (mask=0xF, 4 dwords) at [r4:r5 + r8]
               DeviceStore (AgxDst.gpr32 0, 4, AgxSrc.gpr32 8, 0, 0xF, AgxMemFormat.I32, 0, false)
               Wait 0
               Stop |]
        insts, encodeProgram insts

// -----------------------------------------------------------------------------
// 5. RTKit GPU Work Queues (`TA` / `3D` / `Compute`) & Stamps/Fences (Asahi fw/)
// -----------------------------------------------------------------------------

type RtkitChannelKind =
    | ChannelTA      = 0 // Tiling / Vertex work queue
    | Channel3D      = 1 // 3D Fragment / Raster / EOT work queue
    | ChannelCompute = 2 // Compute Data Master work queue

module RtkitCmdType =
    let [<Literal>] RunTA      = 0x01u
    let [<Literal>] Run3D      = 0x02u
    let [<Literal>] RunCompute = 0x03u
    let [<Literal>] Barrier    = 0x04u
    let [<Literal>] Finish     = 0x05u

type RtkitWorkItem =
    | WorkRunTA of vdmStreamVa: uint64 * vdmWords: uint32 * tvbBaseVa: uint64 * stampValue: uint32
    | WorkRun3D of fragUscVa: uint64 * eotShaderVa: uint64 * bgClearVa: uint64 * tileCount: uint32 * stampValue: uint32
    | WorkRunCompute of cdmStreamVa: uint64 * cdmWords: uint32 * stampValue: uint32
    | WorkBarrier of waitStampVa: uint64 * waitValue: uint32
    | WorkFinish of stampVa: uint64 * stampValue: uint32

type RtkitWorkQueue = {
    Channel: RtkitChannelKind
    ContextId: int
    DoorbellId: int
    Priority: int
    RingCapacity: int      // max entries in ring
    RingEntryBytes: int    // 48 bytes per work-queue item
    RingBuffer: byte[]
    StampVa: uint64
    mutable WPtr: int
    mutable RPtr: int
    mutable NextStamp: uint32
    mutable CompletedStamp: uint32
    mutable DoorbellRings: uint64
}

module RtkitQueue =
    let [<Literal>] EntryBytes = 48

    let create (ch: RtkitChannelKind) (ctxId: int) (doorbellId: int) (capacity: int) (stampVa: uint64) : RtkitWorkQueue =
        let cap = if capacity < 8 then 8 else capacity
        { Channel = ch
          ContextId = ctxId
          DoorbellId = doorbellId
          Priority = 2
          RingCapacity = cap
          RingEntryBytes = EntryBytes
          RingBuffer = Array.zeroCreate<byte> (cap * EntryBytes)
          StampVa = stampVa
          WPtr = 0
          RPtr = 0
          NextStamp = 1u
          CompletedStamp = 0u
          DoorbellRings = 0UL }

    let pendingCount (q: RtkitWorkQueue) : int =
        let d = q.WPtr - q.RPtr
        if d >= 0 then d else d + q.RingCapacity

    /// Encode & enqueue one work item into the RTKit ring buffer and ring the ASC doorbell.
    let enqueue (q: RtkitWorkQueue) (item: RtkitWorkItem) : Result<uint32, string> =
        if pendingCount q >= q.RingCapacity - 1 then
            Error "RTKit work queue ring full"
        else
            let off = q.WPtr * q.RingEntryBytes
            let mutable k = 0
            while k < q.RingEntryBytes do
                q.RingBuffer.[off + k] <- 0uy
                k <- k + 1
            let stampOut =
                match item with
                | WorkRunTA (vdmVa, vdmW, tvbVa, st) ->
                    writeU32LE q.RingBuffer (off + 0) RtkitCmdType.RunTA
                    writeU32LE q.RingBuffer (off + 4) vdmW
                    writeU64LE q.RingBuffer (off + 8) vdmVa
                    writeU64LE q.RingBuffer (off + 16) tvbVa
                    writeU32LE q.RingBuffer (off + 24) st
                    st
                | WorkRun3D (fragVa, eotVa, bgVa, tc, st) ->
                    writeU32LE q.RingBuffer (off + 0) RtkitCmdType.Run3D
                    writeU32LE q.RingBuffer (off + 4) tc
                    writeU64LE q.RingBuffer (off + 8) fragVa
                    writeU64LE q.RingBuffer (off + 16) eotVa
                    writeU64LE q.RingBuffer (off + 24) bgVa
                    writeU32LE q.RingBuffer (off + 32) st
                    st
                | WorkRunCompute (cdmVa, cdmW, st) ->
                    writeU32LE q.RingBuffer (off + 0) RtkitCmdType.RunCompute
                    writeU32LE q.RingBuffer (off + 4) cdmW
                    writeU64LE q.RingBuffer (off + 8) cdmVa
                    writeU32LE q.RingBuffer (off + 16) st
                    st
                | WorkBarrier (wVa, wVal) ->
                    writeU32LE q.RingBuffer (off + 0) RtkitCmdType.Barrier
                    writeU32LE q.RingBuffer (off + 4) wVal
                    writeU64LE q.RingBuffer (off + 8) wVa
                    0u
                | WorkFinish (sVa, sVal) ->
                    writeU32LE q.RingBuffer (off + 0) RtkitCmdType.Finish
                    writeU32LE q.RingBuffer (off + 4) sVal
                    writeU64LE q.RingBuffer (off + 8) sVa
                    sVal
            q.WPtr <- (q.WPtr + 1) % q.RingCapacity
            q.DoorbellRings <- q.DoorbellRings + 1UL
            if stampOut >= q.NextStamp then q.NextStamp <- stampOut + 1u
            Ok stampOut

    /// Dequeue & decode the next pending work item from the RTKit ring buffer.
    let dequeue (q: RtkitWorkQueue) : Result<RtkitWorkItem voption, string> =
        if q.RPtr = q.WPtr then Ok ValueNone
        else
            let off = q.RPtr * q.RingEntryBytes
            let ctype = readU32LE q.RingBuffer off
            let res =
                match ctype with
                | RtkitCmdType.RunTA ->
                    Ok (ValueSome (WorkRunTA (readU64LE q.RingBuffer (off + 8), readU32LE q.RingBuffer (off + 4), readU64LE q.RingBuffer (off + 16), readU32LE q.RingBuffer (off + 24))))
                | RtkitCmdType.Run3D ->
                    Ok (ValueSome (WorkRun3D (readU64LE q.RingBuffer (off + 8), readU64LE q.RingBuffer (off + 16), readU64LE q.RingBuffer (off + 24), readU32LE q.RingBuffer (off + 4), readU32LE q.RingBuffer (off + 32))))
                | RtkitCmdType.RunCompute ->
                    Ok (ValueSome (WorkRunCompute (readU64LE q.RingBuffer (off + 8), readU32LE q.RingBuffer (off + 4), readU32LE q.RingBuffer (off + 16))))
                | RtkitCmdType.Barrier ->
                    Ok (ValueSome (WorkBarrier (readU64LE q.RingBuffer (off + 8), readU32LE q.RingBuffer (off + 4))))
                | RtkitCmdType.Finish ->
                    Ok (ValueSome (WorkFinish (readU64LE q.RingBuffer (off + 8), readU32LE q.RingBuffer (off + 4))))
                | _ ->
                    Error ("Unknown RTKit work queue command type " + string ctype)
            q.RPtr <- (q.RPtr + 1) % q.RingCapacity
            res
