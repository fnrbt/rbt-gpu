module Rbt.Gpu.VirglGpu1

open System
open System.Collections.Generic
#if !RBT
open System.Runtime.InteropServices
#endif
open Gpu.RbtCompat
open Gpu.Virgl
open Rbt.Gpu.Virgl

// Gpu/1 method 3 is synchronous. Each call creates a fresh VirGL context,
// uploads its resources and submits one stream. It then returns the pixels of
// one color attachment, a ticket for an image the driver retains, or nothing.
// rbt_pal_gpu_res_t consists of nine consecutive 32-bit words.
//
// A resource normally lives for one call. With UploadBytes = 0 and a negative
// UploadOffset it is instead persistent: -UploadOffset is a key, unique within
// the worker process, naming a 2D texture with attachment usage or a cube map. The
// first call to use a key creates zeroed storage. Later calls with the same key and an
// otherwise identical descriptor bind the same storage, until the key is released.
//
// A cube map can only be sampled. ByteSize covers its six faces, packed in the order
// +X, -X, +Y, -Y, +Z, -Z. One that lasts a single call must upload all of them.
//
// A geometry lease is a persistent vertex buffer, whose UploadOffset is likewise a
// negative key. Its first use must upload the whole buffer, so UploadBytes = ByteSize,
// and later uses upload nothing. The contents never change under one key, and a
// submission's new keys ascend in descriptor order. Status -17 means that the driver
// lacks a lease that was bound without its contents.
//
// Uploads are packed in descriptor order. A lease has no UploadOffset to say where its
// bytes are, so they follow those of all earlier descriptors.

/// Fills a nonempty `readback` with the pixels of resource `readbackIndex`, which
/// must not be persistent, though the same call can copy into it from one that is.
type Gpu1Submit = delegate of descriptors: uint32[] * commands: uint32[] * uploads: byte[][] * readbackIndex: int * readback: byte[] -> unit

/// Image-mode submission. With `imageIndex` = -1 it only executes the commands
/// and returns 0. Otherwise it retains that resource, which must be neither
/// uploaded nor persistent, and returns a positive ticket. Negative is failure.
type Gpu1SubmitImage = delegate of descriptors: uint32[] * commands: uint32[] * uploads: byte[][] * imageIndex: int -> int

/// Releases the persistent texture or geometry lease `key`. Returns 0, or a negative status.
type Gpu1ReleaseTexture = delegate of key: uint32 -> int

module private Pal =
#if RBT
    let release (_cap: uint64) (_key: uint32) = -1
    let caps (_cap: uint64) : uint32[] = invalidOp "Gpu/1 PAL ioctl is host/NativeAOT-only; use DirectGpuContext in-process on RBT-OS"
    let submit (_cap: uint64) =
        fun (_descriptors: uint32[]) (_commands: uint32[]) (_uploads: byte[][]) (_index: int) (_readback: byte[]) -> -1
#else
    // Link rbt_pal with NativeAOT DirectPInvoke on RBT-OS.
    [<DllImport("rbt_pal")>]
    extern int64 rbt_pal_shm_create(unativeint pages, uint32 rights)
    [<DllImport("rbt_pal")>]
    extern int rbt_pal_shm_map(int64 handle, uint64 hint, unativeint offset, unativeint pages, uint32 prot, nativeint& address)
    [<DllImport("rbt_pal")>]
    extern int rbt_pal_shm_unmap(nativeint address)
    [<DllImport("rbt_pal")>]
    extern int rbt_pal_shm_close(int64 handle)
    [<DllImport("rbt_pal")>]
    extern int rbt_pal_gpu_submit3d(uint64 cap, uint32[] resources, unativeint count, uint32[] words, unativeint wordCount,
                                  int64 shm, uint64 uploadOffset, uint32 uploadLength, int readbackIndex, uint64 readbackOffset, uint32 readbackLength)
    [<DllImport("rbt_pal")>]
    extern int rbt_pal_gpu_release_texture(uint64 cap, uint32 key)
    [<DllImport("rbt_pal")>]
    extern int rbt_pal_gpu_caps(uint64 cap, [<Out>] uint32[] caps)

    let release cap key = rbt_pal_gpu_release_texture(cap, key)

    /// rbt_pal_gpu_caps_t: ready, max_resources, max_submit_bytes, width and height.
    let caps cap =
        if cap = 0UL then invalidArg "cap" "Gpu/1 capability required"
        let words = Array.zeroCreate<uint32> 5
        let status = rbt_pal_gpu_caps(cap, words)
        if status <> 0 then invalidOp ("Gpu/1 capability query failed (" + string status + ")")
        words

    /// Returns the native status, which the caller must check. With index >= 0,
    /// a nonempty readback yields 0 and pixels, an empty one an image ticket.
    let submit cap =
        if cap = 0UL then invalidArg "cap" "Gpu/1 capability required"
        fun (descriptors: uint32[]) (commands: uint32[]) (uploads: byte[][]) (index: int) (readback: byte[]) ->
            let uploadLength = uploads |> Array.sumBy (fun data -> data.Length)
            // The PAL stages all uploads before writing back, so the same pages
            // can carry both directions, even when preserving a loaded target.
            // Gpu/1 requires a sidecar even when neither direction has bytes, but
            // then it is never mapped here, and `address` stays unused.
            let mapped = uploadLength > 0 || readback.Length > 0
            let pages = unativeint ((max 1 (max uploadLength readback.Length) + 4095) / 4096)
            let handle = rbt_pal_shm_create(pages, 3u)
            if handle <= 0L then invalidOp "Gpu/1 shared memory allocation failed"
            try
                let mutable address = 0n
                if mapped && rbt_pal_shm_map(handle, 0UL, 0un, pages, 2u, &address) <> 0 then
                    invalidOp "Gpu/1 shared memory mapping failed"
                try
                    // Not the descriptors' offsets, which are keys for geometry leases.
                    let mutable offset = 0
                    for data in uploads do
                        if data.Length > 0 then
                            Marshal.Copy(data, 0, address + nativeint offset, data.Length)
                            offset <- offset + data.Length
                    let status =
                        rbt_pal_gpu_submit3d(cap, descriptors, unativeint uploads.Length, commands, unativeint commands.Length,
                                             handle, 0UL, uint32 uploadLength, index, 0UL, uint32 readback.Length)
                    if status = 0 && readback.Length > 0 then Marshal.Copy(address, readback, 0, readback.Length)
                    status
                finally if mapped then rbt_pal_shm_unmap(address) |> ignore
            finally rbt_pal_shm_close(handle) |> ignore
#endif

// Native limits. The driver backs each uploaded or downloaded resource with
// whole pages, so budgets count sizes rounded up to 4 KiB.
let private maxTextureExtent = 4096u
let private maxTextureBytes = 64u * 1024u * 1024u
let private maxBufferBytes = 4 * 1024 * 1024
let private maxUploadBytes = 64L * 1024L * 1024L
let private maxDescriptors = 16
// With geometry leases, a submission can have more descriptors if the driver allows.
// The additional ones must be persistent textures: at most 16 can be anything else,
// which includes every buffer, leased or not, and every scratch texture.
let private maxScopedDescriptors = 512
let private maxTransientDescriptors = 128
let private maxStreamWords = 65504
let private pageAlign (size: int) = (int64 size + 4095L) &&& ~~~4095L

/// The descriptors per submission that the driver behind a scoped capability accepts,
/// up to the most this transport uses. Throws if it lacks what every submission may need.
let private negotiateDescriptors cap =
    let caps = Pal.caps cap
    if caps.[0] = 0u then invalidOp "Gpu/1 device is not ready"
    if caps.[1] < uint32 maxDescriptors || caps.[2] < uint32 (4 * maxStreamWords) then
        invalidOp "Gpu/1 device limits are too low"
    int (min caps.[1] (uint32 maxScopedDescriptors))

/// Depth attachments are GPU-only: never uploaded, downloaded or exported.
let private isDepth format = format = Pipe.FmtZ32Float || format = Pipe.FmtS8UintZ24Unorm

/// Half-float color is a GPU-only render target for image mode, which can also be
/// sampled. Like depth, it is never uploaded, downloaded or exported.
let private isHalfFloat format = format = Pipe.FmtR16G16B16A16Float

/// Cube maps are only uploaded and sampled: never rendered, downloaded or exported.
let private isCube (d: VirglResourceDesc) = d.Target = Pipe.TextureCube

/// Gather `height` rows, `stride` bytes apart from `offset` on, without padding.
let private pack (data: byte[]) offset stride row height =
    let pixels = Array.zeroCreate<byte> (row * height)
    for i = 0 to height - 1 do
        Array.blit data (offset + i * stride) pixels (i * row) row
    pixels

/// Names the staging or output texture of a transport's own copy submissions, which
/// no resource can have. Staging textures that share a submission with a draw count
/// down from here, skipping the IDs of the resources in it.
let private scratchId = 0x7FFFFFFFu

/// Encodes a copy from a 2D texture to one layer of another texture, both at level 0,
/// in `copyWordCount` words.
let private copyWords dst dstX dstY dstLayer src srcX srcY width height =
    let cb = VirglCommandBuffer()
    cb.ResourceCopyRegion(dst, 0u, dstX, dstY, dstLayer, src, 0u, srcX, srcY, 0u, width, height, 1u)
    cb.ToArray()
let private copyWordCount = 14

let private isMipmapped (d: VirglResourceDesc) =
    d.Target = Pipe.Texture2D &&
    (d.Format = Pipe.FmtB8G8R8A8Unorm || d.Format = Pipe.FmtR8G8B8A8Unorm) &&
    d.Width >= 2u && d.Height >= 2u &&
    (d.Width &&& (d.Width - 1u)) = 0u && (d.Height &&& (d.Height - 1u)) = 0u

let private genMipWords (id: uint32) (d: VirglResourceDesc) : uint32[] =
    if not (isMipmapped d) then Array.empty
    else
        let cb = VirglCommandBuffer()
        let mutable sw = d.Width
        let mutable sh = d.Height
        let mutable lvl = 1u
        while sw > 1u || sh > 1u do
            let dw = if sw > 1u then sw >>> 1 else 1u
            let dh = if sh > 1u then sh >>> 1 else 1u
            cb.Blit(0xFu, 1u, false, 0u, 0u, 0u, 0u,
                    id, lvl, d.Format, 0u, 0u, 0u, dw, dh, 1u,
                    id, lvl - 1u, d.Format, 0u, 0u, 0u, sw, sh, 1u)
            sw <- dw
            sh <- dh
            lvl <- lvl + 1u
        cb.ToArray()

/// A cached texture that can be evicted. Release goes through the transport that
/// owns it and returns 0 on success. Only valid while holding that owner's gate.
type private Victim = { Bytes: int64; Release: unit -> int }

/// Keys and budget for persistent textures, shared by every transport in the
/// worker process, as the driver accounts for them per worker.
///
/// Lock order: a transport's own gate, then `gate`, which is only ever held for
/// bookkeeping. Gates of other transports are only tried, never waited for.
module private Persistent =
    let maxSlots = 4096
    let maxBytes = 2048L * 1024L * 1024L
    let gate = obj ()
    let mutable slots = 0
    let mutable bytes = 0L
    // 64 bits wide, so that it cannot wrap back into the range of valid keys.
    let mutable lastKey = 0L
    // By gate, the transports with textures that others may evict. The function
    // lists those textures as of now, and requires holding the gate.
    let private owners = Dictionary<obj, unit -> Victim[]>(HashIdentity.Reference)

    let offer (ownerGate: obj) victims = lock gate (fun () -> owners.[ownerGate] <- victims)
    let withdraw (ownerGate: obj) = lock gate (fun () -> owners.Remove ownerGate |> ignore)

    /// Run `action` on the victims of all other transports that are idle, keeping
    /// them idle meanwhile. Skips any that are active, on this thread or another.
    let withForeignVictims (excludeOwner: obj) (action: Victim[] -> 'T) =
#if RBT
        let candidates =
            let arr = ResizeArray<unit -> Victim[]>()
            for kv in owners do
                if not (obj.ReferenceEquals(kv.Key, excludeOwner)) then
                    arr.Add kv.Value
            arr.ToArray()
        let collected = ResizeArray<Victim>()
        for fn in candidates do
            for v in fn () do collected.Add v
        action (collected.ToArray())
#else
        ignore excludeOwner
        let candidates = lock gate (fun () -> Array.ofSeq owners)
        let entered = List<KeyValuePair<obj, unit -> Victim[]>>(candidates.Length)
        try
            for owner in candidates do
                // The caller's own gate is entered too. Monitors are reentrant, so
                // trying alone would not exclude it.
                if not (Threading.Monitor.IsEntered(owner.Key)) && Threading.Monitor.TryEnter(owner.Key) then
                    entered.Add owner
            // An owner may have withdrawn since the snapshot; then it lists nothing.
            action (entered |> Seq.collect (fun owner -> owner.Value ()) |> Array.ofSeq)
        finally
            for owner in entered do Threading.Monitor.Exit(owner.Key)
#endif

    let nextKey () =
#if RBT
        lastKey <- lastKey + 1L
        let key = lastKey
#else
        let key = Threading.Interlocked.Increment(&lastKey)
#endif
        if key > int64 Int32.MaxValue then invalidOp "Gpu/1 persistent texture keys exhausted"
        int key

    let free size =
        lock gate (fun () ->
            slots <- slots - 1
            bytes <- bytes - size)

    let private sumInt64 (sizes: int64[]) =
        let mutable total = 0L
        for i = 0 to sizes.Length - 1 do total <- total + sizes.[i]
        total

    /// Whether `sizes` would fit once the given slots and bytes were freed.
    let fits (sizes: int64[]) freedSlots freedBytes =
        let total = sumInt64 sizes
        lock gate (fun () ->
            slots - freedSlots + sizes.Length <= maxSlots && bytes - freedBytes + total <= maxBytes)

    /// Reserve budget and a key for every size, or for none of them if they don't fit.
    let tryAllocate (sizes: int64[]) =
        let total = sumInt64 sizes
        let reserved =
            lock gate (fun () ->
                let fits = slots + sizes.Length <= maxSlots && bytes + total <= maxBytes
                if fits then
                    slots <- slots + sizes.Length
                    bytes <- bytes + total
                fits)
        if not reserved then Option.None
        else
            try Some (sizes |> Array.map (fun _ -> nextKey ()))
            with _ ->
                Array.iter free sizes
                reraise ()

/// Budget for geometry leases, separate from that for textures. Every lease counts
/// until its release succeeds. Only the keys are shared with `Persistent`.
module private LeaseBudget =
    let maxOwnSlots = 2048
    let maxOwnBytes = 256L * 1024L * 1024L
    let private maxSlots = 2048
    let private maxBytes = 384L * 1024L * 1024L
    // Process-wide totals. Like Persistent.gate, only ever held for bookkeeping.
    let private gate = obj ()
    let mutable private slots = 0
    let mutable private bytes = 0L

    /// Whether `size` would fit once the given slots and bytes were freed.
    let fits size freedSlots freedBytes =
        lock gate (fun () -> slots - freedSlots < maxSlots && bytes - freedBytes + size <= maxBytes)

    let tryReserve size =
        lock gate (fun () ->
            let fits = slots < maxSlots && bytes + size <= maxBytes
            if fits then
                slots <- slots + 1
                bytes <- bytes + size
            fits)

    let free size =
        lock gate (fun () ->
            slots <- slots - 1
            bytes <- bytes - size)

/// Whether the driver holds storage for a persistent key. A failed first use
/// leaves that unknown.
[<RequireQualifiedAccess>]
type private StorageState = Absent | Unknown | Present

[<RequireQualifiedAccess>]
type private ImageState = NotRendered | Ready | Exported

type private Resource = {
    Desc: VirglResourceDesc
    Format: uint32
    Size: int
    // CPU contents; empty if there are none. When present they are current.
    mutable Data: byte[]
    // Optional zero-copy slice within Data (for transient buffer uploads).
    mutable DataOff: int
    mutable DataLen: int
    // The rest is for image mode only. Key is zero without persistent storage.
    // With a key and no Data, the contents are only on the GPU. With both, the
    // storage is a cache of Data that can be released at any time.
    mutable Key: int
    mutable Storage: StorageState
    mutable Image: ImageState
    /// Left, top, right and bottom of the texels in which a cache may differ
    /// from Data; all zero if there are none. Meaningless without both.
    mutable Dirty: struct (uint32 * uint32 * uint32 * uint32)
    /// For a cube map, the same for each face, used instead of Dirty. Otherwise empty.
    Faces: (struct (uint32 * uint32 * uint32 * uint32))[]
    /// A failed write left GPU-only contents undefined.
    mutable Undefined: bool
    /// The transport's clock at the last submission using this.
    mutable LastUse: int64
    /// Destruction was attempted, so other transports must not evict this: the
    /// owner's capability may be gone, even if the release failed.
    mutable Withdrawn: bool
}

/// One resource of one submission.
type private Bound = {
    Id: uint32
    Resource: Resource
    Persistent: bool
    Upload: byte[]
    UploadOff: int
    UploadLen: int
}

let private createResource desc format size =
    { Desc = desc; Format = format; Size = size; Data = Array.empty; DataOff = 0; DataLen = 0
      Key = 0; Storage = StorageState.Absent; Image = ImageState.NotRendered
      Dirty = struct (0u, 0u, 0u, 0u); Undefined = false; LastUse = 0L; Withdrawn = false
      Faces = if isCube desc then Array.zeroCreate 6 else Array.empty }

/// Whether GPU copies support the texture: 8-bit color with render target usage.
let private isCopyable (d: VirglResourceDesc) =
    d.Target = Pipe.Texture2D && not (isDepth d.Format) && not (isHalfFloat d.Format) &&
    d.Bind &&& Pipe.BindRenderTarget <> 0u

/// Whether a region is nonempty and inside the texture.
let private containsRegion (d: VirglResourceDesc) x y width height =
    width > 0u && height > 0u &&
    x <= d.Width && width <= d.Width - x && y <= d.Height && height <= d.Height - y

/// A capability-backed VirGL device transport for RBT-OS Gpu/1. Color is
/// preserved across calls. Outside image mode, depth and stencil are not: each call
/// must clear an attachment's depth before drawing with it, and also its stencil
/// before a draw with stencil enabled. Such draws need a D24S8 attachment. The native
/// protocol does not permit exporting depth or multiple targets.
///
/// In image mode rendering never reads attachments back. A texture's first use as an
/// attachment moves it to persistent GPU storage. From then on color, depth and
/// stencil can be loaded, sampled or partly updated by any later call, and a submission
/// can render to several targets in turn, or to two at once. Downloading from a rendered 8-bit color
/// texture copies just that region on the GPU and reads the copy back. It keeps no
/// CPU pixels and changes neither the texture nor whether it can be exported.
///
/// Uploaded textures that are only sampled keep their CPU pixels and are cached in
/// persistent storage, so that later calls upload just what was written since. The
/// least recently used are released when the budget runs out. If the rest are all in
/// use, a sampled texture is uploaded for a single call instead.
///
/// All transports in the process share the budget. To make room for an attachment, one
/// can also evict cached textures of others that are idle, calling their `release` on its
/// own thread. So attempt to destroy every texture before invalidating the capability.
///
/// Blits that copy pixels exactly, and equivalent region copies, work between
/// 8-bit render target textures. The destination counts as rendered.
/// ExportImage copies its color into a new image that later work cannot change.
/// RGBA16Float textures require image mode and render target usage. They have no
/// CPU transfers or export: draw them into an 8-bit target instead.
///
/// With geometry leases, buffers marked as geometry keep their CPU contents and are also
/// held on the GPU until the next write. If the budget runs out, this transport's least
/// recently used leases are released, or else the buffer is uploaded for a single call.
/// They also raise the limit of 16 resources per submission to as many as 24, of which
/// at most 16 can be buffers or textures without persistent storage.
type Gpu1Transport private (imageMode: bool, readsImages: bool, geometryLeases: bool, submit: uint32[] -> uint32[] -> byte[][] -> int -> byte[] -> int, release: uint32 -> int, descriptorLimit: int) =
    let resources = Dictionary<uint32, Resource>()
    let objects = Dictionary<uint32, uint32[]>()
    let mutable fence = 0UL
    // Every texture with both a key and CPU contents, so never more than there are
    // slots. These can be evicted, by other transports only while they hold `ownerGate`.
    let cached = Dictionary<uint32, Resource>()
    // Buffers that may be leased. Always empty without geometry leases.
    let geometry = HashSet<uint32>()
    // By buffer, its lease: a second Resource with the same descriptor, which has a key
    // but no Data. The buffer's own Key stays zero, so texture code never sees a lease.
    let leases = Dictionary<uint32, Resource>()
    // Held throughout every operation that depends on keys or cached textures.
    let ownerGate = obj ()
    // Counts image-mode submissions, including failed ones.
    let mutable clock = 0L
    // Reusable per-transport scratch buffers for zero-alloc execute() hot path.
    let execEmitted = HashSet<uint32>()
    let execIds = List<uint32>()
    let execIdSet = HashSet<uint32>()
    let execCleared = Dictionary<uint32, uint32>()
    let execStencilStates = HashSet<uint32>()
    let execTouched = HashSet<uint32>()
    let execDiscarded = HashSet<uint32>()
    let execWritten = HashSet<uint32>()
    let execAttachments = HashSet<uint32>()
    let execUnsupported = List<string>()
    let execOtherUses = HashSet<uint32>()
    let execStatesByHeader = Dictionary<uint32, List<uint32[]>>()
    let mutable execStreamArr = Array.zeroCreate<uint32> 4096

    let storage (r: Resource) =
        if r.Data.Length = 0 then r.Data <- Array.zeroCreate r.Size
        r.Data

    let isGpuOnly (r: Resource) = r.Key <> 0 && r.Data.Length = 0

    let mutable sliceSubmit : (uint32[] -> uint32[] -> int -> byte[][] -> int[] -> int[] -> int -> byte[] -> int) option = Option.None

    /// Submit and check the status. Returns a ticket if image mode selects a
    /// resource with `index` and `readback` is empty, otherwise zero.
    let sendRange (bindings: Bound[]) (commands: uint32[]) (cmdLen: int) (index: int) (readback: byte[]) =
        let descriptors = Array.zeroCreate<uint32> (9 * bindings.Length)
        let n = bindings.Length
        let uploads = Array.zeroCreate<byte[]> n
        let uploadOffs = Array.zeroCreate<int> n
        let uploadLens = Array.zeroCreate<int> n
        let mutable offset = 0u
        for i = 0 to n - 1 do
            let b = bindings.[i]
            let d = b.Resource.Desc
            let pos = 9*i
            let isPres = b.Persistent && b.Resource.Storage = StorageState.Present
            if isPres || b.UploadLen = 0 then
                uploads.[i] <- Array.empty
                uploadOffs.[i] <- 0
                uploadLens.[i] <- 0
            else
                uploads.[i] <- b.Upload
                uploadOffs.[i] <- b.UploadOff
                uploadLens.[i] <- b.UploadLen
            descriptors.[pos] <- b.Id
            descriptors.[pos+1] <- d.Target
            descriptors.[pos+2] <- b.Resource.Format
            descriptors.[pos+3] <- if b.Persistent && d.Target = Pipe.Texture2D && not (isDepth d.Format) then d.Bind ||| Pipe.BindRenderTarget else d.Bind
            descriptors.[pos+4] <- d.Width
            descriptors.[pos+5] <- d.Height
            descriptors.[pos+6] <- uint32 b.Resource.Size
            descriptors.[pos+7] <- if b.Persistent then uint32 (-b.Resource.Key) else offset
            descriptors.[pos+8] <- uint32 uploadLens.[i]
            offset <- offset + uint32 uploadLens.[i]
            if b.Persistent && (d.Target = Pipe.Buffer || b.Resource.Storage = StorageState.Absent) then
                b.Resource.Storage <- StorageState.Unknown
        let status =
            match sliceSubmit with
            | Some ss -> ss descriptors commands cmdLen uploads uploadOffs uploadLens index readback
            | Option.None ->
                let flatUploads =
                    Array.init n (fun i ->
                        let u = uploads.[i]
                        let o = uploadOffs.[i]
                        let l = uploadLens.[i]
                        if l = 0 then Array.empty
                        elif o = 0 && l = u.Length then u
                        else Array.sub u o l)
                let cmdArr = if cmdLen = commands.Length then commands else Array.sub commands 0 cmdLen
                submit descriptors cmdArr flatUploads index readback
        if (if imageMode && index >= 0 && readback.Length = 0 then status <= 0 else status <> 0) then
            invalidOp ("Gpu/1 submit3d failed (" + string status + ")")
        for b in bindings do
            if b.Persistent then b.Resource.Storage <- StorageState.Present
        status

    let send (bindings: Bound[]) (commands: uint32[]) (index: int) (readback: byte[]) =
        sendRange bindings commands commands.Length index readback

    /// A 2D texture that lasts one call and carries tightly packed pixels for `r`. The
    /// protocol has no direct upload to a persistent texture, only copies from these.
    let staging id (r: Resource) width height (pixels: byte[]) =
        let desc =
            { r.Desc with Target = Pipe.Texture2D; ArraySize = 1u; Bind = Pipe.BindSamplerView; Width = width; Height = height }
        { Id = id
          Resource = createResource desc r.Format pixels.Length
          Persistent = false
          Upload = pixels
          UploadOff = 0
          UploadLen = pixels.Length }

    /// Call whenever a texture stops being evictable by other transports.
    let withdrawIfEmpty () =
        let mutable allWithdrawn = true
        for r in cached.Values do
            if not r.Withdrawn then allWithdrawn <- false
        if allWithdrawn then Persistent.withdraw ownerGate

    /// Copy tightly packed pixels into a layer of a persistent texture, in its own submission.
    let copyInto id (r: Resource) x y layer width height (pixels: byte[]) =
        let bindings =
            [| { Id = id; Resource = r; Persistent = true; Upload = Array.empty; UploadOff = 0; UploadLen = 0 }
               staging scratchId r width height pixels |]
        let baseWords = copyWords id x y layer scratchId 0u 0u width height
        let mips =
            if layer = 0u && isMipmapped r.Desc && (r.Desc.Bind &&& Pipe.BindRenderTarget) = 0u then
                genMipWords id r.Desc
            else Array.empty
        let words =
            if mips.Length = 0 then baseWords
            else Array.append baseWords mips
        send bindings words (-1) Array.empty |> ignore
        if not (isCube r.Desc) && r.Key <> 0 && r.Storage = StorageState.Present then
            r.Data <- Array.empty
            r.DataOff <- 0
            r.DataLen <- 0
            if cached.Remove id then withdrawIfEmpty ()

    /// Copy a nonempty region of a persistent 8-bit color texture into a texture
    /// that lasts one call, and select that as the output. Fills `readback` with
    /// its tightly packed pixels or, if that is empty, returns an image ticket.
    let copyOut id (r: Resource) x y width height (readback: byte[]) =
        let output =
            createResource { r.Desc with Bind = Pipe.BindRenderTarget; Width = width; Height = height } r.Format (int (width * height * 4u))
        let bindings =
            [| { Id = id; Resource = r; Persistent = true; Upload = Array.empty; UploadOff = 0; UploadLen = 0 }
               { Id = scratchId; Resource = output; Persistent = false; Upload = Array.empty; UploadOff = 0; UploadLen = 0 } |]
        send bindings (copyWords scratchId 0u 0u 0u id x y width height) 1 readback

    let getDirty (r: Resource) layer = if r.Faces.Length = 0 then r.Dirty else r.Faces.[layer]

    let setDirty (r: Resource) layer rect =
        if r.Faces.Length = 0 then r.Dirty <- rect else r.Faces.[layer] <- rect

    let lastLayer (r: Resource) = int r.Desc.ArraySize - 1

    let markAllDirty (r: Resource) =
        for layer = 0 to lastLayer r do setDirty r layer (struct (0u, 0u, r.Desc.Width, r.Desc.Height))

    let markAllClean (r: Resource) =
        for layer = 0 to lastLayer r do setDirty r layer (struct (0u, 0u, 0u, 0u))

    /// The size of the dirty rectangles of all layers.
    let dirtyBytes (r: Resource) =
        let mutable bytes = 0
        for layer = 0 to lastLayer r do
            let struct (left, top, right, bottom) = getDirty r layer
            bytes <- bytes + int ((right - left) * (bottom - top) * 4u)
        bytes

    /// The tightly packed pixels of a layer's nonempty dirty rectangle.
    let dirtyPixels (r: Resource) layer =
        let struct (left, top, right, bottom) = getDirty r layer
        let width, height = right - left, bottom - top
        if int (width * height * 4u) = r.Size then r.Data
        else
            let offset = ((uint32 layer * r.Desc.Height + top) * r.Desc.Width + left) * 4u
            pack r.Data (int offset) (int r.Desc.Width * 4) (int width * 4) (int height)

    /// Release the texture's storage, key and budget. Returns 0, or the driver's
    /// status on failure, which leaves all of them in place for a retry.
    let tryRelease id (r: Resource) =
        // Don't rely on the storage again, even if this fails.
        markAllDirty r
        let status = if r.Storage = StorageState.Absent then 0 else release (uint32 r.Key)
        // The driver may never have created storage whose first use failed;
        // -3 (RENDER_ERR_BAD_HANDLE) then is success.
        if status = 0 || (r.Storage = StorageState.Unknown && status = -3) then
            Persistent.free (pageAlign r.Size)
            r.Key <- 0
            r.Storage <- StorageState.Absent
            if cached.Remove id then withdrawIfEmpty ()
            0
        else status

    /// The cached textures `evictable` allows, least recently used first.
    let victims (evictable: uint32 -> Resource -> bool) =
        let list = ResizeArray<int64 * Victim>()
        for entry in cached do
            if evictable entry.Key entry.Value then
                let id, r = entry.Key, entry.Value
                list.Add(r.LastUse, { Bytes = pageAlign r.Size; Release = fun () -> tryRelease id r })
        let arr = list.ToArray()
        for i = 1 to arr.Length - 1 do
            let item = arr.[i]
            let mutable j = i - 1
            while j >= 0 && fst arr.[j] > fst item do
                arr.[j + 1] <- arr.[j]
                j <- j - 1
            arr.[j + 1] <- item
        Array.init arr.Length (fun i -> snd arr.[i])

    /// What other transports may evict while holding `ownerGate`. An exception from
    /// this transport's callback must not fail their work; the key stays allocated.
    let foreignVictims () =
        victims (fun _ r -> not r.Withdrawn)
        |> Array.map (fun v -> { v with Release = fun () -> try v.Release () with _ -> -1 })

    /// Allocate keys for all sizes or none, evicting in order while the remaining
    /// victims can suffice. Also returns how many victims it tried to release.
    let evict (sizes: int64[]) (order: Victim[]) =
        let mutable keys = Persistent.tryAllocate sizes
        let mutable tried = 0
        let remainingBytes fromIdx =
            let mutable s = 0L
            for i = fromIdx to order.Length - 1 do s <- s + order.[i].Bytes
            s
        while keys.IsNone && tried < order.Length &&
              Persistent.fits sizes (order.Length - tried) (remainingBytes tried) do
            if order.[tried].Release () = 0 then keys <- Persistent.tryAllocate sizes
            tried <- tried + 1
        keys, tried

    /// Keys for attachments, which have no fallback. Prefers evicting textures this
    /// submission doesn't use, first from this transport and then from idle others,
    /// over the ones it samples, which would then need another upload.
    let reserveAttachments (sizes: int64[]) (attachments: HashSet<uint32>) =
        match Persistent.tryAllocate sizes with
        | Some keys -> Some keys
        | Option.None ->
            let own = victims (fun _ r -> r.LastUse <> clock)
            match evict sizes own with
            | Some keys, _ -> Some keys
            | Option.None, tried ->
                Persistent.withForeignVictims ownerGate (fun foreign ->
                    let sampled = victims (fun id r -> r.LastUse = clock && not (attachments.Contains id))
                    // Don't immediately retry releases that just failed.
                    let remOwn = if tried < own.Length then Array.sub own tried (own.Length - tried) else Array.empty
                    let combined = Array.append (Array.append remOwn foreign) sampled
                    fst (evict sizes combined))

    /// A key for a sampled texture. Prefers this transport's idle textures, then idle foreign ones.
    let reserveSampled size =
        match Persistent.tryAllocate [| size |] with
        | Some keys -> Some keys
        | Option.None ->
            let own = victims (fun _ r -> r.LastUse <> clock)
            match evict [| size |] own with
            | Some keys, _ -> Some keys
            | Option.None, _ ->
                Persistent.withForeignVictims ownerGate (fun foreign -> fst (evict [| size |] foreign))

    /// Give every attachment a key, and every other texture with CPU contents
    /// one if the budget allows. Does not upload anything.
    let makeResident (ids: List<uint32>) (attachments: HashSet<uint32>) =
        clock <- clock + 1L
        for id in ids do resources.[id].LastUse <- clock
        let assign id key =
            let r = resources.[id]
            r.Key <- key
            if r.Data.Length > 0 then
                markAllDirty r
                r.Withdrawn <- false
                cached.[id] <- r
                Persistent.offer ownerGate foreignVictims
        let freshList = ResizeArray<uint32>()
        for id in attachments do
            if resources.[id].Key = 0 then freshList.Add id
        let fresh = freshList.ToArray()
        if fresh.Length > 0 then
            match reserveAttachments (fresh |> Array.map (fun id -> pageAlign resources.[id].Size)) attachments with
            | Some keys -> arrayIter2 assign fresh keys
            | Option.None -> invalidOp "Gpu/1 persistent textures exceed 64 slots or 256 MiB"
        for id in ids do
            let r = resources.[id]
            if r.Key = 0 && r.Data.Length > 0 && r.Desc.Target <> Pipe.Buffer then
                match reserveSampled (pageAlign r.Size) with
                | Some keys -> assign id keys.[0]
                | Option.None -> ()

    /// Release a lease and its budget. Returns 0, or the driver's status on failure,
    /// which leaves both in place for a retry but the lease unusable.
    let tryReleaseLease id (lease: Resource) =
        let storage = lease.Storage
        if storage <> StorageState.Absent then lease.Storage <- StorageState.Unknown
        let status = if storage = StorageState.Absent then 0 else release (uint32 lease.Key)
        // As for textures, the driver may not have a lease that was in doubt.
        if status = 0 || (storage = StorageState.Unknown && status = -3) then
            leases.Remove id |> ignore
            LeaseBudget.free (pageAlign lease.Size)
            0
        else status

    /// Release the buffer's lease, if any, before its contents change or go away.
    let dropLease id =
        match leases.TryGetValue id with
        | true, lease ->
            let status = tryReleaseLease id lease
            if status <> 0 then invalidOp ("Gpu/1 geometry lease release failed (" + string status + ")")
        | _ -> ()

    /// Reserve budget for a lease. If need be, first releases leases of this transport
    /// that the current submission doesn't use, provided that can suffice.
    let reserveLease size =
        let totalLeaseBytes () =
            let mutable s = 0L
            for e in leases do s <- s + pageAlign e.Value.Size
            s
        let sliceBytes (arr: (uint32 * Resource)[]) (fromIdx: int) =
            let mutable s = 0L
            for i = fromIdx to arr.Length - 1 do s <- s + pageAlign (snd arr.[i]).Size
            s
        let fitsCount (freedCount: int) (freedBytes: int64) =
            leases.Count - freedCount < LeaseBudget.maxOwnSlots &&
            totalLeaseBytes () - freedBytes + size <= LeaseBudget.maxOwnBytes &&
            LeaseBudget.fits size freedCount freedBytes
        let idleList = ResizeArray<uint32 * Resource>()
        for e in leases do
            if e.Value.LastUse <> clock then idleList.Add(e.Key, e.Value)
        let idle = idleList.ToArray()
        for i = 1 to idle.Length - 1 do
            let item = idle.[i]
            let mutable j = i - 1
            while j >= 0 && (snd idle.[j]).LastUse > (snd item).LastUse do
                idle.[j + 1] <- idle.[j]
                j <- j - 1
            idle.[j + 1] <- item
        let mutable tried = 0
        while not (fitsCount 0 0L) && tried < idle.Length && fitsCount (idle.Length - tried) (sliceBytes idle tried) do
            let k, r = idle.[tried]
            tryReleaseLease k r |> ignore
            tried <- tried + 1
        fitsCount 0 0L && LeaseBudget.tryReserve size

    /// The buffer's lease, new unless its contents are known to be on the GPU. None if
    /// the budget doesn't allow one, or an earlier one in doubt cannot be released.
    let tryLease id (r: Resource) =
        match leases.TryGetValue id with
        | true, lease when lease.Storage = StorageState.Present -> Some lease
        | true, lease when tryReleaseLease id lease <> 0 -> Option.None
        | _ ->
            let size = pageAlign r.Size
            if not (reserveLease size) then Option.None
            else
                let key =
                    try Persistent.nextKey ()
                    with _ ->
                        LeaseBudget.free size
                        reraise ()
                let lease = { createResource r.Desc r.Format r.Size with Key = key; LastUse = clock }
                leases.[id] <- lease
                Some lease

    /// Replace geometry with leases where possible. Call last before submitting, so that
    /// new keys reach the driver in the order of allocation. `excluded` are buffers that
    /// the stream also uses in other ways than as vertex or index buffers.
    let leaseGeometry (excluded: HashSet<uint32>) (bindings: Bound[]) =
        if geometry.Count = 0 then bindings
        else
            let eligible (b: Bound) =
                geometry.Contains b.Id && not (excluded.Contains b.Id) && (b.Resource.Data.Length > 0 || leases.ContainsKey b.Id)
            // Before making room for any new lease, protect all that this needs.
            for b in bindings do
                if eligible b then
                    match leases.TryGetValue b.Id with
                    | true, lease -> lease.LastUse <- clock
                    | _ -> ()
            bindings |> Array.map (fun b ->
                if not (eligible b) then b
                else
                    match tryLease b.Id b.Resource with
                    | Some lease -> { b with Resource = lease; Persistent = true }
                    | Option.None -> b)

    /// Here z is a layer: the face of a cube map, otherwise 0. The region's first row is
    /// at `offset` in `data`, and the rows are `stride` bytes apart.
    let transfer upload id level x y z width height depth stride (data: byte[]) (offset: uint64) =
        let r = resources.[id]
        let d = r.Desc
        if isHalfFloat d.Format then invalidOp "Gpu/1 RGBA16Float textures cannot be uploaded or downloaded"
        if isCube d && not upload then invalidOp "Gpu/1 cube maps cannot be downloaded"
        let bpp = if d.Target = Pipe.Buffer then 1 else 4
        let row = int width * bpp
        if level <> 0u || z >= d.ArraySize || depth <> 1u || isDepth d.Format ||
           x > d.Width || width > d.Width - x || y > d.Height || height > d.Height - y ||
           (isCube d && (width = 0u || height = 0u)) ||
           stride < uint32 row || offset > uint64 data.Length ||
           (height > 0u && uint64 (height - 1u) * uint64 stride + uint64 row > uint64 data.Length - offset) then
            invalidArg "data" "Gpu/1 transfer outside resource or unsupported subresource"
        if imageMode && d.Target <> Pipe.Buffer then
            // Uploaded contents are not a rendered image.
            if upload then r.Image <- ImageState.NotRendered
            elif r.Data.Length = 0 then
                if not readsImages then
                    invalidOp "Gpu/1 image mode has no CPU pixels to download for this texture"
                // Never rendered, uploaded to since, or undefined after a failure.
                if r.Image = ImageState.NotRendered then
                    invalidOp "Gpu/1 texture has no rendered image to read back"
        if isGpuOnly r then
            // An empty readback would request an image instead.
            if width > 0u && height > 0u then
                let size = row * int height
                if upload then
                    let undefined = r.Undefined && size <> r.Size
                    r.Undefined <- true // Unless the copy succeeds.
                    copyInto id r x y z width height (pack data (int offset) (int stride) row (int height))
                    r.Undefined <- undefined
                // Having passed the bounds check, data of this size has no padding.
                elif data.Length = size then copyOut id r x y width height data |> ignore
                else
                    let pixels = Array.zeroCreate<byte> size
                    copyOut id r x y width height pixels |> ignore
                    for i = 0 to int height - 1 do
                        Array.blit pixels (i * row) data (i * int stride) row
        elif upload && d.Target = Pipe.Buffer && x = 0u && row = r.Size && not (geometry.Contains id) then
            if width > 0u && height > 0u then dropLease id
            r.Data <- data
            r.DataOff <- int offset
            r.DataLen <- row
        elif not upload && d.Target = Pipe.Buffer && r.DataLen > 0 && (r.DataOff <> 0 || r.DataLen <> r.Data.Length) then
            for i = 0 to int height - 1 do
                let off = r.DataOff + ((int (z * d.Height + y) + i) * int d.Width + int x) * bpp
                let pos = int offset + i * int stride
                Array.blit r.Data off data pos row
        else
            // If this throws, the contents are unchanged and the write can be retried.
            if upload && width > 0u && height > 0u then dropLease id
            let backing = storage r
            if upload && r.Key <> 0 && width > 0u && height > 0u then
                let struct (left, top, right, bottom) = getDirty r (int z)
                setDirty r (int z)
                    (if right = 0u then struct (x, y, x + width, y + height)
                     else struct (min left x, min top y, max right (x + width), max bottom (y + height)))
            for i = 0 to int height - 1 do
                let off = ((int (z * d.Height + y) + i) * int d.Width + int x) * bpp
                let pos = int offset + i * int stride
                if upload then Array.blit data pos backing off row
                else Array.blit backing off data pos row

    let execute (words: uint32[]) =
        match validateStreamOnly words with
        | Error e -> invalidArg "words" e
        | Ok _ -> ()
        execEmitted.Clear()
        execIds.Clear()
        execIdSet.Clear()
        execCleared.Clear()
        execStencilStates.Clear()
        execTouched.Clear()
        execDiscarded.Clear()
        execWritten.Clear()
        execAttachments.Clear()
        execUnsupported.Clear()
        execOtherUses.Clear()
        execStatesByHeader.Clear()
        let emitted = execEmitted
        let ids = execIds
        let idSet = execIdSet
        let mutable streamLen = 0
        let ensureStream (extra: int) =
            let needed = streamLen + extra
            if needed > execStreamArr.Length then
                let mutable cap = execStreamArr.Length * 2
                while cap < needed do cap <- cap * 2
                let grown = Array.zeroCreate<uint32> cap
                Array.blit execStreamArr 0 grown 0 streamLen
                execStreamArr <- grown
        let emitWord (w: uint32) =
            ensureStream 1
            execStreamArr.[streamLen] <- w
            streamLen <- streamLen + 1
        let emitSlice (src: uint32[]) (srcOff: int) (cnt: int) =
            ensureStream cnt
            Array.blit src srcOff execStreamArr streamLen cnt
            streamLen <- streamLen + cnt
        let streamToArray () =
            let out = Array.zeroCreate<uint32> streamLen
            Array.blit execStreamArr 0 out 0 streamLen
            out
        // Resources of the bound color attachments: one, or in image mode up to two.
        let mutable colors = Array.empty<uint32>
        let mutable depth = 0u
        // Outside image mode only: by depth attachment, the Pipe.ClearDepth and
        // Pipe.ClearStencil flags of its clears so far, and the emitted
        // depth-stencil states that enable stencil on either side.
        let cleared = execCleared
        let stencilStates = execStencilStates
        let mutable stencilEnabled = false
        let clearedFlags id =
            match cleared.TryGetValue id with
            | true, flags -> flags
            | _ -> 0u
        // Textures used so far, and those whose first use was a color clear or a
        // copy over all of it, which makes their earlier contents irrelevant.
        let touched = execTouched
        let discarded = execDiscarded
        // Color textures cleared, drawn or copied to so far.
        let written = execWritten
        // Image mode only: every color and depth attachment and copy destination.
        let attachments = execAttachments
        // Report these violations after decoding the whole stream, so its
        // object creations and destructions still match the device's handles.
        let unsupported = execUnsupported
        // Resources used other than as vertex or index buffers, so far as that matters
        // for geometry leases, and whether the stream allows any leases at all.
        let otherUses = execOtherUses
        let mutable leasable = true
        let resource id =
            if id <> 0u && idSet.Add id then ids.Add id
        let bind handle =
            if handle <> 0u && emitted.Add handle then
                let packet = objects.[handle]
                let kind = int (packet.[0] >>> 8) &&& 255
                if kind = ObjectType.Surface || kind = ObjectType.SamplerView then
                    resource packet.[2]
                    otherUses.Add packet.[2] |> ignore
                    // Sampler views keep their target in the format's high byte.
                    match resources.TryGetValue packet.[2] with
                    | true, r when isHalfFloat (packet.[3] &&& 0xFFFFFFu) <> isHalfFloat r.Desc.Format ->
                        unsupported.Add "Gpu/1 cannot reinterpret a texture as or from RGBA16Float"
                    | true, r when kind = ObjectType.Surface && isCube r.Desc ->
                        unsupported.Add "Gpu/1 cube maps cannot be attachments"
                    | true, r when kind = ObjectType.SamplerView && isCube r.Desc ->
                        // Exactly the resource's format, layers 0 to 5 and level 0.
                        if packet.[3] <> (r.Desc.Format ||| (Pipe.TextureCube <<< 24)) ||
                           packet.[4] <> (5u <<< 16) || packet.[5] <> 0u then
                            unsupported.Add "Gpu/1 cube map views must cover all six faces at level 0 in the cube's own format"
                    | true, _ when kind = ObjectType.SamplerView && packet.[3] >>> 24 = Pipe.TextureCube ->
                        unsupported.Add "Gpu/1 cube map views require a cube map"
                    | _ -> ()
                emitSlice packet 0 packet.Length
        // Each pipeline owns four handles, but many pipelines share identical
        // state. Reuse those immutable objects within this one-shot context so
        // combinations of cull/depth modes don't exhaust its 128 object slots.
        let statesByHeader = execStatesByHeader
        let bindState handle =
            if handle = 0u || emitted.Contains handle then handle
            else
                let packet = objects.[handle]
                let hdr = packet.[0]
                let mutable shared = 0u
                let bucket =
                    match statesByHeader.TryGetValue hdr with
                    | true, list -> list
                    | _ ->
                        let list = List<uint32[]>()
                        statesByHeader.Add(hdr, list)
                        list
                let mutable i = 0
                while i < bucket.Count && shared = 0u do
                    let other = bucket.[i]
                    let mutable eq = packet.Length = other.Length
                    let mutable k = 2
                    while eq && k < packet.Length do
                        if packet.[k] <> other.[k] then eq <- false
                        k <- k + 1
                    if eq then
                        shared <- other.[1]
                    i <- i + 1
                if shared <> 0u then shared
                else
                    bucket.Add packet
                    bind handle
                    if not imageMode && int (hdr >>> 8) &&& 255 = ObjectType.Dsa &&
                       (packet.[3] ||| packet.[4]) &&& 1u <> 0u then
                        stencilStates.Add handle |> ignore
                    handle
        /// Image mode only: an exact copy between regions of level 0 of two textures.
        let copyRegion dst dstX dstY src srcX srcY width height =
            match resources.TryGetValue dst, resources.TryGetValue src with
            | (true, d), (true, s) when dst <> src && isCopyable d.Desc && isCopyable s.Desc && d.Desc.Format = s.Desc.Format &&
                                        containsRegion d.Desc dstX dstY width height && containsRegion s.Desc srcX srcY width height ->
                if not (written.Contains src) && s.Data.Length = 0 && (s.Storage <> StorageState.Present || s.Undefined) then
                    unsupported.Add "Gpu/1 cannot copy from a texture without defined contents"
                resource dst
                resource src
                // A later clear must not discard what this reads.
                touched.Add src |> ignore
                if touched.Add dst && width = d.Desc.Width && height = d.Desc.Height then
                    discarded.Add dst |> ignore
                attachments.Add dst |> ignore
                written.Add dst |> ignore
                let cw = copyWords dst dstX dstY 0u src srcX srcY width height
                emitSlice cw 0 cw.Length
            | _ -> unsupported.Add "Gpu/1 only copies exact regions between distinct 8-bit render target textures"
        let mutable pktOff = 0
        while pktOff < words.Length do
            let hdr = words.[pktOff]
            let pCmd = int (hdr &&& 0xFFu)
            let pObjType = int ((hdr >>> 8) &&& 0xFFu)
            let pPayloadLen = int ((hdr >>> 16) &&& 0xFFFFu)
            let at i = words.[pktOff + i]
            if pCmd = ContextCmd.CreateObject then
                if pObjType = ObjectType.Shader && (at 2 > Pipe.ShaderFragment || at 3 &&& 0x80000000u <> 0u) then
                    invalidOp "Gpu/1 requires single-packet vertex and fragment shaders"
                let copy = Array.zeroCreate<uint32> (pPayloadLen + 1)
                Array.blit words pktOff copy 0 (pPayloadLen + 1)
                objects.Add(at 1, copy)
            elif pCmd = ContextCmd.DestroyObject then
                objects.Remove(at 1) |> ignore
            elif pCmd = ContextCmd.BindObject then
                let handle = bindState (at 1)
                // Handle 0 unbinds, and is never in the set.
                if pObjType = ObjectType.Dsa then stencilEnabled <- stencilStates.Contains handle
                emitWord (at 0)
                emitWord handle
            elif imageMode && pCmd = ContextCmd.Blit then
                let formatIs id format =
                    match resources.TryGetValue id with
                    | true, r -> r.Desc.Format = format
                    | _ -> false
                // All channels, nearest filter and no scissor; level and Z 0, depth 1;
                // no scaling and no format conversion.
                if at 1 = 0xFu && at 5 = 0u && at 14 = 0u && at 9 = 0u && at 18 = 0u && at 12 = 1u && at 21 = 1u &&
                   at 10 = at 19 && at 11 = at 20 && formatIs (at 4) (at 6) && formatIs (at 13) (at 15) then
                    copyRegion (at 4) (at 7) (at 8) (at 13) (at 16) (at 17) (at 10) (at 11)
                else unsupported.Add "Gpu/1 only supports blits that copy pixels exactly"
            elif imageMode && pCmd = ContextCmd.ResourceCopyRegion then
                if at 2 = 0u && at 5 = 0u && at 7 = 0u && at 10 = 0u && at 13 = 1u then
                    copyRegion (at 1) (at 3) (at 4) (at 6) (at 8) (at 9) (at 11) (at 12)
                else unsupported.Add "Gpu/1 only copies level 0 of 2D textures"
            else
                match pCmd with
                | c when c = ContextCmd.BindShader -> bind (at 1)
                | c when c = ContextCmd.SetFramebufferState ->
                    let count = int (at 1)
                    if count = 0 || (not imageMode && count <> 1) then invalidOp "Gpu/1 requires one color attachment"
                    if count > 2 then unsupported.Add "Gpu/1 supports at most two color attachments"
                    bind (at 2)
                    for i in 0 .. count - 1 do bind (at (3 + i))
                    depth <- if at 2 = 0u then 0u else objects.[at 2].[2]
                    let targets = Array.init count (fun i -> objects.[at (3 + i)].[2])
                    if not imageMode && colors.Length > 0 && colors.[0] <> targets.[0] then
                        invalidOp "Gpu/1 cannot export multiple color targets in one submission"
                    let mutable dupTarget = false
                    for i = 0 to count - 1 do
                        for j = i + 1 to count - 1 do
                            if targets.[i] = targets.[j] then dupTarget <- true
                    if count > 1 && dupTarget then
                        unsupported.Add "Gpu/1 color attachments must be distinct textures"
                    colors <- targets
                    if imageMode then
                        for ci = 0 to colors.Length - 1 do
                            let id = colors.[ci]
                            if id <> 0u then
                                attachments.Add id |> ignore
                                if resources.[id].Desc.Bind &&& (Pipe.BindRenderTarget ||| Pipe.BindDepthStencil) = 0u then
                                    unsupported.Add "Gpu/1 image mode requires render attachment usage"
                        if depth <> 0u then
                            attachments.Add depth |> ignore
                            if resources.[depth].Desc.Bind &&& (Pipe.BindRenderTarget ||| Pipe.BindDepthStencil) = 0u then
                                unsupported.Add "Gpu/1 image mode requires render attachment usage"
                | c when c = ContextCmd.Clear ->
                    if imageMode && colors.Length = 0 then unsupported.Add "Gpu/1 clear lacks a color target"
                    if not imageMode && depth <> 0u then
                        cleared.[depth] <- clearedFlags depth ||| (at 1 &&& (Pipe.ClearDepth ||| Pipe.ClearStencil))
                    for i in 0 .. colors.Length - 1 do
                        if at 1 &&& (Pipe.ClearColor0 <<< i) <> 0u then
                            written.Add colors.[i] |> ignore
                            if touched.Add colors.[i] then discarded.Add colors.[i] |> ignore
                | c when c = ContextCmd.DrawVbo ->
                    if imageMode && colors.Length = 0 then unsupported.Add "Gpu/1 draw lacks a color target"
                    if not imageMode && depth <> 0u && clearedFlags depth &&& Pipe.ClearDepth = 0u then
                        invalidOp "Gpu/1 requires a depth clear before drawing"
                    if stencilEnabled then
                        match resources.TryGetValue depth with
                        | true, r when r.Desc.Format = Pipe.FmtS8UintZ24Unorm ->
                            if clearedFlags depth &&& Pipe.ClearStencil = 0u then
                                unsupported.Add "Gpu/1 requires a stencil clear before drawing with stencil enabled"
                        | _ -> unsupported.Add "Gpu/1 requires a D24S8 attachment to draw with stencil enabled"
                    for ci = 0 to colors.Length - 1 do
                        let id = colors.[ci]
                        touched.Add id |> ignore
                        written.Add id |> ignore
                | c when c = ContextCmd.SetVertexBuffers ->
                    let mutable vi = 3
                    while vi <= pPayloadLen do
                        resource (at vi)
                        vi <- vi + 3
                | c when c = ContextCmd.SetIndexBuffer -> resource (at 1)
                | c when c = ContextCmd.SetUniformBuffer ->
                    let resId = at 5
                    resource resId
                    otherUses.Add resId |> ignore
                | c when c = ContextCmd.SetSamplerViews || c = ContextCmd.BindSamplerStates ->
                    for i = 3 to pPayloadLen do
                        let h = at i
                        bind h
                        if imageMode && c = ContextCmd.SetSamplerViews && h <> 0u then
                            let id = objects.[h].[2]
                            let r = resources.[id]
                            // A later clear must not discard what this reads.
                            touched.Add id |> ignore
                            // VirglDevice sets views for every draw that samples,
                            // so views left over from another pass don't matter.
                            let mutable isBoundColor = false
                            for ci = 0 to colors.Length - 1 do
                                if colors.[ci] = id then isBoundColor <- true
                            if isBoundColor || id = depth then
                                unsupported.Add "Gpu/1 image mode cannot sample a bound attachment"
                            elif r.Desc.Bind &&& Pipe.BindSamplerView = 0u then
                                unsupported.Add "Gpu/1 image mode requires sampler usage"
                            elif not (isCube r.Desc) && r.Storage = StorageState.Absent && r.Data.Length = 0 && not (attachments.Contains id) then
                                unsupported.Add "Gpu/1 image mode cannot sample a texture that was never uploaded or rendered"
                | c when c = ContextCmd.Blit || c = ContextCmd.ResourceCopyRegion || c = ContextCmd.ResourceInlineWrite ->
                    invalidOp "Gpu/1 does not preserve arbitrary resource writes across contexts"
                // The rest of the commands up to here only set state. Later ones, such as
                // SetShaderBuffers, might let the GPU write to a buffer.
                | c when c > ContextCmd.BindSamplerStates -> leasable <- false
                | _ -> ()
                emitSlice words pktOff (pPayloadLen + 1)
            pktOff <- pktOff + 1 + pPayloadLen
        // Even if nothing else is left to submit.
        if unsupported.Count > 0 then invalidOp unsupported.[0]
        if streamLen > 0 then
            // In image mode, a submission that only copies has no color attachments.
            if (if imageMode then attachments.Count = 0 else colors.Length = 0) ||
               ids.Count > descriptorLimit || emitted.Count > 2048 || (not imageMode && streamLen > maxStreamWords) then
                invalidOp ("Gpu/1 submission exceeds native limits or lacks a color target (att=" + string attachments.Count + " ids=" + string ids.Count + " emitted=" + string emitted.Count + " words=" + string streamLen + ")")
            // Buffers without a present lease take a transient handle. Already-leased
            // geometry buffers have UploadBytes = 0 and take no transient handle.
            let isPresentLease id =
                leasable && not (otherUses.Contains id) &&
                match leases.TryGetValue id with
                | true, lease -> lease.Storage = StorageState.Present
                | _ -> false
            let mutable buffers = 0
            for id in ids do
                if resources.[id].Desc.Target = Pipe.Buffer && not (isPresentLease id) then buffers <- buffers + 1
            if buffers > maxTransientDescriptors then
                invalidOp ("Gpu/1 submission exceeds 16 transient buffers (ids=" + string ids.Count + " bufs=" + string buffers + " leases=" + string leases.Count + " geom=" + string geometry.Count + ")")
            // The only color target outside image mode, and no resource at all in it.
            let target = if imageMode then 0u else colors.[0]
            // Check every size before allocating or uploading anything for this
            // submission. Cached textures only count for what was written since.
            let mutable backing = 0L
            for id in ids do
                let r = resources.[id]
                if r.Desc.Target = Pipe.Buffer && r.Size > maxBufferBytes then
                    invalidOp "Gpu/1 vertex, index or constant buffer exceeds 4 MiB"
                if not (attachments.Contains id) then
                    if r.Key <> 0 && r.Data.Length > 0 then
                        backing <- backing + pageAlign (dirtyBytes r)
                    // A cube map that was never written is about to get zeroed contents.
                    elif r.Data.Length > 0 || isCube r.Desc || id = target then
                        backing <- backing + pageAlign r.Size
            if backing > maxUploadBytes then invalidOp "Gpu/1 submission exceeds 64 MiB of transfers"
            // Image mode only, as every attachment then persists between the pieces of an
            // oversized stream. Empty if it fits. Throws if it cannot be split.
            let segments =
                if streamLen > maxStreamWords then DrawBudget.split maxStreamWords (streamToArray ())
                else Array.empty
            // Cube maps read as zero wherever they were not written. Allocates only on
            // the first use of one without any writes, now that its size was checked.
            for id in ids do
                let r = resources.[id]
                if isCube r.Desc then storage r |> ignore
            if imageMode then makeResident ids attachments
            let bindings =
                [| for id in ids do
                       let r = resources.[id]
                       let persistent = r.Key <> 0
                       let upload, uploadOff, uploadLen =
                           if persistent || (id = target && discarded.Contains id) then Array.empty, 0, 0
                           elif r.DataLen > 0 then r.Data, r.DataOff, r.DataLen
                           else r.Data, 0, r.Data.Length
                       { Id = id; Resource = r; Persistent = persistent; Upload = upload; UploadOff = uploadOff; UploadLen = uploadLen } |]
            if imageMode then
                // Sampled textures that got no key and unleased/newly-uploaded buffers take a transient handle.
                let mutable transients = 0
                let mutable bufTrans = 0
                let mutable texTrans = 0
                let mutable noDataTex = 0
                for b in bindings do
                    if b.Resource.Desc.Target = Pipe.Buffer then
                        if not (isPresentLease b.Id) then
                            transients <- transients + 1
                            bufTrans <- bufTrans + 1
                    elif not b.Persistent then
                        transients <- transients + 1
                        texTrans <- texTrans + 1
                        if b.Resource.Data.Length = 0 then noDataTex <- noDataTex + 1
                if transients > maxTransientDescriptors then
                    invalidOp ("Gpu/1 submission exceeds 16 transient resources (ids=" + string ids.Count + " trans=" + string transients + " bufT=" + string bufTrans + " texT=" + string texTrans + " noData=" + string noDataTex + " pSlots=" + string Persistent.slots + " pMB=" + string (Persistent.bytes / (1024L * 1024L)) + " cached=" + string cached.Count + " leases=" + string leases.Count + ")")
                // Attachments may have evicted cached textures that this samples,
                // which then need a full upload after all.
                let mutable uploadBytes = 0L
                for b in bindings do uploadBytes <- uploadBytes + pageAlign b.UploadLen
                if uploadBytes > maxUploadBytes then invalidOp "Gpu/1 submission exceeds 64 MiB of transfers"
                // Bring persistent copies of CPU contents up to date. Textures this only
                // reads are refreshed at the start of the same submission while native
                // limits allow, which an oversized stream never does. Others go first.
                let staged = ResizeArray<Bound>()
                let copies = ResizeArray<uint32>()
                let mutable stagingId = scratchId
                for b in bindings do
                    let r = b.Resource
                    if not b.Persistent && not (attachments.Contains b.Id) && isMipmapped r.Desc && (r.Desc.Bind &&& Pipe.BindRenderTarget) = 0u then
                        let mips = genMipWords b.Id r.Desc
                        if mips.Length > 0 && streamLen + copies.Count + mips.Length <= maxStreamWords then
                            copies.AddRange mips
                    elif b.Persistent && r.Data.Length > 0 && not (discarded.Contains b.Id) then
                        // Each dirty face of a cube map has its own staging texture.
                        for layer = 0 to lastLayer r do
                            let struct (left, top, right, bottom) = getDirty r layer
                            if right > 0u then
                                let width, height = right - left, bottom - top
                                let size = pageAlign (int (width * height * 4u))
                                let mips =
                                    if layer = 0 && not (attachments.Contains b.Id) && isMipmapped r.Desc && (r.Desc.Bind &&& Pipe.BindRenderTarget) = 0u then
                                        genMipWords b.Id r.Desc
                                    else Array.empty
                                if not (attachments.Contains b.Id) &&
                                   bindings.Length + staged.Count < descriptorLimit &&
                                   transients + staged.Count < maxTransientDescriptors &&
                                   streamLen + copies.Count + copyWordCount + mips.Length <= maxStreamWords &&
                                   uploadBytes + size <= maxUploadBytes then
                                    while idSet.Contains stagingId do stagingId <- stagingId - 1u
                                    staged.Add(staging stagingId r width height (dirtyPixels r layer))
                                    copies.AddRange(copyWords b.Id left top (uint32 layer) stagingId 0u 0u width height)
                                    if mips.Length > 0 then copies.AddRange mips
                                    stagingId <- stagingId - 1u
                                    uploadBytes <- uploadBytes + size
                                else
                                    copyInto b.Id r left top (uint32 layer) width height (dirtyPixels r layer)
                                    setDirty r layer (struct (0u, 0u, 0u, 0u))
                // The limits above count leased contents even if they are on the GPU already.
                let bindings = if leasable then leaseGeometry otherUses bindings else bindings
                // If the submission fails, attachments that still have CPU contents
                // revert to those. The contents of the others are undefined.
                for id in attachments do
                    let r = resources.[id]
                    r.Image <- ImageState.NotRendered
                    if r.Data.Length > 0 then markAllDirty r else r.Undefined <- true
                if segments.Length > 0 then
                    // Nothing below runs unless every piece succeeds.
                    for words in segments do send bindings words (-1) Array.empty |> ignore
                elif staged.Count > 0 || copies.Count > 0 then
                    let combined = Array.append (copies.ToArray()) (streamToArray ())
                    let allBindings = if staged.Count = 0 then bindings else Array.append bindings (staged.ToArray())
                    send allBindings combined (-1) Array.empty |> ignore
                    // Until here a failure leaves the textures dirty. All that this only
                    // reads are now current, whether refreshed here or before.
                    for b in bindings do
                        if b.Persistent && not (attachments.Contains b.Id) then
                            markAllClean b.Resource
                            if not (isCube b.Resource.Desc) && b.Resource.Storage = StorageState.Present then
                                b.Resource.Data <- Array.empty
                                if cached.Remove b.Id then withdrawIfEmpty ()
                else sendRange bindings execStreamArr streamLen (-1) Array.empty |> ignore
                for b in bindings do
                    if b.Persistent && geometry.Contains b.Id && b.Resource.Storage = StorageState.Present then
                        match resources.TryGetValue b.Id with
                        | true, r when r.Data.Length > 0 ->
                            r.Data <- Array.empty
                            r.DataOff <- 0
                            r.DataLen <- 0
                        | _ -> ()
                for id in attachments do
                    let r = resources.[id]
                    r.Data <- Array.empty
                    if cached.Remove id then withdrawIfEmpty ()
                    r.Undefined <- false
                    if not (isDepth r.Desc.Format) then r.Image <- ImageState.Ready
            else
                let mutable targetIdx = -1
                for k = 0 to ids.Count - 1 do
                    if targetIdx < 0 && ids.[k] = target then targetIdx <- k
                send bindings (streamToArray ()) targetIdx (storage resources.[target]) |> ignore
        fence <- fence + 1UL
        fence

    new(submit: Gpu1Submit) =
        Gpu1Transport(false, false, false, (fun descriptors commands uploads index readback ->
            submit.Invoke(descriptors, commands, uploads, index, readback)
            0), (fun _ -> 0), maxDescriptors)

    /// Image mode over an injected submission and release; see ExportImage.
    /// Rendered textures cannot be downloaded.
    new(submit: Gpu1SubmitImage, release: Gpu1ReleaseTexture) =
        Gpu1Transport(true, false, false, (fun descriptors commands uploads index _ ->
            submit.Invoke(descriptors, commands, uploads, index)), (fun key -> release.Invoke key), maxDescriptors)

    /// As above, but downloads of rendered textures go through `read`.
    new(submit: Gpu1SubmitImage, read: Gpu1Submit, release: Gpu1ReleaseTexture) =
        Gpu1Transport(submit, read, release, false)

    /// As above. `geometryLeases = true` requires callbacks that implement those, and
    /// that accept 24 descriptors of which at most 16 are not persistent textures.
    new(submit: Gpu1SubmitImage, read: Gpu1Submit, release: Gpu1ReleaseTexture, geometryLeases: bool) =
        Gpu1Transport(true, true, geometryLeases, (fun descriptors commands uploads index (readback: byte[]) ->
            if readback.Length > 0 then
                read.Invoke(descriptors, commands, uploads, index, readback)
                0
            else submit.Invoke(descriptors, commands, uploads, index)), (fun key -> release.Invoke key), (if geometryLeases then maxScopedDescriptors else maxDescriptors))

    /// `imageMode = true` reads rendered textures back only when they are
    /// downloaded, and leases geometry; see ExportImage. It queries the device's
    /// limits once, here, and throws if they are unavailable or too low.
    new(cap: uint64, imageMode: bool) =
        Gpu1Transport(imageMode, imageMode, imageMode, Pal.submit cap, Pal.release cap,
                      (if imageMode then negotiateDescriptors cap else maxDescriptors))

    new(cap: uint64) = Gpu1Transport(cap, false)

    member _.SetSliceSubmit(fn: uint32[] -> uint32[] -> int -> byte[][] -> int[] -> int[] -> int -> byte[] -> int) : unit =
        sliceSubmit <- Some fn

    /// Direct pure-F# factory for in-process freestanding RBT-OS hosts (zero .NET delegates).
    static member CreateDirect
        (submit: uint32[] -> uint32[] -> byte[][] -> int -> byte[] -> int,
         release: uint32 -> int,
         geometryLeases: bool) : Gpu1Transport =
        Gpu1Transport(true, true, geometryLeases, submit, release, (if geometryLeases then maxScopedDescriptors else maxDescriptors))

    /// Zero-copy slice direct factory for freestanding RBT-OS hosts.
    static member CreateDirectSlice
        (submitSlice: uint32[] -> uint32[] -> int -> byte[][] -> int[] -> int[] -> int -> byte[] -> int,
         release: uint32 -> int,
         geometryLeases: bool) : Gpu1Transport =
        let fallback (desc: uint32[]) (cmds: uint32[]) (ups: byte[][]) (idx: int) (rb: byte[]) =
            let offs = Array.zeroCreate<int> ups.Length
            let lens = Array.init ups.Length (fun i -> ups.[i].Length)
            submitSlice desc cmds cmds.Length ups offs lens idx rb
        let t = Gpu1Transport(true, true, geometryLeases, fallback, release, (if geometryLeases then maxScopedDescriptors else maxDescriptors))
        t.SetSliceSubmit submitSlice
        t

    /// The most descriptors of any kind that this session accepts per submission, as
    /// fixed at construction, so that callers can check readiness without another caps query.
    member _.NegotiatedDescriptors : int = descriptorLimit

    interface IVirglImageTransport with
        /// Copies the texture on the GPU into a new image retained by the driver.
        /// Rendering can continue into the texture without affecting the image.
        member _.ExportImage id =
            if not imageMode then invalidOp "Gpu/1 image export requires image mode"
            lock ownerGate (fun () ->
                let r =
                    match resources.TryGetValue id with
                    | true, r when isHalfFloat r.Desc.Format -> invalidOp "Gpu/1 cannot export RGBA16Float images"
                    | true, r when r.Image = ImageState.Exported -> invalidOp "Gpu/1 image was already exported"
                    | true, r when r.Image = ImageState.Ready -> r
                    | _ -> invalidOp "Gpu/1 texture has no rendered image"
                let ticket = copyOut id r 0u 0u r.Desc.Width r.Desc.Height Array.empty
                r.Image <- ImageState.Exported
                ticket)

    interface IVirglGeometryTransport with
        /// Ignores anything but a buffer that the protocol can lease.
        member _.MarkGeometry id =
            if geometryLeases then
                lock ownerGate (fun () ->
                    match resources.TryGetValue id with
                    | true, r when r.Desc.Target = Pipe.Buffer
                                   && (r.Desc.Bind = Pipe.BindVertexBuffer || r.Desc.Bind = Pipe.BindIndexBuffer)
                                   && r.Size <= maxBufferBytes ->
                        geometry.Add id |> ignore
                    | _ -> ())

    interface IVirglLayerTransport with
        /// As UploadResource, from a byte offset in `data`. Neither that nor the pitch
        /// needs any alignment.
        member _.UploadLayer(id, layer, data, offset, pitch, x, y, width, height) =
            lock ownerGate (fun () -> transfer true id 0u x y layer width height 1u pitch data offset)

    interface IVirglSliceTransport with
        member _.UploadSlice(id, x, y, z, w, h, stride, data, srcOffset, _srcLength) =
            lock ownerGate (fun () -> transfer true id 0u x y z w h 1u stride data (uint64 srcOffset))

    interface IVirglTransport with
        member _.DeviceName = "RBT-OS Gpu/1"
        member _.CreateResource(id, d) =
            if id = 0u || id >= scratchId then invalidArg "id" "Gpu/1 resource ID out of range"
            if d.LastLevel <> 0u || d.ArraySize <> (if isCube d then 6u else 1u) || d.Depth <> 1u || d.NrSamples <> 0u || d.Width = 0u || d.Height = 0u then
                invalidArg "d" "Gpu/1 requires a single, non-multisampled level"
            let format, size =
                if d.Target = Pipe.Buffer && d.Format = Pipe.FmtR8Unorm && d.Height = 1u && d.Width <= uint32 maxArrayLength then
                    3u, int d.Width
                elif d.Target = Pipe.Texture2D && d.Width <= maxTextureExtent && d.Height <= maxTextureExtent then
                    let fmt =
                        if d.Format = Pipe.FmtB8G8R8A8Unorm then 1u
                        elif d.Format = Pipe.FmtR8G8B8A8Unorm then 2u
                        elif d.Format = Pipe.FmtZ32Float then 4u
                        elif d.Format = Pipe.FmtS8UintZ24Unorm then 5u
                        elif isHalfFloat d.Format then
                            // Outside image mode every render target is read back.
                            if not imageMode then invalidArg "d" "Gpu/1 RGBA16Float requires image mode"
                            if (d.Bind &&& ~~~Pipe.BindSamplerView) <> Pipe.BindRenderTarget then
                                invalidArg "d" "Gpu/1 RGBA16Float requires render target usage, optionally with sampler usage"
                            6u
                        else invalidArg "d" "Unsupported Gpu/1 texture format"
                    // At most 128 MiB, so this cannot overflow.
                    let bytes = d.Width * d.Height * (if isHalfFloat d.Format then 8u else 4u)
                    if bytes > maxTextureBytes then invalidArg "d" "Gpu/1 texture exceeds 64 MiB"
                    fmt, int bytes
                elif isCube d && d.Width = d.Height && d.Width <= maxTextureExtent && d.Flags = 0u && d.Bind = Pipe.BindSamplerView then
                    let fmt =
                        if d.Format = Pipe.FmtB8G8R8A8Unorm then 1u
                        elif d.Format = Pipe.FmtR8G8B8A8Unorm then 2u
                        else invalidArg "d" "Unsupported Gpu/1 cube map format"
                    // At most 384 MiB, so this cannot overflow.
                    let bytes = 6u * d.Width * d.Height * 4u
                    if bytes > maxTextureBytes then invalidArg "d" "Gpu/1 cube map exceeds 64 MiB"
                    fmt, int bytes
                else invalidArg "d" "Unsupported Gpu/1 resource"
            // Buffers over the submission limit are allowed: they may only be
            // copied, which stays on the CPU.
            resources.Add(id, createResource d format size)
        /// On failure the resource stays, and still counts against the budget,
        /// so the caller can retry. Either way other transports can't evict it anymore.
        member _.DestroyResource id =
            lock ownerGate (fun () ->
                match resources.TryGetValue id with
                | true, r ->
                    if r.Key <> 0 then
                        r.Withdrawn <- true
                        withdrawIfEmpty ()
                        let status = tryRelease id r
                        if status <> 0 then invalidOp ("Gpu/1 texture release failed (" + string status + ")")
                    dropLease id
                    geometry.Remove id |> ignore
                    resources.Remove id |> ignore
                | _ -> ())
        member _.UploadResource(id, level, x, y, z, w, h, d, stride, data) =
            lock ownerGate (fun () -> transfer true id level x y z w h d stride data 0UL)
        member _.DownloadResource(id, level, x, y, z, w, h, d, stride, data) =
            lock ownerGate (fun () -> transfer false id level x y z w h d stride data 0UL)
        member _.Submit3d words = lock ownerGate (fun () -> execute words)
        member _.WaitFence(value, _) = value <= fence
