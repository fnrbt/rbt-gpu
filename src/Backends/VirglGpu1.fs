module Rbt.Gpu.VirglGpu1

open System
open System.Collections.Generic
open System.Runtime.InteropServices
open Gpu.Virgl
open Rbt.Gpu.Virgl

// Gpu/1 method 3 is synchronous. Each call creates a fresh VirGL context,
// uploads its resources and submits one stream. It then returns the pixels of
// one color attachment, a ticket for an image the driver retains, or nothing.
// rbt_pal_gpu_res_t consists of nine consecutive 32-bit words.
//
// A resource normally lives for one call. With UploadBytes = 0 and a negative
// UploadOffset it is instead persistent: -UploadOffset is a key, unique within
// the worker process, naming a GPU-only 2D attachment. The first call to use a
// key creates zeroed storage. Later calls with the same key and an otherwise
// identical descriptor bind the same storage, until the key is released.

/// Fills a nonempty `readback` with the pixels of resource `readbackIndex`, which
/// must not be persistent, though the same call can copy into it from one that is.
type Gpu1Submit = delegate of descriptors: uint32[] * commands: uint32[] * uploads: byte[][] * readbackIndex: int * readback: byte[] -> unit

/// Image-mode submission. With `imageIndex` = -1 it only executes the commands
/// and returns 0. Otherwise it retains that resource, which must be neither
/// uploaded nor persistent, and returns a positive ticket. Negative is failure.
type Gpu1SubmitImage = delegate of descriptors: uint32[] * commands: uint32[] * uploads: byte[][] * imageIndex: int -> int

/// Releases the persistent texture `key`. Returns 0, or a negative status.
type Gpu1ReleaseTexture = delegate of key: uint32 -> int

module private Pal =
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

    let release cap key = rbt_pal_gpu_release_texture(cap, key)

    /// Returns the native status, which the caller must check. With index >= 0,
    /// a nonempty readback yields 0 and pixels, an empty one an image ticket.
    let submit cap =
        if cap = 0UL then invalidArg "cap" "Gpu/1 capability required"
        fun (descriptors: uint32[]) (commands: uint32[]) (uploads: byte[][]) (index: int) (readback: byte[]) ->
            let uploadLength = uploads |> Array.sumBy (fun data -> data.Length)
            // The PAL stages all uploads before writing back, so the same pages
            // can carry both directions, even when preserving a loaded target.
            // Gpu/1 requires a sidecar even when neither direction has bytes.
            let pages = unativeint ((max 1 (max uploadLength readback.Length) + 4095) / 4096)
            let handle = rbt_pal_shm_create(pages, 3u)
            if handle <= 0L then invalidOp "Gpu/1 shared memory allocation failed"
            try
                let mutable address = 0n
                if rbt_pal_shm_map(handle, 0UL, 0un, pages, 2u, &address) <> 0 then
                    invalidOp "Gpu/1 shared memory mapping failed"
                try
                    for i = 0 to uploads.Length - 1 do
                        let data = uploads.[i]
                        if data.Length > 0 then
                            Marshal.Copy(data, 0, address + nativeint descriptors.[9*i + 7], data.Length)
                    let status =
                        rbt_pal_gpu_submit3d(cap, descriptors, unativeint uploads.Length, commands, unativeint commands.Length,
                                             handle, 0UL, uint32 uploadLength, index, 0UL, uint32 readback.Length)
                    if status = 0 && readback.Length > 0 then Marshal.Copy(address, readback, 0, readback.Length)
                    status
                finally rbt_pal_shm_unmap(address) |> ignore
            finally rbt_pal_shm_close(handle) |> ignore

// Native limits. The driver backs each uploaded or downloaded resource with
// whole pages, so budgets count sizes rounded up to 4 KiB.
let private maxTextureExtent = 4096u
let private maxTextureBytes = 64u * 1024u * 1024u
let private maxBufferBytes = 4 * 1024 * 1024
let private maxUploadBytes = 64L * 1024L * 1024L
let private pageAlign (size: int) = (int64 size + 4095L) &&& ~~~4095L

/// Depth attachments are GPU-only: never uploaded, downloaded or exported.
let private isDepth format = format = Pipe.FmtZ32Float || format = Pipe.FmtS8UintZ24Unorm

/// Half-float color is a GPU-only render target for image mode, which can also be
/// sampled. Like depth, it is never uploaded, downloaded or exported.
let private isHalfFloat format = format = Pipe.FmtR16G16B16A16Float

/// Names the staging or output texture of a transport's own copy submissions.
let private scratchId = 0x7FFFFFFFu

/// Keys and budget for persistent textures, shared by every transport in the
/// worker process, as the driver accounts for them per worker.
module private Persistent =
    let maxSlots = 64
    let maxBytes = 256L * 1024L * 1024L
    let gate = obj ()
    let mutable slots = 0
    let mutable bytes = 0L
    // 64 bits wide, so that it cannot wrap back into the range of valid keys.
    let mutable lastKey = 0L

    let nextKey () =
        let key = Threading.Interlocked.Increment(&lastKey)
        if key > int64 Int32.MaxValue then invalidOp "Gpu/1 persistent texture keys exhausted"
        int key

    let free size =
        lock gate (fun () ->
            slots <- slots - 1
            bytes <- bytes - size)

    /// Reserve budget and a key for every size, or for none of them.
    let allocate (sizes: int64[]) =
        let total = Array.sum sizes
        lock gate (fun () ->
            if slots + sizes.Length > maxSlots || bytes + total > maxBytes then
                invalidOp "Gpu/1 persistent textures exceed 64 slots or 256 MiB"
            slots <- slots + sizes.Length
            bytes <- bytes + total)
        try sizes |> Array.map (fun _ -> nextKey ())
        with _ ->
            Array.iter free sizes
            reraise ()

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
    // The rest is for image mode only. Key is zero until first use as an
    // attachment. With a key and no Data, the contents are only on the GPU.
    mutable Key: int
    mutable Storage: StorageState
    mutable Image: ImageState
}

/// One resource of one submission.
type private Bound = {
    Id: uint32
    Resource: Resource
    Persistent: bool
    Upload: byte[]
}

let private createResource desc format size =
    { Desc = desc; Format = format; Size = size; Data = Array.empty
      Key = 0; Storage = StorageState.Absent; Image = ImageState.NotRendered }

/// A capability-backed VirGL device transport for RBT-OS Gpu/1. Color is
/// preserved across calls. Depth must be cleared on first use in each call:
/// the native protocol does not permit exporting depth or multiple targets.
/// Stencil is not preserved across calls either.
///
/// In image mode rendering never reads attachments back. A texture's first use as an
/// attachment moves it to persistent GPU storage. From then on color, depth and
/// stencil can be loaded, sampled or partly updated by any later call, and a submission
/// can render to several targets in turn, or to two at once. Downloading from a rendered 8-bit color
/// texture copies just that region on the GPU and reads the copy back. It keeps no
/// CPU pixels and changes neither the texture nor whether it can be exported.
/// ExportImage copies its color into a new image that later work cannot change.
/// RGBA16Float textures require image mode and render target usage. They have no
/// CPU transfers or export: draw them into an 8-bit target instead.
type Gpu1Transport private (imageMode: bool, readsImages: bool, submit: uint32[] -> uint32[] -> byte[][] -> int -> byte[] -> int, release: uint32 -> int) =
    let resources = Dictionary<uint32, Resource>()
    let objects = Dictionary<uint32, uint32[]>()
    let mutable fence = 0UL

    let storage (r: Resource) =
        if r.Data.Length = 0 then r.Data <- Array.zeroCreate r.Size
        r.Data

    let isGpuOnly (r: Resource) = r.Key <> 0 && r.Data.Length = 0

    /// Submit and check the status. Returns a ticket if image mode selects a
    /// resource with `index` and `readback` is empty, otherwise zero.
    let send (bindings: Bound[]) (commands: uint32[]) (index: int) (readback: byte[]) =
        let descriptors = Array.zeroCreate<uint32> (9 * bindings.Length)
        let mutable offset = 0u
        for i = 0 to bindings.Length - 1 do
            let b = bindings.[i]
            let d = b.Resource.Desc
            let pos = 9*i
            descriptors.[pos] <- b.Id
            descriptors.[pos+1] <- d.Target
            descriptors.[pos+2] <- b.Resource.Format
            descriptors.[pos+3] <- d.Bind
            descriptors.[pos+4] <- d.Width
            descriptors.[pos+5] <- d.Height
            descriptors.[pos+6] <- uint32 b.Resource.Size
            descriptors.[pos+7] <- if b.Persistent then uint32 (-b.Resource.Key) else offset
            descriptors.[pos+8] <- uint32 b.Upload.Length
            offset <- offset + uint32 b.Upload.Length
            if b.Persistent && b.Resource.Storage = StorageState.Absent then
                b.Resource.Storage <- StorageState.Unknown
        let status = submit descriptors commands (bindings |> Array.map (fun b -> b.Upload)) index readback
        if (if imageMode && index >= 0 && readback.Length = 0 then status <= 0 else status <> 0) then
            invalidOp ("Gpu/1 submit3d failed (" + string status + ")")
        for b in bindings do
            if b.Persistent then b.Resource.Storage <- StorageState.Present
        status

    /// Copy tightly packed pixels into a persistent texture. The protocol has
    /// no direct upload to one, so go through a texture that lasts one call.
    let copyInto id (r: Resource) x y width height (pixels: byte[]) =
        let staging =
            createResource { r.Desc with Bind = Pipe.BindSamplerView; Width = width; Height = height } r.Format pixels.Length
        let cb = VirglCommandBuffer()
        cb.ResourceCopyRegion(id, 0u, x, y, 0u, scratchId, 0u, 0u, 0u, 0u, width, height, 1u)
        let bindings =
            [| { Id = id; Resource = r; Persistent = true; Upload = Array.empty }
               { Id = scratchId; Resource = staging; Persistent = false; Upload = pixels } |]
        send bindings (cb.ToArray()) (-1) Array.empty |> ignore

    /// Copy a nonempty region of a persistent 8-bit color texture into a texture
    /// that lasts one call, and select that as the output. Fills `readback` with
    /// its tightly packed pixels or, if that is empty, returns an image ticket.
    let copyOut id (r: Resource) x y width height (readback: byte[]) =
        let output =
            createResource { r.Desc with Bind = Pipe.BindRenderTarget; Width = width; Height = height } r.Format (int (width * height * 4u))
        let cb = VirglCommandBuffer()
        cb.ResourceCopyRegion(scratchId, 0u, 0u, 0u, 0u, id, 0u, x, y, 0u, width, height, 1u)
        let bindings =
            [| { Id = id; Resource = r; Persistent = true; Upload = Array.empty }
               { Id = scratchId; Resource = output; Persistent = false; Upload = Array.empty } |]
        send bindings (cb.ToArray()) 1 readback

    let transfer upload id level x y z width height depth stride (data: byte[]) =
        let r = resources.[id]
        let d = r.Desc
        if isHalfFloat d.Format then invalidOp "Gpu/1 RGBA16Float textures cannot be uploaded or downloaded"
        let bpp = if d.Target = Pipe.Buffer then 1 else 4
        let row = int width * bpp
        if level <> 0u || z <> 0u || depth <> 1u || isDepth d.Format ||
           x > d.Width || width > d.Width - x || y > d.Height || height > d.Height - y ||
           stride < uint32 row || (height > 0u && uint64 (height - 1u) * uint64 stride + uint64 row > uint64 data.Length) then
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
                    let pixels = Array.zeroCreate<byte> size
                    for i = 0 to int height - 1 do
                        Buffer.BlockCopy(data, i * int stride, pixels, i * row, row)
                    copyInto id r x y width height pixels
                // Having passed the bounds check, data of this size has no padding.
                elif data.Length = size then copyOut id r x y width height data |> ignore
                else
                    let pixels = Array.zeroCreate<byte> size
                    copyOut id r x y width height pixels |> ignore
                    for i = 0 to int height - 1 do
                        Buffer.BlockCopy(pixels, i * row, data, i * int stride, row)
        else
            let backing = storage r
            for i = 0 to int height - 1 do
                let off = ((int y + i) * int d.Width + int x) * bpp
                let pos = i * int stride
                if upload then Buffer.BlockCopy(data, pos, backing, off, row)
                else Buffer.BlockCopy(backing, off, data, pos, row)

    let execute (words: uint32[]) =
        let packets = match decodeAndValidateStream words with Ok p -> p | Error e -> invalidArg "words" e
        let emitted = HashSet<uint32>()
        let ids = List<uint32>()
        let stream = List<uint32>()
        // Resources of the bound color attachments: one, or in image mode up to two.
        let mutable colors = Array.empty<uint32>
        let mutable depth = 0u
        let cleared = HashSet<uint32>()
        // Textures used so far, and those whose first use was a color clear,
        // which makes their earlier contents irrelevant.
        let touched = HashSet<uint32>()
        let discarded = HashSet<uint32>()
        // Image mode only: every color and depth attachment.
        let attachments = HashSet<uint32>()
        // Report these violations after decoding the whole stream, so its
        // object creations and destructions still match the device's handles.
        let unsupported = List<string>()
        let resource id =
            if id <> 0u && not (ids.Contains id) then ids.Add id
        let bind handle =
            if handle <> 0u && emitted.Add handle then
                let packet = objects.[handle]
                let kind = int (packet.[0] >>> 8) &&& 255
                if kind = ObjectType.Surface || kind = ObjectType.SamplerView then
                    resource packet.[2]
                    // Sampler views keep their target in the format's high byte.
                    match resources.TryGetValue packet.[2] with
                    | true, r when isHalfFloat (packet.[3] &&& 0xFFFFFFu) <> isHalfFloat r.Desc.Format ->
                        unsupported.Add "Gpu/1 cannot reinterpret a texture as or from RGBA16Float"
                    | _ -> ()
                stream.AddRange packet
        // Each pipeline owns four handles, but many pipelines share identical
        // state. Reuse those immutable objects within this one-shot context so
        // combinations of cull/depth modes don't exhaust its 128 object slots.
        let states = List<uint32[]>()
        let bindState handle =
            if handle = 0u || emitted.Contains handle then handle
            else
                let packet = objects.[handle]
                let mutable i = 0
                let mutable shared = 0u
                while i < states.Count && shared = 0u do
                    let other = states.[i]
                    if packet.[0] = other.[0] && packet.AsSpan(2).SequenceEqual(other.AsSpan(2)) then
                        shared <- other.[1]
                    i <- i + 1
                if shared <> 0u then shared
                else
                    states.Add packet
                    bind handle
                    handle
        for p in packets do
            let at i = words.[p.Offset + i]
            if p.Cmd = ContextCmd.CreateObject then
                if p.ObjType = ObjectType.Shader && (at 2 > Pipe.ShaderFragment || at 3 &&& 0x80000000u <> 0u) then
                    invalidOp "Gpu/1 requires single-packet vertex and fragment shaders"
                objects.Add(at 1, words.[p.Offset .. p.Offset + p.PayloadLen])
            elif p.Cmd = ContextCmd.DestroyObject then
                objects.Remove(at 1) |> ignore
            elif p.Cmd = ContextCmd.BindObject then
                let handle = bindState (at 1)
                stream.Add(at 0)
                stream.Add handle
            else
                match p.Cmd with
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
                    if count > 1 && (Array.distinct targets).Length <> count then
                        unsupported.Add "Gpu/1 color attachments must be distinct textures"
                    colors <- targets
                    if imageMode then
                        for id in Array.append colors [| depth |] do
                            if id <> 0u then
                                attachments.Add id |> ignore
                                if resources.[id].Desc.Bind &&& (Pipe.BindRenderTarget ||| Pipe.BindDepthStencil) = 0u then
                                    unsupported.Add "Gpu/1 image mode requires render attachment usage"
                | c when c = ContextCmd.Clear ->
                    if at 1 &&& Pipe.ClearDepth <> 0u then cleared.Add depth |> ignore
                    for i in 0 .. colors.Length - 1 do
                        if at 1 &&& (Pipe.ClearColor0 <<< i) <> 0u && touched.Add colors.[i] then
                            discarded.Add colors.[i] |> ignore
                | c when c = ContextCmd.DrawVbo ->
                    if not imageMode && depth <> 0u && not (cleared.Contains depth) then
                        invalidOp "Gpu/1 requires a depth clear before drawing"
                    for id in colors do touched.Add id |> ignore
                | c when c = ContextCmd.SetVertexBuffers ->
                    for i in 3 .. 3 .. p.PayloadLen do resource (at i)
                | c when c = ContextCmd.SetIndexBuffer -> resource (at 1)
                | c when c = ContextCmd.SetUniformBuffer -> resource (at 5)
                | c when c = ContextCmd.SetSamplerViews || c = ContextCmd.BindSamplerStates ->
                    for i = 3 to p.PayloadLen do
                        bind (at i)
                        if imageMode && c = ContextCmd.SetSamplerViews && at i <> 0u then
                            let id = objects.[at i].[2]
                            let r = resources.[id]
                            // A later clear must not discard what this reads.
                            touched.Add id |> ignore
                            // VirglDevice sets views for every draw that samples,
                            // so views left over from another pass don't matter.
                            if Array.contains id colors || id = depth then
                                unsupported.Add "Gpu/1 image mode cannot sample a bound attachment"
                            elif r.Key = 0 && r.Data.Length = 0 && not (attachments.Contains id) then
                                unsupported.Add "Gpu/1 image mode cannot sample a texture that was never uploaded or rendered"
                | c when c = ContextCmd.Blit || c = ContextCmd.ResourceCopyRegion || c = ContextCmd.ResourceInlineWrite ->
                    invalidOp "Gpu/1 does not preserve arbitrary resource writes across contexts"
                | _ -> ()
                for i = 0 to p.PayloadLen do stream.Add(at i)
        if stream.Count > 0 then
            if colors.Length = 0 || ids.Count > 16 || emitted.Count > 128 || stream.Count > 16376 then
                invalidOp "Gpu/1 submission exceeds native limits or lacks a color target"
            if unsupported.Count > 0 then invalidOp unsupported.[0]
            let target = colors.[0] // Only used outside image mode, where it is the only one.
            let bindings =
                [| for id in ids do
                       let r = resources.[id]
                       let persistent = attachments.Contains id || isGpuOnly r
                       let upload =
                           if persistent || (not imageMode && id = target && discarded.Contains id) then Array.empty
                           else r.Data
                       { Id = id; Resource = r; Persistent = persistent; Upload = upload } |]
            // Check every size before allocating anything for this submission.
            let mutable backing = 0L
            for b in bindings do
                if b.Resource.Desc.Target = Pipe.Buffer && b.Resource.Size > maxBufferBytes then
                    invalidOp "Gpu/1 vertex, index or constant buffer exceeds 4 MiB"
                if b.Upload.Length > 0 || (not imageMode && b.Id = target) then
                    backing <- backing + pageAlign b.Resource.Size
            if backing > maxUploadBytes then invalidOp "Gpu/1 submission exceeds 64 MiB of transfers"
            if imageMode then
                let fresh =
                    attachments |> Seq.map (fun id -> resources.[id]) |> Seq.filter (fun r -> r.Key = 0) |> Array.ofSeq
                if fresh.Length > 0 then
                    let keys = Persistent.allocate (fresh |> Array.map (fun r -> pageAlign r.Size))
                    Array.iter2 (fun (r: Resource) key -> r.Key <- key) fresh keys
                for id in attachments do
                    let r = resources.[id]
                    // A failed submission leaves the target's contents undefined.
                    r.Image <- ImageState.NotRendered
                    if r.Data.Length > 0 && not (discarded.Contains id) then
                        copyInto id r 0u 0u r.Desc.Width r.Desc.Height r.Data
                        r.Data <- Array.empty
                send bindings (stream.ToArray()) (-1) Array.empty |> ignore
                for id in attachments do
                    let r = resources.[id]
                    r.Data <- Array.empty
                    if not (isDepth r.Desc.Format) then r.Image <- ImageState.Ready
            else
                send bindings (stream.ToArray()) (ids.IndexOf target) (storage resources.[target]) |> ignore
        fence <- fence + 1UL
        fence

    new(submit: Gpu1Submit) =
        Gpu1Transport(false, false, (fun descriptors commands uploads index readback ->
            submit.Invoke(descriptors, commands, uploads, index, readback)
            0), (fun _ -> 0))

    /// Image mode over an injected submission and release; see ExportImage.
    /// Rendered textures cannot be downloaded.
    new(submit: Gpu1SubmitImage, release: Gpu1ReleaseTexture) =
        Gpu1Transport(true, false, (fun descriptors commands uploads index _ ->
            submit.Invoke(descriptors, commands, uploads, index)), (fun key -> release.Invoke key))

    /// As above, but downloads of rendered textures go through `read`.
    new(submit: Gpu1SubmitImage, read: Gpu1Submit, release: Gpu1ReleaseTexture) =
        Gpu1Transport(true, true, (fun descriptors commands uploads index (readback: byte[]) ->
            if readback.Length > 0 then
                read.Invoke(descriptors, commands, uploads, index, readback)
                0
            else submit.Invoke(descriptors, commands, uploads, index)), (fun key -> release.Invoke key))

    /// `imageMode = true` reads rendered textures back only when they are
    /// downloaded; see ExportImage.
    new(cap: uint64, imageMode: bool) = Gpu1Transport(imageMode, imageMode, Pal.submit cap, Pal.release cap)

    new(cap: uint64) = Gpu1Transport(cap, false)

    interface IVirglImageTransport with
        /// Copies the texture on the GPU into a new image retained by the driver.
        /// Rendering can continue into the texture without affecting the image.
        member _.ExportImage id =
            if not imageMode then invalidOp "Gpu/1 image export requires image mode"
            let r =
                match resources.TryGetValue id with
                | true, r when isHalfFloat r.Desc.Format -> invalidOp "Gpu/1 cannot export RGBA16Float images"
                | true, r when r.Image = ImageState.Exported -> invalidOp "Gpu/1 image was already exported"
                | true, r when r.Image = ImageState.Ready -> r
                | _ -> invalidOp "Gpu/1 texture has no rendered image"
            let ticket = copyOut id r 0u 0u r.Desc.Width r.Desc.Height Array.empty
            r.Image <- ImageState.Exported
            ticket

    interface IVirglTransport with
        member _.DeviceName = "RBT-OS Gpu/1"
        member _.CreateResource(id, d) =
            if id = 0u || id >= scratchId then invalidArg "id" "Gpu/1 resource ID out of range"
            if d.LastLevel <> 0u || d.ArraySize <> 1u || d.Depth <> 1u || d.NrSamples <> 0u || d.Width = 0u || d.Height = 0u then
                invalidArg "d" "Gpu/1 requires a single, non-multisampled level"
            let format, size =
                if d.Target = Pipe.Buffer && d.Format = Pipe.FmtR8Unorm && d.Height = 1u && d.Width <= uint32 Array.MaxLength then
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
                else invalidArg "d" "Unsupported Gpu/1 resource"
            // Buffers over the submission limit are allowed: they may only be
            // copied, which stays on the CPU.
            resources.Add(id, createResource d format size)
        /// On failure the resource stays, and still counts against the budget,
        /// so the caller can retry.
        member _.DestroyResource id =
            match resources.TryGetValue id with
            | true, r ->
                if r.Key <> 0 then
                    if r.Storage <> StorageState.Absent then
                        let status = release (uint32 r.Key)
                        // The driver may never have created storage whose first
                        // use failed; -3 (RENDER_ERR_BAD_HANDLE) then is success.
                        if status <> 0 && not (r.Storage = StorageState.Unknown && status = -3) then
                            invalidOp ("Gpu/1 texture release failed (" + string status + ")")
                    Persistent.free (pageAlign r.Size)
                resources.Remove id |> ignore
            | _ -> ()
        member _.UploadResource(id, level, x, y, z, w, h, d, stride, data) = transfer true id level x y z w h d stride data
        member _.DownloadResource(id, level, x, y, z, w, h, d, stride, data) = transfer false id level x y z w h d stride data
        member _.Submit3d words = execute words
        member _.WaitFence(value, _) = value <= fence
