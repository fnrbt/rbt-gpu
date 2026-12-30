// Image-mode Gpu1Transport residency, eviction and copies, and the clears required
// outside image mode, observed at the Gpu/1 boundary.
// Requires Rbt.Gpu.Core (Debug). No driver, renderer or VM required.
// dotnet fsi --exec tests/VirglGpu1.fsx
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#load "../src/Backends/Virgl.fs"
#load "../src/Backends/VirglDevice.fs"
#load "../src/Backends/VirglGpu1.fs"

open System
open System.Collections.Generic
open Gpu.Virgl
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1

/// Distinguishes a failed assertion from an operation the transport rejects.
exception TestFailed of string
let check label ok = if not ok then raise (TestFailed label)
let same label expected actual =
    if expected <> actual then raise (TestFailed(sprintf "%s: expected %A, got %A" label expected actual))
let rejects label action =
    let rejected = try action (); false with TestFailed _ -> reraise () | _ -> true
    check (label + " was accepted") rejected
/// Runs something the contract allows the transport to reject.
let attempt action = try action () with TestFailed _ -> reraise () | _ -> ()

let rgba, bgra = Pipe.FmtR8G8B8A8Unorm, Pipe.FmtB8G8R8A8Unorm
let target, sampled = Pipe.BindRenderTarget, Pipe.BindSamplerView
let bytes width height seed = Array.init (4 * width * height) (fun i -> byte (seed + i))

let stream build =
    let cb = VirglCommandBuffer()
    build cb
    cb.ToArray()
let surface id = 1000u + id
let view id = 2000u + id
let drawWords attachment (textures: uint32 list) =
    stream (fun cb ->
        cb.SetFramebufferState(0u, [| surface attachment |])
        cb.SetSamplerViews(Pipe.ShaderFragment, 0u, textures |> List.map view |> Array.ofList)
        cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, false, 1u, 0, 0u, 0u, 2u))
let copyWords dst dx dy src sx sy w h =
    stream (fun cb -> cb.ResourceCopyRegion(dst, 0u, dx, dy, 0u, src, 0u, sx, sy, 0u, w, h, 1u))
let blitWords mask filter (dst, dstFormat, dw, dh) (src, srcFormat, sw, sh) =
    stream (fun cb ->
        cb.Blit(mask, filter, false, 0u, 0u, dw, dh, dst, 0u, dstFormat, 0u, 0u, 0u, dw, dh, 1u,
                src, 0u, srcFormat, 0u, 0u, 0u, sw, sh, 1u))
/// Draws to attachment 1. Describes vertex buffers, uniform and index buffer in that order; 0 is none.
let bufferWords vertices uniform index =
    stream (fun cb ->
        cb.SetFramebufferState(0u, [| surface 1u |])
        cb.SetVertexBuffers [| for id in vertices -> (16u, 0u, id) |]
        if uniform <> 0u then cb.SetUniformBuffer(Pipe.ShaderVertex, 1u, 0u, 16u, uniform)
        if index <> 0u then cb.SetIndexBuffer(Some(index, 2u, 0u))
        cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, (index <> 0u), 1u, 0, 0u, 0u, 2u))

type Call = { Descriptors: uint32[][]; Commands: uint32[]; Uploads: byte[][]; Index: int }

let packets commands =
    match decodeAndValidateStream commands with
    | Ok packets -> packets
    | Error e -> raise (TestFailed e)

/// Descriptors per submission, without and with geometry leases.
let legacyLimit, scopedLimit = 16, 24
/// All but persistent textures: leased buffers count as well.
let transientCount call =
    call.Descriptors |> Array.filter (fun d -> d.[1] = Pipe.Buffer || int d.[7] >= 0) |> Array.length

/// Checks one submission against the native limits, and that its commands use
/// exactly the resources it describes and only copy between valid regions.
let checkNative descriptorLimit (call: Call) =
    let pages = call.Uploads |> Array.sumBy (fun upload -> (int64 upload.Length + 4095L) / 4096L)
    check "native limits" (call.Descriptors.Length <= descriptorLimit && call.Commands.Length <= 16376 && pages <= 16384L)
    check "native limit of transient descriptors" (transientCount call <= 16)
    let ids = call.Descriptors |> Array.map (fun d -> d.[0])
    check "resource IDs are positive" (ids |> Array.forall (fun id -> int id > 0))
    same "distinct resource IDs" ids.Length (Array.distinct ids).Length
    for d, upload in Array.zip call.Descriptors call.Uploads do
        if d.[1] = Pipe.TextureCube then
            // By key it uploads nothing itself. Without one it carries all six faces.
            let size = 24u * d.[4] * d.[4]
            let uploaded = if int d.[7] < 0 then 0u else size
            same "cube bind, height, size and upload" [| sampled; d.[4]; size; uploaded |] [| d.[3]; d.[5]; d.[6]; d.[8] |]
            same "cube upload bytes" (int uploaded) upload.Length
            check "cube format" (d.[2] = 1u || d.[2] = 2u)
    let used = HashSet<uint32>()
    for p in packets call.Commands do
        let at i = call.Commands.[p.Offset + i]
        if p.Cmd = ContextCmd.CreateObject && (p.ObjType = ObjectType.Surface || p.ObjType = ObjectType.SamplerView) then
            used.Add(at 2) |> ignore
            let isCube = call.Descriptors |> Array.exists (fun d -> d.[0] = at 2 && d.[1] = Pipe.TextureCube)
            if p.ObjType = ObjectType.Surface then check "cube is never an attachment" (not isCube)
            else same "cube views are of cubes" isCube (at 3 >>> 24 = Pipe.TextureCube)
        elif p.Cmd = ContextCmd.SetVertexBuffers then
            for i in 3 .. 3 .. p.PayloadLen do used.Add(at i) |> ignore
        elif p.Cmd = ContextCmd.SetIndexBuffer then used.Add(at 1) |> ignore
        elif p.Cmd = ContextCmd.SetUniformBuffer then used.Add(at 5) |> ignore
        elif p.Cmd = ContextCmd.ResourceCopyRegion then
            let side id x y =
                used.Add id |> ignore
                match Array.tryFindIndex ((=) id) ids with
                | Some i ->
                    let d = call.Descriptors.[i]
                    check "copy inside the texture"
                        (uint64 x + uint64 (at 11) <= uint64 d.[4] && uint64 y + uint64 (at 12) <= uint64 d.[5])
                    d, call.Uploads.[i].Length
                | None -> raise (TestFailed(sprintf "copy uses resource %d without a descriptor" id))
            let dst, _ = side (at 1) (at 3) (at 4)
            let src, uploaded = side (at 6) (at 8) (at 9)
            check "copy is not empty" (at 11 > 0u && at 12 > 0u)
            same "copy levels, source layer and depth" [| 0u; 0u; 0u; 1u |] [| at 2; at 7; at 10; at 13 |]
            check "copy between distinct textures" (at 1 <> at 6)
            same "copy format" dst.[2] src.[2]
            same "copy source target" Pipe.Texture2D src.[1]
            if dst.[1] = Pipe.TextureCube then
                check "copy only into a persistent cube" (int dst.[7] < 0)
                check "copy into one of six faces" (at 5 < 6u)
                check "cube copy source is transient" (int src.[7] >= 0)
                same "cube copy source is tight" [| 0u; 0u; at 11; at 12; 4u * at 11 * at 12 |] [| at 8; at 9; src.[4]; src.[5]; src.[6] |]
            else
                same "copy destination target and layer" (Pipe.Texture2D, 0u) (dst.[1], at 5)
                check "copy destination is a render target" (dst.[3] &&& target <> 0u)
            check "copy source has contents" (int src.[7] < 0 || uploaded = int src.[6])
    same "resources used" (set ids) (set used)

let cubeDesc size format =
    { Target = Pipe.TextureCube; Format = format; Bind = sampled; Width = size; Height = size
      Depth = 1u; ArraySize = 6u; LastLevel = 0u; NrSamples = 0u; Flags = 0u }

/// Every key any transport has used. None may appear again after its release.
let allKeys = HashSet<uint32>()

/// Records one transport's submissions and checks the native key contract on each.
type Host(geometryLeases: bool) =
    let buffers = HashSet<uint32>()
    let filledLeases = HashSet<uint32>()
    let calls = List<Call>()
    let released = List<uint32>()
    let owned = Dictionary<uint32, uint32[]>()
    let live = HashSet<uint32>()
    let submitFailures = Queue<int>()
    let releaseFailures = Queue<int>()
    let duringSubmit = Queue<unit -> unit>()
    let submit = Gpu1SubmitImage(fun words commands uploads index ->
        same "descriptor words" (9 * uploads.Length) words.Length
        let descriptors = Array.chunkBySize 9 words
        let mutable offset = 0
        for i = 0 to uploads.Length - 1 do
            let d, size = descriptors.[i], uploads.[i].Length
            same "descriptor upload size" (int d.[8]) size
            if int d.[7] < 0 then
                let key = uint32 (-(int d.[7]))
                let isLease = d.[1] = Pipe.Buffer
                if isLease then
                    // All of it until a submission succeeds, then nothing.
                    same "lease descriptor" [| 3u; Pipe.BindVertexBuffer; d.[6]; 1u |] d.[2..5]
                    same "lease upload size" (if filledLeases.Contains key then 0 else int d.[6]) size
                    offset <- offset + size
                else same "persistent upload size" 0 size
                match owned.TryGetValue key with
                | true, first when isLease -> same "descriptor of a live lease" first.[..7] d.[..7]
                | true, first -> same "descriptor of a live key" first d
                | _ ->
                    check "key was released or belongs to another transport" (allKeys.Add key)
                    owned.Add(key, d)
            else
                same "upload offset" offset (int d.[7])
                offset <- offset + size
        let call = { Descriptors = descriptors; Commands = Array.copy commands; Uploads = Array.map Array.copy uploads; Index = index }
        checkNative (if geometryLeases then scopedLimit else legacyLimit) call
        calls.Add call
        if duringSubmit.Count > 0 then
            let action = duringSubmit.Dequeue()
            action ()
        let status = if submitFailures.Count > 0 then submitFailures.Dequeue() elif index >= 0 then 1 else 0
        if status >= 0 then
            for d in descriptors do
                if d.[1] = Pipe.Buffer && int d.[7] < 0 then filledLeases.Add(uint32 (-(int d.[7]))) |> ignore
        status)
    let release = Gpu1ReleaseTexture(fun key ->
        check "released a key this transport does not hold" (owned.ContainsKey key)
        let status = if releaseFailures.Count > 0 then releaseFailures.Dequeue() else 0
        if status = 0 || status = -3 then // -3: the driver has no such key
            owned.Remove key |> ignore
            released.Add key
        status)
    let gpu =
        if geometryLeases then
            let read = Gpu1Submit(fun _ _ _ _ _ -> raise (TestFailed "unexpected readback"))
            Gpu1Transport(submit, read, release, true)
        else Gpu1Transport(submit, release)
    let transport = gpu :> IVirglTransport

    new() = Host(false)
    member _.Released = released.ToArray()
    member _.FailSubmit status = submitFailures.Enqueue status
    member _.FailRelease status = releaseFailures.Enqueue status
    /// Runs `action` inside the next native submission.
    member _.DuringSubmit(action: unit -> unit) = duringSubmit.Enqueue action
    member _.Take() =
        let taken = calls.ToArray()
        calls.Clear()
        taken
    member h.Quiet label = same (label + " submissions") 0 (h.Take().Length)
    member _.Submit words = transport.Submit3d words |> ignore
    member h.RejectsEarly(label, words) =
        rejects label (fun () -> h.Submit words)
        h.Quiet label
    member h.Create(id, width, height, format, bind) =
        transport.CreateResource(id, { Target = Pipe.Texture2D; Format = format; Bind = bind; Width = width; Height = height
                                       Depth = 1u; ArraySize = 1u; LastLevel = 0u; NrSamples = 0u; Flags = 0u })
        live.Add id |> ignore
        h.Submit(stream (fun cb ->
            cb.CreateSurface(surface id, id, format, 0u, 0u, 0u)
            cb.CreateSamplerView(view id, id, format, Pipe.Texture2D, 0u, 0u, 0u, 0u, Pipe.SwizzleIdentityRgba)))
    member _.Transport = transport
    /// Unlike Create, makes no surface: cubes are only sampled.
    member h.CreateCube(id, size, format) =
        transport.CreateResource(id, cubeDesc size format)
        live.Add id |> ignore
        h.Submit(stream (fun cb ->
            cb.CreateSamplerView(view id, id, format, Pipe.TextureCube, 0u, 5u, 0u, 0u, Pipe.SwizzleIdentityRgba)))
    member _.CreateBuffer(id, size, bind) =
        transport.CreateResource(id, { Target = Pipe.Buffer; Format = Pipe.FmtR8Unorm; Bind = bind; Width = size; Height = 1u
                                       Depth = 1u; ArraySize = 1u; LastLevel = 0u; NrSamples = 0u; Flags = 0u })
        live.Add id |> ignore
        buffers.Add id |> ignore
    member _.Mark id = (transport :?> IVirglGeometryTransport).MarkGeometry id
    member h.UploadBuffer(id, offset, data: byte[]) =
        let size = uint32 data.Length
        h.Upload(id, offset, 0u, size, 1u, size, data)
    /// Creates, marks and fills a geometry buffer, as VirglDevice does.
    member h.Geometry(id, data: byte[]) =
        h.CreateBuffer(id, uint32 data.Length, Pipe.BindVertexBuffer)
        h.Mark id
        h.UploadBuffer(id, 0u, data)
    member h.DrawBuffers(vertices, uniform, index) =
        h.Submit(bufferWords vertices uniform index)
        h.Take()
    member h.Destroy id =
        transport.DestroyResource id
        live.Remove id |> ignore
        if not (buffers.Remove id) then
            h.Submit(stream (fun cb ->
                cb.DestroyObject(ObjectType.Surface, surface id)
                cb.DestroyObject(ObjectType.SamplerView, view id)))
    member _.Upload(id, x, y, w, h, stride, data) = transport.UploadResource(id, 0u, x, y, 0u, w, h, 1u, stride, data)
    member _.Download(id, w: uint32, h: uint32) =
        let data = Array.zeroCreate<byte> (int (4u * w * h))
        transport.DownloadResource(id, 0u, 0u, 0u, 0u, w, h, 1u, 4u * w, data)
        data
    member h.Draw(attachment, textures) =
        h.Submit(drawWords attachment textures)
        h.Take()
    member h.Export id =
        let ticket = (gpu :> IVirglImageTransport).ExportImage id
        check "ticket is positive" (ticket > 0)
        h.Take()
    member h.Close() =
        same "actions that never ran" 0 duringSubmit.Count
        for id in Array.ofSeq live do h.Destroy id
        same "unreleased keys" 0 owned.Count

let find id call =
    match call.Descriptors |> Array.tryFindIndex (fun d -> d.[0] = id) with
    | Some i -> call.Descriptors.[i], call.Uploads.[i]
    | None -> raise (TestFailed(sprintf "resource %d is missing from the submission" id))
let keyOf id call =
    let d, _ = find id call
    check (sprintf "resource %d is persistent" id) (int d.[7] < 0)
    -(int d.[7])
let isDraw call = packets call.Commands |> List.exists (fun p -> p.Cmd = ContextCmd.DrawVbo)

/// One draw that binds `id` by key and transfers nothing. Returns the key.
let warm label id (calls: Call[]) =
    same (label + " submissions") 1 calls.Length
    check (label + " draws") (isDraw calls.[0])
    same (label + " image") -1 calls.[0].Index
    same (label + " uploaded bytes") 0 (calls.[0].Uploads |> Array.sumBy Array.length)
    keyOf id calls.[0]
/// The call copies exactly these pixels into these layers and regions, each from its
/// own scratch texture, before it samples or draws anything. All else it uploads is
/// `others` bytes. Returns the keys.
let layersBeside others label (fills: (uint32 * uint32 * (uint32 * uint32 * uint32 * uint32) * byte[]) list) call =
    let isCopy (p: DecodedCommand) = p.Cmd = ContextCmd.ResourceCopyRegion
    let all = packets call.Commands
    let copies = all |> List.takeWhile (fun p -> p.Cmd <> ContextCmd.SetSamplerViews && p.Cmd <> ContextCmd.DrawVbo) |> List.filter isCopy
    same (label + " copies") fills.Length (all |> List.filter isCopy |> List.length)
    same (label + " copies before first use") fills.Length copies.Length
    same (label + " image") -1 call.Index
    same (label + " uploaded bytes") (others + (fills |> List.sumBy (fun (_, _, _, pixels) -> pixels.Length))) (call.Uploads |> Array.sumBy Array.length)
    let sources = copies |> List.map (fun p -> call.Commands.[p.Offset + 6])
    same (label + " scratch textures") fills.Length (List.distinct sources).Length
    [ for id, z, (x, y, w, h), pixels in fills do
        match copies |> List.tryFind (fun p -> call.Commands.[p.Offset + 1] = id && call.Commands.[p.Offset + 5] = z) with
        | None -> raise (TestFailed(sprintf "%s: no copy into resource %d layer %d" label id z))
        | Some p ->
            let source = call.Commands.[p.Offset + 6]
            let expected = stream (fun cb -> cb.ResourceCopyRegion(id, 0u, x, y, z, source, 0u, 0u, 0u, 0u, w, h, 1u))
            same (label + " copy") expected call.Commands.[p.Offset .. p.Offset + p.PayloadLen]
            let d, upload = find source call
            check (label + " scratch has no key") (int d.[7] >= 0)
            same (label + " scratch size") (w, h) (d.[4], d.[5])
            same (label + " pixels") pixels upload
            yield keyOf id call ]
/// As above, for 2D textures.
let copiedBeside others label fills call =
    layersBeside others label (fills |> List.map (fun (id, region, pixels) -> id, 0u, region, pixels)) call
/// As above, with no other uploads.
let copied label fills call = copiedBeside 0 label fills call
/// One draw that first makes all of these copies itself. Returns the keys.
let fused label fills (calls: Call[]) =
    same (label + " submissions") 1 calls.Length
    check (label + " draws") (isDraw calls.[0])
    copied label fills calls.[0]
let filled label id region pixels calls = fused label [ id, region, pixels ] calls |> List.exactlyOne
/// One submission that only copies, then a warm draw. Returns the key.
let separate label id region pixels (calls: Call[]) =
    same (label + " submissions") 2 calls.Length
    check (label + " copies before drawing") (not (isDraw calls.[0]))
    let key = copied label [ id, region, pixels ] calls.[0] |> List.exactlyOne
    same (label + " key") key (warm label id [| calls.[1] |])
    key
/// A texture becoming an attachment may be filled either way.
let promoted label id region pixels (calls: Call[]) =
    (if calls.Length = 1 then filled else separate) label id region pixels calls
/// One draw that carries all of `id` with it, without a key.
let transient label id (pixels: byte[]) (calls: Call[]) =
    same (label + " submissions") 1 calls.Length
    let d, upload = find id calls.[0]
    check (label + " has no key") (int d.[7] >= 0)
    same (label + " pixels") pixels upload

/// One draw that binds `id` by lease and sends exactly `upload` for it. Returns the key.
let leased label id (upload: byte[]) (calls: Call[]) =
    same (label + " submissions") 1 calls.Length
    same (label + " bytes") upload (snd (find id calls.[0]))
    keyOf id calls.[0]

let testOn (host: Host) name body =
    body host
    host.Close()
    printfn "PASS %s" name
let test name body = testOn (Host()) name body

for name, format, code in [ "RGBA8", rgba, 2u; "BGRA8", bgra, 1u ] do
    test (name + " texture stays resident and CPU readable") (fun h ->
        h.Create(1u, 4u, 4u, rgba, target)
        h.Create(2u, 3u, 2u, format, sampled)
        let pixels = bytes 3 2 7
        let callers = Array.copy pixels
        h.Upload(2u, 0u, 0u, 3u, 2u, 12u, callers)
        Array.Fill(callers, 0uy)
        h.Quiet "upload"
        let first = h.Draw(1u, [ 2u ])
        let key = filled "first use" 2u (0u, 0u, 3u, 2u) pixels first
        same "wire descriptor" [| 2u; Pipe.Texture2D; code; sampled ||| target; 3u; 2u; 24u; uint32 -key; 0u |] (fst (find 2u first.[0]))
        same "second use key" key (warm "second use" 2u (h.Draw(1u, [ 2u ])))
        let read = h.Download(2u, 3u, 2u)
        same "download" pixels read
        Array.Fill(read, 0uy)
        same "download after the caller's write" pixels (h.Download(2u, 3u, 2u))
        h.Quiet "download"
        h.RejectsEarly("sampler-only attachment", drawWords 2u []))

test "Writes upload only the dirty rectangle, before the next valid draw" (fun h ->
    h.Create(1u, 4u, 4u, rgba, target)
    h.Create(2u, 4u, 4u, rgba, sampled)
    h.Create(3u, 4u, 4u, rgba, sampled) // never uploaded
    let image = bytes 4 4 0
    h.Upload(2u, 0u, 0u, 4u, 4u, 16u, image)
    let key = filled "first use" 2u (0u, 0u, 4u, 4u) image (h.Draw(1u, [ 2u ]))
    let padded = Array.init 24 (fun i -> if i % 12 < 8 then byte (100 + i) else 0xEEuy)
    let tight = Array.append padded.[0..7] padded.[12..19]
    h.Upload(2u, 1u, 1u, 2u, 2u, 12u, padded)
    Buffer.BlockCopy(tight, 0, image, 20, 8)
    Buffer.BlockCopy(tight, 8, image, 36, 8)
    h.Quiet "partial write"
    same "patched download" image (h.Download(2u, 4u, 4u))

    let valid = drawWords 1u [ 2u ]
    h.RejectsEarly("truncated stream", Array.truncate (valid.Length - 1) valid)
    let inlineWrite = stream (fun cb -> cb.ResourceInlineWrite(2u, 0u, 0u, 4u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, bytes 1 1 0))
    h.RejectsEarly("inline write", Array.append valid inlineWrite)
    h.RejectsEarly("sampling an undefined texture", drawWords 1u [ 2u; 3u ])
    h.RejectsEarly("sampling the bound attachment", drawWords 1u [ 2u; 1u ])

    h.FailSubmit -5
    rejects "failed partial copy" (fun () -> h.Submit valid)
    same "failed partial key" key (filled "failed partial copy" 2u (1u, 1u, 2u, 2u) tight (h.Take()))
    let last = bytes 1 1 200 // Written between the failure and the retry.
    h.Upload(2u, 2u, 2u, 1u, 1u, 4u, last)
    same "partial key" key (filled "partial retry" 2u (1u, 1u, 2u, 2u) (Array.append tight.[0..11] last) (h.Draw(1u, [ 2u ])))
    same "clean key" key (warm "clean" 2u (h.Draw(1u, [ 2u ])))

    let replacement = bytes 4 4 50
    h.Upload(2u, 1u, 1u, 2u, 2u, 12u, padded)
    h.Upload(2u, 0u, 0u, 4u, 4u, 16u, replacement)
    same "replacement key" key (filled "replacement" 2u (0u, 0u, 4u, 4u) replacement (h.Draw(1u, [ 2u ]))))

test "Sampler copies join the draw while they fit the native limits" (fun h ->
    let whole, corner = (0u, 0u, 2u, 2u), (1u, 1u, 1u, 1u)
    let pixels id = bytes 2 2 (int id)
    h.Create(1u, 2u, 2u, rgba, target)
    for id in 2u .. 16u do
        h.Create(id, 2u, 2u, rgba, sampled)
        h.Upload(id, 0u, 0u, 2u, 2u, 8u, pixels id)
    let cold ids = fused "cold" [ for id in ids -> id, whole, pixels id ] (h.Draw(1u, ids))
    let keys = List.concat [ cold [ 2u .. 8u ]; cold [ 9u .. 15u ]; cold [ 16u ] ]
    same "distinct keys" 15 (List.distinct keys).Length
    let key = keys.Head
    let dirty seed =
        let texel = bytes 1 1 seed
        h.Upload(2u, 1u, 1u, 1u, 1u, 4u, texel)
        texel

    // The scratch texture is the 16th resource, then it would be the 17th.
    same "16 with scratch key" key (filled "16 with scratch" 2u corner (dirty 100) (h.Draw(1u, [ 2u .. 15u ])))
    let full = drawWords 1u [ 2u .. 16u ]
    let texel = dirty 110
    h.FailSubmit -5
    rejects "failed separate copy" (fun () -> h.Submit full)
    let failed = h.Take()
    same "failed separate copy submissions" 1 failed.Length
    same "failed separate copy key" [ key ] (copied "failed separate copy" [ 2u, corner, texel ] failed.[0])
    h.Submit full
    same "16 without scratch key" key (separate "16 without scratch" 2u corner texel (h.Take()))

    // The longest such stream with room for the copy, then one more draw.
    let short = h.Draw(1u, [ 2u ])
    same "short key" key (warm "short" 2u short)
    let single = drawWords 1u [ 2u ]
    let draw = stream (fun cb -> cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, false, 1u, 0, 0u, 0u, 2u))
    let copyLength = (copyWords 2u 1u 1u 3u 0u 0u 1u 1u).Length
    let room = (16376 - copyLength - short.[0].Commands.Length) / draw.Length
    for label, extra, expect in [ "long", room, filled; "too long", room + 1, separate ] do
        let texel = dirty (120 + extra - room)
        h.Submit(Array.append single (Array.concat (Array.replicate extra draw)))
        same (label + " key") key (expect label 2u corner texel (h.Take())))

test "Rendering into a resident texture keeps its contents and key" (fun h ->
    h.Create(1u, 2u, 2u, rgba, target)
    for id in [ 2u; 3u; 4u ] do h.Create(id, 2u, 2u, rgba, sampled ||| target)
    let sample id seed =
        h.Upload(id, 0u, 0u, 2u, 2u, 8u, bytes 2 2 seed)
        filled "sample" id (0u, 0u, 2u, 2u) (bytes 2 2 seed) (h.Draw(1u, [ id ]))
    let clean, dirty, both = sample 2u 0, sample 3u 20, sample 4u 30
    rejects "exporting an uploaded texture" (fun () -> h.Export 2u |> ignore)
    h.Quiet "rejected export"
    same "clean promotion key" clean (warm "clean promotion" 2u (h.Draw(2u, [])))
    h.Upload(3u, 0u, 0u, 2u, 2u, 8u, bytes 2 2 40)
    same "dirty promotion key" dirty (promoted "dirty promotion" 3u (0u, 0u, 2u, 2u) (bytes 2 2 40) (h.Draw(3u, [])))
    h.Upload(4u, 0u, 0u, 2u, 2u, 8u, bytes 2 2 50)
    h.Submit(Array.append (drawWords 1u [ 4u ]) (drawWords 4u []))
    same "sampled then rendered key" both (promoted "sampled then rendered" 4u (0u, 0u, 2u, 2u) (bytes 2 2 50) (h.Take()))
    let export = (h.Export 2u).[0]
    let image = export.Descriptors.[export.Index].[0]
    same "export copy" (copyWords image 0u 0u 2u 0u 0u 2u 2u) export.Commands
    same "sampled again key" clean (warm "sampled again" 2u (h.Draw(1u, [ 2u ]))))

test "Failed initialization and release can be retried, and IDs never revive keys" (fun h ->
    h.Create(1u, 2u, 2u, rgba, target)
    let pixels = bytes 2 2 3
    let recreate () =
        h.Create(2u, 2u, 2u, rgba, sampled)
        h.Upload(2u, 0u, 0u, 2u, 2u, 8u, pixels)
    let failFirstUse () =
        h.FailSubmit -5
        rejects "failed initialization" (fun () -> h.Submit(drawWords 1u [ 2u ]))
        filled "failed initialization" 2u (0u, 0u, 2u, 2u) pixels (h.Take()) |> ignore
    recreate ()
    h.Destroy 2u
    same "releases of an unused texture" 0 h.Released.Length
    recreate ()
    failFirstUse ()
    h.FailRelease -3
    h.Destroy 2u
    recreate ()
    failFirstUse ()
    let key = filled "initialization retry" 2u (0u, 0u, 2u, 2u) pixels (h.Draw(1u, [ 2u ]))
    h.FailRelease -7
    rejects "failed release" (fun () -> h.Destroy 2u)
    h.Destroy 2u
    same "retried release" (uint32 key) (Array.last h.Released)
    recreate ()
    let next = filled "recreated" 2u (0u, 0u, 2u, 2u) pixels (h.Draw(1u, [ 2u ]))
    check "recreated texture has a new key" (next <> key))

test "Transports share the budget but not keys or releases" (fun a ->
    test "Nested transport" (fun b ->
        let pixels = bytes 2 2 9
        let start (h: Host) =
            h.Create(1u, 2u, 2u, rgba, target)
            h.Create(2u, 2u, 2u, rgba, sampled)
            h.Upload(2u, 0u, 0u, 2u, 2u, 8u, pixels)
            filled "first use" 2u (0u, 0u, 2u, 2u) pixels (h.Draw(1u, [ 2u ]))
        let keyA, keyB = start a, start b
        check "keys differ" (keyA <> keyB)
        for id in 101u .. 163u do b.Create(id, 2u, 2u, rgba, target)
        for id in 101u .. 160u do b.Draw(id, []) |> ignore
        same "releases with 64 slots in use" 0 b.Released.Length
        b.Draw(161u, []) |> ignore
        same "own texture evicted" [| uint32 keyB |] b.Released
        transient "fallback" 2u pixels (b.Draw(1u, [ 2u ]))
        same "other transport's releases" 0 a.Released.Length
        same "other transport's key" keyA (warm "other transport" 2u (a.Draw(1u, [ 2u ])))
        a.Destroy 2u
        same "own release" [| uint32 keyA |] a.Released
        same "releases elsewhere" 1 b.Released.Length
        warm "freed slot" 162u (b.Draw(162u, [])) |> ignore
        b.RejectsEarly("65th slot", drawWords 163u [])))

/// Runs `body` with two transports, A and B.
let lanes name body = test name (fun a -> test (name + " (lane B)") (fun b -> body a b))
/// Creates a 2x2 sampler and caches it by drawing to attachment 1. Returns the key.
let sampler (h: Host) id pixels =
    h.Create(id, 2u, 2u, rgba, sampled)
    h.Upload(id, 0u, 0u, 2u, 2u, 8u, pixels)
    filled "sampler" id (0u, 0u, 2u, 2u) pixels (h.Draw(1u, [ id ]))
let render (h: Host) id = warm (sprintf "attachment %d" id) id (h.Draw(id, [])) |> ignore

lanes "Attachments reclaim another lane's idle samplers, samplers do not" (fun a b ->
    for h in [ a; b ] do h.Create(1u, 2u, 2u, rgba, target)
    let oldA, recentA = sampler a 2u (bytes 2 2 1), sampler a 3u (bytes 2 2 30)
    let attachmentA = warm "A's attachment" 1u (a.Draw(1u, []))
    // Not on the GPU yet when the texture is evicted.
    let patch = Array.create 4 99uy
    a.Upload(2u, 1u, 1u, 1u, 1u, 4u, patch)
    Array.Fill(patch, 0uy)
    let latest = Array.append (bytes 2 2 1).[0..11] (Array.create 4 99uy)

    let firstB = sampler b 2u (bytes 2 2 60)
    for id in 101u .. 163u do b.Create(id, 2u, 2u, rgba, target)
    for id in 101u .. 159u do render b id
    same "B's releases with 64 slots in use" 0 b.Released.Length
    let secondB = sampler b 3u (bytes 2 2 90)
    same "optional eviction is local" [| uint32 firstB |] b.Released
    for label, words in [
        "region from a never rendered target", copyWords 101u 0u 0u 163u 0u 0u 2u 2u
        "blit from a never rendered target", blitWords 0xFu Pipe.FilterNearest (162u, rgba, 2u, 2u) (163u, rgba, 2u, 2u)
        "copy before the source is rendered", Array.append (copyWords 162u 0u 0u 163u 0u 0u 2u 2u) (drawWords 163u []) ] do
        b.RejectsEarly(label, words)
    render b 160u
    same "own samplers go first" [| uint32 firstB; uint32 secondB |] b.Released
    transient "no local victim" 3u (bytes 2 2 90) (b.Draw(1u, [ 3u ]))
    same "A's releases before B needs them" 0 a.Released.Length

    a.FailRelease -7 // The least recently used one stays, so the next has to go.
    render b 161u
    same "next victim" [| uint32 recentA |] a.Released
    render b 162u
    same "retried victim" [| uint32 recentA; uint32 oldA |] a.Released
    b.RejectsEarly("only attachments left", drawWords 163u [])
    same "A's attachment key" attachmentA (warm "A's attachment" 1u (a.Draw(1u, [])))
    same "B's releases" [| uint32 firstB; uint32 secondB |] b.Released

    same "A's evicted pixels" latest (a.Download(2u, 2u, 2u))
    transient "A cannot evict B" 2u latest (a.Draw(1u, [ 2u ]))
    b.Destroy 162u
    filled "A's rebind" 2u (0u, 0u, 2u, 2u) latest (a.Draw(1u, [ 2u ])) |> ignore
    same "B's pixels under the same ID" (bytes 2 2 60) (b.Download(2u, 2u, 2u)))

lanes "A lane that is submitting keeps its samplers" (fun a b ->
    a.Create(1u, 2u, 2u, rgba, target)
    let key = sampler a 2u (bytes 2 2 5)
    for id in 101u .. 163u do b.Create(id, 2u, 2u, rgba, target)
    for id in 101u .. 162u do render b id
    let pixels = bytes 2 2 70
    a.Upload(2u, 0u, 0u, 2u, 2u, 8u, pixels)
    a.DuringSubmit(fun () ->
        b.RejectsEarly("evicting from an active lane", drawWords 163u [])
        same "releases while active" 0 (a.Released.Length + b.Released.Length))
    same "active key" key (filled "active" 2u (0u, 0u, 2u, 2u) pixels (a.Draw(1u, [ 2u ])))
    same "key afterwards" key (warm "afterwards" 2u (a.Draw(1u, [ 2u ])))
    render b 163u
    same "evicted once idle" [| uint32 key |] a.Released)

for recovery in [ "retry"; "destroy" ] do
    lanes ("Failed reclaim keeps key and budget until " + recovery) (fun a b ->
        let pixels = bytes 2 2 5
        a.Create(1u, 2u, 2u, rgba, target)
        let key = sampler a 2u pixels
        for id in 101u .. 164u do b.Create(id, 2u, 2u, rgba, target)
        for id in 101u .. 162u do render b id
        a.FailRelease -7
        b.RejectsEarly("failed reclaim", drawWords 163u [])
        same "releases after the failure" 0 a.Released.Length
        // Still A's key, but its storage is no longer trusted.
        same "key after the failure" key (filled "after the failure" 2u (0u, 0u, 2u, 2u) pixels (a.Draw(1u, [ 2u ])))
        if recovery = "destroy" then
            a.FailRelease -7
            rejects "failed destroy" (fun () -> a.Destroy 2u)
            a.Destroy 2u
        render b 163u
        same "released once" [| uint32 key |] a.Released
        b.RejectsEarly("only one slot was freed", drawWords 164u [])
        same "B's releases" 0 b.Released.Length
        if recovery = "retry" then transient "after the retry" 2u pixels (a.Draw(1u, [ 2u ])))

lanes "The byte budget is shared and counts whole pages" (fun a b ->
    let pixels = bytes 2 2 11
    // GPU-only, so these only exist as descriptors: 64 MiB at full height.
    let huge id height =
        b.Create(id, 4096u, height, rgba, target)
        render b id
    a.Create(1u, 2u, 2u, rgba, target)
    let first = sampler a 2u pixels
    a.Destroy 1u
    for id in 101u .. 103u do huge id 4096u
    same "releases below 256 MiB" 1 a.Released.Length
    huge 104u 4096u
    same "releases at 256 MiB" 2 a.Released.Length
    same "evicted for bytes" (uint32 first) (Array.last a.Released)
    for id in 105u .. 108u do b.Create(id, 2u, 2u, rgba, target)
    b.RejectsEarly("one page over 256 MiB", drawWords 105u [])

    // One row less leaves four pages: two for A, then two for B.
    b.Destroy 104u
    huge 104u 4095u
    a.Create(1u, 2u, 2u, rgba, target)
    let second = filled "rebind" 2u (0u, 0u, 2u, 2u) pixels (a.Draw(1u, [ 2u ]))
    for id in [ 105u; 106u ] do render b id
    same "releases with every page in use" 2 a.Released.Length
    render b 107u
    same "releases for one page" 3 a.Released.Length
    same "evicted for one page" (uint32 second) (Array.last a.Released)
    b.RejectsEarly("no page left", drawWords 108u []))

test "Pressure evicts least recently used samplers, never attachments" (fun h ->
    let whole = 0u, 0u, 2u, 2u
    let pixels id = bytes 2 2 (int id)
    h.Create(1u, 2u, 2u, rgba, target)
    let sample id =
        h.Create(id, 2u, 2u, rgba, sampled)
        h.Upload(id, 0u, 0u, 2u, 2u, 8u, pixels id)
        filled "fill" id whole (pixels id) (h.Draw(1u, [ id ]))
    let keys = dict [ for id in 2u .. 64u -> id, sample id ]
    same "releases with 64 slots in use" 0 h.Released.Length
    same "touched key" keys.[2u] (warm "touch" 2u (h.Draw(1u, [ 2u ])))
    sample 65u |> ignore
    same "first eviction" [| uint32 keys.[3u] |] h.Released

    h.Upload(3u, 1u, 1u, 1u, 1u, 4u, [| 9uy; 9uy; 9uy; 9uy |])
    let latest = Array.append (pixels 3u).[0..11] [| 9uy; 9uy; 9uy; 9uy |]
    filled "rebind" 3u whole latest (h.Draw(1u, [ 3u ])) |> ignore
    same "second eviction" [| uint32 keys.[3u]; uint32 keys.[4u] |] h.Released

    // 63 more attachments displace all 63 resident samplers.
    let attachment = warm "first attachment" 1u (h.Draw(1u, []))
    let attachments = [
        attachment
        for id in 101u .. 163u do
            h.Create(id, 2u, 2u, rgba, target)
            warm "new attachment" id (h.Draw(id, [])) ]
    same "evictions" 65 h.Released.Length
    check "attachments are not evicted" (attachments |> List.forall (fun key -> not (Array.contains (uint32 key) h.Released)))
    transient "all slots pinned" 3u latest (h.Draw(1u, [ 3u ]))
    h.Destroy 101u
    filled "slot available again" 3u whole latest (h.Draw(1u, [ 3u ])) |> ignore
    same "attachment key" attachment (warm "attachment" 1u (h.Draw(1u, []))))

test "Exact color copies stay on the GPU and only publish the destination" (fun h ->
    for id in [ 1u; 2u; 3u; 6u ] do h.Create(id, 4u, 4u, rgba, target)
    h.Create(4u, 4u, 4u, bgra, target)
    h.Create(5u, 4u, 4u, rgba, sampled)
    let nearest = blitWords 0xFu Pipe.FilterNearest
    let source = 1u, rgba, 4u, 4u
    let key = warm "render source" 1u (h.Draw(1u, []))
    h.Export 1u |> ignore
    let region = copyWords 3u 1u 1u 1u 0u 0u 2u 2u
    for dst, words, wire in [ 2u, nearest (2u, rgba, 4u, 4u) source, copyWords 2u 0u 0u 1u 0u 0u 4u 4u
                              3u, region, region ] do
        h.Submit words
        let calls = h.Take()
        same "copy submissions" 1 calls.Length
        same "copy commands" wire calls.[0].Commands
        same "copy image" -1 calls.[0].Index
        same "copy uploads" 0 (calls.[0].Uploads |> Array.sumBy Array.length)
        same "copy source key" key (keyOf 1u calls.[0])
        check "copy destination has its own key" (keyOf dst calls.[0] <> key)
        rejects "exporting the source twice" (fun () -> h.Export 1u |> ignore)
        h.Export dst |> ignore

    // Rendering again makes the source exportable; a copy in the same stream keeps it so.
    h.Submit(Array.append (drawWords 1u []) (nearest (6u, rgba, 4u, 4u) source))
    let calls = h.Take()
    let copy = copyWords 6u 0u 0u 1u 0u 0u 4u 4u
    same "combined key" key (warm "render and copy" 1u calls)
    same "combined copy" copy (Array.skip (calls.[0].Commands.Length - copy.Length) calls.[0].Commands)
    for label, words in [
        "aliased blit", nearest source source
        "aliased region", copyWords 1u 2u 2u 1u 0u 0u 2u 2u
        "source out of bounds", copyWords 6u 0u 0u 1u 3u 0u 2u 2u
        "destination out of bounds", copyWords 6u 0u 3u 1u 0u 0u 2u 2u
        "overflowing bounds", copyWords 6u 0u 0u 1u UInt32.MaxValue 0u 2u 2u
        "blit between formats", nearest (4u, bgra, 4u, 4u) source
        "region between formats", copyWords 4u 0u 0u 1u 0u 0u 4u 4u
        "reinterpreting blit", nearest (6u, bgra, 4u, 4u) source
        "scaled blit", nearest (6u, rgba, 2u, 2u) source
        "linear blit", blitWords 0xFu Pipe.FilterLinear (6u, rgba, 4u, 4u) source
        "masked blit", blitWords 7u Pipe.FilterNearest (6u, rgba, 4u, 4u) source
        "sampler-only destination", nearest (5u, rgba, 4u, 4u) source ] do
        h.RejectsEarly(label, words)
    for id in [ 1u; 6u ] do h.Export id |> ignore)

test "Outside image mode, stencil draws need their own clear in the same call" (fun _ ->
    let calls = List<Call>()
    let submit = Gpu1Submit(fun words commands uploads index _ ->
        let call = { Descriptors = Array.chunkBySize 9 words; Commands = Array.copy commands
                     Uploads = Array.map Array.copy uploads; Index = index }
        checkNative legacyLimit call
        calls.Add call)
    let transport = Gpu1Transport(submit) :> IVirglTransport
    let run (steps: (VirglCommandBuffer -> unit) list) =
        transport.Submit3d(stream (fun cb -> for step in steps do step cb)) |> ignore

    // Color 1, D24S8 2 and 3, and depth-only 4.
    for id, format, bind in [ 1u, rgba, target
                              2u, Pipe.FmtS8UintZ24Unorm, Pipe.BindDepthStencil
                              3u, Pipe.FmtS8UintZ24Unorm, Pipe.BindDepthStencil
                              4u, Pipe.FmtZ32Float, Pipe.BindDepthStencil ] do
        transport.CreateResource(id, { Target = Pipe.Texture2D; Format = format; Bind = bind; Width = 2u; Height = 2u
                                       Depth = 1u; ArraySize = 1u; LastLevel = 0u; NrSamples = 0u; Flags = 0u })
        run [ fun cb -> cb.CreateSurface(surface id, id, format, 0u, 0u, 0u) ]
    // Compare always, keep, all bits readable and writable.
    let face = 1u ||| (7u <<< 1) ||| (0xFFu <<< 13) ||| (0xFFu <<< 21)
    let plain, front, back, frontAgain = 3001u, 3002u, 3003u, 3004u
    for handle, frontWord, backWord in [ plain, 0u, 0u; front, face, 0u; back, 0u, face; frontAgain, face, 0u ] do
        run [ fun cb ->
                cb.Cmd0(ContextCmd.CreateObject, ObjectType.Dsa, 5)
                // Depth test and write, compare less.
                cb.EmitRange [| handle; 7u; frontWord; backWord; 0u |] ]
    same "submissions for creation" 0 calls.Count

    let attach id (cb: VirglCommandBuffer) =
        cb.SetFramebufferState((if id = 0u then 0u else surface id), [| surface 1u |])
    let state handle (cb: VirglCommandBuffer) = cb.BindObject(ObjectType.Dsa, handle)
    let clear buffers (cb: VirglCommandBuffer) = cb.Clear(buffers, 0.0f, 0.0f, 0.0f, 0.0f, 1.0, 0u)
    let draw (cb: VirglCommandBuffer) = cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, false, 1u, 0, 0u, 0u, 2u)
    let depth, stencil = Pipe.ClearDepth, Pipe.ClearStencil
    let both = depth ||| stencil
    let accepted label steps =
        run steps
        same (label + " submissions") 1 calls.Count
        check (label + " draws") (isDraw calls.[0])
        calls.Clear()
    let rejected label (reason: string) steps =
        let message = try run steps; "" with TestFailed _ -> reraise () | e -> e.Message
        check (sprintf "%s: expected a rejection for its %s, got '%s'" label reason message) (message.Contains reason)
        same (label + " submissions") 0 calls.Count

    for name, handle in [ "front", front; "back", back ] do
        rejected (name + " with only depth cleared") "stencil clear" [ attach 2u; clear depth; state handle; draw ]
        rejected (name + " with only stencil cleared") "depth clear" [ attach 2u; clear stencil; state handle; draw ]
        accepted (name + " with one clear") [ attach 2u; clear both; state handle; draw ]
        accepted (name + " with separate clears") [ attach 2u; state handle; clear stencil; clear depth; draw; draw ]
        // The clears of the previous call don't count.
        rejected (name + " loading both") "depth clear" [ attach 2u; state handle; draw ]
        rejected (name + " loading stencil") "stencil clear" [ attach 2u; clear depth; state handle; draw ]
    rejected "clear after the draw" "stencil clear" [ attach 2u; clear depth; state front; draw; clear stencil ]
    rejected "clear of another attachment" "stencil clear" [ attach 3u; clear both; attach 2u; clear depth; state front; draw ]
    accepted "clears of two attachments" [ attach 2u; clear both; attach 3u; clear both; attach 2u; state front; draw ]
    rejected "depth-only attachment" "D24S8" [ attach 4u; clear both; state front; draw ]
    rejected "no attachment" "D24S8" [ attach 0u; clear both; state front; draw ]

    accepted "stencil disabled" [ attach 2u; clear depth; state plain; draw ]
    accepted "stencil disabled without stencil bits" [ attach 4u; clear depth; state plain; draw ]
    accepted "rebound to disabled" [ attach 2u; clear depth; state front; state plain; draw ]
    accepted "unbound" [ attach 2u; clear depth; state front; state 0u; draw ]
    // The transport emits identical states only once.
    rejected "rebound to an identical state" "stencil clear"
        [ attach 2u; clear depth; state front; state plain; state frontAgain; draw ])

// --- Geometry leases. Host checks descriptors, packing, key reuse and that all are released. ---

let geometry name body =
    testOn (Host(true)) name (fun h ->
        h.Create(1u, 2u, 2u, rgba, target)
        body h)
let wasReleased (h: Host) key = Array.contains (uint32 key) h.Released

geometry "Geometry is uploaded once, among packed ordinary buffers" (fun h ->
    let a, b, vertices, uniform = bytes 4 4 10, bytes 4 3 20, bytes 4 4 30, bytes 4 3 40
    h.Geometry(2u, a)
    h.Geometry(3u, b)
    for id, bind, data in [ 4u, Pipe.BindConstantBuffer, uniform; 5u, Pipe.BindVertexBuffer, vertices ] do
        h.CreateBuffer(id, uint32 data.Length, bind) // Not marked.
        h.UploadBuffer(id, 0u, data)
    h.Quiet "upload"
    let draw label uploadA uploadB uniformOffset =
        let calls = h.DrawBuffers([ 2u; 5u ], 4u, 3u)
        transient (label + " unmarked vertices") 5u vertices calls
        transient (label + " uniform") 4u uniform calls
        same (label + " uniform offset") uniformOffset (fst (find 4u calls.[0])).[7]
        leased label 2u uploadA calls, leased label 3u uploadB calls
    let keys = draw "cold" a b 128u
    check "distinct keys" (fst keys <> snd keys)
    same "warm keys" keys (draw "warm" Array.empty Array.empty 64u)
    same "vertex and index key" (fst keys) (leased "vertex and index" 2u Array.empty (h.DrawBuffers([ 2u ], 0u, 2u))))

test "Geometry is not leased without opting in" (fun h ->
    h.Create(1u, 2u, 2u, rgba, target)
    let data = bytes 4 4 1
    h.Geometry(2u, data)
    for _ in 1 .. 2 do transient "default" 2u data (h.DrawBuffers([ 2u ], 0u, 2u)))

geometry "Uniforms are never leased" (fun h ->
    let data = bytes 4 4 1
    for id, bind in [ 2u, Pipe.BindVertexBuffer; 3u, Pipe.BindConstantBuffer ] do
        h.CreateBuffer(id, 64u, bind)
        attempt (fun () -> h.Mark id)
        h.UploadBuffer(id, 0u, data)
        for _ in 1 .. 2 do attempt (fun () -> h.Submit(bufferWords [] id 0u))
        for call in h.Take() do transient "uniform" id data [| call |])

geometry "Every write or recreation replaces the lease, rejected and empty ones do not" (fun h ->
    let data = bytes 4 4 0
    h.Geometry(2u, data)
    let draw () = h.DrawBuffers([ 2u ], 0u, 0u)
    let first = leased "first" 2u data (draw ())
    rejects "write out of bounds" (fun () -> h.UploadBuffer(2u, 60u, bytes 2 1 0))
    h.UploadBuffer(2u, 4u, Array.empty)
    let words = bufferWords [ 2u ] 0u 0u
    h.RejectsEarly("truncated stream", Array.truncate (words.Length - 1) words)
    same "untouched key" first (leased "untouched" 2u Array.empty (draw ()))
    let replaced label old upload =
        let key = leased label 2u upload (draw ())
        check (label + " key is newer") (key > old)
        same (label + " release") (uint32 old) (Array.last h.Released)
        same (label + " warm key") key (leased (label + " warm") 2u Array.empty (draw ()))
        key
    let patch = bytes 2 1 200
    h.UploadBuffer(2u, 16u, patch)
    let latest = Array.concat [ data.[..15]; patch; data.[24..] ]
    let second = replaced "partial write" first latest
    h.UploadBuffer(2u, 0u, data)
    let third = replaced "full write" second data
    h.Destroy 2u
    h.Geometry(2u, data)
    replaced "recreation" third data |> ignore
    same "releases" 3 h.Released.Length)

geometry "Failed draws, misses and releases recover without replay or leaks" (fun h ->
    let a, b = bytes 4 4 10, bytes 4 3 20
    h.Geometry(2u, a)
    h.Geometry(3u, b)
    let fails label status =
        h.FailSubmit status
        rejects label (fun () -> h.Submit(bufferWords [ 2u; 3u ] 0u 0u))
        same (label + " submissions") 1 (h.Take().Length)
    let draw label uploadA uploadB =
        let calls = h.DrawBuffers([ 2u; 3u ], 0u, 0u)
        [ leased label 2u uploadA calls; leased label 3u uploadB calls ]
    fails "failed first use" -5
    let missed = draw "retry" a b
    h.FailRelease -3 // The driver no longer has one of them.
    fails "miss" -17
    let keys = draw "after a miss" a b
    check "keys are newer after a miss" (List.min keys > List.max missed)
    check "missed keys were released" (List.forall (wasReleased h) missed)
    same "warm keys" keys (draw "warm" Array.empty Array.empty)

    // If releasing a missed key fails, the next draw may do without a lease, but not without the contents.
    h.FailRelease -7
    fails "miss with a failed release" -17
    same "contents after a failed release" a (snd (find 2u (h.DrawBuffers([ 2u ], 0u, 0u)).[0]))
    let recovered = keyOf 2u (h.DrawBuffers([ 2u ], 0u, 0u)).[0]
    check "recovered key is newer" (recovered > List.max keys && wasReleased h keys.Head)
    let survivor = keyOf 3u (h.DrawBuffers([ 3u ], 0u, 0u)).[0]
    check "other missed key was replaced" (survivor > List.max keys && wasReleased h keys.[1])

    // The failed release may surface in the write or in the next draw.
    let patch = bytes 1 1 200
    let write () = h.UploadBuffer(2u, 4u, patch)
    h.FailRelease -7
    attempt write
    attempt (fun () -> h.Submit(bufferWords [ 2u ] 0u 0u))
    h.Take() |> ignore
    write ()
    let latest = Array.concat [ a.[..3]; patch; a.[8..] ]
    let key = leased "after a failed release" 2u latest (h.DrawBuffers([ 2u ], 0u, 0u))
    check "key is newer after a failed release" (key > recovered && wasReleased h recovered)
    h.FailRelease -7
    rejects "failed destroy" (fun () -> h.Destroy 2u)
    h.Destroy 2u
    same "retried destroy" (uint32 key) (Array.last h.Released)

    // This lane's other seven slots are all free again.
    let releases = h.Released.Length
    let ids = [ 10u .. 16u ]
    for id in ids do h.Geometry(id, a)
    let calls = h.DrawBuffers(3u :: ids, 0u, 0u)
    same "surviving key" survivor (leased "survivor" 3u Array.empty calls)
    for id in ids do leased "free slot" id a calls |> ignore
    same "releases with 8 leases" releases h.Released.Length)

geometry "Leases are isolated between lanes" (fun a ->
    geometry "Leases are isolated between lanes (lane B)" (fun b ->
        let dataA, dataB = bytes 4 4 1, bytes 4 3 90
        a.Geometry(2u, dataA)
        b.Geometry(2u, dataB)
        let draw (h: Host) = h.DrawBuffers([ 2u ], 0u, 0u)
        let keyA, keyB = leased "A" 2u dataA (draw a), leased "B" 2u dataB (draw b)
        check "keys differ" (keyA <> keyB)
        let unaffected label = same (label + ": B's key") keyB (leased label 2u Array.empty (draw b))
        a.FailSubmit -17
        rejects "A's miss" (fun () -> draw a |> ignore)
        a.Take() |> ignore
        unaffected "A's miss"
        leased "A again" 2u dataA (draw a) |> ignore
        a.UploadBuffer(2u, 0u, dataA)
        unaffected "A's write"
        a.Destroy 2u
        unaffected "A's destroy"
        same "B's releases" 0 b.Released.Length))

geometry "The ninth lease evicts the least recently used that the draw does not need" (fun h ->
    let data id = bytes 4 4 (int id)
    let draw ids = h.DrawBuffers(ids, 0u, 0u)
    for id in 2u .. 10u do h.Geometry(id, data id)
    let cold id = leased "cold" id (data id) (draw [ id ])
    let keys = dict [ for id in 2u .. 9u -> id, cold id ]
    same "touched key" keys.[2u] (leased "touch" 2u Array.empty (draw [ 2u ]))
    same "releases with 8 leases" 0 h.Released.Length
    cold 10u |> ignore
    same "first eviction" [| uint32 keys.[3u] |] h.Released
    check "rebound key is newer" (cold 3u > keys.[3u])
    // Buffer 5 is now the oldest, but this draw needs it.
    let calls = draw [ 5u; 4u ]
    same "needed key" keys.[5u] (leased "needed" 5u Array.empty calls)
    leased "rebound" 4u (data 4u) calls |> ignore
    let evicted = [| for id in [ 3u; 4u; 6u ] -> uint32 keys.[id] |]
    same "evictions" evicted h.Released
    for _ in 1 .. 2 do
        let calls = draw [ 2u .. 10u ]
        transient "ninth in one draw" 6u (data 6u) calls
        for id in 2u .. 10u do
            if id <> 6u then leased "other eight" id Array.empty calls |> ignore
    same "evictions with all needed" evicted h.Released)

// --- Descriptor limits: 16 in total or, with geometry leases, 24 of which 16 can be transient. ---

/// Draws to attachment 1 with textures in both stages. Buffers are as for bufferWords.
let stageWords vertexTextures fragmentTextures vertices uniform index =
    let views ids = ids |> List.map view |> Array.ofList
    stream (fun cb ->
        cb.SetFramebufferState(0u, [| surface 1u |])
        if not (List.isEmpty vertices) then cb.SetVertexBuffers [| for id in vertices -> (16u, 0u, id) |]
        if uniform <> 0u then cb.SetUniformBuffer(Pipe.ShaderVertex, 1u, 0u, 16u, uniform)
        if index <> 0u then cb.SetIndexBuffer(Some(index, 2u, 0u))
        cb.SetSamplerViews(Pipe.ShaderVertex, 0u, views vertexTextures)
        cb.SetSamplerViews(Pipe.ShaderFragment, 0u, views fragmentTextures)
        cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, (index <> 0u), 1u, 0, 0u, 0u, 2u))
let vertexStage, fragmentStage = [ 2u .. 9u ], [ 10u .. 17u ]
let bothStages = vertexStage @ fragmentStage

/// The initial contents of 2x2 textures, and of buffers of 64 bytes.
let texels (id: uint32) = bytes 2 2 (int id)
let contents (id: uint32) = bytes 4 4 (int id)
let wholeTexture id = id, (0u, 0u, 2u, 2u), texels id
let loadTextures (h: Host) ids =
    for id in ids do
        h.Create(id, 2u, 2u, rgba, sampled)
        h.Upload(id, 0u, 0u, 2u, 2u, 8u, texels id)
/// Buffers that are not marked as geometry.
let loadBuffers (h: Host) bind ids =
    for id in ids do
        h.CreateBuffer(id, 64u, bind)
        h.UploadBuffer(id, 0u, contents id)
/// Writes one texel of each texture. Returns the copies that this requires.
let touchTextures (h: Host) seed ids =
    [ for id in ids do
        let texel = bytes 1 1 (seed + int id)
        h.Upload(id, 1u, 1u, 1u, 1u, 4u, texel)
        yield id, (1u, 1u, 1u, 1u), texel ]
let submitted (h: Host) words =
    h.Submit words
    h.Take()

let shape label total transients call =
    same (label + " total and transient descriptors") (total, transients) (call.Descriptors.Length, transientCount call)
let copyDestinations call =
    [ for p in packets call.Commands do
        if p.Cmd = ContextCmd.ResourceCopyRegion then yield call.Commands.[p.Offset + 1] ]
/// Submissions of which only the last draws, uploading `others` bytes besides its scratch
/// textures. Together they make each of these copies once. Returns the keys by ID.
let pieces label others fills (calls: Call[]) =
    same (label + " position of draws") [ calls.Length - 1 ] [ for i in 0 .. calls.Length - 1 do if isDraw calls.[i] then yield i ]
    let keys =
        [ for call in calls do
            let destinations = copyDestinations call
            let own = fills |> List.filter (fun (id, _, _) -> List.contains id destinations)
            let ownKeys = copiedBeside (if isDraw call then others else 0) label own call
            yield! List.map2 (fun (id, _, _) (key: int) -> id, key) own ownKeys ]
    same (label + " filled textures") (fills |> List.map (fun (id, _, _) -> id) |> List.sort) (keys |> List.map fst |> List.sort)
    Map.ofList keys
/// One draw that copies nothing and uploads `others` bytes. Returns the textures' keys by ID.
let resident label others ids (calls: Call[]) =
    same (label + " submissions") 1 calls.Length
    pieces label others [] calls |> ignore
    Map.ofList [ for id in ids -> id, keyOf id calls.[0] ]

let legacyTransports: (string * ((uint32[] -> uint32[] -> byte[][] -> int -> int) -> Gpu1Transport)) list =
    let standalone submit = Gpu1Submit(fun words commands uploads index _ -> submit words commands uploads index |> ignore)
    let image submit = Gpu1SubmitImage(fun words commands uploads index -> submit words commands uploads index)
    let read = Gpu1Submit(fun _ _ _ _ _ -> raise (TestFailed "unexpected readback"))
    let release = Gpu1ReleaseTexture(fun _ -> 0)
    [ "Standalone", (fun submit -> Gpu1Transport(standalone submit))
      "Image", (fun submit -> Gpu1Transport(image submit, release))
      "Readable image", (fun submit -> Gpu1Transport(image submit, read, release))
      "Image without leases", (fun submit -> Gpu1Transport(image submit, read, release, false)) ]
for name, create in legacyTransports do
    test (name + " transport stops at 16 descriptors") (fun _ ->
        let calls = List<Call>()
        let transport =
            create (fun words commands uploads index ->
                let call = { Descriptors = Array.chunkBySize 9 words; Commands = Array.copy commands
                             Uploads = Array.map Array.copy uploads; Index = index }
                checkNative legacyLimit call
                calls.Add call
                if index >= 0 then 1 else 0) :> IVirglTransport
        let resource id kind format bind width height =
            transport.CreateResource(id, { Target = kind; Format = format; Bind = bind; Width = width; Height = height
                                           Depth = 1u; ArraySize = 1u; LastLevel = 0u; NrSamples = 0u; Flags = 0u })
        resource 1u Pipe.Texture2D rgba target 2u 2u
        transport.Submit3d(stream (fun cb -> cb.CreateSurface(surface 1u, 1u, rgba, 0u, 0u, 0u))) |> ignore
        for id in 20u .. 35u do
            resource id Pipe.Buffer Pipe.FmtR8Unorm Pipe.BindVertexBuffer 64u 1u
            transport.UploadResource(id, 0u, 0u, 0u, 0u, 64u, 1u, 1u, 64u, contents id)
        rejects "17 descriptors" (fun () -> transport.Submit3d(bufferWords [ 20u .. 35u ] 0u 0u) |> ignore)
        same "submissions of 17 descriptors" 0 calls.Count
        transport.Submit3d(bufferWords [ 20u .. 34u ] 0u 0u) |> ignore
        same "submissions of 16 descriptors" 1 calls.Count
        same "descriptors" 16 calls.[0].Descriptors.Length
        for id in 1u :: [ 20u .. 35u ] do transport.DestroyResource id)

test "Cached images without leases stop at 16 descriptors" (fun h ->
    h.Create(1u, 2u, 2u, rgba, target)
    loadTextures h bothStages
    h.Geometry(20u, contents 20u) // Has no effect without leases.
    let seven, eight = [ 2u .. 8u ], [ 10u .. 17u ]
    h.RejectsEarly("17 descriptors", stageWords seven eight [ 20u ] 0u 0u)
    h.RejectsEarly("18 descriptors", stageWords vertexStage eight [ 20u ] 0u 0u)
    let ids = seven @ eight.Tail
    let words = stageWords seven eight.Tail [ 20u ] 0u 0u
    let cold = submitted h words
    let keys = pieces "cold" 64 (List.map wholeTexture ids) cold
    shape "cold draw" 16 1 (Array.last cold)
    same "warm keys" keys (resident "warm" 64 ids (submitted h words)))

geometry "Eight textures per stage draw with a color target and a vertex buffer" (fun h ->
    loadTextures h bothStages
    h.Geometry(20u, contents 20u)
    let words = stageWords vertexStage fragmentStage [ 20u ] 0u 0u
    let cold = submitted h words
    let keys = pieces "cold" 64 (List.map wholeTexture bothStages) cold
    same "distinct keys" 16 (keys |> Map.toList |> List.map snd |> List.distinct |> List.length)
    shape "cold draw" 24 7 (Array.last cold) // Six scratch textures fit.
    let lease = leased "cold" 20u (contents 20u) [| Array.last cold |]
    let warmCalls = submitted h words
    same "warm keys" keys (resident "warm" 0 bothStages warmCalls)
    shape "warm" 18 1 warmCalls.[0]
    let bound = [
        for p in packets warmCalls.[0].Commands do
            if p.Cmd = ContextCmd.SetSamplerViews then
                yield List.ofArray warmCalls.[0].Commands.[p.Offset + 1 .. p.Offset + p.PayloadLen] ]
    same "views by stage" [ Pipe.ShaderVertex :: 0u :: List.map view vertexStage
                            Pipe.ShaderFragment :: 0u :: List.map view fragmentStage ] bound

    // The seventh copy has to go first. It succeeds, but then the draw with the others fails.
    let changed = [ 4u .. 10u ]
    let fills = touchTextures h 100 changed
    h.FailSubmit 0
    h.FailSubmit -5
    rejects "failed draw" (fun () -> h.Submit words)
    let failed = h.Take()
    same "failed draw submissions" 2 failed.Length
    same "failed draw keys" (keys |> Map.filter (fun id _ -> List.contains id changed)) (pieces "failed draw" 0 fills failed)
    let current = copyDestinations failed.[0]
    let remaining = fills |> List.filter (fun (id, _, _) -> not (List.contains id current))
    let retry = submitted h words
    same "retry submissions" 1 retry.Length
    pieces "retry" 64 remaining retry |> ignore
    shape "retry" 24 7 retry.[0]
    check "lease is newer after the failure" (leased "retry" 20u (contents 20u) retry > lease)
    same "keys after the retry" keys (resident "after the retry" 0 bothStages (submitted h words))
    same "releases" [| uint32 lease |] h.Released)

geometry "A submission has at most 24 descriptors" (fun h ->
    loadTextures h bothStages
    // Leased vertices and indices, then ordinary vertices and a uniform.
    for id in [ 20u; 26u; 27u ] do h.Geometry(id, contents id)
    loadBuffers h Pipe.BindVertexBuffer [ 21u .. 24u ]
    loadBuffers h Pipe.BindConstantBuffer [ 25u ]
    let words vertices = stageWords vertexStage fragmentStage vertices 25u 26u
    let full = words [ 20u .. 24u ]
    let cold = submitted h full
    let keys = pieces "cold" (7 * 64) (List.map wholeTexture bothStages) cold
    shape "cold draw" 24 7 (Array.last cold)
    let warmCalls = submitted h full
    same "warm keys" keys (resident "warm" (5 * 64) bothStages warmCalls)
    let leases = [ for id in [ 20u; 26u ] -> leased "warm lease" id Array.empty warmCalls ]

    // A scratch texture would be the 25th.
    let fills = touchTextures h 100 [ 2u ]
    h.FailSubmit -5
    rejects "failed copy" (fun () -> h.Submit full)
    let failed = h.Take()
    same "failed copy submissions" 1 failed.Length
    same "failed copy key" [ keys.[2u] ] (copied "failed copy" fills failed.[0])
    let retry = submitted h full
    same "retry submissions" 2 retry.Length
    same "retry key" keys.[2u] (pieces "retry" (5 * 64) fills retry).[2u]
    shape "retry" 24 7 retry.[1]

    // With one buffer less it is the 24th.
    let fills = touchTextures h 120 [ 2u ]
    let fewer = submitted h (words [ 20u .. 23u ])
    same "submissions with 24 including scratch" 1 fewer.Length
    same "key with 24 including scratch" keys.[2u] (pieces "24 including scratch" (4 * 64) fills fewer).[2u]
    shape "24 including scratch" 24 7 fewer.[0]

    let fills = touchTextures h 140 [ 3u ]
    h.RejectsEarly("25 descriptors", words [ 20u; 21u; 22u; 23u; 24u; 27u ])
    let after = submitted h full
    same "key after the rejection" keys.[3u] (pieces "after the rejection" (5 * 64) fills after).[3u]
    same "leases after the rejection" leases [ for id in [ 20u; 26u ] -> leased "kept lease" id Array.empty [| Array.last after |] ]
    same "releases" 0 h.Released.Length)

geometry "At most 16 descriptors are buffers or scratch textures" (fun h ->
    let ids = [ 2u .. 5u ]
    loadTextures h ids
    for id in [ 20u; 21u; 36u ] do h.Geometry(id, contents id)
    loadBuffers h Pipe.BindVertexBuffer [ 22u .. 35u ]
    let words vertices = stageWords [ 2u; 3u ] [ 4u; 5u ] vertices 0u 0u
    let fifteen, sixteen = words [ 20u .. 34u ], words [ 20u .. 35u ]
    let cold = submitted h fifteen
    let keys = pieces "cold" (15 * 64) (List.map wholeTexture ids) cold
    shape "cold draw" 21 16 (Array.last cold) // One scratch texture, though three more would fit in 24.
    let warmCalls = submitted h sixteen
    same "warm keys" keys (resident "warm" (14 * 64) ids warmCalls)
    shape "warm" 21 16 warmCalls.[0]
    let leases = [ for id in [ 20u; 21u ] -> leased "warm lease" id Array.empty warmCalls ]

    // Leased buffers count too, so a scratch texture would be the 17th.
    let fills = touchTextures h 100 [ 2u ]
    h.FailSubmit -5
    rejects "failed copy" (fun () -> h.Submit sixteen)
    let failed = h.Take()
    same "failed copy submissions" 1 failed.Length
    same "failed copy key" [ keys.[2u] ] (copied "failed copy" fills failed.[0])
    let retry = submitted h sixteen
    same "retry submissions" 2 retry.Length
    same "retry key" keys.[2u] (pieces "retry" (14 * 64) fills retry).[2u]
    shape "retry" 21 16 retry.[1]

    h.RejectsEarly("17 buffers", words [ 20u .. 36u ])
    let after = submitted h sixteen
    same "keys after the rejection" keys (resident "after the rejection" (14 * 64) ids after)
    same "leases after the rejection" leases [ for id in [ 20u; 21u ] -> leased "kept lease" id Array.empty after ]
    same "releases after the rejection" 0 h.Released.Length

    // With one buffer less the scratch texture is the 16th. The failure also costs both leases.
    let fills = touchTextures h 120 [ 2u ]
    h.FailSubmit -5
    rejects "failed draw" (fun () -> h.Submit fifteen)
    let failed = h.Take()
    same "failed draw submissions" 1 failed.Length
    pieces "failed draw" (13 * 64) fills failed |> ignore
    let retry = submitted h fifteen
    same "draw retry submissions" 1 retry.Length
    same "draw retry key" keys.[2u] (pieces "draw retry" (15 * 64) fills retry).[2u]
    shape "draw retry" 21 16 retry.[0]
    same "released leases" (leases |> List.map uint32 |> List.sort) (h.Released |> List.ofArray |> List.sort))

geometry "Sampled textures without a key count as transient" (fun h ->
    render h 1u
    for id in 101u .. 163u do
        h.Create(id, 2u, 2u, rgba, target)
        render h id
    // All 64 slots now belong to attachments.
    loadTextures h bothStages
    loadBuffers h Pipe.BindVertexBuffer [ 20u ]
    let bare = stageWords vertexStage fragmentStage [] 0u 0u
    let full = stageWords vertexStage fragmentStage [ 20u ] 0u 0u
    let drawBare label =
        let calls = submitted h bare
        for id in bothStages do transient label id (texels id) calls
        shape label 17 16 calls.[0]
    drawBare "16 transient"
    h.RejectsEarly("17 transient", full)
    drawBare "16 transient again"
    same "releases with all slots pinned" 0 h.Released.Length

    // One texture gets the free slot, which leaves 16 and no room for its scratch texture.
    h.Destroy 101u
    h.FailSubmit -5
    rejects "failed copy" (fun () -> h.Submit full)
    let failed = h.Take()
    same "failed copy submissions" 1 failed.Length
    let id = List.exactlyOne (copyDestinations failed.[0])
    let key = copied "failed copy" [ wholeTexture id ] failed.[0]
    let retry = submitted h full
    same "retry submissions" 2 retry.Length
    check "retry copies before drawing" (not (isDraw retry.[0]))
    same "retry copy key" key (copied "retry" [ wholeTexture id ] retry.[0])
    let checkDraw label call =
        shape label 18 16 call
        same (label + " copies") [] (copyDestinations call)
        same (label + " key") key [ keyOf id call ]
        same (label + " vertices") (contents 20u) (snd (find 20u call))
        for other in bothStages do
            if other <> id then transient label other (texels other) [| call |]
    checkDraw "retry" retry.[1]
    let again = submitted h full
    same "warm submissions" 1 again.Length
    checkDraw "warm" again.[0]
    same "releases" 1 h.Released.Length)

// --- Cubes: sampler-only. With a key, filled by one copy per dirty face. Without, uploaded whole. ---

/// Writes a region of face `z`, in rows padded by four bytes, to the cube and to `faces`.
let writeFace (h: Host) id size (faces: byte[][]) z (x, y, w, height) seed =
    let row = int (4u * w)
    let stride = row + 4
    let data = Array.init (stride * int height) (fun i -> if i % stride < row then byte (seed + i) else 0xEEuy)
    for i in 0 .. int height - 1 do
        Buffer.BlockCopy(data, i * stride, faces.[z], int (4u * ((y + uint32 i) * size + x)), row)
    h.Transport.UploadResource(id, 0u, x, y, uint32 z, w, height, 1u, uint32 stride, data)
    Array.Fill(data, 0uy) // The transport must have its own copy.
/// The copies that bring these regions of `faces` to the GPU.
let faceFills id size (faces: byte[][]) regions =
    [ for z, (x, y, w, height) in regions do
        let rows = [ for i in y .. y + height - 1u -> Array.sub faces.[z] (int (4u * (i * size + x))) (int (4u * w)) ]
        yield id, uint32 z, (x, y, w, height), Array.concat rows ]
let blankFaces size = Array.init 6 (fun _ -> Array.zeroCreate<byte> (int (4u * size * size)))
let allFaces size = [ for z in 0 .. 5 -> z, (0u, 0u, size, size) ]
let copyLayers call =
    [ for p in packets call.Commands do
        if p.Cmd = ContextCmd.ResourceCopyRegion then yield call.Commands.[p.Offset + 5] ]
/// Those of the cube's fills that this call makes, which must be all it uploads.
let facesIn label fills call =
    let layers = copyLayers call
    let own = fills |> List.filter (fun (_, z, _, _) -> List.contains z layers)
    layersBeside 0 label own call |> ignore
    own
/// Submissions of which only the last draws. Together they make each fill once. Returns the key.
let facePieces label id fills (calls: Call[]) =
    same (label + " position of draws") [ calls.Length - 1 ] [ for i in 0 .. calls.Length - 1 do if isDraw calls.[i] then yield i ]
    let layers = [ for call in calls do for _, z, _, _ in facesIn label fills call do yield z ]
    same (label + " faces") (fills |> List.map (fun (_, z, _, _) -> z) |> List.sort) (List.sort layers)
    let key = keyOf id (Array.last calls)
    for call in calls do same (label + " key") key (keyOf id call)
    key
let fusedFaces label id fills (calls: Call[]) =
    same (label + " submissions") 1 calls.Length
    facePieces label id fills calls
/// Creates cube 2, fills all of it and draws with it to attachment 1. Returns its faces and key.
let loadCube (h: Host) size =
    h.CreateCube(2u, size, rgba)
    let faces = blankFaces size
    for z, region in allFaces size do writeFace h 2u size faces z region (40 * z)
    faces, fusedFaces "cube" 2u (faceFills 2u size faces (allFaces size)) (h.Draw(1u, [ 2u ]))

for name, format, code in [ "RGBA8", rgba, 2u; "BGRA8", bgra, 1u ] do
    test (name + " cube's first use fills six faces, also after a failure") (fun h ->
        h.Create(1u, 4u, 4u, rgba, target)
        h.CreateCube(2u, 4u, format)
        let words = drawWords 1u [ 2u ]
        let faces = blankFaces 4u
        writeFace h 2u 4u faces 3 (1u, 2u, 2u, 2u) 7
        h.Quiet "upload"
        // Zero everywhere else.
        let fills = faceFills 2u 4u faces (allFaces 4u)
        h.FailSubmit -5
        rejects "failed first use" (fun () -> h.Submit words)
        let key = fusedFaces "failed first use" 2u fills (h.Take())
        let retry = h.Draw(1u, [ 2u ])
        same "retry key" key (fusedFaces "retry" 2u fills retry)
        same "wire descriptor" [| 2u; Pipe.TextureCube; code; sampled; 4u; 4u; 384u; uint32 -key; 0u |] (fst (find 2u retry.[0]))
        same "warm key" key (warm "warm" 2u (h.Draw(1u, [ 2u ]))))

test "A cube that was never written samples as zero" (fun h ->
    h.Create(1u, 4u, 4u, rgba, target)
    h.CreateCube(2u, 4u, rgba)
    let zeros = faceFills 2u 4u (blankFaces 4u) (allFaces 4u)
    let key = fusedFaces "first use" 2u zeros (h.Draw(1u, [ 2u ]))
    same "warm key" key (warm "warm" 2u (h.Draw(1u, [ 2u ]))))

test "Unsupported cubes are rejected without taking the ID" (fun h ->
    let valid = cubeDesc 4u rgba
    for label, desc in [
        "not square", { valid with Height = 2u }
        "one layer", { valid with ArraySize = 1u }
        "seven layers", { valid with ArraySize = 7u }
        "depth 6", { valid with Depth = 6u }
        "mipmaps", { valid with LastLevel = 1u }
        "multisampling", { valid with NrSamples = 1u }
        "flags", { valid with Flags = 1u }
        "render target", { valid with Bind = sampled ||| target }
        "no sampler usage", { valid with Bind = 0u }
        "half float", { valid with Format = Pipe.FmtR16G16B16A16Float }
        "depth format", { valid with Format = Pipe.FmtZ32Float }
        "empty", cubeDesc 0u rgba
        "over 64 MiB", cubeDesc 1673u rgba
        "overflowing size", cubeDesc 65536u rgba ] do
        rejects label (fun () -> h.Transport.CreateResource(2u, desc))
    // The largest that fits. Never written, so it has no pixels anywhere.
    h.CreateCube(2u, 1672u, rgba)
    h.Destroy 2u
    h.CreateCube(2u, 4u, bgra))

test "Rejected cube transfers and uses leave it clean" (fun h ->
    h.Create(1u, 4u, 4u, rgba, target)
    h.Create(3u, 4u, 4u, rgba, target)
    render h 3u
    let _, key = loadCube h 4u
    let max = UInt32.MaxValue
    let data = bytes 4 4 200
    for label, (level, z, depth), (x, y, w, height), stride, length in [
        "face 6", (0u, 6u, 1u), (0u, 0u, 1u, 1u), 4u, 4
        "last face number", (0u, max, 1u), (0u, 0u, 1u, 1u), 4u, 4
        "level 1", (1u, 0u, 1u), (0u, 0u, 1u, 1u), 4u, 4
        "two faces", (0u, 0u, 2u), (0u, 0u, 1u, 1u), 4u, 64
        "no faces", (0u, 0u, 0u), (0u, 0u, 1u, 1u), 4u, 4
        "no columns", (0u, 0u, 1u), (0u, 0u, 0u, 1u), 4u, 4
        "no rows", (0u, 0u, 1u), (0u, 0u, 1u, 0u), 4u, 4
        "right edge", (0u, 5u, 1u), (3u, 0u, 2u, 1u), 8u, 8
        "bottom edge", (0u, 5u, 1u), (0u, 3u, 1u, 2u), 4u, 8
        "overflowing x", (0u, 0u, 1u), (max, 0u, 2u, 1u), 8u, 8
        "overflowing y", (0u, 0u, 1u), (0u, max, 1u, 2u), 4u, 8
        "overflowing row", (0u, 0u, 1u), (0u, 0u, 0x40000001u, 1u), 4u, 4
        "short stride", (0u, 0u, 1u), (0u, 0u, 2u, 2u), 7u, 64
        "overflowing stride", (0u, 0u, 1u), (0u, 0u, 1u, 2u), max, 64
        "missing byte", (0u, 5u, 1u), (1u, 1u, 2u, 2u), 12u, 19 ] do
        rejects label (fun () ->
            h.Transport.UploadResource(2u, level, x, y, z, w, height, depth, stride, Array.truncate length data))
    for z in [ 0u; 5u ] do
        rejects "download" (fun () -> h.Transport.DownloadResource(2u, 0u, 0u, 0u, z, 4u, 4u, 1u, 16u, Array.zeroCreate 64))
    rejects "export" (fun () -> h.Export 2u |> ignore)
    h.Quiet "rejected transfers"
    h.RejectsEarly("copy into a cube", copyWords 2u 0u 0u 3u 0u 0u 4u 4u)
    h.RejectsEarly("copy from a cube", copyWords 3u 0u 0u 2u 0u 0u 4u 4u)
    let surfaceWords = stream (fun cb -> cb.CreateSurface(surface 2u, 2u, rgba, 0u, 0u, 0u))
    h.RejectsEarly("cube attachment", Array.append surfaceWords (drawWords 2u []))
    same "key" key (warm "clean" 2u (h.Draw(1u, [ 2u ]))))

test "Dirty cube faces stay separate through a failed draw" (fun h ->
    h.Create(1u, 4u, 4u, rgba, target)
    let faces, key = loadCube h 4u
    writeFace h 2u 4u faces 0 (1u, 1u, 2u, 2u) 100
    writeFace h 2u 4u faces 5 (3u, 3u, 1u, 1u) 120 // The very last texel.
    h.Quiet "writes"
    let first = 0, (1u, 1u, 2u, 2u)
    h.FailSubmit -5
    rejects "failed draw" (fun () -> h.Submit(drawWords 1u [ 2u ]))
    same "failed key" key (fusedFaces "failed" 2u (faceFills 2u 4u faces [ first; 5, (3u, 3u, 1u, 1u) ]) (h.Take()))
    // Between the failure and the retry, one of them grows and another face joins.
    writeFace h 2u 4u faces 5 (1u, 3u, 1u, 1u) 140
    writeFace h 2u 4u faces 2 (0u, 0u, 1u, 3u) 160
    let fills = faceFills 2u 4u faces [ first; 2, (0u, 0u, 1u, 3u); 5, (1u, 3u, 3u, 1u) ]
    same "retry key" key (fusedFaces "retry" 2u fills (h.Draw(1u, [ 2u ])))
    same "clean key" key (warm "clean" 2u (h.Draw(1u, [ 2u ]))))

test "Cube faces go ahead of a draw that has no descriptors left for them" (fun h ->
    h.Create(1u, 2u, 2u, rgba, target)
    let faces, key = loadCube h 2u
    loadTextures h [ 3u .. 16u ]
    for ids in [ [ 3u .. 9u ]; [ 10u .. 16u ] ] do
        fused "textures" (List.map wholeTexture ids) (h.Draw(1u, ids)) |> ignore
    let dirty seed =
        let regions = [ 1, (1u, 0u, 1u, 2u); 3, (0u, 1u, 2u, 1u); 4, (1u, 1u, 1u, 1u) ]
        for z, region in regions do writeFace h 2u 2u faces z region (seed + z)
        faceFills 2u 2u faces regions

    // One scratch texture would be the 16th descriptor.
    let fills = dirty 100
    same "15 without scratch key" key (facePieces "15 without scratch" 2u fills (h.Draw(1u, [ 2u .. 15u ])))

    let full = drawWords 1u [ 2u .. 16u ]
    let fills = dirty 150
    h.FailSubmit 0
    h.FailSubmit -5
    rejects "failure after the first copy" (fun () -> h.Submit full)
    let failed = h.Take()
    same "failed submissions" 2 failed.Length
    check "copies before drawing" (not (isDraw failed.[0]))
    let current = facesIn "succeeded" fills failed.[0] |> List.map (fun (_, z, _, _) -> z)
    check "first submission copies" (not current.IsEmpty)
    facesIn "failed" fills failed.[1] |> ignore
    // Only what did not succeed is copied again.
    let remaining = fills |> List.filter (fun (_, z, _, _) -> not (List.contains z current))
    let retry = submitted h full
    same "retry key" key (facePieces "retry" 2u remaining retry)
    shape "retry" 16 0 (Array.last retry)
    same "retry copies while drawing" [] (copyLayers (Array.last retry))
    same "warm key" key (warm "warm" 2u (submitted h full))
    same "releases" 0 h.Released.Length)

test "An evicted cube uploads its current faces per draw until a slot is free" (fun h ->
    h.Create(1u, 2u, 2u, rgba, target)
    let faces, key = loadCube h 2u
    for id in 101u .. 163u do h.Create(id, 2u, 2u, rgba, target)
    for id in 101u .. 162u do render h id
    same "releases with 64 slots in use" 0 h.Released.Length
    writeFace h 2u 2u faces 4 (1u, 1u, 1u, 1u) 200 // Not on the GPU yet.
    render h 163u
    same "evicted cube" [| uint32 key |] h.Released
    let withoutSlot label =
        let calls = h.Draw(1u, [ 2u ])
        transient label 2u (Array.concat faces) calls
        check (label + " draws") (isDraw calls.[0])
        // The only upload, so it starts at 0.
        same (label + " descriptor") [| 2u; Pipe.TextureCube; 2u; sampled; 2u; 2u; 96u; 0u; 96u |] (fst (find 2u calls.[0]))
        same (label + " uploaded bytes") 96 (calls.[0].Uploads |> Array.sumBy Array.length)
        same (label + " copies") [] (copyLayers calls.[0])
        same (label + " releases") [| uint32 key |] h.Released
    withoutSlot "pending write"
    writeFace h 2u 2u faces 0 (0u, 1u, 2u, 1u) 220
    withoutSlot "later write"
    h.Destroy 101u
    let next = fusedFaces "rebind" 2u (faceFills 2u 2u faces (allFaces 2u)) (h.Draw(1u, [ 2u ]))
    check "rebound cube has a new key" (next <> key)
    h.FailRelease -7
    rejects "failed destroy" (fun () -> h.Destroy 2u)
    h.Destroy 2u
    same "retried destroy" (uint32 next) (Array.last h.Released))

// Needs all 64 slots, so this also fails if any test above leaked one.
geometry "Lanes share 64 leases, apart from textures, and never evict each other's" (fun last ->
    let data = bytes 4 3 7
    let ids = [ 2u .. 9u ]
    let lanes = [ for _ in 1 .. 8 -> Host(true) ]
    let draw upload (lane: Host) =
        let calls = lane.DrawBuffers(ids, 0u, 0u)
        [ for id in ids -> leased "full lane" id upload calls ]
    let keys = [
        for lane in lanes do
            lane.Create(1u, 2u, 2u, rgba, target)
            for id in ids do lane.Geometry(id, data)
            draw data lane ]
    last.Geometry(2u, data)
    for _ in 1 .. 2 do transient "65th lease" 2u data (last.DrawBuffers([ 2u ], 0u, 0u))
    sampler last 3u (bytes 2 2 50) |> ignore // Textures still have room.
    same "warm keys" keys (lanes |> List.map (draw Array.empty))
    same "releases" 0 (lanes |> List.sumBy (fun lane -> lane.Released.Length))
    lanes.Head.Destroy 2u
    leased "freed slot" 2u data (last.DrawBuffers([ 2u ], 0u, 0u)) |> ignore
    for lane in lanes do lane.Close())
