// Image-mode Gpu1Transport residency, eviction and copies, observed at the Gpu/1 boundary.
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

type Call = { Descriptors: uint32[][]; Commands: uint32[]; Uploads: byte[][]; Index: int }

let packets commands =
    match decodeAndValidateStream commands with
    | Ok packets -> packets
    | Error e -> raise (TestFailed e)

/// Checks one submission against the native limits, and that its commands use
/// exactly the resources it describes and only copy between valid regions.
let checkNative (call: Call) =
    let pages = call.Uploads |> Array.sumBy (fun upload -> (int64 upload.Length + 4095L) / 4096L)
    check "native limits" (call.Descriptors.Length <= 16 && call.Commands.Length <= 16376 && pages <= 16384L)
    let ids = call.Descriptors |> Array.map (fun d -> d.[0])
    check "resource IDs are positive" (ids |> Array.forall (fun id -> int id > 0))
    same "distinct resource IDs" ids.Length (Array.distinct ids).Length
    let used = HashSet<uint32>()
    for p in packets call.Commands do
        let at i = call.Commands.[p.Offset + i]
        if p.Cmd = ContextCmd.CreateObject && (p.ObjType = ObjectType.Surface || p.ObjType = ObjectType.SamplerView) then
            used.Add(at 2) |> ignore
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
            same "copy levels, layers and depth" [| 0u; 0u; 0u; 0u; 1u |] [| at 2; at 5; at 7; at 10; at 13 |]
            check "copy between distinct textures" (at 1 <> at 6)
            same "copy format" dst.[2] src.[2]
            check "copy destination is a render target" (dst.[3] &&& target <> 0u)
            check "copy source has contents" (int src.[7] < 0 || uploaded = int src.[6])
    same "resources used" (set ids) (set used)

/// Every key any transport has used. None may appear again after its release.
let allKeys = HashSet<uint32>()

/// Records one transport's submissions and checks the native key contract on each.
type Host() =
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
                same "persistent upload size" 0 size
                match owned.TryGetValue key with
                | true, first -> same "descriptor of a live key" first d
                | _ ->
                    check "key was released or belongs to another transport" (allKeys.Add key)
                    owned.Add(key, d)
            else
                same "upload offset" offset (int d.[7])
                offset <- offset + size
        let call = { Descriptors = descriptors; Commands = Array.copy commands; Uploads = Array.map Array.copy uploads; Index = index }
        checkNative call
        calls.Add call
        if duringSubmit.Count > 0 then
            let action = duringSubmit.Dequeue()
            action ()
        if submitFailures.Count > 0 then submitFailures.Dequeue() elif index >= 0 then 1 else 0)
    let release = Gpu1ReleaseTexture(fun key ->
        check "released a key this transport does not hold" (owned.ContainsKey key)
        let status = if releaseFailures.Count > 0 then releaseFailures.Dequeue() else 0
        if status = 0 || status = -3 then // -3: the driver has no such key
            owned.Remove key |> ignore
            released.Add key
        status)
    let gpu = Gpu1Transport(submit, release)
    let transport = gpu :> IVirglTransport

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
    member h.Destroy id =
        transport.DestroyResource id
        live.Remove id |> ignore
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
/// The call copies exactly these pixels into these regions, each from its own
/// scratch texture, before it samples or draws anything. Returns the keys.
let copied label (fills: (uint32 * (uint32 * uint32 * uint32 * uint32) * byte[]) list) call =
    let isCopy (p: DecodedCommand) = p.Cmd = ContextCmd.ResourceCopyRegion
    let all = packets call.Commands
    let copies = all |> List.takeWhile (fun p -> p.Cmd <> ContextCmd.SetSamplerViews && p.Cmd <> ContextCmd.DrawVbo) |> List.filter isCopy
    same (label + " copies") fills.Length (all |> List.filter isCopy |> List.length)
    same (label + " copies before first use") fills.Length copies.Length
    same (label + " image") -1 call.Index
    same (label + " uploaded bytes") (fills |> List.sumBy (fun (_, _, pixels) -> pixels.Length)) (call.Uploads |> Array.sumBy Array.length)
    let sources = copies |> List.map (fun p -> call.Commands.[p.Offset + 6])
    same (label + " scratch textures") fills.Length (List.distinct sources).Length
    [ for id, (x, y, w, h), pixels in fills do
        match copies |> List.tryFind (fun p -> call.Commands.[p.Offset + 1] = id) with
        | None -> raise (TestFailed(sprintf "%s: no copy into resource %d" label id))
        | Some p ->
            let source = call.Commands.[p.Offset + 6]
            same (label + " copy") (copyWords id x y source 0u 0u w h) call.Commands.[p.Offset .. p.Offset + p.PayloadLen]
            let d, upload = find source call
            check (label + " scratch has no key") (int d.[7] >= 0)
            same (label + " scratch size") (w, h) (d.[4], d.[5])
            same (label + " pixels") pixels upload
            yield keyOf id call ]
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

let test name body =
    let host = Host()
    body host
    host.Close()
    printfn "PASS %s" name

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
