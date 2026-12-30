// VirGL frontend: resource, clear, packet and state edges on the software device.
// for p in Frontends Render Software; do dotnet build src/$p; done
// dotnet fsi -I:$PWD/src/Core/bin/Debug/net10.0 -I:$PWD/src/Frontends/bin/Debug/net10.0 -I:$PWD/src/Render/bin/Debug/net10.0 -I:$PWD/src/Software/bin/Debug/net10.0 tests/VirglState.fsx
#r "Rbt.Gpu.Core.dll"
#r "Rbt.Gpu.Frontends.dll"
#r "Rbt.Gpu.Render.dll"
#r "Rbt.Gpu.Software.dll"

open System
open System.Collections.Generic
open Rbt.Gpu.Device
open Rbt.Gpu.Render

type Cmd = Protocol.Command
type Context = Rbt.Gpu.Frontends.Virgl.Context

let ensure label condition = if not condition then failwith label
let accept label = function Ok value -> value | Error message -> failwithf "%s: %s" label message
let reject label (call: unit -> Result<'a, string>) =
    let outcome = try call () with e -> failwithf "%s: threw instead of returning Error: %O" label e
    match outcome with
    | Error _ -> ()
    | Ok _ -> failwithf "%s: accepted" label

// --- device -------------------------------------------------------------------

/// Record every device object created and not yet destroyed on the wire.
let track (live: HashSet<string * uint64>) command =
    let add kind id = ensure (sprintf "%s %d created twice" kind id) (live.Add((kind, id)))
    let drop kind id = ensure (sprintf "%s %d destroyed while not live" kind id) (live.Remove((kind, id)))
    match command with
    | Cmd.CreateBuffer(h, _) -> add "buffer" h.Id
    | Cmd.DestroyBuffer h -> drop "buffer" h.Id
    | Cmd.CreateTexture(h, _) -> add "texture" h.Id
    | Cmd.DestroyTexture h -> drop "texture" h.Id
    | Cmd.CreateTextureView(h, _, _) -> add "view" h.Id
    | Cmd.DestroyTextureView h -> drop "view" h.Id
    | Cmd.CreateSampler(h, _) -> add "sampler" h.Id
    | Cmd.DestroySampler h -> drop "sampler" h.Id
    | Cmd.CreateShaderModule(h, _) -> add "shader" h.Id
    | Cmd.DestroyShaderModule h -> drop "shader" h.Id
    | Cmd.CreateBindGroupLayout(h, _) -> add "layout" h.Id
    | Cmd.DestroyBindGroupLayout h -> drop "layout" h.Id
    | Cmd.CreateBindGroup(h, _) -> add "group" h.Id
    | Cmd.DestroyBindGroup h -> drop "group" h.Id
    | Cmd.CreateRenderPipeline(h, _) -> add "render pipeline" h.Id
    | Cmd.DestroyRenderPipeline h -> drop "render pipeline" h.Id
    | Cmd.CreateComputePipeline(h, _) -> add "compute pipeline" h.Id
    | Cmd.DestroyComputePipeline h -> drop "compute pipeline" h.Id
    | _ -> ()

/// Run body with `count` contexts sharing one client, then require that disposing
/// the contexts alone destroys everything they created. The body's first argument joins all
/// outstanding batches and returns this test's ReadBuffer calls and bytes so far. The body
/// returns details to print with the result.
let monitored name count (body: (unit -> int * uint64) -> IGpuDevice -> Context[] -> string) =
    let live = HashSet<string * uint64>()
    let mostLive = ref 0
    let readCalls, readBytes = ref 0, ref 0UL
    use connection = new Provider.Connection(Rbt.Gpu.Software.SoftwareDevice.create () |> accept "software device")
    let execute (batch: Protocol.Batch) =
        for command in Codec.decode batch.Commands |> accept "decode forwarded batch" do
            track live command
            mostLive.Value <- max mostLive.Value live.Count
            match command with
            | Cmd.ReadBuffer(_, _, length) ->
                readCalls.Value <- readCalls.Value + 1
                readBytes.Value <- readBytes.Value + uint64 length
            | _ -> ()
        connection.Execute batch
    use ring = new Transport.Ring(4, execute)
    use client = Client.create (ring :> Protocol.ITransport)
    let contexts = Array.init count (fun _ -> new Context(client))
    let reads () =
        client.WaitIdle()
        readCalls.Value, readBytes.Value
    let details = body reads client contexts
    for ctx in contexts do ctx.Dispose()
    // Joins all outstanding batches, so live is no longer being written.
    client.WaitIdle()
    ensure (name + ": no device objects were observed") (mostLive.Value > 0)
    ensure (sprintf "%s: leaked %A" name (Seq.toList live)) (live.Count = 0)
    printfn "PASS: %s%s" name details

let test name count (body: IGpuDevice -> Context[] -> unit) =
    monitored name count (fun _ client contexts ->
        body client contexts
        "")

// --- wire ---------------------------------------------------------------------

/// A packet whose declared length need not match its payload.
let raw (opcode: uint32) (objectType: uint32) (length: int) (payload: uint32[]) =
    Array.append [| opcode ||| (objectType <<< 8) ||| (uint32 length <<< 16) |] payload
let packet opcode objectType payload = raw opcode objectType (Array.length payload) payload

let surface handle resource = packet 1u 8u [| handle; resource; 67u; 0u; 0u |]
let dsa handle = packet 1u 3u [| handle; 0u; 0u; 0u; 0u |]
let destroySurface handle = packet 3u 8u [| handle |]
let framebuffer (surfaces: uint32[]) = packet 5u 0u (Array.append [| uint32 surfaces.Length; 0u |] surfaces)
let clearWords (color: byte[]) =
    Array.concat [ [| 4u |]
                   color |> Array.map (fun c -> BitConverter.SingleToUInt32Bits(float32 c / 255.f))
                   [| 0u; 0u; 0u |] ]
let clear color = packet 7u 0u (clearWords color)
let setSub id = packet 28u 0u [| id |]
let createSub id = packet 29u 0u [| id |]
let destroySub id = packet 30u 0u [| id |]
/// Width and height, then layers and samples, as 16-bit halves.
let noAttachWith width height layers samples =
    packet 38u 0u [| width ||| (height <<< 16); layers ||| (samples <<< 16) |]
let noAttach width height = noAttachWith width height 0u 0u
let one = BitConverter.SingleToUInt32Bits 1.f
/// Replaces all four channels of the first color target.
let blend handle bits = packet 1u 1u [| handle; bits; 0u; 0x78000000u; 0u; 0u; 0u; 0u; 0u; 0u; 0u |]
let rasterizer handle bits = packet 1u 2u [| handle; bits; one; 0u; 0xFFFFu; one; 0u; 0u; 0u |]
/// What Mesa sends: depth_clip, the point sprite modes and half_pixel_center.
let mesaRasterizer = 0x200000C2u
let scissorBit, bottomEdgeBit = 1u <<< 14, 1u <<< 30
let endTransfers payload = packet 44u 0u payload
/// First slot, then offset, size and resource for one buffer.
let atomicBuffer offset size resource = packet 40u 0u [| 0u; offset; size; resource |]
/// One word: the front reference in bits 0 to 7 and the back one in bits 8 to 15.
let stencilRefs words = packet 13u 0u words
/// One word. The targets are single sampled, so only bit 0 names a sample.
let sampleMask words = packet 24u 0u words
let submit (ctx: Context) packets = ctx.Submit(Array.concat packets)

// --- 4x3 RGBA8 render targets ---------------------------------------------------

let red, green, blue, white =
    [| 255uy; 0uy; 0uy; 255uy |], [| 0uy; 255uy; 0uy; 255uy |], [| 0uy; 0uy; 255uy; 255uy |], Array.create 4 255uy
let solid (color: byte[]) = Array.concat (Array.replicate 12 color)
/// Every byte differs, so swapped channels, rows or columns are visible.
let pattern = Array.init 48 (fun i -> byte (i * 5 + 1))
let max32 = UInt32.MaxValue

// id, target, format, bind, width, height, depth, arraySize, lastLevel, nrSamples, flags
let textureArgs id = [| id; 2u; 67u; 2u; 4u; 3u; 1u; 1u; 0u; 0u; 0u |]
let bufferArgs id = [| id; 0u; 64u; 16u; 64u; 1u; 1u; 1u; 0u; 0u; 0u |]
let create (ctx: Context) (a: uint32[]) =
    ctx.CreateResource(a.[0], a.[1], a.[2], a.[3], a.[4], a.[5], a.[6], a.[7], a.[8], a.[9], a.[10])

// level, x, y, z, width, height, depth, stride, layerStride
let transfer (ctx: Context) id (a: uint32[]) (data: byte[]) =
    ctx.TransferWrite(id, a.[0], a.[1], a.[2], a.[3], a.[4], a.[5], a.[6], a.[7], a.[8], data)
let whole = [| 0u; 0u; 0u; 0u; 4u; 3u; 1u; 16u; 48u |]

let texture ctx id data =
    create ctx (textureArgs id) |> accept (sprintf "create texture %d" id)
    transfer ctx id whole data |> accept (sprintf "upload texture %d" id)

let expect label (ctx: Context) (id: uint32) (expected: byte[]) =
    let actual: byte[] = ctx.Readback id |> accept (label + ": readback")
    ensure (sprintf "%s: read %d bytes, expected %d" label actual.Length expected.Length) (actual.Length = expected.Length)
    match Seq.tryFind (fun at -> actual.[at] <> expected.[at]) (seq { 0 .. expected.Length - 1 }) with
    | Some at -> failwithf "%s: byte %d is %d, expected %d" label at actual.[at] expected.[at]
    | Option.None -> ()

// --- tests --------------------------------------------------------------------

let isolation () =
    test "contexts sharing a client are isolated" 2 (fun client contexts ->
        let a, b = contexts.[0], contexts.[1]
        for ctx, color in [ a, red; b, blue ] do
            texture ctx 1u pattern
            submit ctx [ surface 10u 1u; framebuffer [| 10u |]; clear color ] |> accept "clear own target"
        expect "a after b's clear" a 1u (solid red)
        expect "b" b 1u (solid blue)
        // The bound framebuffer is per context too.
        submit a [ clear green ] |> accept "clear a's bound target"
        expect "a cleared again" a 1u (solid green)
        expect "b after a's clear" b 1u (solid blue)

        // Names that exist only in a are missing in b.
        texture a 2u pattern
        submit a [ surface 12u 2u ] |> accept "a's second surface"
        reject "foreign readback" (fun () -> b.Readback 2u)
        reject "foreign transfer" (fun () -> transfer b 2u whole (solid white))
        reject "foreign resource destroy" (fun () -> b.DestroyResource 2u)
        reject "surface on a foreign resource" (fun () -> submit b [ surface 13u 2u ])
        reject "foreign surface" (fun () -> submit b [ framebuffer [| 12u |]; clear white ])
        expect "a's private texture" a 2u pattern
        expect "b after rejections" b 1u (solid blue)

        b.DestroyResource 1u |> accept "destroy b's texture"
        reject "readback after destroy" (fun () -> b.Readback 1u)
        reject "second destroy" (fun () -> b.DestroyResource 1u)
        expect "a after b's destroy" a 1u (solid green)
        b.Dispose()
        submit a [ clear white ] |> accept "a after b's disposal"
        expect "a after b's disposal" a 1u (solid white)
        // The caller still owns the device.
        use c = new Context(client)
        reject "resource from an earlier context" (fun () -> c.Readback 1u)
        texture c 1u pattern
        expect "context created after a disposal" c 1u pattern)

let descriptors () =
    test "resource descriptors" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        texture ctx 1u pattern
        let bad label (args: uint32[]) changes =
            let args = Array.copy args
            for index, value in changes do args.[index] <- value
            reject label (fun () -> create ctx args)
        let badTexture label changes = bad ("texture " + label) (textureArgs 5u) changes
        let badBuffer label changes = bad ("buffer " + label) (bufferArgs 5u) changes
        bad "duplicate id" (textureArgs 1u) []
        bad "duplicate id of another type" (bufferArgs 1u) []
        badTexture "id 0" [ 0, 0u ]
        badTexture "target" [ 1, 99u ]
        badTexture "format 0" [ 2, 0u ]
        badTexture "format" [ 2, max32 ]
        badTexture "width 0" [ 4, 0u ]
        badTexture "height 0" [ 5, 0u ]
        badTexture "depth 0" [ 6, 0u ]
        badTexture "depth 2" [ 6, 2u ]
        badTexture "array size 0" [ 7, 0u ]
        badTexture "array size 2" [ 7, 2u ]
        badTexture "last level" [ 8, 32u ]
        badTexture "sample count" [ 9, 3u ]
        badTexture "flags" [ 10, 0x80000000u ]
        badTexture "maximum size" [ 4, max32; 5, max32 ]
        badTexture "maximum height" [ 5, max32 ]
        // width * height, and then width * height * 4, are 0 modulo 2^32.
        badTexture "wrapping area" [ 4, 65536u; 5, 65536u ]
        badTexture "wrapping byte size" [ 4, 0x40000000u; 5, 1u ]
        badBuffer "width 0" [ 4, 0u ]
        badBuffer "height 2" [ 5, 2u ]
        badBuffer "maximum size" [ 4, max32 ]
        reject "rejected id became readable" (fun () -> ctx.Readback 5u)
        expect "original after duplicates" ctx 1u pattern
        // Rejection neither reserves the id nor damages the shared device.
        texture ctx 5u (solid green)
        expect "id reused after rejection" ctx 5u (solid green))

let transfers () =
    test "transfer bounds" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        texture ctx 1u pattern
        let data = solid white
        let bad label changes length =
            let args = Array.copy whole
            for index, value in changes do args.[index] <- value
            reject ("transfer " + label) (fun () -> transfer ctx 1u args data.[0 .. length - 1])
        bad "level" [ 0, 1u ] 48
        bad "past the right edge" [ 1, 1u ] 48
        bad "starting at the right edge" [ 1, 4u; 4, 1u ] 48
        bad "wrapping x" [ 1, max32; 4, 2u ] 48
        bad "past the bottom edge" [ 2, 1u ] 48
        bad "wrapping y" [ 2, max32 - 1u ] 48
        bad "z" [ 3, 1u ] 48
        bad "wrapping z" [ 3, max32; 6, 2u ] 48
        bad "depth" [ 6, 2u ] 48
        bad "maximum width" [ 4, max32 ] 48
        bad "maximum height" [ 5, max32 ] 48
        bad "short stride" [ 7, 12u ] 48
        bad "wrapping stride" [ 7, 0x80000000u; 8, 0u ] 48 // 2 * stride = 0 modulo 2^32
        bad "short data" [] 47
        bad "empty data" [] 0
        reject "transfer to a missing resource" (fun () -> transfer ctx 99u whole data)
        expect "texture after rejected transfers" ctx 1u pattern

        // An interior 2x2 box whose rows carry 4 bytes of padding.
        let box = Array.init 24 (fun i -> byte (200 + i))
        transfer ctx 1u [| 0u; 1u; 1u; 0u; 2u; 2u; 1u; 12u; 24u |] box |> accept "interior transfer"
        let expected = Array.copy pattern
        for row in 0 .. 1 do Array.blit box (row * 12) expected ((row + 1) * 16 + 4) 8
        expect "interior transfer" ctx 1u expected

        create ctx (bufferArgs 2u) |> accept "create vertex buffer"
        let write x size = transfer ctx 2u [| 0u; x; 0u; 0u; size; 1u; 1u; 0u; 0u |] data.[0 .. int size - 1]
        write 0u 48u |> accept "vertex buffer start"
        write 56u 8u |> accept "vertex buffer end"
        reject "vertex buffer overrun" (fun () -> write 60u 8u)
        reject "vertex buffer end offset" (fun () -> write 64u 4u)
        reject "vertex buffer wrapping offset" (fun () -> write 0xFFFFFFFCu 8u)
        expect "texture after buffer writes" ctx 1u expected)

/// An object created before its id was reused must never reach the id's new owner.
/// Stale references are always refused, and refusal changes neither owner's pixels.
let staleReferences () =
    test "stale references" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        texture ctx 1u pattern
        submit ctx [ surface 10u 1u; framebuffer [| 10u |]; clear red ] |> accept "first owner"
        expect "first owner" ctx 1u (solid red)
        ctx.DestroyResource 1u |> accept "destroy bound resource"
        reject "clear of a destroyed resource" (fun () -> submit ctx [ clear green ])
        texture ctx 1u pattern
        reject "stale framebuffer clear" (fun () -> submit ctx [ clear green ])
        expect "new resource after a stale framebuffer clear" ctx 1u pattern
        reject "stale surface bind" (fun () -> submit ctx [ framebuffer [| 10u |] ])
        reject "stale surface clear" (fun () -> submit ctx [ framebuffer [| 10u |]; clear green ])
        expect "new resource after a stale surface clear" ctx 1u pattern
        submit ctx [ surface 11u 1u; framebuffer [| 11u |]; clear blue ] |> accept "new surface on reused id"
        expect "new surface on reused id" ctx 1u (solid blue)

        // Surface 11 now names texture 2, but the framebuffer was set from the old one.
        texture ctx 2u pattern
        submit ctx [ destroySurface 11u; surface 11u 2u ] |> accept "reuse surface id"
        reject "framebuffer of a reused surface id" (fun () -> submit ctx [ clear green ])
        expect "new surface after a stale framebuffer clear" ctx 2u pattern
        expect "old target after a stale framebuffer clear" ctx 1u (solid blue)
        submit ctx [ framebuffer [| 11u |]; clear white ] |> accept "rebind reused surface"
        expect "rebound surface" ctx 2u (solid white)
        expect "old target after rebinding" ctx 1u (solid blue))

/// Subcontexts share their context's resources, but not its objects or bindings.
let subcontexts () =
    test "subcontexts are isolated" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        let targets label (colors: byte[][]) =
            colors |> Array.iteri (fun i pixels -> expect (sprintf "%s: texture %d" label (i + 1)) ctx (uint32 i + 1u) pixels)
        for id in 1u .. 3u do texture ctx id pattern
        // Creating a subcontext does not switch to it.
        submit ctx [ surface 10u 1u; framebuffer [| 10u |]; createSub 1u; clear green ] |> accept "default subcontext"
        targets "default subcontext" [| solid green; pattern; pattern |]

        submit ctx [ setSub 1u ] |> accept "switch to 1"
        reject "inherited framebuffer" (fun () -> submit ctx [ clear red ])
        reject "foreign surface" (fun () -> submit ctx [ framebuffer [| 10u |]; clear red ])
        targets "foreign bindings" [| solid green; pattern; pattern |]
        // Handle 10 names a different target in each subcontext.
        submit ctx [ surface 10u 2u; surface 11u 2u; framebuffer [| 10u |]; clear blue ] |> accept "subcontext 1"
        submit ctx [ createSub 2u; setSub 2u; surface 10u 3u; framebuffer [| 10u |]; clear white ] |> accept "subcontext 2"
        targets "same handle" [| solid green; solid blue; solid white |]
        submit ctx [ setSub 1u; clear red ] |> accept "switch back to 1"
        targets "restored framebuffer" [| solid green; solid red; solid white |]

        // A rejected stream does not switch either.
        reject "surface of subcontext 1 in 2" (fun () -> submit ctx [ setSub 2u; clear green; framebuffer [| 11u |] ])
        submit ctx [ clear blue ] |> accept "still in 1"
        targets "rejected switch" [| solid green; solid blue; solid white |]

        submit ctx [ destroySub 2u; clear red ] |> accept "destroy inactive subcontext"
        targets "inactive destroy" [| solid green; solid red; solid white |]
        submit ctx [ destroySub 1u; clear blue ] |> accept "destroy active subcontext"
        targets "active destroy returns to default" [| solid blue; solid red; solid white |]

        submit ctx [ createSub 1u; setSub 1u ] |> accept "recreate 1"
        reject "revived framebuffer" (fun () -> submit ctx [ clear green ])
        for handle in [ 10u; 11u ] do
            reject (sprintf "revived surface %d" handle) (fun () -> submit ctx [ framebuffer [| handle |]; clear green ])
        targets "recreated subcontext" [| solid blue; solid red; solid white |]
        submit ctx [ surface 10u 3u; framebuffer [| 10u |]; clear green ] |> accept "reuse handle in recreated 1"
        targets "reused handle" [| solid blue; solid red; solid green |]

        // Replacing a resource also invalidates the bindings of inactive subcontexts.
        ctx.DestroyResource 1u |> accept "destroy resource bound in the default subcontext"
        texture ctx 1u pattern
        submit ctx [ destroySub 1u ] |> accept "return to default"
        reject "stale framebuffer in default" (fun () -> submit ctx [ clear white ])
        reject "stale surface in default" (fun () -> submit ctx [ framebuffer [| 10u |]; clear white ])
        targets "replaced resource" [| pattern; solid red; solid green |])

/// Each bad packet follows a valid prefix, none of which may take effect.
let atomicSubmit () =
    test "rejected submissions are atomic" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        texture ctx 1u pattern
        texture ctx 2u pattern
        create ctx (bufferArgs 3u) |> accept "create vertex buffer"
        submit ctx [ surface 10u 1u; dsa 30u; framebuffer [| 10u |]; clear white ] |> accept "initial state"
        expect "initial state" ctx 1u (solid white)
        let prefix = [ stencilRefs [| 0xFFFFu |]; sampleMask [| 1u |]
                       surface 20u 2u; framebuffer [| 20u |]; clear green; destroySurface 10u ]
        let badSurface format level layers = packet 1u 8u [| 40u; 2u; format; level; layers |]
        let inlineWrite (x: uint32) (width: uint32) =
            packet 9u 0u [| 1u; 0u; 0u; 16u; 0u; x; 0u; 0u; width; 1u; 1u; 0u; 0u |]
        let cases =
            [ // framing
              "truncated payload", raw 7u 0u 8 [| 4u; 0u; 0u |]
              "missing payload", raw 7u 0u 8 [||]
              "maximum length", raw 7u 0u 0xFFFF (clearWords green)
              "unknown opcode", raw 255u 0u 0 [||]
              "unknown opcode with payload", packet 200u 0u [| 1u; 2u |]
              "null object type", packet 1u 0u [| 40u |]
              "unknown object type", packet 1u 200u [| 40u |]
              // lengths that are framed correctly but wrong for the command
              "short clear", packet 7u 0u (Array.take 7 (clearWords green))
              "long clear", packet 7u 0u (Array.append (clearWords green) [| 0u |])
              "short surface", packet 1u 8u [| 40u; 2u; 67u; 0u |]
              "long surface", packet 1u 8u [| 40u; 2u; 67u; 0u; 0u; 0u |]
              "empty framebuffer packet", packet 5u 0u [||]
              "framebuffer count above payload", packet 5u 0u [| 2u; 0u; 20u |]
              "framebuffer count below payload", packet 5u 0u [| 1u; 0u; 20u; 20u |]
              "wrapping framebuffer count", packet 5u 0u [| max32 |] // 2 + count = 1 modulo 2^32
              "too many color targets", framebuffer (Array.create 9 20u)
              "partial vertex buffer", packet 6u 0u [| 16u; 0u |]
              // missing names and wrong types
              "surface handle 0", surface 0u 2u
              "surface on a missing resource", surface 40u 99u
              "surface on a buffer", surface 40u 3u
              "surface format", badSurface max32 0u 0u
              "surface level", badSurface 67u 1u 0u
              "surface layer", badSurface 67u 0u 0x00010001u
              "missing surface", framebuffer [| 99u |]
              "destroyed surface", framebuffer [| 10u |]
              "DSA as a color target", framebuffer [| 30u |]
              "missing DSA", packet 2u 3u [| 99u |]
              "DSA bound as blend", packet 2u 1u [| 30u |]
              "missing vertex buffer", packet 6u 0u [| 16u; 0u; 99u |]
              "texture as a vertex buffer", packet 6u 0u [| 16u; 0u; 1u |]
              "inline write with a wrapping offset", inlineWrite max32 2u
              "inline write with missing data", inlineWrite 0u 4u
              // the prefix binds a 4x3 framebuffer
              "no-attach width", noAttach 5u 3u
              "no-attach height", noAttach 4u 2u
              "short no-attach", packet 38u 0u [| 4u ||| (3u <<< 16) |]
              "no-attach layers", noAttachWith 4u 3u 2u 0u
              "no-attach samples", noAttachWith 4u 3u 0u 2u
              "no-attach without a color target", Array.append (framebuffer [||]) (noAttach 4u 3u)
              "dithering", blend 40u 4u
              "END_TRANSFERS with a payload", endTransfers [| 0u |]
              "bound atomic buffer", atomicBuffer 0u 16u 3u
              "missing atomic buffer", atomicBuffer 0u 16u 99u
              "partial atomic buffer", packet 40u 0u [| 0u; 0u; 0u |]
              "empty stencil references", stencilRefs [||]
              "long stencil references", stencilRefs [| 0u; 0u |]
              "stencil reference bit 16", stencilRefs [| 0x10000u |]
              "maximum stencil references", stencilRefs [| max32 |]
              "empty sample mask", sampleMask [||]
              "long sample mask", sampleMask [| 1u; 1u |]
              "sample mask 0", sampleMask [| 0u |]
              "sample mask without sample 0", sampleMask [| 2u |]
              "create subcontext 0", createSub 0u
              "destroy subcontext 0", destroySub 0u
              "empty subcontext create", packet 29u 0u [||]
              "long subcontext create", packet 29u 0u [| 1u; 0u |]
              "typed subcontext create", packet 29u 1u [| 1u |] ]
        cases |> List.iteri (fun i (label, bad) ->
            reject label (fun () -> submit ctx (prefix @ [ bad ]))
            expect (label + ": bound target") ctx 1u (solid (if i = 0 then white elif i % 2 = 1 then red else blue))
            expect (label + ": prefix target") ctx 2u pattern
            reject (label + ": prefix surface survived") (fun () -> submit ctx [ framebuffer [| 20u |] ])
            // Without rebinding, a clear still reaches the original target.
            submit ctx [ clear (if i % 2 = 0 then red else blue) ] |> accept (label + ": original framebuffer")
            expect (label + ": original framebuffer") ctx 1u (solid (if i % 2 = 0 then red else blue))
            expect (label + ": prefix binding survived") ctx 2u pattern
            submit ctx [ framebuffer [| 10u |] ] |> accept (label + ": original surface"))
        // The prefix is valid by itself, so only the bad packets caused the rejections.
        // Likewise opcodes 38, 40 and 44 are supported when they change nothing, and the
        // blend state without the one bit that was at fault. The bottom edge rule is only
        // checked against the viewport by draws, so creating the state is accepted.
        submit ctx [ rasterizer 40u (mesaRasterizer ||| bottomEdgeBit); blend 41u 0u
                     stencilRefs [| 0u |]; sampleMask [| 1u |]
                     noAttach 4u 3u; atomicBuffer 0u 0u 0u; endTransfers [||]; clear white ] |> accept "final clear"
        submit ctx prefix |> accept "prefix alone"
        expect "prefix alone" ctx 2u (solid green)
        expect "old target after prefix" ctx 1u (solid white)
        reject "surface destroyed by prefix" (fun () -> submit ctx [ framebuffer [| 10u |] ]))

/// Stage is 0 for vertex and 1 for fragment.
let shader handle stage (text: string) =
    let bytes = Array.zeroCreate<byte> ((text.Length + 4) / 4 * 4) // terminated and padded
    System.Text.Encoding.ASCII.GetBytes(text, 0, text.Length, bytes, 0) |> ignore
    let words = Array.init (bytes.Length / 4) (fun i -> BitConverter.ToUInt32(bytes, 4 * i))
    packet 1u 4u (Array.append [| handle; stage; uint32 text.Length + 1u; 65536u; 0u |] words)
let destroyShader handle = packet 3u 4u [| handle |]

/// Zero-area triangles are still charged for the whole target, so this stays fast.
let overdraw () =
    test "overdraw is bounded" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        create ctx [| 1u; 2u; 67u; 2u; 1024u; 1024u; 1u; 1u; 0u; 0u; 0u |] |> accept "create target"
        create ctx (bufferArgs 2u) |> accept "create vertex buffer"
        let vertex = [| 0.f; 0.f; 0.f; 1.f |] |> Array.collect BitConverter.GetBytes
        transfer ctx 2u [| 0u; 0u; 0u; 0u; 16u; 1u; 1u; 0u; 0u |] vertex |> accept "upload vertex"
        let half, center = BitConverter.SingleToUInt32Bits 0.5f, BitConverter.SingleToUInt32Bits 512.f
        submit ctx
            [ surface 10u 1u; framebuffer [| 10u |]
              blend 11u 0u; packet 2u 1u [| 11u |]
              rasterizer 12u mesaRasterizer; packet 2u 2u [| 12u |]
              dsa 13u; packet 2u 3u [| 13u |]
              packet 1u 5u [| 14u; 0u; 0u; 0u; 31u |]; packet 2u 5u [| 14u |] // one float4 from slot 0
              shader 15u 0u "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\nMOV OUT[0], IN[0]\nEND\n"; packet 31u 0u [| 15u; 0u |]
              shader 16u 1u "FRAG\nDCL OUT[0], COLOR\nIMM[0] FLT32 {1, 1, 1, 1}\nMOV OUT[0], IMM[0]\nEND\n"; packet 31u 0u [| 16u; 1u |]
              packet 4u 0u [| 0u; center; center; half; center; center; half |]
              packet 6u 0u [| 0u; 0u; 2u |] ] |> accept "draw state" // stride 0: every vertex is the same
        let triangles count = packet 8u 0u [| 0u; 3u * count; 4u; 0u; 1u; 0u; 0u; 0u; 0u; 0u; max32; 0u |]
        // 2^27 candidate fragments cover this target 128 times.
        submit ctx [ triangles 128u ] |> accept "whole budget"
        reject "one draw over budget" (fun () -> submit ctx [ triangles 129u ])
        reject "two draws over budget" (fun () -> submit ctx [ triangles 128u; triangles 1u ])
        reject "clear over budget" (fun () -> submit ctx [ clear red; triangles 128u ])
        reject "most triangles the vertex limit allows"(fun () -> submit ctx [ triangles 1398101u ])
        submit ctx [ clear red; triangles 127u ] |> accept "budget is per stream")

let shaderBudgets () =
    test "shader memory is bounded" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        texture ctx 1u pattern
        // Each ADD takes 4 extracts, a compose, a constant and the sum: 7 instructions and
        // 7 values, so about 2800 units of the 32768 per sub-context and 65536 per stream.
        let body = String.replicate 200 "ADD TEMP[0], TEMP[0].yxzw, IMM[0]\n"
        let text =
            "FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\nIMM[0] FLT32 {1, 1, 1, 1}\nMOV TEMP[0], IMM[0]\n"
            + body + "MOV OUT[0], TEMP[0]\nEND\n"
        let handles count = [ 100u .. 99u + count ]
        let creates count = handles count |> List.map (fun handle -> shader handle 1u text)
        let destroys count = handles count |> List.map destroyShader
        let cycles count = List.init count (fun _ -> [ shader 100u 1u text; destroyShader 100u ]) |> List.concat
        reject "too much live shader code" (fun () -> submit ctx (creates 16u))
        // More in total than a sub-context may hold, unless destruction gives it back.
        for i in 1 .. 3 do
            submit ctx (creates 8u) |> accept (sprintf "create shaders %d" i)
            reject "live shaders of earlier streams" (fun () -> submit ctx [ for handle in 200u .. 207u -> shader handle 1u text ])
            submit ctx (destroys 8u) |> accept (sprintf "destroy shaders %d" i)
        submit ctx (cycles 16) |> accept "create and destroy within the stream limit"
        reject "create and destroy beyond the stream limit" (fun () -> submit ctx (cycles 32))
        submit ctx (creates 8u) |> accept "create after rejection")

// --- sampling -------------------------------------------------------------------

/// Bind is 2 for a render target, 8 for a sampled texture and 10 for both.
let formatTexture format ctx id bind width height data =
    create ctx [| id; 2u; format; bind; width; height; 1u; 1u; 0u; 0u; 0u |] |> accept (sprintf "create texture %d" id)
    transfer ctx id [| 0u; 0u; 0u; 0u; width; height; 1u; 0u; 0u |] data |> accept (sprintf "upload texture %d" id)
let boundTexture ctx id bind width height data = formatTexture 67u ctx id bind width height data

/// Resource, format and target, layers, levels, identity swizzle.
let viewWords handle resource = [| handle; resource; 0x02000043u; 0u; 0u; 0x688u |]
let view handle resource = packet 1u 6u (viewWords handle resource)
/// Nearest filtering without mipmaps, clamped to the edge.
let samplerWords handle =
    [| handle; 2u ||| (2u <<< 3) ||| (2u <<< 6) ||| (2u <<< 11); 0u; 0u; BitConverter.SingleToUInt32Bits 1000.f; 0u; 0u; 0u; 0u |]
let sampler handle = packet 1u 7u (samplerWords handle)
/// Stage is 0 for vertex and 1 for fragment. Handles fill consecutive slots from start.
let setViewsAt stage start handles = packet 10u 0u (Array.append [| stage; start |] handles)
let setSamplersAt stage start handles = packet 18u 0u (Array.append [| stage; start |] handles)
/// Fragment stage, slot 0.
let setViews handle = setViewsAt 1u 0u [| handle |]
let setSamplers handle = setSamplersAt 1u 0u [| handle |]
let blendTarget handle word = packet 1u 1u [| handle; 0u; 0u; word; 0u; 0u; 0u; 0u; 0u; 0u; 0u |]
/// ONE, ONE_MINUS_SRC_ALPHA for color and alpha.
let overWord = 1u ||| (1u <<< 4) ||| (0x13u <<< 9) ||| (1u <<< 17) ||| (0x13u <<< 22) ||| 0x78000000u
let blendOver handle = blendTarget handle overWord
/// Copies the texture at this slot to the color output.
let sampleShader handle slot =
    shader handle 1u
        (sprintf "FRAG\nDCL IN[0], GENERIC[0], PERSPECTIVE\nDCL OUT[0], COLOR\nDCL SAMP[%d]\nDCL SVIEW[%d], 2D, FLOAT\n  0: TEX OUT[0], IN[0].xyyy, SAMP[%d], 2D\n  1: END\n" slot slot slot)
let useFragment handle = packet 31u 0u [| handle; 1u |]
let draw = packet 8u 0u [| 0u; 3u; 4u; 0u; 1u; 0u; 0u; 0u; 0u; 0u; max32; 0u |]
let clearAndDraw color = [ clear color; draw ]

let transparent = Array.zeroCreate<byte> 4
/// Two premultiplied 2x2 textures, and each of them over opaque blue.
let texelsA = Array.concat [ [| 128uy; 0uy; 0uy; 128uy |]; [| 0uy; 64uy; 0uy; 64uy |]; white; transparent ]
let texelsB = Array.concat [ [| 0uy; 128uy; 0uy; 128uy |]; red; transparent; [| 32uy; 0uy; 0uy; 32uy |] ]
let overBlueA = Array.concat [ [| 128uy; 0uy; 127uy; 255uy |]; [| 0uy; 64uy; 191uy; 255uy |]; white; blue ]
let overBlueB = Array.concat [ [| 0uy; 128uy; 127uy; 255uy |]; red; blue; [| 32uy; 0uy; 223uy; 255uy |] ]
/// The triangle's UV equals its position, so it runs from -1 to 1 across the target. With
/// clamping, only the last column and the last row reach the second texel of an axis.
let spread (texels: byte[]) =
    Array.concat [ for y in 0 .. 2 do
                       for x in 0 .. 3 do
                           let at = (if y = 2 then 8 else 0) + (if x = 3 then 4 else 0)
                           yield texels.[at .. at + 3] ]

/// Target 1 (surface 10), sampled texture 2 (view 20, sampler 21) and all draw state.
let samplingScene ctx texels =
    boundTexture ctx 1u 10u 4u 3u pattern
    boundTexture ctx 2u 8u 2u 2u texels
    create ctx (bufferArgs 3u) |> accept "create vertex buffer"
    let vertices = [| -1.f; -1.f; 0.f; 1.f; 3.f; -1.f; 0.f; 1.f; -1.f; 3.f; 0.f; 1.f |] |> Array.collect BitConverter.GetBytes
    transfer ctx 3u [| 0u; 0u; 0u; 0u; 48u; 1u; 1u; 0u; 0u |] vertices |> accept "upload vertices"
    let bits = BitConverter.SingleToUInt32Bits
    submit ctx
        [ surface 10u 1u; framebuffer [| 10u |]
          blendOver 11u; packet 2u 1u [| 11u |]
          rasterizer 12u mesaRasterizer; packet 2u 2u [| 12u |]
          dsa 13u; packet 2u 3u [| 13u |]
          packet 1u 5u [| 14u; 0u; 0u; 0u; 31u |]; packet 2u 5u [| 14u |]
          shader 15u 0u "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\nMOV OUT[0], IN[0]\nMOV OUT[1], IN[0]\nEND\n"
          packet 31u 0u [| 15u; 0u |]
          sampleShader 16u 0
          packet 31u 0u [| 16u; 1u |]
          packet 4u 0u [| 0u; bits 2.f; bits 1.5f; bits 0.5f; bits 2.f; bits 1.5f; bits 0.5f |]
          packet 6u 0u [| 16u; 0u; 3u |]
          view 20u 2u; sampler 21u; setViews 20u; setSamplers 21u ] |> accept "sampling state"

let sampling () =
    test "sampled textures are blended" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        submit ctx (clearAndDraw blue) |> accept "draw over blue"
        expect "over blue" ctx 1u (spread overBlueA)
        // SRC_ALPHA for color only: over transparent black, color is scaled by alpha and alpha is kept.
        submit ctx ([ blendTarget 17u (overWord ||| (3u <<< 4)); packet 2u 1u [| 17u |] ] @ clearAndDraw transparent
                    @ [ packet 2u 1u [| 11u |] ]) |> accept "draw with SRC_ALPHA"
        let scaled = Array.concat [ [| 64uy; 0uy; 0uy; 128uy |]; [| 0uy; 16uy; 0uy; 64uy |]; white; transparent ]
        expect "SRC_ALPHA color, ONE alpha" ctx 1u (spread scaled)
        // The bound view sees new contents. Over transparent black the texels, including alpha, are unchanged.
        transfer ctx 2u [| 0u; 1u; 0u; 0u; 1u; 1u; 1u; 0u; 0u |] green |> accept "update one texel"
        let updated = Array.concat [ texelsA.[0 .. 3]; green; texelsA.[8 .. 15] ]
        submit ctx (clearAndDraw transparent) |> accept "draw updated texture"
        expect "updated texture" ctx 1u (spread updated)

        // Two views of the target, neither of which may be sampled while drawing to it.
        submit ctx [ view 22u 1u; view 23u 1u ] |> accept "views of the target"
        for handle in [ 22u; 23u ] do
            reject (sprintf "feedback through view %d" handle) (fun () -> submit ctx (setViews handle :: clearAndDraw white))
            expect "target after feedback" ctx 1u (spread updated)
            submit ctx (clearAndDraw transparent) |> accept "original view after feedback"
            expect "original view after feedback" ctx 1u (spread updated)

        // It may be sampled while drawing elsewhere, and sees what the same stream rendered.
        boundTexture ctx 4u 2u 4u 3u pattern
        submit ctx ([ clear green; surface 40u 4u; framebuffer [| 40u |]; setViews 22u ] @ clearAndDraw blue
                    @ [ framebuffer [| 10u |]; setViews 20u ]) |> accept "sample a rendered target"
        expect "sampled target" ctx 1u (solid green)
        expect "copy of the sampled target" ctx 4u (solid green))

let writeBuffer ctx id offset (data: byte[]) =
    transfer ctx id [| 0u; offset; 0u; 0u; uint32 data.Length; 1u; 1u; 0u; 0u |] data
/// Bind is 16 for vertices only, or 32 for indices and vertices.
let filledBuffer ctx id bind (data: byte[]) =
    create ctx [| id; 0u; 64u; bind; uint32 data.Length; 1u; 1u; 1u; 0u; 0u; 0u |] |> accept (sprintf "create buffer %d" id)
    writeBuffer ctx id 0u data |> accept (sprintf "upload buffer %d" id)
/// Little endian, with 2 or 4 bytes per index.
let indexBytes size (indices: uint32 list) =
    indices |> List.map (fun (index: uint32) -> (BitConverter.GetBytes index).[.. size - 1]) |> Array.concat
let setVertices stride offset resource = packet 6u 0u [| stride; offset; resource |]
let setIndices resource size offset = packet 11u 0u [| resource; size; offset |]
let unbindIndices = packet 11u 0u [| 0u |]
/// Mesa sends the first index both as start and, in bytes, as the index buffer's offset.
let indexedWords start count (bias: int) = [| start; count; 4u; 1u; 1u; uint32 bias; 0u; 0u; 0u; 0u; max32; 0u |]
let drawIndexed start count bias = packet 8u 0u (indexedWords start count bias)
let drawPatched start count bias changes =
    packet 8u 0u (List.fold (fun words (index, value) -> Array.updateAt index value words) (indexedWords start count bias) changes)

/// Linux Mesa's uploader creates its buffer with the index bind but also puts vertices in it.
let uploader () =
    test "uploader buffers hold vertices and indices" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        let size = 1048576u
        create ctx [| 6u; 0u; 64u; 32u; size; 1u; 1u; 1u; 0u; 0u; 0u |] |> accept "create uploader"
        // The scene's triangle, but with 48 bytes per vertex.
        let vertices =
            [| -1.f, -1.f; 3.f, -1.f; -1.f, 3.f |]
            |> Array.collect (fun (x, y) -> Array.append [| x; y; 0.f; 1.f |] (Array.zeroCreate 8))
            |> Array.collect BitConverter.GetBytes
        let write x = transfer ctx 6u [| 0u; x; 0u; 0u; 144u; 1u; 1u; size; 0u |] vertices
        write 0u |> accept "upload 144 bytes"
        reject "uploader overrun" (fun () -> write (size - 143u))
        // Without the scene's own vertex buffer, only the uploader can supply this draw.
        ctx.DestroyResource 3u |> accept "destroy scene vertex buffer"
        submit ctx (packet 6u 0u [| 48u; 0u; 6u |] :: clearAndDraw blue) |> accept "draw from uploader"
        expect "draw from uploader" ctx 1u (spread overBlueA)

        // Read as indices, the first vertex names vertex 0xBF80, which is far past the buffer.
        for label, packets in [ "without an index buffer", [ drawIndexed 0u 3u 0 ]
                                "with vertices as indices", [ setIndices 6u 2u 0u; drawIndexed 0u 3u 0 ] ] do
            let label = "indexed draw " + label
            reject label (fun () -> submit ctx (clear white :: packets))
            expect label ctx 1u (spread overBlueA)
        writeBuffer ctx 6u 144u (indexBytes 2 [ 0u; 1u; 2u; 0u ]) |> accept "upload indices after the vertices"
        submit ctx [ clear transparent; setIndices 6u 2u 144u; drawIndexed 72u 3u 0 ] |> accept "indexed draw from uploader"
        expect "indexed draw from uploader" ctx 1u (spread texelsA)
        submit ctx (clearAndDraw blue) |> accept "nonindexed draw with indices bound"
        expect "nonindexed draw with indices bound" ctx 1u (spread overBlueA)
        submit ctx (clearAndDraw transparent) |> accept "draw after indexed draws"
        expect "draw after indexed draws" ctx 1u (spread texelsA))

/// As in atomicSubmit, each bad packet follows a valid prefix, which here samples another texture.
let samplingRejections () =
    test "rejected sampling state is atomic" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        boundTexture ctx 4u 8u 2u 2u texelsB
        boundTexture ctx 5u 2u 4u 3u pattern
        let prefix = [ view 30u 4u; sampler 31u; setViews 30u; setSamplers 31u ] @ clearAndDraw white
        let patched (words: uint32[]) index value = Array.mapi (fun i word -> if i = index then value else word) words
        let badView index value = packet 1u 6u (patched (viewWords 40u 2u) index value)
        let goodView, goodSampler = viewWords 40u 2u, samplerWords 40u
        let cases =
            [ // shape
              "short view", packet 1u 6u goodView.[.. 4]
              "long view", packet 1u 6u (Array.append goodView [| 0u |])
              "short sampler", packet 1u 7u goodSampler.[.. 7]
              "long sampler", packet 1u 7u (Array.append goodSampler [| 0u |])
              "empty view binding", packet 10u 0u [||]
              "view binding without a slot", packet 10u 0u [| 1u |]
              "empty sampler binding", packet 18u 0u [||]
              "sampler binding without a slot", packet 18u 0u [| 1u |]
              "view binding stage", packet 10u 0u [| 99u; 0u; 20u |]
              "sampler binding stage", packet 18u 0u [| 99u; 0u; 21u |]
              "geometry sampler", setSamplersAt 2u 0u [| 21u |]
              "geometry sampler later in a range", setSamplersAt 2u 0u [| 0u; 21u |]
              "missing geometry sampler", setSamplersAt 2u 0u [| 99u |]
              "view binding slot", packet 10u 0u [| 1u; max32; 20u |]
              "sampler binding slot", packet 18u 0u [| 1u; max32; 21u |]
              "empty view range", setViewsAt 1u 0u [||]
              "empty sampler range", setSamplersAt 1u 0u [||]
              "view slot 8", setViewsAt 1u 8u [| 20u |]
              "sampler slot 8", setSamplersAt 1u 8u [| 21u |]
              "view range past slot 7", setViewsAt 1u 7u [| 20u; 20u |]
              "sampler range past slot 7", setSamplersAt 1u 7u [| 21u; 21u |]
              "nine views", setViewsAt 1u 0u (Array.create 9 20u)
              "nine samplers", setSamplersAt 1u 0u (Array.create 9 21u)
              "wrapping view range", setViewsAt 1u max32 [| 20u; 20u |]
              "wrapping sampler range", setSamplersAt 1u max32 [| 21u; 21u |]
              "missing view later in a range", setViewsAt 1u 0u [| 20u; 99u |]
              "missing sampler later in a range", setSamplersAt 1u 0u [| 21u; 99u |]
              // names and types
              "view handle 0", view 0u 2u
              "view handle in use", view 20u 2u
              "sampler handle 0", sampler 0u
              "sampler handle in use", sampler 21u
              "view of a missing resource", view 40u 99u
              "view of a buffer", view 40u 3u
              "missing view", setViews 99u
              "missing sampler", setSamplers 99u
              "sampler bound as a view", setViews 21u
              "surface bound as a view", setViews 10u
              "view bound as a sampler", setSamplers 20u
              "view destroyed as a sampler", packet 3u 7u [| 20u |]
              "sampler destroyed as a view", packet 3u 6u [| 21u |]
              // bind masks
              "view of a render-only texture", view 40u 5u
              "surface of a sampled-only texture", surface 40u 2u
              // contents
              "view format", badView 2 0x0200001Fu
              "view target", badView 2 0x03000043u
              "view layer", badView 3 0x00010001u
              "view last level", badView 4 0x0100u
              "view first level", badView 4 0x0101u
              "view swizzle selector", badView 5 0x68Fu
              "view reserved alpha selector", badView 5 0xC88u
              "view swizzle padding", badView 5 0x1688u
              "sampler compare", packet 1u 7u (patched goodSampler 1 (goodSampler.[1] ||| (1u <<< 15)))
              // each differs from a blend state or shader accepted below in one field
              "blend color subtract", blendTarget 40u (overWord ||| (1u <<< 1))
              "blend alpha subtract", blendTarget 40u (overWord ||| (1u <<< 14))
              "blend constant color factor", blendTarget 40u (overWord ||| (7u <<< 4))
              "blend illegal source factor", blendTarget 40u (overWord ||| (0x1Fu <<< 4))
              "blend illegal destination factor", blendTarget 40u (overWord ||| (0x1Fu <<< 9))
              "blend reserved bit", blendTarget 40u (overWord ||| (1u <<< 31))
              "fragment texture 8", sampleShader 40u 8 ]
        submit ctx (clearAndDraw blue) |> accept "initial draw"
        for label, bad in cases do
            reject label (fun () -> submit ctx (prefix @ [ bad ]))
            expect (label + ": prior pixels") ctx 1u (spread overBlueA)
            reject (label + ": prefix view survived") (fun () -> submit ctx [ setViews 30u ])
            reject (label + ": prefix sampler survived") (fun () -> submit ctx [ setSamplers 31u ])
            // Without rebinding, draws still sample the original texture.
            submit ctx (clearAndDraw transparent) |> accept (label + ": original bindings")
            expect (label + ": original bindings") ctx 1u (spread texelsA)
            submit ctx (clearAndDraw blue) |> accept (label + ": next draw")
        // The prefix is valid by itself, and so are the objects that the cases corrupt.
        submit ctx (prefix @ [ view 40u 2u; sampler 41u; blendOver 42u; sampleShader 43u 0; sampleShader 44u 1 ]) |> accept "prefix alone"
        let overWhiteB = Array.concat [ [| 127uy; 255uy; 127uy; 255uy |]; red; white; [| 255uy; 223uy; 223uy; 255uy |] ]
        expect "prefix alone" ctx 1u (spread overWhiteB))

let samplingLifetimes () =
    test "sampling bindings are isolated and never revived" 2 (fun _ contexts ->
        let a, b = contexts.[0], contexts.[1]
        for ctx, texels, expected in [ a, texelsA, overBlueA; b, texelsB, overBlueB ] do
            samplingScene ctx texels
            submit ctx (clearAndDraw blue) |> accept "draw own texture"
            expect "own texture" ctx 1u (spread expected)
        // Names that exist only in a.
        boundTexture a 5u 8u 2u 2u texelsA
        submit a [ view 22u 2u; sampler 23u ] |> accept "a's private objects"
        for label, foreign in [ "resource", view 24u 5u; "view", setViews 22u; "sampler", setSamplers 23u ] do
            reject ("foreign " + label) (fun () -> submit b (foreign :: clearAndDraw white))
        expect "b after foreign names" b 1u (spread overBlueB)

        // Views 20 (bound) and 22 of the destroyed texture stay stale once its id is reused.
        let stale label =
            reject (label + ": draw") (fun () -> submit a (clearAndDraw white))
            for handle in [ 20u; 22u ] do
                reject (sprintf "%s: bind view %d" label handle) (fun () -> submit a [ setViews handle ])
            expect (label + ": prior pixels") a 1u (spread overBlueA)
        a.DestroyResource 2u |> accept "destroy sampled texture"
        stale "destroyed texture"
        boundTexture a 2u 8u 2u 2u texelsB
        stale "reused texture id"
        submit a ([ view 25u 2u; setViews 25u ] @ clearAndDraw blue) |> accept "new view on reused id"
        expect "new view on reused id" a 1u (spread overBlueB)

        let destroy kind handle = packet 3u kind [| handle |]
        let breaks =
            [ "unbound view", [ setViews 0u ], setViews 25u
              "reused view id", [ destroy 6u 25u; view 25u 2u ], setViews 25u
              "unbound sampler", [ setSamplers 0u ], setSamplers 21u
              "reused sampler id", [ destroy 7u 21u; sampler 21u ], setSamplers 21u ]
        for label, change, rebind in breaks do
            submit a (change @ [ clear green ]) |> accept label
            reject (label + ": draw") (fun () -> submit a (clearAndDraw white))
            expect (label + ": prior pixels") a 1u (solid green)
            submit a (rebind :: clearAndDraw blue) |> accept (label + ": rebind")
            expect (label + ": rebind") a 1u (spread overBlueB)

        // None of a's changes reached b's bindings.
        submit b (clearAndDraw transparent) |> accept "b's bindings"
        expect "b's bindings" b 1u (spread texelsB))

/// With blendOver, a color whose alpha is 0 is added to the target. All sums here are exact.
let addGreen, yellow, cyan = [| 0uy; 255uy; 0uy; 0uy |], [| 255uy; 255uy; 0uy; 255uy |], [| 0uy; 255uy; 255uy; 255uy |]

let samplerSlots () =
    test "sampler slots are sparse" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        let solidTexture id color = boundTexture ctx id 8u 2u 2u (Array.concat (Array.replicate 4 color))
        for id, handle, color in [ 4u, 31u, red; 5u, 32u, blue; 6u, 37u, addGreen ] do
            solidTexture id color
            submit ctx [ view handle id ] |> accept (sprintf "create view %d" handle)
        let first, last, both = 51u, 57u, 58u
        let sum =
            "FRAG\nDCL IN[0], GENERIC[0], PERSPECTIVE\nDCL OUT[0], COLOR\nDCL SAMP[1]\nDCL SAMP[7]\n"
            + "DCL SVIEW[1], 2D, FLOAT\nDCL SVIEW[7], 2D, FLOAT\nDCL TEMP[0]\nDCL TEMP[1]\n"
            + "TEX TEMP[0], IN[0].xyyy, SAMP[1], 2D\nTEX TEMP[1], IN[0].xyyy, SAMP[7], 2D\n"
            + "ADD OUT[0], TEMP[0], TEMP[1]\nEND\n"
        // Slots 0 and 2 hold other colors, and 3 to 6 hold nothing.
        submit ctx
            [ sampleShader first 1; sampleShader last 7; shader both 1u sum
              sampler 27u
              setViewsAt 1u 0u [| 20u; 31u; 32u |]; setViewsAt 1u 7u [| 37u |]
              setSamplersAt 1u 0u [| 21u; 21u; 21u |]; setSamplersAt 1u 7u [| 27u |] ] |> accept "bind sparse slots"
        let check label handle color =
            submit ctx (useFragment handle :: clearAndDraw transparent) |> accept label
            expect label ctx 1u (solid color)
        let refuse label changes handle =
            reject label (fun () -> submit ctx (changes @ useFragment handle :: clearAndDraw white))
        check "slot 1" first red
        check "slot 7" last addGreen
        check "slots 1 and 7" both yellow

        submit ctx [ for slot in [ 1u; 7u ] do
                         yield setViewsAt 0u slot [| 32u |]
                         yield setSamplersAt 0u slot [| 0u |] ] |> accept "bind vertex slots"
        check "after vertex bindings" both yellow
        submit ctx [ setSamplersAt 2u 0u [| 0u |]; setSamplersAt 2u 0u (Array.zeroCreate 8) ] |> accept "unbind geometry samplers"
        check "after geometry unbinding" both yellow
        submit ctx [ for slot in [ 0u; 2u ] do
                         yield setViewsAt 1u slot [| 0u |]
                         yield setSamplersAt 1u slot [| 0u |] ] |> accept "unbind spare slots"
        check "without spare slots" both yellow

        // Every slot that the shader samples matters, and no other.
        submit ctx [ view 22u 1u ] |> accept "view of the target"
        for slot in [ 1u; 7u ] do
            for label, change in [ "unbound view", setViewsAt 1u slot [| 0u |]
                                   "unbound sampler", setSamplersAt 1u slot [| 0u |]
                                   "feedback", setViewsAt 1u slot [| 22u |] ] do
                let label = sprintf "%s in slot %d" label slot
                refuse label [ change ] both
                expect (label + ": prior pixels") ctx 1u (solid yellow)
                check (label + ": original bindings") both yellow
        submit ctx [ setViewsAt 1u 2u [| 22u |] ] |> accept "target in a spare slot"
        check "target in a spare slot" both yellow

        // Slot 7 goes stale with its texture, and stays stale once the id is reused.
        let stale label =
            for handle in [ last; both ] do refuse (sprintf "%s: shader %d" label handle) [] handle
            reject (label + ": rebind") (fun () -> submit ctx [ setViewsAt 1u 7u [| 37u |] ])
            // The valid first half of this range must not be applied.
            reject (label + ": partly stale range") (fun () -> submit ctx [ setViewsAt 1u 1u [| 32u; 37u |] ])
            check (label + ": slot 1") first red
        ctx.DestroyResource 6u |> accept "destroy texture in slot 7"
        stale "destroyed texture"
        solidTexture 6u blue
        stale "reused texture id"
        submit ctx [ view 38u 6u; setViewsAt 1u 7u [| 38u |] ] |> accept "new view on reused id"
        check "new view on reused id" last blue

        for label, change, rebind in
            [ "reused view id", [ packet 3u 6u [| 38u |]; view 38u 6u ], setViewsAt 1u 7u [| 38u |]
              "reused sampler id", [ packet 3u 7u [| 27u |]; sampler 27u ], setSamplersAt 1u 7u [| 27u |] ] do
            submit ctx change |> accept label
            refuse (label + ": draw") [] last
            expect (label + ": prior pixels") ctx 1u (solid blue)
            check (label + ": slot 1") first red
            submit ctx [ rebind ] |> accept (label + ": rebind")
            check (label + ": rebind") last blue)

// --- constants --------------------------------------------------------------------

/// Stage, buffer index 0 and whole float4 registers. No words at all unbind the buffer.
let setConstants stage (words: uint32[]) = packet 12u 0u (Array.append [| stage; 0u |] words)
/// One register that holds this color.
let register (color: byte[]) = color |> Array.map (fun c -> BitConverter.SingleToUInt32Bits(float32 c / 255.f))
let constantShader handle index =
    shader handle 1u (sprintf "FRAG\nDCL OUT[0], COLOR\nDCL CONST[%d]\nMOV OUT[0], CONST[%d]\nEND\n" index index)

let constants () =
    test "constants are captured by each draw" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        submit ctx [ constantShader 17u 0; constantShader 18u 255; useFragment 17u ] |> accept "constant shaders"
        // Sharing either value between the draws, or swapping them, gives another color.
        submit ctx (setConstants 1u (register red) :: clearAndDraw blue @ [ setConstants 1u (register addGreen); draw ])
        |> accept "two values in one stream"
        expect "two values in one stream" ctx 1u (solid yellow)
        submit ctx (clearAndDraw blue) |> accept "latest value"
        expect "latest value" ctx 1u (solid cyan)

        // The caller may reuse its words as soon as Submit returns.
        let words = Array.concat (setConstants 1u (register red) :: clearAndDraw blue)
        ctx.Submit words |> accept "submit reused words"
        Array.fill words 0 words.Length max32
        expect "words changed after a draw" ctx 1u (solid red)
        submit ctx (clearAndDraw blue) |> accept "draw after the words changed"
        expect "draw after the words changed" ctx 1u (solid red)

        for label, vertexWords in [ "vertex constants", register addGreen; "unbound vertex constants", [||] ] do
            submit ctx (setConstants 0u vertexWords :: clearAndDraw blue) |> accept label
            expect label ctx 1u (solid red)

        // The largest buffer. Its other words are NaNs as floats, and are only data.
        let largest = Array.append (Array.create (255 * 4) max32) (register addGreen)
        submit ctx (setConstants 1u largest :: useFragment 18u :: clearAndDraw blue) |> accept "256 registers"
        expect "256 registers" ctx 1u (solid cyan))

let constantRejections () =
    test "rejected constants are atomic" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        submit ctx [ constantShader 17u 0; constantShader 18u 1; useFragment 17u ] |> accept "constant shaders"
        reject "never bound" (fun () -> submit ctx (clearAndDraw white))
        expect "never bound" ctx 1u pattern
        // Vertex constants do not stand in for fragment constants, here or when unbound below.
        submit ctx [ setConstants 0u (Array.append (register red) (register red)) ] |> accept "vertex constants"
        reject "only vertex constants" (fun () -> submit ctx (clearAndDraw white))
        expect "only vertex constants" ctx 1u pattern

        let value, unbind = register addGreen, setConstants 1u [||]
        let cases =
            [ "empty packet", packet 12u 0u [||]
              "stage only", packet 12u 0u [| 1u |]
              "one word", setConstants 1u value.[.. 0]
              "three words", setConstants 1u value.[.. 2]
              "five words", setConstants 1u (Array.append value [| 0u |])
              "truncated payload", raw 12u 0u 6 (Array.append [| 1u; 0u |] value.[.. 2])
              "257 registers", setConstants 1u (Array.zeroCreate (257 * 4))
              "stage 2", setConstants 2u value
              "maximum stage", setConstants max32 value
              "unbind of stage 6", setConstants 6u [||]
              "index 1", packet 12u 0u (Array.append [| 1u; 1u |] value)
              "maximum index", packet 12u 0u (Array.append [| 1u; max32 |] value)
              "unbind of index 15", packet 12u 0u [| 1u; 15u |]
              "unbind of stage 2, index 15", packet 12u 0u [| 2u; 15u |]
              // valid packets that leave a draw without the register it reads
              "unbound", Array.append unbind draw
              "too short", Array.append (useFragment 18u) draw ]
        submit ctx (setConstants 1u value :: clearAndDraw blue) |> accept "initial draw"
        // Unbinding any other stage or index leaves the fragment stage's buffer 0 bound.
        for stage, index in [ 2u, 0u; 5u, 0u; 5u, 14u; 0u, 1u; 1u, 1u; 1u, 14u ] do
            let label = sprintf "unbind of stage %d, index %d" stage index
            submit ctx (packet 12u 0u [| stage; index |] :: clearAndDraw blue) |> accept label
            expect label ctx 1u (solid cyan)
        for label, bad in cases do
            reject label (fun () -> submit ctx (setConstants 1u (register red) :: clearAndDraw white @ [ bad ]))
            expect (label + ": prior pixels") ctx 1u (solid cyan)
            // Without rebinding, draws still read the original value.
            submit ctx (clearAndDraw transparent) |> accept (label + ": original value")
            expect (label + ": original value") ctx 1u (solid addGreen)
            submit ctx (clearAndDraw blue) |> accept (label + ": next draw")

        // The same two states, reached by accepted streams.
        for label, change, fix, expected in
            [ "unbound", unbind, setConstants 1u value, cyan
              "too short", useFragment 18u, setConstants 1u (Array.append value (register red)), red ] do
            submit ctx [ change; clear green ] |> accept (label + ": change")
            reject (label + ": draw") (fun () -> submit ctx (clearAndDraw white))
            expect (label + ": draw") ctx 1u (solid green)
            submit ctx (fix :: clearAndDraw blue) |> accept (label + ": fixed")
            expect (label + ": fixed") ctx 1u (solid expected))

// --- teardown -----------------------------------------------------------------------

let zeros count = Array.zeroCreate<uint32> count
/// Stage and first slot, then 3 words per buffer or 5 per image.
let shaderBuffers stage start (words: uint32[]) = packet 34u 0u (Array.append [| stage; start |] words)
let shaderImages stage start (words: uint32[]) = packet 35u 0u (Array.append [| stage; start |] words)

let teardownResets () =
    test "teardown resets only unbind" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx (Array.concat (Array.replicate 4 red))
        // Each draw needs the fragment sampler and the constants of both stages.
        let vertexConstants, fragmentConstants = setConstants 0u (register red), setConstants 1u (register addGreen)
        submit ctx
            [ shader 17u 1u
                  ("FRAG\nDCL IN[0], GENERIC[0], PERSPECTIVE\nDCL OUT[0], COLOR\nDCL SAMP[0]\nDCL SVIEW[0], 2D, FLOAT\n"
                   + "DCL CONST[0]\nDCL TEMP[0]\nTEX TEMP[0], IN[0].xyyy, SAMP[0], 2D\nADD OUT[0], TEMP[0], CONST[0]\nEND\n")
              shader 18u 0u
                  ("VERT\nDCL IN[0]\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\nDCL CONST[0]\n"
                   + "MOV OUT[0], IN[0]\nMOV OUT[1], CONST[0]\nEND\n")
              sampleShader 19u 7
              useFragment 17u; packet 31u 0u [| 18u; 0u |]
              vertexConstants; fragmentConstants
              setViewsAt 1u 7u [| 20u |]; setSamplersAt 1u 7u [| 21u |] ] |> accept "teardown scene"
        let check label =
            submit ctx (clearAndDraw blue) |> accept (label + ": draw")
            expect label ctx 1u (solid yellow)
        let checkLast label =
            submit ctx (useFragment 19u :: clearAndDraw blue @ [ useFragment 17u ]) |> accept (label + ": draw slot 7")
            expect (label + ": slot 7") ctx 1u (solid red)
        check "initial"
        checkLast "initial"

        // Resets of what this draw does not use.
        let harmless =
            [ for stage in 0u .. 5u do
                  yield sprintf "buffers of stage %d" stage, shaderBuffers stage 0u (zeros 48)
                  yield sprintf "no images of stage %d" stage, shaderImages stage 0u [||]
                  yield sprintf "images of stage %d" stage, shaderImages stage 0u (zeros 160)
                  if stage <> 1u then
                      yield sprintf "samplers of stage %d" stage, setSamplersAt stage 0u (zeros 32)
              yield "last buffer", shaderBuffers 1u 15u (zeros 3)
              yield "last image", shaderImages 1u 31u (zeros 5)
              yield "samplers 8 to 31", setSamplersAt 1u 8u (zeros 24)
              yield "stream output", packet 25u 0u [| 0u |]
              yield "one minimum sample", packet 33u 0u [| 1u |]
              yield "minimum samples", packet 33u 0u [| 0u |] ]
        for label, reset in harmless do
            submit ctx [ reset ] |> accept label
            check label
            checkLast label

        // Resets of what it does use, in either stage.
        let clearSamplers = setSamplersAt 1u 0u (zeros 32)
        for label, reset, rebind in
            [ "32 samplers", clearSamplers, Array.append (setSamplers 21u) (setSamplersAt 1u 7u [| 21u |])
              "vertex constants", setConstants 0u [||], vertexConstants
              "fragment constants", setConstants 1u [||], fragmentConstants ] do
            submit ctx [ reset ] |> accept label
            reject (label + ": draw") (fun () -> submit ctx (clearAndDraw white))
            submit ctx [ rebind ] |> accept (label + ": rebind")
            check (label + ": rebind")
        submit ctx [ clearSamplers; setSamplers 21u ] |> accept "clear 32 samplers, bind the first"
        check "only slot 0"
        reject "slot 7 after clearing 32" (fun () -> submit ctx (useFragment 19u :: clearAndDraw white))
        submit ctx [ setSamplersAt 1u 7u [| 21u |]; setSamplersAt 1u 1u (zeros 31) ] |> accept "clear samplers 1 to 31"
        check "slot 0 before the cleared range"
        reject "slot 7 in the cleared range" (fun () -> submit ctx (useFragment 19u :: clearAndDraw white))
        submit ctx [ setSamplersAt 1u 7u [| 21u |] ] |> accept "rebind slot 7"

        let active count index value = Array.updateAt index value (zeros count)
        let detached bad = Array.append (framebuffer [||]) bad
        let cases =
            [ yield "33 samplers", setSamplersAt 1u 0u (zeros 33)
              yield "samplers past slot 31", setSamplersAt 1u 1u (zeros 32)
              yield "sampler slot 32", setSamplersAt 1u 32u [| 0u |]
              yield "wrapping samplers", setSamplersAt 1u max32 (zeros 2)
              yield "samplers of stage 6", setSamplersAt 6u 0u (zeros 32)
              yield "active first of 32 samplers", setSamplersAt 1u 0u (active 32 0 21u)
              yield "active last of 32 samplers", setSamplersAt 1u 0u (active 32 31 21u)
              yield "active geometry sampler", setSamplersAt 2u 0u (active 32 31 21u)
              for name, bind, words, slots in [ "buffer", shaderBuffers, 3, 16; "image", shaderImages, 5, 32 ] do
                  yield name + " range past the end", bind 1u 1u (zeros (words * slots))
                  yield name + " count", bind 1u 0u (zeros (words * (slots + 1)))
                  yield name + " slot", bind 1u (uint32 slots) (zeros words)
                  yield "wrapping " + name + " slot", bind 1u max32 (zeros words)
                  yield "partial " + name, bind 1u 0u (zeros (words * slots - 1))
                  yield name + " of stage 6", bind 6u 0u (zeros words)
                  for word in 0 .. words - 1 do
                      yield sprintf "active %s word %d" name word, bind 1u 0u (active (words * slots) (words * (slots - 1) + word) 3u)
              yield "empty buffer packet", packet 34u 0u [||]
              yield "buffers without a slot", packet 34u 0u [| 1u |]
              yield "no buffers", shaderBuffers 1u 0u [||]
              yield "empty image packet", packet 35u 0u [||]
              yield "images without a slot", packet 35u 0u [| 1u |]
              yield "no images past the end", shaderImages 1u 33u [||]
              yield "no images of stage 6", shaderImages 6u 0u [||]
              // The smallest unsupported value: any append mask, or more than one sample.
              for opcode, over in [ 25u, 1u; 33u, 2u ] do
                  for words in [ [||]; [| over |]; [| over + 1u |]; [| 0u; 0u |]; [| 0u; 3u |] ] do
                      yield sprintf "opcode %d with %A" opcode words, packet opcode 0u words
              yield "zero no-attach with a color target", noAttach 0u 0u
              yield "detached width", detached (noAttach 1u 0u)
              yield "detached height", detached (noAttach 0u 1u)
              yield "detached layers", detached (noAttachWith 0u 0u 1u 0u)
              yield "detached samples", detached (noAttachWith 0u 0u 0u 1u)
              yield "short detached no-attach", detached (packet 38u 0u [| 0u |])
              yield "long detached no-attach", detached (packet 38u 0u (zeros 3)) ]
        check "before rejections"
        for label, bad in cases do
            // The prefix's resets of both stages must be rolled back.
            reject label (fun () ->
                submit ctx [ clear white; clearSamplers; setConstants 0u [||]; setConstants 1u [||]; bad ])
            expect (label + ": prior pixels") ctx 1u (solid yellow)
            check (label + ": original state")
        checkLast "after rejections"

        // Mesa's own order: destroy shaders, detach, reset every stage, destroy the sub-context.
        submit ctx
            [ createSub 1u; setSub 1u; surface 10u 1u; framebuffer [| 10u |]
              constantShader 15u 0; useFragment 15u; fragmentConstants
              sampler 21u; setSamplers 21u; clear green ] |> accept "sub-context to tear down"
        let teardown =
            [ yield destroyShader 15u
              yield framebuffer [||]
              yield noAttach 0u 0u
              for stage in 0u .. 5u do
                  yield setSamplersAt stage 0u (zeros 32)
                  for index in 0u .. 14u do yield packet 12u 0u [| stage; index |]
                  yield shaderBuffers stage 0u (zeros 48)
                  yield shaderImages stage 0u [||]
                  yield shaderImages stage 0u (zeros 160)
              yield packet 25u 0u [| 0u |]
              yield packet 33u 0u [| 0u |]
              yield destroySub 1u ]
        reject "teardown with a bad end" (fun () -> submit ctx (teardown @ [ packet 25u 0u [| 1u |] ]))
        // Still in the sub-context, with its framebuffer and shader.
        submit ctx [ clear white; useFragment 15u ] |> accept "after a rejected teardown"
        expect "after a rejected teardown" ctx 1u (solid white)
        submit ctx teardown |> accept "teardown"
        expect "teardown draws nothing" ctx 1u (solid white)
        reject "destroyed sub-context" (fun () -> submit ctx [ setSub 1u ])
        check "default sub-context after teardown")

// --- shader text framing ------------------------------------------------------------

/// The fragment shader of Mesa's masked glClear: 124 characters, so 3 bytes of padding.
let mesaClearText =
    "FRAG\nPROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\nDCL OUT[0], COLOR\nDCL CONST[0]\nDCL TEMP[0..3]\n"
    + "  0: MOV OUT[0], CONST[0]\n  1: END\n"

/// Payload words: handle, stage, size, token count, stream output, then text from word 5 to 36.
let mesaClearWords handle lastWord =
    (shader handle 1u mesaClearText).[1 ..] |> Array.updateAt 3 15u |> Array.updateAt 36 lastWord
/// The terminator and the uninitialized padding that Mesa was seen to send.
let mesaLastWord = 0x49200000u

let shaderPadding () =
    test "shader padding is ignored" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        let words = mesaClearWords 30u mesaLastWord
        ensure "Mesa shader framing" (mesaClearText.Length = 124 && words.Length = 37 && words.[2] = 125u)
        submit ctx [ packet 1u 4u words; packet 1u 4u (mesaClearWords 31u 0u) ] |> accept "Mesa clear shaders"
        for label, handle in [ "nonzero padding", 30u; "zero padding", 31u ] do
            for name, color in [ "red", red; "green", green ] do
                let label = sprintf "%s: %s" label name
                submit ctx (useFragment handle :: setConstants 1u (register color) :: clearAndDraw blue) |> accept label
                expect label ctx 1u (solid color)

        // Every amount of padding, with all of its bits set.
        let unlabeled = mesaClearText.Replace("  0: ", "").Replace("  1: ", "")
        let short = "FRAG\nDCL OUT[0], COLOR\nDCL CONST[0]\nMOV OUT[0], CONST[0]\nEND\n"
        for handle, padding, text in [ 32u, 1, unlabeled; 33u, 2, short; 34u, 3, mesaClearText ] do
            let label = sprintf "%d bytes of padding" padding
            ensure (label + ": size") ((text.Length + 1 + padding) % 4 = 0)
            let words = shader handle 1u text
            let last = words.Length - 1
            let filled = Array.updateAt last (words.[last] ||| (max32 <<< (8 * (4 - padding)))) words
            submit ctx (filled :: useFragment handle :: setConstants 1u (register red) :: clearAndDraw blue) |> accept label
            expect label ctx 1u (solid red))

let shaderFraming () =
    test "rejected shader framing is atomic" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        let good = mesaClearWords 40u mesaLastWord
        let create words = packet 1u 4u words
        let patched index value = create (Array.updateAt index value good)
        let sized size lastWord = create (mesaClearWords 40u lastWord |> Array.updateAt 2 size)
        let cases =
            [ // packet length against declared size
              "missing last word", create good.[.. 35]
              "extra zero word", create (Array.append good [| 0u |])
              "extra zero word after zero padding", create (Array.append (mesaClearWords 40u 0u) [| 0u |])
              "truncated payload", raw 1u 4u 38 good
              "no text", create good.[.. 4]
              "size 0", sized 0u mesaLastWord
              "size 1", sized 1u mesaLastWord
              "size one word too long", sized 129u mesaLastWord
              "maximum size", sized max32 mesaLastWord
              "size without the terminator", sized 124u mesaLastWord
              "size and packet without the terminator", create (Array.updateAt 2 124u good).[.. 35]
              // the terminator is the last declared byte and the only zero
              "nonzero terminator", patched 36 (mesaLastWord ||| 0x20u)
              "nonzero terminator before zero padding", patched 36 0x0Au
              "two terminators", sized 126u mesaLastWord
              "declared zero padding", sized 128u 0u
              "declared nonzero padding", sized 128u mesaLastWord
              // contents, within the text and in its final newline
              "interior zero", patched 7 (good.[7] &&& 0xFFFFFF00u)
              "zero before the terminator", patched 35 (good.[35] &&& 0x00FFFFFFu)
              "non-ASCII character", patched 7 (good.[7] ||| 0x80u)
              "non-ASCII last character", patched 35 (good.[35] ||| 0x80000000u)
              // token count
              "no tokens", patched 3 0u
              "too many tokens", patched 3 65537u ]
        let prefix =
            create (mesaClearWords 30u mesaLastWord) :: useFragment 30u :: setConstants 1u (register red) :: clearAndDraw white
        submit ctx (constantShader 17u 0 :: useFragment 17u :: setConstants 1u (register addGreen) :: clearAndDraw blue)
        |> accept "initial draw"
        for label, bad in cases do
            reject label (fun () -> submit ctx (prefix @ [ bad ]))
            expect (label + ": prior pixels") ctx 1u (solid cyan)
            for handle in [ 30u; 40u ] do
                reject (sprintf "%s: shader %d survived" label handle) (fun () -> submit ctx [ useFragment handle ])
            // Without rebinding, draws still use the original shader and constants.
            submit ctx (clearAndDraw transparent) |> accept (label + ": original state")
            expect (label + ": original state") ctx 1u (solid addGreen)
            submit ctx (clearAndDraw blue) |> accept (label + ": next draw")
        // The prefix is valid by itself, and so is the shader that the cases corrupt.
        submit ctx (prefix @ [ create good; useFragment 40u; setConstants 1u (register green) ] @ clearAndDraw blue)
        |> accept "uncorrupted shader"
        expect "uncorrupted shader" ctx 1u (solid green))

// --- fans, scissor and viewport orientation -----------------------------------------

/// Every draw adds 64 to green over blue, so a pixel counts the triangles that covered it.
let fans () =
    test "float3 fans, scissor and bottom edge rule" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        // An unused vertex, a fan over the whole target and one over its upper NDC part. The
        // last ends exactly at the end of the buffer, so reading a fourth float would overrun.
        let corners bottom = [| -1.f; bottom; 0.f; 1.f; bottom; 0.f; 1.f; 1.f; 0.f; -1.f; 1.f; 0.f |]
        let vertices =
            Array.concat [ [| 0.f; 0.f; 0.f |]; corners (-1.f); corners 0.25f ] |> Array.collect BitConverter.GetBytes
        let size = uint32 vertices.Length
        create ctx [| 4u; 0u; 64u; 16u; size; 1u; 1u; 1u; 0u; 0u; 0u |] |> accept "create float3 buffer"
        transfer ctx 4u [| 0u; 0u; 0u; 0u; size; 1u; 1u; 0u; 0u |] vertices |> accept "upload float3 vertices"

        let bits = BitConverter.SingleToUInt32Bits
        let viewport sign = packet 4u 0u [| 0u; bits 2.f; bits (sign * 1.5f); bits 0.5f; bits 2.f; bits 1.5f; bits 0.5f |]
        let useRasterizer handle = packet 2u 2u [| handle |]
        let scissorAt slot (minX, minY, maxX, maxY) =
            packet 15u 0u [| slot; minX ||| (minY <<< 16); maxX ||| (maxY <<< 16) |]
        let fan indexed start count = packet 8u 0u [| start; count; 6u; indexed; 1u; 0u; 0u; 0u; 0u; 0u; max32; 0u |]
        let full, upper, pair = fan 0u 1u 4u, fan 0u 5u 4u, fan 0u 1u 2u
        let layers (count: int -> int -> int) =
            Array.concat [ for y in 0 .. 2 do
                               for x in 0 .. 3 do
                                   yield [| 0uy; byte (64 * count x y); 255uy; 255uy |] ]
        // Rasterizer 12 has neither bit, 26 the rule, 27 the scissor and 28 both.
        submit ctx
            [ rasterizer 26u (mesaRasterizer ||| bottomEdgeBit)
              rasterizer 27u (mesaRasterizer ||| scissorBit)
              rasterizer 28u (mesaRasterizer ||| scissorBit ||| bottomEdgeBit)
              packet 1u 5u [| 24u; 0u; 0u; 0u; 30u |]; packet 2u 5u [| 24u |]
              packet 6u 0u [| 12u; 0u; 4u |]
              constantShader 25u 0; useFragment 25u
              setConstants 1u (register [| 0uy; 64uy; 0uy; 0uy |]) ] |> accept "fan state"

        for label, sign, state, row in [ "positive without the rule", 1.f, 12u, 2; "negative with the rule", -1.f, 26u, 0 ] do
            submit ctx [ viewport sign; useRasterizer state; clear blue; full ] |> accept (label + ": full fan")
            expect (label + ": full fan") ctx 1u (layers (fun _ _ -> 1))
            submit ctx [ clear blue; upper ] |> accept (label + ": upper fan")
            let upperOnly = layers (fun _ y -> if y = row then 1 else 0)
            expect (label + ": upper fan") ctx 1u upperOnly
            // Two vertices are valid but make no triangle, alone and between other commands.
            submit ctx [ pair ] |> accept (label + ": fan of two vertices")
            expect (label + ": fan of two vertices") ctx 1u upperOnly
            submit ctx [ clear blue; pair; upper; pair ] |> accept (label + ": two vertices around a fan")
            expect (label + ": two vertices around a fan") ctx 1u upperOnly

        // The negative viewport and the rule stay bound. No scissor has been accepted yet.
        let prior = layers (fun _ y -> if y = 0 then 1 else 0)
        // The valid scissor means that ignoring the bad packet would let the draw through.
        let badScissor bad = [ useRasterizer 28u; scissorAt 0u (0u, 0u, 2u, 3u); bad; full ]
        let cases =
            [ "rule with a positive viewport", [ viewport 1.f; full ]
              "negative viewport without the rule", [ useRasterizer 12u; full ]
              // a fan that draws nothing still needs valid state
              "fan of two vertices with a rule mismatch", [ viewport 1.f; pair ]
              "fan of two vertices without a scissor", [ useRasterizer 28u; pair ]
              "rule mismatch between valid draws", [ viewport 1.f; full; viewport -1.f; full ]
              "scissor never set", [ useRasterizer 28u; full ]
              "scissor slot 1", badScissor (scissorAt 1u (0u, 0u, 2u, 3u))
              "scissor with reversed x", badScissor (scissorAt 0u (3u, 0u, 1u, 3u))
              "scissor with reversed y", badScissor (scissorAt 0u (0u, 2u, 4u, 1u))
              "short scissor", badScissor (packet 15u 0u [| 0u; 0u |])
              "truncated scissor", [ raw 15u 0u 3 [| 0u; 0u |] ]
              "indexed fan", [ fan 1u 1u 4u ]
              "fan past the buffer", [ fan 0u 6u 4u ]
              "maximum fan count", [ fan 0u 1u max32 ]
              "wrapping fan start", [ fan 0u max32 4u ] ]
        for label, bad in cases do
            reject label (fun () -> submit ctx ([ setConstants 1u (register red); clear white; full ] @ bad))
            expect (label + ": prior pixels") ctx 1u prior
            // Without rebinding, the original constants, viewport and rasterizer still apply.
            submit ctx [ clear blue; upper ] |> accept (label + ": original state")
            expect (label + ": original state") ctx 1u prior
        reject "scissor kept from a rejected stream" (fun () -> submit ctx [ useRasterizer 28u; full ])
        expect "scissor kept from a rejected stream" ctx 1u prior

        let boxes =
            [ // the left half, the right half, and a box that is not symmetric in y
              0u, 0u, 2u, 3u
              2u, 0u, 4u, 3u
              1u, 0u, 3u, 2u
              // past the right edge, the bottom edge and both, so clipped to the target
              1u, 0u, 5u, 3u
              0u, 1u, 4u, 4u
              2u, 1u, 65535u, 65535u
              // entirely beyond the right edge, the bottom edge and both, so nothing is drawn
              4u, 0u, 6u, 3u
              0u, 3u, 4u, 5u
              65534u, 65534u, 65535u, 65535u ]
        for (sign, plain, clipped), box in List.allPairs [ -1.f, 26u, 28u; 1.f, 12u, 27u ] boxes do
            let label = sprintf "scissor %A, viewport sign %g" box sign
            let minX, minY, maxX, maxY = box
            let inside x y = uint32 x >= minX && uint32 x < maxX && uint32 y >= minY && uint32 y < maxY
            // The second draw must cover the target again, or pixels outside stay blue.
            submit ctx [ viewport sign; clear blue; useRasterizer clipped; scissorAt 0u box; full
                         useRasterizer plain; full ] |> accept (label + ": then unscissored")
            expect (label + ": then unscissored") ctx 1u (layers (fun x y -> if inside x y then 2 else 1))
            submit ctx [ clear blue; useRasterizer clipped; full ] |> accept (label + ": alone")
            expect (label + ": alone") ctx 1u (layers (fun x y -> if inside x y then 1 else 0)))

// --- texture formats --------------------------------------------------------------

/// What the guest reads after clearing to RGBA 10, 20, 30, 5, and the RGBA that the device
/// stores after the guest writes the bytes 200, 100, 50, 7.
let formatCases =
    [ 1u, [| 30uy; 20uy; 10uy; 5uy |], [| 50uy; 100uy; 200uy; 7uy |]
      2u, [| 30uy; 20uy; 10uy; 255uy |], [| 50uy; 100uy; 200uy; 255uy |]
      67u, [| 10uy; 20uy; 30uy; 5uy |], [| 200uy; 100uy; 50uy; 7uy |]
      134u, [| 10uy; 20uy; 30uy; 255uy |], [| 200uy; 100uy; 50uy; 255uy |] ]
let clearColor, written = [| 10uy; 20uy; 30uy; 5uy |], [| 200uy; 100uy; 50uy; 7uy |]
let formats = formatCases |> List.map (fun (format, _, _) -> format)
let hasX format = (format = 2u || format = 134u)
let withX format (pixels: byte[]) = pixels |> Array.mapi (fun i value -> if hasX format && i % 4 = 3 then 255uy else value)
/// Between RGBA and the format's order, in either direction.
let reorder format (pixels: byte[]) =
    withX format pixels
    |> Array.chunkBySize 4
    |> Array.collect (fun p -> if format <= 2u then [| p.[2]; p.[1]; p.[0]; p.[3] |] else p)
let surfaceOf (format: uint32) handle resource = packet 1u 8u [| handle; resource; format; 0u; 0u |]
/// Format includes the target in its top byte.
let viewOf (format: uint32) swizzle handle resource = packet 1u 6u [| handle; resource; format; 0u; 0u; swizzle |]

/// Subcontext 100 draws a 4x3 texture, texel for texel and without blending, to RGBA8
/// texture 100. Being separate, it leaves the bindings of the default subcontext alone.
let canonicalScene ctx =
    boundTexture ctx 100u 2u 4u 3u pattern
    create ctx [| 101u; 0u; 64u; 16u; 96u; 1u; 1u; 1u; 0u; 0u; 0u |] |> accept "create canonical vertex buffer"
    // Each vertex is a position and then its texture coordinates.
    let vertices =
        [| -1.f; -1.f; 0.f; 1.f; 0.f; 0.f; 0.f; 1.f
           3.f; -1.f; 0.f; 1.f; 2.f; 0.f; 0.f; 1.f
           -1.f; 3.f; 0.f; 1.f; 0.f; 2.f; 0.f; 1.f |] |> Array.collect BitConverter.GetBytes
    transfer ctx 101u [| 0u; 0u; 0u; 0u; 96u; 1u; 1u; 0u; 0u |] vertices |> accept "upload canonical vertices"
    let bits = BitConverter.SingleToUInt32Bits
    submit ctx
        [ createSub 100u; setSub 100u
          surface 10u 100u; framebuffer [| 10u |]
          blendTarget 11u 0x78000000u; packet 2u 1u [| 11u |]
          rasterizer 12u mesaRasterizer; packet 2u 2u [| 12u |]
          dsa 13u; packet 2u 3u [| 13u |]
          packet 1u 5u [| 14u; 0u; 0u; 0u; 31u; 16u; 0u; 0u; 31u |]; packet 2u 5u [| 14u |]
          shader 15u 0u "VERT\nDCL IN[0]\nDCL IN[1]\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\nMOV OUT[0], IN[0]\nMOV OUT[1], IN[1]\nEND\n"
          packet 31u 0u [| 15u; 0u |]
          sampleShader 16u 0
          packet 31u 0u [| 16u; 1u |]
          packet 4u 0u [| 0u; bits 2.f; bits 1.5f; bits 0.5f; bits 2.f; bits 1.5f; bits 0.5f |]
          packet 6u 0u [| 32u; 0u; 101u |]
          sampler 21u; setSamplers 21u
          setSub 0u ] |> accept "canonical state"

/// Require the RGBA that the device stores for a 4x3 texture with the sampler view bind.
/// All four channels are sampled as they are, so nothing hides a wrong X or channel order.
let expectStored label ctx format id (rgba: byte[]) =
    submit ctx ([ setSub 100u; viewOf format 0x688u 20u id; setViews 20u ] @ clearAndDraw white
                @ [ packet 3u 6u [| 20u |]; setSub 0u ]) |> accept (label + ": sample")
    expect (label + ": device pixels") ctx 100u rgba

let formatDescriptors () =
    test "texture formats and bind flags" 2 (fun _ contexts ->
        let ctx, other = contexts.[0], contexts.[1]
        let make format bind =
            let args = textureArgs 5u
            args.[2] <- format
            args.[3] <- bind
            create ctx args
        let bad format bind = reject (sprintf "texture format %d bind 0x%x" format bind) (fun () -> make format bind)
        let display, scanout, shared, linear = 0x80u, 0x40000u, 0x100000u, 0x400000u
        let hints = display ||| scanout ||| shared ||| linear
        for format in formats do
            for bind in [ 2u; 8u; 10u; 2u ||| display; 2u ||| scanout; 2u ||| hints; 0x54008Au
                          8u ||| shared; 8u ||| linear; 8u ||| shared ||| linear ] do
                make format bind |> accept (sprintf "texture format %d bind 0x%x" format bind)
                ctx.DestroyResource 5u |> accept "destroy accepted texture"
            for bind in [ 0u; display; scanout; shared; linear; hints; 8u ||| display; 8u ||| scanout; 8u ||| hints; max32 ] do
                bad format bind
            for bit in 0 .. 31 do
                if 0x54008Au &&& (1u <<< bit) = 0u then bad format (10u ||| (1u <<< bit))
        for format in 0u .. 511u do
            if not (List.contains format formats) then bad format 10u
        for format in [ 0x02000001u; 0x02000043u; 0x10001u; max32 ] do bad format 10u
        // This client can encode stencil, but a context made without opting in has no such textures.
        for bind in [ 1u; 3u; 9u; 11u; 1u ||| shared; 1u ||| hints ] do bad 20u bind
        for format in 19u :: formats do bad format 1u
        for format in 64u :: formats do bad format 32u
        for index, value in [ 2, 1u; 2, 67u; 3, 18u; 3, 24u; 3, 48u; 3, 16u ||| shared; 3, 16u ||| linear ] do
            let args = bufferArgs 5u
            args.[index] <- value
            reject (sprintf "buffer word %d = 0x%x" index value) (fun () -> create ctx args)
        // The vertex bind and Mesa's uploader bind have the same 4 MiB limit.
        for bind in [ 16u; 32u ] do
            let sized format width =
                let args = bufferArgs 5u
                args.[2] <- format
                args.[3] <- bind
                args.[4] <- width
                create ctx args
            sized 64u 0x400000u |> accept (sprintf "4 MiB buffer, bind %d" bind)
            ctx.DestroyResource 5u |> accept "destroy 4 MiB buffer"
            reject (sprintf "buffer over 4 MiB, bind %d" bind) (fun () -> sized 64u 0x400001u)
            reject (sprintf "RGBA buffer, bind %d" bind) (fun () -> sized 67u 64u)
        for extra in [ 1u; 2u; 8u; 64u; shared; linear ] do
            let args = bufferArgs 5u
            args.[3] <- 32u ||| extra
            reject (sprintf "uploader bind 0x%x" args.[3]) (fun () -> create ctx args)
        reject "rejected id became readable" (fun () -> ctx.Readback 5u)

        // The shared flag shares nothing.
        formatTexture 1u ctx 7u (2u ||| shared) 4u 3u pattern
        reject "foreign shared texture" (fun () -> other.Readback 7u)
        formatTexture 1u other 7u (2u ||| shared) 4u 3u (solid red)
        expect "own shared texture" ctx 7u pattern)

let formatTransfers () =
    test "guest formats are converted at transfers" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        canonicalScene ctx
        // Render-only textures cannot be sampled, so only the others show what is stored.
        for (format, cleared, canonical), bind in List.allPairs formatCases [ 2u; 10u ] do
            let check label (guest: byte[]) (rgba: byte[]) =
                let label = sprintf "format %d, bind %d: %s" format bind label
                expect label ctx 1u guest
                if bind = 10u then
                    expectStored label ctx format 1u rgba
                    expect (label + ": after sampling") ctx 1u guest
            let upload label args (data: byte[]) =
                let before = Array.copy data
                transfer ctx 1u args data |> accept label
                ensure (sprintf "format %d: %s changed its input" format label) (data = before)
            let args = textureArgs 1u
            args.[2] <- format
            args.[3] <- bind
            create ctx args |> accept "create texture"
            let initial = solid (withX format transparent)
            check "initial" initial initial
            upload "tight upload" whole (solid written)
            check "tight upload" (solid (withX format written)) (solid canonical)

            // An interior 2x2 box, with padding after both rows and then only between them.
            for size in [ 24; 20 ] do
                upload "reset" whole pattern
                let box = Array.init size (fun i -> byte (200 + i))
                upload "padded upload" [| 0u; 1u; 1u; 0u; 2u; 2u; 1u; 12u; 0u |] box
                let expected = Array.copy pattern
                for row in 0 .. 1 do Array.blit box (row * 12) expected ((row + 1) * 16 + 4) 8
                check (sprintf "padded upload of %d bytes" size) (withX format expected) (reorder format expected)

            submit ctx [ surfaceOf format 10u 1u; framebuffer [| 10u |]; clear clearColor ] |> accept "clear"
            check "clear" (solid cleared) (solid (withX format clearColor))
            for bits in [ 0x7FC00000u; 0x7F800000u ] do
                let words = clearWords red
                words.[4] <- bits
                reject "clear to a non-finite alpha" (fun () -> submit ctx [ packet 7u 0u words ])
            check "rejected clear" (solid cleared) (solid (withX format clearColor))
            submit ctx [ destroySurface 10u ] |> accept "destroy surface"
            ctx.DestroyResource 1u |> accept "destroy texture")

let formatSampling () =
    test "guest formats are sampled as RGBA" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        for format, _, canonical in formatCases do
            let name = sprintf "format %d" format
            formatTexture format ctx 4u 10u 2u 2u (Array.concat (Array.replicate 4 written))
            for swizzle in (if hasX format then [ 0x688u; 0xA88u ] else [ 0x688u ]) do
                for target in [ 0u; 0x02000000u ] do
                    let label = sprintf "%s, swizzle 0x%x, target 0x%x" name swizzle target
                    submit ctx ([ viewOf (format ||| target) swizzle 30u 4u; setViews 30u ] @ clearAndDraw transparent) |> accept label
                    expect label ctx 1u (solid canonical)
                    // Premultiplied, so an alpha of 7 adds 248 of the blue and one of 255 adds nothing.
                    submit ctx (clearAndDraw blue) |> accept (label + ", over blue")
                    let overBlue = if hasX format then canonical else [| canonical.[0]; canonical.[1]; 255uy; 255uy |]
                    expect (label + ", over blue") ctx 1u (solid overBlue)
                    submit ctx [ packet 3u 6u [| 30u |] ] |> accept "destroy view"

            let bad label packet = reject (sprintf "%s: %s" name label) (fun () -> submit ctx [ packet ])
            for wrong in formats do
                if wrong <> format then
                    bad (sprintf "surface format %d" wrong) (surfaceOf wrong 40u 4u)
                    for target in [ 0u; 0x02000000u ] do
                        bad (sprintf "view format 0x%x" (wrong ||| target)) (viewOf (wrong ||| target) 0x688u 40u 4u)
            bad "surface format with a target" (surfaceOf (format ||| 0x02000000u) 40u 4u)
            for target in [ 1u; 3u; 0x82u ] do
                bad (sprintf "view target %d" target) (viewOf (format ||| (target <<< 24)) 0x688u 40u 4u)
            // Reserved selectors in each channel, or padding above the four selectors.
            for swizzle in [ 0x68Eu; 0x6B8u; 0x788u; 0xE88u; 0x1688u; 0x1A88u ] do
                bad (sprintf "view swizzle 0x%x" swizzle) (viewOf format swizzle 40u 4u)
            // These all sample the same storage with the same shader. Switching back
            // to the default view must not reuse a specialized pipeline.
            let r, g, b, a = canonical.[0], canonical.[1], canonical.[2], canonical.[3]
            for word, color in [ 0x60Au, [| b; g; r; a |]; 0xA0Au, [| b; g; r; 255uy |]
                                 0x888u, [| r; g; b; 0uy |]; 0xA88u, [| r; g; b; 255uy |]
                                 0u, [| r; r; r; r |]; 0x688u, canonical ] do
                let label = sprintf "%s mapping %x" name word
                submit ctx ([ viewOf format word 30u 4u; setViews 30u ] @ clearAndDraw transparent
                            @ [ packet 3u 6u [| 30u |] ]) |> accept label
                expect label ctx 1u (solid color)
            ctx.DestroyResource 4u |> accept "destroy texture")

/// The same texture, sampled through two different views in slot zero of each stage.
let stageSwizzles () =
    test "view swizzles belong to individual shader bindings" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        samplingScene ctx texelsA
        boundTexture ctx 4u 8u 1u 1u [| 32uy; 64uy; 96uy; 255uy |]
        let sample = "DCL SAMP[0]\nDCL SVIEW[0], 2D, FLOAT\n"
        let vertex =
            "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\n" + sample
            + "MOV OUT[0], IN[0]\nTEX OUT[1], IN[0].xyyy, SAMP[0], 2D\nEND\n"
        // Red comes from the vertex sample; the other channels from the fragment sample.
        let fragment =
            "FRAG\nDCL IN[0], GENERIC[0], PERSPECTIVE\nDCL OUT[0], COLOR\n" + sample
            + "TEX OUT[0], IN[0].xyyy, SAMP[0], 2D\nMOV OUT[0].x, IN[0].xxxx\nEND\n"
        let vertexView id = setViewsAt 0u 0u [| id |]
        submit ctx
            [ shader 31u 0u vertex; packet 31u 0u [| 31u; 0u |]
              shader 32u 1u fragment; useFragment 32u
              viewOf 67u 0x60Au 33u 4u; viewOf 67u 0xA01u 34u 4u
              setSamplersAt 0u 0u [| 21u |] ] |> accept "samplers in both stages"
        let check label changes color =
            submit ctx (changes @ clearAndDraw transparent) |> accept label
            expect label ctx 1u (solid color)
        check "BGRA and GRR1" [ vertexView 33u; setViews 34u ] [| 96uy; 32uy; 32uy; 255uy |]
        check "GRR1 and BGRA" [ vertexView 34u; setViews 33u ] [| 64uy; 64uy; 32uy; 255uy |]
        transfer ctx 4u [| 0u; 0u; 0u; 0u; 1u; 1u; 1u; 0u; 0u |] [| 10uy; 20uy; 30uy; 255uy |]
        |> accept "replace shared texel"
        check "cached BGRA and GRR1" [ vertexView 33u; setViews 34u ] [| 30uy; 10uy; 10uy; 255uy |])

let formatRendering () =
    test "drawing keeps X opaque" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        canonicalScene ctx
        samplingScene ctx (Array.concat (Array.replicate 4 [| 40uy; 20uy; 10uy; 64uy |]))
        // Without blending: all channels, and only alpha.
        submit ctx [ blendTarget 17u 0x78000000u; blendTarget 18u 0x40000000u ] |> accept "blend states"
        // Drawn over opaque blue. The blended case shows that the source alpha is still used.
        let cases =
            [ "blended", 11u, [| 40uy; 20uy; 201uy; 255uy |]
              "replaced", 17u, [| 40uy; 20uy; 10uy; 64uy |]
              "alpha only", 18u, [| 0uy; 0uy; 255uy; 64uy |] ]
        // Every hint, without and with the sampler view bind.
        for format, bind in List.allPairs formats [ 0x540082u; 0x54008Au ] do
            formatTexture format ctx 4u bind 4u 3u pattern
            submit ctx [ surfaceOf format 40u 4u; framebuffer [| 40u |] ] |> accept "bind target"
            for label, state, rgba in cases do
                let label = sprintf "format %d, bind 0x%x: %s" format bind label
                submit ctx (packet 2u 1u [| state |] :: clearAndDraw blue) |> accept label
                expect label ctx 4u (solid (reorder format rgba))
                if bind = 0x54008Au then expectStored label ctx format 4u (solid (withX format rgba))
            submit ctx [ framebuffer [| 10u |]; destroySurface 40u ] |> accept "unbind target"
            ctx.DestroyResource 4u |> accept "destroy target")

// --- indexed triangles --------------------------------------------------------------

/// Four float4 positions, with padding that is NaN if it is ever read as a position.
let quad stride bottom top =
    [| -1.f, bottom; 1.f, bottom; 1.f, top; -1.f, top |]
    |> Array.collect (fun (x, y) ->
        Array.append (Array.collect (fun (value: float32) -> BitConverter.GetBytes value) [| x; y; 0.f; 1.f |])
                     (Array.create (stride - 16) 255uy))
let quadIndices first = [ 0u; 1u; 2u; 0u; 2u; 3u ] |> List.map (fun index -> first + index)
/// Every draw adds 64 to green over blue. Each entry is how often one row was covered.
let covered rows = rows |> Array.collect (fun count -> Array.concat (Array.replicate 4 [| 0uy; byte (64 * count); 255uy; 255uy |]))
let everyRow, firstRow, lastRow, noRow = covered [| 1; 1; 1 |], covered [| 1; 0; 0 |], covered [| 0; 0; 1 |], covered [| 0; 0; 0 |]

/// Buffer 4 has 12 vertices of 20 bytes: quads over every row, the first row and the last row.
/// Buffer 5 has the first row's u32 indices at byte 8, between indices that are out of range.
/// Buffer 6 has only the last row's u32 indices. Buffers 4 and 5 are bound.
let guardedIndices = indexBytes 4 ([ max32; max32 ] @ quadIndices 4u @ [ max32; max32; max32 ])
let quadVertices = Array.concat [ quad 20 -1.f 1.f; quad 20 -1.f -0.25f; quad 20 0.25f 1.f ]
let bindVertices, bindIndices, drawFirstRow = setVertices 20u 0u 4u, setIndices 5u 4u 8u, drawIndexed 2u 6u 0
let bindOther, drawOther = setIndices 6u 4u 0u, drawIndexed 0u 6u 0
let indexedScene ctx =
    samplingScene ctx texelsA
    filledBuffer ctx 4u 16u quadVertices
    filledBuffer ctx 5u 32u guardedIndices
    filledBuffer ctx 6u 32u (indexBytes 4 (quadIndices 8u))
    submit ctx [ constantShader 25u 0; useFragment 25u; setConstants 1u (register [| 0uy; 64uy; 0uy; 0uy |])
                 bindVertices; bindIndices ] |> accept "indexed state"

let drawn label ctx packets pixels =
    submit ctx (clear blue :: packets) |> accept label
    expect label ctx 1u pixels
/// The clear is valid, so prior pixels show that the whole stream was rolled back.
let refused label ctx packets prior =
    reject label (fun () -> submit ctx (clear white :: packets))
    expect (label + ": prior pixels") ctx 1u prior

let indexedDraws () =
    test "indexed triangles" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        indexedScene ctx
        drawn "split buffers" ctx [ drawFirstRow ] firstRow
        // Buffer 4 has vertices 0 to 11, and these indices are 4 to 7.
        drawn "positive bias" ctx [ drawIndexed 2u 6u 4 ] lastRow
        drawn "negative bias" ctx [ drawIndexed 2u 6u -4 ] everyRow
        for bias in [ 5; -5; Int32.MaxValue; Int32.MinValue ] do
            refused (sprintf "bias %d" bias) ctx [ drawIndexed 2u 6u bias ] everyRow
        // As signed or wrapping 32-bit sums, these would be vertices 0 to 3.
        filledBuffer ctx 7u 32u (indexBytes 4 (quadIndices 0xFFFFFFFCu))
        refused "wrapping bias" ctx [ setIndices 7u 4u 0u; drawIndexed 0u 6u 4 ] everyRow
        // Vertices before the binding's offset exist, but no index may name them.
        drawn "vertex buffer offset" ctx [ setVertices 20u 80u 4u; drawIndexed 2u 6u -4 ] firstRow
        refused "bias before the vertex buffer offset" ctx [ drawIndexed 2u 6u -5 ] firstRow
        drawn "two index buffers in one stream" ctx [ bindVertices; drawFirstRow; bindOther; drawOther; bindIndices ] (covered [| 1; 0; 1 |])

        // The hints change nothing unless they are reversed.
        for lo, hi in [ 4u, 7u; 0u, 0u; 0u, max32; max32, max32 ] do
            drawn (sprintf "hints %d to %d" lo hi) ctx [ drawPatched 2u 6u 0 [ 9, lo; 10, hi ] ] firstRow
        for lo, hi in [ 7u, 4u; max32, 0u ] do
            refused (sprintf "reversed hints %d to %d" lo hi) ctx [ drawPatched 2u 6u 0 [ 9, lo; 10, hi ] ] firstRow
        // The same buffer, but with the bad indices before or after the valid ones.
        for label, offset, count in [ "before", 0u, 6u; "after", 8u, 9u ] do
            refused ("hidden bad index " + label) ctx
                [ setIndices 5u 4u offset; drawPatched (offset / 4u) count 0 [ 9, 4u; 10, 7u ] ] firstRow

        // As captured from Mesa: adding start to the offset would leave the buffer.
        let shared = Array.append (quad 36 -1.f 1.f) (indexBytes 2 (quadIndices 0u))
        ensure "shared buffer size" (shared.Length = 156)
        filledBuffer ctx 8u 32u shared
        drawn "shared buffer" ctx [ setVertices 36u 0u 8u; setIndices 8u 2u 144u; drawIndexed 72u 6u 0 ] everyRow
        drawn "start is not an offset" ctx [ drawIndexed 0u 6u 0 ] everyRow
        // The same bytes have other bounds as u32, whatever was found for them as u16.
        refused "u16 indices read as u32" ctx [ setIndices 8u 4u 144u; drawIndexed 36u 3u 0 ] everyRow

        // A second active vertex buffer, with only 8 vertices. The last ends with the buffer.
        filledBuffer ctx 9u 16u (Array.append (quad 16 -1.f 1.f) (quad 16 -1.f 1.f))
        submit ctx
            [ packet 1u 5u [| 24u; 0u; 0u; 0u; 31u; 0u; 0u; 1u; 31u |]; packet 2u 5u [| 24u |]
              shader 26u 0u "VERT\nDCL IN[0]\nDCL IN[1]\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\nMOV OUT[0], IN[0]\nMOV OUT[1], IN[1]\nEND\n"
              packet 31u 0u [| 26u; 0u |]
              packet 6u 0u [| 20u; 0u; 4u; 16u; 0u; 9u |]; bindIndices ] |> accept "two vertex buffers"
        drawn "two vertex buffers" ctx [ drawFirstRow ] firstRow
        for bias in [ 1; 4 ] do
            refused (sprintf "bias %d past the second vertex buffer" bias) ctx [ drawIndexed 2u 6u bias ] firstRow
        drawn "negative bias with two vertex buffers" ctx [ drawIndexed 2u 6u -4 ] everyRow)

let indexedRejections () =
    test "rejected index state is atomic" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        indexedScene ctx
        // The same indices as buffer 6, but without the index bind.
        filledBuffer ctx 7u 16u (indexBytes 4 (quadIndices 8u))
        // Any 64 bytes read from here are valid indices, so only the binding or count can be at fault.
        filledBuffer ctx 8u 32u (Array.zeroCreate 64)
        let at size offset count = [ setIndices 8u size offset; drawIndexed 0u count 0 ]
        let other changes = [ drawPatched 0u 6u 0 changes ]
        let cases =
            [ "unbound", [ unbindIndices; drawOther ]
              "missing resource", [ setIndices 99u 4u 0u; drawOther ]
              "texture", [ setIndices 1u 4u 0u; drawOther ]
              "vertex-only buffer", [ setIndices 7u 4u 0u; drawOther ]
              // packet shape
              "empty packet", [ packet 11u 0u [||]; drawOther ]
              "resource only", [ packet 11u 0u [| 6u |]; drawOther ]
              "missing offset", [ packet 11u 0u [| 6u; 4u |]; drawOther ]
              "extra word", [ packet 11u 0u [| 6u; 4u; 0u; 0u |]; drawOther ]
              "long unbind", [ packet 11u 0u [| 0u; 4u; 0u |] ]
              "truncated payload", [ raw 11u 0u 3 [| 6u; 4u |] ]
              // index size and offset
              "size 0", at 0u 0u 3u
              "u8", at 1u 0u 3u
              "size 3", at 3u 0u 3u
              "size 8", at 8u 0u 3u
              "maximum size", at max32 0u 3u
              "misaligned u16", at 2u 1u 3u
              "misaligned u32", at 4u 2u 3u
              "u16 offset at the end", at 2u 64u 3u
              "u32 offset past the end", at 4u 68u 3u
              "wrapping u16 offset", at 2u (max32 - 1u) 3u
              "wrapping u32 offset", at 4u (max32 - 3u) 3u
              // count
              "u16 count past the end", at 2u 60u 3u
              "u32 count past the end", at 4u 56u 3u
              "count past the whole buffer", at 4u 0u 18u
              "wrapping u16 count", at 2u 0u 0x80000001u // 2 bytes modulo 2^32
              "wrapping u32 count", at 4u 0u 0x40000002u // 8 bytes modulo 2^32
              "maximum count", at 4u 0u max32
              // vertices, of which the prefix's indices name 8 to 11
              "index past the vertices", [ drawIndexed 0u 6u 1 ]
              "vertex stride", [ setVertices 40u 0u 4u; drawOther ]
              "vertex offset", [ setVertices 20u 20u 4u; drawOther ]
              // unsupported draws
              "u32 restart", other [ 7, 1u; 8, max32 ]
              "u16 restart", other [ 7, 1u; 8, 0xFFFFu ]
              "two instances", other [ 4, 2u ]
              "first instance", other [ 6, 1u ]
              "indexed strip", other [ 2, 5u ]
              "indexed fan", other [ 2, 6u ] ]
        drawn "initial draw" ctx [ drawFirstRow ] firstRow
        for label, bad in cases do
            // The prefix binds another valid index buffer, so ignoring a bad packet would draw.
            refused label ctx ([ bindOther; drawOther ] @ bad) firstRow
            drawn (label + ": original state") ctx [ drawFirstRow ] firstRow
        // The prefix is valid by itself, and so are the largest ranges, whose triangles have no area.
        for label, size, offset, count in [ "whole buffer", 4u, 0u, 15u; "last u16 indices", 2u, 58u, 3u; "last u32 indices", 4u, 52u, 3u ] do
            drawn label ctx [ setIndices 8u size offset; drawIndexed (offset / size) count 0 ] noRow
        drawn "prefix alone" ctx [ bindOther; drawOther ] lastRow)

let indexedLifetimes () =
    test "index contents and bindings are never stale" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        indexedScene ctx
        let write label offset size indices = writeBuffer ctx 5u offset (indexBytes size indices) |> accept label
        // Each write follows a draw that found the same range valid. Nothing is bound again.
        for bad in [ 12u; max32 ] do
            drawn "before corruption" ctx [ drawFirstRow ] firstRow
            write "corrupt one index" 12u 4 [ bad ]
            refused (sprintf "corrupt index %d" bad) ctx [ drawPatched 2u 6u 0 [ 9, 4u; 10, 7u ] ] firstRow
            refused (sprintf "corrupt index %d again" bad) ctx [ drawFirstRow ] firstRow
            write "repair one index" 12u 4 [ 5u ]
            drawn "repaired" ctx [ drawFirstRow ] firstRow
        write "other valid indices" 8u 4 (quadIndices 8u)
        drawn "other valid indices" ctx [ drawFirstRow ] lastRow
        write "one repeated index" 8u 4 (List.replicate 6 4u)
        drawn "one repeated index" ctx [ drawFirstRow ] noRow
        write "u16 indices" 8u 2 (quadIndices 4u)
        drawn "u16 indices" ctx [ setIndices 5u 2u 8u; drawIndexed 4u 6u 0 ] firstRow
        write "corrupt u16 index" 8u 2 [ 4u; 12u ]
        refused "corrupt u16 index" ctx [ drawIndexed 4u 6u 0 ] firstRow
        write "repair u16 index" 8u 2 [ 4u; 5u ]
        drawn "repaired u16 index" ctx [ drawIndexed 4u 6u 0 ] firstRow
        write "restore u32 indices" 8u 4 (quadIndices 4u)
        drawn "restored u32 indices" ctx [ bindIndices; drawFirstRow ] firstRow

        submit ctx [ unbindIndices ] |> accept "unbind"
        refused "unbound" ctx [ drawFirstRow ] firstRow
        drawn "nonindexed draw while unbound" ctx [ setVertices 16u 0u 3u; draw; bindVertices ] everyRow
        drawn "bound again" ctx [ bindIndices; drawFirstRow ] firstRow

        // The new owner of the id has the same contents, so only the binding can be at fault.
        for label, id, bind, data, rebind in [ "index buffer", 5u, 32u, guardedIndices, bindIndices
                                               "vertex buffer", 4u, 16u, quadVertices, bindVertices ] do
            ctx.DestroyResource id |> accept ("destroy " + label)
            refused ("destroyed " + label) ctx [ drawFirstRow ] firstRow
            refused ("bind destroyed " + label) ctx [ rebind; drawFirstRow ] firstRow
            filledBuffer ctx id bind data
            refused ("reused id of " + label) ctx [ drawFirstRow ] firstRow
            drawn ("rebound " + label) ctx [ rebind; drawFirstRow ] firstRow)

let indexedSubcontexts () =
    test "index bindings belong to subcontexts" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        indexedScene ctx
        canonicalScene ctx
        drawn "default subcontext" ctx [ drawFirstRow ] firstRow
        // Subcontext 100 draws to texture 100, from three vertices that cover all of it.
        let inOther color = [ setSub 100u; setConstants 1u (register color); clear blue; drawIndexed 0u 3u 0; setSub 0u ]
        let own = indexBytes 4 [ 0u; 1u; 2u ]
        let bindOwn = [ setSub 100u; setIndices 7u 4u 0u; setSub 0u ]
        filledBuffer ctx 7u 32u own
        submit ctx [ setSub 100u; constantShader 25u 0; useFragment 25u; clear white; setSub 0u ] |> accept "second subcontext"
        // Bind valid indices in the default subcontext, so that inheriting them would draw.
        reject "inherited index buffer" (fun () -> submit ctx (setIndices 7u 4u 0u :: inOther red))
        expect "inherited index buffer" ctx 100u (solid white)
        submit ctx (bindOwn @ inOther red) |> accept "own index buffer"
        expect "own index buffer" ctx 100u (solid red)
        drawn "default binding kept" ctx [ drawFirstRow ] firstRow
        submit ctx [ unbindIndices ] |> accept "unbind in the default subcontext"
        refused "unbound in the default subcontext" ctx [ drawFirstRow ] firstRow
        submit ctx (inOther green) |> accept "other binding kept"
        expect "other binding kept" ctx 100u (solid green)

        // Replacing the buffer also invalidates the binding of the inactive subcontext.
        ctx.DestroyResource 7u |> accept "destroy index buffer of the inactive subcontext"
        filledBuffer ctx 7u 32u own
        reject "stale binding in the inactive subcontext" (fun () -> submit ctx (inOther red))
        expect "stale binding in the inactive subcontext" ctx 100u (solid green)
        submit ctx (bindOwn @ inOther red) |> accept "rebind in the other subcontext"
        expect "rebind in the other subcontext" ctx 100u (solid red)
        drawn "rebind in the default subcontext" ctx [ bindIndices; drawFirstRow ] firstRow)

/// Indices that one upload provided in full need no readback. A partial update of them needs
/// one, of exactly the drawn range, and the next unchanged draw needs none again.
let indexedReadback () =
    monitored "indexed draws read back only partly updated indices" 1 (fun reads _ contexts ->
        let ctx = contexts.[0]
        indexedScene ctx
        let lines = ResizeArray<string>()
        let delta (action: unit -> unit) =
            let calls, bytes = reads ()
            action ()
            let callsAfter, bytesAfter = reads ()
            callsAfter - calls, bytesAfter - bytes
        let show (calls: int, bytes: uint64) = sprintf "%d calls/%d bytes" calls bytes
        let require label expected actual =
            ensure (sprintf "%s: draw read %s, expected %s" label (show actual) (show expected)) (actual = expected)
        // The clear, the draw and the pixel readback are separate, so only the draw is judged.
        let measure label packets pixels =
            let cleared = delta (fun () -> submit ctx [ clear blue ] |> accept (label + ": clear"))
            let drew = delta (fun () -> submit ctx packets |> accept label)
            let observed = delta (fun () -> expect label ctx 1u pixels)
            lines.Add(sprintf "%s: draw %s (clear %s, pixels %s)" label (show drew) (show cleared) (show observed))
            drew
        let refuse label packets prior =
            let drew = delta (fun () -> reject label (fun () -> submit ctx (clear white :: packets)))
            let observed = delta (fun () -> expect (label + ": prior pixels") ctx 1u prior)
            lines.Add(sprintf "%s: rejected stream %s (pixels %s)" label (show drew) (show observed))
            drew
        let write label id offset size indices =
            let wrote = delta (fun () -> writeBuffer ctx id offset (indexBytes size indices) |> accept label)
            lines.Add(sprintf "%s: write %s" label (show wrote))

        // Without the quad's first triangle, only pixels on one side of its diagonal are covered.
        // No pixel center is on the diagonal.
        let secondTriangle =
            Array.concat [ for y in 0 .. 2 do
                               for x in 0 .. 3 do
                                   yield [| 0uy; (if x <= y then 64uy else 0uy); 255uy; 255uy |] ]
        let none, once = (0, 0UL), (1, 12UL)

        // Four vertices of 36 bytes, then six u16 indices, in one upload to one buffer.
        let shared = Array.append (quad 36 -1.f 1.f) (indexBytes 2 (quadIndices 0u))
        ensure "shared readback buffer size" (shared.Length = 156)
        filledBuffer ctx 8u 32u shared
        let draw16 = drawIndexed 72u 6u 0
        let first = "u16 first draw"
        measure first [ setVertices 36u 0u 8u; setIndices 8u 2u 144u; draw16 ] everyRow |> require first none
        let unchanged label pixels =
            let label = label + ", unchanged"
            measure label [ draw16 ] pixels |> require label none
        unchanged "u16" everyRow

        // Every partial update replaces only the third index, at byte 148.
        let update label index pixels =
            write label 8u 148u 2 [ index ]
            measure label [ draw16 ] pixels |> require label once
            unchanged label pixels
        update "u16 degenerate triangle" 1u secondTriangle
        update "u16 restored triangle" 2u everyRow
        // Vertex 4 would start within the buffer but end 4 bytes past it.
        for bad in [ 4u; 0xFFFFu ] do
            let label = sprintf "u16 invalid vertex %d" bad
            write label 8u 148u 2 [ bad ]
            refuse label [ draw16 ] everyRow |> require label once
            // Whether a rejected draw's bounds are remembered is not specified.
            refuse (label + ", unchanged") [ draw16 ] everyRow |> ignore
            update (sprintf "u16 repaired vertex %d" bad) 2u everyRow

        // u32 indices in their own buffer, for the vertices in buffer 4.
        filledBuffer ctx 10u 32u (indexBytes 4 (quadIndices 0u))
        let draw32 = drawIndexed 0u 6u 0
        let first = "u32 first draw"
        measure first [ bindVertices; setIndices 10u 4u 0u; draw32 ] everyRow |> require first none
        let second = "u32, unchanged"
        measure second [ draw32 ] everyRow |> require second none
        // Pixels are checked here too, but the reads are only reported.
        for label, index, pixels in [ "u32 degenerate triangle", 1u, secondTriangle; "u32 restored triangle", 2u, everyRow ] do
            write label 10u 8u 4 [ index ]
            measure label [ draw32 ] pixels |> ignore
        lines |> Seq.map (fun line -> "\n    " + line) |> String.concat "")

let disposed () =
    test "disposed context" 1 (fun _ contexts ->
        let ctx = contexts.[0]
        texture ctx 1u pattern
        submit ctx [ surface 10u 1u; framebuffer [| 10u |]; clear red ] |> accept "before disposal"
        expect "before disposal" ctx 1u (solid red)
        ctx.Dispose()
        reject "disposed create" (fun () -> create ctx (textureArgs 2u))
        reject "disposed transfer" (fun () -> transfer ctx 1u whole pattern)
        reject "disposed submit" (fun () -> submit ctx [ clear green ])
        reject "disposed readback" (fun () -> ctx.Readback 1u)
        reject "disposed destroy" (fun () -> ctx.DestroyResource 1u)
        (ctx :> IDisposable).Dispose())

isolation ()
descriptors ()
transfers ()
staleReferences ()
subcontexts ()
atomicSubmit ()
overdraw ()
shaderBudgets ()
sampling ()
uploader ()
samplingRejections ()
samplingLifetimes ()
samplerSlots ()
constants ()
constantRejections ()
teardownResets ()
shaderPadding ()
shaderFraming ()
fans ()
formatDescriptors ()
formatTransfers ()
formatSampling ()
stageSwizzles ()
formatRendering ()
indexedDraws ()
indexedRejections ()
indexedLifetimes ()
indexedSubcontexts ()
indexedReadback ()
disposed ()
