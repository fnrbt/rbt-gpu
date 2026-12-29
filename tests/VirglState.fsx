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
/// the contexts alone destroys everything they created.
let test name count (body: IGpuDevice -> Context[] -> unit) =
    let live = HashSet<string * uint64>()
    let mostLive = ref 0
    use connection = new Provider.Connection(Rbt.Gpu.Software.SoftwareDevice.create () |> accept "software device")
    let execute (batch: Protocol.Batch) =
        for command in Codec.decode batch.Commands |> accept "decode forwarded batch" do
            track live command
            mostLive.Value <- max mostLive.Value live.Count
        connection.Execute batch
    use ring = new Transport.Ring(4, execute)
    use client = Client.create (ring :> Protocol.ITransport)
    let contexts = Array.init count (fun _ -> new Context(client))
    body client contexts
    for ctx in contexts do ctx.Dispose()
    // Joins all outstanding batches, so live is no longer being written.
    client.WaitIdle()
    ensure (name + ": no device objects were observed") (mostLive.Value > 0)
    ensure (sprintf "%s: leaked %A" name (Seq.toList live)) (live.Count = 0)
    printfn "PASS: %s" name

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
let endTransfers payload = packet 44u 0u payload
/// First slot, then offset, size and resource for one buffer.
let atomicBuffer offset size resource = packet 40u 0u [| 0u; offset; size; resource |]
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
        let prefix = [ surface 20u 2u; framebuffer [| 20u |]; clear green; destroySurface 10u ]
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
              "bottom edge rule", rasterizer 40u (mesaRasterizer ||| (1u <<< 30))
              "dithering", blend 40u 4u
              "END_TRANSFERS with a payload", endTransfers [| 0u |]
              "bound atomic buffer", atomicBuffer 0u 16u 3u
              "missing atomic buffer", atomicBuffer 0u 16u 99u
              "partial atomic buffer", packet 40u 0u [| 0u; 0u; 0u |]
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
        // rasterizer and blend states without the one bit that was at fault.
        submit ctx [ rasterizer 40u mesaRasterizer; blend 41u 0u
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
let boundTexture ctx id bind width height data =
    create ctx [| id; 2u; 67u; bind; width; height; 1u; 1u; 0u; 0u; 0u |] |> accept (sprintf "create texture %d" id)
    transfer ctx id [| 0u; 0u; 0u; 0u; width; height; 1u; 0u; 0u |] data |> accept (sprintf "upload texture %d" id)

/// Resource, format and target, layers, levels, identity swizzle.
let viewWords handle resource = [| handle; resource; 0x02000043u; 0u; 0u; 0x688u |]
let view handle resource = packet 1u 6u (viewWords handle resource)
/// Nearest filtering without mipmaps, clamped to the edge.
let samplerWords handle =
    [| handle; 2u ||| (2u <<< 3) ||| (2u <<< 6) ||| (2u <<< 11); 0u; 0u; BitConverter.SingleToUInt32Bits 1000.f; 0u; 0u; 0u; 0u |]
let sampler handle = packet 1u 7u (samplerWords handle)
/// Fragment stage, slot 0.
let setViews handle = packet 10u 0u [| 1u; 0u; handle |]
let setSamplers handle = packet 18u 0u [| 1u; 0u; handle |]
let blendTarget handle word = packet 1u 1u [| handle; 0u; 0u; word; 0u; 0u; 0u; 0u; 0u; 0u; 0u |]
/// ONE, ONE_MINUS_SRC_ALPHA for color and alpha.
let overWord = 1u ||| (1u <<< 4) ||| (0x13u <<< 9) ||| (1u <<< 17) ||| (0x13u <<< 22) ||| 0x78000000u
let blendOver handle = blendTarget handle overWord
/// Copies the texture at this slot to the color output.
let sampleShader handle slot =
    shader handle 1u
        (sprintf "FRAG\nDCL IN[0], GENERIC[0], PERSPECTIVE\nDCL OUT[0], COLOR\nDCL SAMP[%d]\nDCL SVIEW[%d], 2D, FLOAT\n  0: TEX OUT[0], IN[0].xyyy, SAMP[%d], 2D\n  1: END\n" slot slot slot)
let clearAndDraw color = [ clear color; packet 8u 0u [| 0u; 3u; 4u; 0u; 1u; 0u; 0u; 0u; 0u; 0u; max32; 0u |] ]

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
              "view binding slot", packet 10u 0u [| 1u; max32; 20u |]
              "sampler binding slot", packet 18u 0u [| 1u; max32; 21u |]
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
              "view swizzle order", badView 5 0x60Au
              "view swizzle padding", badView 5 0x1688u
              "sampler compare", packet 1u 7u (patched goodSampler 1 (goodSampler.[1] ||| (1u <<< 15)))
              // each differs from a blend state or shader accepted below in one field
              "blend color subtract", blendTarget 40u (overWord ||| (1u <<< 1))
              "blend alpha subtract", blendTarget 40u (overWord ||| (1u <<< 14))
              "blend constant color factor", blendTarget 40u (overWord ||| (7u <<< 4))
              "blend illegal source factor", blendTarget 40u (overWord ||| (0x1Fu <<< 4))
              "blend illegal destination factor", blendTarget 40u (overWord ||| (0x1Fu <<< 9))
              "blend reserved bit", blendTarget 40u (overWord ||| (1u <<< 31))
              "fragment texture 1", sampleShader 40u 1 ]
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
        submit ctx (prefix @ [ view 40u 2u; sampler 41u; blendOver 42u; sampleShader 43u 0 ]) |> accept "prefix alone"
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
samplingRejections ()
samplingLifetimes ()
disposed ()
