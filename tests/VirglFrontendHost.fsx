// A VirglDevice whose Gpu/1 submissions execute in libvirglrenderer.so.1.
// The loading script references the assemblies and loads the VirGL backend first.

open System
open System.Runtime.InteropServices
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1

module private Native =
    [<Literal>]
    let Lib = "libvirglrenderer.so.1"
    [<DllImport(Lib)>]
    extern int virgl_renderer_init(nativeint cookie, int flags, nativeint callbacks)
    [<DllImport(Lib)>]
    extern void virgl_renderer_cleanup(nativeint cookie)
    [<DllImport("libGL.so.1")>]
    extern nativeint glGetString(uint32 name)
    [<DllImport(Lib)>]
    extern int virgl_renderer_context_create(int id, int length, string name)
    [<DllImport(Lib)>]
    extern void virgl_renderer_context_destroy(int id)
    [<DllImport(Lib)>]
    extern int virgl_renderer_resource_create(int[] args, nativeint iov, int count)
    [<DllImport(Lib)>]
    extern void virgl_renderer_resource_unref(int id)
    [<DllImport(Lib)>]
    extern void virgl_renderer_ctx_attach_resource(int ctx, int id)
    [<DllImport(Lib)>]
    extern int virgl_renderer_submit_cmd(uint32[] words, int context, int length)
    [<DllImport(Lib)>]
    extern int virgl_renderer_transfer_write_iov(int id, int ctx, int level, int stride, int layer, int[] box, int64 offset, nativeint[] iov, int count)
    [<DllImport(Lib)>]
    extern int virgl_renderer_transfer_read_iov(int id, int ctx, int level, int stride, int layer, int[] box, int64 offset, nativeint[] iov, int count)

let private check label status = if status <> 0 then failwithf "VirGL %s failed: %d" label status

/// Gpu/1 format codes, as emitted by Gpu1Transport, to VirGL formats.
let private virglFormat code =
    match code with
    | 1u -> Pipe.FmtB8G8R8A8Unorm
    | 2u -> Pipe.FmtR8G8B8A8Unorm
    | 3u -> Pipe.FmtR8Unorm
    | 4u -> Pipe.FmtZ32Float
    | 5u -> Pipe.FmtS8UintZ24Unorm
    | _ -> failwithf "Unknown Gpu/1 format %d" code

/// Six for a cube, whose faces are packed one after the other in +X, -X, +Y, -Y, +Z, -Z order.
let private layersOf target = if target = Pipe.TextureCube then 6 else 1

/// Transfer all of a resource, one layer at a time. Gpu1Transport validates everything else;
/// the size is checked here because native code accesses `data` through a raw pointer.
let private transfer write id target width height (data: byte[]) =
    let layers = layersOf target
    let stride = width * (if target = Pipe.Buffer then 1 else 4)
    let layerBytes = stride * height
    if data.Length <> layers * layerBytes then failwithf "Resource %d transfers %d bytes" id data.Length
    let pin = GCHandle.Alloc(data, GCHandleType.Pinned)
    try
        let iov = [| pin.AddrOfPinnedObject(); nativeint data.Length |]
        for layer in 0 .. layers - 1 do
            let box = [| 0; 0; layer; width; height; 1 |]
            let offset = int64 layer * int64 layerBytes
            if write then Native.virgl_renderer_transfer_write_iov(id, 1, 0, stride, layerBytes, box, offset, iov, 1) |> check "upload"
            else Native.virgl_renderer_transfer_read_iov(id, 1, 0, stride, layerBytes, box, offset, iov, 1) |> check "readback"
    finally pin.Free()

let private softwareRenderers =
    [| "llvmpipe"; "softpipe"; "lavapipe"; "swrast"; "OpenSWR"; "SwiftShader"; "Software Rasterizer" |]

/// The renderer last printed. Only accessed under rendererGate.
let mutable private reportedRenderer = ""

/// Check the GL renderer of the current context against VIRGL_REQUIRE_RENDERER, every
/// time, but only print it when it changes.
let private reportRenderer () =
    let name = Marshal.PtrToStringAnsi(Native.glGetString 0x1F01u)
    if String.IsNullOrWhiteSpace name then failwith "VirGL context has no GL_RENDERER"
    let contains (part: string) = name.Contains(part, StringComparison.OrdinalIgnoreCase)
    if name <> reportedRenderer then
        let kind =
            if Array.exists contains softwareRenderers then "SOFTWARE, not evidence of physical acceleration"
            else "not a known software renderer"
        printfn "VirGL renderer: %s [%s]" name kind
        reportedRenderer <- name
    let required = Environment.GetEnvironmentVariable "VIRGL_REQUIRE_RENDERER"
    if not (String.IsNullOrWhiteSpace required) && not (contains (required.Trim())) then
        failwithf "VirGL renderer '%s' does not match VIRGL_REQUIRE_RENDERER='%s'" name required

// virglrenderer's state is global to the process.
let private rendererGate = obj ()

/// GL_RENDERER of the last submission, or empty before the first. For tests that must
/// refuse software renderers, which this host otherwise only reports.
let rendererName () = lock rendererGate (fun () -> reportedRenderer)

/// Run `action` with a renderer that lives on the calling thread for just this call,
/// since its GL context is only current there.
let private withRenderer action =
    lock rendererGate (fun () ->
        // Version 1 callbacks without fence or GL context hooks; flags are EGL | surfaceless.
        let callbacks = GCHandle.Alloc([| 1n; 0n; 0n; 0n; 0n |], GCHandleType.Pinned)
        try
            Native.virgl_renderer_init(1n, 9, callbacks.AddrOfPinnedObject()) |> check "renderer init"
            try action ()
            finally Native.virgl_renderer_cleanup 1n
        finally callbacks.Free())

/// Execute the commands in a fresh context and return the pixels of one resource.
let private execute (desc: uint32[]) (stream: uint32[]) (uploads: byte[][]) readbackIndex size =
    let word i k = int desc.[9*i + k]
    Native.virgl_renderer_context_create(1, 3, "RBT") |> check "context creation"
    let mutable created = 0
    try
        for i in 0 .. uploads.Length - 1 do
            let id = word i 0
            // The last five are depth, array size, last level, samples and flags.
            let args = [| id; word i 1; int (virglFormat desc.[9*i + 2]); word i 3; word i 4; word i 5
                          1; layersOf desc.[9*i + 1]; 0; 0; 0 |]
            Native.virgl_renderer_resource_create(args, 0n, 0) |> check "resource creation"
            created <- created + 1
            Native.virgl_renderer_ctx_attach_resource(1, id)
            if uploads.[i].Length > 0 then transfer true id desc.[9*i + 1] (word i 4) (word i 5) uploads.[i]
        Native.virgl_renderer_submit_cmd(stream, 1, stream.Length) |> check "submission"
        reportRenderer ()
        let pixels = Array.zeroCreate<byte> size
        transfer false (word readbackIndex 0) desc.[9*readbackIndex + 1] (word readbackIndex 4) (word readbackIndex 5) pixels
        pixels
    finally
        Native.virgl_renderer_context_destroy 1
        for i in 0 .. created - 1 do Native.virgl_renderer_resource_unref(word i 0)

/// A device that renders with virglrenderer. After each successful submission,
/// `onSubmission` synchronously observes the generated VirGL words and the pixels
/// exactly as virglrenderer returned them. Nothing modifies either array later:
/// the transport builds new words each time, and gets its own copy of the pixels.
let device (onSubmission: uint32[] -> byte[] -> unit) : IGpuDevice =
    let submit = Gpu1Submit(fun desc stream uploads readbackIndex readback ->
        let pixels = withRenderer (fun () -> execute desc stream uploads readbackIndex readback.Length)
        Buffer.BlockCopy(pixels, 0, readback, 0, pixels.Length)
        onSubmission stream pixels)
    new VirglDevice(Gpu1Transport(submit)) :> IGpuDevice
