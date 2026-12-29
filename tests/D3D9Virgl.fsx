// Requires Rbt.Gpu.Core and Rbt.Gpu.Frontends (Debug) and libvirglrenderer.so.1. No VM required.
// EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 dotnet fsi --exec tests/D3D9Virgl.fsx
#r "../src/Core/bin/Debug/net10.0/Rbt.Gpu.Core.dll"
#r "../src/Frontends/bin/Debug/net10.0/Rbt.Gpu.Frontends.dll"
#load "../src/Backends/Virgl.fs"
#load "../src/Backends/VirglDevice.fs"
#load "../src/Backends/VirglGpu1.fs"
#load "D3D9Fixtures.fsx"
#load "D3D9Draw.fsx"

open System
open System.Runtime.InteropServices
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.VirglGpu1

[<Literal>]
let lib = "libvirglrenderer.so.1"
[<DllImport(lib)>]
extern int virgl_renderer_init(nativeint cookie, int flags, nativeint callbacks)
[<DllImport(lib)>]
extern void virgl_renderer_cleanup(nativeint cookie)
[<DllImport("libGL.so.1")>]
extern nativeint glGetString(uint32 name)
[<DllImport(lib)>]
extern int virgl_renderer_context_create(int id, int length, string name)
[<DllImport(lib)>]
extern void virgl_renderer_context_destroy(int id)
[<DllImport(lib)>]
extern int virgl_renderer_resource_create(int[] args, nativeint iov, int count)
[<DllImport(lib)>]
extern void virgl_renderer_resource_unref(int id)
[<DllImport(lib)>]
extern void virgl_renderer_ctx_attach_resource(int ctx, int id)
[<DllImport(lib)>]
extern int virgl_renderer_submit_cmd(int[] words, int context, int length)
[<DllImport(lib)>]
extern int virgl_renderer_transfer_write_iov(int id, int ctx, int level, int stride, int layer, int[] box, int64 offset, nativeint[] iov, int count)
[<DllImport(lib)>]
extern int virgl_renderer_transfer_read_iov(int id, int ctx, int level, int stride, int layer, int[] box, int64 offset, nativeint[] iov, int count)

let check label status = if status <> 0 then failwithf "%s: %d" label status

let transfer write id width height (data: byte[]) =
    let pin = GCHandle.Alloc(data, GCHandleType.Pinned)
    try
        let box = [|0;0;0;width;height;1|]
        let iov = [|pin.AddrOfPinnedObject(); nativeint data.Length|]
        let stride = data.Length / height
        if write then virgl_renderer_transfer_write_iov(id, 1, 0, stride, data.Length, box, 0L, iov, 1) |> check "upload"
        else virgl_renderer_transfer_read_iov(id, 1, 0, stride, data.Length, box, 0L, iov, 1) |> check "readback"
    finally pin.Free()

/// Gpu/1 format codes, as emitted by Gpu1Transport, to VirGL formats.
let virglFormat code =
    match code with
    | 1 -> int Gpu.Virgl.Pipe.FmtB8G8R8A8Unorm
    | 2 -> int Gpu.Virgl.Pipe.FmtR8G8B8A8Unorm
    | 3 -> int Gpu.Virgl.Pipe.FmtR8Unorm
    | 4 -> int Gpu.Virgl.Pipe.FmtZ32Float
    | _ -> failwithf "Unknown Gpu/1 format %d" code

// One fresh context per submission, as the Gpu/1 driver provides. The command
// stream names resources by descriptor word 0, so creating them under those IDs
// lets virglrenderer execute the transport's packets unmodified.
let submit = Gpu1Submit(fun desc stream uploads readbackIndex result ->
    let word i k = int desc.[9*i+k]
    virgl_renderer_context_create(1, 3, "RBT") |> check "create context"
    let mutable created = 0
    try
        for i = 0 to uploads.Length-1 do
            let id = word i 0
            let args = [|id; word i 1; virglFormat (word i 2); word i 3; word i 4; word i 5; 1;1;0;0;0|]
            virgl_renderer_resource_create(args, 0n, 0) |> check "create resource"
            created <- created+1
            virgl_renderer_ctx_attach_resource(1, id)
            if uploads.[i].Length > 0 then transfer true id (word i 4) (word i 5) uploads.[i]
        virgl_renderer_submit_cmd(Array.map int stream, 1, stream.Length) |> check "submit"
        printfn "VirGL renderer: %s" (Marshal.PtrToStringAnsi(glGetString(0x1F01u)))
        transfer false (word readbackIndex 0) (word readbackIndex 4) (word readbackIndex 5) result
    finally
        virgl_renderer_context_destroy(1)
        for i = 0 to created-1 do virgl_renderer_resource_unref(word i 0))

let draw () =
    use dev = new VirglDevice(Gpu1Transport(submit)) :> IGpuDevice
    D3D9Draw.run Gpu.D3D9Reader.decodeBytes dev

// Version 1 callbacks without fence or GL context hooks; flags are EGL | surfaceless.
let callbacks = GCHandle.Alloc([|1n;0n;0n;0n;0n|], GCHandleType.Pinned)
try
    virgl_renderer_init(1n, 9, callbacks.AddrOfPinnedObject()) |> check "renderer init"
    try draw ()
    finally virgl_renderer_cleanup(1n)
finally callbacks.Free()
