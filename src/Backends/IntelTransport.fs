/// Linux i915 render-node transport. Only the IR device is exported: callers
/// cannot supply an instruction stream, batch, object list or softpin address.
module Rbt.Gpu.IntelTransport

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.ComponentModel
open System.IO
open System.Runtime.InteropServices
open Microsoft.Win32.SafeHandles
open Gpu.Intel
open Rbt.Gpu.Device
open Rbt.Gpu.Hardware

// Linux 64-bit DRM UAPI. Request lengths include all reserved fields.
[<DllImport("libc", SetLastError = true)>]
extern int private ioctl(SafeFileHandle fd, unativeint request, [<In; Out>] byte[] arg)
[<DllImport("libc", SetLastError = true)>]
extern nativeint private mmap(nativeint address, unativeint length, int prot, int flags, SafeFileHandle fd, int64 offset)
[<DllImport("libc", SetLastError = true)>]
extern int private munmap(nativeint address, unativeint length)

let private put (a: byte[]) off (x: int) = BinaryPrimitives.WriteInt32LittleEndian(a.AsSpan(off,4), x)
let private put64 (a: byte[]) off (x: uint64) = BinaryPrimitives.WriteUInt64LittleEndian(a.AsSpan(off,8), x)
let private get (a: byte[]) off = BinaryPrimitives.ReadInt32LittleEndian(a.AsSpan(off,4))
let private pinned (a: byte[]) f =
    let h = GCHandle.Alloc(a, GCHandleType.Pinned)
    try f (uint64 (h.AddrOfPinnedObject()))
    finally h.Free()

let private request fd (cmd: uint32) (arg: byte[]) =
    let number = cmd ||| 0x6400u ||| (uint32 arg.Length <<< 16)
    if ioctl(fd, unativeint number, arg) < 0 then
        let err = Marshal.GetLastPInvokeError()
        raise (Win32Exception(err, sprintf "i915 ioctl 0x%08x: %s" number (Win32Exception(err).Message)))

/// Maps a supported Intel i915 PCI device ID to its GfxVersion (900/1100/1200).
/// Only integrated parts with the media walker, LLC and known thread limits are
/// accepted; in particular Xe-HPG must never be dispatched as Xe-LP.
let tryGfxVersion (did: int) : int option =
    match did with
    | 0x1916 | 0x5916 | 0x5917
    | 0x3e91 | 0x3e92 | 0x3e96 | 0x3e98 | 0x3e9a | 0x3ea0 -> Some 900
    | 0x8a52 -> Some 1100
    | 0x4680 | 0x4682 | 0x4688 | 0x468a | 0x4690 | 0x4692 | 0x4693
    | 0x46a6 | 0x46a8 | 0x46aa | 0x462a | 0x4626 | 0x4628 | 0x46b0 | 0x46b1
    | 0x46b2 | 0x46b3 | 0x46c0 | 0x46c1 | 0x46c2 | 0x46c3 -> Some 1200
    | _ -> Option.None

let private identify fd =
    let name = Array.zeroCreate<byte> 16
    let version = Array.zeroCreate<byte> 64
    put64 version 16 (uint64 name.Length)
    pinned name (fun ptr -> put64 version 24 ptr; request fd 0xc0000000u version)
    if get version 16 <> 4 || Text.Encoding.ASCII.GetString(name,0,4) <> "i915" then
        invalidArg "path" "not an i915 DRM device"
    let param id =
        let arg = Array.zeroCreate<byte> 16
        let answer = Array.zeroCreate<byte> 4
        put arg 0 id
        pinned answer (fun ptr -> put64 arg 8 ptr; request fd 0xc0000046u arg)
        get answer 0
    if param 37 = 0 || param 17 = 0 then raise (NotSupportedException "i915 softpin and coherent LLC required")
    let did = param 4
    match tryGfxVersion did with
    | Some gfx -> gfx, did
    | Option.None -> raise (NotSupportedException(sprintf "unsupported Intel PCI ID 8086:%04x" did))

let private isaOffset = 0x6000

// One immutable submission BO holds batch, BT, RAW surfaces, CURBE, IDD and
// instruction heap. Scratch, if used, is a separate writable GEM object.
let private launch (desc: IntelDispatchDesc) baseVa scratchVa =
    let lx,ly,lz = desc.LocalSize
    let gx,gy,gz = desc.Workgroups
    let width = desc.Simd
    let lanes = lx*ly*lz
    let threads = (lanes + width - 1) / width
    if threads < 1 || threads > 56 || min gx (min gy gz) < 1 || desc.CrossThreadRegs <> 0 ||
       desc.PerThreadRegs <> 1 || desc.SubgroupIdIndex <> 0 || desc.SharedBytes <> 0 || desc.PushData.Length <> 0 then
        invalidArg "desc" "unsupported i915 media walker payload"
    let a = Array.zeroCreate<byte> (isaOffset + desc.KernelIsa.Length)
    let bt,curbe,idd = 0x400,0x4800,0x5000
    for bti,va,len in desc.Buffers do
        if bti < 0 || bti >= 253 || (va ||| len) &&& 3UL <> 0UL || len < 4UL || len > 0x40000000UL then
            invalidArg "desc" "invalid RAW buffer"
        let ss = 0x800 + bti * 64
        let n = int len - 1
        put a (bt+4*bti) ss
        put a ss ((4 <<< 29) ||| (0x1ff <<< 18))
        put a (ss+4) (2 <<< 25) // WB MOCS
        put a (ss+8) ((n &&& 127) ||| (((n >>> 7) &&& 0x3fff) <<< 16))
        put a (ss+12) ((n >>> 21) <<< 21)
        put64 a (ss+32) va
    for t in 0 .. threads-1 do put a (curbe+t*32) t
    put a (idd+16) bt // disable speculative BT prefetch over gaps
    put a (idd+20) (1 <<< 16)
    put a (idd+24) threads
    Array.Copy(desc.KernelIsa,0,a,isaOffset,desc.KernelIsa.Length)
    let mutable p = 0
    let emit v = put a p v; p <- p+4
    let addr v = put64 a p v; p <- p+8
    let flush flags = emit 0x7a000004; emit flags; addr 0UL; addr 0UL
    flush 0x00101020 // stall, RT and DC flush before switching pipelines
    emit 0x69040302
    flush 0x00100c04 // stall, invalidate IC, texture and state caches
    emit (if desc.GfxVersion = 900 then 0x61010011 else 0x61010014)
    addr 1UL; emit 0; addr (baseVa ||| 1UL); addr (baseVa ||| 1UL); addr 1UL
    addr ((baseVa + uint64 isaOffset) ||| 1UL)
    emit 1; emit (isaOffset ||| 1); emit 1; emit (((desc.KernelIsa.Length+4095) &&& -4096) ||| 1)
    addr 0UL; emit 0
    if desc.GfxVersion <> 900 then addr 0UL; emit 0
    let curbeBytes = ((threads+1) &&& -2)*32
    emit 0x70000007 // MEDIA_VFE_STATE
    addr (scratchVa ||| uint64 (Gen12Package.scratchEncoding desc.ScratchBytes))
    emit ((55 <<< 16) ||| (2 <<< 8)); emit 0; emit ((2 <<< 16) ||| (curbeBytes/32)); emit 0; emit 0; emit 0
    emit 0x70010002; emit 0; emit curbeBytes; emit curbe
    emit 0x70020002; emit 0; emit 32; emit idd
    emit 0x7105000d; emit 0; emit 0; emit 0
    emit (((match width with 8 -> 0 | 16 -> 1 | _ -> 2) <<< 30) ||| (threads-1))
    emit 0; emit 0; emit gx; emit 0; emit 0; emit gy; emit 0; emit gz
    emit (int ((1UL <<< (lanes-(threads-1)*width))-1UL)); emit -1
    emit 0x70040000; emit 0
    flush 0x00100020
    emit 0x05000000
    a, (p+7) &&& -8

type private I915(fd: SafeFileHandle, gfx: int, did: int) =
    let live = Dictionary<uint64,ComputeBo>()
    let pending = Queue<struct(uint64 * ComputeBo)>()
    let mutable nextVa = 0x100000000UL
    let mutable serial = 0UL
    let mutable doneThrough = 0UL
    let create bytes =
        if bytes = 0UL || bytes > 0x40000000UL || nextVa >= (1UL <<< 46) then invalidArg "bytes" "invalid i915 allocation"
        let arg = Array.zeroCreate<byte> 16
        put64 arg 0 bytes
        request fd 0xc000005bu arg
        let bo = { Id = uint64 (uint32 (get arg 8)); Size = bytes; GpuVa = nextVa }
        nextVa <- (nextVa + bytes + 8191UL) &&& ~~~4095UL
        bo
    let close (bo:ComputeBo) =
        let arg = Array.zeroCreate<byte> 8
        put arg 0 (int bo.Id)
        request fd 0x40000009u arg
    // GEM_PREAD/PWRITE are unavailable on Alder Lake. WB mmap is coherent on
    // these LLC parts; GEM_WAIT orders CPU access against outstanding writes.
    // A newly allocated submission object has no prior GPU users.
    let transfer write fresh (bo:ComputeBo) off (data:byte[]) =
        if off > bo.Size || uint64 data.Length > bo.Size-off then invalidArg "off" "invalid GEM range"
        if not fresh && pending.Count <> 0 then
            let busy = Array.zeroCreate<byte> 16
            put busy 0 (int bo.Id)
            put64 busy 8 UInt64.MaxValue
            request fd 0xc000006cu busy
        let arg = Array.zeroCreate<byte> 32
        put arg 0 (int bo.Id)
        put64 arg 16 2UL // I915_MMAP_OFFSET_WB
        request fd 0xc0000064u arg
        let length = unativeint bo.Size
        let ptr = mmap(0n,length,(if write then 3 else 1),1,fd,BinaryPrimitives.ReadInt64LittleEndian(arg.AsSpan(8,8)))
        if ptr = -1n then raise (Win32Exception(Marshal.GetLastPInvokeError()))
        try
            if write then Marshal.Copy(data,0,ptr+nativeint off,data.Length)
            else Marshal.Copy(ptr+nativeint off,data,0,data.Length)
        finally
            if munmap(ptr,length) <> 0 then raise (Win32Exception(Marshal.GetLastPInvokeError()))
    let wait fence timeout =
        if fence > serial then invalidArg "fence" "unknown i915 fence"
        if fence <= doneThrough then true else
        let struct(_,batch) = pending |> Seq.find (fun struct(n,_) -> n = fence)
        let arg = Array.zeroCreate<byte> 16
        put arg 0 (int batch.Id)
        put64 arg 8 (if timeout = UInt64.MaxValue then timeout else min timeout (uint64 Int64.MaxValue))
        try
            request fd 0xc000006cu arg
            // One context, one RCS timeline. GEM owns the remaining object
            // references even if the caller freed a buffer after submission.
            while doneThrough < fence do
                let struct(n,bo) = pending.Dequeue()
                doneThrough <- n
                close bo
            true
        with :? Win32Exception as e when e.NativeErrorCode = 62 -> false // ETIME
    let exec (objects:ResizeArray<ComputeBo>) batchBytes =
        let table = Array.zeroCreate<byte> (56*objects.Count)
        for i in 0 .. objects.Count-1 do
            let bo = objects[i]
            put table (56*i) (int bo.Id)
            put64 table (56*i+24) bo.GpuVa
            put64 table (56*i+32) (if i = objects.Count-1 then 24UL else 28UL) // PINNED | 48B | data WRITE
        let arg = Array.zeroCreate<byte> 64
        put arg 8 objects.Count; put arg 16 batchBytes
        put64 arg 40 0x801UL // RENDER | NO_RELOC
        pinned table (fun ptr -> put64 arg 0 ptr; request fd 0x40000069u arg)
    interface IDisposable with member _.Dispose() = fd.Dispose()
    interface IComputeTransport<IntelDispatchDesc> with
        member _.DeviceName = sprintf "i915 8086:%04x" did
        member _.AllocBo(bytes,alignment) =
            if alignment > 4096UL then invalidArg "alignment" "expected page alignment"
            let bo = create bytes
            live.Add(bo.Id,bo)
            bo
        member _.FreeBo bo =
            if live.Remove bo.Id then close bo
        member _.ReadBo(bo,off,data) = transfer false false live[bo.Id] off data
        member _.WriteBo(bo,off,data) = transfer true false live[bo.Id] off data
        member _.WaitFence(fence,timeout) = wait fence timeout
        member _.SubmitDispatch desc =
            if desc.GfxVersion <> gfx then invalidArg "desc" "Intel ISA generation mismatch"
            if pending.Count >= 32 then
                let struct(first,_) = pending.Peek()
                if not (wait first UInt64.MaxValue) then raise (TimeoutException "i915 submission backlog")
            let objects = ResizeArray<ComputeBo>()
            for _,va,len in desc.Buffers do
                let mutable found = false
                use it = (live.Values :> seq<ComputeBo>).GetEnumerator()
                while not found && it.MoveNext() do
                    let bo = it.Current
                    if va >= bo.GpuVa && len <= bo.Size && va-bo.GpuVa <= bo.Size-len then
                        if not (objects.Contains bo) then objects.Add bo
                        found <- true
                if not found then invalidArg "desc" "unowned Intel surface"
            let batch = create (uint64 (isaOffset+desc.KernelIsa.Length))
            try
                let scratch =
                    if desc.ScratchBytes = 0 then Option.None else
                    // Reserve 16 subslices x 16 EUs x 8 thread IDs. Scratch
                    // indexing uses physical IDs, including fused-off holes.
                    let bo = create (2048UL * uint64 (Gen12Package.scratchAlloc desc.ScratchBytes))
                    objects.Add bo
                    Some bo
                try
                    let bytes,n = launch desc batch.GpuVa (match scratch with Option.None -> 0UL | Some s -> s.GpuVa)
                    transfer true true batch 0UL bytes
                    objects.Add batch
                    exec objects n
                finally Option.iter close scratch
                serial <- serial+1UL
                pending.Enqueue(struct(serial,batch))
                serial
            with _ -> close batch; reraise()

/// Open one i915 render node. No GL/Vulkan driver or software fallback.
let openDevice (path:string) : IGpuDevice =
    if not (OperatingSystem.IsLinux()) || IntPtr.Size <> 8 then raise (PlatformNotSupportedException "Linux 64-bit i915 required")
    let fd = File.OpenHandle(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite)
    try
        let gfx,did = identify fd
        let transport = new I915(fd,gfx,did)
        match gfx with
        | 900 -> new IntelGen9Device(transport) :> IGpuDevice
        | 1100 -> new IntelGen11Device(transport) :> IGpuDevice
        | _ -> new IntelGen12Device(transport) :> IGpuDevice
    with _ -> fd.Dispose(); reraise()
