/// Linux amdgpu render nodes. The only public entry point accepts an IR
/// device, never raw shader text, GPU addresses, a BO list or PM4 words.
module Rbt.Gpu.AmdTransport

open System
open System.IO
open System.ComponentModel
open System.Collections.Generic
open System.Runtime.InteropServices
open Microsoft.Win32.SafeHandles
open Rbt.Gpu.Device
open Rbt.Gpu.Hardware

// libdrm_amdgpu 64-bit API. initialize2(false) prevents fd deduplication:
// each device has its own GPUVM, including within the same process.
[<Literal>]
let private lib = "libdrm_amdgpu.so.1"
[<Struct; StructLayout(LayoutKind.Sequential)>]
type private Allocation = { Size:uint64; Alignment:uint64; Heap:uint32; Flags:uint64 }
[<Struct; StructLayout(LayoutKind.Sequential)>]
type private Ib = { Flags:uint64; Va:uint64; Dwords:uint32 }
[<Struct; StructLayout(LayoutKind.Sequential)>]
type private Request =
    { Flags:uint64; Ip:uint32; Instance:uint32; Ring:uint32; Resources:nativeint
      DependencyCount:uint32; Dependencies:nativeint; Count:uint32; Ibs:nativeint
      mutable Sequence:uint64; FenceBuffer:nativeint; FenceOffset:uint64 }
[<Struct; StructLayout(LayoutKind.Sequential)>]
type private Fence = { Context:nativeint; Ip:uint32; Instance:uint32; Ring:uint32; Sequence:uint64 }

[<DllImport("libdrm.so.2")>] extern int private drmGetNodeTypeFromFd(SafeFileHandle fd)
[<DllImport(lib)>] extern int private amdgpu_device_initialize2(SafeFileHandle fd, byte deduplicate, uint32& major, uint32& minor, nativeint& dev)
[<DllImport(lib)>] extern int private amdgpu_device_deinitialize(nativeint dev)
[<DllImport(lib)>] extern int private amdgpu_query_info(nativeint dev, uint32 query, uint32 size, [<Out>] uint32[] info)
[<DllImport(lib)>] extern int private amdgpu_query_hw_ip_info(nativeint dev, uint32 ip, uint32 instance, [<Out>] uint32[] info)
[<DllImport(lib)>] extern int private amdgpu_cs_ctx_create(nativeint dev, nativeint& ctx)
[<DllImport(lib)>] extern int private amdgpu_cs_ctx_free(nativeint ctx)
[<DllImport(lib)>] extern int private amdgpu_cs_query_reset_state(nativeint ctx, uint32& state, uint32& hangs)
[<DllImport(lib)>] extern int private amdgpu_bo_alloc(nativeint dev, Allocation& request, nativeint& bo)
[<DllImport(lib)>] extern int private amdgpu_bo_free(nativeint bo)
[<DllImport(lib)>] extern int private amdgpu_bo_cpu_map(nativeint bo, nativeint& cpu)
[<DllImport(lib)>] extern int private amdgpu_bo_cpu_unmap(nativeint bo)
[<DllImport(lib)>] extern int private amdgpu_va_range_alloc(nativeint dev, uint32 kind, uint64 size, uint64 alignment, uint64 requested, uint64& va, nativeint& range, uint64 flags)
[<DllImport(lib)>] extern int private amdgpu_va_range_free(nativeint range)
[<DllImport(lib)>] extern int private amdgpu_bo_va_op_raw(nativeint dev, nativeint bo, uint64 offset, uint64 size, uint64 va, uint64 flags, uint32 operation)
[<DllImport(lib)>] extern int private amdgpu_bo_list_create(nativeint dev, uint32 count, nativeint[] handles, nativeint priorities, nativeint& list)
[<DllImport(lib)>] extern int private amdgpu_bo_list_destroy(nativeint list)
[<DllImport(lib)>] extern int private amdgpu_cs_submit(nativeint ctx, uint64 flags, Request& request, uint32 count)
[<DllImport(lib)>] extern int private amdgpu_cs_query_fence_status(Fence& fence, uint64 timeoutNs, uint64 flags, uint32& expired)

let private check operation result =
    if result <> 0 then raise (Win32Exception(-result, "amdgpu " + operation + ": " + Win32Exception(-result).Message))

let private compute = 1u // AMDGPU_HW_IP_COMPUTE, instance 0 ring 0

type private Mapping = { Bo:ComputeBo; Handle:nativeint; Cpu:nativeint; Range:nativeint; Bytes:uint64 }

type private Transport(fd:SafeFileHandle, dev:nativeint, ctx:nativeint, target, alignment) =
    let live = Dictionary<uint64, Mapping>()
    let mutable pending : Mapping option = Option.None
    let mutable serial = 0UL
    let mutable sequence = 0UL
    let mutable disposed = false
    let release m =
        amdgpu_bo_cpu_unmap m.Handle |> ignore
        amdgpu_bo_va_op_raw(dev,m.Handle,0UL,m.Bytes,m.Bo.GpuVa,0UL,2u) |> ignore
        amdgpu_va_range_free m.Range |> ignore
        amdgpu_bo_free m.Handle |> ignore
    let allocate size executable =
        if size = 0UL || size > 0x40000000UL then invalidArg "size" "invalid AMD BO size"
        let bytes = (size+4095UL) &&& ~~~4095UL
        let mutable request = { Size=bytes; Alignment=4096UL; Heap=2u; Flags=1UL } // GTT, CPU access
        let mutable handle,range,cpu,va = 0n,0n,0n,0UL
        amdgpu_bo_alloc(dev,&request,&handle) |> check "BO allocation"
        try
            amdgpu_va_range_alloc(dev,0u,bytes,4096UL,0UL,&va,&range,0UL) |> check "GPUVA allocation"
            amdgpu_bo_cpu_map(handle,&cpu) |> check "CPU mapping"
            // Raw variant respects PTE permissions: RX launch or RW data, never RWX.
            let permissions = if executable then 10UL else 6UL
            amdgpu_bo_va_op_raw(dev,handle,0UL,bytes,va,permissions,1u) |> check "GPU mapping"
            { Bo={ Id=va; GpuVa=va; Size=size }; Handle=handle; Range=range; Cpu=cpu; Bytes=bytes }
        with _ ->
            if cpu <> 0n then amdgpu_bo_cpu_unmap handle |> ignore
            if range <> 0n then amdgpu_va_range_free range |> ignore
            amdgpu_bo_free handle |> ignore
            reraise()
    let wait id timeout =
        if id > serial then invalidArg "id" "unknown AMD fence"
        match pending with
        | Some m when id = serial ->
            let mutable fence = { Context=ctx; Ip=compute; Instance=0u; Ring=0u; Sequence=sequence }
            let mutable expired = 0u
            amdgpu_cs_query_fence_status(&fence,timeout,0UL,&expired) |> check "fence wait"
            if expired = 0u then false else
            release m
            pending <- Option.None
            let mutable state,hangs = 0u,0u
            amdgpu_cs_query_reset_state(ctx,&state,&hangs) |> check "reset status"
            if state <> 0u || hangs <> 0u then invalidOp "GPU reset during AMD dispatch"
            true
        | _ -> true
    let drain () = if not (wait serial UInt64.MaxValue) then raise (TimeoutException "amdgpu fence")
    let pointer (bo:ComputeBo) off length =
        let m = live[bo.Id]
        if off > m.Bo.Size || uint64 length > m.Bo.Size-off then invalidArg "off" "out-of-range AMD BO access"
        drain()
        m.Cpu + nativeint off
    let submit (desc:RdnaDispatchDesc) =
        let bytes = AmdLaunch.size target desc
        // One in flight per context. Never release a VA or reuse a client BO
        // while a previous IB or instruction fetch might still reference it.
        drain()
        let handles = HashSet<nativeint>()
        for i = 0 to desc.Program.Arguments.Length-1 do
            let va = BitConverter.ToUInt64(desc.Kernargs,8*i)
            match live.Values |> Seq.tryFind (fun m -> va >= m.Bo.GpuVa && va-m.Bo.GpuVa < m.Bo.Size) with
            | Some m -> handles.Add m.Handle |> ignore
            | Option.None -> invalidArg "desc" "kernarg references an unmapped BO"
        let m = allocate bytes true
        let mutable list = 0n
        try
            let words = AmdLaunch.commands desc m.Bo.GpuVa alignment
            Marshal.Copy(desc.Kernargs,0,m.Cpu + nativeint AmdLaunch.argsOffset,desc.Kernargs.Length)
            Marshal.Copy(desc.Program.Code,0,m.Cpu + nativeint AmdLaunch.codeOffset,desc.Program.Code.Length)
            for i = 0 to words.Length-1 do Marshal.WriteInt32(m.Cpu,i*4,int words[i])
            handles.Add m.Handle |> ignore
            amdgpu_bo_list_create(dev,uint32 handles.Count,Seq.toArray handles,0n,&list) |> check "BO list"
            let ib = GCHandle.Alloc({ Flags=0UL; Va=m.Bo.GpuVa; Dwords=uint32 words.Length },GCHandleType.Pinned)
            try
                let mutable request =
                    { Flags=0UL; Ip=compute; Instance=0u; Ring=0u; Resources=list; DependencyCount=0u; Dependencies=0n
                      Count=1u; Ibs=ib.AddrOfPinnedObject(); Sequence=0UL; FenceBuffer=0n; FenceOffset=0UL }
                Threading.Thread.MemoryBarrier()
                amdgpu_cs_submit(ctx,0UL,&request,1u) |> check "compute submission"
                sequence <- request.Sequence
                serial <- serial+1UL
                pending <- Some m
                serial
            finally ib.Free()
        finally
            if list <> 0n then amdgpu_bo_list_destroy list |> ignore
            if pending.IsNone then release m
    interface IComputeTransport<RdnaDispatchDesc> with
        member _.DeviceName = "amdgpu " + Gpu.Rdna.targetName target
        member _.AllocBo(size,align) =
            if align <> 4096UL then invalidArg "align" "expected page-aligned AMD BO"
            let m = allocate size false
            live.Add(m.Bo.Id,m)
            m.Bo
        member _.FreeBo bo =
            drain()
            let m = live[bo.Id]
            live.Remove bo.Id |> ignore
            release m
        member _.WriteBo(bo,off,data) = Marshal.Copy(data,0,pointer bo off data.Length,data.Length)
        member _.ReadBo(bo,off,data) = Marshal.Copy(pointer bo off data.Length,data,0,data.Length)
        member _.SubmitDispatch desc = submit desc
        member _.WaitFence(id,timeout) = wait id timeout
    interface IDisposable with
        member _.Dispose() =
            if not disposed then
                drain()
                disposed <- true
                for m in live.Values do release m
                live.Clear()
                amdgpu_cs_ctx_free ctx |> ignore
                amdgpu_device_deinitialize dev |> ignore
                fd.Dispose()

/// Opt-in Linux render node for Raven/Picasso and Navi 22. No display ownership.
let openDevice (path:string) : IGpuDevice =
    if not (OperatingSystem.IsLinux() && Environment.Is64BitProcess && BitConverter.IsLittleEndian && Environment.SystemPageSize=4096) then
        raise (PlatformNotSupportedException "amdgpu requires 64-bit little-endian Linux with 4 KiB pages")
    let fd = File.OpenHandle(path,FileMode.Open,FileAccess.ReadWrite,FileShare.ReadWrite)
    let mutable dev,ctx = 0n,0n
    try
        if drmGetNodeTypeFromFd fd <> 2 then invalidArg "path" "expected a DRM render node"
        let mutable major,minor = 0u,0u
        amdgpu_device_initialize2(fd,0uy,&major,&minor,&dev) |> check "device initialization"
        if major <> 3u then raise (NotSupportedException "expected amdgpu DRM 3.x")
        let info,ip = Array.zeroCreate<uint32> 5,Array.zeroCreate<uint32> 8
        amdgpu_query_info(dev,0x16u,20u,info) |> check "ASIC identification"
        amdgpu_query_hw_ip_info(dev,compute,0u,ip) |> check "compute IP query"
        let target = AmdLaunch.identify (int info[0]) (int info[4]) (int ip[0]) ip[7]
        let aligned n = n > 0u && n <= 4096u && 4096u % n = 0u
        if ip[6] &&& 1u = 0u || not (aligned ip[4] && aligned ip[5]) then
            raise (NotSupportedException "unsupported amdgpu compute ring or IB alignment")
        amdgpu_cs_ctx_create(dev,&ctx) |> check "context creation"
        let transport = new Transport(fd,dev,ctx,target,int ip[5])
        new AmdRdnaDevice(target,transport) :> IGpuDevice
    with _ ->
        if ctx <> 0n then amdgpu_cs_ctx_free ctx |> ignore
        if dev <> 0n then amdgpu_device_deinitialize dev |> ignore
        fd.Dispose()
        reraise()
