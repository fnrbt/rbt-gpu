// dotnet fsi -I:src/Backends/bin/Debug/net10.0 tests/AmdRender.fsx [-- /dev/dri/renderD128]
#r "Rbt.Gpu.Core.dll"
#r "Rbt.Gpu.Intel.dll"
#r "Rbt.Gpu.Backends.dll"
#load "RenderFixture.fs" "AmdDisasm.fs" "AmdGfx9.fs"
#load "../src/Backends/AmdLaunch.fs" "../src/Backends/ShaderRaster.fs"

open System
open System.Collections.Generic
open Gpu.Rdna
open Rbt.Gpu
open Rbt.Gpu.Hardware
open RenderFixture

let launchVa = 0x100000000UL
let unpack (d:RdnaDispatchDesc) =
    let p = d.Program
    let size = AmdLaunch.size p.Target d
    let ib = AmdLaunch.commands d launchVa 256
    if uint64 ib.Length * 4UL >= size || ib.Length % 64 <> 0 then failwith "invalid IB size"
    let regs = Array.zeroCreate<uint32> 1024
    let mutable pos,launched,invalidated = 0,false,false
    while pos < ib.Length do
        let header = ib[pos]
        let count = 2 + int ((header >>> 16) &&& 0x3fffu)
        let word i = ib[pos+i]
        match header &&& 0xffffu with
        | 0x1000u when header=0xffff1000u -> pos <- pos+1
        | 0x5802u when pos=0 ->
            invalidated <- if p.Target=Gfx902 then count=7 && word 1 &&& 0x20000000u <> 0u else count=8 && word 7 &&& 1u <> 0u
            pos <- pos+count
        | 0x7602u when not launched ->
            Array.Copy(ib,pos+2,regs,int (word 1),count-2)
            pos <- pos+count
        | 0x1502u when not launched && invalidated && count=5 ->
            let expected = if p.Target=Gfx902 then 0x41u else 0x8041u
            if (int (word 1),int (word 2),int (word 3)) <> d.Workgroups || word 4 <> expected then failwith "wrong grid or wave mode"
            pos <- pos+count
            launched <- true
        | _ -> failwithf "unexpected MEC packet 0x%08x" header
    let program = (uint64 regs[0x20c] <<< 8) ||| (uint64 regs[0x20d] <<< 40)
    if not launched || program <> launchVa + uint64 AmdLaunch.codeOffset || regs[0x212] <> p.ComputePgmRsrc1 ||
       regs[0x213] <> p.DispatchRsrc2 || (int regs[0x207],int regs[0x208],int regs[0x209]) <> p.LocalSize then
        failwith "wrong program address, workgroup or resource programming"
    let count = int (regs[0x213] >>> 1 &&& 31u)
    regs[0x240 .. 0x240+count-1]

type Vega() =
    let memory = Dictionary<uint64,byte[]>()
    let mutable next = 0x200000000UL
    let mutable fence = 0UL
    let resolve va = memory[va &&& ~~~4095UL],int (va &&& 4095UL)
    let read va = let data,off = resolve va in BitConverter.ToUInt32(data,off)
    let write va (value:uint32) =
        if va<0x200000000UL then failwith "write into immutable launch mapping"
        let data,off = resolve va
        BitConverter.TryWriteBytes(data.AsSpan(off,4),value) |> ignore
    interface IComputeTransport<RdnaDispatchDesc> with
        member _.DeviceName = "gfx902 emulator"
        member _.AllocBo(n,alignment) =
            if n>4096UL || alignment<>4096UL then failwith "expected small page-aligned fixture BO"
            let va = next
            next <- next+4096UL
            memory.Add(va,Array.zeroCreate (int n))
            {Id=va;GpuVa=va;Size=n}
        member _.FreeBo b = memory.Remove b.Id |> ignore
        member _.WriteBo(b,off,bytes) = bytes.CopyTo(memory[b.Id],int off)
        member _.ReadBo(b,off,bytes) = Array.Copy(memory[b.Id],int off,bytes,0,bytes.Length)
        member _.WaitFence(f,_) = f<=fence
        member _.SubmitDispatch d =
            let user = unpack d
            let gx,gy,gz = d.Workgroups
            if gy<>1 || gz<>1 then failwith "unexpected 3D raster grid"
            memory[launchVa+uint64 AmdLaunch.argsOffset] <- d.Kernargs
            for group in 0..gx-1 do AmdGfx9.execute d.Program user group read write
            fence <- fence+1UL
            fence

let navi22 () =
    let rejectDevice did family major discovery =
        try
            AmdLaunch.identify did family major discovery |> ignore
            failwith "accepted mismatched compute IP"
        with :? NotSupportedException -> ()
    rejectDevice 0x73df 143 10 0x0a0300u
    rejectDevice 0x15dd 142 10 0u
    rejectDevice 0x15d8 143 9 0u
    rejectDevice 0x73bf 143 10 0x0a0302u
    let draw : Gpu.ShaderRaster.Draw =
        { Pipeline=pipelineState {Id=1UL} {Id=2UL} [||]; VS=vs; PS=Some ps
          Width=8; Height=8; Viewport=(0.f,0.f,8.f,8.f,0.f,1.f); Scissor=(0,0,8,8); BlendConstant=Unchecked.defaultof<Device.Color4>
          Vertices=[|2,0,144|]; Index=Some(3,0,Device.IndexFormat.Uint16); Uniforms=Map.empty
          Textures=Map [0,{Binding=4;Offset=0;Width=2;Height=1;Format=Device.RGBA8Unorm}]; Samplers=Map [0,samplerState]
          Count=6; Instances=1; First=1; BaseVertex=0; FirstInstance=0 }
    let p = Gpu.ShaderRaster.drawKernel draw |> compile Gfx1031 |> ok
    let args = packKernargs p (1,1,1) (function Storage b -> uint64 (b+1)*4096UL | _ -> failwith "unexpected uniform")
    let descriptor = { Program=p; Workgroups=(1,1,1); Kernargs=args }
    let rejectLaunch target d =
        try
            AmdLaunch.size target d |> ignore
            failwith "accepted invalid compute submission"
        with :? ArgumentException -> ()
    rejectLaunch Gfx902 descriptor
    rejectLaunch Gfx1031 { descriptor with Kernargs=args[1..] }
    rejectLaunch Gfx1031 { descriptor with Program={p with ComputePgmRsrc2=p.ComputePgmRsrc2 ||| 1u} }
    let user = unpack descriptor
    if (uint64 user[p.KernargSgpr] ||| (uint64 user[p.KernargSgpr+1] <<< 32)) <> launchVa+uint64 AmdLaunch.argsOffset then failwith "bad argument pointer"
    let assembly = AmdDisasm.disassemble p
    for op in ["global_load";"global_store";"v_mul_f32";"s_endpgm"] do
        if not (assembly.Contains op) then failwithf "missing %s" op
    printfn "gfx1031 compiled and decoded indexed draw (%d bytes), wave32 MEC launch verified" p.Code.Length

match fsi.CommandLineArgs[1..] with
| [||] ->
    run (new AmdRdnaDevice(Gfx902,Vega()))
    navi22()
| [|node|] -> run (AmdTransport.openDevice node)
| _ -> invalidArg "args" "expected optional amdgpu render node"
