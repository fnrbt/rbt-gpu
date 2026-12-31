// dotnet fsi tests/DxbcReader.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/DxbcFormat.fs" "../src/Frontends/DxbcAlu.fs" "../src/Frontends/DxbcReader.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open System.Numerics
open Gpu.DxbcReader
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

let equal expected actual = if actual <> expected then failwithf "expected %A; got %A" expected actual
let decode bytes = match decodeBytes bytes with Ok k -> k | Error s -> failwith s
let reject bytes = match decodeBytes bytes with Error _ -> () | Ok k -> failwithf "unexpected success: %s" (Gpu.Ir.Print.kernel k)

#load "DxbcFixtures.fsx"
open DxbcFixtures

let testFixtures () =
    let bindings = Bindings()
    let data = Array.create 56 0xffuy
    bindings[struct(0,0)] <- Storage { Bytes=data; Start=4; Size=48 }
    // Store(4*(group.x+2*group.y+6*group.z), group.x+2*group.y+6*group.z)
    dispatch (Shader.compile (decode compute)) bindings 2 3 2
    equal [|UInt32.MaxValue; yield! [0u..11u]; UInt32.MaxValue|] (Array.init 14 (fun i -> read32 data (4*i)))
    let structured = Array.zeroCreate 512
    bindings[struct(0,0)] <- Storage { Bytes=structured; Start=0; Size=structured.Length }
    let cb = Array.zeroCreate 16
    write32 cb 0 0xff800001u
    bindings[struct(0,152)] <- Storage { Bytes=cb; Start=0; Size=16 }
    dispatch (Shader.compile (decode clear)) bindings 2 1 1
    equal (Array.create 128 0xff800001u) (Array.init 128 (fun i -> read32 structured (4*i)))
    let execute shader init =
        let p = Shader.compile (decode shader)
        let lanes = Array.init (if p.Quad then 4 else 1) (fun _ -> Lane p)
        for lane in lanes do init lane
        run p bindings Unchecked.defaultof<Slice> lanes
        lanes[0]
    let vs = execute vertex (fun l -> l.Inputs[0] <- Vector4(-0.25f,0.5f,0.75f,0.125f))
    equal (Vector4(-0.25f,0.5f,0f,1f)) vs.Position
    for index,expected in [0u,Vector4(-1f,-1f,0f,1f); 1u,Vector4(3f,-1f,0f,1f); 2u,Vector4(-1f,3f,0f,1f)] do
        equal expected (execute fullscreen (fun l -> l.Index <- index)).Position
    equal (Vector4(0.5f)) (execute pixel ignore).Outputs[0]
    let color = Vector4(0.25f,0.75f,0.875f,1f)
    let pos = Vector4(0.5f,0f,0.5f,1f)
    let v = execute colorVertex (fun l -> l.Inputs[0] <- pos; l.Inputs[1] <- color)
    equal pos v.Position
    let p = execute colorPixel (fun l -> Array.blit v.Outputs 0 l.Inputs 0 l.Inputs.Length)
    equal color p.Outputs[0]
    bindings[struct(0,8)] <- Texture({ Width=2; Height=1; Format=RGBA8Unorm; Data=[|255uy;0uy;0uy;255uy;0uy;255uy;0uy;255uy|] },Option.None)
    bindings[struct(0,136)] <- Filter {
        AddressModeU=ClampToEdge;AddressModeV=ClampToEdge;AddressModeW=ClampToEdge
        MinFilter=Nearest;MagFilter=Nearest;MipmapFilter=Nearest;MaxAnisotropy=1f;Compare=Option.None }
    equal (Vector4(1f,0f,0f,1f)) (execute sampled ignore).Outputs[0]

let replace bytes offset value =
    let copy = Array.copy bytes
    write32 copy offset value
    copy

// SM4 SHDR: masked in-place permutation must observe the old values in both lanes.
let swizzle () =
    let body = [|0x40u; 26u; 0x03000065u;0x001020f2u;0u; 0x02000068u;1u
                 0x08000036u;0x001000f2u;0u;0x4002u;bits 1f;bits 2f;bits 3f;bits 4f
                 0x05000036u;0x00100032u;0u;0x00100016u;0u
                 0x05000036u;0x001020f2u;0u;0x00100e46u;0u;0x0100003eu|]
    let bytes = Array.append pixel[..111] (Array.zeroCreate (8+body.Length*4))
    write32 bytes 24 (uint32 bytes.Length)
    write32 bytes 112 0x52444853u
    write32 bytes 116 (uint32 body.Length*4u)
    Array.iteri (fun i v -> write32 bytes (120+4*i) v) body
    let shader = Shader.compile (decode bytes)
    let lane = Lane shader
    run shader (Bindings()) Unchecked.defaultof<Slice> [|lane|]
    equal (Vector4(2f,1f,3f,4f)) lane.Outputs[0]
    reject (replace bytes (120+4*18) 0x001000f2u) // source encoded as destination
    reject (replace bytes (120+4*16) 0x00100002u) // empty write mask
    reject (replace bytes (120+4*17) 1u) // temp past dcl_temps
    reject (replace bytes (120+4*18) 0x00900016u) // relative addressing
    reject (replace bytes (120+4*8) 0x00100032u) // z,w undefined

// Load two DWORDs from t0 per thread, swap them, add [3,5] and write to u0.
let rawTransform () =
    let code = [|
        0x50050u;0u;0x0100086au
        0x030000a1u;0x00107000u;0u
        0x0300009du;0x0011e000u;0u
        0x0200005fu;0x00020012u
        0x02000068u;2u
        0x0400009bu;2u;1u;1u
        0x06000029u;0x00100012u;0u;0x0002000au;0x4001u;3u
        0x890000a5u;0x800002c2u;0x00199983u;0x00100032u;1u;0x0010000au;0u;0x00107046u;0u
        0x0a00001eu;0x00100032u;1u;0x00100016u;1u;0x4002u;3u;5u;0u;0u
        0x070000a6u;0x0011e032u;0u;0x0010000au;0u;0x00100046u;1u
        0x0100003eu |]
    code[1] <- uint32 code.Length
    let shader = Array.append compute[..83] (code |> Array.collect BitConverter.GetBytes)
    write32 shader 24 (uint32 shader.Length)
    write32 shader 80 (uint32 code.Length*4u)
    let bindings = Bindings()
    let input = [|1u;2u;3u;4u;5u;6u;0xffffffffu;7u|] |> Array.collect BitConverter.GetBytes
    let output = Array.zeroCreate input.Length
    bindings[struct(0,8)] <- Storage { Bytes=input; Start=0; Size=input.Length }
    bindings[struct(0,0)] <- Storage { Bytes=output; Start=0; Size=output.Length }
    dispatch (Shader.compile (decode shader)) bindings 2 1 1
    equal [|5u;6u;7u;8u;9u;10u;10u;4u|] (Array.init 8 (fun i -> read32 output (4*i)))
    reject (replace shader (84+24*4) 0x80002302u) // structured annotation on raw load
    reject (replace shader (84+31*4) 1u) // undeclared t1
    let immediateAddress = replace shader (84+28*4) 0x4001u
    reject (replace immediateAddress (84+29*4) 2u) // unaligned address
    reject (replace immediateAddress (84+29*4) 0xfffffffcu) // second lane wraps

// Reuse the FXC signatures, replacing just the token stream.
let controlFlow () =
    let shader (prefix:byte[]) (code:uint32[]) =
        code[1] <- uint32 code.Length
        let bytes = Array.append prefix (code |> Array.collect BitConverter.GetBytes)
        write32 bytes 24 (uint32 bytes.Length)
        write32 bytes (prefix.Length-4) (uint32 code.Length*4u)
        if code[0] < 0x50u then write32 bytes (prefix.Length-8) 0x52444853u
        bytes
    let ps model (body:uint32[]) =
        shader pixel[..119] [|
            yield! [model;0u;0x03000065u;0x001020f2u;0u;0x02000068u;1u]
            yield! body
            yield 0x0100003eu |]
    let runPixel model body =
        let p = Shader.compile (decode (ps model body))
        let lane = Lane p
        run p (Bindings()) Unchecked.defaultof<Slice> [|lane|]
        lane
    let color x = [|0x05000036u;0x001020f2u;0u;0x4001u;bits x|]
    let branch (x:uint32) = [|0x0304001fu;0x4001u;x|]
    let otherwise,endif,loop,endloop = 0x01000012u,0x01000015u,0x01000030u,0x01000016u
    let setX = [|0x05000036u;0x00100012u;0u;0x4001u;bits 2f|]
    let copyX = [|0x05000036u;0x00102012u;0u;0x0010000au;0u|]
    for model in [0x40u;0x41u;0x50u;0x51u] do
        for cond,x in [0u,3f;0x80000000u,2f] do
            // The sign bit alone is nonzero. Only x changes across the join.
            let body = [|yield! color 1f
                         yield! branch cond
                         yield! setX
                         otherwise
                         0x05000036u;0x00100012u;0u;0x4001u;bits 3f
                         endif
                         yield! copyX|]
            equal (Vector4(x,1f,1f,1f)) (runPixel model body).Outputs[0]
        let count = [|
            0x05000036u;0x00100012u;0u;0x4001u;0u // x = 0
            loop
            0x0700001eu;0x00100012u;0u;0x0010000au;0u;0x4001u;1u // ++x
            0x0700004fu;0x00100022u;0u;0x0010000au;0u;0x4001u;3u // y = x < 3
            0x03040008u;0x0010001au;0u // continuec_nz y
            0x07000020u;0x00100022u;0u;0x0010000au;0u;0x4001u;3u // y = x == 3
            0x0304001fu;0x0010001au;0u;0x01000007u;endif // if y continue
            loop;0x01000002u;endloop // break belongs only to inner loop
            0x03000003u;0x0010001au;0u // breakc_z y
            endloop
            0x05000056u;0x001020f2u;0u;0x0010000au;0u |] // utof
        equal (Vector4(4f)) (runPixel model count).Outputs[0]
    for cond,x in [0u,1f;1u,2f] do
        let body = [|yield! color 1f
                     0x0300003fu;0x4001u;cond // retc_z
                     yield! color 2f|]
        equal (Vector4(x)) (runPixel 0x50u body).Outputs[0]
        let discard = [|0x0304000du;0x4001u;cond;yield! color 1f|]
        equal (cond <> 0u) (runPixel 0x50u discard).Helper
        let early = [|yield! branch cond
                      yield! color 2f
                      0x0100003eu;otherwise
                      yield! setX
                      endif
                      yield! color 1f
                      yield! copyX|]
        equal (if cond = 0u then Vector4(2f,1f,1f,1f) else Vector4(2f)) (runPixel 0x50u early).Outputs[0]
    let bad body = reject (ps 0x50u body)
    for op in [otherwise;endif;endloop;0x01000002u;0x01000007u] do bad [|op;yield! color 1f|]
    bad [|yield! branch 1u;otherwise;otherwise;endif;yield! color 1f|]
    bad [|loop;yield! branch 1u;endloop;endif;yield! color 1f|]
    bad [|loop;0x01000007u;endloop;yield! color 1f|]
    bad [|0x0304201fu;0x4001u;1u;endif;yield! color 1f|] // illegal control
    bad [|yield! setX;0x0304001fu;0x00100e46u;0u;endif;yield! color 1f|] // vector condition
    bad [|yield! branch 1u;yield! color 1f;endif|] // missing output on false edge
    bad [|yield! branch 1u;yield! setX;endif;yield! color 1f;yield! copyX|]
    bad [|loop;0x03040003u;0x4001u;1u;yield! setX;0x01000002u;endloop
          yield! color 1f;yield! copyX|] // first break skips x initialization
    bad [|0x0300003fu;0x4001u;0u;yield! color 1f|] // retc before output
    reject (shader compute[..83] [|0x50050u;0u;0x0400009bu;1u;1u;1u;0x0304000du;0x4001u;1u;0x0100003eu|])

let malformed () =
    for n = 0 to compute.Length-1 do reject (Array.take n compute)
    reject (replace vertex 36 44u) // duplicate chunk offset
    reject (replace vertex 60 0xffffffffu) // semantic name outside chunk
    reject (replace vertex 72 4u) // unknown signature type
    reject (replace vertex 80 0x301u) // declaration exceeds signature
    reject (replace compute 80 0xfffffffcu) // oversized shader
    reject (replace compute 88 48u) // shader length mismatch
    reject (replace compute 96 0x0200009du) // truncated UAV declaration
    reject (replace compute 104 8u) // UAV outside SM5.0 range
    reject (replace compute 128 0u) // empty workgroup
    reject (replace compute 252 0x00107012u) // attempt to write SRV
    reject (replace compute 276 0x0100003au) // missing return
    reject (replace clear 124 3u) // misaligned structured stride
    reject (replace clear 172 4u) // offset equal to stride
    reject (replace clear 184 1u) // cb0[1] past declared register count

testFixtures()
swizzle()
rawTransform()
controlFlow()
malformed()
printfn "DXBC: compute, vertex, pixel, texture, masks, control flow and malformed inputs passed"
