// dotnet fsi tests/DxbcFxGraphics.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/DxbcFormat.fs" "../src/Frontends/DxbcAlu.fs" "../src/Frontends/DxbcReader.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"
#load "DxbcFixtures.fsx"

open System
open System.Numerics
open Gpu.DxbcReader
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

let ok = function Ok x -> x | Error e -> failwith e
let equal label expected actual = if actual <> expected then failwithf "%s: expected %A; got %A" label expected actual

// Execute what survives serialization, and require a single encoding of it.
let decode label bytes =
    let kernel = decodeBytes bytes |> ok
    let encoded = Gpu.IrBinary.encode kernel
    let decoded = Gpu.IrBinary.decode encoded |> ok
    equal (label + " IR roundtrip") kernel decoded
    equal (label + " canonical encoding") encoded (Gpu.IrBinary.encode decoded)
    equal (label + " stage") Gpu.Ir.Fragment decoded.Stage
    equal (label + " varyings") [] decoded.Inputs // both shaders read only system values
    decoded

let private execute kernel bindings (setups:(Lane -> unit)[]) =
    let shader = Shader.compile kernel
    equal "quad execution" false shader.Quad // neither shader needs derivatives
    let lanes = Array.init setups.Length (fun _ -> Lane shader)
    Array.iter2 (fun setup lane -> setup lane) setups lanes
    run shader bindings Unchecked.defaultof<Slice> lanes
    lanes |> Array.map (fun lane -> lane.Outputs[0])

// is_front_face ? float4(1,0,0,0) : float4(0,1,0,0)
let frontBack () =
    let kernel = decode "ps_front_back" DxbcFixtures.frontBack
    let facing = [|true;false;false;true|]
    let expected = facing |> Array.map (fun front -> if front then Vector4(1f,0f,0f,0f) else Vector4(0f,1f,0f,0f))
    let actual = execute kernel (Bindings()) (facing |> Array.map (fun front (lane:Lane) -> lane.Front <- front))
    equal "ps_front_back" expected actual

// t[int2(position.x, position.y)], at mip zero
let loadDepth () =
    let kernel = decode "ps_load_depth" DxbcFixtures.loadDepth
    equal "ps_load_depth textures" [resourceBinding 0] [for t in kernel.Textures -> t.Binding]
    // Every texel differs, so swapped axes or a wrong row pitch cannot pass.
    let texels = [|0.0625f;0.125f;0.25f; 0.375f;0.625f;0.875f|]
    let bindings = Bindings()
    let data = texels |> Array.collect BitConverter.GetBytes
    bindings[struct(0,resourceBinding 0)] <- Texture({ Width=3; Height=2; Format=Depth32Float; Data=data },Option.None)
    // Pixel centers, then off-center positions: ftoi truncates toward zero, so
    // it must neither round 2.75 up to 3 nor take the floor of -0.25.
    let cases = [|
        for y in 0..1 do
            for x in 0..2 do
                yield float32 x+0.5f,float32 y+0.5f,texels[3*y+x]
        yield 2.75f,1.75f,0.875f
        yield 1f,0f,0.125f
        yield -0.25f,1.25f,0.375f |]
    // Z and W are neither coordinates nor a mip level.
    let positions = cases |> Array.map (fun (x,y,_) (lane:Lane) -> lane.Position <- Vector4(x,y,0.75f,2f))
    let actual = execute kernel bindings positions |> Array.map (fun color -> color.X)
    equal "ps_load_depth" [|for _,_,depth in cases -> depth|] actual

let malformed () =
    let reject label bytes =
        match decodeBytes bytes with
        | Error _ -> ()
        | Ok k -> failwithf "accepted %s: %s" label (Gpu.Ir.Print.kernel k)
    let cases name (blob:byte[]) changes =
        // An unsupported shader would make every rejection below vacuous.
        decodeBytes blob |> ok |> ignore
        for n in 0..blob.Length-1 do reject (sprintf "%s truncated to %d bytes" name n) (Array.take n blob)
        for label,offset,original,value in changes do
            equal (sprintf "%s word at %d" name offset) original (read32 blob offset)
            let bytes = Array.copy blob
            write32 bytes offset value
            reject (name + " with " + label) bytes
    cases "ps_front_back" DxbcFixtures.frontBack [
        "SV_Position value in the signature only",68,9u,1u
        "floating-point SV_IsFrontFace",72,1u,3u
        "undeclared signature mask",176,0x00101012u,0x00101022u
        "undeclared signature register",180,0u,1u
        "SV_InstanceID value in the declaration only",184,9u,8u
        "movc condition from v0.y",212,0x00101006u,0x00101556u
        "movc condition from v1",216,0u,1u
        "missing return",260,0x0100003eu,0x0100003au ]
    cases "ps_load_depth" DxbcFixtures.loadDepth [
        "Texture3D declaration",168,0x04001858u,0x04002858u
        "uint texture",180,0x5555u,0x4444u
        "undeclared position.y",188,0x00101032u,0x00101012u
        "position without its system value",196,1u,0u
        "uninitialized texel Y",224,0x00100032u,0x00100012u
        "uninitialized mip level",244,0x001000c2u,0x00100042u
        "mismatched ld dimension",276,0x800000c2u,0x80000102u
        "mismatched ld return type",280,0x00155543u,0x00199983u
        "ld address past dcl_temps",296,0u,1u
        "ld from a sampler",300,0x00107e46u,0x00106e46u
        "ld from undeclared t1",304,0u,1u
        "missing return",328,0x0100003eu,0x0100003au ]

frontBack()
loadDepth()
malformed()
printfn "DXBC graphics: front/back facing, integer texture loads, IR roundtrips and malformed inputs passed"
