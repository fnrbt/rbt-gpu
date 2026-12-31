// dotnet fsi tests/Dxbc51.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/DxbcFormat.fs" "../src/Frontends/DxbcAlu.fs" "../src/Frontends/DxbcReader.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open Gpu.DxbcReader
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

// SM5.1 SHEX. Every register file has its own ID 0, none bound at slot 0.
// Store (sample_l t4/s6, ld_raw t8, b3[1].w) into the second element of u2.
let code = [|
    0x50051u;0u;0x0100086au
    0x07000059u;0x00308e46u;0u;2u;3u;2u;0u
    0x0600005au;0x00306e46u;0u;5u;6u;0u
    0x07001858u;0x00307e46u;0u;3u;4u;0x5555u;0u
    0x060000a1u;0x00307e46u;1u;8u;8u;0u
    0x0700009eu;0x0031ee46u;0u;1u;2u;16u;0u
    0x02000068u;1u
    0x0400009bu;1u;1u;1u
    0x10000048u;0x00100012u;0u;0x4002u;0u;0u;0u;0u;0x00207e46u;0u;4u;0x00206000u;0u;6u;0x4001u;0u
    0x080000a5u;0x00100022u;0u;0x4001u;0u;0x00207006u;1u;8u
    0x07000036u;0x00100042u;0u;0x0030803au;0u;3u;1u
    0x0a0000a8u;0x0021e072u;0u;2u;0x4001u;1u;0x4001u;0u;0x00100e46u;0u
    0x0100003eu |]
code[1] <- uint32 code.Length
let bytes = Array.zeroCreate (44 + 4*code.Length)
let header = [|0x43425844u;0u;0u;0u;0u;1u;uint32 bytes.Length;1u;36u;0x58454853u;4u*uint32 code.Length|]
Array.iteri (fun i x -> write32 bytes (4*i) x) header
Array.iteri (fun i x -> write32 bytes (44+4*i) x) code

let execute () =
    let kernel = match decodeBytes bytes with Ok k -> k | Error msg -> failwith msg
    let bindings = Bindings()
    let storage slot data = bindings[struct(0,slot)] <- Storage { Bytes=data; Start=0; Size=data.Length }
    let constants = Array.zeroCreate 32
    write32 constants 28 0x41200000u
    storage (constantBinding 3) constants
    storage (resourceBinding 8) (BitConverter.GetBytes 0x11223344u)
    bindings[struct(0,resourceBinding 4)] <- Texture({ Width=1; Height=1; Format=RGBA8Unorm; Data=[|255uy;0uy;0uy;255uy|] },Option.None)
    bindings[struct(0,samplerBinding 6)] <- Filter {
        AddressModeU=ClampToEdge;AddressModeV=ClampToEdge;AddressModeW=ClampToEdge
        MinFilter=Nearest;MagFilter=Nearest;MipmapFilter=Nearest;MaxAnisotropy=1f;Compare=Option.None }
    let output = Array.zeroCreate 32
    storage (uavBinding 2) output
    dispatch (Shader.compile kernel) bindings 1 1 1
    let actual = Array.init 8 (fun i -> read32 output (4*i))
    if actual <> [|0u;0u;0u;0u;0x3f800000u;0x11223344u;0x41200000u;0u|] then failwithf "wrong descriptor or offset: %A" actual

let reject changes =
    let bad = Array.copy bytes
    for index,value in changes do write32 bad (44+4*index) value
    match decodeBytes bad with
    | Error _ -> ()
    | Ok _ -> failwithf "accepted invalid SM5.1 words: %A" changes

execute()
for space in [9;15;22;28;35] do reject [space,1u]
reject [7,1u]                         // reversed CB bounds
reject [14,0xffffffffu]               // unbounded sampler range
reject [20,128u]                      // SRV range exceeds binding window
reject [33,8u]                        // UAV range would collide with SRVs
reject [25,0u;64,0u]                  // two disjoint SRVs with the same ID
reject [26,4u]                        // overlapping SRVs despite distinct IDs
reject [51,1u]                        // t4 exists, but belongs to T0 not T1
reject [55,1u]                        // sampler index is absolute, not range-relative
reject [70,1u]                        // undeclared CB ID
reject [72,2u]                        // CB row equals vector count
reject [76,3u]                        // UAV past upper bound
reject [50,0x04207e46u]               // relative resource slot
reject [69,0x2030803au]               // relative CB row
reject [11,0x00106000u]               // SM5.0-style declaration
reject [0,0x50050u]                   // SM5.1 operands in SM5.0 code
printfn "DXBC SM5.1: range IDs, direct indexing, binding spaces and malformed operands passed"
