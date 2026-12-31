// dotnet fsi tests/DxbcAlu.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/DxbcFormat.fs" "../src/Frontends/DxbcAlu.fs" "../src/Frontends/DxbcReader.fs" "DxbcFixtures.fsx"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open Gpu.DxbcReader
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

let temp r mask = [0x00100002u ||| (uint32 mask <<< 4);uint32 r]
let src r = [0x00100e46u;uint32 r]
let out mask = [0x00102002u ||| (uint32 mask <<< 4);0u]
let drop = [0xd000u]
let scalar x = [0x4001u;x]
let vec x y z w = [0x4002u;x;y;z;w]
let op opcode operands =
    let words = List.concat operands
    (uint32 opcode ||| (uint32 (words.Length+1) <<< 24))::words
let shader model instructions =
    // Keep the FXC signature (one four-component SV_Target) and replace code.
    let body = [|yield! [model;0u;0x03000065u;0x001020f2u;0u;0x02000068u;2u]
                 yield! List.concat instructions
                 yield 0x0100003eu|]
    body[1] <- uint32 body.Length
    let bytes = Array.append DxbcFixtures.pixel[..119] (body |> Array.collect BitConverter.GetBytes)
    write32 bytes 24 (uint32 bytes.Length)
    if model < 0x50u then write32 bytes 112 0x52444853u
    write32 bytes 116 (uint32 body.Length*4u)
    decodeBytes bytes
let runWords model code =
    let kernel = match shader model code with Ok k -> k | Error msg -> failwith msg
    let p = Shader.compile kernel
    let lane = Lane p
    run p (Bindings()) Unchecked.defaultof<Slice> [|lane|]
    [for i in 0..3 -> bits lane.Outputs[0].[i]]
let expect model code expected =
    let actual = runWords model code
    if expected <> actual then failwithf "expected %A, got %A for %A" expected actual code
let reject model instruction =
    match shader model [instruction] with
    | Error _ -> ()
    | Ok _ -> failwithf "unexpected success: %A" instruction
let single opcode args expected = expect 0x50u [op opcode (out 15::args)] expected
let maxU = 0xffffffffu
let minI = 0x80000000u
let nanBits = 0x7fc00001u

// Independent masks and in-place swizzles across both swapc results. The
// second destination's .y must see r0.x=10, not the already-swapped 50.
expect 0x51u [op 54 [temp 0 15;vec 10u 20u 30u 40u]
              op 54 [temp 1 15;vec 50u 60u 70u 80u]
              op 142 [temp 0 5;temp 1 10;vec minI 1u 0u 0u;[0x00100e16u;0u];src 1]
              op 54 [out 5;src 0];op 54 [out 10;src 1]] [50u;10u;30u;80u]
let pair model opcode x y result =
    // Pack first.xy and second.xy into one output, aliasing the first input.
    expect model [op 54 [temp 0 3;x];op opcode [temp 0 3;temp 1 3;src 0;y]
                  op 54 [out 3;src 0];op 54 [out 12;[0x00100406u;1u]]] result
pair 0x40u 78 (vec 29u maxU 0u 0u) (vec 5u 0u 0u 0u) [5u;maxU;4u;maxU]
expect 0x41u [op 78 [drop;out 15;vec 7u 8u 9u 10u;scalar 4u]] [3u;0u;1u;2u]
pair 0x40u 81 (vec maxU 0x12345678u 0u 0u) (vec maxU 0x10000u 0u 0u) [0xfffffffeu;0x1234u;1u;0x56780000u]
pair 0x40u 38 (vec minI maxU 0u 0u) (vec maxU 2u 0u 0u) [0u;maxU;minI;0xfffffffeu]
expect 0x40u [op 38 [drop;out 15;[0x80004001u;0x41u;3u];scalar 5u]] [for _ in 1..4 -> 0xfffffff1u]
pair 0x50u 132 (vec maxU 42u 0u 0u) (scalar 1u) [0u;43u;1u;0u]
pair 0x50u 133 (vec 0u 42u 0u 0u) (scalar 1u) [maxU;41u;1u;0u]
expect 0x40u [op 77 [out 5;temp 0 10;vec (bits 0f) (bits 0f) (bits 1f) (bits -1f)]
              op 54 [out 10;src 0]] [bits 0f;bits 1f;bits (sin 1f);bits (cos -1f)]

let values = vec 0u maxU minI 0x00108000u
single 134 [values] [0u;32u;1u;2u]
single 135 [values] [maxU;0u;0u;11u]
single 136 [values] [maxU;0u;31u;15u]
single 137 [vec 0u maxU minI 0xfffffffeu] [maxU;maxU;1u;31u]
single 141 [values] [0u;maxU;1u;0x10800u]
let widths,offsets = vec 32u 4u 12u 35u,vec 5u 4u 28u 33u
let packed = vec maxU 0xafu 0xb0000000u 0x16u
single 138 [widths;offsets;packed] [0u;10u;11u;3u]
single 139 [widths;offsets;packed] [0u;0xfffffffau;0xfffffffbu;3u]
single 140 [widths;offsets;scalar 2u;scalar maxU] [maxU;0xffffff2fu;0x2fffffffu;0xfffffff5u]
single 42 [scalar minI;vec 32u 33u 63u maxU] [minI;0xc0000000u;maxU;maxU]
single 85 [scalar minI;vec 32u 33u 63u maxU] [minI;0x40000000u;1u;1u]
single 34 [values;scalar 0u] [0u;maxU;maxU;0u]
single 79 [values;scalar 1u] [maxU;0u;0u;0u]
let exceptional = vec nanBits (bits infinityf) (bits -infinityf) (bits -3.75f)
single 27 [exceptional] [0u;0x7fffffffu;minI;0xfffffffdu]
single 28 [exceptional] [0u;maxU;0u;0u]
single 57 [exceptional;exceptional] [maxU;0u;0u;0u]
single 51 [exceptional;vec (bits 2f) nanBits (bits 3f) (bits 1f)] [bits 2f;bits infinityf;bits -infinityf;bits -3.75f]
single (54 ||| 0x2000) [exceptional] [0u;bits 1f;0u;0u]
single 130 [vec (bits 1.0009f) (bits -70000f) (bits -0f) 0x33800000u] [0x3c00u;0xfbffu;0x8000u;1u]
single 130 [vec nanBits (bits infinityf) (bits -infinityf) 0x337fffffu] [0x7e00u;0x7c00u;0xfc00u;0u]
single 131 [vec 0xffff3c00u 0x8000u 1u 0xfc00u] [bits 1f;minI;0x33800000u;bits -infinityf]
reject 0x40u (op 134 [out 15;values])
reject 0x50u (op 142 [out 15;out 15;values;values;values])
reject 0x50u (op (142 ||| 0x2000) [out 15;temp 0 15;values;values;values])
reject 0x50u (op 78 [out 15;out 1;values;values])
reject 0x50u (op 132 [drop;out 15;values;values])
reject 0x50u (op (134 ||| 0x2000) [out 15;values])
printfn "DXBC ALU: masked multi-results, bit fields, scans, comparisons and conversions passed"
