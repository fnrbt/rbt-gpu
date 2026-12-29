// dotnet fsi tests/SpirVReaderExt.fsx
#load "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/SpirVReader.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open System.Numerics
open Gpu
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

// Assembled by hand rather than with Gpu.SpirV, so a numbering mistake shared
// by the writer and reader cannot cancel out.
let op opcode operands = (uint32 (List.length operands + 1) <<< 16 ||| opcode)::operands
let text (s:string) =
    let bytes = Array.zeroCreate<byte> ((s.Length/4+1)*4)
    Text.Encoding.ASCII.GetBytes(s,0,s.Length,bytes,0) |> ignore
    [for i in 0..4..bytes.Length-4 -> BitConverter.ToUInt32(bytes,i)]

// layout(location=0) in vec4 x; layout(location=0) out vec4 y; y = ext(x);
let fragment extOp =
    [|yield! [0x07230203u;0x00010000u;0u;14u;0u]
      yield! op 17u [1u]                              // OpCapability Shader
      yield! op 11u (1u::text "GLSL.std.450")         // OpExtInstImport
      yield! op 14u [0u;1u]                           // OpMemoryModel Logical GLSL450
      yield! op 15u ([4u;2u] @ text "main" @ [3u;4u]) // OpEntryPoint Fragment
      yield! op 16u [2u;7u]                           // OpExecutionMode OriginUpperLeft
      yield! op 71u [3u;30u;0u]                       // OpDecorate Location 0
      yield! op 71u [4u;30u;0u]
      yield! op 19u [5u]                              // OpTypeVoid
      yield! op 33u [6u;5u]                           // OpTypeFunction
      yield! op 22u [7u;32u]                          // OpTypeFloat 32
      yield! op 23u [8u;7u;4u]                        // OpTypeVector 4
      yield! op 32u [9u;1u;8u]                        // OpTypePointer Input
      yield! op 32u [10u;3u;8u]                       // OpTypePointer Output
      yield! op 59u [9u;3u;1u]                        // OpVariable Input
      yield! op 59u [10u;4u;3u]                       // OpVariable Output
      yield! op 54u [5u;2u;0u;6u]                     // OpFunction
      yield! op 248u [11u]                            // OpLabel
      yield! op 61u [8u;12u;3u]                       // OpLoad
      yield! op 12u [8u;13u;1u;extOp;12u]             // OpExtInst
      yield! op 62u [4u;13u]                          // OpStore
      yield! op 253u []                               // OpReturn
      yield! op 56u []|]                              // OpFunctionEnd

let expect name extOp (expected:float32 list) =
    let kernel = match SpirVReader.decode (fragment extOp) with Ok k -> k | Error msg -> failwith msg
    let p = Shader.compile kernel
    let lane = Lane p
    lane.Inputs[0] <- Vector4(1f,2f,8f,0.25f)
    run p (Bindings()) Unchecked.defaultof<Slice> [|lane|]
    let actual = [for i in 0..3 -> lane.Outputs[0].[i]]
    // Negated <= so that NaN fails.
    if List.exists2 (fun (e:float32) a -> not (abs (a-e) <= 1e-6f * max 1f (abs e))) expected actual then
        failwithf "%s (GLSL.std.450 %d): expected %A, got %A" name extOp expected actual

// Opcode numbers from the GLSL.std.450 extended instruction set specification.
expect "Log" 28u [0f;0.6931472f;2.0794415f;-1.3862944f]
expect "Exp2" 29u [2f;4f;256f;1.1892071f]
printfn "SPIR-V reader: GLSL.std.450 Log and Exp2 numerical semantics passed"
