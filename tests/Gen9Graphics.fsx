// dotnet fsi tests/Gen9Graphics.fsx
#load "../src/Intel/IntelCompat.fs" "../src/Intel/Gen12Types.fs"
#load "../src/Intel/Gen12Tables.fs"
#load "../src/Intel/Gen12Decode.fs"
#load "../src/Intel/Gen12Math.fs"
#load "../src/Intel/Gen12Emu.fs"
#load "../src/Intel/LegacyEu.fs"

open System
open Gpu.Intel
open Gpu.Intel.Gen12Emu

// Gen9 Iris varying-color PS: four compact PLNs then a split RT write.
// Two SIMD8 XY pairs and two packed coefficient vec4s per setup GRF.
let shader = [|
    0x2002565au; 0x02067de0u  // pln(16) g125 g6.0 g2
    0x2022565au; 0x020677e0u  // pln(16) g119 g6.4 g2
    0x2002565au; 0x020779e0u  // pln(16) g121 g7.0 g2
    0x2022565au; 0x02077be0u  // pln(16) g123 g7.4 g2
    0x05800034u; 0x00077010u; 0x00000fa6u; 0x84031000u // sendsc(16) g125:2 g119:6 EOT
|]
let mem =
    { new IEuMemory with
        member _.Read(va, b, off, n) =
            if va + uint64 n > uint64 (shader.Length * 4) then false
            else Buffer.BlockCopy(shader, int va, b, off, n); true
        member _.Write(_, _, _, _) = false }
let thread = { Grf = Array.zeroCreate 4096; ChannelMask = 0xdafbu }
let put index (value: float32) =
    BitConverter.TryWriteBytes(thread.Grf.AsSpan(index * 4, 4), value) |> ignore
for lane = 0 to 15 do
    let xy = 16 + (lane / 8) * 16 + lane % 8
    put xy (float32 lane)
    put (xy + 8) (float32 (15 - lane))
for c = 0 to 3 do
    let coeff = 48 + c * 4
    put coeff (float32 (c + 1))
    put (coeff + 1) -2.f
    put (coeff + 3) (float32 (c * 100))
let mutable output : EuSharedSend option = None
let state = EuState(SimdWidth = 16)
state.SharedFunctions <-
    { new IEuSharedFunctions with
        member _.Send req = output <- Some req; null }
match LegacyEu.runThreadGroup mem state [| thread |] 8L, output with
| Completed 5L, Some req when req.Sfid = Gen12Types.Sfid.RenderCache && req.Eot && req.ExecMask = thread.ChannelMask ->
    for c = 0 to 3 do
        for lane = 0 to 15 do
            if req.ExecMask &&& (1u <<< lane) <> 0u then
                let expected = float32 (c * 100 + (c + 1) * lane - 2 * (15 - lane))
                let actual = BitConverter.ToSingle(req.Payload, 4 * (16 * c + lane))
                if actual <> expected then failwithf "component %d lane %d: %f, expected %f" c lane actual expected
| result, _ -> failwithf "No matching render write: %A" result
