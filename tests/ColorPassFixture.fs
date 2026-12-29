module ColorPassFixture

open System
open Rbt.Gpu
open Rbt.Gpu.Device

let private bits = BitConverter.SingleToUInt32Bits
let private clear flags color z = [|1u;20u;flags;color;bits z|]
let private initial = clear 3u 0xff123456u 1.f
let private triangle cull depth write z red =
    // CCW in clip space; covers only the upper left portion of the target.
    [| yield! [|2u;120u;cull;depth;write;3u|]
       for x,y in [-1.f,1.f; -1.f,-0.5f; 0.5f,1.f] do
           yield! Array.map bits [|x;y;z;1.f;red;1.f-red;0.f;1.f|] |]

let private frame records =
    let words = Array.concat ([|0x31444752u;16u;16u;0u|] :: records)
    let bytes = Array.zeroCreate<byte> (words.Length * 4)
    words.[3] <- uint32 bytes.Length
    Buffer.BlockCopy(words,0,bytes,0,bytes.Length)
    bytes

let run (device: IGpuDevice) =
    let pixels = Array.zeroCreate<byte> (16*16*4)
    let check label expected records =
        let data = frame (initial::records)
        ColorPass.render device 16 16 (Array.append data [|0xffuy|]) data.Length pixels
        let pixel x y = BitConverter.ToUInt32(pixels,4*(x+y*16))
        if pixel 2 2 <> expected || pixel 2 13 <> 0xff123456u then
            failwithf "%s %s: expected %08x at top and ff123456 at bottom, got %08x, %08x" device.DeviceName label expected (pixel 2 2) (pixel 2 13)
    let nearRed = triangle 2u 2u 1u 0.25f 1.f
    let farGreen = triangle 1u 2u 1u 0.75f 0.f
    check "clear only" 0xff123456u []
    check "cull CW, depth write" 0xffff0000u [nearRed;farGreen]
    check "cull CCW" 0xff123456u [triangle 3u 0u 0u 0.25f 1.f]
    check "no depth write" 0xff00ff00u [triangle 1u 2u 0u 0.25f 1.f;farGreen]
    check "disabled depth" 0xff00ff00u [triangle 1u 0u 1u 0.25f 1.f;farGreen]
    check "depth-only clear" 0xff00ff00u [nearRed;clear 2u 0u 1.f;farGreen]
    check "color-only clear" 0xff123456u [nearRed;clear 1u 0xff123456u 0.f;farGreen]
    check "many pipeline combinations" 0xffff0000u
        [ for cull in 1u..3u do
              for cmp in 1u..8u do
                  for write in 0u..1u do yield triangle cull cmp write 0.5f 1.f
          yield! List.replicate 15 (triangle 1u 8u 0u 0.25f 1.f) ]
    printfn "PASS: %s RGD1" device.DeviceName

let malformed device =
    let pixels = Array.zeroCreate<byte> (16*16*4)
    let reject bytes length =
        try
            ColorPass.render device 16 16 bytes length pixels
            failwith "Malformed RGD1 accepted"
        with :? ArgumentException -> ()
    let draw = triangle 1u 1u 1u 0.5f 1.f
    let data = frame [initial;draw]
    for offset,value in [0,0u;4,1u;8,15u;12,16u;20,0u;24,1u;32,bits Single.NaN;36,3u;40,0xffffffffu;
                         44,4u;48,9u;52,2u;56,0x80000003u;56,2u;60,bits Single.PositiveInfinity] do
        let bad = Array.copy data
        Buffer.BlockCopy(BitConverter.GetBytes(value),0,bad,offset,4)
        reject bad bad.Length
    for records in [[];[draw];[initial;[|1u|]];[initial;[|2u;8u|]];List.replicate 65 initial] do
        let bad = frame records
        reject bad bad.Length
    reject data (data.Length-1)
    reject data (data.Length+1)
    reject (Array.zeroCreate 32769) 32769
