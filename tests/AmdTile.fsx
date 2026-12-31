// dotnet fsi tests/AmdTile.fsx [path to write opt/fsc/vega-tile]
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "../src/Backends/AmdGcn3.fs"
#load "../src/Backends/AmdEmu.fs"
#load "../src/Backends/Rdna.fs"
#load "../src/Backends/AmdTile.fs"

open System
open Gpu
open Gpu.Ir

let u = Scalar U32
let triangle address =
    { Stage = Compute(16,16,1); Name = "triangle"; Inputs = []; Outputs = []; SharedBytes = 0
      Buffers = [{ Binding=0; ElementTy=u; Name="tile" }]; Textures=[]; Uniforms=[]; NextId=13
      Body = { Instrs = [
        Instr.LoadBuiltin(0,u,Builtin.WorkitemIdX); Instr.LoadBuiltin(1,u,Builtin.WorkitemIdY)
        Instr.Const(2,u,CU32 16u); Instr.Bin(3,u,BinOp.Mul,1,2); Instr.Bin(4,u,BinOp.Add,3,0)
        Instr.Const(5,u,CU32 4u); Instr.Bin(6,u,BinOp.Mul,4,5)
        Instr.Bin(7,u,BinOp.Add,0,1); Instr.Bin(8,Scalar Bool,BinOp.Lt,7,2)
        Instr.Const(9,u,CU32 0x00010101u); Instr.Bin(10,u,BinOp.Mul,4,9)
        Instr.Const(11,u,CU32 0x00334966u); Instr.Select(12,u,8,10,11); Instr.StoreBuffer(0,address,12)] } }

let packet = AmdTile.compile (triangle 6) |> Result.defaultWith failwith
let mutable hash = 0x811c9dc5u
for i = 0 to 255 do
    let rgb = if i%16 + i/16 < 16 then uint32 i * 0x10101u else 0x334966u
    hash <- (hash ^^^ rgb) * 16777619u
if BitConverter.ToUInt32(packet,8) <> hash then failwith "wrong coverage or interpolated color"
if AmdTile.compile (triangle 3) |> Result.isOk then failwith "aliased output addresses accepted"
if fsi.CommandLineArgs.Length = 2 then IO.File.WriteAllBytes(fsi.CommandLineArgs[1],packet)
printfn "Raven wave64: 256 pixels verified, FNV32=%08x" hash
