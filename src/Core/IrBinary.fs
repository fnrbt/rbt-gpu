module Gpu.IrBinary

// Deterministic, bounds-checked binary codec for Gpu.Ir.Kernel.
// Format:
//   [4] "RGIR" magic
//   [2] uint16 version = 1
//   [2] uint16 flags = 0
//   ... serialized kernel fields (little-endian)
//
// Designed for zero-reflection NativeAOT safety and crossing Shm/1 or CapRPC
// boundaries without trusting input lengths or nesting depth.

open System
open System.Text
open Gpu.Ir
#if RBT
open Gpu.RbtCompat
#else
let private utf8Bytes (s: string) : byte[] = Encoding.UTF8.GetBytes s
let private utf8String (b: byte[]) : string = Encoding.UTF8.GetString b
let private readU16LE (b: byte[]) (off: int) : uint16 = BitConverter.ToUInt16(b, off)
let private readI32LE (b: byte[]) (off: int) : int32 = BitConverter.ToInt32(b, off)
let private readU32LE (b: byte[]) (off: int) : uint32 = BitConverter.ToUInt32(b, off)
let private readF32LE (b: byte[]) (off: int) : float32 = BitConverter.ToSingle(b, off)

type private ByteWriter() =
    let ms = new System.IO.MemoryStream()
    let bw = new System.IO.BinaryWriter(ms)
    member _.Position : int = int ms.Position
    member _.Write(v: byte) = bw.Write(v)
    member _.Write(v: uint16) = bw.Write(v)
    member _.Write(v: int32) = bw.Write(v)
    member _.Write(v: uint32) = bw.Write(v)
    member _.Write(v: float32) = bw.Write(v)
    member _.Write(v: byte[]) = bw.Write(v)
    member _.ToArray() : byte[] = bw.Flush(); ms.ToArray()
#endif

let private Magic = [| byte 'R'; byte 'G'; byte 'I'; byte 'R' |]
let private FormatVersion = 1us
let private MaxStringBytes = 4096
let private MaxListCount = 1_000_000
let private MaxDepth = 128

// --- encoding ---------------------------------------------------------------

let private writeStr (w: ByteWriter) (s: string) =
    let bs = utf8Bytes (if isNull s then "" else s)
    if bs.Length > MaxStringBytes then
        failwithf "IrBinary: string exceeds max length %d (%d)" MaxStringBytes bs.Length
    w.Write(int32 bs.Length)
    w.Write(bs)

let private writeScalarTy (w: ByteWriter) = function
    | F32 -> w.Write 0uy
    | I32 -> w.Write 1uy
    | U32 -> w.Write 2uy
    | Bool -> w.Write 3uy

let rec private writeTy (w: ByteWriter) = function
    | Scalar s -> w.Write 0uy; writeScalarTy w s
    | Vec (s, n) -> w.Write 1uy; writeScalarTy w s; w.Write(byte n)
    | Ptr t -> w.Write 2uy; writeTy w t

let private writeBinOp (w: ByteWriter) (op: BinOp) =
    let tag =
        match op with
        | BinOp.Add -> 0uy | BinOp.Sub -> 1uy | BinOp.Mul -> 2uy | BinOp.Div -> 3uy | BinOp.Rem -> 4uy
        | BinOp.And -> 5uy | BinOp.Or -> 6uy | BinOp.Xor -> 7uy
        | BinOp.Shl -> 8uy | BinOp.LShr -> 9uy | BinOp.AShr -> 10uy
        | BinOp.Eq -> 11uy | BinOp.Ne -> 12uy | BinOp.Lt -> 13uy | BinOp.Le -> 14uy | BinOp.Gt -> 15uy | BinOp.Ge -> 16uy
        | BinOp.Min -> 17uy | BinOp.Max -> 18uy | BinOp.Dot -> 19uy
        | BinOp.Pow -> 20uy | BinOp.Atan2 -> 21uy | BinOp.Step -> 22uy
        | BinOp.Cross -> 23uy | BinOp.Reflect -> 24uy | BinOp.Distance -> 25uy
    w.Write tag

let private writeUnOp (w: ByteWriter) (op: UnOp) =
    let tag =
        match op with
        | UnOp.Neg -> 0uy | UnOp.Not -> 1uy | UnOp.Abs -> 2uy
        | UnOp.Sqrt -> 3uy | UnOp.Rsqrt -> 4uy | UnOp.Rcp -> 5uy
        | UnOp.Floor -> 6uy | UnOp.Ceil -> 7uy | UnOp.Trunc -> 8uy
        | UnOp.Sin -> 9uy | UnOp.Cos -> 10uy | UnOp.Exp2 -> 11uy | UnOp.Log2 -> 12uy
        | UnOp.Tan -> 13uy | UnOp.Asin -> 14uy | UnOp.Acos -> 15uy | UnOp.Atan -> 16uy
        | UnOp.Fract -> 17uy | UnOp.Sign -> 18uy | UnOp.Round -> 19uy
        | UnOp.BitNot -> 20uy
        | UnOp.FToI -> 21uy | UnOp.FToU -> 22uy | UnOp.IToF -> 23uy | UnOp.UToF -> 24uy
        | UnOp.BitcastFToI -> 25uy | UnOp.BitcastIToF -> 26uy | UnOp.BitcastFToU -> 27uy | UnOp.BitcastUToF -> 28uy
        | UnOp.Length -> 29uy | UnOp.Normalize -> 30uy
        | UnOp.UnpackHalf2x16 -> 31uy | UnOp.PackHalf2x16 -> 32uy
        | UnOp.UnpackBfloat2x16 -> 33uy | UnOp.UnpackInt8x4 -> 34uy
    w.Write tag

let private writeBuiltin (w: ByteWriter) (b: Builtin) =
    let tag =
        match b with
        | Builtin.WorkitemIdX -> 0uy | Builtin.WorkitemIdY -> 1uy | Builtin.WorkitemIdZ -> 2uy
        | Builtin.WorkgroupIdX -> 3uy | Builtin.WorkgroupIdY -> 4uy | Builtin.WorkgroupIdZ -> 5uy
        | Builtin.GlobalInvocationIdX -> 6uy | Builtin.GlobalInvocationIdY -> 7uy | Builtin.GlobalInvocationIdZ -> 8uy
        | Builtin.NumWorkgroupsX -> 9uy | Builtin.NumWorkgroupsY -> 10uy | Builtin.NumWorkgroupsZ -> 11uy
        | Builtin.VertexIndex -> 12uy | Builtin.InstanceIndex -> 13uy
        | Builtin.FragCoord -> 14uy | Builtin.FrontFacing -> 15uy
        | Builtin.Position -> 16uy | Builtin.FragDepth -> 17uy
        | Builtin.SubgroupId -> 18uy | Builtin.SubgroupLocalInvocationId -> 19uy | Builtin.SubgroupSize -> 20uy
    w.Write tag

let private writeAtomicOp (w: ByteWriter) (op: AtomicOp) =
    let tag =
        match op with
        | AAdd -> 0uy | AMin -> 1uy | AMax -> 2uy | AAnd -> 3uy | AOr -> 4uy | AXor -> 5uy | AXchg -> 6uy
    w.Write tag

let private writeShuffleMode (w: ByteWriter) (m: ShuffleMode) =
    let tag =
        match m with
        | ShuffleMode.Idx -> 0uy | ShuffleMode.Xor -> 1uy | ShuffleMode.Down -> 2uy | ShuffleMode.Up -> 3uy
    w.Write tag

let private writeMmaPrecision (w: ByteWriter) (p: MmaPrecision) =
    let tag =
        match p with
        | MmaPrecision.F16F32 -> 0uy | MmaPrecision.Bf16F32 -> 1uy | MmaPrecision.Int8I32 -> 2uy | MmaPrecision.F32 -> 3uy
    w.Write tag

/// Where `encodeWithOffsets` wrote one float32 of an Instr.Const.
[<Struct>]
type Float32Offset =
    { /// SSA value the constant defines.
      Value: ValueId
      /// Component within a CVec, 0 for a scalar.
      Lane: int
      /// Absolute offset in the encoded bytes of the little-endian float32.
      Offset: int }

// `floats` collects constant offsets; it is null when nobody asked for them.
let rec private writeConst (w: ByteWriter) (floats: ResizeArray<Float32Offset>) id lane (c: Const) =
    match c with
    | CF32 f ->
        w.Write 0uy
        if not (isNull floats) then
            floats.Add { Value = id; Lane = lane; Offset = w.Position }
        w.Write f
    | CI32 i -> w.Write 1uy; w.Write i
    | CU32 u -> w.Write 2uy; w.Write u
    | CBool b -> w.Write 3uy; w.Write (if b then 1uy else 0uy)
    | CVec cs ->
        w.Write 4uy
        w.Write(int32 cs.Length)
        let mutable i = 0
        for item in cs do
            writeConst w floats id i item
            i <- i + 1

let rec private writeBlock (w: ByteWriter) (floats: ResizeArray<Float32Offset>) (b: Block) =
    w.Write(int32 b.Instrs.Length)
    for ins in b.Instrs do writeInstr w floats ins

and private writeInstr (w: ByteWriter) (floats: ResizeArray<Float32Offset>) (ins: Instr) =
    match ins with
    | Instr.Const(v, t, c) ->
        w.Write 0uy; w.Write v; writeTy w t; writeConst w floats v 0 c
    | Instr.Bin(v, t, op, x, y) ->
        w.Write 1uy; w.Write v; writeTy w t; writeBinOp w op; w.Write x; w.Write y
    | Instr.Un(v, t, op, x) ->
        w.Write 2uy; w.Write v; writeTy w t; writeUnOp w op; w.Write x
    | Instr.Extract(v, t, x, idx) ->
        w.Write 3uy; w.Write v; writeTy w t; w.Write x; w.Write idx
    | Instr.Insert(v, t, x, idx, y) ->
        w.Write 4uy; w.Write v; writeTy w t; w.Write x; w.Write idx; w.Write y
    | Instr.Compose(v, t, xs) ->
        w.Write 5uy; w.Write v; writeTy w t; w.Write(int32 xs.Length)
        for x in xs do w.Write x
    | Instr.Select(v, t, c, a, b) ->
        w.Write 6uy; w.Write v; writeTy w t; w.Write c; w.Write a; w.Write b
    | Instr.AllocLocal(v, t) ->
        w.Write 7uy; w.Write v; writeTy w t
    | Instr.LoadLocal(v, t, slot) ->
        w.Write 8uy; w.Write v; writeTy w t; w.Write slot
    | Instr.StoreLocal(slot, x) ->
        w.Write 9uy; w.Write slot; w.Write x
    | Instr.LoadInput(v, t, idx) ->
        w.Write 10uy; w.Write v; writeTy w t; w.Write idx
    | Instr.LoadBuiltin(v, t, b) ->
        w.Write 11uy; w.Write v; writeTy w t; writeBuiltin w b
    | Instr.StoreOutput(idx, x) ->
        w.Write 12uy; w.Write idx; w.Write x
    | Instr.StoreBuiltin(b, x) ->
        w.Write 13uy; writeBuiltin w b; w.Write x
    | Instr.LoadUniform(v, t, s, b) ->
        w.Write 14uy; w.Write v; writeTy w t; w.Write s; w.Write b
    | Instr.LoadUniformOffset(v, t, s, b, off) ->
        w.Write 15uy; w.Write v; writeTy w t; w.Write s; w.Write b; w.Write off
    | Instr.LoadBuffer(v, t, b, off) ->
        w.Write 16uy; w.Write v; writeTy w t; w.Write b; w.Write off
    | Instr.StoreBuffer(b, off, x) ->
        w.Write 17uy; w.Write b; w.Write off; w.Write x
    | Instr.SampleTexture(v, t, b, uv) ->
        w.Write 18uy; w.Write v; writeTy w t; w.Write b; w.Write uv
    | Instr.SampleTextureLod(v, t, b, uv, lod) ->
        w.Write 19uy; w.Write v; writeTy w t; w.Write b; w.Write uv; w.Write lod
    | Instr.TexelFetch(v, t, b, c, lod) ->
        w.Write 20uy; w.Write v; writeTy w t; w.Write b; w.Write c; w.Write lod
    | Instr.TextureSize(v, t, b, lod) ->
        w.Write 21uy; w.Write v; writeTy w t; w.Write b; w.Write lod
    | Instr.Dfdx(v, t, x) ->
        w.Write 22uy; w.Write v; writeTy w t; w.Write x
    | Instr.Dfdy(v, t, x) ->
        w.Write 23uy; w.Write v; writeTy w t; w.Write x
    | Instr.Discard ->
        w.Write 24uy
    | Instr.LoadShared(v, t, off) ->
        w.Write 25uy; w.Write v; writeTy w t; w.Write off
    | Instr.StoreShared(off, x) ->
        w.Write 26uy; w.Write off; w.Write x
    | Instr.AtomicBuffer(v, t, op, b, off, x) ->
        w.Write 27uy; w.Write v; writeTy w t; writeAtomicOp w op; w.Write b; w.Write off; w.Write x
    | Instr.AtomicShared(v, t, op, off, x) ->
        w.Write 28uy; w.Write v; writeTy w t; writeAtomicOp w op; w.Write off; w.Write x
    | Instr.Barrier ->
        w.Write 29uy
    | Instr.LoadImage(v, t, b, c) ->
        w.Write 30uy; w.Write v; writeTy w t; w.Write b; w.Write c
    | Instr.StoreImage(b, c, x) ->
        w.Write 31uy; w.Write b; w.Write c; w.Write x
    | Instr.If(c, t, e) ->
        w.Write 32uy; w.Write c; writeBlock w floats t; writeBlock w floats e
    | Instr.Loop body ->
        w.Write 33uy; writeBlock w floats body
    | Instr.Break ->
        w.Write 34uy
    | Instr.Continue ->
        w.Write 35uy
    | Instr.Return ->
        w.Write 36uy
    | Instr.SampleTextureWithSampler(v, t, tb, sb, uv) ->
        w.Write 37uy; w.Write v; writeTy w t; w.Write tb; w.Write sb; w.Write uv
    | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, lod) ->
        w.Write 38uy; w.Write v; writeTy w t; w.Write tb; w.Write sb; w.Write uv; w.Write lod
    | Instr.MatrixTimesVector(v, t, columns, weights) ->
        // Check first: writeTy narrows vector widths to a byte.
        if not (validMatrixShape t columns.Length) then
            failwithf "IrBinary: invalid matrix shape: output %s with %d column(s)" (Print.ty t) columns.Length
        w.Write 39uy; w.Write v; writeTy w t; w.Write(int32 columns.Length)
        for c in columns do w.Write c
        w.Write weights
    | Instr.SampleCubeWithSampler(v, t, tb, sb, dir) ->
        // Check first: writeTy narrows vector widths to a byte.
        if t <> Vec(F32, 4) then
            failwithf "IrBinary: invalid cube sample result type %s (expected Vec(F32, 4))" (Print.ty t)
        w.Write 40uy; w.Write v; writeTy w t; w.Write tb; w.Write sb; w.Write dir
    | Instr.SubgroupShuffle(v, t, mode, x, lane) ->
        w.Write 41uy; w.Write v; writeTy w t; writeShuffleMode w mode; w.Write x; w.Write lane
    | Instr.SubgroupAdd(v, t, x) ->
        w.Write 42uy; w.Write v; writeTy w t; w.Write x
    | Instr.SubgroupMax(v, t, x) ->
        w.Write 43uy; w.Write v; writeTy w t; w.Write x
    | Instr.SubgroupBroadcast(v, t, x, lane) ->
        w.Write 44uy; w.Write v; writeTy w t; w.Write x; w.Write lane
    | Instr.MatrixMulAcc(v, t, prec, shape, a, b, c) ->
        w.Write 45uy; w.Write v; writeTy w t; writeMmaPrecision w prec
        w.Write shape.M; w.Write shape.N; w.Write shape.K
        w.Write a; w.Write b; w.Write c

let private write (floats: ResizeArray<Float32Offset>) (k: Kernel) : byte[] =
    let w = ByteWriter()
    w.Write(Magic)
    w.Write(FormatVersion)
    w.Write(0us) // flags
    writeStr w k.Name
    match k.Stage with
    | Vertex -> w.Write 0uy
    | Fragment -> w.Write 1uy
    | Compute (x, y, z) -> w.Write 2uy; w.Write x; w.Write y; w.Write z
    w.Write(int32 k.Inputs.Length)
    for d in k.Inputs do
        w.Write d.Index; writeTy w d.Ty; writeStr w d.Name
    w.Write(int32 k.Outputs.Length)
    for d in k.Outputs do
        w.Write d.Index; writeTy w d.Ty; writeStr w d.Name
    w.Write(int32 k.Uniforms.Length)
    for u in k.Uniforms do
        w.Write u.Set; w.Write u.Binding; writeTy w u.Ty; writeStr w u.Name
    w.Write(int32 k.Buffers.Length)
    for b in k.Buffers do
        w.Write b.Binding; writeTy w b.ElementTy; writeStr w b.Name
    w.Write(int32 k.Textures.Length)
    for t in k.Textures do
        w.Write t.Binding; writeStr w t.Name
    w.Write k.NextId
    w.Write k.SharedBytes
    writeBlock w floats k.Body
    w.ToArray()

let encode (k: Kernel) : byte[] = write null k

/// The same bytes as `encode`, plus the location of every float32 constant in
/// the body, in stream order.
let encodeWithOffsets (k: Kernel) : byte[] * Float32Offset[] =
    let floats = ResizeArray<Float32Offset>()
    let bytes = write floats k
    bytes, floats.ToArray()

// --- decoding ---------------------------------------------------------------

exception private DecodeError of string
let private bad msg = raise (DecodeError msg)

type private Reader(data: byte[]) =
    let mutable pos = 0
    let need n =
        if n < 0 || pos + n > data.Length then
            bad (sprintf "truncated input at offset %d (need %d bytes, have %d)" pos n (data.Length - pos))
    member _.Remaining = data.Length - pos
    member _.Byte() =
        need 1
        let v = data.[pos]
        pos <- pos + 1
        v
    member _.U16() =
        need 2
        let v = readU16LE data pos
        pos <- pos + 2
        v
    member _.I32() =
        need 4
        let v = readI32LE data pos
        pos <- pos + 4
        v
    member _.U32() =
        need 4
        let v = readU32LE data pos
        pos <- pos + 4
        v
    member _.F32() =
        need 4
        let v = readF32LE data pos
        pos <- pos + 4
        v
    member _.Bytes(n: int) =
        need n
        let dst = Array.zeroCreate<byte> n
        Array.blit data pos dst 0 n
        pos <- pos + n
        dst
    member r.Count(what: string, maxCount: int) =
        let n = r.I32()
        if n < 0 || n > maxCount then
            bad (sprintf "invalid %s count %d (max %d)" what n maxCount)
        n
    member r.Str() =
        let n = r.Count("string", MaxStringBytes)
        utf8String (r.Bytes n)

let private readScalarTy (r: Reader) : ScalarTy =
    match r.Byte() with
    | 0uy -> F32
    | 1uy -> I32
    | 2uy -> U32
    | 3uy -> Bool
    | x -> bad (sprintf "unknown scalar type tag %d" x)

let rec private readTy (depth: int) (r: Reader) : Ty =
    if depth > MaxDepth then bad "type nesting exceeds max depth"
    match r.Byte() with
    | 0uy -> Scalar (readScalarTy r)
    | 1uy ->
        let s = readScalarTy r
        let n = int (r.Byte())
        if n < 2 || n > 4 then bad (sprintf "invalid vector width %d" n)
        Vec (s, n)
    | 2uy -> Ptr (readTy (depth + 1) r)
    | x -> bad (sprintf "unknown type tag %d" x)

let private readBinOp (r: Reader) : BinOp =
    match r.Byte() with
    | 0uy -> BinOp.Add | 1uy -> BinOp.Sub | 2uy -> BinOp.Mul | 3uy -> BinOp.Div | 4uy -> BinOp.Rem
    | 5uy -> BinOp.And | 6uy -> BinOp.Or | 7uy -> BinOp.Xor
    | 8uy -> BinOp.Shl | 9uy -> BinOp.LShr | 10uy -> BinOp.AShr
    | 11uy -> BinOp.Eq | 12uy -> BinOp.Ne | 13uy -> BinOp.Lt | 14uy -> BinOp.Le | 15uy -> BinOp.Gt | 16uy -> BinOp.Ge
    | 17uy -> BinOp.Min | 18uy -> BinOp.Max | 19uy -> BinOp.Dot
    | 20uy -> BinOp.Pow | 21uy -> BinOp.Atan2 | 22uy -> BinOp.Step
    | 23uy -> BinOp.Cross | 24uy -> BinOp.Reflect | 25uy -> BinOp.Distance
    | x -> bad (sprintf "unknown binop tag %d" x)

let private readUnOp (r: Reader) : UnOp =
    match r.Byte() with
    | 0uy -> UnOp.Neg | 1uy -> UnOp.Not | 2uy -> UnOp.Abs
    | 3uy -> UnOp.Sqrt | 4uy -> UnOp.Rsqrt | 5uy -> UnOp.Rcp
    | 6uy -> UnOp.Floor | 7uy -> UnOp.Ceil | 8uy -> UnOp.Trunc
    | 9uy -> UnOp.Sin | 10uy -> UnOp.Cos | 11uy -> UnOp.Exp2 | 12uy -> UnOp.Log2
    | 13uy -> UnOp.Tan | 14uy -> UnOp.Asin | 15uy -> UnOp.Acos | 16uy -> UnOp.Atan
    | 17uy -> UnOp.Fract | 18uy -> UnOp.Sign | 19uy -> UnOp.Round
    | 20uy -> UnOp.BitNot
    | 21uy -> UnOp.FToI | 22uy -> UnOp.FToU | 23uy -> UnOp.IToF | 24uy -> UnOp.UToF
    | 25uy -> UnOp.BitcastFToI | 26uy -> UnOp.BitcastIToF | 27uy -> UnOp.BitcastFToU | 28uy -> UnOp.BitcastUToF
    | 29uy -> UnOp.Length | 30uy -> UnOp.Normalize
    | 31uy -> UnOp.UnpackHalf2x16 | 32uy -> UnOp.PackHalf2x16
    | 33uy -> UnOp.UnpackBfloat2x16 | 34uy -> UnOp.UnpackInt8x4
    | x -> bad (sprintf "unknown unop tag %d" x)

let private readBuiltin (r: Reader) : Builtin =
    match r.Byte() with
    | 0uy -> Builtin.WorkitemIdX | 1uy -> Builtin.WorkitemIdY | 2uy -> Builtin.WorkitemIdZ
    | 3uy -> Builtin.WorkgroupIdX | 4uy -> Builtin.WorkgroupIdY | 5uy -> Builtin.WorkgroupIdZ
    | 6uy -> Builtin.GlobalInvocationIdX | 7uy -> Builtin.GlobalInvocationIdY | 8uy -> Builtin.GlobalInvocationIdZ
    | 9uy -> Builtin.NumWorkgroupsX | 10uy -> Builtin.NumWorkgroupsY | 11uy -> Builtin.NumWorkgroupsZ
    | 12uy -> Builtin.VertexIndex | 13uy -> Builtin.InstanceIndex
    | 14uy -> Builtin.FragCoord | 15uy -> Builtin.FrontFacing
    | 16uy -> Builtin.Position | 17uy -> Builtin.FragDepth
    | 18uy -> Builtin.SubgroupId | 19uy -> Builtin.SubgroupLocalInvocationId | 20uy -> Builtin.SubgroupSize
    | x -> bad (sprintf "unknown builtin tag %d" x)

let private readAtomicOp (r: Reader) : AtomicOp =
    match r.Byte() with
    | 0uy -> AAdd | 1uy -> AMin | 2uy -> AMax | 3uy -> AAnd | 4uy -> AOr | 5uy -> AXor | 6uy -> AXchg
    | x -> bad (sprintf "unknown atomic op tag %d" x)

let private readShuffleMode (r: Reader) : ShuffleMode =
    match r.Byte() with
    | 0uy -> ShuffleMode.Idx | 1uy -> ShuffleMode.Xor | 2uy -> ShuffleMode.Down | 3uy -> ShuffleMode.Up
    | x -> bad (sprintf "unknown shuffle mode tag %d" x)

let private readMmaPrecision (r: Reader) : MmaPrecision =
    match r.Byte() with
    | 0uy -> MmaPrecision.F16F32 | 1uy -> MmaPrecision.Bf16F32 | 2uy -> MmaPrecision.Int8I32 | 3uy -> MmaPrecision.F32
    | x -> bad (sprintf "unknown mma precision tag %d" x)

let rec private readConst (depth: int) (r: Reader) : Const =
    if depth > MaxDepth then bad "const nesting exceeds max depth"
    match r.Byte() with
    | 0uy -> CF32 (r.F32())
    | 1uy -> CI32 (r.I32())
    | 2uy -> CU32 (r.U32())
    | 3uy ->
        match r.Byte() with
        | 0uy -> CBool false
        | 1uy -> CBool true
        | x -> bad (sprintf "invalid bool byte %d" x)
    | 4uy ->
        let n = r.Count("vec const", 16)
        CVec [ for _ in 0 .. n - 1 -> readConst (depth + 1) r ]
    | x -> bad (sprintf "unknown const tag %d" x)

let rec private readBlock (depth: int) (totalInstrs: int ref) (r: Reader) : Block =
    if depth > MaxDepth then bad "block nesting exceeds max depth"
    let n = r.Count("instr", MaxListCount)
    if totalInstrs.Value + n > MaxListCount then
        bad (sprintf "total instruction count exceeds max %d" MaxListCount)
    totalInstrs.Value <- totalInstrs.Value + n
    { Instrs = [ for _ in 0 .. n - 1 -> readInstr depth totalInstrs r ] }

and private readInstr (depth: int) (totalInstrs: int ref) (r: Reader) : Instr =
    match r.Byte() with
    | 0uy -> let v = r.I32() in let t = readTy 0 r in Instr.Const(v, t, readConst 0 r)
    | 1uy -> let v = r.I32() in let t = readTy 0 r in let op = readBinOp r in let x = r.I32() in Instr.Bin(v, t, op, x, r.I32())
    | 2uy -> let v = r.I32() in let t = readTy 0 r in let op = readUnOp r in Instr.Un(v, t, op, r.I32())
    | 3uy -> let v = r.I32() in let t = readTy 0 r in let x = r.I32() in Instr.Extract(v, t, x, r.I32())
    | 4uy -> let v = r.I32() in let t = readTy 0 r in let x = r.I32() in let idx = r.I32() in Instr.Insert(v, t, x, idx, r.I32())
    | 5uy ->
        let v = r.I32()
        let t = readTy 0 r
        let n = r.Count("compose", 16)
        Instr.Compose(v, t, [ for _ in 0 .. n - 1 -> r.I32() ])
    | 6uy -> let v = r.I32() in let t = readTy 0 r in let c = r.I32() in let a = r.I32() in Instr.Select(v, t, c, a, r.I32())
    | 7uy -> let v = r.I32() in Instr.AllocLocal(v, readTy 0 r)
    | 8uy -> let v = r.I32() in let t = readTy 0 r in Instr.LoadLocal(v, t, r.I32())
    | 9uy -> let s = r.I32() in Instr.StoreLocal(s, r.I32())
    | 10uy -> let v = r.I32() in let t = readTy 0 r in Instr.LoadInput(v, t, r.I32())
    | 11uy -> let v = r.I32() in let t = readTy 0 r in Instr.LoadBuiltin(v, t, readBuiltin r)
    | 12uy -> let idx = r.I32() in Instr.StoreOutput(idx, r.I32())
    | 13uy -> let b = readBuiltin r in Instr.StoreBuiltin(b, r.I32())
    | 14uy -> let v = r.I32() in let t = readTy 0 r in let s = r.I32() in Instr.LoadUniform(v, t, s, r.I32())
    | 15uy -> let v = r.I32() in let t = readTy 0 r in let s = r.I32() in let b = r.I32() in Instr.LoadUniformOffset(v, t, s, b, r.I32())
    | 16uy -> let v = r.I32() in let t = readTy 0 r in let b = r.I32() in Instr.LoadBuffer(v, t, b, r.I32())
    | 17uy -> let b = r.I32() in let off = r.I32() in Instr.StoreBuffer(b, off, r.I32())
    | 18uy -> let v = r.I32() in let t = readTy 0 r in let b = r.I32() in Instr.SampleTexture(v, t, b, r.I32())
    | 19uy -> let v = r.I32() in let t = readTy 0 r in let b = r.I32() in let uv = r.I32() in Instr.SampleTextureLod(v, t, b, uv, r.I32())
    | 20uy -> let v = r.I32() in let t = readTy 0 r in let b = r.I32() in let c = r.I32() in Instr.TexelFetch(v, t, b, c, r.I32())
    | 21uy -> let v = r.I32() in let t = readTy 0 r in let b = r.I32() in Instr.TextureSize(v, t, b, r.I32())
    | 22uy -> let v = r.I32() in let t = readTy 0 r in Instr.Dfdx(v, t, r.I32())
    | 23uy -> let v = r.I32() in let t = readTy 0 r in Instr.Dfdy(v, t, r.I32())
    | 24uy -> Instr.Discard
    | 25uy -> let v = r.I32() in let t = readTy 0 r in Instr.LoadShared(v, t, r.I32())
    | 26uy -> let off = r.I32() in Instr.StoreShared(off, r.I32())
    | 27uy -> let v = r.I32() in let t = readTy 0 r in let op = readAtomicOp r in let b = r.I32() in let off = r.I32() in Instr.AtomicBuffer(v, t, op, b, off, r.I32())
    | 28uy -> let v = r.I32() in let t = readTy 0 r in let op = readAtomicOp r in let off = r.I32() in Instr.AtomicShared(v, t, op, off, r.I32())
    | 29uy -> Instr.Barrier
    | 30uy -> let v = r.I32() in let t = readTy 0 r in let b = r.I32() in Instr.LoadImage(v, t, b, r.I32())
    | 31uy -> let b = r.I32() in let c = r.I32() in Instr.StoreImage(b, c, r.I32())
    | 32uy ->
        let c = r.I32()
        let t = readBlock (depth + 1) totalInstrs r
        let e = readBlock (depth + 1) totalInstrs r
        Instr.If(c, t, e)
    | 33uy ->
        Instr.Loop (readBlock (depth + 1) totalInstrs r)
    | 34uy -> Instr.Break
    | 35uy -> Instr.Continue
    | 36uy -> Instr.Return
    | 37uy ->
        let v = r.I32() in let t = readTy 0 r in let tb = r.I32() in let sb = r.I32()
        Instr.SampleTextureWithSampler(v, t, tb, sb, r.I32())
    | 38uy ->
        let v = r.I32() in let t = readTy 0 r in let tb = r.I32() in let sb = r.I32() in let uv = r.I32()
        Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, r.I32())
    | 39uy ->
        let v = r.I32()
        let t = readTy 0 r
        let n = r.Count("matrix columns", 4)
        if not (validMatrixShape t n) then
            bad (sprintf "invalid matrix shape: output type or column count %d" n)
        let columns = [ for _ in 0 .. n - 1 -> r.I32() ]
        Instr.MatrixTimesVector(v, t, columns, r.I32())
    | 40uy ->
        let v = r.I32() in let t = readTy 0 r in let tb = r.I32() in let sb = r.I32()
        Instr.SampleCubeWithSampler(v, t, tb, sb, r.I32())
    | 41uy ->
        let v = r.I32() in let t = readTy 0 r in let mode = readShuffleMode r in let x = r.I32()
        Instr.SubgroupShuffle(v, t, mode, x, r.I32())
    | 42uy ->
        let v = r.I32() in let t = readTy 0 r
        Instr.SubgroupAdd(v, t, r.I32())
    | 43uy ->
        let v = r.I32() in let t = readTy 0 r
        Instr.SubgroupMax(v, t, r.I32())
    | 44uy ->
        let v = r.I32() in let t = readTy 0 r in let x = r.I32()
        Instr.SubgroupBroadcast(v, t, x, r.I32())
    | 45uy ->
        let v = r.I32() in let t = readTy 0 r in let prec = readMmaPrecision r
        let m = r.I32() in let n = r.I32() in let k = r.I32()
        let a = r.I32() in let b = r.I32() in let c = r.I32()
        Instr.MatrixMulAcc(v, t, prec, { M = m; N = n; K = k }, a, b, c)
    | x -> bad (sprintf "unknown instruction tag %d" x)

let decode (bytes: byte[]) : Result<Kernel, string> =
    if isNull bytes || bytes.Length < 8 then
        Error "IrBinary: input too short for header"
    else
        try
            let r = Reader(bytes)
            let m = r.Bytes 4
            if m <> Magic then bad "invalid RGIR magic"
            let ver = r.U16()
            if ver <> FormatVersion then bad (sprintf "unsupported RGIR version %d" ver)
            let _flags = r.U16()
            let name = r.Str()
            let stage =
                match r.Byte() with
                | 0uy -> Vertex
                | 1uy -> Fragment
                | 2uy ->
                    let x = r.I32()
                    let y = r.I32()
                    let z = r.I32()
                    Compute (x, y, z)
                | x -> bad (sprintf "unknown stage tag %d" x)
            let nIn = r.Count("inputs", 1024)
            let inputs : InputDecl list = [ for _ in 0 .. nIn - 1 -> { Index = r.I32(); Ty = readTy 0 r; Name = r.Str() } ]
            let nOut = r.Count("outputs", 1024)
            let outputs : OutputDecl list = [ for _ in 0 .. nOut - 1 -> { Index = r.I32(); Ty = readTy 0 r; Name = r.Str() } ]
            let nUni = r.Count("uniforms", 1024)
            let uniforms = [ for _ in 0 .. nUni - 1 -> { Set = r.I32(); Binding = r.I32(); Ty = readTy 0 r; Name = r.Str() } ]
            let nBuf = r.Count("buffers", 1024)
            let buffers = [ for _ in 0 .. nBuf - 1 -> { Binding = r.I32(); ElementTy = readTy 0 r; Name = r.Str() } ]
            let nTex = r.Count("textures", 1024)
            let textures = [ for _ in 0 .. nTex - 1 -> { Binding = r.I32(); Name = r.Str() } ]
            let nextId = r.I32()
            let sharedBytes = r.I32()
            if sharedBytes < 0 then bad (sprintf "invalid SharedBytes %d" sharedBytes)
            let totalInstrs = ref 0
            let body = readBlock 0 totalInstrs r
            if r.Remaining <> 0 then bad (sprintf "trailing %d unexpected byte(s)" r.Remaining)
            let k : Kernel = {
                Name = name
                Stage = stage
                Inputs = inputs
                Outputs = outputs
                Uniforms = uniforms
                Buffers = buffers
                Textures = textures
                Body = body
                NextId = nextId
                SharedBytes = sharedBytes
            }
            match Validate.kernel k with
            | Error e -> Error (sprintf "IrBinary: validation failed: %s" e)
            | Ok () -> Ok k
        with DecodeError msg ->
            Error (sprintf "IrBinary: %s" msg)
