module Gpu.IrBinaryTests

open Gpu.Ir
open Gpu.IrBinary

let private sampleCompute () : Kernel =
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar I32, Builtin.GlobalInvocationIdX))
    let four = b.Fresh() in b.Emit(Instr.Const(four, Scalar I32, CI32 4))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar I32, BinOp.Mul, tid, four))
    let accSlot = b.Fresh() in b.Emit(Instr.AllocLocal(accSlot, Scalar F32))
    let zero = b.Fresh() in b.Emit(Instr.Const(zero, Scalar F32, CF32 0.0f))
    b.Emit(Instr.StoreLocal(accSlot, zero))
    let idxSlot = b.Fresh() in b.Emit(Instr.AllocLocal(idxSlot, Scalar I32))
    let i0 = b.Fresh() in b.Emit(Instr.Const(i0, Scalar I32, CI32 0))
    b.Emit(Instr.StoreLocal(idxSlot, i0))
    let limit = b.Fresh() in b.Emit(Instr.Const(limit, Scalar I32, CI32 3))
    let one = b.Fresh() in b.Emit(Instr.Const(one, Scalar I32, CI32 1))
    let uboOff = b.Fresh() in b.Emit(Instr.Const(uboOff, Scalar I32, CI32 0))
    let alpha = b.Fresh() in b.Emit(Instr.LoadUniformOffset(alpha, Scalar F32, 0, 0, uboOff))
    let loopBody =
        let iv = b.Fresh()
        let cond = b.Fresh()
        let cur = b.Fresh()
        let nxt = b.Fresh()
        let iNext = b.Fresh()
        let exitBlk = { Instrs = [ Instr.Break ] }
        { Instrs = [
            Instr.LoadLocal(iv, Scalar I32, idxSlot)
            Instr.Bin(cond, Scalar Bool, BinOp.Ge, iv, limit)
            Instr.If(cond, exitBlk, { Instrs = [] })
            Instr.LoadLocal(cur, Scalar F32, accSlot)
            Instr.Bin(nxt, Scalar F32, BinOp.Add, cur, alpha)
            Instr.StoreLocal(accSlot, nxt)
            Instr.Bin(iNext, Scalar I32, BinOp.Add, iv, one)
            Instr.StoreLocal(idxSlot, iNext)
            Instr.Continue ] }
    b.Emit(Instr.Loop loopBody)
    let sum = b.Fresh() in b.Emit(Instr.LoadLocal(sum, Scalar F32, accSlot))
    b.Emit(Instr.StoreShared(off, sum))
    b.Emit(Instr.Barrier)
    let old = b.Fresh() in b.Emit(Instr.AtomicBuffer(old, Scalar I32, AAdd, 1, off, one))
    b.Emit(Instr.StoreBuffer(0, off, sum))
    b.Emit(Instr.Return)
    { Name = "compute_complex"
      Stage = Compute (16, 1, 1)
      Inputs = []; Outputs = []
      Uniforms = [ { Set = 0; Binding = 0; Ty = Scalar F32; Name = "u" } ]
      Buffers = [
          { Binding = 0; ElementTy = Scalar F32; Name = "outBuf" }
          { Binding = 1; ElementTy = Scalar I32; Name = "counter" } ]
      Textures = []
      SharedBytes = 64
      Body = b.Take()
      NextId = b.NextId }

let private sampleVertex () : Kernel =
    let b = Builder()
    let pos = b.Fresh() in b.Emit(Instr.LoadInput(pos, Vec(F32, 2), 0))
    let px = b.Fresh() in b.Emit(Instr.Extract(px, Scalar F32, pos, 0))
    let py = b.Fresh() in b.Emit(Instr.Extract(py, Scalar F32, pos, 1))
    let z = b.Fresh() in b.Emit(Instr.Const(z, Scalar F32, CF32 0.0f))
    let w = b.Fresh() in b.Emit(Instr.Const(w, Scalar F32, CF32 1.0f))
    let v4 = b.Fresh() in b.Emit(Instr.Compose(v4, Vec(F32, 4), [ px; py; z; w ]))
    b.Emit(Instr.StoreBuiltin(Builtin.Position, v4))
    let vid = b.Fresh() in b.Emit(Instr.LoadBuiltin(vid, Scalar I32, Builtin.VertexIndex))
    let _ = vid
    b.Emit(Instr.StoreOutput(0, pos))
    b.Emit(Instr.Return)
    { Name = "vs_sample"
      Stage = Vertex
      Inputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "pos" } ]
      Outputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "uv" } ]
      Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0
      Body = b.Take(); NextId = b.NextId }

let private sampleFragment () : Kernel =
    let b = Builder()
    let uv = b.Fresh() in b.Emit(Instr.LoadInput(uv, Vec(F32, 2), 0))
    let texel = b.Fresh() in b.Emit(Instr.SampleTexture(texel, Vec(F32, 4), 0, uv))
    let a = b.Fresh() in b.Emit(Instr.Extract(a, Scalar F32, texel, 3))
    let thresh = b.Fresh() in b.Emit(Instr.Const(thresh, Scalar F32, CF32 0.1f))
    let cut = b.Fresh() in b.Emit(Instr.Bin(cut, Scalar Bool, BinOp.Lt, a, thresh))
    b.Emit(Instr.If(cut, { Instrs = [ Instr.Discard ] }, { Instrs = [] }))
    let dx = b.Fresh() in b.Emit(Instr.Dfdx(dx, Scalar F32, a))
    let _ = dx
    b.Emit(Instr.StoreOutput(0, texel))
    b.Emit(Instr.Return)
    { Name = "fs_sample"
      Stage = Fragment
      Inputs = [ { Index = 0; Ty = Vec(F32, 2); Name = "uv" } ]
      Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "color" } ]
      Uniforms = []; Buffers = []
      Textures = [ { Binding = 0; Name = "tex" } ]
      SharedBytes = 0
      Body = b.Take(); NextId = b.NextId }

let private roundTrip (k: Kernel) =
    match Validate.kernel k with
    | Error e -> Error (sprintf "sample invalid: %s" e)
    | Ok () ->
        let enc = encode k
        match decode enc with
        | Error e -> Error (sprintf "decode failed: %s" e)
        | Ok k2 ->
            if k2 = k then Ok ()
            else Error (sprintf "round-trip mismatch for %s" k.Name)

let private testRoundTrips () =
    roundTrip (sampleCompute ())
    |> Result.bind (fun () -> roundTrip (sampleVertex ()))
    |> Result.bind (fun () -> roundTrip (sampleFragment ()))

let private expectErr (label: string) (r: Result<_, string>) =
    match r with
    | Error _ -> Ok ()
    | Ok () -> Error (sprintf "expected error for %s" label)

let private testRejections () =
    let baseK : Kernel = {
        Name = "k"; Stage = Vertex; Inputs = []; Outputs = []; Uniforms = []
        Buffers = []; Textures = []; SharedBytes = 0; Body = { Instrs = [] }; NextId = 0
    }
    let badMagic = Array.copy (encode (sampleVertex ()))
    badMagic.[0] <- byte 'X'
    let truncated = (encode (sampleVertex ())).[0 .. 10]
    let checks = [
        expectErr "bad magic" (decode badMagic |> Result.map ignore)
        expectErr "truncated" (decode truncated |> Result.map ignore)
        expectErr "discard in vertex" (Validate.kernel { baseK with Body = { Instrs = [ Instr.Discard ] } })
        expectErr "break outside loop" (Validate.kernel { baseK with Body = { Instrs = [ Instr.Break ] } })
        expectErr "continue outside loop" (Validate.kernel { baseK with Body = { Instrs = [ Instr.Continue ] } })
        expectErr "unknown input" (Validate.kernel { baseK with Body = { Instrs = [ Instr.LoadInput(0, Scalar F32, 3) ] } })
        expectErr "unknown output" (Validate.kernel { baseK with Body = { Instrs = [ Instr.Const(0, Scalar F32, CF32 1.0f); Instr.StoreOutput(2, 0) ] } })
        expectErr "unknown uniform" (Validate.kernel { baseK with Body = { Instrs = [ Instr.LoadUniform(0, Scalar F32, 0, 5) ] } })
        expectErr "unknown texture" (Validate.kernel { baseK with Body = { Instrs = [ Instr.Const(0, Vec(F32, 2), CVec [ CF32 0.0f; CF32 0.0f ]); Instr.SampleTexture(1, Vec(F32, 4), 2, 0) ] } })
        expectErr "load non-local" (Validate.kernel { baseK with Body = { Instrs = [ Instr.Const(0, Scalar F32, CF32 0.0f); Instr.LoadLocal(1, Scalar F32, 0) ] } })
        expectErr "redef" (Validate.kernel { baseK with Body = { Instrs = [ Instr.Const(0, Scalar I32, CI32 1); Instr.Const(0, Scalar I32, CI32 2) ] } })
        expectErr "fragcoord in vertex" (Validate.kernel { baseK with Body = { Instrs = [ Instr.LoadBuiltin(0, Vec(F32, 4), Builtin.FragCoord) ] } })
    ]
    checks |> List.fold (fun acc c -> Result.bind (fun () -> c) acc) (Ok ())

let tests : (string * (unit -> Result<unit, string>)) list = [
    "irbinary_roundtrip_compute_vertex_fragment", testRoundTrips
    "irbinary_and_validator_reject_invalid", testRejections
]
