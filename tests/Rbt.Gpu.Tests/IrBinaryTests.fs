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

let private allOk (checks: Result<unit, string> list) =
    checks |> List.fold (fun acc c -> Result.bind (fun () -> c) acc) (Ok ())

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
    allOk checks

let private vec2 = Vec(F32, 2)
let private vec3 = Vec(F32, 3)

let private product id ty columns weights = Instr.MatrixTimesVector(id, ty, columns, weights)

/// Shared operands use ids 0..12; tests define results from 13 up to NextId = 16.
let private matrixKernel (instrs: Instr list) : Kernel =
    let operands = [
        Instr.Const(0, Scalar F32, CF32 1.0f)
        Instr.Const(1, Scalar F32, CF32 2.0f)
        Instr.Const(2, Scalar F32, CF32 3.0f)
        Instr.Compose(3, vec3, [ 0; 1; 2 ])
        Instr.Compose(4, vec3, [ 2; 0; 1 ])
        Instr.Compose(5, vec2, [ 1; 2 ])
        Instr.AllocLocal(6, vec3)
        Instr.AllocLocal(7, vec2)
        Instr.Const(8, Scalar I32, CI32 1)
        Instr.Compose(9, Vec(I32, 3), [ 8; 8; 8 ])
        Instr.Bin(10, Scalar Bool, BinOp.Lt, 0, 1)
        Instr.Compose(11, vec2, [ 0; 2 ])
        Instr.Compose(12, Vec(F32, 4), [ 0; 1; 2; 0 ]) ]
    { Name = "matrix_product"
      Stage = Compute (1, 1, 1)
      Inputs = []; Outputs = []; Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0
      Body = { Instrs = operands @ instrs @ [ Instr.Return ] }
      NextId = 16 }

let private nestedMatrixKernel () =
    matrixKernel [
        Instr.Loop { Instrs = [
            Instr.If(10,
                { Instrs = [ product 13 vec3 [ 3; 4 ] 5 ] },
                { Instrs = [
                    Instr.If(10,
                        { Instrs = [ product 14 vec2 [ 5; 11; 5 ] 3 ] },
                        { Instrs = [ product 15 vec3 [ 4; 3 ] 5 ] }) ] })
            Instr.Break ] } ]

let private testMatrixRoundTrips () =
    allOk [
        roundTrip (matrixKernel [ product 13 vec3 [ 3; 4 ] 5 ])
        roundTrip (matrixKernel [ product 13 vec3 [ 3; 3 ] 5 ])
        roundTrip (matrixKernel [ product 13 vec2 [ 5; 11; 5; 11 ] 12 ])
        roundTrip (nestedMatrixKernel ())
    ]

let private testMatrixWireRejections () =
    let bytes = encode (matrixKernel [ product 13 vec3 [ 3; 4 ] 5 ])
    let int32At i = System.BitConverter.ToInt32(bytes, i)
    // tag, result @1, type @5, column count @8, columns @12 and @16, weights @20
    let size = 24
    let isProduct i =
        bytes.[i] = 39uy
        && [ 1, 13; 8, 2; 12, 3; 16, 4; 20, 5 ]
           |> List.forall (fun (offset, value) -> int32At (i + offset) = value)
    match Seq.tryFind isProduct (seq { 0 .. bytes.Length - size }) with
    | None -> Error "matrix product not found with the expected v1 layout"
    | Some start ->
        let rejects label data = expectErr label (decode data |> Result.map ignore)
        let corrupt label offset (value: int) =
            let copy = Array.copy bytes
            Array.blit (System.BitConverter.GetBytes value) 0 copy (start + offset) 4
            rejects (sprintf "%s = %d" label value) copy
        allOk [
            for count in [ -1; 0; 1; 5; System.Int32.MaxValue ] do
                corrupt "wire column count" 8 count
            for length in 1 .. size - 1 do
                rejects (sprintf "product truncated to %d bytes" length) bytes.[0 .. start + length - 1]
            for id in [ -1; 13; 99 ] do
                corrupt "wire column id" 12 id
                corrupt "wire weights id" 20 id
            corrupt "wire duplicate result id" 1 3
        ]

let private testMatrixValidation () =
    let rejects label instrs = expectErr label (Validate.kernel (matrixKernel instrs))
    allOk [
        rejects "column width" [ product 13 vec3 [ 3; 5 ] 5 ]
        rejects "weights width" [ product 13 vec3 [ 3; 4 ] 3 ]
        rejects "output width" [ product 13 vec2 [ 3; 4 ] 5 ]
        rejects "scalar output" [ product 13 (Scalar F32) [ 3; 4 ] 5 ]
        rejects "integer output" [ product 13 (Vec(I32, 3)) [ 3; 4 ] 5 ]
        rejects "scalar column" [ product 13 vec3 [ 3; 0 ] 5 ]
        rejects "integer column" [ product 13 vec3 [ 3; 9 ] 5 ]
        rejects "scalar weights" [ product 13 vec3 [ 3; 4 ] 0 ]
        rejects "integer weights" [ product 13 vec3 [ 3; 4; 3 ] 9 ]
        rejects "one column" [ product 13 vec3 [ 3 ] 5 ]
        rejects "five columns" [ product 13 vec3 [ 3; 4; 3; 4; 3 ] 12 ]
        rejects "slot as column" [ product 13 vec3 [ 3; 6 ] 5 ]
        rejects "slot as weights" [ product 13 vec3 [ 3; 4 ] 7 ]
        rejects "forward column" [ product 13 vec3 [ 3; 14 ] 5; Instr.Compose(14, vec3, [ 0; 1; 2 ]) ]
        rejects "forward weights" [ product 13 vec3 [ 3; 4 ] 14; Instr.Compose(14, vec2, [ 0; 1 ]) ]
        rejects "duplicate result" [ product 3 vec3 [ 3; 4 ] 5 ]
        rejects "negative result" [ product (-1) vec3 [ 3; 4 ] 5 ]
        rejects "negative column" [ product 13 vec3 [ 3; -1 ] 5 ]
        rejects "negative weights" [ product 13 vec3 [ 3; 4 ] (-1) ]
        rejects "result out of range" [ product 16 vec3 [ 3; 4 ] 5 ]
        rejects "column out of range" [ product 13 vec3 [ 3; 16 ] 5 ]
        rejects "weights out of range" [ product 13 vec3 [ 3; 4 ] 16 ]
        rejects "branch escape" [
            Instr.If(10, { Instrs = [ product 13 vec3 [ 3; 4 ] 5 ] }, { Instrs = [] })
            product 14 vec3 [ 3; 13 ] 5 ]
    ]

let rec private flatten (instrs: Instr list) : Instr list =
    instrs |> List.collect (fun instr ->
        match instr with
        | Instr.If(_, yes, no) -> flatten yes.Instrs @ flatten no.Instrs
        | Instr.Loop body -> flatten body.Instrs
        | _ -> [ instr ])

/// Evaluates flattened code, so both arms run once; other instructions are ignored.
let private evaluate (instrs: Instr list) =
    (Map.empty, instrs) ||> List.fold (fun (env: Map<ValueId, float32 list>) instr ->
        match instr with
        | Instr.Const(id, _, CF32 x) -> Map.add id [ x ] env
        | Instr.Const(id, _, CI32 x) -> Map.add id [ float32 x ] env
        | Instr.Extract(id, _, v, i) -> Map.add id [ List.item i env.[v] ] env
        | Instr.Compose(id, _, parts) -> Map.add id (parts |> List.collect (fun p -> env.[p])) env
        | Instr.Bin(id, _, BinOp.Mul, a, b) -> Map.add id (List.map2 ( * ) env.[a] env.[b]) env
        | Instr.Bin(id, _, BinOp.Add, a, b) -> Map.add id (List.map2 (+) env.[a] env.[b]) env
        | _ -> env)

let private testMatrixLowering () =
    let source = nestedMatrixKernel ()
    let lowered = Lower.matrixProducts source
    let instrs = flatten lowered.Body.Instrs
    let isProduct = function Instr.MatrixTimesVector _ -> true | _ -> false
    let definedIds =
        instrs |> List.choose (function
            | Instr.Const(id, _, _) | Instr.AllocLocal(id, _) | Instr.Extract(id, _, _, _)
            | Instr.Compose(id, _, _) | Instr.Bin(id, _, _, _, _) -> Some id
            | _ -> None)
    let check label ok = if ok then Ok () else Error label
    let checkValues () =
        let env = evaluate instrs
        [ 3, [ 1.0f; 2.0f; 3.0f ]
          4, [ 3.0f; 1.0f; 2.0f ]
          5, [ 2.0f; 3.0f ]
          11, [ 1.0f; 3.0f ]
          13, [ 11.0f; 7.0f; 12.0f ]
          14, [ 10.0f; 18.0f ]
          15, [ 9.0f; 8.0f; 13.0f ] ]
        |> List.map (fun (id, expected) ->
            let actual = Map.tryFind id env
            check (sprintf "value %d: expected %A, got %A" id expected actual) (actual = Some expected))
        |> allOk
    allOk [
        Validate.kernel source
        check "matrix product left after lowering" (not (List.exists isProduct instrs))
        Validate.kernel lowered
        check "lowering reused an id" (List.distinct definedIds = definedIds)
        check "lowered id outside NextId" (definedIds |> List.forall (fun id -> id >= 0 && id < lowered.NextId))
    ]
    |> Result.bind checkValues
    |> Result.bind (fun () ->
        let arithmetic = sampleCompute ()
        check "lowering changed explicit arithmetic" (Lower.matrixProducts arithmetic = arithmetic))

let private testMatrixIdBudget () =
    let check label ok = if ok then Ok () else Error label
    let raisesArgument (action: unit -> unit) =
        try
            action ()
            false
        with :? System.ArgumentException -> true
    let maxId = System.Int32.MaxValue
    let source = nestedMatrixKernel ()
    // Column counts of the three products in nestedMatrixKernel.
    let extra = [ 2; 3; 2 ] |> List.sumBy Lower.matrixProductExtraIds
    let instrCount (k: Kernel) = List.length (flatten k.Body.Instrs)
    let checkExpansion label (k: Kernel) =
        let lowered = Lower.matrixProducts k
        allOk [
            check (sprintf "%s: NextId grew by %d, expected %d" label (lowered.NextId - k.NextId) extra)
                (lowered.NextId - k.NextId = extra)
            check (sprintf "%s: instruction growth differs from %d" label extra)
                (instrCount lowered - instrCount k = extra)
            Validate.kernel lowered
        ]
    let exactFit = { source with NextId = maxId - extra }
    // One id short in total, though any single product would still fit.
    let oneShort = { source with NextId = maxId - extra + 1 }
    let fiveColumns = { matrixKernel [ product 13 vec3 [ 3; 4; 3; 4; 3 ] 12 ] with NextId = maxId }
    let withoutProducts = { matrixKernel [] with NextId = maxId }
    allOk [
        check "extra ids for 2..4 columns" (List.map Lower.matrixProductExtraIds [ 2; 3; 4 ] = [ 6; 10; 14 ])
        for count in [ System.Int32.MinValue; -1; 0; 1; 5; maxId ] do
            check (sprintf "column count %d accepted" count)
                (raisesArgument (fun () -> Lower.matrixProductExtraIds count |> ignore))
        checkExpansion "small ids" source
        Validate.kernel exactFit
    ]
    |> Result.bind (fun () -> checkExpansion "exact fit" exactFit)
    |> Result.bind (fun () ->
        allOk [
            check "a single product should fit" (Lower.matrixProductExtraIds 4 <= maxId - oneShort.NextId)
            (match Validate.kernel oneShort with
             | Error msg -> check (sprintf "unexpected error: %s" msg) (msg.Contains "exhausts value ids")
             | Ok () -> Error "cumulative id overflow accepted")
            check "lowering accepted cumulative id overflow"
                (raisesArgument (fun () -> Lower.matrixProducts oneShort |> ignore))
            expectErr "malformed product at the id limit" (Validate.kernel fiveColumns)
            Validate.kernel withoutProducts
        ])

let private testMatrixOperandRemap () =
    let actual = Optimize.mapInstr (fun id -> id + 100) (product 13 vec3 [ 3; 4; 3 ] 5)
    let expected = product 13 vec3 [ 103; 104; 103 ] 105
    if actual = expected then Ok ()
    else Error (sprintf "operand remap: expected %A, got %A" expected actual)

let private vec4 = Vec(F32, 4)

let private cube id texture sampler direction =
    Instr.SampleCubeWithSampler(id, vec4, texture, sampler, direction)

/// Shared operands use ids 0..8; tests define results from 9 up to NextId = 13.
let private cubeKernel (instrs: Instr list) : Kernel =
    let operands = [
        Instr.Const(0, Scalar F32, CF32 1.0f)
        Instr.Const(1, Scalar F32, CF32 2.0f)
        Instr.Compose(2, vec3, [ 0; 1; 0 ])
        Instr.Compose(3, vec2, [ 0; 1 ])
        Instr.Bin(4, Scalar Bool, BinOp.Lt, 0, 1)
        Instr.AllocLocal(5, vec3)
        Instr.Const(6, Scalar I32, CI32 1)
        Instr.Compose(7, Vec(I32, 3), [ 6; 6; 6 ])
        Instr.Compose(8, vec4, [ 0; 1; 0; 1 ]) ]
    { Name = "cube_sample"
      Stage = Fragment
      Inputs = []; Outputs = []; Uniforms = []; Buffers = []
      Textures = [
          { Binding = 0; Name = "cubeA" }
          { Binding = 1; Name = "flat" }
          { Binding = 2; Name = "cubeB" } ]
      SharedBytes = 0
      Body = { Instrs = operands @ instrs @ [ Instr.Return ] }
      NextId = 13 }

let private testCubeNested () =
    // Sampler 7 is shared by both cubes and the D2 texture bound between them.
    let k =
        cubeKernel [
            Instr.Loop { Instrs = [
                Instr.If(4,
                    { Instrs = [ cube 9 2 7 2 ] },
                    { Instrs = [
                        Instr.If(4,
                            { Instrs = [ cube 10 0 8 2 ] },
                            { Instrs = [ cube 11 0 7 2 ] }) ] })
                Instr.SampleTextureWithSampler(12, vec4, 1, 7, 3)
                Instr.Break ] } ]
    let same label expected actual =
        if actual = expected then Ok ()
        else Error (sprintf "%s: expected %A, got %A" label expected actual)
    allOk [
        roundTrip k
        same "cube samples" (Set.ofList [ 0, 7; 0, 8; 2, 7 ]) (TextureOps.cubeSamples k)
        same "cube bindings" (Set.ofList [ 0; 2 ]) (TextureOps.cubeBindings k)
    ]

let private testCubeValidation () =
    let rejects label instrs = expectErr label (Validate.kernel (cubeKernel instrs))
    let valid = cubeKernel [ cube 9 0 7 2 ]
    let flat id = Instr.SampleTexture(id, vec4, 0, 3)
    allOk [
        Validate.kernel valid
        for id in [ -1; 2; 13 ] do
            rejects (sprintf "cube result id %d" id) [ cube id 0 7 2 ]
        // Bad ids, self reference, scalar, vec2, slot, integer vec3, vec4.
        for direction in [ -1; 13; 9; 0; 3; 5; 7; 8 ] do
            rejects (sprintf "cube direction id %d" direction) [ cube 9 0 7 direction ]
        for ty in [ Scalar F32; vec3; Vec(I32, 4) ] do
            rejects (sprintf "cube result type %A" ty) [ Instr.SampleCubeWithSampler(9, ty, 0, 7, 2) ]
        rejects "cube forward direction" [ cube 9 0 7 10; Instr.Compose(10, vec3, [ 0; 1; 0 ]) ]
        rejects "cube direction branch escape" [
            Instr.If(4, { Instrs = [ Instr.Compose(10, vec3, [ 0; 1; 0 ]) ] }, { Instrs = [] })
            cube 9 0 7 10 ]
        for stage in [ Vertex; Compute (1, 1, 1) ] do
            expectErr (sprintf "cube in %A" stage) (Validate.kernel { valid with Stage = stage })
        for texture in [ -1; 3 ] do
            rejects (sprintf "cube texture %d" texture) [ cube 9 texture 7 2 ]
        expectErr "cube texture declared twice"
            (Validate.kernel { valid with Textures = List.head valid.Textures :: valid.Textures })
        for sampler in [ -1; 0 ] do
            rejects (sprintf "cube sampler %d" sampler) [ cube 9 0 sampler 2 ]
        rejects "cube sampler is another declared texture" [ cube 9 0 1 2 ]
        rejects "D2 sampler is a cube texture" [
            cube 9 0 7 2
            Instr.SampleTextureWithSampler(10, vec4, 1, 0, 3) ]
        rejects "D2 before cube on one slot" [ flat 9; cube 10 0 7 2 ]
        rejects "cube before D2 on one slot" [ cube 9 0 7 2; flat 10 ]
        rejects "cube and D2 in opposite branches" [
            Instr.If(4, { Instrs = [ cube 9 0 7 2 ] }, { Instrs = [ flat 10 ] }) ]
    ]

let private testCubeWireRejections () =
    let bytes = encode (cubeKernel [ cube 9 0 7 2 ])
    // tag, result @1, type @5, texture @8, sampler @12, direction @16
    let size = 20
    let isCube i =
        bytes.[i] = 40uy
        && [ 1, 9; 8, 0; 12, 7; 16, 2 ]
           |> List.forall (fun (offset, value) -> System.BitConverter.ToInt32(bytes, i + offset) = value)
    match Seq.tryFind isCube (seq { 0 .. bytes.Length - size }) with
    | None -> Error "cube sample not found with the expected v1 layout"
    | Some start ->
        let rejects label data = expectErr label (decode data |> Result.map ignore)
        allOk [
            for label, offset, values in
                [ "result", 1, [ -1; 2; 99 ]
                  "texture", 8, [ -1; 99 ]
                  "sampler", 12, [ -1; 0 ]
                  "direction", 16, [ -1; 3; 9; 99 ] ] do
                for value in values do
                    let copy = Array.copy bytes
                    Array.blit (System.BitConverter.GetBytes value) 0 copy (start + offset) 4
                    rejects (sprintf "wire cube %s = %d" label value) copy
            for length in 1 .. size - 1 do
                rejects (sprintf "cube truncated to %d bytes" length) bytes.[0 .. start + length - 1]
        ]

let private testCubeOperandRemap () =
    let actual = Optimize.mapInstr (fun id -> id + 100) (cube 9 0 7 2)
    let expected = cube 9 0 7 102
    if actual = expected then Ok ()
    else Error (sprintf "cube remap: expected %A, got %A" expected actual)

let tests : (string * (unit -> Result<unit, string>)) list = [
    "irbinary_nested_cube_samples_roundtrip_and_collect", testCubeNested
    "validator_rejects_invalid_cube_samples", testCubeValidation
    "irbinary_cube_sample_rejects_malformed_bytes", testCubeWireRejections
    "optimize_cube_sample_remaps_only_direction", testCubeOperandRemap
    "irbinary_roundtrip_compute_vertex_fragment", testRoundTrips
    "irbinary_and_validator_reject_invalid", testRejections
    "irbinary_matrix_product_roundtrip", testMatrixRoundTrips
    "irbinary_matrix_product_rejects_malformed_bytes", testMatrixWireRejections
    "validator_rejects_invalid_matrix_products", testMatrixValidation
    "lower_matrix_products_in_nested_blocks", testMatrixLowering
    "matrix_product_id_budget_is_exact_and_cumulative", testMatrixIdBudget
    "optimize_matrix_product_remaps_only_operands", testMatrixOperandRemap
]
