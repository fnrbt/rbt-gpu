module Gpu.Ir

// Abstract GPU IR.
//
// Goals:
//  - Capture compute and graphics shaders uniformly.
//  - Sit between high-level frontends (F# quotations, GLSL ES 3.00, WGSL)
//    and per-vendor backends (AMD GCN/RDNA, Intel Gen/Xe, SPIR-V).
//  - Be amenable to both a software emulator and an ISA emitter.
//
// Design choices:
//  - SSA values with explicit width (scalar / vec2 / vec3 / vec4) and base type
//    (f32, i32, u32, bool), plus explicit mutable function-scope local slots
//    (AllocLocal / LoadLocal / StoreLocal) for lowering imperative shader code.
//  - Wave/subgroup is implicit. A "kernel" is the per-invocation program; the
//    backend explodes it across SIMD lanes (32 for Gen12 SIMD32, 64 for GCN3).
//  - Memory ops are typed and addressed in flat bytes. Surface/buffer/sampler
//    bindings are an indexed table the backend resolves.
//  - Control flow is structured (if/loop/break/continue). Reconvergence is the
//    backend's problem (Intel JIP/UIP, AMD exec mask, SPIR-V merge blocks).

type ScalarTy =
    | F32
    | I32
    | U32
    | Bool

type Ty =
    | Scalar of ScalarTy
    | Vec of ScalarTy * int      // 2, 3, 4
    | Ptr of Ty                  // flat pointer

[<RequireQualifiedAccess>]
type BinOp =
    | Add | Sub | Mul | Div | Rem
    | And | Or | Xor
    | Shl | LShr | AShr
    | Eq | Ne | Lt | Le | Gt | Ge
    | Min | Max
    | Dot                        // vec . vec -> scalar
    | Pow
    | Atan2
    | Step
    | Cross
    | Reflect
    | Distance

[<RequireQualifiedAccess>]
type UnOp =
    | Neg
    | Not
    | Abs
    | Sqrt
    | Rsqrt
    | Rcp
    | Floor
    | Ceil
    | Trunc
    | Sin | Cos | Exp2 | Log2
    | Tan | Asin | Acos | Atan
    | Fract | Sign | Round
    | BitNot
    | FToI | FToU | IToF | UToF
    | BitcastFToI | BitcastIToF | BitcastFToU | BitcastUToF
    | Length | Normalize
    // Keep new cases last: union tags follow declaration order.
    | UnpackHalf2x16     // u32 (2x fp16) -> vec2<f32>
    | PackHalf2x16       // vec2<f32> -> u32 (2x fp16)
    | UnpackBfloat2x16   // u32 (2x bf16) -> vec2<f32>
    | UnpackInt8x4       // u32 (4x signed int8) -> vec4<f32>

/// Implicit per-invocation system inputs and outputs.
[<RequireQualifiedAccess>]
type Builtin =
    | WorkitemIdX
    | WorkitemIdY
    | WorkitemIdZ
    | WorkgroupIdX
    | WorkgroupIdY
    | WorkgroupIdZ
    | GlobalInvocationIdX
    | GlobalInvocationIdY
    | GlobalInvocationIdZ
    | NumWorkgroupsX
    | NumWorkgroupsY
    | NumWorkgroupsZ
    | VertexIndex
    | InstanceIndex
    | FragCoord
    | FrontFacing
    | Position
    | FragDepth
    // Keep new cases last: union tags follow declaration order.
    | SubgroupId
    | SubgroupLocalInvocationId
    | SubgroupSize

type ValueId = int

/// Read-modify-write operation of an atomic. Min/Max are signed for i32,
/// unsigned for u32. The atomic instruction yields the old value.
type AtomicOp =
    | AAdd
    | AMin
    | AMax
    | AAnd
    | AOr
    | AXor
    | AXchg

/// Subgroup / warp shuffle addressing mode.
[<RequireQualifiedAccess>]
type ShuffleMode =
    | Idx
    | Xor
    | Down
    | Up

/// Precision mode for unified MatrixMulAcc (MMA / Tensor Core / WMMA / DPAS).
[<RequireQualifiedAccess>]
type MmaPrecision =
    | F16F32
    | Bf16F32
    | Int8I32
    | F32

/// Tile dimensions (M x N x K) for MatrixMulAcc.
/// (1, 1, k) is per-lane dot-accumulate; (16, 8, 16) is 32-lane warp HMMA;
/// (16, 16, 16) is RDNA3 WMMA; (8, 8, 8) is Intel Xe DPAS.
[<Struct>]
type MmaShape = { M: int; N: int; K: int }

type Const =
    | CF32 of float32
    | CI32 of int32
    | CU32 of uint32
    | CBool of bool
    | CVec of Const list

[<RequireQualifiedAccess>]
type Instr =
    | Const of ValueId * Ty * Const
    | Bin of ValueId * Ty * BinOp * ValueId * ValueId
    | Un of ValueId * Ty * UnOp * ValueId
    | Extract of ValueId * Ty * ValueId * int          // vec[i]
    | Insert of ValueId * Ty * ValueId * int * ValueId // vec with [i]=v
    | Compose of ValueId * Ty * ValueId list           // build vec
    | Select of ValueId * Ty * ValueId * ValueId * ValueId  // bool ? a : b
    | AllocLocal of ValueId * Ty                       // mutable function-scope local slot
    | LoadLocal of ValueId * Ty * ValueId              // res = *localSlot
    | StoreLocal of ValueId * ValueId                  // *localSlot = value
    | LoadInput of ValueId * Ty * int                  // input slot index
    | LoadBuiltin of ValueId * Ty * Builtin
    | StoreOutput of int * ValueId                     // output slot index
    | StoreBuiltin of Builtin * ValueId                // Position (Vertex) or FragDepth (Fragment)
    | LoadUniform of ValueId * Ty * int * int          // (set, binding) -> scalar/vec at offset 0
    | LoadUniformOffset of ValueId * Ty * int * int * ValueId // (set, binding, byteOffsetVal)
    | LoadBuffer of ValueId * Ty * int * ValueId       // (binding, byte offset)
    | StoreBuffer of int * ValueId * ValueId           // (binding, byte offset, value)
    | SampleTexture of ValueId * Ty * int * ValueId    // (binding, uv)
    | SampleTextureLod of ValueId * Ty * int * ValueId * ValueId // (binding, uv, lod)
    | SampleTextureWithSampler of ValueId * Ty * texBinding: int * sampBinding: int * uv: ValueId
    | SampleTextureLodWithSampler of ValueId * Ty * texBinding: int * sampBinding: int * uv: ValueId * lod: ValueId
    | TexelFetch of ValueId * Ty * int * ValueId * ValueId       // (binding, coord, lod)
    | TextureSize of ValueId * Ty * int * ValueId                // (binding, lod)
    | Dfdx of ValueId * Ty * ValueId
    | Dfdy of ValueId * Ty * ValueId
    | Discard                                          // fragment discard
    | LoadShared of ValueId * Ty * ValueId             // workgroup shared memory, byte offset
    | StoreShared of ValueId * ValueId                 // (byte offset, value)
    | AtomicBuffer of ValueId * Ty * AtomicOp * int * ValueId * ValueId  // old = buf[b][off] op= v
    | AtomicShared of ValueId * Ty * AtomicOp * ValueId * ValueId        // old = shared[off] op= v
    | Barrier                                          // workgroup barrier + memory fence
    | LoadImage of ValueId * Ty * int * ValueId        // typed image read (binding, coord i32 / vec2<i32>)
    | StoreImage of int * ValueId * ValueId            // typed image write (binding, coord, value)
    | If of ValueId * Block * Block                    // cond, then, else
    | Loop of Block                                    // body; uses Break/Continue
    | Break
    | Continue
    | Return
    // Keep new cases last: union tags follow declaration order.
    | MatrixTimesVector of ValueId * Ty * ValueId list * ValueId // (columns in order, weights) -> sum of column[i] * weights[i]
    | SampleCubeWithSampler of ValueId * Ty * texBinding: int * sampBinding: int * direction: ValueId
    | SubgroupShuffle of ValueId * Ty * ShuffleMode * value: ValueId * laneOrDelta: ValueId
    | SubgroupAdd of ValueId * Ty * value: ValueId
    | SubgroupMax of ValueId * Ty * value: ValueId
    | SubgroupBroadcast of ValueId * Ty * value: ValueId * lane: ValueId
    | MatrixMulAcc of ValueId * Ty * MmaPrecision * MmaShape * a: ValueId * b: ValueId * c: ValueId

and Block = { Instrs: Instr list }

type Stage =
    | Vertex
    | Fragment
    | Compute of localSize:(int * int * int)

type InputDecl  = { Index: int; Ty: Ty; Name: string }
type OutputDecl = { Index: int; Ty: Ty; Name: string }
type UniformDecl = { Set: int; Binding: int; Ty: Ty; Name: string }
type BufferDecl  = { Binding: int; ElementTy: Ty; Name: string }
type TextureDecl = { Binding: int; Name: string }

type Kernel = {
    Name:     string
    Stage:    Stage
    Inputs:   InputDecl list
    Outputs:  OutputDecl list
    Uniforms: UniformDecl list
    Buffers:  BufferDecl list
    Textures: TextureDecl list
    Body:     Block
    NextId:   ValueId           // monotonic id counter for new values
    /// Bytes of workgroup shared memory (LoadShared/StoreShared/AtomicShared).
    SharedBytes: int
}

// --- matrix products --------------------------------------------------------

/// Shape rule for MatrixTimesVector: an f32 result vector of 2..4 rows and 2..4 columns.
let internal validMatrixShape (t: Ty) (columnCount: int) : bool =
    match t with
    | Vec (F32, rows) -> rows >= 2 && rows <= 4 && columnCount >= 2 && columnCount <= 4
    | _ -> false

/// Extra value ids, and equally extra instructions, from lowering one matrix product.
/// n columns become n Extract/Compose/Mul triples and n-1 Adds: 4n-1 instructions,
/// one of which replaces the original and keeps its result id.
let private matrixExpansionExtra (columnCount: int) : int =
    if columnCount < 2 || columnCount > 4 then
        invalidArg "columnCount" (sprintf "matrix column count must be 2..4, got %d" columnCount)
    4 * columnCount - 2

/// True if any MatrixTimesVector occurs, including in nested blocks. Allocation-free.
let rec internal containsMatrixProduct (instrs: Instr list) : bool =
    match instrs with
    | [] -> false
    | Instr.MatrixTimesVector _ :: _ -> true
    | Instr.If(_, t, e) :: rest ->
        containsMatrixProduct t.Instrs || containsMatrixProduct e.Instrs || containsMatrixProduct rest
    | Instr.Loop body :: rest ->
        containsMatrixProduct body.Instrs || containsMatrixProduct rest
    | _ :: rest -> containsMatrixProduct rest

// --- texture usage ----------------------------------------------------------

/// Texture dimensionality is a property of use: a binding is a cube iff some
/// SampleCubeWithSampler names it as its texture.
module TextureOps =

    // Threads one accumulator through nested blocks, so it allocates only on a cube sample.
    let rec private collectCubes (acc: Set<int * int>) (instrs: Instr list) : Set<int * int> =
        match instrs with
        | [] -> acc
        | Instr.SampleCubeWithSampler(_, _, tb, sb, _) :: rest -> collectCubes (Set.add (tb, sb) acc) rest
        | Instr.If(_, t, e) :: rest ->
            collectCubes (collectCubes (collectCubes acc t.Instrs) e.Instrs) rest
        | Instr.Loop body :: rest -> collectCubes (collectCubes acc body.Instrs) rest
        | _ :: rest -> collectCubes acc rest

    /// Every (texture, sampler) binding pair used by a cube sample, including in nested blocks.
    let cubeSamples (k: Kernel) : Set<int * int> = collectCubes Set.empty k.Body.Instrs

    /// Texture bindings used as cubes.
    let cubeBindings (k: Kernel) : Set<int> =
        let samples = cubeSamples k
        if samples.IsEmpty then Set.empty else Set.map fst samples

// --- builder----------------------------------------------------------------

type Builder() =
    let mutable next : ValueId = 0
    let instrs = System.Collections.Generic.List<Instr>()
    member _.Fresh() = let id = next in next <- next + 1; id
    member _.Emit(i: Instr) = instrs.Add(i)
    member _.Take() =
        let b = { Instrs = List.ofSeq instrs }
        instrs.Clear(); b
    member _.NextId = next

// --- pretty-printer ---------------------------------------------------------

module Print =

    let scalarTy =
        function
        | F32 -> "f32" | I32 -> "i32" | U32 -> "u32" | Bool -> "bool"

    let rec ty =
        function
        | Scalar s   -> scalarTy s
        | Vec (s, n) -> sprintf "%s<%d>" (scalarTy s) n
        | Ptr t      -> sprintf "*%s" (ty t)

    let binOp =
        function
        | BinOp.Add -> "add"  | BinOp.Sub -> "sub"  | BinOp.Mul -> "mul"
        | BinOp.Div -> "div"  | BinOp.Rem -> "rem"
        | BinOp.And -> "and"  | BinOp.Or  -> "or"   | BinOp.Xor -> "xor"
        | BinOp.Shl -> "shl"  | BinOp.LShr-> "lshr" | BinOp.AShr-> "ashr"
        | BinOp.Eq  -> "eq"   | BinOp.Ne  -> "ne"
        | BinOp.Lt  -> "lt"   | BinOp.Le  -> "le"
        | BinOp.Gt  -> "gt"   | BinOp.Ge  -> "ge"
        | BinOp.Min -> "min"  | BinOp.Max -> "max"
        | BinOp.Dot -> "dot"
        | BinOp.Pow -> "pow"  | BinOp.Atan2 -> "atan2" | BinOp.Step -> "step"
        | BinOp.Cross -> "cross" | BinOp.Reflect -> "reflect" | BinOp.Distance -> "distance"

    let unOp =
        function
        | UnOp.Neg -> "neg" | UnOp.Not -> "not" | UnOp.Abs -> "abs"
        | UnOp.Sqrt -> "sqrt" | UnOp.Rsqrt -> "rsqrt" | UnOp.Rcp -> "rcp"
        | UnOp.Floor -> "floor" | UnOp.Ceil -> "ceil" | UnOp.Trunc -> "trunc"
        | UnOp.Sin -> "sin" | UnOp.Cos -> "cos" | UnOp.Exp2 -> "exp2" | UnOp.Log2 -> "log2"
        | UnOp.Tan -> "tan" | UnOp.Asin -> "asin" | UnOp.Acos -> "acos" | UnOp.Atan -> "atan"
        | UnOp.Fract -> "fract" | UnOp.Sign -> "sign" | UnOp.Round -> "round"
        | UnOp.BitNot -> "bitnot"
        | UnOp.FToI -> "ftoi" | UnOp.FToU -> "ftou" | UnOp.IToF -> "itof" | UnOp.UToF -> "utof"
        | UnOp.BitcastFToI -> "bitcast.ftoi" | UnOp.BitcastIToF -> "bitcast.itof"
        | UnOp.BitcastFToU -> "bitcast.ftou" | UnOp.BitcastUToF -> "bitcast.utof"
        | UnOp.Length -> "length" | UnOp.Normalize -> "normalize"
        | UnOp.UnpackHalf2x16 -> "unpack_half2x16" | UnOp.PackHalf2x16 -> "pack_half2x16"
        | UnOp.UnpackBfloat2x16 -> "unpack_bf16x2" | UnOp.UnpackInt8x4 -> "unpack_i8x4"

    let shuffleMode =
        function
        | ShuffleMode.Idx -> "idx" | ShuffleMode.Xor -> "xor"
        | ShuffleMode.Down -> "down" | ShuffleMode.Up -> "up"

    let mmaPrecision =
        function
        | MmaPrecision.F16F32 -> "f16_f32" | MmaPrecision.Bf16F32 -> "bf16_f32"
        | MmaPrecision.Int8I32 -> "i8_i32" | MmaPrecision.F32 -> "f32"

    let builtin =
        function
        | Builtin.WorkitemIdX  -> "workitem_id.x"
        | Builtin.WorkitemIdY  -> "workitem_id.y"
        | Builtin.WorkitemIdZ  -> "workitem_id.z"
        | Builtin.WorkgroupIdX -> "workgroup_id.x"
        | Builtin.WorkgroupIdY -> "workgroup_id.y"
        | Builtin.WorkgroupIdZ -> "workgroup_id.z"
        | Builtin.GlobalInvocationIdX -> "global_id.x"
        | Builtin.GlobalInvocationIdY -> "global_id.y"
        | Builtin.GlobalInvocationIdZ -> "global_id.z"
        | Builtin.NumWorkgroupsX -> "num_workgroups.x"
        | Builtin.NumWorkgroupsY -> "num_workgroups.y"
        | Builtin.NumWorkgroupsZ -> "num_workgroups.z"
        | Builtin.VertexIndex -> "vertex_index"
        | Builtin.InstanceIndex -> "instance_index"
        | Builtin.FragCoord -> "frag_coord"
        | Builtin.FrontFacing -> "front_facing"
        | Builtin.Position -> "position"
        | Builtin.FragDepth -> "frag_depth"
        | Builtin.SubgroupId -> "subgroup_id"
        | Builtin.SubgroupLocalInvocationId -> "subgroup_local_id"
        | Builtin.SubgroupSize -> "subgroup_size"

    let atomicOp =
        function
        | AAdd -> "AAdd" | AMin -> "AMin" | AMax -> "AMax"
        | AAnd -> "AAnd" | AOr -> "AOr" | AXor -> "AXor" | AXchg -> "AXchg"

    let stage =
        function
        | Vertex -> "Vertex"
        | Fragment -> "Fragment"
        | Compute (x, y, z) -> sprintf "Compute (%d, %d, %d)" x y z

    let rec constVal =
        function
#if RBT
        | CF32 f  -> Gpu.RbtCompat.formatFloat32 f + "f"
#else
        | CF32 f  -> f.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "f"
#endif
        | CI32 i  -> sprintf "%di" i
        | CU32 u  -> sprintf "%uu" u
        | CBool b -> if b then "true" else "false"
        | CVec cs -> sprintf "(%s)" (cs |> List.map constVal |> String.concat ", ")

    let rec private instr (sb: System.Text.StringBuilder) (indent: int) (i: Instr) =
        let pad = String.replicate (indent * 2) " "
        let line (s: string) = sb.Append(pad).Append(s).Append('\n') |> ignore
        match i with
        | Instr.Const(v, t, c) ->
            line (sprintf "%%%d : %s = const %s" v (ty t) (constVal c))
        | Instr.Bin(v, t, op, x, y) ->
            line (sprintf "%%%d : %s = %s %%%d %%%d" v (ty t) (binOp op) x y)
        | Instr.Un(v, t, op, x) ->
            line (sprintf "%%%d : %s = %s %%%d" v (ty t) (unOp op) x)
        | Instr.Extract(v, t, x, idx) ->
            line (sprintf "%%%d : %s = extract %%%d[%d]" v (ty t) x idx)
        | Instr.Insert(v, t, x, idx, y) ->
            line (sprintf "%%%d : %s = insert %%%d[%d] <- %%%d" v (ty t) x idx y)
        | Instr.Compose(v, t, xs) ->
            let args = xs |> List.map (sprintf "%%%d") |> String.concat ", "
            line (sprintf "%%%d : %s = compose(%s)" v (ty t) args)
        | Instr.Select(v, t, c, a, b) ->
            line (sprintf "%%%d : %s = select %%%d ? %%%d : %%%d" v (ty t) c a b)
        | Instr.AllocLocal(v, t) ->
            line (sprintf "%%%d : *%s = alloc_local" v (ty t))
        | Instr.LoadLocal(v, t, slot) ->
            line (sprintf "%%%d : %s = load_local %%%d" v (ty t) slot)
        | Instr.StoreLocal(slot, value) ->
            line (sprintf "store_local %%%d <- %%%d" slot value)
        | Instr.LoadInput(v, t, idx) ->
            line (sprintf "%%%d : %s = load input[%d]" v (ty t) idx)
        | Instr.LoadBuiltin(v, t, b) ->
            line (sprintf "%%%d : %s = builtin %s" v (ty t) (builtin b))
        | Instr.StoreOutput(idx, value) ->
            line (sprintf "store output[%d] <- %%%d" idx value)
        | Instr.StoreBuiltin(b, value) ->
            line (sprintf "store builtin %s <- %%%d" (builtin b) value)
        | Instr.LoadUniform(v, t, set, binding) ->
            line (sprintf "%%%d : %s = load uniform[%d,%d]" v (ty t) set binding)
        | Instr.LoadUniformOffset(v, t, set, binding, off) ->
            line (sprintf "%%%d : %s = load uniform[%d,%d] + %%%d" v (ty t) set binding off)
        | Instr.LoadBuffer(v, t, b, off) ->
            line (sprintf "%%%d : %s = load buf[%d] %%%d" v (ty t) b off)
        | Instr.StoreBuffer(b, off, value) ->
            line (sprintf "store buf[%d] %%%d <- %%%d" b off value)
        | Instr.SampleTexture(v, t, b, uv) ->
            line (sprintf "%%%d : %s = sample tex[%d] %%%d" v (ty t) b uv)
        | Instr.SampleTextureLod(v, t, b, uv, lod) ->
            line (sprintf "%%%d : %s = sample_lod tex[%d] %%%d %%%d" v (ty t) b uv lod)
        | Instr.SampleTextureWithSampler(v, t, tb, sb, uv) ->
            line (sprintf "%%%d : %s = sample tex[%d] smp[%d] %%%d" v (ty t) tb sb uv)
        | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, lod) ->
            line (sprintf "%%%d : %s = sample_lod tex[%d] smp[%d] %%%d %%%d" v (ty t) tb sb uv lod)
        | Instr.TexelFetch(v, t, b, coord, lod) ->
            line (sprintf "%%%d : %s = texel_fetch tex[%d] %%%d %%%d" v (ty t) b coord lod)
        | Instr.TextureSize(v, t, b, lod) ->
            line (sprintf "%%%d : %s = tex_size tex[%d] %%%d" v (ty t) b lod)
        | Instr.Dfdx(v, t, x) ->
            line (sprintf "%%%d : %s = dfdx %%%d" v (ty t) x)
        | Instr.Dfdy(v, t, x) ->
            line (sprintf "%%%d : %s = dfdy %%%d" v (ty t) x)
        | Instr.Discard ->
            line "discard"
        | Instr.LoadShared(v, t, off) ->
            line (sprintf "%%%d : %s = load shared %%%d" v (ty t) off)
        | Instr.StoreShared(off, value) ->
            line (sprintf "store shared %%%d <- %%%d" off value)
        | Instr.AtomicBuffer(v, t, op, b, off, x) ->
            line (sprintf "%%%d : %s = atomic.%s buf[%d] %%%d %%%d" v (ty t) (atomicOp op) b off x)
        | Instr.AtomicShared(v, t, op, off, x) ->
            line (sprintf "%%%d : %s = atomic.%s shared %%%d %%%d" v (ty t) (atomicOp op) off x)
        | Instr.Barrier -> line "barrier"
        | Instr.LoadImage(v, t, b, c) ->
            line (sprintf "%%%d : %s = load image[%d] %%%d" v (ty t) b c)
        | Instr.StoreImage(b, c, value) ->
            line (sprintf "store image[%d] %%%d <- %%%d" b c value)
        | Instr.If(c, t, e) ->
            line (sprintf "if %%%d {" c)
            for ins in t.Instrs do instr sb (indent + 1) ins
            line "} else {"
            for ins in e.Instrs do instr sb (indent + 1) ins
            line "}"
        | Instr.Loop body ->
            line "loop {"
            for ins in body.Instrs do instr sb (indent + 1) ins
            line "}"
        | Instr.Return  -> line "ret"
        | Instr.Break   -> line "break"
        | Instr.Continue-> line "continue"
        | Instr.MatrixTimesVector(v, t, columns, weights) ->
            let args = columns |> List.map (sprintf "%%%d") |> String.concat ", "
            line (sprintf "%%%d : %s = matrix_times_vector [%s] %%%d" v (ty t) args weights)
        | Instr.SampleCubeWithSampler(v, t, tb, sb, direction) ->
            line (sprintf "%%%d : %s = sample_cube tex[%d] smp[%d] %%%d" v (ty t) tb sb direction)
        | Instr.SubgroupShuffle(v, t, mode, x, lane) ->
            line (sprintf "%%%d : %s = subgroup_shuffle.%s %%%d %%%d" v (ty t) (shuffleMode mode) x lane)
        | Instr.SubgroupAdd(v, t, x) ->
            line (sprintf "%%%d : %s = subgroup_add %%%d" v (ty t) x)
        | Instr.SubgroupMax(v, t, x) ->
            line (sprintf "%%%d : %s = subgroup_max %%%d" v (ty t) x)
        | Instr.SubgroupBroadcast(v, t, x, lane) ->
            line (sprintf "%%%d : %s = subgroup_broadcast %%%d %%%d" v (ty t) x lane)
        | Instr.MatrixMulAcc(v, t, prec, shape, a, b, c) ->
            line (sprintf "%%%d : %s = mma.%s<%dx%dx%d> %%%d, %%%d, %%%d" v (ty t) (mmaPrecision prec) shape.M shape.N shape.K a b c)

    let kernel (k: Kernel) : string =
        let sb = System.Text.StringBuilder()
        let stageStr =
            match k.Stage with
            | Vertex             -> "vertex"
            | Fragment           -> "fragment"
            | Compute (x,y,z)    -> sprintf "compute<%d,%d,%d>" x y z
        let appendLine (s: string) = sb.Append(s).Append('\n') |> ignore
        appendLine (sprintf "kernel %s : %s {" k.Name stageStr)
        for inp in k.Inputs do
            appendLine (sprintf "  input %s @ %d : %s" inp.Name inp.Index (ty inp.Ty))
        for outp in k.Outputs do
            appendLine (sprintf "  output %s @ %d : %s" outp.Name outp.Index (ty outp.Ty))
        for u in k.Uniforms do
            appendLine (sprintf "  uniform %s @ (%d,%d) : %s" u.Name u.Set u.Binding (ty u.Ty))
        for buf in k.Buffers do
            appendLine (sprintf "  buffer %s @ %d : *%s" buf.Name buf.Binding (ty buf.ElementTy))
        for tex in k.Textures do
            appendLine (sprintf "  texture %s @ %d" tex.Name tex.Binding)
        for i in k.Body.Instrs do
            instr sb 1 i
        appendLine "}"
        sb.ToString()

// --- validator --------------------------------------------------------------

module Validate =

    /// Check invariants: every SSA value is defined before use, no redefinitions,
    /// referenced bindings/slots exist, locals target AllocLocal, stage-specific
    /// builtins/ops match the kernel stage, and Break/Continue appear inside a Loop.
    /// Kernels containing MatrixTimesVector or SampleCubeWithSampler are additionally
    /// held to block scoping and to ids in 0..NextId-1. Matrix kernels must also leave
    /// enough ids to expand every product; Lower.matrixProducts relies on all three.
    /// A texture binding sampled as a cube anywhere may not be used by any 2D operation.
    let kernel (k: Kernel) : Result<unit, string> =
        let bufBindings = k.Buffers |> List.map (fun b -> b.Binding) |> Set.ofList
        let imgBindings = k.Textures |> List.map (fun b -> b.Binding) |> Set.ofList
        let uniBindings = k.Uniforms |> List.map (fun u -> u.Set, u.Binding) |> Set.ofList
        let inputSlots = k.Inputs |> List.map (fun d -> d.Index) |> Set.ofList
        let outputSlots = k.Outputs |> List.map (fun d -> d.Index) |> Set.ofList
        let cubes = TextureOps.cubeBindings k
        let strictSsa = not cubes.IsEmpty || containsMatrixProduct k.Body.Instrs
        // Every definition so far with its type (Ptr for local slots). Entries are
        // never removed, so ids stay unique across sibling blocks.
        let defined = System.Collections.Generic.Dictionary<ValueId, Ty>()
        let locals = System.Collections.Generic.HashSet<ValueId>()
        // Block scoping; both stay empty unless strictSsa.
        let inScope = System.Collections.Generic.Stack<ValueId>()
        let expired = System.Collections.Generic.HashSet<ValueId>()
        // NextId after lowering the matrix products seen so far; int64 so it cannot wrap.
        let mutable loweredNextId = int64 k.NextId
        let mutable err = None
        let fail msg =
            if err.IsNone then err <- Some msg
        let checkScope v =
            if expired.Contains v then
                fail (sprintf "use of %%%d outside its defining block" v)
        let useVal v =
            if not (defined.ContainsKey v) then
                fail (sprintf "use of undefined %%%d" v)
            checkScope v
        let define v t =
            if strictSsa && (v < 0 || v >= k.NextId) then
                fail (sprintf "id %%%d is outside 0..NextId-1 (NextId = %d)" v k.NextId)
            if defined.ContainsKey v then
                fail (sprintf "redefinition of %%%d" v)
            else
                defined.[v] <- t
                if strictSsa then inScope.Push v
        let checkOperandTy role expected v =
            useVal v
            match defined.TryGetValue v with
            | true, actual when actual <> expected ->
                fail (sprintf "%s %%%d has type %s, expected %s" role v (Print.ty actual) (Print.ty expected))
            | _ -> ()
        let checkBuffer b =
            if not (Set.contains b bufBindings) then
                fail (sprintf "unknown buffer binding %d" b)
        // Every caller is a 2D operation; cube samples go through checkCube.
        let checkImage b =
            if not (Set.contains b imgBindings) then
                fail (sprintf "unknown image/texture binding %d" b)
            if Set.contains b cubes then
                fail (sprintf "texture binding %d is used as both cube and 2D" b)
        let checkSampler2D sb =
            if Set.contains sb cubes then
                fail (sprintf "sampler binding %d is a cube texture" sb)
        let checkCube tb sb =
            if tb < 0 || sb < 0 then
                fail (sprintf "negative cube binding (texture %d, sampler %d)" tb sb)
            if tb = sb then
                fail (sprintf "cube texture and sampler share binding %d" tb)
            if not (Set.contains tb imgBindings) then
                fail (sprintf "unknown cube texture binding %d" tb)
            if Set.contains sb imgBindings then
                fail (sprintf "cube sampler binding %d is a declared texture" sb)
            let checkFree role b =
                if Set.contains (0, b) uniBindings then
                    fail (sprintf "cube %s binding %d collides with a set 0 uniform" role b)
                if Set.contains b bufBindings then
                    fail (sprintf "cube %s binding %d collides with a buffer" role b)
            checkFree "texture" tb
            checkFree "sampler" sb
        let checkUniform s b =
            if not (Set.contains (s, b) uniBindings) then
                fail (sprintf "unknown uniform binding (%d,%d)" s b)
        let checkInput idx =
            if not (Set.contains idx inputSlots) then
                fail (sprintf "unknown input slot %d" idx)
        let checkOutput idx =
            if not (Set.contains idx outputSlots) then
                fail (sprintf "unknown output slot %d" idx)
        let checkLocal slot =
            if not (locals.Contains slot) then
                fail (sprintf "%%%d is not a local slot (AllocLocal)" slot)
            checkScope slot
        let checkLoadBuiltin (btn: Builtin) =
            match k.Stage, btn with
            | Vertex, (Builtin.VertexIndex | Builtin.InstanceIndex) -> ()
            | Fragment, (Builtin.FragCoord | Builtin.FrontFacing) -> ()
            | Compute _, (Builtin.WorkitemIdX | Builtin.WorkitemIdY | Builtin.WorkitemIdZ
                        | Builtin.WorkgroupIdX | Builtin.WorkgroupIdY | Builtin.WorkgroupIdZ
                        | Builtin.GlobalInvocationIdX | Builtin.GlobalInvocationIdY | Builtin.GlobalInvocationIdZ
                        | Builtin.NumWorkgroupsX | Builtin.NumWorkgroupsY | Builtin.NumWorkgroupsZ
                        | Builtin.SubgroupId | Builtin.SubgroupLocalInvocationId | Builtin.SubgroupSize) -> ()
            | _, Builtin.Position -> fail "Position builtin is write-only (use StoreBuiltin)"
            | _, Builtin.FragDepth -> fail "FragDepth builtin is write-only (use StoreBuiltin)"
            | st, b -> fail (sprintf "builtin %s is not valid for stage %s" (Print.builtin b) (Print.stage st))
        let checkStoreBuiltin (btn: Builtin) =
            match k.Stage, btn with
            | Vertex, Builtin.Position -> ()
            | Fragment, Builtin.FragDepth -> ()
            | st, b -> fail (sprintf "cannot store builtin %s in stage %s" (Print.builtin b) (Print.stage st))
        let rec block (loopDepth: int) (b: Block) =
            for i in b.Instrs do
                if err.IsSome then () else
                match i with
                | Instr.AllocLocal(v, t) ->
                    define v (Ptr t)
                    locals.Add v |> ignore
                | Instr.LoadLocal(v, t, slot) ->
                    checkLocal slot; define v t
                | Instr.StoreLocal(slot, value) ->
                    checkLocal slot; useVal value
                | Instr.LoadShared(v, t, off)      -> useVal off; define v t
                | Instr.StoreShared(off, value)    -> useVal off; useVal value
                | Instr.AtomicBuffer(v, t, _, b, off, x) -> checkBuffer b; useVal off; useVal x; define v t
                | Instr.AtomicShared(v, t, _, off, x) -> useVal off; useVal x; define v t
                | Instr.Barrier                    -> ()
                | Instr.LoadImage(v, t, b, c)      -> checkImage b; useVal c; define v t
                | Instr.StoreImage(b, c, value)    -> checkImage b; useVal c; useVal value
                | Instr.Const(v, t, _)             -> define v t
                | Instr.Bin(v, t, _, x, y)         -> useVal x; useVal y; define v t
                | Instr.Un(v, t, _, x)             -> useVal x; define v t
                | Instr.LoadBuiltin(v, t, btn)     -> checkLoadBuiltin btn; define v t
                | Instr.StoreBuiltin(btn, value)   -> checkStoreBuiltin btn; useVal value
                | Instr.LoadBuffer(v, t, b, off)   -> checkBuffer b; useVal off; define v t
                | Instr.StoreBuffer(b, off, value) -> checkBuffer b; useVal off; useVal value
                | Instr.LoadInput(v, t, idx)       -> checkInput idx; define v t
                | Instr.StoreOutput(idx, v)        -> checkOutput idx; useVal v
                | Instr.LoadUniform(v, t, s, b)    -> checkUniform s b; define v t
                | Instr.LoadUniformOffset(v, t, s, b, off) -> checkUniform s b; useVal off; define v t
                | Instr.Compose(v, t, vs)          -> for u in vs do useVal u
                                                      define v t
                | Instr.Extract(v, t, x, _)        -> useVal x; define v t
                | Instr.Insert(v, t, x, _, y)      -> useVal x; useVal y; define v t
                | Instr.Select(v, t, c, x, y)      -> useVal c; useVal x; useVal y; define v t
                | Instr.SampleTexture(v, t, b, uv) -> checkImage b; useVal uv; define v t
                | Instr.SampleTextureLod(v, t, b, uv, lod) -> checkImage b; useVal uv; useVal lod; define v t
                | Instr.SampleTextureWithSampler(v, t, tb, sb, uv) -> checkImage tb; checkSampler2D sb; useVal uv; define v t
                | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, lod) -> checkImage tb; checkSampler2D sb; useVal uv; useVal lod; define v t
                | Instr.TexelFetch(v, t, b, c, lod) -> checkImage b; useVal c; useVal lod; define v t
                | Instr.TextureSize(v, t, b, lod)  -> checkImage b; useVal lod; define v t
                | Instr.Dfdx(v, t, x) ->
                    if k.Stage <> Fragment then fail "Dfdx is only valid in Fragment stage"
                    useVal x; define v t
                | Instr.Dfdy(v, t, x) ->
                    if k.Stage <> Fragment then fail "Dfdy is only valid in Fragment stage"
                    useVal x; define v t
                | Instr.Discard ->
                    if k.Stage <> Fragment then fail "Discard is only valid in Fragment stage"
                | Instr.If(c, t, e)                -> useVal c; nested loopDepth t; nested loopDepth e
                | Instr.Loop body                  -> nested (loopDepth + 1) body
                | Instr.Break ->
                    if loopDepth <= 0 then fail "Break outside of Loop"
                | Instr.Continue ->
                    if loopDepth <= 0 then fail "Continue outside of Loop"
                | Instr.Return                     -> ()
                | Instr.MatrixTimesVector(v, t, columns, weights) ->
                    let count = List.length columns
                    if validMatrixShape t count then
                        for c in columns do checkOperandTy "matrix column" t c
                        checkOperandTy "matrix weights" (Vec (F32, count)) weights
                        loweredNextId <- loweredNextId + int64 (matrixExpansionExtra count)
                        if loweredNextId > int64 System.Int32.MaxValue then
                            fail (sprintf "matrix lowering exhausts value ids (NextId = %d)" k.NextId)
                    else
                        fail (sprintf "invalid matrix product shape: result %s with %d columns" (Print.ty t) count)
                    define v t
                | Instr.SampleCubeWithSampler(v, t, tb, sb, direction) ->
                    if k.Stage <> Fragment then fail "SampleCubeWithSampler is only valid in Fragment stage"
                    if t <> Vec (F32, 4) then
                        fail (sprintf "cube sample result has type %s, expected f32<4>" (Print.ty t))
                    checkCube tb sb
                    checkOperandTy "cube direction" (Vec (F32, 3)) direction
                    define v t
                | Instr.SubgroupShuffle(v, t, _, x, lane) ->
                    match k.Stage with Compute _ -> () | _ -> fail "SubgroupShuffle is only valid in Compute stage"
                    useVal x; useVal lane; define v t
                | Instr.SubgroupAdd(v, t, x) ->
                    match k.Stage with Compute _ -> () | _ -> fail "SubgroupAdd is only valid in Compute stage"
                    useVal x; define v t
                | Instr.SubgroupMax(v, t, x) ->
                    match k.Stage with Compute _ -> () | _ -> fail "SubgroupMax is only valid in Compute stage"
                    useVal x; define v t
                | Instr.SubgroupBroadcast(v, t, x, lane) ->
                    match k.Stage with Compute _ -> () | _ -> fail "SubgroupBroadcast is only valid in Compute stage"
                    useVal x; useVal lane; define v t
                | Instr.MatrixMulAcc(v, t, _, shape, a, b, c) ->
                    match k.Stage with Compute _ -> () | _ -> fail "MatrixMulAcc is only valid in Compute stage"
                    if shape.M <= 0 || shape.N <= 0 || shape.K <= 0 then
                        fail (sprintf "invalid MatrixMulAcc shape %dx%dx%d" shape.M shape.N shape.K)
                    useVal a; useVal b; useVal c; define v t
        and nested (loopDepth: int) (b: Block) =
            let outer = inScope.Count
            block loopDepth b
            while inScope.Count > outer do
                expired.Add(inScope.Pop()) |> ignore
        match k.Stage with
        | Compute (x, y, z) when x <= 0 || y <= 0 || z <= 0 ->
            fail (sprintf "invalid compute localSize (%d,%d,%d)" x y z)
        | _ -> ()
        for b in cubes do
            let declarations = k.Textures |> List.filter (fun d -> d.Binding = b) |> List.length
            if declarations > 1 then
                fail (sprintf "cube texture binding %d is declared %d times" b declarations)
        if err.IsNone then
            block 0 k.Body
        match err with Some msg -> Error msg | None -> Ok ()

// --- optimization passes ----------------------------------------------------

module Optimize =

    /// Rename the operands (not the results) of an instruction, recursively.
    let rec mapInstr (f: ValueId -> ValueId) (i: Instr) : Instr =
        let blk (b: Block) = { Instrs = b.Instrs |> List.map (mapInstr f) }
        match i with
        | Instr.Const _ | Instr.LoadBuiltin _ | Instr.LoadInput _ | Instr.LoadUniform _
        | Instr.AllocLocal _ | Instr.Discard
        | Instr.Barrier | Instr.Break | Instr.Continue | Instr.Return -> i
        | Instr.LoadLocal(v, t, slot) -> Instr.LoadLocal(v, t, f slot)
        | Instr.StoreLocal(slot, x) -> Instr.StoreLocal(f slot, f x)
        | Instr.StoreBuiltin(btn, x) -> Instr.StoreBuiltin(btn, f x)
        | Instr.LoadUniformOffset(v, t, s, b, off) -> Instr.LoadUniformOffset(v, t, s, b, f off)
        | Instr.Bin(v, t, op, a, b) -> Instr.Bin(v, t, op, f a, f b)
        | Instr.Un(v, t, op, a) -> Instr.Un(v, t, op, f a)
        | Instr.Extract(v, t, a, n) -> Instr.Extract(v, t, f a, n)
        | Instr.Insert(v, t, a, n, x) -> Instr.Insert(v, t, f a, n, f x)
        | Instr.Compose(v, t, xs) -> Instr.Compose(v, t, List.map f xs)
        | Instr.Select(v, t, c, a, b) -> Instr.Select(v, t, f c, f a, f b)
        | Instr.StoreOutput(n, v) -> Instr.StoreOutput(n, f v)
        | Instr.LoadBuffer(v, t, b, off) -> Instr.LoadBuffer(v, t, b, f off)
        | Instr.StoreBuffer(b, off, x) -> Instr.StoreBuffer(b, f off, f x)
        | Instr.SampleTexture(v, t, b, uv) -> Instr.SampleTexture(v, t, b, f uv)
        | Instr.SampleTextureLod(v, t, b, uv, lod) -> Instr.SampleTextureLod(v, t, b, f uv, f lod)
        | Instr.SampleTextureWithSampler(v, t, tb, sb, uv) -> Instr.SampleTextureWithSampler(v, t, tb, sb, f uv)
        | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, lod) -> Instr.SampleTextureLodWithSampler(v, t, tb, sb, f uv, f lod)
        | Instr.TexelFetch(v, t, b, c, lod) -> Instr.TexelFetch(v, t, b, f c, f lod)
        | Instr.TextureSize(v, t, b, lod) -> Instr.TextureSize(v, t, b, f lod)
        | Instr.Dfdx(v, t, x) -> Instr.Dfdx(v, t, f x)
        | Instr.Dfdy(v, t, x) -> Instr.Dfdy(v, t, f x)
        | Instr.LoadShared(v, t, off) -> Instr.LoadShared(v, t, f off)
        | Instr.StoreShared(off, x) -> Instr.StoreShared(f off, f x)
        | Instr.AtomicBuffer(v, t, op, b, off, x) -> Instr.AtomicBuffer(v, t, op, b, f off, f x)
        | Instr.AtomicShared(v, t, op, off, x) -> Instr.AtomicShared(v, t, op, f off, f x)
        | Instr.LoadImage(v, t, b, c) -> Instr.LoadImage(v, t, b, f c)
        | Instr.StoreImage(b, c, x) -> Instr.StoreImage(b, f c, f x)
        | Instr.If(c, t, e) -> Instr.If(f c, blk t, blk e)
        | Instr.Loop body -> Instr.Loop (blk body)
        | Instr.MatrixTimesVector(v, t, columns, weights) ->
            Instr.MatrixTimesVector(v, t, List.map f columns, f weights)
        | Instr.SampleCubeWithSampler(v, t, tb, sb, direction) -> Instr.SampleCubeWithSampler(v, t, tb, sb, f direction)
        | Instr.SubgroupShuffle(v, t, mode, x, lane) -> Instr.SubgroupShuffle(v, t, mode, f x, f lane)
        | Instr.SubgroupAdd(v, t, x) -> Instr.SubgroupAdd(v, t, f x)
        | Instr.SubgroupMax(v, t, x) -> Instr.SubgroupMax(v, t, f x)
        | Instr.SubgroupBroadcast(v, t, x, lane) -> Instr.SubgroupBroadcast(v, t, f x, f lane)
        | Instr.MatrixMulAcc(v, t, prec, shape, a, b, c) -> Instr.MatrixMulAcc(v, t, prec, shape, f a, f b, f c)

    let cse (k: Kernel) : Kernel =
        let canonical = System.Collections.Generic.Dictionary<string, ValueId>()
        let remap     = System.Collections.Generic.Dictionary<ValueId, ValueId>()
        let mapV v =
            match remap.TryGetValue v with
            | true, m -> m
            | _ -> v
        let out = System.Collections.Generic.List<Instr>()
        let tryDedup (key: string) (v: ValueId) (emit: unit -> Instr) =
            match canonical.TryGetValue key with
            | true, existing -> remap.[v] <- existing
            | _ ->
                canonical.[key] <- v
                out.Add(emit ())
        for i in k.Body.Instrs do
            match i with
            | Instr.Const(v, t, c) ->
                tryDedup (sprintf "const|%s|%s" (Print.ty t) (Print.constVal c)) v (fun () -> i)
            | Instr.LoadBuiltin(v, t, btn) ->
                tryDedup (sprintf "builtin|%s|%s" (Print.ty t) (Print.builtin btn)) v (fun () -> i)
            | Instr.Bin(v, t, op, a, b) ->
                let a' = mapV a
                let b' = mapV b
                tryDedup (sprintf "bin|%s|%s|%d|%d" (Print.ty t) (Print.binOp op) a' b') v
                    (fun () -> Instr.Bin(v, t, op, a', b'))
            | Instr.Un(v, t, op, x) ->
                let x' = mapV x
                tryDedup (sprintf "un|%s|%s|%d" (Print.ty t) (Print.unOp op) x') v
                    (fun () -> Instr.Un(v, t, op, x'))
            | Instr.MatrixTimesVector(v, t, columns, weights) ->
                let columns' = List.map mapV columns
                let weights' = mapV weights
                let columnKey = columns' |> List.map string |> String.concat ","
                tryDedup (sprintf "matvec|%s|%s|%d" (Print.ty t) columnKey weights') v
                    (fun () -> Instr.MatrixTimesVector(v, t, columns', weights'))
            | Instr.LoadBuffer(v, t, binding, off) ->
                out.Add(Instr.LoadBuffer(v, t, binding, mapV off))
            | Instr.StoreBuffer(binding, off, value) ->
                out.Add(Instr.StoreBuffer(binding, mapV off, mapV value))
            | Instr.LoadInput(v, _, _)
            | Instr.LoadUniform(v, _, _, _)
            | Instr.AllocLocal(v, _)
            | Instr.LoadLocal(v, _, _)
            | Instr.LoadUniformOffset(v, _, _, _, _)
            | Instr.SampleTexture(v, _, _, _)
            | Instr.SampleTextureLod(v, _, _, _, _)
            | Instr.SampleTextureWithSampler(v, _, _, _, _)
            | Instr.SampleTextureLodWithSampler(v, _, _, _, _, _)
            | Instr.SampleCubeWithSampler(v, _, _, _, _)
            | Instr.SubgroupShuffle(v, _, _, _, _)
            | Instr.SubgroupAdd(v, _, _)
            | Instr.SubgroupMax(v, _, _)
            | Instr.SubgroupBroadcast(v, _, _, _)
            | Instr.MatrixMulAcc(v, _, _, _, _, _, _)
            | Instr.TexelFetch(v, _, _, _, _)
            | Instr.TextureSize(v, _, _, _)
            | Instr.Dfdx(v, _, _)
            | Instr.Dfdy(v, _, _) ->
                out.Add(mapInstr mapV i)
                canonical.[sprintf "v%d" v] <- v
            | Instr.StoreOutput(slot, v) ->
                out.Add(Instr.StoreOutput(slot, mapV v))
            | Instr.Return | Instr.Break | Instr.Continue | Instr.Discard ->
                out.Add(i)
            | other ->
                out.Add(mapInstr mapV other)
        { k with Body = { Instrs = List.ofSeq out } }

// --- lowering ---------------------------------------------------------------

module Lower =

    /// Extra value ids, and equally extra instructions, that matrixProducts adds for
    /// one MatrixTimesVector. Raises ArgumentException unless columnCount is 2..4.
    let matrixProductExtraIds (columnCount: int) : int = matrixExpansionExtra columnCount

    /// Expand every MatrixTimesVector into Extract/Compose/Mul/Add at its site.
    /// Returns the same kernel object, without allocating, if there are none.
    /// Raises ArgumentException if a kernel that needs lowering is invalid, which
    /// includes having too few value ids left for the expansion.
    let matrixProducts (k: Kernel) : Kernel =
        if not (containsMatrixProduct k.Body.Instrs) then k
        else
            match Validate.kernel k with
            | Error msg -> invalidArg "k" msg
            | Ok () ->
                let mutable next = k.NextId
                // Cannot overflow: Validate.kernel checked the total expansion.
                let fresh () =
                    let id = next
                    next <- id + 1
                    id
                let rec block (b: Block) : Block =
                    if not (containsMatrixProduct b.Instrs) then b
                    else
                        let out = System.Collections.Generic.List<Instr>()
                        for i in b.Instrs do
                            match i with
                            | Instr.MatrixTimesVector(v, (Vec (_, rows) as t), columns, weights) ->
                                let last = List.length columns - 1
                                let mutable index = 0
                                let mutable sum = v // replaced by the first product
                                for column in columns do
                                    let weight = fresh ()
                                    out.Add(Instr.Extract(weight, Scalar F32, weights, index))
                                    let splat = fresh ()
                                    out.Add(Instr.Compose(splat, t, List.init rows (fun _ -> weight)))
                                    let product = fresh ()
                                    out.Add(Instr.Bin(product, t, BinOp.Mul, column, splat))
                                    if index = 0 then
                                        sum <- product
                                    else
                                        // The final add keeps the original result id.
                                        let total = if index = last then v else fresh ()
                                        out.Add(Instr.Bin(total, t, BinOp.Add, sum, product))
                                        sum <- total
                                    index <- index + 1
                            | Instr.If(c, t, e) ->
                                let t' = block t
                                let e' = block e
                                out.Add(Instr.If(c, t', e'))
                            | Instr.Loop body -> out.Add(Instr.Loop (block body))
                            | other -> out.Add other
                        { Instrs = List.ofSeq out }
                let body = block k.Body
                { k with Body = body; NextId = next }

// --- interpreter------------------------------------------------------------

module Interp =

    /// Tagged runtime scalar. Vec/Ptr are added when a kernel needs them.
    type Value =
        | VI32  of int32
        | VU32  of uint32
        | VF32  of float32
        | VBool of bool

    type Env = {
        Buffers:    System.Collections.Generic.Dictionary<int, byte []>
        Workitem:   int * int * int
        Workgroup:  int * int * int
        LocalSize:  int * int * int
        Values:     System.Collections.Generic.Dictionary<ValueId, Value>
        Shared:     byte []
    }

    let private valStr = function
        | VI32 v -> sprintf "VI32 %d" v
        | VU32 v -> sprintf "VU32 %u" v
#if RBT
        | VF32 v -> "VF32 " + Gpu.RbtCompat.formatFloat32 v
#else
        | VF32 v -> "VF32 " + v.ToString("R", System.Globalization.CultureInfo.InvariantCulture)
#endif
        | VBool b -> if b then "VBool true" else "VBool false"

    let private asI32 = function VI32 v -> v | v -> failwithf "expected i32, got %s" (valStr v)
    let private asU32 = function VU32 v -> v | VI32 v -> uint32 v | v -> failwithf "expected u32, got %s" (valStr v)
    let private asBool = function VBool b -> b | v -> failwithf "expected bool, got %s" (valStr v)

    let private constVal =
        function
        | CI32  i -> VI32  i
        | CU32  u -> VU32  u
        | CF32  f -> VF32  f
        | CBool b -> VBool b
        | CVec _  -> failwith "vec const not yet handled in interp"

    let private binOpI32 op (a: int32) (b: int32) : Value =
        match op with
        | BinOp.Div when b = 0 -> failwith "interp: integer division by zero is undefined"
        | BinOp.Rem when b = 0 -> failwith "interp: integer division by zero is undefined"
        | BinOp.Div -> VI32 (if a = System.Int32.MinValue && b = -1 then a else a / b)
        | BinOp.Rem -> VI32 (if b = -1 then 0 else a % b)
        | BinOp.Add -> VI32 (a + b)
        | BinOp.Sub -> VI32 (a - b)
        | BinOp.Mul -> VI32 (a * b)
        | BinOp.And -> VI32 (a &&& b)
        | BinOp.Or  -> VI32 (a ||| b)
        | BinOp.Xor -> VI32 (a ^^^ b)
        | BinOp.Shl -> VI32 (a <<< int b)
        | BinOp.AShr-> VI32 (a >>> int b)
        | BinOp.LShr-> VI32 (int32 (uint32 a >>> int b))
        | BinOp.Eq  -> VBool (a = b)
        | BinOp.Ne  -> VBool (a <> b)
        | BinOp.Lt  -> VBool (a < b)
        | BinOp.Le  -> VBool (a <= b)
        | BinOp.Gt  -> VBool (a > b)
        | BinOp.Ge  -> VBool (a >= b)
        | BinOp.Min -> VI32 (min a b)
        | BinOp.Max -> VI32 (max a b)
        | _         -> failwithf "binOpI32: %s unsupported" (Print.binOp op)

    let private binOpF32 op (a: float32) (b: float32) : Value =
        match op with
        | BinOp.Add -> VF32 (a + b)
        | BinOp.Sub -> VF32 (a - b)
        | BinOp.Mul -> VF32 (a * b)
        | BinOp.Div -> VF32 (a / b)
        | BinOp.Eq  -> VBool (a = b)
        | BinOp.Ne  -> VBool (a <> b)
        | BinOp.Lt  -> VBool (a < b)
        | BinOp.Le  -> VBool (a <= b)
        | BinOp.Gt  -> VBool (a > b)
        | BinOp.Ge  -> VBool (a >= b)
#if RBT
        | BinOp.Min -> VF32 (Gpu.RbtCompat.singleMinNumber a b)
        | BinOp.Max -> VF32 (Gpu.RbtCompat.singleMaxNumber a b)
#else
        | BinOp.Min -> VF32 (System.Single.MinNumber(a, b))
        | BinOp.Max -> VF32 (System.Single.MaxNumber(a, b))
#endif
        | _         -> failwithf "binOpF32: %s unsupported" (Print.binOp op)

    let private asF32 = function VF32 v -> v | VI32 v -> float32 v | v -> failwithf "expected f32, got %s" (valStr v)

    let private binOpU32 op (a: uint32) (b: uint32) : Value =
        match op with
        | BinOp.Div when b = 0u -> failwith "interp: integer division by zero is undefined"
        | BinOp.Rem when b = 0u -> failwith "interp: integer division by zero is undefined"
        | BinOp.Div -> VU32 (a / b)
        | BinOp.Rem -> VU32 (a % b)
        | BinOp.Add -> VU32 (a + b)
        | BinOp.Sub -> VU32 (a - b)
        | BinOp.Mul -> VU32 (a * b)
        | BinOp.And -> VU32 (a &&& b)
        | BinOp.Or  -> VU32 (a ||| b)
        | BinOp.Xor -> VU32 (a ^^^ b)
        | BinOp.Shl -> VU32 (a <<< int b)
        | BinOp.LShr-> VU32 (a >>> int b)
        | BinOp.AShr-> VU32 (uint32 (int32 a >>> int b))
        | BinOp.Eq  -> VBool (a = b)
        | BinOp.Ne  -> VBool (a <> b)
        | BinOp.Lt  -> VBool (a < b)
        | BinOp.Le  -> VBool (a <= b)
        | BinOp.Gt  -> VBool (a > b)
        | BinOp.Ge  -> VBool (a >= b)
        | BinOp.Min -> VU32 (min a b)
        | BinOp.Max -> VU32 (max a b)
        | _         -> failwithf "binOpU32: %s unsupported" (Print.binOp op)

    let private bin (ty: Ty) (op: BinOp) (a: Value) (b: Value) : Value =
        match ty with
        | Scalar I32 -> binOpI32 op (asI32 a) (asI32 b)
        | Scalar U32 -> binOpU32 op (asU32 a) (asU32 b)
        | Scalar F32 -> binOpF32 op (asF32 a) (asF32 b)
        | Scalar Bool ->
            match a with
            | VI32 x -> binOpI32 op x (asI32 b)
            | VU32 x -> binOpU32 op x (asU32 b)
            | VF32 x -> binOpF32 op x (asF32 b)
            | VBool x ->
                let y = asBool b
                match op with
                | BinOp.And -> VBool (x && y)
                | BinOp.Or  -> VBool (x || y)
                | BinOp.Xor -> VBool (x <> y)
                | BinOp.Eq  -> VBool (x = y)
                | BinOp.Ne  -> VBool (x <> y)
                | _ -> failwithf "binOpBool: %s unsupported" (Print.binOp op)
        | _ -> failwithf "bin: ty %s unsupported" (Print.ty ty)

    let private builtinVal (env: Env) (b: Builtin) : Value =
        let (lx, ly, lz) = env.LocalSize
        let (wx, wy, wz) = env.Workgroup
        let (ix, iy, iz) = env.Workitem
        match b with
        | Builtin.WorkitemIdX -> VI32 (int32 ix)
        | Builtin.WorkitemIdY -> VI32 (int32 iy)
        | Builtin.WorkitemIdZ -> VI32 (int32 iz)
        | Builtin.WorkgroupIdX -> VI32 (int32 wx)
        | Builtin.WorkgroupIdY -> VI32 (int32 wy)
        | Builtin.WorkgroupIdZ -> VI32 (int32 wz)
        | Builtin.GlobalInvocationIdX -> VI32 (int32 (wx * lx + ix))
        | Builtin.GlobalInvocationIdY -> VI32 (int32 (wy * ly + iy))
        | Builtin.GlobalInvocationIdZ -> VI32 (int32 (wz * lz + iz))
        | other -> failwithf "interp: builtin %s not supported in compute interpreter" (Print.builtin other)

    let private readScalar (ty: Ty) (buf: byte []) (off: int) : Value =
        match ty with
#if RBT
        | Scalar I32 -> VI32 (Gpu.RbtCompat.readI32LE buf off)
        | Scalar U32 -> VU32 (Gpu.RbtCompat.readU32LE buf off)
        | Scalar F32 -> VF32 (Gpu.RbtCompat.readF32LE buf off)
#else
        | Scalar I32 -> VI32 (System.BitConverter.ToInt32(buf, off))
        | Scalar U32 -> VU32 (System.BitConverter.ToUInt32(buf, off))
        | Scalar F32 -> VF32 (System.BitConverter.ToSingle(buf, off))
#endif
        | _ -> failwithf "readScalar: ty %s unsupported" (Print.ty ty)

    let private writeScalar (buf: byte []) (off: int) (v: Value) =
        match v with
#if RBT
        | VI32 i -> Gpu.RbtCompat.writeI32LE buf off i
        | VU32 u -> Gpu.RbtCompat.writeU32LE buf off u
        | VF32 f -> Gpu.RbtCompat.writeF32LE buf off f
        | VBool b -> Gpu.RbtCompat.writeI32LE buf off (if b then 1 else 0)
#else
        | VI32 i -> System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(System.Span<byte>(buf, off, 4), i)
        | VU32 u -> System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(System.Span<byte>(buf, off, 4), u)
        | VF32 f -> System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(System.Span<byte>(buf, off, 4), f)
        | VBool b -> System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(System.Span<byte>(buf, off, 4), if b then 1 else 0)
#endif

    let private atomic (t: Ty) (op: AtomicOp) (buf: byte []) (off: int) (x: Value) : Value =
        let old = readScalar t buf off
        let nv =
            match t, old, x with
            | Scalar I32, VI32 a, _ ->
                let b = asI32 x
                VI32 (match op with
                      | AAdd -> a + b | AMin -> min a b | AMax -> max a b | AAnd -> a &&& b
                      | AOr -> a ||| b | AXor -> a ^^^ b | AXchg -> b)
            | Scalar U32, VU32 a, _ ->
                let b = asU32 x
                VU32 (match op with
                      | AAdd -> a + b | AMin -> min a b | AMax -> max a b | AAnd -> a &&& b
                      | AOr -> a ||| b | AXor -> a ^^^ b | AXchg -> b)
            | _ -> failwithf "interp: atomic on %s unsupported" (Print.ty t)
        writeScalar buf off nv
        old

    let rec private runBlock (env: Env) (block: Block) : unit =
        for i in block.Instrs do
            match i with
            | Instr.Const(v, _, c)             -> env.Values.[v] <- constVal c
            | Instr.Bin(v, t, op, x, y)        -> env.Values.[v] <- bin t op env.Values.[x] env.Values.[y]
            | Instr.LoadBuiltin(v, _, b)       -> env.Values.[v] <- builtinVal env b
            | Instr.LoadBuffer(v, t, b, off)   ->
                let ob = asI32 env.Values.[off]
                env.Values.[v] <- readScalar t env.Buffers.[b] (int ob)
            | Instr.StoreBuffer(b, off, value) ->
                let ob = asI32 env.Values.[off]
                writeScalar env.Buffers.[b] (int ob) env.Values.[value]
            | Instr.Select(v, _, c, x, y) ->
                env.Values.[v] <-
                    if asBool env.Values.[c]
                    then env.Values.[x]
                    else env.Values.[y]
            | Instr.If(cond, thenBlock, elseBlock) ->
                if asBool env.Values.[cond]
                then runBlock env thenBlock
                else runBlock env elseBlock
            | Instr.LoadShared(v, t, off) ->
                env.Values.[v] <- readScalar t env.Shared (int (asI32 env.Values.[off]))
            | Instr.StoreShared(off, value) ->
                writeScalar env.Shared (int (asI32 env.Values.[off])) env.Values.[value]
            | Instr.AtomicBuffer(v, t, op, b, off, x) ->
                env.Values.[v] <- atomic t op env.Buffers.[b] (int (asI32 env.Values.[off])) env.Values.[x]
            | Instr.AtomicShared(v, t, op, off, x) ->
                env.Values.[v] <- atomic t op env.Shared (int (asI32 env.Values.[off])) env.Values.[x]
            | Instr.Barrier -> failwith "interp: barrier is only supported at the top level of the kernel"
            | Instr.Return                     -> ()
            | Instr.MatrixTimesVector _ ->
                failwith "interp: MatrixTimesVector is not supported by the scalar-only interpreter"
            | Instr.SampleCubeWithSampler _ ->
                failwith "interp: SampleCubeWithSampler is not supported by the scalar-only interpreter"
            | _ -> failwith "interp: instruction not yet supported"

    let rec runCompute
            (k: Kernel)
            (buffers: System.Collections.Generic.Dictionary<int, byte []>)
            : System.Collections.Generic.Dictionary<int, byte []> =
        match k.Stage with
        | Compute _ -> runComputeGroups k buffers (1, 1, 1)
        | _ -> failwith "runCompute: kernel is not Compute"

    and runComputeGroups
            (k: Kernel)
            (buffers: System.Collections.Generic.Dictionary<int, byte []>)
            (groups: int * int * int)
            : System.Collections.Generic.Dictionary<int, byte []> =
        let (lx, ly, lz) =
            match k.Stage with
            | Compute size -> size
            | _ -> failwith "runCompute: kernel is not Compute"
        let phases =
            let acc = System.Collections.Generic.List<Instr list>()
            let cur = System.Collections.Generic.List<Instr>()
            for i in k.Body.Instrs do
                if i = Instr.Barrier then
                    acc.Add (List.ofSeq cur)
                    cur.Clear()
                else cur.Add i
            acc.Add (List.ofSeq cur)
            List.ofSeq acc
        let (gx, gy, gz) = groups
        for wz in 0 .. gz - 1 do
            for wy in 0 .. gy - 1 do
                for wx in 0 .. gx - 1 do
                    let shared : byte [] = Array.zeroCreate k.SharedBytes
                    let envs =
                        [| for iz in 0 .. lz - 1 do
                             for iy in 0 .. ly - 1 do
                               for ix in 0 .. lx - 1 do
                                 yield {
                                     Buffers   = buffers
                                     Workitem  = (ix, iy, iz)
                                     Workgroup = (wx, wy, wz)
                                     LocalSize = (lx, ly, lz)
                                     Values    = System.Collections.Generic.Dictionary<ValueId, Value>()
                                     Shared    = shared
                                 } |]
                    for ph in phases do
                        for env in envs do runBlock env { Instrs = ph }
        buffers
