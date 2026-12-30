module Gpu.Quotation

// F# quotation frontend.
//
// Surface: the user writes a compute kernel as an F# expression quotation
// using `Buf<'T>` for buffer parameters and `workitemX()` etc. for the
// per-invocation builtins. `Quotation.Compile.kernel` walks the quotation
// and produces an `Ir.Kernel` that can be lowered to GCN3 (or any other
// backend) or interpreted directly.
//
// Shape mirrors `../browser/renderer/GlslCompiler.fs`: same pattern of
// Quotations.Patterns matching on Lambda/Let/Var/Call/PropertyGet, with the
// difference that we emit IR `Instr` values instead of GLSL text.

open Microsoft.FSharp.Quotations
open Microsoft.FSharp.Quotations.Patterns
open Gpu.Ir

/// Opaque placeholder for a typed compute buffer. There is no runtime value
/// — quotations are declarative. The indexer exists so F# lets us write
/// `a.[i]` inside a quotation.
type Buf<'T>() =
    member _.Item
        with get (_: int) : 'T = Unchecked.defaultof<'T>
         and set (_: int) (_: 'T) = ()

// Per-invocation builtins. Calls to these inside a quoted kernel are
// recognised by name and lowered to `Instr.LoadBuiltin`.
let workitemX  () : int = 0
let workitemY  () : int = 0
let workitemZ  () : int = 0
let workgroupX () : int = 0
let workgroupY () : int = 0
let workgroupZ () : int = 0
let globalIdX  () : int = 0
let globalIdY  () : int = 0
let globalIdZ  () : int = 0

module Compile =

    let private scalarOf (t: System.Type) : ScalarTy =
        if   t = typeof<int32>   then I32
        elif t = typeof<int>     then I32
        elif t = typeof<uint32>  then U32
        elif t = typeof<float32> then F32
        elif t = typeof<bool>    then Bool
        else failwithf "unsupported element type %s" t.FullName

    let private elemSize (t: Ty) =
        match t with
        | Scalar I32 | Scalar U32 | Scalar F32 -> 4
        | Scalar Bool -> 1
        | _ -> failwithf "no elem size for %A" t

    let private isBufType (t: System.Type) =
        t.IsGenericType && t.GetGenericTypeDefinition() = typedefof<Buf<_>>

    let private builtinOfName =
        function
        | "workitemX"  -> Some Builtin.WorkitemIdX
        | "workitemY"  -> Some Builtin.WorkitemIdY
        | "workitemZ"  -> Some Builtin.WorkitemIdZ
        | "workgroupX" -> Some Builtin.WorkgroupIdX
        | "workgroupY" -> Some Builtin.WorkgroupIdY
        | "workgroupZ" -> Some Builtin.WorkgroupIdZ
        | "globalIdX"  -> Some Builtin.GlobalInvocationIdX
        | "globalIdY"  -> Some Builtin.GlobalInvocationIdY
        | "globalIdZ"  -> Some Builtin.GlobalInvocationIdZ
        | _ -> None

    /// Compile a top-level lambda quotation into an `Ir.Kernel`.
    ///
    /// Shape accepted:
    ///     <@ fun (a: Buf<T0>) (b: Buf<T1>) ... ->
    ///            [let-bindings]
    ///            {expression statements using builtin calls,
    ///             buffer .[i] get/set, arithmetic}
    ///        @>
    ///
    /// Each `Buf` parameter becomes a buffer binding numbered in argument
    /// order, starting at 0.
    let kernel (name: string) (localSize: int * int * int) (expr: Expr) : Kernel =
        // 1. Strip outer lambdas; collect buffer parameters.
        let rec stripLambdas (e: Expr) (acc: Var list) =
            match e with
            | Lambda(v, body) -> stripLambdas body (v :: acc)
            | _ -> List.rev acc, e
        let (paramsList, body) = stripLambdas expr []

        let bufList    = System.Collections.Generic.List<BufferDecl>()
        let bufBinding = System.Collections.Generic.Dictionary<Var, int>()
        let bufElem    = System.Collections.Generic.Dictionary<Var, Ty>()
        paramsList
        |> List.iteri (fun i v ->
            if not (isBufType v.Type) then
                failwithf "kernel param '%s' must be Buf<_>; got %s" v.Name v.Type.FullName
            let elem = v.Type.GetGenericArguments().[0]
            let sty  = scalarOf elem
            bufList.Add({ Binding = i; ElementTy = Scalar sty; Name = v.Name })
            bufBinding.[v] <- i
            bufElem.[v]    <- Scalar sty)

        let bld   = Builder()
        let scope = System.Collections.Generic.Dictionary<Var, ValueId>()

        let rec compileExpr (e: Expr) : ValueId =
            match e with
            | Var v ->
                match scope.TryGetValue v with
                | true, id -> id
                | _        -> failwithf "unbound %s" v.Name
            | Value(o, t) when t = typeof<int> || t = typeof<int32> ->
                let id = bld.Fresh()
                bld.Emit(Instr.Const(id, Scalar I32, CI32 (System.Convert.ToInt32 o)))
                id
            | Value(o, t) when t = typeof<uint32> ->
                let id = bld.Fresh()
                bld.Emit(Instr.Const(id, Scalar U32, CU32 (System.Convert.ToUInt32 o)))
                id
            | Value(o, t) when t = typeof<float32> ->
                let id = bld.Fresh()
                bld.Emit(Instr.Const(id, Scalar F32, CF32 (System.Convert.ToSingle o)))
                id
            | Call(None, mi, []) when (builtinOfName mi.Name).IsSome ->
                let id  = bld.Fresh()
                let btn = (builtinOfName mi.Name).Value
                bld.Emit(Instr.LoadBuiltin(id, Scalar I32, btn))
                id
            | Call(None, mi, [a; b]) ->
                let opt =
                    match mi.Name with
                    | "op_Addition"     -> Some BinOp.Add
                    | "op_Subtraction"  -> Some BinOp.Sub
                    | "op_Multiply"     -> Some BinOp.Mul
                    | "op_LeftShift"    -> Some BinOp.Shl
                    | "op_RightShift"   -> Some BinOp.AShr
                    | "op_BitwiseAnd"   -> Some BinOp.And
                    | "op_BitwiseOr"    -> Some BinOp.Or
                    | "op_ExclusiveOr"  -> Some BinOp.Xor
                    | "op_GreaterThan"  -> Some BinOp.Gt
                    | "op_LessThan"     -> Some BinOp.Lt
                    | "op_GreaterThanOrEqual" -> Some BinOp.Ge
                    | "op_LessThanOrEqual"    -> Some BinOp.Le
                    | "op_Equality"     -> Some BinOp.Eq
                    | "op_Inequality"   -> Some BinOp.Ne
                    | _ -> None
                match opt with
                | Some op -> compileBin op a b
                | None    -> failwithf "compileExpr: unsupported call %s" mi.Name
            | Call(None, mi, [a]) when mi.Name = "op_UnaryNegation" ->
                // Lower -x as (0 - x) — keeps the IR free of a separate
                // unary-negation op for now.
                let av  = compileExpr a
                let sty = scalarOf a.Type
                let zid = bld.Fresh()
                let zc  =
                    match sty with
                    | I32 -> CI32 0
                    | U32 -> CU32 0u
                    | F32 -> CF32 0.0f
                    | _   -> failwith "neg: unsupported scalar"
                bld.Emit(Instr.Const(zid, Scalar sty, zc))
                let id = bld.Fresh()
                bld.Emit(Instr.Bin(id, Scalar sty, BinOp.Sub, zid, av))
                id
            | PropertyGet(Some target, pi, [idx]) when pi.Name = "Item" ->
                compileBufLoad target idx
            | _ ->
                failwithf "compileExpr: unsupported %A" e

        and compileBin (op: BinOp) (a: Expr) (b: Expr) : ValueId =
            let av = compileExpr a
            let bv = compileExpr b
            let id = bld.Fresh()
            // Bin carries its result type. Comparisons yield Bool whatever they
            // compare; every other operator yields its left operand's type.
            // The operand type is checked either way, so unsupported ones still fail.
            let operandTy = scalarOf a.Type
            let resultTy =
                match op with
                | BinOp.Eq | BinOp.Ne
                | BinOp.Lt | BinOp.Le
                | BinOp.Gt | BinOp.Ge -> Bool
                | _ -> operandTy
            bld.Emit(Instr.Bin(id, Scalar resultTy, op, av, bv))
            id

        and compileBufLoad (target: Expr) (idxExpr: Expr) : ValueId =
            match target with
            | Var bv when bufBinding.ContainsKey bv ->
                let binding = bufBinding.[bv]
                let elemTy  = bufElem.[bv]
                let sz      = elemSize elemTy
                let idxId   = compileExpr idxExpr
                let sizeId  = bld.Fresh()
                bld.Emit(Instr.Const(sizeId, Scalar I32, CI32 (int32 sz)))
                let offId   = bld.Fresh()
                bld.Emit(Instr.Bin(offId, Scalar I32, BinOp.Mul, idxId, sizeId))
                let id      = bld.Fresh()
                bld.Emit(Instr.LoadBuffer(id, elemTy, binding, offId))
                id
            | _ ->
                failwithf "buffer load on non-Buf target: %A" target

        let rec compileStmt (e: Expr) : unit =
            match e with
            | Let(v, value, body) ->
                let id = compileExpr value
                scope.[v] <- id
                compileStmt body
            | Sequential(a, b) ->
                compileStmt a; compileStmt b
            | IfThenElse(cond, thenE, elseE) ->
                // Statement-level if: each branch is a statement (no value).
                let condId = compileExpr cond
                // Compile the two branches into their own sub-builders so
                // their Instr lists nest cleanly inside an IR.If. They
                // share the outer SSA id counter via the same bld.
                let buildBlock (body: Expr) : Block =
                    let outerInstrs = bld.Take()    // park the current body
                    compileStmt body
                    let inner = bld.Take()
                    // restore parked instrs by re-emitting them
                    for ins in outerInstrs.Instrs do bld.Emit ins
                    inner
                let thenBlock = buildBlock thenE
                let elseBlock = buildBlock elseE
                bld.Emit(Instr.If(condId, thenBlock, elseBlock))
            | PropertySet(Some target, pi, [idxExpr], value) when pi.Name = "Item" ->
                match target with
                | Var bv when bufBinding.ContainsKey bv ->
                    let binding = bufBinding.[bv]
                    let elemTy  = bufElem.[bv]
                    let sz      = elemSize elemTy
                    let idxId   = compileExpr idxExpr
                    let sizeId  = bld.Fresh()
                    bld.Emit(Instr.Const(sizeId, Scalar I32, CI32 (int32 sz)))
                    let offId   = bld.Fresh()
                    bld.Emit(Instr.Bin(offId, Scalar I32, BinOp.Mul, idxId, sizeId))
                    let valId   = compileExpr value
                    bld.Emit(Instr.StoreBuffer(binding, offId, valId))
                | _ -> failwithf "buffer set on non-Buf target: %A" target
            | Value(_, t) when t = typeof<unit> ->
                // F# emits Value(null, unit) as a trailing nop in some
                // quotation positions; treat as no-op.
                ()
            | _ -> failwithf "compileStmt: unsupported %A" e

        compileStmt body
        bld.Emit(Instr.Return)

        {
            Name     = name
            Stage    = Compute localSize
            Inputs   = []
            Outputs  = []
            Uniforms = []
            Buffers  = List.ofSeq bufList
            Textures = []
            SharedBytes = 0
            Body     = bld.Take()
            NextId   = bld.NextId
        }

    // --- fragment (ShaderFill) ----------------------------------------------

    /// The quotation uses something the fragment lowering does not cover.
    exception UnsupportedQuotation of string

    let private unsupported what = raise (UnsupportedQuotation what)

    /// A lowered fragment value. Vectors stay split into scalar SSA values, so
    /// every backend sees only scalar arithmetic plus one final Compose.
    [<NoComparison; NoEquality>]
    type private Operand =
        | Lanes of ScalarTy * ValueId list
        | Items of Operand list
        | Closure of Var * Expr * Map<Var, Operand>

    /// Width of the renderer's `Gpu.vecN` records. They are matched by name
    /// because this assembly must not depend on the renderer.
    let private vecWidth (t: System.Type) =
        if isNull t.DeclaringType || t.DeclaringType.Name <> "Gpu" then None
        else
            match t.Name with
            | "vec2" -> Some 2
            | "vec3" -> Some 3
            | "vec4" -> Some 4
            | _ -> None

    let private laneNames = [ "x"; "y"; "z"; "w" ]

    /// Lower `fun (vPos: Gpu.vec2) -> (... : Gpu.vec4)` to a fragment kernel.
    ///
    /// Input 0 is a vec4<f32> whose xy is the pixel position. Output 0 is the
    /// returned vec4<f32>, unmodified (the shader premultiplies).
    ///
    /// Captures are baked in as constants. Given `captures`, each named float32
    /// capture gets a constant of its own, recorded there by name with its SSA id
    /// and bits, and captures of other types are rejected. Raises UnsupportedQuotation.
    let private lowerFragment
            (captures: System.Collections.Generic.Dictionary<string, struct (ValueId * int)> option)
            (expr: Expr) : Kernel =
        let bld = Builder()
        let f32 = Scalar F32
        let consts = System.Collections.Generic.Dictionary<struct (ScalarTy * int), ValueId>()

        // The body has no control flow, so any earlier value can be reused.
        let constant sty bits c =
            let key = struct (sty, bits)
            match consts.TryGetValue key with
            | true, id -> id
            | _ ->
                let id = bld.Fresh()
                bld.Emit(Instr.Const(id, Scalar sty, c))
                consts.[key] <- id
                id
        let num (x: float32) = constant F32 (System.BitConverter.SingleToInt32Bits x) (CF32 x)
        let bin sty op a b =
            let id = bld.Fresh()
            bld.Emit(Instr.Bin(id, Scalar sty, op, a, b))
            id
        let un sty op a =
            let id = bld.Fresh()
            bld.Emit(Instr.Un(id, Scalar sty, op, a))
            id
        let select sty cond a b =
            let id = bld.Fresh()
            bld.Emit(Instr.Select(id, Scalar sty, cond, a, b))
            id
        let extract v lane =
            let id = bld.Fresh()
            bld.Emit(Instr.Extract(id, f32, v, lane))
            id

        let add, sub = bin F32 BinOp.Add, bin F32 BinOp.Sub
        let mul, div = bin F32 BinOp.Mul, bin F32 BinOp.Div
        let least, most = bin F32 BinOp.Min, bin F32 BinOp.Max
        let floor = un F32 UnOp.Floor
        let clamp x lo hi = most lo (least hi x)
        let mix a b t = add a (mul (sub b a) t)
        let dot xs ys = List.map2 mul xs ys |> List.reduce add
        // Floored, unlike BinOp.Rem / OpFRem, which truncate.
        let floorMod a b = sub a (mul b (floor (div a b)))
        // GLSL.std.450 SmoothStep is undefined for e0 >= e1; this is not.
        let smoothstep e0 e1 x =
            let t = clamp (div (sub x e0) (sub e1 e0)) (num 0.0f) (num 1.0f)
            mul (mul t t) (sub (num 3.0f) (mul (num 2.0f) t))
        // Intel and RDNA have no Pow. Log2 of a non-positive value is undefined
        // in SPIR-V, so take it of |a|, or of 1 when a is 0. Matches F# ** for finite
        // operands, except that a negative base with a fractional exponent gives 0, not NaN.
        let pow a b =
            let zero, one = num 0.0f, num 1.0f
            let size = un F32 UnOp.Abs a
            let isZero = bin Bool BinOp.Eq a zero
            let safe = select F32 isZero one size
            let magnitude = un F32 UnOp.Exp2 (mul b (un F32 UnOp.Log2 safe))
            // A negative base keeps its sign for odd exponents.
            let half = mul b (num 0.5f)
            let odd = bin Bool BinOp.Ne half (floor half)
            let signed = select F32 odd (un F32 UnOp.Neg magnitude) magnitude
            let ofNegative = select F32 (bin Bool BinOp.Eq b (floor b)) signed zero
            // 1/0 is infinity; an infinite constant would not survive textual backends.
            let ofZero = select F32 (bin Bool BinOp.Lt b zero) (div one size) zero
            let ofNonzero = select F32 (bin Bool BinOp.Lt a zero) ofNegative magnitude
            let result = select F32 isZero ofZero ofNonzero
            select F32 (bin Bool BinOp.Eq b zero) one result

        let literal (o: obj) (t: System.Type) =
            match vecWidth t with
            | Some n ->
                let lane (name: string) = num (t.GetProperty(name).GetValue o :?> float32)
                Lanes(F32, laneNames |> List.take n |> List.map lane)
            | None ->
                match o with
                | :? float32 as x -> Lanes(F32, [ num x ])
                | :? int32 as x -> Lanes(I32, [ constant I32 x (CI32 x) ])
                | :? bool as x -> Lanes(Bool, [ constant Bool (if x then 1 else 0) (CBool x) ])
                | _ -> unsupported (sprintf "constant of type %s" t.Name)

        let capture (o: obj) (t: System.Type) name =
            match captures, o with
            | None, _ -> literal o t
            | Some seen, (:? float32 as x) ->
                let bits = System.BitConverter.SingleToInt32Bits x
                match seen.TryGetValue name with
                | true, struct (id, previous) ->
                    // Shadowed captures can share a name; a patch could not tell them apart.
                    if previous <> bits then
                        unsupported (sprintf "different captures are both named %s" name)
                    Lanes(F32, [ id ])
                | _ ->
                    // Not entered in `consts`: equal literals and captures must stay separate.
                    let id = bld.Fresh()
                    bld.Emit(Instr.Const(id, f32, CF32 x))
                    seen.[name] <- struct (id, bits)
                    Lanes(F32, [ id ])
            | Some _, _ -> unsupported (sprintf "template capture %s of type %s" name t.Name)

        let scalarF32 = function
            | Lanes(F32, [ x ]) -> x
            | _ -> unsupported "expected a float32 operand"
        let condition = function
            | Lanes(Bool, [ x ]) -> x
            | _ -> unsupported "expected a bool operand"

        let rec choose cond a b =
            match a, b with
            | Lanes(s, xs), Lanes(t, ys) when s = t && xs.Length = ys.Length ->
                Lanes(s, List.map2 (select s cond) xs ys)
            | Items xs, Items ys when xs.Length = ys.Length -> Items(List.map2 (choose cond) xs ys)
            | _ -> unsupported "conditional over function values"

        let gpuMath name args =
            let scalar f = Lanes(F32, [ f ])
            match name, args with
            | "dot", [ Lanes(F32, a); Lanes(F32, b) ] when a.Length = b.Length -> scalar (dot a b)
            | "length", [ Lanes(F32, a) ] -> scalar (un F32 UnOp.Sqrt (dot a a))
            | "mixV4", [ Lanes(F32, a); Lanes(F32, b); t ] when a.Length = b.Length ->
                let t = scalarF32 t
                Lanes(F32, List.map2 (fun x y -> mix x y t) a b)
            | _ ->
                match name, List.map scalarF32 args with
                | "mix", [ a; b; t ] -> scalar (mix a b t)
                | "clamp", [ x; lo; hi ] -> scalar (clamp x lo hi)
                | "atan2'", [ y; x ] -> scalar (bin F32 BinOp.Atan2 y x)
                | "sin'", [ x ] -> scalar (un F32 UnOp.Sin x)
                | "cos'", [ x ] -> scalar (un F32 UnOp.Cos x)
                | "floor'", [ x ] -> scalar (floor x)
                | "sqrt'", [ x ] -> scalar (un F32 UnOp.Sqrt x)
                | "abs'", [ x ] -> scalar (un F32 UnOp.Abs x)
                | "step", [ edge; x ] ->
                    scalar (select F32 (bin Bool BinOp.Lt x edge) (num 0.0f) (num 1.0f))
                | "fract", [ x ] -> scalar (sub x (floor x))
                | "mod'", [ a; b ] -> scalar (floorMod a b)
                | "smoothstep", [ e0; e1; x ] -> scalar (smoothstep e0 e1 x)
                | "pow'", [ a; b ] -> scalar (pow a b)
                | "min'", [ a; b ] -> scalar (least a b)
                | "max'", [ a; b ] -> scalar (most a b)
                | _ -> unsupported (sprintf "GpuMath.%s" name)

        // F# core operators, and the +, -, * members of the vector types.
        let operator name args =
            let compare op =
                match args with
                | [ Lanes(s, [ a ]); Lanes(t, [ b ]) ] when s = t && s <> Bool -> Lanes(Bool, [ bin Bool op a b ])
                | _ -> unsupported (sprintf "operands of %s" name)
            match name, args with
            | ("op_Addition" | "op_Subtraction" | "op_Multiply"), [ Lanes(s, xs); Lanes(t, ys) ] when s = t && s <> Bool ->
                let op =
                    match name with
                    | "op_Addition" -> BinOp.Add
                    | "op_Subtraction" -> BinOp.Sub
                    | _ -> BinOp.Mul
                match xs, ys with
                | [ x ], [ y ] -> Lanes(s, [ bin s op x y ])
                | _, [ y ] when op = BinOp.Mul -> Lanes(s, xs |> List.map (fun x -> bin s op x y))
                | _ when op <> BinOp.Mul && xs.Length = ys.Length -> Lanes(s, List.map2 (bin s op) xs ys)
                | _ -> unsupported (sprintf "operands of %s" name)
            | "op_LessThan", _ -> compare BinOp.Lt
            | "op_LessThanOrEqual", _ -> compare BinOp.Le
            | "op_GreaterThan", _ -> compare BinOp.Gt
            | "op_GreaterThanOrEqual", _ -> compare BinOp.Ge
            | "op_Equality", _ -> compare BinOp.Eq
            | "op_Inequality", _ -> compare BinOp.Ne
            | "Not", [ x ] -> Lanes(Bool, [ un Bool UnOp.Not (condition x) ])
            | "op_UnaryNegation", [ Lanes(s, [ x ]) ] when s <> Bool -> Lanes(s, [ un s UnOp.Neg x ])
            | "ToSingle", [ Lanes(I32, [ x ]) ] -> Lanes(F32, [ un F32 UnOp.IToF x ])
            | "ToSingle", [ Lanes(F32, [ _ ]) as x ] -> x
            | _ ->
                let result =
                    match name, List.map scalarF32 args with
                    | "op_Division", [ a; b ] -> div a b
                    // F# % truncates toward zero.
                    | "op_Modulus", [ a; b ] -> sub a (mul b (un F32 UnOp.Trunc (div a b)))
                    | "op_Exponentiation", [ a; b ] -> pow a b
                    | "Min", [ a; b ] -> least a b
                    | "Max", [ a; b ] -> most a b
                    | "Abs", [ x ] -> un F32 UnOp.Abs x
                    | "Sqrt", [ x ] -> un F32 UnOp.Sqrt x
                    | "Floor", [ x ] -> floor x
                    | "Ceiling", [ x ] -> un F32 UnOp.Ceil x
                    | "Truncate", [ x ] -> un F32 UnOp.Trunc x
                    | "Sin", [ x ] -> un F32 UnOp.Sin x
                    | "Cos", [ x ] -> un F32 UnOp.Cos x
                    | "Atan2", [ y; x ] -> bin F32 BinOp.Atan2 y x
                    | _ -> unsupported (sprintf "operator %s" name)
                Lanes(F32, [ result ])

        // Expressions are pure, so both arms of a conditional are evaluated and
        // one is selected. `env` is keyed by Var identity, not by name.
        let rec eval (env: Map<Var, Operand>) (e: Expr) : Operand =
            match e with
            | Var v ->
                match env.TryFind v with
                | Some x -> x
                | None -> unsupported (sprintf "unbound variable %s" v.Name)
            | ValueWithName(o, t, name) -> capture o t name
            | Value(o, t) -> literal o t
            | Let(v, value, body) -> eval (env.Add(v, eval env value)) body
            | Lambda(v, body) -> Closure(v, body, env)
            | Application(f, x) -> apply (eval env f) (eval env x)
            | DerivedPatterns.AndAlso(a, b) ->
                let a = condition (eval env a)
                Lanes(Bool, [ bin Bool BinOp.And a (condition (eval env b)) ])
            | DerivedPatterns.OrElse(a, b) ->
                let a = condition (eval env a)
                Lanes(Bool, [ bin Bool BinOp.Or a (condition (eval env b)) ])
            | IfThenElse(cond, a, b) ->
                let cond = condition (eval env cond)
                let a = eval env a
                choose cond a (eval env b)
            | NewTuple items -> Items(List.map (eval env) items)
            | TupleGet(tuple, i) ->
                match eval env tuple with
                | Items xs when i < xs.Length -> xs.[i]
                | _ -> unsupported "tuple access"
            | NewRecord(t, args) when (vecWidth t).IsSome ->
                Lanes(F32, args |> List.map (eval env >> scalarF32))
            | PropertyGet(Some target, pi, []) when (vecWidth target.Type).IsSome ->
                match eval env target, List.tryFindIndex ((=) pi.Name) laneNames with
                | Lanes(s, xs), Some i when i < xs.Length -> Lanes(s, [ xs.[i] ])
                | _ -> unsupported (sprintf "vector member %s" pi.Name)
            | Call(None, mi, args) ->
                let owner = mi.DeclaringType
                let args = List.map (eval env) args
                match owner.Name, mi.Name, args with
                | "Gpu", "mkVec3s", [ x ] -> Lanes(F32, List.replicate 3 (scalarF32 x))
                | "Gpu", "mkVec2", [ _; _ ]
                | "Gpu", "mkVec3", [ _; _; _ ]
                | "Gpu", "mkVec4", [ _; _; _; _ ] -> Lanes(F32, List.map scalarF32 args)
                | "GpuMath", name, _ -> gpuMath name args
                | _, "op_PipeRight", [ x; f ] when owner.FullName = "Microsoft.FSharp.Core.Operators" -> apply f x
                | _, name, _ when owner.FullName = "Microsoft.FSharp.Core.Operators" || (vecWidth owner).IsSome ->
                    operator name args
                | _ -> unsupported (sprintf "call to %s.%s" owner.Name mi.Name)
            | _ -> unsupported (sprintf "expression %A" e)

        and apply f x =
            match f with
            | Closure(v, body, env) -> eval (env.Add(v, x)) body
            | _ -> unsupported "application of a non-function"

        match eval Map.empty expr with
        | Closure(v, _, _) as shader when vecWidth v.Type = Some 2 ->
            let input = bld.Fresh()
            bld.Emit(Instr.LoadInput(input, Vec(F32, 4), 0))
            let x = extract input 0
            let y = extract input 1
            match apply shader (Lanes(F32, [ x; y ])) with
            | Lanes(F32, ([ _; _; _; _ ] as rgba)) ->
                let color = bld.Fresh()
                bld.Emit(Instr.Compose(color, Vec(F32, 4), rgba))
                bld.Emit(Instr.StoreOutput(0, color))
                bld.Emit(Instr.Return)
            | _ -> unsupported "the shader must return Gpu.vec4"
        | _ -> unsupported "expected fun (vPos: Gpu.vec2) -> Gpu.vec4"

        { Name     = "shader_fill"
          Stage    = Fragment
          Inputs   = [ { Index = 0; Ty = Vec(F32, 4); Name = "vPos" } ]
          Outputs  = [ { Index = 0; Ty = Vec(F32, 4); Name = "color" } ]
          Uniforms = []
          Buffers  = []
          Textures = []
          SharedBytes = 0
          Body     = bld.Take()
          NextId   = bld.NextId }

    /// Lower a ShaderFill quotation, with every capture baked in as a constant.
    let fragment (expr: Expr) : Kernel = lowerFragment None expr

    /// Canonical RGIR bytes for a ShaderFill quotation, or None when it uses
    /// something `fragment` does not support.
    let compile (expr: Expr) : byte[] option =
        try Some(Gpu.IrBinary.encode (fragment expr))
        with UnsupportedQuotation _ -> None

    /// RGIR bytes for a ShaderFill quotation, plus the absolute offset of the
    /// little-endian float32 holding each capture. The bytes are valid as they are,
    /// with the current values baked in; overwriting an offset changes that capture.
    ///
    /// A capture used repeatedly has a single constant, so one patch updates every
    /// use. One the shader never evaluates has no entry. Raises UnsupportedQuotation,
    /// also for captures that are not float32 or that share a name but not a value.
    let template (expr: Expr) : byte[] * (string * int) list =
        let captures = System.Collections.Generic.Dictionary<string, struct (ValueId * int)>()
        let bytes, floats = Gpu.IrBinary.encodeWithOffsets (lowerFragment (Some captures) expr)
        let patches =
            [ for KeyValue(name, struct (id, bits)) in captures do
                let found = floats |> Array.filter (fun f -> f.Value = id)
                if found.Length = 0 then unsupported (sprintf "capture %s was not serialized" name)
                for f in found do
                    if f.Offset < 0 || f.Offset > bytes.Length - 4
                       || System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(System.ReadOnlySpan<byte>(bytes, f.Offset, 4)) <> bits then
                        unsupported (sprintf "capture %s has no valid patch location" name)
                    yield name, f.Offset ]
        bytes, patches
