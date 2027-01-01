module internal Gpu.D3D9Alu

open System
open Gpu.Ir
open Gpu.DxbcFormat
open Gpu.DxbcAlu
open Gpu.D3D9Format

/// Appends scalar SSA instructions to the current block. All D3D9 registers
/// hold floats; U32 and Bool only occur as offsets, counters and conditions.
type Emitter() =
    let mutable code = ResizeArray<Instr>()
    let mutable nextId = 0
    member _.NextId = nextId
    member _.Fresh() : ValueId =
        check (nextId < 500000) "shader exceeds IR storage limit"
        let id = nextId
        nextId <- nextId+1
        id
    member _.Add(instr:Instr) = code.Add instr
    member _.Body : Instr list = List.ofSeq code
    /// Collect everything emitted by action into a nested block.
    member _.Capture(action:unit -> 'a) : Block * 'a =
        let parent = code
        code <- ResizeArray<Instr>()
        let result = action()
        let body : Block = { Instrs=List.ofSeq code }
        code <- parent
        body,result
    member this.Value(kind:ScalarTy,make:ValueId -> Instr) : Value =
        let id = this.Fresh()
        code.Add(make id)
        { Id=id; Kind=kind }
    member this.Float(x:float32) = this.Value(F32,fun v -> Instr.Const(v,Scalar F32,CF32 x))
    member this.Uint(x:uint32) = this.Value(U32,fun v -> Instr.Const(v,Scalar U32,CU32 x))
    member this.Bool(x:bool) = this.Value(Bool,fun v -> Instr.Const(v,Scalar Bool,CBool x))
    member this.Un(op:UnOp,x:Value) = this.Value(x.Kind,fun v -> Instr.Un(v,Scalar x.Kind,op,x.Id))
    member this.Convert(kind:ScalarTy,op:UnOp,x:Value) = this.Value(kind,fun v -> Instr.Un(v,Scalar kind,op,x.Id))
    member this.Bin(op:BinOp,x:Value,y:Value) =
        let kind =
            match op with
            | BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Ge -> Bool
            | _ -> x.Kind
        this.Value(kind,fun v -> Instr.Bin(v,Scalar kind,op,x.Id,y.Id))
    member this.Add(x:Value,y:Value) = this.Bin(BinOp.Add,x,y)
    member this.Mul(x:Value,y:Value) = this.Bin(BinOp.Mul,x,y)
    member this.Lt(x:Value,y:Value) = this.Bin(BinOp.Lt,x,y)
    member this.Ge(x:Value,y:Value) = this.Bin(BinOp.Ge,x,y)
    member this.Eq(x:Value,y:Value) = this.Bin(BinOp.Eq,x,y)
    member this.Select(c:Value,x:Value,y:Value) =
        this.Value(x.Kind,fun v -> Instr.Select(v,Scalar x.Kind,c.Id,x.Id,y.Id))
    member this.Extract(source:ValueId,i:int) = this.Value(F32,fun v -> Instr.Extract(v,Scalar F32,source,i))
    member this.Compose(xs:Value list) =
        this.Value(F32,fun v -> Instr.Compose(v,Vec(F32,xs.Length),xs |> List.map (fun x -> x.Id)))
    member this.Saturate(x:Value) =
        // An unordered comparison makes a NaN saturate to zero.
        let zero = this.Float 0f
        this.Select(this.Ge(x,zero),this.Bin(BinOp.Min,x,this.Float 1f),zero)

/// Evaluate every written lane before publishing any (mov r0.xy, r0.yx).
let assign (e:Emitter) (write:Dest -> int -> Value -> unit) (d:Dest) (evaluate:int -> Value) =
    let values =
        [for i in lanes d.Mask do
            let x = evaluate i
            yield struct(i,(if d.Saturate then e.Saturate x else x))]
    for struct(i,x) in values do write d i x

/// Operands which need a replicate swizzle. vFace has only one component.
let scalar (read:Source -> int -> Value) (s:Source) =
    check (s.Replicate || (s.File = Reg.Misc && s.Index = 1)) "scalar operand requires a replicate swizzle"
    read s 0

let lowerAlu (e:Emitter) pixel major minor (source:unit -> Source) (dest:unit -> Dest)
             (read:Source -> int -> Value) (write:Dest -> int -> Value -> unit) =
    let sm3 = (major = 3)
    let ext = sm3 || (major = 2 && minor >= 1)
    let fp (x:float32) = e.Float x
    let sub x y = e.Bin(BinOp.Sub,x,y)
    let abs x = e.Un(UnOp.Abs,x)
    // Guard transcendental & reciprocal ops against 0, denormals (Intel EU FTZ),
    // negative bases, and NaN/Inf explosions that produce bright white specular/foliage sparkles.
    let eps = fp 1e-6f
    let safeRecip (x:Value) =
        let ax = abs x
        let safeDenom = e.Select(e.Ge(ax, eps), x, e.Select(e.Lt(x, fp 0f), fp -1e-6f, eps))
        e.Un(UnOp.Rcp, safeDenom)
    let rsqrt (x:Value) =
        let ax = abs x
        let safe = e.Select(e.Ge(ax, eps), ax, eps)
        e.Un(UnOp.Rsqrt, safe)
    let log2 (x:Value) =
        let ax = abs x
        let safe = e.Select(e.Ge(ax, eps), ax, eps)
        e.Un(UnOp.Log2, safe)
    // D3D9 POW(x, y) = |x|^y with pow(x, 0) = 1, pow(0, y > 0) = 0, and clamped exponent
    // to [-126, 20] so specular/lighting pow never overflows to +Inf or produces NaN sparkles.
    let power (x:Value) (y:Value) =
        let ax = abs x
        let rawExp = e.Mul(y, log2 ax)
        let lo, hi = fp -126f, fp 20f
        let clampedExp = e.Select(e.Ge(rawExp, lo), e.Bin(BinOp.Min, rawExp, hi), lo)
        let zeroBase = e.Lt(ax, eps)
        let posExp = e.Lt(fp 0f, y)
        let val0 = e.Select(e.Bin(BinOp.And, zeroBase, posExp), fp 0f, e.Un(UnOp.Exp2, clampedExp))
        e.Select(e.Eq(y, fp 0f), fp 1f, val0)
    let dot width a b =
        let mutable sum = e.Mul(read a 0,read b 0)
        for i in 1..width-1 do sum <- e.Add(sum,e.Mul(read a i,read b i))
        sum
    fun opcode ->
        let d = dest()
        // Only MOVA writes the address register, and it writes nothing else.
        check ((d.File = Reg.Address) = (opcode = 46)) "invalid use of the address register"
        let each evaluate = assign e write d evaluate
        let splat (x:Value) =
            let x = if d.Saturate then e.Saturate x else x
            for i in lanes d.Mask do write d i x
        let map f =
            let a = source()
            each (fun i -> f (read a i))
        let pair f =
            let a,b = source(),source()
            each (fun i -> f (read a i) (read b i))
        let triple f =
            let a,b,c = source(),source(),source()
            each (fun i -> f (read a i) (read b i) (read c i))
        let single f = splat (f (scalar read (source())))
        match opcode with
        | 1 -> map id
        | 2 -> pair (fun a b -> e.Add(a,b))
        | 3 -> pair sub
        | 4 -> triple (fun a b c -> e.Add(e.Mul(a,b),c))
        | 5 -> pair (fun a b -> e.Mul(a,b))
        | 6 -> single safeRecip
        | 7 -> single rsqrt
        | 8 | 9 ->
            let a,b = source(),source()
            splat (dot (opcode-5) a b)
        | 10 -> pair (fun a b -> e.Bin(BinOp.Min,a,b))
        | 11 -> pair (fun a b -> e.Bin(BinOp.Max,a,b))
        | 12 when not pixel -> pair (fun a b -> e.Select(e.Lt(a,b),fp 1f,fp 0f))
        | 13 when not pixel -> pair (fun a b -> e.Select(e.Ge(a,b),fp 1f,fp 0f))
        | 14 -> single (fun x -> e.Un(UnOp.Exp2,x))
        | 15 -> single log2
        | 78 when not pixel -> single (fun x -> e.Un(UnOp.Exp2,x)) // expp
        | 79 when not pixel -> single log2                         // logp
        | 16 when not pixel -> // lit
            let a = source()
            each (fun i ->
                match i with
                | 0 | 3 -> fp 1f
                | 1 -> e.Bin(BinOp.Max,read a 0,fp 0f)
                | _ ->
                    let y = read a 1
                    let exponent = e.Bin(BinOp.Min,e.Bin(BinOp.Max,read a 3,fp -127.9961f),fp 127.9961f)
                    let specular = e.Select(e.Lt(fp 0f,y),power y exponent,fp 0f)
                    e.Select(e.Lt(fp 0f,read a 0),specular,fp 0f))
        | 17 when not pixel -> // dst
            let a,b = source(),source()
            each (fun i ->
                match i with
                | 0 -> fp 1f
                | 1 -> e.Mul(read a 1,read b 1)
                | 2 -> read a 2
                | _ -> read b 3)
        | 18 -> triple (fun t x y -> e.Add(e.Mul(t,sub x y),y))
        | 19 -> map (fun x -> e.Un(UnOp.Fract,x))
        | 20 | 21 | 22 | 23 | 24 -> // m4x4, m4x3, m3x4, m3x3, m3x2: one dot product per row
            let width,rows =
                match opcode with
                | 20 -> 4,4
                | 21 -> 4,3
                | 22 -> 3,4
                | 23 -> 3,3
                | _ -> 3,2
            let a,m = source(),source()
            check (d.Mask < (1 <<< rows)) "matrix write mask exceeds its rows"
            check (m.File <> Reg.Const || m.Index+rows <= constantCount pixel major) "matrix row out of range"
            each (fun i -> dot width a { m with Index=m.Index+i })
        | 32 ->
            let a,b = source(),source()
            splat (power (scalar read a) (scalar read b))
        | 33 -> // crs
            check (d.Mask &&& 8 = 0) "cross product cannot write w"
            let a,b = source(),source()
            each (fun i ->
                let j,k = (i+1)%3,(i+2)%3
                sub (e.Mul(read a j,read b k)) (e.Mul(read a k,read b j)))
        | 34 when not pixel -> // sgn: the last two operands are only scratch space
            let a,s,t = source(),source(),source()
            check (s.File = Reg.Temp && t.File = Reg.Temp) "sgn requires temporary scratch registers"
            each (fun i ->
                let x = read a i
                let positive = e.Select(e.Lt(fp 0f,x),fp 1f,fp 0f)
                e.Select(e.Lt(x,fp 0f),fp -1f,positive))
        | 35 -> map abs
        | 36 -> // nrm: w is scaled by the same xyz length; near-zero/denormal/NaN vectors yield 0 instead of 0 * Inf / NaN.
            let a = source()
            let len2 = dot 3 a a
            let valid = e.Ge(len2, fp 1e-12f)
            let safeLen2 = e.Select(valid, len2, fp 1f)
            let scale = e.Select(valid, e.Un(UnOp.Rsqrt, safeLen2), fp 0f)
            each (fun i -> e.Select(valid, e.Mul(read a i, scale), fp 0f))
        | 37 -> // sincos
            check (d.Mask &&& 12 = 0) "sincos can only write x and y"
            let a = source()
            // vs_2_0/ps_2_0 also name the two Taylor coefficient constants.
            if not sm3 then
                for _ in 1..2 do check ((source()).File = Reg.Const) "sincos requires coefficient constants"
            let x = scalar read a
            each (fun i -> e.Un((if i = 0 then UnOp.Cos else UnOp.Sin),x))
        | 46 -> // mova; the vertex shader check is implied by the register file
            check (not d.Saturate) "invalid mova modifier"
            map (fun x -> e.Un(UnOp.Round,x))
        | 88 when pixel -> triple (fun c x y -> e.Select(e.Ge(c,fp 0f),x,y))
        | 90 when pixel -> // dp2add
            let a,b,c = source(),source(),source()
            splat (e.Add(dot 2 a b,scalar read c))
        | 91 when pixel && ext -> map (fun x -> e.Value(F32,fun v -> Instr.Dfdx(v,Scalar F32,x.Id)))
        | 92 when pixel && ext -> map (fun x -> e.Value(F32,fun v -> Instr.Dfdy(v,Scalar F32,x.Id)))
        | _ -> reject (sprintf "unsupported opcode %d for this profile" opcode)
