module Gpu.Nvidia

open Gpu.Ir
open System.Collections.Generic
open System.Text

/// The actual compute capability, not a marketing name or PCI device ID.
type Target =
    | Sm50 | Sm52 | Sm53
    | Sm60 | Sm61 | Sm62
    | Sm70 | Sm72 | Sm75
    | Sm80 | Sm86 | Sm87

let architecture = function
    | Sm50 -> "sm_50" | Sm52 -> "sm_52" | Sm53 -> "sm_53"
    | Sm60 -> "sm_60" | Sm61 -> "sm_61" | Sm62 -> "sm_62"
    | Sm70 -> "sm_70" | Sm72 -> "sm_72" | Sm75 -> "sm_75"
    | Sm80 -> "sm_80" | Sm86 -> "sm_86" | Sm87 -> "sm_87"

let private version = function
    | Sm87 -> "7.4"
    | Sm86 -> "7.1"
    | Sm80 -> "7.0"
    | Sm75 -> "6.3"
    | Sm72 -> "6.1"
    | Sm70 -> "6.0"
    | _ -> "5.0"

type Resource = Storage of binding:int | Uniform of set:int * binding:int

/// Single-entry PTX module. Pass two consecutive u64 parameters per resource,
/// in Resources order: aligned global device address, then usable byte length.
/// Launch exactly LocalSize threads per CTA with no dynamic shared allocation.
type CompiledKernel = {
    Target: Target
    Entry: string
    LocalSize: int * int * int
    Resources: Resource list
    Ptx: string
}

exception private Unsupported of string
let private reject message = raise (Unsupported message)
let private require ok message = if not ok then reject message
let private shape = function
    | Scalar s -> s, 1
    | Vec(s,n) when n >= 2 && n <= 4 -> s, n
    | _ -> reject "Expected scalar or 2–4 component vector"
let private suffix = function I32 -> "s32" | U32 | Bool -> "u32" | F32 -> "f32"
let private bits kind constant =
    match kind, constant with
    | F32, CF32 f -> Gpu.RbtCompat.singleToUInt32Bits f
    | U32, CU32 u -> u
    | I32, CI32 i -> uint32 i
    | Bool, CBool b -> if b then 1u else 0u
    | _ -> reject "Constant type mismatch"

let private builtin = function
    | Builtin.WorkitemIdX -> "tid", "x" | Builtin.WorkitemIdY -> "tid", "y" | Builtin.WorkitemIdZ -> "tid", "z"
    | Builtin.WorkgroupIdX -> "ctaid", "x" | Builtin.WorkgroupIdY -> "ctaid", "y" | Builtin.WorkgroupIdZ -> "ctaid", "z"
    | Builtin.NumWorkgroupsX -> "nctaid", "x" | Builtin.NumWorkgroupsY -> "nctaid", "y" | Builtin.NumWorkgroupsZ -> "nctaid", "z"
    | Builtin.GlobalInvocationIdX -> "global", "x" | Builtin.GlobalInvocationIdY -> "global", "y" | Builtin.GlobalInvocationIdZ -> "global", "z"
    | _ -> reject "Non-compute builtin"

let private lower target (k:Kernel) =
    let x,y,z = match k.Stage with Compute size -> size | _ -> reject "Expected compute stage"
    require (x <= 1024 && y <= 1024 && z <= 64 && x*y*z <= 1024) "Invalid NVIDIA thread block dimensions"
    require (k.SharedBytes >= 0 && k.SharedBytes <= 49152 && k.SharedBytes % 4 = 0) "Expected 0–48 KiB word-aligned static shared memory"
    let resources =
        [ for b in k.Buffers -> Storage b.Binding
          for u in k.Uniforms -> Uniform(u.Set,u.Binding) ] |> List.sort
    let count = resources.Length
    require (count <= 256) "Kernel parameter space exceeds 4096 bytes"
    let args = Dictionary<Resource,int>()
    let text = StringBuilder()
    let line (s:string) = text.Append(s).Append('\n') |> ignore
    let emit (s:string) = text.Append("    ").Append(s).Append(";\n") |> ignore
    let entry = "rbt_compute"
    line (".version " + (string (version target)))
    line (".target " + (string (architecture target)))
    line ".address_size 64"
    line (".visible .entry " + (string (entry)) + "(")
    resources |> List.iteri (fun i r ->
        require (Gpu.RbtCompat.dictTryAdd args r i) "Duplicate resource binding"
        let comma = if i = count-1 then "" else ","
        line ("    .param .u64 base" + (string (i)) + ", .param .u64 bytes" + (string (i)) + (string (comma))))
    line (") .reqntid " + (string (x)) + ", " + (string (y)) + ", " + (string (z)))
    line "{"
    emit ".reg .pred p"
    emit ".reg .b32 tmp, idx, addr32"
    emit ".reg .u64 addr, endoff"
    if k.SharedBytes > 0 then
        // Match zero-initialized IR workgroup memory, including multidimensional blocks.
        emit (".shared .align 4 .b8 scratch[" + (string (k.SharedBytes)) + "]")
        emit "mov.u32 idx, %tid.z"
        emit "mov.u32 tmp, %tid.y"
        emit ("mad.lo.u32 idx, idx, " + (string (y)) + ", tmp")
        emit "mov.u32 tmp, %tid.x"
        emit ("mad.lo.u32 idx, idx, " + (string (x)) + ", tmp")
        emit "shl.b32 idx, idx, 2"
        line "clear_words:"
        emit ("setp.ge.u32 p, idx, " + (string (k.SharedBytes)))
        emit "@p bra cleared"
        emit "mov.u32 addr32, scratch"
        emit "add.u32 addr32, addr32, idx"
        emit "mov.b32 tmp, 0"
        emit "st.shared.b32 [addr32], tmp"
        emit ("add.u32 idx, idx, " + (string (4*x*y*z)))
        emit "bra clear_words"
        line "cleared:"
        emit "bar.sync 0"
    for i in 0 .. count-1 do
        emit (".reg .u64 ptr" + (string (i)) + ", size" + (string (i)))
        emit ("ld.param.u64 ptr" + (string (i)) + ", [base" + (string (i)) + "]")
        emit ("ld.param.u64 size" + (string (i)) + ", [bytes" + (string (i)) + "]")

    // PTX bit registers let integer/float bitcasts and local copies share mov.b32.
    let types = Dictionary<ValueId,Ty>()
    let locals = HashSet<ValueId>()
    let reg v j = ("v" + (string (v)) + "_" + (string (j)))
    let ty v =
        match types.TryGetValue v with
        | true,t -> t
        | _ -> reject (sprintf "Value %%%d does not dominate use" v)
    let value v =
        require (not (locals.Contains v)) "Use LoadLocal to read a slot"
        ty v
    let word v =
        let t = value v
        require (t = Scalar I32 || t = Scalar U32) "Expected 32-bit integer scalar"
        reg v 0
    let condition v =
        require (value v = Scalar Bool) "Expected scalar boolean"
        emit ("setp.ne.u32 p, " + (string (reg v 0)) + ", 0")
    let copy dst src t =
        require (ty dst = t && ty src = t) "Local type mismatch"
        for j in 0 .. snd (shape t)-1 do emit ("mov.b32 " + (string (reg dst j)) + ", " + (string (reg src j)))

    // Guard the entire vector, not just the first component. Zero on invalid
    // reads, suppress invalid writes. Compute end offsets before pointer addition.
    let access resource offset t =
        let off = match offset with None -> "0" | Some v -> word v
        let count = snd (shape t) * 4
        emit ("and.b32 tmp, " + (string (off)) + ", 3")
        emit "setp.eq.u32 p, tmp, 0"
        match resource with
        | Some r ->
            let i = args[r]
            emit ("cvt.u64.u32 addr, " + (string (off)))
            emit ("add.u64 endoff, addr, " + (string (count)))
            emit ("setp.le.and.u64 p, endoff, size" + (string (i)) + ", p")
            emit ("add.u64 addr, ptr" + (string (i)) + ", addr")
            "global", "addr"
        | None ->
            require (count <= k.SharedBytes) "Shared access exceeds static allocation"
            emit ("setp.le.and.u32 p, " + (string (off)) + ", " + (string (k.SharedBytes-count)) + ", p")
            emit "mov.u32 addr32, scratch"
            emit ("add.u32 addr32, addr32, " + (string (off)))
            "shared", "addr32"
    let memory load resource offset v =
        let t = value v
        let space,address = access resource offset t
        let kind,n = shape t
        for j in 0 .. n-1 do
            let d = reg v j
            if load then
                emit ("mov.b32 " + (string (d)) + ", 0")
                emit ("@p ld." + (string (space)) + ".b32 " + (string (d)) + ", [" + (string (address)) + "+" + (string (4*j)) + "]")
                if kind = Bool then
                    emit ("set.ne.u32.u32 " + (string (d)) + ", " + (string (d)) + ", 0")
                    emit ("and.b32 " + (string (d)) + ", " + (string (d)) + ", 1")
            else emit ("@p st." + (string (space)) + ".b32 [" + (string (address)) + "+" + (string (4*j)) + "], " + (string (d)))
    let atomic resource off v t op src =
        require (value src = t) "Atomic type mismatch"
        let data = word src
        let space,address = access resource (Some off) t
        let code =
            match op with
            | AAdd -> "add.u32" | AAnd -> "and.b32" | AOr -> "or.b32"
            | AXor -> "xor.b32" | AXchg -> "exch.b32"
            | AMin -> "min." + suffix (fst (shape t))
            | AMax -> "max." + suffix (fst (shape t))
        emit ("mov.b32 " + (string (reg v 0)) + ", 0")
        emit ("@p atom." + (string (space)) + "." + (string (code)) + " " + (string (reg v 0)) + ", [" + (string (address)) + "], " + (string (data)))

    let binary v t op a b =
        let sa,na = shape (value a)
        let sb,nb = shape (value b)
        let n = max na nb
        require (sa = sb && (na = nb || na = 1 || nb = 1)) "Binary operand mismatch"
        let s = suffix sa
        let fp = sa = F32
        let integer = sa = I32 || sa = U32
        let cmp =
            match op with
            | BinOp.Eq -> "eq" | BinOp.Ne -> if fp then "neu" else "ne"
            | BinOp.Lt -> "lt" | BinOp.Le -> "le" | BinOp.Gt -> "gt" | BinOp.Ge -> "ge"
            | _ -> ""
        if op = BinOp.Dot then
            require (fp && na = nb && t = Scalar F32) "Invalid dot product"
            emit ("mul.rn.f32 " + (string (reg v 0)) + ", " + (string (reg a 0)) + ", " + (string (reg b 0)))
            for j in 1 .. n-1 do
                emit ("mul.rn.f32 tmp, " + (string (reg a j)) + ", " + (string (reg b j)))
                emit ("add.rn.f32 " + (string (reg v 0)) + ", " + (string (reg v 0)) + ", tmp")
        else
            let result = if cmp = "" then sa else Bool
            require (shape t = (result,n)) "Binary result type mismatch"
            for j in 0 .. n-1 do
                let d,l,r = reg v j, reg a (min j (na-1)), reg b (min j (nb-1))
                let bin code = emit ((string (code)) + " " + (string (d)) + ", " + (string (l)) + ", " + (string (r)))
                match op with
                | _ when cmp <> "" ->
                    emit ("setp." + (string (cmp)) + "." + (string (s)) + " p, " + (string (l)) + ", " + (string (r)))
                    emit ("selp.u32 " + (string (d)) + ", 1, 0, p")
                | BinOp.And when not fp -> bin "and.b32"
                | BinOp.Or when not fp -> bin "or.b32"
                | BinOp.Xor when not fp -> bin "xor.b32"
                | BinOp.Add when sa <> Bool -> bin (if fp then "add.rn.f32" else "add.u32")
                | BinOp.Sub when sa <> Bool -> bin (if fp then "sub.rn.f32" else "sub.u32")
                | BinOp.Mul when sa <> Bool -> bin (if fp then "mul.rn.f32" else "mul.lo.u32")
                | BinOp.Div when sa <> Bool -> bin (if fp then "div.rn.f32" else "div." + s)
                | BinOp.Rem when integer -> bin ("rem." + s)
                | BinOp.Min when sa <> Bool -> bin ("min." + s)
                | BinOp.Max when sa <> Bool -> bin ("max." + s)
                | (BinOp.Shl | BinOp.LShr | BinOp.AShr) when integer ->
                    let code = if op = BinOp.Shl then "shl.b32" elif op = BinOp.LShr then "shr.u32" else "shr.s32"
                    emit ("and.b32 tmp, " + (string (r)) + ", 31")
                    emit ((string (code)) + " " + (string (d)) + ", " + (string (l)) + ", tmp")
                | _ -> reject (sprintf "Unsupported %s binary operation %s" (Print.scalarTy sa) (Print.binOp op))
    let unary v t op a =
        let src,n = shape (value a)
        let dst,m = shape t
        require (m = n) "Unary width mismatch"
        let code =
            match op,src,dst with
            | UnOp.FToI,F32,I32 -> "cvt.rzi.s32.f32"
            | UnOp.FToU,F32,U32 -> "cvt.rzi.u32.f32"
            | UnOp.IToF,I32,F32 -> "cvt.rn.f32.s32"
            | UnOp.UToF,U32,F32 -> "cvt.rn.f32.u32"
            | UnOp.BitcastFToI,F32,I32 | UnOp.BitcastFToU,F32,U32
            | UnOp.BitcastIToF,I32,F32 | UnOp.BitcastUToF,U32,F32 -> "mov.b32"
            | _ when src <> dst -> reject "Unary type mismatch"
            | UnOp.Not,Bool,_ -> "xor.b32"
            | UnOp.BitNot,(I32 | U32),_ -> "not.b32"
            | UnOp.Neg,(I32 | U32),_ -> "neg.s32"
            | UnOp.Abs,I32,_ -> "abs.s32"
            | UnOp.Abs,U32,_ -> "mov.b32"
            | UnOp.Neg,F32,_ -> "neg.f32"
            | UnOp.Abs,F32,_ -> "abs.f32"
            | UnOp.Sqrt,F32,_ -> "sqrt.rn.f32"
            | UnOp.Rcp,F32,_ -> "rcp.rn.f32"
            | UnOp.Floor,F32,_ -> "cvt.rmi.f32.f32"
            | UnOp.Ceil,F32,_ -> "cvt.rpi.f32.f32"
            | UnOp.Trunc,F32,_ -> "cvt.rzi.f32.f32"
            | UnOp.Round,F32,_ -> "cvt.rni.f32.f32"
            | _ -> reject (sprintf "Unsupported %s unary operation %s" (Print.scalarTy src) (Print.unOp op))
        for j in 0 .. n-1 do
            let rhs = if op = UnOp.Not then ", 1" else ""
            emit ((string (code)) + " " + (string (reg v j)) + ", " + (string (reg a j)) + (string (rhs)))

    let mutable nextLabel = 0
    let label () =
        nextLabel <- nextLabel + 1
        ("L" + (string (nextLabel)))
    let rec block loop (body:Block) =
        let scope = ResizeArray<ValueId>()
        let define v t =
            require (v >= 0 && v < k.NextId) "Value ID outside kernel allocation"
            types.Add(v,t)
            scope.Add v
            for j in 0 .. snd (shape t)-1 do emit (".reg .b32 " + (string (reg v j)))
        for instr in body.Instrs do
            match instr with
            | Instr.Const(v,t,c) ->
                define v t
                let s,n = shape t
                let constants = match c with CVec cs -> cs | _ -> [c]
                require (constants.Length = n) "Constant width mismatch"
                constants |> List.iteri (fun j item -> emit (sprintf "mov.b32 %s, 0x%08x" (reg v j) (bits s item)))
            | Instr.LoadBuiltin(v,t,b) ->
                define v t
                let dst = word v
                let name,axis = builtin b
                if name = "global" then
                    emit (sprintf "mov.u32 %s, %%ctaid.%s" dst axis)
                    emit (sprintf "mov.u32 tmp, %%ntid.%s" axis)
                    emit (sprintf "mov.u32 idx, %%tid.%s" axis)
                    emit ("mad.lo.u32 " + (string (dst)) + ", " + (string (dst)) + ", tmp, idx")
                else emit (sprintf "mov.u32 %s, %%%s.%s" dst name axis)
            | Instr.Bin(v,t,op,a,b) -> define v t; binary v t op a b
            | Instr.Un(v,t,op,a) -> define v t; unary v t op a
            | Instr.Compose(v,t,items) ->
                define v t
                let s,n = shape t
                let mutable i = 0
                for a in items do
                    let kind,width = shape (value a)
                    require (s = kind) "Compose type mismatch"
                    for j in 0 .. width-1 do
                        emit ("mov.b32 " + (string (reg v i)) + ", " + (string (reg a j)))
                        i <- i+1
                require (i = n) "Compose width mismatch"
            | Instr.Extract(v,t,a,j) ->
                define v t
                let s,n = shape (value a)
                require (j >= 0 && j < n && t = Scalar s) "Invalid extract"
                emit ("mov.b32 " + (string (reg v 0)) + ", " + (string (reg a j)))
            | Instr.Insert(v,t,a,i,b) ->
                define v t
                let s,n = shape t
                require (i >= 0 && i < n && value a = t && value b = Scalar s) "Invalid insert"
                for j in 0 .. n-1 do
                    let src = if i = j then reg b 0 else reg a j
                    emit ("mov.b32 " + (string (reg v j)) + ", " + (string (src)))
            | Instr.Select(v,t,c,a,b) ->
                define v t
                let kind,m = shape (value c)
                let _,n = shape t
                require (value a = t && value b = t && kind = Bool && (m = 1 || m = n)) "Invalid select"
                for j in 0 .. n-1 do
                    emit ("setp.ne.u32 p, " + (string (reg c (min j (m-1)))) + ", 0")
                    emit ("selp.b32 " + (string (reg v j)) + ", " + (string (reg a j)) + ", " + (string (reg b j)) + ", p")
            | Instr.AllocLocal(v,t) ->
                define v t
                locals.Add v |> ignore
                for j in 0 .. snd (shape t)-1 do emit ("mov.b32 " + (string (reg v j)) + ", 0")
            | Instr.LoadLocal(v,t,slot) -> define v t; copy v slot t
            | Instr.StoreLocal(slot,v) -> copy slot v (value v)
            | Instr.LoadUniform(v,t,s,b) -> define v t; memory true (Some (Uniform(s,b))) None v
            | Instr.LoadUniformOffset(v,t,s,b,o) -> define v t; memory true (Some (Uniform(s,b))) (Some o) v
            | Instr.LoadBuffer(v,t,b,o) -> define v t; memory true (Some (Storage b)) (Some o) v
            | Instr.StoreBuffer(b,o,v) -> memory false (Some (Storage b)) (Some o) v
            | Instr.LoadShared(v,t,o) -> define v t; memory true None (Some o) v
            | Instr.StoreShared(o,v) -> memory false None (Some o) v
            | Instr.AtomicBuffer(v,t,op,b,o,a) -> define v t; atomic (Some (Storage b)) o v t op a
            | Instr.AtomicShared(v,t,op,o,a) -> define v t; atomic None o v t op a
            | Instr.Barrier -> emit "bar.sync 0"
            | Instr.If(c,yes,no) ->
                let other,finish = label(),label()
                condition c
                emit ("@!p bra " + (string (other)))
                block loop yes
                emit ("bra " + (string (finish)))
                line (other + ":")
                block loop no
                line (finish + ":")
            | Instr.Loop body ->
                let start,finish = label(),label()
                line (start + ":")
                block (start,finish) body
                emit ("bra " + (string (start)))
                line (finish + ":")
            | Instr.Break -> emit ("bra " + snd loop)
            | Instr.Continue -> emit ("bra " + fst loop)
            | Instr.Return -> emit "ret"
            | _ -> reject "Only compute buffer, uniform and shared-memory operations are supported"
        for v in scope do types.Remove v |> ignore
    block ("","") k.Body
    emit "ret"
    line "}"
    { Target=target; Entry=entry; LocalSize=(x,y,z); Resources=resources; Ptx=text.ToString() }

/// Compile to virtual ISA for CUDA module loading or ptxas -arch=<architecture>.
/// As with CUDA, every live thread in a CTA must reach the same barriers.
let compile target kernel =
    match Validate.kernel kernel with
    | Error e -> Error ("IR validation: " + e)
    | Ok () ->
        try
            Ok (lower target (Lower.matrixProducts kernel))
        with Unsupported message -> Error message
