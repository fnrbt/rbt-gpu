module Gpu.Wgsl

// Pure-F# WGSL -> Gpu.Ir compiler.
//
// Supports @vertex, @fragment, and @compute @workgroup_size(...) entry points,
// structs, @group/@binding uniform/storage/texture_2d/sampler resources,
// var<workgroup> shared memory, @location/@builtin stage I/O (both direct and
// struct-wrapped), matrices, swizzles, control flow (if/for/while/loop/switch),
// user helper functions, atomics, barriers, and standard WGSL built-ins.

open System
open System.Collections.Generic
open System.Globalization
open Gpu.Ir
open Gpu.Glsl

type WgslBindingKind =
    | UniformBuffer
    | StorageBuffer of readOnly: bool
    | SampledTexture2D
    | Sampler

type WgslBinding = {
    Group: int
    Binding: int
    Name: string
    Kind: WgslBindingKind
    ByteSize: int
}

type WgslEntryPoint = {
    Name: string
    Stage: Stage
    Kernel: Kernel
    Inputs: ActiveAttrib list
    Outputs: ActiveAttrib list
    Bindings: WgslBinding list
}

type CompiledModule = {
    EntryPoints: WgslEntryPoint list
}

exception private WgslError of string
let private fail msg = raise (WgslError msg)

// --- Types ------------------------------------------------------------------

type private WType =
    | WVoid
    | WBool | WI32 | WU32 | WF32
    | WVec of ScalarTy * int
    | WMat of cols: int * rows: int
    | WArray of WType * int option  // None = runtime-sized array
    | WTexture2D
    | WSampler
    | WAtomic of ScalarTy
    | WStruct of name: string * (string * WType * int option * string option) list // (field, ty, loc, builtin)

let private alignUp (v: int) (a: int) =
    if a <= 1 then v else ((v + a - 1) / a) * a

let rec private wAlign (t: WType) : int =
    match t with
    | WBool | WI32 | WU32 | WF32 | WAtomic _ -> 4
    | WVec(_, 2) -> 8
    | WVec(_, 3) | WVec(_, 4) -> 16
    | WMat(_, 2) -> 8
    | WMat _ -> 16
    | WArray(el, _) -> wAlign el
    | WStruct(_, fs) -> fs |> List.fold (fun a (_, ft, _, _) -> max a (wAlign ft)) 4
    | _ -> 4

let rec private wSize (t: WType) : int =
    match t with
    | WBool | WI32 | WU32 | WF32 | WAtomic _ -> 4
    | WVec(_, n) -> n * 4
    | WMat(c, r) -> c * (if r = 2 then 8 else 16)
    | WArray(el, Some n) -> n * alignUp (wSize el) (wAlign el)
    | WArray(_, None) -> 0
    | WStruct(_, fs) ->
        let mutable off = 0
        for (_, ft, _, _) in fs do
            off <- alignUp off (wAlign ft)
            off <- off + wSize ft
        alignUp off (wAlign t)
    | _ -> 0

let private irTyOf = function
    | WBool -> Some (Scalar Bool)
    | WI32 -> Some (Scalar I32)
    | WU32 -> Some (Scalar U32)
    | WF32 -> Some (Scalar F32)
    | WVec(s, n) -> Some (Vec(s, n))
    | WAtomic s -> Some (Scalar s)
    | _ -> None

let rec private toGlslTy = function
    | WVoid -> GVoid | WBool -> GBool | WI32 -> GInt | WU32 -> GUint | WF32 -> GFloat
    | WVec(s, n) -> GVec(s, n)
    | WMat(c, r) -> GMat(c, r)
    | WTexture2D -> GSampler2D
    | WSampler -> GSampler2D
    | WArray(el, Some n) -> GArray(toGlslTy el, n)
    | WArray(el, None) -> GArray(toGlslTy el, 0)
    | WAtomic I32 -> GInt | WAtomic _ -> GUint
    | WStruct(n, fs) -> GStruct(n, fs |> List.map (fun (fn, ft, _, _) -> fn, toGlslTy ft))

let private irBuiltinOfName (stage: Stage) (name: string) : Builtin option =
    match name with
    | "position" ->
        match stage with
        | Vertex -> Some Builtin.Position
        | Fragment -> Some Builtin.FragCoord
        | _ -> None
    | "vertex_index" -> Some Builtin.VertexIndex
    | "instance_index" -> Some Builtin.InstanceIndex
    | "front_facing" -> Some Builtin.FrontFacing
    | "frag_depth" -> Some Builtin.FragDepth
    | "local_invocation_id" -> Some Builtin.WorkitemIdX
    | "workgroup_id" -> Some Builtin.WorkgroupIdX
    | "global_invocation_id" -> Some Builtin.GlobalInvocationIdX
    | "num_workgroups" -> Some Builtin.NumWorkgroupsX
    | _ -> None

// --- Lexer ------------------------------------------------------------------

type private Tok =
    | TIdent of string
    | TInt of int32
    | TUint of uint32
    | TFloat of float32
    | TBool of bool
    | TPunct of string
    | TEOF

let private tokenize (src: string) : Tok[] =
    let toks = List<Tok>()
    let mutable i = 0
    let n = src.Length
    let two = set [ "->"; "<<"; ">>"; "<="; ">="; "=="; "!="; "&&"; "||"; "+="; "-="; "*="; "/="; "%="; "&="; "|="; "^="; "++"; "--" ]
    while i < n do
        let c = src.[i]
        if Char.IsWhiteSpace c then i <- i + 1
        elif i + 1 < n && c = '/' && src.[i + 1] = '/' then
            i <- i + 2
            while i < n && src.[i] <> '\n' do i <- i + 1
        elif i + 1 < n && c = '/' && src.[i + 1] = '*' then
            let mutable depth = 1
            i <- i + 2
            while i + 1 < n && depth > 0 do
                if src.[i] = '/' && src.[i + 1] = '*' then depth <- depth + 1; i <- i + 2
                elif src.[i] = '*' && src.[i + 1] = '/' then depth <- depth - 1; i <- i + 2
                else i <- i + 1
        elif Char.IsLetter c || c = '_' then
            let s = i
            while i < n && (Char.IsLetterOrDigit src.[i] || src.[i] = '_') do i <- i + 1
            let w = src.Substring(s, i - s)
            if w = "true" then toks.Add(TBool true)
            elif w = "false" then toks.Add(TBool false)
            else toks.Add(TIdent w)
        elif Char.IsDigit c || (c = '.' && i + 1 < n && Char.IsDigit src.[i + 1]) then
            let s = i
            let mutable isFloat = false
            let mutable isHex = false
            if c = '0' && i + 1 < n && (src.[i + 1] = 'x' || src.[i + 1] = 'X') then
                isHex <- true; i <- i + 2
                while i < n && ((src.[i] >= '0' && src.[i] <= '9') || (src.[i] >= 'a' && src.[i] <= 'f') || (src.[i] >= 'A' && src.[i] <= 'F')) do i <- i + 1
            else
                while i < n && Char.IsDigit src.[i] do i <- i + 1
                if i < n && src.[i] = '.' then
                    isFloat <- true; i <- i + 1
                    while i < n && Char.IsDigit src.[i] do i <- i + 1
                if i < n && (src.[i] = 'e' || src.[i] = 'E') then
                    isFloat <- true; i <- i + 1
                    if i < n && (src.[i] = '+' || src.[i] = '-') then i <- i + 1
                    while i < n && Char.IsDigit src.[i] do i <- i + 1
            let mutable isUint = false
            if i < n && (src.[i] = 'f' || src.[i] = 'h') then isFloat <- true; i <- i + 1
            elif i < n && src.[i] = 'u' then isUint <- true; i <- i + 1
            elif i < n && src.[i] = 'i' then i <- i + 1
            let raw = src.Substring(s, i - s).TrimEnd('f', 'h', 'u', 'i')
            if isFloat then toks.Add(TFloat (Single.Parse(raw, CultureInfo.InvariantCulture)))
            elif isHex then
                let u = Convert.ToUInt32(raw.Substring 2, 16)
                if isUint then toks.Add(TUint u) else toks.Add(TInt (int32 u))
            elif isUint then toks.Add(TUint (UInt32.Parse(raw, CultureInfo.InvariantCulture)))
            else toks.Add(TInt (int32 (Int64.Parse(raw, CultureInfo.InvariantCulture))))
        elif i + 1 < n && two.Contains(src.Substring(i, 2)) then
            toks.Add(TPunct (src.Substring(i, 2))); i <- i + 2
        else
            toks.Add(TPunct (string c)); i <- i + 1
    toks.Add TEOF
    toks.ToArray()

// --- AST --------------------------------------------------------------------

type private Attr = string * string list

type private TypeRef =
    | TRName of string * TypeRef list * int option // (name, genericTypeArgs, optArrayLen)

type private Expr =
    | EBool of bool
    | EInt of int32
    | EUint of uint32
    | EFloat of float32
    | EIdent of string
    | ECall of string * TypeRef list * Expr list
    | EMember of Expr * string
    | EIndex of Expr * Expr
    | EUnary of string * Expr
    | EBinary of string * Expr * Expr

type private Stmt =
    | SBlock of Stmt list
    | SLet of string * TypeRef option * Expr
    | SVar of string * TypeRef option * Expr option
    | SAssign of string * Expr * Expr
    | SIncDec of string * Expr
    | SExpr of Expr
    | SIf of Expr * Stmt list * Stmt option
    | SFor of Stmt option * Expr option * Stmt option * Stmt list
    | SWhile of Expr * Stmt list
    | SLoop of Stmt list
    | SSwitch of Expr * (Expr option list * Stmt list) list
    | SBreak
    | SContinue
    | SReturn of Expr option
    | SDiscard
    | SEmpty

type private StructFieldAst = { Attrs: Attr list; Name: string; Type: TypeRef }
type private StructAst = { Name: string; Fields: StructFieldAst list }

type private GlobalAst = {
    Attrs: Attr list
    AddrSpace: string // "uniform", "storage", "workgroup", "private", "handle", "const"
    ReadOnly: bool
    Name: string
    Type: TypeRef option
    Init: Expr option
}

type private ParamAst = { Attrs: Attr list; Name: string; Type: TypeRef }
type private FuncAst = {
    Attrs: Attr list
    Name: string
    Params: ParamAst list
    RetAttrs: Attr list
    RetTy: TypeRef option
    Body: Stmt list
}

type private TopItem =
    | TIStruct of StructAst
    | TIGlobal of GlobalAst
    | TIFunc of FuncAst

// --- Parser -----------------------------------------------------------------

let private parse (toks: Tok[]) : TopItem list =
    let mutable p = 0
    let peek () = if p < toks.Length then toks.[p] else TEOF
    let peekAt k = if p + k < toks.Length then toks.[p + k] else TEOF
    let eat () = let t = peek () in p <- p + 1; t
    let isP s = match peek () with TPunct x -> x = s | _ -> false
    let isI s = match peek () with TIdent x -> x = s | _ -> false
    let tryP s = if isP s then (p <- p + 1; true) else false
    let expectP s =
        match eat () with
        | TPunct x when x = s -> ()
        | t -> fail (sprintf "expected '%s', got %A" s t)
    let expectI () =
        match eat () with
        | TIdent s -> s
        | t -> fail (sprintf "expected identifier, got %A" t)

    let parseAttrs () : Attr list =
        let acc = List<Attr>()
        while tryP "@" do
            let name = expectI ()
            let args = List<string>()
            if tryP "(" then
                while not (isP ")") && peek () <> TEOF do
                    match eat () with
                    | TIdent s -> args.Add s
                    | TInt i -> args.Add (string i)
                    | TUint u -> args.Add (string u)
                    | TPunct "," -> ()
                    | other -> args.Add (sprintf "%A" other)
                expectP ")"
            acc.Add(name, List.ofSeq args)
        List.ofSeq acc

    let rec parseTypeRef () : TypeRef =
        let name = expectI ()
        if tryP "<" then
            let targs = List<TypeRef>()
            let mutable arrLen = None
            targs.Add(parseTypeRef ())
            if tryP "," then
                if name = "array" then
                    match peek () with
                    | TInt i -> eat () |> ignore; arrLen <- Some i
                    | TUint u -> eat () |> ignore; arrLen <- Some (int u)
                    | _ -> targs.Add(parseTypeRef ())
                else
                    targs.Add(parseTypeRef ())
            tryP "," |> ignore
            expectP ">"
            TRName(name, List.ofSeq targs, arrLen)
        else
            TRName(name, [], None)

    let rec parseExpr () = parseLogOr ()
    and parseBin next ops =
        let mutable l = next ()
        while (match peek () with TPunct op -> List.contains op ops | _ -> false) do
            let op = match eat () with TPunct s -> s | _ -> ""
            l <- EBinary(op, l, next ())
        l
    and parseLogOr () = parseBin parseLogAnd [ "||" ]
    and parseLogAnd () = parseBin parseBitOr [ "&&" ]
    and parseBitOr () = parseBin parseBitXor [ "|" ]
    and parseBitXor () = parseBin parseBitAnd [ "^" ]
    and parseBitAnd () = parseBin parseEq [ "&" ]
    and parseEq () = parseBin parseRel [ "=="; "!=" ]
    and parseRel () = parseBin parseShift [ "<"; ">"; "<="; ">=" ]
    and parseShift () = parseBin parseAdd [ "<<"; ">>" ]
    and parseAdd () = parseBin parseMul [ "+"; "-" ]
    and parseMul () = parseBin parseUnary [ "*"; "/"; "%" ]
    and parseUnary () =
        match peek () with
        | TPunct op when op = "-" || op = "!" || op = "~" ->
            eat () |> ignore
            EUnary(op, parseUnary ())
        | TPunct "&" | TPunct "*" ->
            // Ignore pointer address-of/deref tokens in simple WGSL calls (e.g., atomicAdd(&buf[i], v))
            eat () |> ignore
            parseUnary ()
        | _ -> parsePostfix ()
    and parsePostfix () =
        let mutable e = parsePrimary ()
        let mutable cont = true
        while cont do
            match peek () with
            | TPunct "." ->
                eat () |> ignore
                e <- EMember(e, expectI ())
            | TPunct "[" ->
                eat () |> ignore
                let idx = parseExpr ()
                expectP "]"
                e <- EIndex(e, idx)
            | TPunct "<" ->
                // Check for generic constructor / bitcast<T>(...)
                match e with
                | EIdent name when name = "vec2" || name = "vec3" || name = "vec4" || name = "mat2x2" || name = "mat3x3" || name = "mat4x4" || name = "bitcast" || name = "array" ->
                    let save = p
                    try
                        eat () |> ignore
                        let ta = parseTypeRef ()
                        tryP "," |> ignore
                        if tryP ">" && tryP "(" then
                            let args = parseArgList ()
                            e <- ECall(name, [ ta ], args)
                        else
                            p <- save; cont <- false
                    with _ -> p <- save; cont <- false
                | _ -> cont <- false
            | TPunct "(" ->
                eat () |> ignore
                let args = parseArgList ()
                match e with
                | EIdent name -> e <- ECall(name, [], args)
                | _ -> fail (sprintf "invalid call target %A" e)
            | _ -> cont <- false
        e
    and parseArgList () =
        let args = List<Expr>()
        if not (isP ")") then
            args.Add(parseExpr ())
            while tryP "," do
                if not (isP ")") then args.Add(parseExpr ())
        expectP ")"
        List.ofSeq args
    and parsePrimary () =
        match eat () with
        | TBool b -> EBool b
        | TInt i -> EInt i
        | TUint u -> EUint u
        | TFloat f -> EFloat f
        | TIdent s -> EIdent s
        | TPunct "(" ->
            let e = parseExpr ()
            expectP ")"
            e
        | t -> fail (sprintf "unexpected token in WGSL expression: %A" t)

    let parseOptType () =
        if tryP ":" then Some (parseTypeRef ()) else None

    let rec parseStmt () : Stmt =
        if tryP ";" then SEmpty
        elif isP "{" then SBlock (parseBlock ())
        elif isI "let" || isI "const" then
            eat () |> ignore
            let name = expectI ()
            let ty = parseOptType ()
            expectP "="
            let init = parseExpr ()
            tryP ";" |> ignore
            SLet(name, ty, init)
        elif isI "var" then
            eat () |> ignore
            if tryP "<" then
                while not (tryP ">") && peek () <> TEOF do eat () |> ignore
            let name = expectI ()
            let ty = parseOptType ()
            let init = if tryP "=" then Some (parseExpr ()) else None
            tryP ";" |> ignore
            SVar(name, ty, init)
        elif isI "if" then
            eat () |> ignore
            let cond = parseExpr ()
            let t = parseBlock ()
            let e =
                if isI "else" then
                    eat () |> ignore
                    if isI "if" then Some (parseStmt ())
                    else Some (SBlock (parseBlock ()))
                else None
            SIf(cond, t, e)
        elif isI "for" then
            eat () |> ignore
            expectP "("
            let init = if tryP ";" then None else let s = parseStmt () in Some s
            let cond = if isP ";" then None else Some (parseExpr ())
            expectP ";"
            let step =
                if isP ")" then None
                else
                    let lhs = parseExpr ()
                    match peek () with
                    | TPunct op when op = "=" || op = "+=" || op = "-=" || op = "*=" || op = "/=" || op = "%=" || op = "&=" || op = "|=" || op = "^=" ->
                        eat () |> ignore
                        Some (SAssign(op, lhs, parseExpr ()))
                    | TPunct ("++" | "--" as op) ->
                        eat () |> ignore
                        Some (SIncDec(op, lhs))
                    | _ -> Some (SExpr lhs)
            expectP ")"
            SFor(init, cond, step, parseBlock ())
        elif isI "while" then
            eat () |> ignore
            let c = parseExpr ()
            SWhile(c, parseBlock ())
        elif isI "loop" then
            eat () |> ignore
            SLoop (parseBlock ())
        elif isI "switch" then
            eat () |> ignore
            let scr = parseExpr ()
            expectP "{"
            let cases = List<Expr option list * Stmt list>()
            while not (isP "}") && peek () <> TEOF do
                let labels = List<Expr option>()
                if isI "case" then
                    eat () |> ignore
                    let mutable more = true
                    while more do
                        if isI "default" then eat () |> ignore; labels.Add None
                        else labels.Add(Some (parseExpr ()))
                        more <- tryP ","
                    tryP ":" |> ignore
                elif isI "default" then
                    eat () |> ignore
                    tryP ":" |> ignore
                    labels.Add None
                else fail "expected case/default in WGSL switch"
                let body = parseBlock ()
                cases.Add(List.ofSeq labels, body)
            expectP "}"
            SSwitch(scr, List.ofSeq cases)
        elif isI "break" then eat () |> ignore; tryP ";" |> ignore; SBreak
        elif isI "continue" then eat () |> ignore; tryP ";" |> ignore; SContinue
        elif isI "discard" then eat () |> ignore; tryP ";" |> ignore; SDiscard
        elif isI "return" then
            eat () |> ignore
            if tryP ";" then SReturn None
            else
                let e = parseExpr ()
                tryP ";" |> ignore
                SReturn (Some e)
        else
            let lhs = parseExpr ()
            match peek () with
            | TPunct op when op = "=" || op = "+=" || op = "-=" || op = "*=" || op = "/=" || op = "%=" || op = "&=" || op = "|=" || op = "^=" || op = "<<=" || op = ">>=" ->
                eat () |> ignore
                let rhs = parseExpr ()
                tryP ";" |> ignore
                SAssign(op, lhs, rhs)
            | TPunct ("++" | "--" as op) ->
                eat () |> ignore
                tryP ";" |> ignore
                SIncDec(op, lhs)
            | _ ->
                tryP ";" |> ignore
                SExpr lhs
    and parseBlock () : Stmt list =
        expectP "{"
        let ss = List<Stmt>()
        while not (isP "}") && peek () <> TEOF do
            ss.Add(parseStmt ())
        expectP "}"
        List.ofSeq ss

    let items = List<TopItem>()
    while peek () <> TEOF do
        if tryP ";" then () else
        let attrs = parseAttrs ()
        if isI "struct" then
            eat () |> ignore
            let name = expectI ()
            expectP "{"
            let fs = List<StructFieldAst>()
            while not (isP "}") && peek () <> TEOF do
                let fa = parseAttrs ()
                let fn = expectI ()
                expectP ":"
                let ft = parseTypeRef ()
                tryP "," |> ignore
                fs.Add { Attrs = fa; Name = fn; Type = ft }
            expectP "}"
            tryP ";" |> ignore
            items.Add(TIStruct { Name = name; Fields = List.ofSeq fs })
        elif isI "var" then
            eat () |> ignore
            let mutable addr = "handle"
            let mutable ro = true
            if tryP "<" then
                addr <- expectI ()
                if tryP "," then
                    let acc = expectI ()
                    ro <- (acc = "read")
                expectP ">"
            let name = expectI ()
            let ty = parseOptType ()
            let init = if tryP "=" then Some (parseExpr ()) else None
            tryP ";" |> ignore
            items.Add(TIGlobal { Attrs = attrs; AddrSpace = addr; ReadOnly = ro; Name = name; Type = ty; Init = init })
        elif isI "const" || isI "override" then
            eat () |> ignore
            let name = expectI ()
            let ty = parseOptType ()
            let init = if tryP "=" then Some (parseExpr ()) else None
            tryP ";" |> ignore
            items.Add(TIGlobal { Attrs = attrs; AddrSpace = "const"; ReadOnly = true; Name = name; Type = ty; Init = init })
        elif isI "fn" then
            eat () |> ignore
            let name = expectI ()
            expectP "("
            let ps = List<ParamAst>()
            while not (isP ")") && peek () <> TEOF do
                let pa = parseAttrs ()
                let pn = expectI ()
                expectP ":"
                let pt = parseTypeRef ()
                tryP "," |> ignore
                ps.Add { Attrs = pa; Name = pn; Type = pt }
            expectP ")"
            let retAttrs, retTy =
                if tryP "->" then
                    let ra = parseAttrs ()
                    ra, Some (parseTypeRef ())
                else [], None
            let body = parseBlock ()
            items.Add(TIFunc { Attrs = attrs; Name = name; Params = List.ofSeq ps; RetAttrs = retAttrs; RetTy = retTy; Body = body })
        elif isI "enable" || isI "alias" then
            while not (tryP ";") && peek () <> TEOF do eat () |> ignore
        else
            fail (sprintf "unexpected top-level token in WGSL: %A" (peek ()))
    List.ofSeq items

// --- Type resolution --------------------------------------------------------

let private findAttrInt (attrs: Attr list) (name: string) : int option =
    attrs |> List.tryPick (fun (n, args) ->
        if n = name && not args.IsEmpty then
            match Int32.TryParse args.Head with true, v -> Some v | _ -> None
        else None)

let private findAttrStr (attrs: Attr list) (name: string) : string option =
    attrs |> List.tryPick (fun (n, args) -> if n = name && not args.IsEmpty then Some args.Head else None)

let private findWorkgroupSize (attrs: Attr list) : int * int * int =
    match attrs |> List.tryFind (fun (n, _) -> n = "workgroup_size") with
    | None -> 1, 1, 1
    | Some (_, args) ->
        let g i = if i < args.Length then (match Int32.TryParse args.[i] with true, v -> v | _ -> 1) else 1
        g 0, g 1, g 2

let rec private resolveType (structs: Dictionary<string, StructAst>) (tr: TypeRef) : WType =
    let (TRName(name, args, arrLen)) = tr
    match name with
    | "bool" -> WBool | "i32" -> WI32 | "u32" -> WU32 | "f32" -> WF32
    | "vec2f" -> WVec(F32, 2) | "vec3f" -> WVec(F32, 3) | "vec4f" -> WVec(F32, 4)
    | "vec2i" -> WVec(I32, 2) | "vec3i" -> WVec(I32, 3) | "vec4i" -> WVec(I32, 4)
    | "vec2u" -> WVec(U32, 2) | "vec3u" -> WVec(U32, 3) | "vec4u" -> WVec(U32, 4)
    | "vec2b" -> WVec(Bool, 2) | "vec3b" -> WVec(Bool, 3) | "vec4b" -> WVec(Bool, 4)
    | "mat2x2f" -> WMat(2, 2) | "mat3x3f" -> WMat(3, 3) | "mat4x4f" -> WMat(4, 4)
    | "vec2" | "vec3" | "vec4" ->
        let n = int (name.[3] - '0')
        let s =
            match args with
            | [ a ] ->
                match resolveType structs a with
                | WF32 -> F32 | WI32 -> I32 | WU32 -> U32 | WBool -> Bool
                | _ -> F32
            | _ -> F32
        WVec(s, n)
    | "mat2x2" -> WMat(2, 2) | "mat3x3" -> WMat(3, 3) | "mat4x4" -> WMat(4, 4)
    | "mat2x3" -> WMat(2, 3) | "mat2x4" -> WMat(2, 4)
    | "mat3x2" -> WMat(3, 2) | "mat3x4" -> WMat(3, 4)
    | "mat4x2" -> WMat(4, 2) | "mat4x3" -> WMat(4, 3)
    | "array" ->
        match args with
        | el :: _ -> WArray(resolveType structs el, arrLen)
        | [] -> fail "array<> requires element type"
    | "atomic" ->
        match args with
        | [ a ] -> match resolveType structs a with WI32 -> WAtomic I32 | _ -> WAtomic U32
        | _ -> WAtomic U32
    | "texture_2d" -> WTexture2D
    | "sampler" -> WSampler
    | other ->
        match structs.TryGetValue other with
        | true, sd ->
            let fs = sd.Fields |> List.map (fun f ->
                f.Name, resolveType structs f.Type, findAttrInt f.Attrs "location", findAttrStr f.Attrs "builtin")
            WStruct(other, fs)
        | _ -> fail (sprintf "unknown WGSL type '%s'" other)

// --- Lowering ---------------------------------------------------------------

type private RVal =
    | RVal of ValueId * Ty
    | RMat of (ValueId * int) list
    | RTex of int
    | RSamp of int
    | RArray of RVal[]
    | RStruct of string * (string * RVal) list
    | RVoid

type private Storage =
    | SLocal of ValueId * Ty
    | SMat of (ValueId * int) list
    | SArray of Storage[]
    | SStruct of string * (string * Storage) list
    | SUniform of binding: int * baseOff: int * WType
    | SBuffer of binding: int * elemTy: WType
    | SShared of elemTy: WType
    | STex of int
    | SSamp of int
    | SInput of loc: int * Ty
    | SOutput of loc: int * Ty
    | SBuiltinIn of Builtin * Ty
    | SBuiltinOut of Builtin * Ty
    | SBuiltinVec3 of Builtin * Builtin * Builtin

let private swizzleIdx = function
    | 'x' | 'r' -> 0 | 'y' | 'g' -> 1 | 'z' | 'b' -> 2 | 'w' | 'a' -> 3
    | c -> fail (sprintf "invalid WGSL swizzle '%c'" c)

let private tyOfR = function RVal(_, t) -> t | _ -> fail "expected scalar or vector"
let private scalarOf = function Scalar s | Vec(s, _) -> s | _ -> fail "unexpected ptr"
let private countOf = function Scalar _ -> 1 | Vec(_, n) -> n | _ -> 1

let private compileOne (structs: Dictionary<string, StructAst>) (globals: GlobalAst list) (funcs: FuncAst list) (ep: FuncAst) (stage: Stage) : WgslEntryPoint =
    let b = Builder()
    let inputs = List<ActiveAttrib>()
    let outputs = List<ActiveAttrib>()
    let uniDecls = List<UniformDecl>()
    let bufDecls = List<BufferDecl>()
    let texDecls = List<TextureDecl>()
    let bindings = List<WgslBinding>()
    let mutable sharedBytes = 0

    let scopes = Stack<Dictionary<string, Storage>>()
    let pushScope () = scopes.Push(Dictionary<string, Storage>())
    let popScope () = scopes.Pop() |> ignore
    let globalEnv = Dictionary<string, Storage>()
    let lookup (name: string) =
        let mutable res = None
        for s in scopes do
            if res.IsNone then
                match s.TryGetValue name with true, v -> res <- Some v | _ -> ()
        if res.IsNone then
            match globalEnv.TryGetValue name with true, v -> res <- Some v | _ -> ()
        res
    let defVar (name: string) (st: Storage) = scopes.Peek().[name] <- st

    let constF32 f = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar F32, CF32 f)); id
    let constI32 i = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar I32, CI32 i)); id
    let constU32 u = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar U32, CU32 u)); id
    let constBool bv = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar Bool, CBool bv)); id
    let emitBin t op x y = let id = b.Fresh() in b.Emit(Instr.Bin(id, t, op, x, y)); id
    let emitUn t op x = let id = b.Fresh() in b.Emit(Instr.Un(id, t, op, x)); id
    let emitExtract s v i = let id = b.Fresh() in b.Emit(Instr.Extract(id, Scalar s, v, i)); id
    let emitInsert t v i x = let id = b.Fresh() in b.Emit(Instr.Insert(id, t, v, i, x)); id
    let emitCompose t xs = let id = b.Fresh() in b.Emit(Instr.Compose(id, t, xs)); id
    let emitSelect t c x y = let id = b.Fresh() in b.Emit(Instr.Select(id, t, c, x, y)); id
    let emitAlloc t = let id = b.Fresh() in b.Emit(Instr.AllocLocal(id, t)); id
    let emitLoadLocal t slot = let id = b.Fresh() in b.Emit(Instr.LoadLocal(id, t, slot)); id
    let emitStoreLocal slot x = b.Emit(Instr.StoreLocal(slot, x))
    let splat v s n = if n = 1 then v else emitCompose (Vec(s, n)) (List.replicate n v)

    let castScalar v fs ts =
        if fs = ts then v
        else
            match fs, ts with
            | F32, I32 -> emitUn (Scalar I32) UnOp.FToI v
            | F32, U32 -> emitUn (Scalar U32) UnOp.FToU v
            | I32, F32 -> emitUn (Scalar F32) UnOp.IToF v
            | U32, F32 -> emitUn (Scalar F32) UnOp.UToF v
            | I32, U32 -> emitUn (Scalar U32) UnOp.BitcastFToU (emitUn (Scalar F32) UnOp.BitcastIToF v)
            | U32, I32 -> emitUn (Scalar I32) UnOp.BitcastFToI (emitUn (Scalar F32) UnOp.BitcastUToF v)
            | Bool, F32 -> emitSelect (Scalar F32) v (constF32 1.0f) (constF32 0.0f)
            | Bool, I32 -> emitSelect (Scalar I32) v (constI32 1) (constI32 0)
            | Bool, U32 -> emitSelect (Scalar U32) v (constU32 1u) (constU32 0u)
            | F32, Bool -> emitBin (Scalar Bool) BinOp.Ne v (constF32 0.0f)
            | I32, Bool -> emitBin (Scalar Bool) BinOp.Ne v (constI32 0)
            | U32, Bool -> emitBin (Scalar Bool) BinOp.Ne v (constU32 0u)
            | _ -> v

    let coerce rv dstTy =
        match rv, dstTy with
        | RVal(id, t), d when t = d -> id
        | RVal(id, Scalar fs), Scalar ts -> castScalar id fs ts
        | RVal(id, Scalar fs), Vec(ts, n) -> splat (castScalar id fs ts) ts n
        | RVal(id, Vec(fs, n)), Vec(ts, m) when n = m ->
            emitCompose (Vec(ts, n)) [ for i in 0 .. n - 1 -> castScalar (emitExtract fs id i) fs ts ]
        | RVal(id, _), _ -> id
        | _ -> fail (sprintf "cannot coerce %A to %A" rv dstTy)

    let rec allocSt (wt: WType) : Storage =
        match wt with
        | WMat(c, r) -> SMat [ for _ in 0 .. c - 1 -> emitAlloc (Vec(F32, r)), r ]
        | WArray(el, Some n) -> SArray [| for _ in 0 .. n - 1 -> allocSt el |]
        | WStruct(n, fs) -> SStruct(n, [ for (fn, ft, _, _) in fs -> fn, allocSt ft ])
        | _ ->
            match irTyOf wt with
            | Some t -> SLocal(emitAlloc t, t)
            | None -> fail (sprintf "cannot allocate WGSL local %A" wt)

    let rec readUniformAt binding offId (wt: WType) : RVal =
        match wt with
        | WMat(c, r) ->
            let stride = if r = 2 then 8 else 16
            RMat [
                for j in 0 .. c - 1 ->
                    let o = if j = 0 then offId else emitBin (Scalar I32) BinOp.Add offId (constI32 (j * stride))
                    let id = b.Fresh() in b.Emit(Instr.LoadUniformOffset(id, Vec(F32, r), 0, binding, o))
                    id, r
            ]
        | WArray(el, Some n) ->
            let stride = alignUp (wSize el) (wAlign el)
            RArray [|
                for i in 0 .. n - 1 ->
                    let o = if i = 0 then offId else emitBin (Scalar I32) BinOp.Add offId (constI32 (i * stride))
                    readUniformAt binding o el
            |]
        | WStruct(n, fs) ->
            let mutable rel = 0
            RStruct(n, [
                for (fn, ft, _, _) in fs ->
                    rel <- alignUp rel (wAlign ft)
                    let o = if rel = 0 then offId else emitBin (Scalar I32) BinOp.Add offId (constI32 rel)
                    rel <- rel + wSize ft
                    fn, readUniformAt binding o ft
            ])
        | _ ->
            match irTyOf wt with
            | Some t ->
                let id = b.Fresh() in b.Emit(Instr.LoadUniformOffset(id, t, 0, binding, offId))
                RVal(id, t)
            | None -> fail (sprintf "cannot load uniform %A" wt)

    let rec loadSt (st: Storage) : RVal =
        match st with
        | SLocal(slot, t) -> RVal(emitLoadLocal t slot, t)
        | SMat cols -> RMat [ for (s, r) in cols -> emitLoadLocal (Vec(F32, r)) s, r ]
        | SArray els -> RArray (els |> Array.map loadSt)
        | SStruct(n, fs) -> RStruct(n, fs |> List.map (fun (fn, s) -> fn, loadSt s))
        | SUniform(bind, off, wt) -> readUniformAt bind (constI32 off) wt
        | STex bind -> RTex bind
        | SSamp bind -> RSamp bind
        | SInput(loc, t) -> let id = b.Fresh() in b.Emit(Instr.LoadInput(id, t, loc)); RVal(id, t)
        | SBuiltinIn(btn, t) -> let id = b.Fresh() in b.Emit(Instr.LoadBuiltin(id, t, btn)); RVal(id, t)
        | SBuiltinVec3(bx, by, bz) ->
            let x = b.Fresh() in b.Emit(Instr.LoadBuiltin(x, Scalar U32, bx))
            let y = b.Fresh() in b.Emit(Instr.LoadBuiltin(y, Scalar U32, by))
            let z = b.Fresh() in b.Emit(Instr.LoadBuiltin(z, Scalar U32, bz))
            RVal(emitCompose (Vec(U32, 3)) [ x; y; z ], Vec(U32, 3))
        | _ -> fail (sprintf "cannot load storage %A" st)

    let rec storeSt (st: Storage) (rv: RVal) =
        match st, rv with
        | SLocal(slot, t), _ -> emitStoreLocal slot (coerce rv t)
        | SOutput(loc, t), _ -> b.Emit(Instr.StoreOutput(loc, coerce rv t))
        | SBuiltinOut(btn, t), _ -> b.Emit(Instr.StoreBuiltin(btn, coerce rv t))
        | SMat dcs, RMat scs -> List.iter2 (fun (s, _) (v, _) -> emitStoreLocal s v) dcs scs
        | SArray ds, RArray ss -> for i in 0 .. min ds.Length ss.Length - 1 do storeSt ds.[i] ss.[i]
        | SStruct(_, dfs), RStruct(_, sfs) ->
            for (fn, dst) in dfs do
                match sfs |> List.tryFind (fun (sn, _) -> sn = fn) with
                | Some (_, srv) -> storeSt dst srv
                | None -> ()
        | _ -> fail (sprintf "cannot store %A into %A" rv st)

    let extractComps = function
        | RVal(id, Scalar s) -> [ id, s ]
        | RVal(id, Vec(s, n)) -> [ for i in 0 .. n - 1 -> emitExtract s id i, s ]
        | RMat cols -> [ for (v, r) in cols do for i in 0 .. r - 1 -> emitExtract F32 v i, F32 ]
        | other -> fail (sprintf "cannot extract components from %A" other)

    let rec emitBinR op lhs rhs =
        match op, lhs, rhs with
        | "*", RMat cols, RVal(v, Vec(F32, vn)) when cols.Length = vn ->
            let r = snd cols.Head
            let mutable acc = emitBin (Vec(F32, r)) BinOp.Mul (fst cols.[0]) (emitExtract F32 v 0)
            for j in 1 .. cols.Length - 1 do
                acc <- emitBin (Vec(F32, r)) BinOp.Add acc (emitBin (Vec(F32, r)) BinOp.Mul (fst cols.[j]) (emitExtract F32 v j))
            RVal(acc, Vec(F32, r))
        | "*", RVal(v, Vec(F32, _)), RMat cols ->
            RVal(emitCompose (Vec(F32, cols.Length)) [ for (c, _) in cols -> emitBin (Scalar F32) BinOp.Dot v c ], Vec(F32, cols.Length))
        | "*", RMat aCols, RMat bCols ->
            let r = snd aCols.Head
            RMat [
                for (bj, _) in bCols ->
                    let mutable acc = emitBin (Vec(F32, r)) BinOp.Mul (fst aCols.[0]) (emitExtract F32 bj 0)
                    for k in 1 .. aCols.Length - 1 do
                        acc <- emitBin (Vec(F32, r)) BinOp.Add acc (emitBin (Vec(F32, r)) BinOp.Mul (fst aCols.[k]) (emitExtract F32 bj k))
                    acc, r
            ]
        | _, RVal(_, lt), RVal(_, rt) ->
            let ls, rs = scalarOf lt, scalarOf rt
            let s = if ls = rs then ls elif ls = F32 || rs = F32 then F32 elif ls = U32 || rs = U32 then U32 else I32
            let n = max (countOf lt) (countOf rt)
            let ot = if n = 1 then Scalar s else Vec(s, n)
            let l, r = coerce lhs ot, coerce rhs ot
            match op with
            | "+" -> RVal(emitBin ot BinOp.Add l r, ot)
            | "-" -> RVal(emitBin ot BinOp.Sub l r, ot)
            | "*" -> RVal(emitBin ot BinOp.Mul l r, ot)
            | "/" -> RVal(emitBin ot BinOp.Div l r, ot)
            | "%" -> RVal(emitBin ot BinOp.Rem l r, ot)
            | "&" -> RVal(emitBin ot BinOp.And l r, ot)
            | "|" -> RVal(emitBin ot BinOp.Or l r, ot)
            | "^" -> RVal(emitBin ot BinOp.Xor l r, ot)
            | "<<" -> RVal(emitBin ot BinOp.Shl l r, ot)
            | ">>" -> RVal(emitBin ot (if s = U32 then BinOp.LShr else BinOp.AShr) l r, ot)
            | "&&" -> RVal(emitBin (Scalar Bool) BinOp.And (coerce lhs (Scalar Bool)) (coerce rhs (Scalar Bool)), Scalar Bool)
            | "||" -> RVal(emitBin (Scalar Bool) BinOp.Or (coerce lhs (Scalar Bool)) (coerce rhs (Scalar Bool)), Scalar Bool)
            | "==" | "!=" | "<" | "<=" | ">" | ">=" ->
                let bop = match op with "==" -> BinOp.Eq | "!=" -> BinOp.Ne | "<" -> BinOp.Lt | "<=" -> BinOp.Le | ">" -> BinOp.Gt | _ -> BinOp.Ge
                RVal(emitBin (if n = 1 then Scalar Bool else Vec(Bool, n)) bop l r, if n = 1 then Scalar Bool else Vec(Bool, n))
            | _ -> fail (sprintf "unsupported WGSL binary op '%s'" op)
        | _ -> fail (sprintf "unsupported WGSL binary op '%s' on %A / %A" op lhs rhs)

    let mutable privateConsts = List<GlobalAst>()
    for g in globals do
        match g.AddrSpace with
        | "uniform" ->
            let grp = findAttrInt g.Attrs "group" |> Option.defaultValue 0
            let bind = findAttrInt g.Attrs "binding" |> Option.defaultValue 0
            let wt = resolveType structs g.Type.Value
            uniDecls.Add { Set = grp; Binding = bind; Ty = Vec(U32, 4); Name = g.Name }
            bindings.Add { Group = grp; Binding = bind; Name = g.Name; Kind = UniformBuffer; ByteSize = alignUp (wSize wt) 16 }
            globalEnv.[g.Name] <- SUniform(bind, 0, wt)
        | "storage" ->
            let grp = findAttrInt g.Attrs "group" |> Option.defaultValue 0
            let bind = findAttrInt g.Attrs "binding" |> Option.defaultValue 0
            let wt = resolveType structs g.Type.Value
            let elemWt = match wt with WArray(el, _) -> el | _ -> wt
            let elemIr = irTyOf elemWt |> Option.defaultValue (Scalar F32)
            bufDecls.Add { Binding = bind; ElementTy = elemIr; Name = g.Name }
            bindings.Add { Group = grp; Binding = bind; Name = g.Name; Kind = StorageBuffer g.ReadOnly; ByteSize = 0 }
            globalEnv.[g.Name] <- SBuffer(bind, wt)
        | "handle" ->
            let grp = findAttrInt g.Attrs "group" |> Option.defaultValue 0
            let bind = findAttrInt g.Attrs "binding" |> Option.defaultValue 0
            let wt = resolveType structs g.Type.Value
            match wt with
            | WTexture2D ->
                texDecls.Add { Binding = bind; Name = g.Name }
                bindings.Add { Group = grp; Binding = bind; Name = g.Name; Kind = SampledTexture2D; ByteSize = 0 }
                globalEnv.[g.Name] <- STex bind
            | WSampler ->
                bindings.Add { Group = grp; Binding = bind; Name = g.Name; Kind = Sampler; ByteSize = 0 }
                globalEnv.[g.Name] <- SSamp bind
            | _ -> fail (sprintf "unsupported handle type %A" wt)
        | "workgroup" ->
            let wt = resolveType structs g.Type.Value
            sharedBytes <- sharedBytes + alignUp (wSize wt) 4
            globalEnv.[g.Name] <- SShared wt
        | _ ->
            privateConsts.Add g

    // Wire entry-point stage I/O
    pushScope ()
    for g in privateConsts do
        let wt =
            match g.Type with
            | Some tr -> resolveType structs tr
            | None -> WF32
        let st = allocSt wt
        defVar g.Name st

    let buildInputStorage (name: string) (attrs: Attr list) (wt: WType) : Storage =
        match wt with
        | WStruct(sn, fs) ->
            SStruct(sn, [
                for (fn, ft, locOpt, btnOpt) in fs ->
                    let s =
                        match btnOpt with
                        | Some "local_invocation_id" -> SBuiltinVec3(Builtin.WorkitemIdX, Builtin.WorkitemIdY, Builtin.WorkitemIdZ)
                        | Some "workgroup_id" -> SBuiltinVec3(Builtin.WorkgroupIdX, Builtin.WorkgroupIdY, Builtin.WorkgroupIdZ)
                        | Some "global_invocation_id" -> SBuiltinVec3(Builtin.GlobalInvocationIdX, Builtin.GlobalInvocationIdY, Builtin.GlobalInvocationIdZ)
                        | Some "num_workgroups" -> SBuiltinVec3(Builtin.NumWorkgroupsX, Builtin.NumWorkgroupsY, Builtin.NumWorkgroupsZ)
                        | Some bn ->
                            let btn = irBuiltinOfName stage bn |> Option.defaultWith (fun () -> fail (sprintf "unsupported builtin '%s'" bn))
                            let t = irTyOf ft |> Option.defaultValue (Scalar I32)
                            SBuiltinIn(btn, t)
                        | None ->
                            let loc = locOpt |> Option.defaultValue 0
                            let t = irTyOf ft |> Option.defaultWith (fun () -> fail (sprintf "unsupported input type %A" ft))
                            inputs.Add { Name = fn; Location = loc; GlslTy = toGlslTy ft; IrTy = t }
                            SInput(loc, t)
                    fn, s
            ])
        | _ ->
            match findAttrStr attrs "builtin" with
            | Some "local_invocation_id" -> SBuiltinVec3(Builtin.WorkitemIdX, Builtin.WorkitemIdY, Builtin.WorkitemIdZ)
            | Some "workgroup_id" -> SBuiltinVec3(Builtin.WorkgroupIdX, Builtin.WorkgroupIdY, Builtin.WorkgroupIdZ)
            | Some "global_invocation_id" -> SBuiltinVec3(Builtin.GlobalInvocationIdX, Builtin.GlobalInvocationIdY, Builtin.GlobalInvocationIdZ)
            | Some "num_workgroups" -> SBuiltinVec3(Builtin.NumWorkgroupsX, Builtin.NumWorkgroupsY, Builtin.NumWorkgroupsZ)
            | Some bn ->
                let btn = irBuiltinOfName stage bn |> Option.defaultWith (fun () -> fail (sprintf "unsupported builtin '%s'" bn))
                let t = irTyOf wt |> Option.defaultValue (Scalar I32)
                SBuiltinIn(btn, t)
            | None ->
                let loc = findAttrInt attrs "location" |> Option.defaultValue 0
                let t = irTyOf wt |> Option.defaultWith (fun () -> fail (sprintf "unsupported input type %A" wt))
                inputs.Add { Name = name; Location = loc; GlslTy = toGlslTy wt; IrTy = t }
                SInput(loc, t)

    for p in ep.Params do
        let wt = resolveType structs p.Type
        defVar p.Name (buildInputStorage p.Name p.Attrs wt)

    let epRetStorage =
        match ep.RetTy with
        | None -> None
        | Some rt ->
            let wt = resolveType structs rt
            match wt with
            | WStruct(sn, fs) ->
                Some (SStruct(sn, [
                    for (fn, ft, locOpt, btnOpt) in fs ->
                        let s =
                            match btnOpt with
                            | Some bn ->
                                let btn = irBuiltinOfName stage bn |> Option.defaultWith (fun () -> fail (sprintf "unsupported output builtin '%s'" bn))
                                let t = irTyOf ft |> Option.defaultValue (Vec(F32, 4))
                                SBuiltinOut(btn, t)
                            | None ->
                                let loc = locOpt |> Option.defaultValue 0
                                let t = irTyOf ft |> Option.defaultWith (fun () -> fail (sprintf "unsupported output type %A" ft))
                                outputs.Add { Name = fn; Location = loc; GlslTy = toGlslTy ft; IrTy = t }
                                SOutput(loc, t)
                        fn, s
                ]))
            | _ ->
                match findAttrStr ep.RetAttrs "builtin" with
                | Some bn ->
                    let btn = irBuiltinOfName stage bn |> Option.defaultWith (fun () -> fail (sprintf "unsupported output builtin '%s'" bn))
                    let t = irTyOf wt |> Option.defaultValue (Vec(F32, 4))
                    Some (SBuiltinOut(btn, t))
                | None ->
                    let loc = findAttrInt ep.RetAttrs "location" |> Option.defaultValue 0
                    let t = irTyOf wt |> Option.defaultWith (fun () -> fail (sprintf "unsupported output type %A" wt))
                    outputs.Add { Name = "out" + string loc; Location = loc; GlslTy = toGlslTy wt; IrTy = t }
                    Some (SOutput(loc, t))

    // Statement & expression lowering
    let returnStack = Stack<Storage option * ValueId option>()
    let mutable inlineDepth = 0

    let rec eval (e: Expr) : RVal =
        match e with
        | EBool bv -> RVal(constBool bv, Scalar Bool)
        | EInt i -> RVal(constI32 i, Scalar I32)
        | EUint u -> RVal(constU32 u, Scalar U32)
        | EFloat f -> RVal(constF32 f, Scalar F32)
        | EIdent name ->
            match lookup name with
            | Some st -> loadSt st
            | None -> fail (sprintf "undeclared WGSL identifier '%s'" name)
        | EMember(t, m) ->
            match eval t with
            | RStruct(_, fs) ->
                match fs |> List.tryFind (fun (fn, _) -> fn = m) with
                | Some (_, v) -> v
                | None -> fail (sprintf "unknown WGSL field '%s'" m)
            | RVal(id, vt) ->
                let s = scalarOf vt
                if m.Length = 1 then RVal(emitExtract s id (swizzleIdx m.[0]), Scalar s)
                else RVal(emitCompose (Vec(s, m.Length)) [ for ch in m -> emitExtract s id (swizzleIdx ch) ], Vec(s, m.Length))
            | other -> fail (sprintf "cannot access '.%s' on %A" m other)
        | EIndex(t, idxE) ->
            let idxI = coerce (eval idxE) (Scalar I32)
            match t with
            | EIdent name ->
                match lookup name with
                | Some (SBuffer(bind, wt)) ->
                    let elemWt = match wt with WArray(el, _) -> el | _ -> wt
                    let stride = max 4 (alignUp (wSize elemWt) (wAlign elemWt))
                    let off = emitBin (Scalar I32) BinOp.Mul idxI (constI32 stride)
                    let irT = irTyOf elemWt |> Option.defaultValue (Scalar F32)
                    let id = b.Fresh() in b.Emit(Instr.LoadBuffer(id, irT, bind, off))
                    RVal(id, irT)
                | Some (SShared wt) ->
                    let elemWt = match wt with WArray(el, _) -> el | _ -> wt
                    let stride = max 4 (wSize elemWt)
                    let off = emitBin (Scalar I32) BinOp.Mul idxI (constI32 stride)
                    let irT = irTyOf elemWt |> Option.defaultValue (Scalar U32)
                    let id = b.Fresh() in b.Emit(Instr.LoadShared(id, irT, off))
                    RVal(id, irT)
                | _ -> indexRVal (eval t) idxE idxI
            | _ -> indexRVal (eval t) idxE idxI
        | EUnary(op, inner) ->
            let v = eval inner
            match op, v with
            | "-", RVal(id, vt) -> RVal(emitUn vt UnOp.Neg id, vt)
            | "!", RVal(id, vt) -> RVal(emitUn vt UnOp.Not id, vt)
            | "~", RVal(id, vt) -> RVal(emitUn vt UnOp.BitNot id, vt)
            | _ -> fail (sprintf "unsupported WGSL unary '%s'" op)
        | EBinary(op, l, r) -> emitBinR op (eval l) (eval r)
        | ECall(name, targs, argExprs) -> evalCall name targs argExprs

    and indexRVal (tv: RVal) (idxE: Expr) (idxI: ValueId) : RVal =
        let ci = match idxE with EInt i -> Some i | EUint u -> Some (int u) | _ -> None
        match tv with
        | RMat cols ->
            match ci with
            | Some i -> let (v, r) = cols.[i] in RVal(v, Vec(F32, r))
            | None ->
                let r = snd cols.Head
                let mutable acc = fst cols.[cols.Length - 1]
                for i in cols.Length - 2 .. -1 .. 0 do
                    acc <- emitSelect (Vec(F32, r)) (emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)) (fst cols.[i]) acc
                RVal(acc, Vec(F32, r))
        | RArray els ->
            match ci with
            | Some i -> els.[i]
            | None ->
                let mutable acc = els.[els.Length - 1]
                for i in els.Length - 2 .. -1 .. 0 do
                    match acc, els.[i] with
                    | RVal(av, at), RVal(iv, _) -> acc <- RVal(emitSelect at (emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)) iv av, at)
                    | _ -> fail "dynamic WGSL array indexing requires scalar/vec"
                acc
        | RVal(vid, Vec(s, n)) ->
            match ci with
            | Some i -> RVal(emitExtract s vid i, Scalar s)
            | None ->
                let mutable acc = emitExtract s vid (n - 1)
                for i in n - 2 .. -1 .. 0 do
                    acc <- emitSelect (Scalar s) (emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)) (emitExtract s vid i) acc
                RVal(acc, Scalar s)
        | other -> fail (sprintf "cannot index %A" other)

    and evalCall (name: string) (targs: TypeRef list) (argExprs: Expr list) : RVal =
        // User helper function?
        match funcs |> List.tryFind (fun f -> f.Name = name && f.Name <> ep.Name) with
        | Some fn ->
            if inlineDepth > 16 then fail "WGSL excessive inline depth"
            inlineDepth <- inlineDepth + 1
            let argVals = argExprs |> List.map eval
            let retSlot = fn.RetTy |> Option.map (fun rt -> allocSt (resolveType structs rt))
            let flag = emitAlloc (Scalar Bool)
            emitStoreLocal flag (constBool false)
            pushScope ()
            List.iter2 (fun (pa: ParamAst) av ->
                let wt = resolveType structs pa.Type
                match av with
                | RTex tb -> defVar pa.Name (STex tb)
                | RSamp sb -> defVar pa.Name (SSamp sb)
                | _ ->
                    let s = allocSt wt
                    storeSt s av
                    defVar pa.Name s) fn.Params argVals
            returnStack.Push(retSlot, Some flag)
            execList fn.Body
            returnStack.Pop() |> ignore
            popScope ()
            inlineDepth <- inlineDepth - 1
            match retSlot with Some s -> loadSt s | None -> RVoid
        | None ->
            let args = argExprs |> List.map eval
            // Type constructors
            match name with
            | "f32" | "i32" | "u32" | "bool" ->
                let ts = match name with "f32" -> F32 | "i32" -> I32 | "u32" -> U32 | _ -> Bool
                let (v, fs) = (extractComps args.Head).Head
                RVal(castScalar v fs ts, Scalar ts)
            | "vec2" | "vec3" | "vec4" | "vec2f" | "vec3f" | "vec4f" | "vec2i" | "vec3i" | "vec4i" | "vec2u" | "vec3u" | "vec4u" | "vec2b" | "vec3b" | "vec4b" ->
                let n = int (name.[3] - '0')
                let ts =
                    if name.EndsWith "f" then F32
                    elif name.EndsWith "i" then I32
                    elif name.EndsWith "u" then U32
                    elif name.EndsWith "b" then Bool
                    else
                        match targs with
                        | [ ta ] -> match resolveType structs ta with WI32 -> I32 | WU32 -> U32 | WBool -> Bool | _ -> F32
                        | _ -> if args.IsEmpty then F32 else snd (extractComps args.Head).Head
                let cs = args |> List.collect extractComps
                let vs =
                    if cs.Length = 1 then List.replicate n (castScalar (fst cs.Head) (snd cs.Head) ts)
                    else cs |> List.take n |> List.map (fun (v, fs) -> castScalar v fs ts)
                RVal(emitCompose (Vec(ts, n)) vs, Vec(ts, n))
            | "mat2x2" | "mat3x3" | "mat4x4" | "mat2x2f" | "mat3x3f" | "mat4x4f" ->
                let dim = int (name.[3] - '0')
                let cs = args |> List.collect extractComps |> List.map (fun (v, fs) -> castScalar v fs F32)
                RMat [ for c in 0 .. dim - 1 -> emitCompose (Vec(F32, dim)) [ for r in 0 .. dim - 1 -> cs.[c * dim + r] ], dim ]
            | "array" -> RArray (List.toArray args)
            | "bitcast" ->
                let dst = resolveType structs targs.Head |> irTyOf |> Option.defaultValue (Scalar F32)
                let (RVal(x, srcT)) = args.Head
                let op =
                    match scalarOf srcT, scalarOf dst with
                    | F32, I32 -> UnOp.BitcastFToI | I32, F32 -> UnOp.BitcastIToF
                    | F32, U32 -> UnOp.BitcastFToU | _ -> UnOp.BitcastUToF
                RVal(emitUn dst op x, dst)
            | "select" ->
                // WGSL select(falseVal, trueVal, cond)
                let fv, tv, cv = args.[0], args.[1], args.[2]
                let t = tyOfR tv
                RVal(emitSelect t (coerce cv (Scalar Bool)) (coerce tv t) (coerce fv t), t)
            | "textureSample" ->
                match args with
                | [ RTex tb; RSamp sb; uv ] ->
                    let id = b.Fresh()
                    b.Emit(Instr.SampleTextureWithSampler(id, Vec(F32, 4), tb, sb, coerce uv (Vec(F32, 2))))
                    RVal(id, Vec(F32, 4))
                | _ -> fail "textureSample expects (texture, sampler, uv)"
            | "textureSampleLevel" ->
                match args with
                | [ RTex tb; RSamp sb; uv; lod ] ->
                    let id = b.Fresh()
                    b.Emit(Instr.SampleTextureLodWithSampler(id, Vec(F32, 4), tb, sb, coerce uv (Vec(F32, 2)), coerce lod (Scalar F32)))
                    RVal(id, Vec(F32, 4))
                | _ -> fail "textureSampleLevel expects (texture, sampler, uv, lod)"
            | "textureLoad" ->
                match args with
                | [ RTex tb; coord; lod ] ->
                    let id = b.Fresh()
                    b.Emit(Instr.TexelFetch(id, Vec(F32, 4), tb, coerce coord (Vec(I32, 2)), coerce lod (Scalar I32)))
                    RVal(id, Vec(F32, 4))
                | _ -> fail "textureLoad expects (texture, coord, lod)"
            | "textureDimensions" ->
                match args with
                | RTex tb :: rest ->
                    let lod = if rest.IsEmpty then constI32 0 else coerce rest.Head (Scalar I32)
                    let id = b.Fresh()
                    b.Emit(Instr.TextureSize(id, Vec(I32, 2), tb, lod))
                    RVal(id, Vec(I32, 2))
                | _ -> fail "textureDimensions expects (texture [, lod])"
            | "workgroupBarrier" | "storageBarrier" ->
                b.Emit Instr.Barrier; RVoid
            | "sin" -> unaryF UnOp.Sin args | "cos" -> unaryF UnOp.Cos args | "tan" -> unaryF UnOp.Tan args
            | "asin" -> unaryF UnOp.Asin args | "acos" -> unaryF UnOp.Acos args | "atan" -> unaryF UnOp.Atan args
            | "atan2" -> binF BinOp.Atan2 args | "pow" -> binF BinOp.Pow args
            | "sqrt" -> unaryF UnOp.Sqrt args | "inverseSqrt" -> unaryF UnOp.Rsqrt args
            | "abs" -> let t = tyOfR args.Head in RVal(emitUn t UnOp.Abs (coerce args.Head t), t)
            | "sign" -> let t = tyOfR args.Head in RVal(emitUn t UnOp.Sign (coerce args.Head t), t)
            | "floor" -> unaryF UnOp.Floor args | "ceil" -> unaryF UnOp.Ceil args
            | "trunc" -> unaryF UnOp.Trunc args | "round" -> unaryF UnOp.Round args | "fract" -> unaryF UnOp.Fract args
            | "exp2" -> unaryF UnOp.Exp2 args | "log2" -> unaryF UnOp.Log2 args
            | "exp" -> let t = tyOfR args.Head in RVal(emitUn t UnOp.Exp2 (emitBin t BinOp.Mul (coerce args.Head t) (splat (constF32 1.44269504f) F32 (countOf t))), t)
            | "log" -> let t = tyOfR args.Head in RVal(emitBin t BinOp.Mul (emitUn t UnOp.Log2 (coerce args.Head t)) (splat (constF32 0.69314718f) F32 (countOf t)), t)
            | "min" -> binSame BinOp.Min args | "max" -> binSame BinOp.Max args
            | "step" -> binF BinOp.Step args
            | "clamp" ->
                let t = tyOfR args.[0]
                RVal(emitBin t BinOp.Min (emitBin t BinOp.Max (coerce args.[0] t) (coerce args.[1] t)) (coerce args.[2] t), t)
            | "mix" ->
                let t = tyOfR args.[0]
                let xv, yv, av = coerce args.[0] t, coerce args.[1] t, coerce args.[2] t
                RVal(emitBin t BinOp.Add xv (emitBin t BinOp.Mul (emitBin t BinOp.Sub yv xv) av), t)
            | "smoothstep" ->
                let t = tyOfR args.[2]
                let n = countOf t
                let raw = emitBin t BinOp.Div (emitBin t BinOp.Sub (coerce args.[2] t) (coerce args.[0] t)) (emitBin t BinOp.Sub (coerce args.[1] t) (coerce args.[0] t))
                let tc = emitBin t BinOp.Min (emitBin t BinOp.Max raw (splat (constF32 0.0f) F32 n)) (splat (constF32 1.0f) F32 n)
                RVal(emitBin t BinOp.Mul (emitBin t BinOp.Mul tc tc) (emitBin t BinOp.Sub (splat (constF32 3.0f) F32 n) (emitBin t BinOp.Mul (splat (constF32 2.0f) F32 n) tc)), t)
            | "dot" -> let t = tyOfR args.[0] in RVal(emitBin (Scalar F32) BinOp.Dot (coerce args.[0] t) (coerce args.[1] t), Scalar F32)
            | "cross" -> RVal(emitBin (Vec(F32, 3)) BinOp.Cross (coerce args.[0] (Vec(F32, 3))) (coerce args.[1] (Vec(F32, 3))), Vec(F32, 3))
            | "length" -> let t = tyOfR args.[0] in RVal(emitUn (Scalar F32) UnOp.Length (coerce args.[0] t), Scalar F32)
            | "distance" -> let t = tyOfR args.[0] in RVal(emitBin (Scalar F32) BinOp.Distance (coerce args.[0] t) (coerce args.[1] t), Scalar F32)
            | "normalize" -> let t = tyOfR args.[0] in RVal(emitUn t UnOp.Normalize (coerce args.[0] t), t)
            | "reflect" -> let t = tyOfR args.[0] in RVal(emitBin t BinOp.Reflect (coerce args.[0] t) (coerce args.[1] t), t)
            | "dpdx" -> let t = tyOfR args.[0] in let id = b.Fresh() in b.Emit(Instr.Dfdx(id, t, coerce args.[0] t)); RVal(id, t)
            | "dpdy" -> let t = tyOfR args.[0] in let id = b.Fresh() in b.Emit(Instr.Dfdy(id, t, coerce args.[0] t)); RVal(id, t)
            | "fwidth" ->
                let t = tyOfR args.[0]
                let x = coerce args.[0] t
                let dx = b.Fresh() in b.Emit(Instr.Dfdx(dx, t, x))
                let dy = b.Fresh() in b.Emit(Instr.Dfdy(dy, t, x))
                RVal(emitBin t BinOp.Add (emitUn t UnOp.Abs dx) (emitUn t UnOp.Abs dy), t)
            | other ->
                match structs.TryGetValue other with
                | true, sd ->
                    if args.Length <> sd.Fields.Length then fail (sprintf "WGSL struct %s expects %d args" other sd.Fields.Length)
                    RStruct(other, List.map2 (fun (f: StructFieldAst) v -> f.Name, v) sd.Fields args)
                | _ -> fail (sprintf "unsupported WGSL function '%s'" other)

    and unaryF op args =
        let t = tyOfR args.Head
        RVal(emitUn t op (coerce args.Head t), t)
    and binF op args =
        let t = match tyOfR args.[0], tyOfR args.[1] with Vec(_, n), _ | _, Vec(_, n) -> Vec(F32, n) | _ -> Scalar F32
        RVal(emitBin t op (coerce args.[0] t) (coerce args.[1] t), t)
    and binSame op args =
        let t = tyOfR args.[0]
        RVal(emitBin t op (coerce args.[0] t) (coerce args.[1] t), t)

    and assignTo (lhs: Expr) (rv: RVal) =
        match lhs with
        | EIdent name ->
            match lookup name with
            | Some st -> storeSt st rv
            | None -> fail (sprintf "undeclared WGSL target '%s'" name)
        | EIndex(EIdent name, idxE) ->
            let idxI = coerce (eval idxE) (Scalar I32)
            match lookup name with
            | Some (SBuffer(bind, wt)) ->
                let elemWt = match wt with WArray(el, _) -> el | _ -> wt
                let stride = max 4 (alignUp (wSize elemWt) (wAlign elemWt))
                let off = emitBin (Scalar I32) BinOp.Mul idxI (constI32 stride)
                let irT = irTyOf elemWt |> Option.defaultValue (Scalar F32)
                b.Emit(Instr.StoreBuffer(bind, off, coerce rv irT))
            | Some (SShared wt) ->
                let elemWt = match wt with WArray(el, _) -> el | _ -> wt
                let stride = max 4 (wSize elemWt)
                let off = emitBin (Scalar I32) BinOp.Mul idxI (constI32 stride)
                let irT = irTyOf elemWt |> Option.defaultValue (Scalar U32)
                b.Emit(Instr.StoreShared(off, coerce rv irT))
            | Some st ->
                let cur = loadSt st
                match cur with
                | RVal(id, (Vec(s, _) as vt)) ->
                    let ci = match idxE with EInt i -> Some i | EUint u -> Some (int u) | _ -> None
                    match ci with
                    | Some i -> storeSt st (RVal(emitInsert vt id i (coerce rv (Scalar s)), vt))
                    | None -> fail "dynamic WGSL vector element assign unsupported"
                | _ -> fail "unsupported WGSL indexed assignment"
        | EMember(t, m) ->
            match resolveL t with
            | SStruct(_, fs) ->
                match fs |> List.tryFind (fun (fn, _) -> fn = m) with
                | Some (_, s) -> storeSt s rv
                | None -> fail (sprintf "unknown WGSL field '%s'" m)
            | baseSt ->
                match loadSt baseSt with
                | RVal(id, (Vec(s, _) as vt)) ->
                    let mutable v = id
                    let sc = extractComps rv
                    for i in 0 .. m.Length - 1 do
                        let ci = swizzleIdx m.[i]
                        let (sv, sf) = if i < sc.Length then sc.[i] else sc.Head
                        v <- emitInsert vt v ci (castScalar sv sf s)
                    storeSt baseSt (RVal(v, vt))
                | _ -> fail (sprintf "cannot swizzle-assign '.%s'" m)
        | _ -> fail (sprintf "invalid WGSL assignment target %A" lhs)

    and resolveL = function
        | EIdent name -> lookup name |> Option.defaultWith (fun () -> fail (sprintf "undeclared '%s'" name))
        | EMember(t, m) ->
            match resolveL t with
            | SStruct(_, fs) -> fs |> List.find (fun (fn, _) -> fn = m) |> snd
            | _ -> fail "cannot take storage of field"
        | _ -> fail "invalid WGSL lvalue"

    and capture (f: unit -> unit) : Block =
        let outer = b.Take()
        f ()
        let inner = b.Take()
        for ins in outer.Instrs do b.Emit ins
        inner

    and execList ss =
        for s in ss do
            if returnStack.Count > 0 then
                match returnStack.Peek() with
                | _, Some flag ->
                    let cond = emitUn (Scalar Bool) UnOp.Not (emitLoadLocal (Scalar Bool) flag)
                    b.Emit(Instr.If(cond, capture (fun () -> exec s), { Instrs = [] }))
                | _ -> exec s
            else exec s

    and exec (s: Stmt) =
        match s with
        | SEmpty -> ()
        | SBlock ss -> pushScope (); execList ss; popScope ()
        | SLet(name, tyOpt, init) ->
            let v = eval init
            match v with
            | RTex tb -> defVar name (STex tb)
            | RSamp sb -> defVar name (SSamp sb)
            | _ ->
                let irT =
                    match tyOpt with
                    | Some tr -> resolveType structs tr |> irTyOf
                    | None -> match v with RVal(_, t) -> Some t | _ -> None
                match v, irT with
                | RVal(_, _), Some t ->
                    let slot = emitAlloc t
                    emitStoreLocal slot (coerce v t)
                    defVar name (SLocal(slot, t))
                | RMat cols, _ ->
                    let st = SMat [ for (_, r) in cols -> emitAlloc (Vec(F32, r)), r ]
                    storeSt st v; defVar name st
                | RStruct(sn, _), _ ->
                    let sd = structs.[sn]
                    let wt = resolveType structs (TRName(sn, [], None))
                    let st = allocSt wt
                    storeSt st v; defVar name st
                | _ -> fail (sprintf "unsupported let binding '%s'" name)
        | SVar(name, tyOpt, initOpt) ->
            let wt =
                match tyOpt, initOpt with
                | Some tr, _ -> resolveType structs tr
                | None, Some init ->
                    match eval init with
                    | RVal(_, Scalar F32) -> WF32 | RVal(_, Scalar I32) -> WI32 | RVal(_, Scalar U32) -> WU32 | RVal(_, Scalar Bool) -> WBool
                    | RVal(_, Vec(sc, n)) -> WVec(sc, n)
                    | RMat cols -> WMat(cols.Length, snd cols.Head)
                    | RStruct(sn, _) -> resolveType structs (TRName(sn, [], None))
                    | _ -> WF32
                | _ -> fail (sprintf "var '%s' needs type or initializer" name)
            let st = allocSt wt
            initOpt |> Option.iter (fun ie -> storeSt st (eval ie))
            defVar name st
        | SAssign(op, lhs, rhs) ->
            let rv = eval rhs
            let fv = if op = "=" then rv else emitBinR (op.Substring(0, op.Length - 1)) (eval lhs) rv
            assignTo lhs fv
        | SIncDec(op, lhs) ->
            let cur = eval lhs
            let s = scalarOf (tyOfR cur)
            let one = match s with F32 -> RVal(constF32 1.0f, Scalar F32) | U32 -> RVal(constU32 1u, Scalar U32) | _ -> RVal(constI32 1, Scalar I32)
            assignTo lhs (emitBinR (if op = "++" then "+" else "-") cur one)
        | SExpr e -> eval e |> ignore
        | SIf(cond, t, eOpt) ->
            let cv = coerce (eval cond) (Scalar Bool)
            let tb = capture (fun () -> pushScope (); execList t; popScope ())
            let fb = capture (fun () -> match eOpt with Some e -> exec e | None -> ())
            b.Emit(Instr.If(cv, tb, fb))
        | SWhile(cond, body) ->
            let blk = capture (fun () ->
                let cv = coerce (eval cond) (Scalar Bool)
                b.Emit(Instr.If(cv, { Instrs = [] }, { Instrs = [ Instr.Break ] }))
                pushScope (); execList body; popScope ())
            b.Emit(Instr.Loop blk)
        | SLoop body ->
            let blk = capture (fun () -> pushScope (); execList body; popScope ())
            b.Emit(Instr.Loop blk)
        | SFor(initOpt, condOpt, stepOpt, body) ->
            pushScope ()
            initOpt |> Option.iter exec
            let blk = capture (fun () ->
                condOpt |> Option.iter (fun c ->
                    let cv = coerce (eval c) (Scalar Bool)
                    b.Emit(Instr.If(cv, { Instrs = [] }, { Instrs = [ Instr.Break ] })))
                pushScope (); execList body; popScope ()
                stepOpt |> Option.iter exec)
            b.Emit(Instr.Loop blk)
            popScope ()
        | SSwitch(scr, cases) ->
            let sv = eval scr
            let stripBreak ss = ss |> List.filter (function SBreak -> false | _ -> true)
            let rec build = function
                | [] -> ()
                | (labels, body) :: rest ->
                    if labels |> List.exists Option.isNone then
                        execList (stripBreak body)
                        build rest
                    else
                        let mutable condOpt = None
                        for l in labels do
                            match l with
                            | Some le ->
                                let eq = coerce (emitBinR "==" sv (eval le)) (Scalar Bool)
                                condOpt <- Some (match condOpt with None -> eq | Some p -> emitBin (Scalar Bool) BinOp.Or p eq)
                            | None -> ()
                        match condOpt with
                        | Some cv -> b.Emit(Instr.If(cv, capture (fun () -> execList (stripBreak body)), capture (fun () -> build rest)))
                        | None -> build rest
            build cases
        | SBreak -> b.Emit Instr.Break
        | SContinue -> b.Emit Instr.Continue
        | SDiscard -> b.Emit Instr.Discard
        | SReturn eOpt ->
            if returnStack.Count > 0 then
                let (rs, fs) = returnStack.Peek()
                match rs, eOpt with Some s, Some e -> storeSt s (eval e) | _ -> ()
                fs |> Option.iter (fun f -> emitStoreLocal f (constBool true))
            else
                match epRetStorage, eOpt with
                | Some rs, Some e -> storeSt rs (eval e)
                | _ -> ()
                b.Emit Instr.Return

    // Initialize private/const globals
    for g in privateConsts do
        g.Init |> Option.iter (fun ie -> storeSt (globalEnv.[g.Name]) (eval ie))

    execList ep.Body
    popScope ()
    b.Emit Instr.Return

    let kernel : Kernel = {
        Name = ep.Name
        Stage = stage
        Inputs = inputs |> Seq.map (fun a -> ({ Index = a.Location; Ty = a.IrTy; Name = a.Name } : InputDecl)) |> Seq.toList
        Outputs = outputs |> Seq.map (fun a -> ({ Index = a.Location; Ty = a.IrTy; Name = a.Name } : OutputDecl)) |> Seq.toList
        Uniforms = List.ofSeq uniDecls
        Buffers = List.ofSeq bufDecls
        Textures = List.ofSeq texDecls
        Body = b.Take()
        NextId = b.NextId
        SharedBytes = sharedBytes
    }
    match Validate.kernel kernel with
    | Error e -> fail (sprintf "WGSL lowered invalid IR for '%s': %s" ep.Name e)
    | Ok () ->
        { Name = ep.Name; Stage = stage; Kernel = kernel; Inputs = List.ofSeq inputs; Outputs = List.ofSeq outputs; Bindings = List.ofSeq bindings }

let compileModule (source: string) : Result<CompiledModule, string> =
    try
        let toks = tokenize source
        let items = parse toks
        let structs = Dictionary<string, StructAst>()
        let globals = List<GlobalAst>()
        let funcs = List<FuncAst>()
        for it in items do
            match it with
            | TIStruct s -> structs.[s.Name] <- s
            | TIGlobal g -> globals.Add g
            | TIFunc f -> funcs.Add f
        let eps = List<WgslEntryPoint>()
        for fn in funcs do
            let stageOpt =
                if fn.Attrs |> List.exists (fun (n, _) -> n = "vertex") then Some Stage.Vertex
                elif fn.Attrs |> List.exists (fun (n, _) -> n = "fragment") then Some Stage.Fragment
                elif fn.Attrs |> List.exists (fun (n, _) -> n = "compute") then Some (Stage.Compute (findWorkgroupSize fn.Attrs))
                else None
            match stageOpt with
            | Some st -> eps.Add(compileOne structs (List.ofSeq globals) (List.ofSeq funcs) fn st)
            | None -> ()
        Ok { EntryPoints = List.ofSeq eps }
    with
    | WgslError msg -> Error (sprintf "WGSL error: %s" msg)
    | ex -> Error (sprintf "WGSL internal error: %s" ex.Message)

let compileEntryPoint (entryPoint: string option) (stage: Stage option) (source: string) : Result<WgslEntryPoint, string> =
    match compileModule source with
    | Error e -> Error e
    | Ok m ->
        let found =
            m.EntryPoints
            |> List.tryFind (fun ep ->
                let nameOk = match entryPoint with Some n -> ep.Name = n | None -> true
                let stageOk =
                    match stage with
                    | None -> true
                    | Some Stage.Vertex -> ep.Stage = Stage.Vertex
                    | Some Stage.Fragment -> ep.Stage = Stage.Fragment
                    | Some (Stage.Compute _) -> match ep.Stage with Stage.Compute _ -> true | _ -> false
                nameOk && stageOk)
        match found with
        | Some ep -> Ok ep
        | None -> Error (sprintf "WGSL entry point not found (name=%A stage=%A)" entryPoint stage)
