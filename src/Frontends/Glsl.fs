module Gpu.Glsl

// Pure-F# GLSL ES 1.00 & 3.00 -> Gpu.Ir compiler.
//
// Includes:
//   - Preprocessor (comments, #version, #define object/function macros, #undef,
//     #ifdef/#ifndef/#if/#elif/#else/#endif with defined() and integer exprs)
//   - Lexer & recursive-descent parser for GLSL ES 1.00 and 3.00
//   - Std140 layout engine for default-block uniforms & named UBO blocks
//   - Lowering to Gpu.Ir.Kernel (matrices, structs, local fixed arrays,
//     swizzle r/l-values, user functions with in/out/inout, loops/switch/if,
//     and standard math/geometric/matrix/texture/derivative built-ins)

open System
open System.Collections.Generic
open System.Text
open Gpu.Ir
open Gpu.RbtCompat

// --- Public API types -------------------------------------------------------

type GlslType =
    | GVoid
    | GBool
    | GInt
    | GUint
    | GFloat
    | GVec of ScalarTy * int          // 2, 3, 4
    | GMat of cols: int * rows: int   // float32 matrix (columns x rows)
    | GSampler2D
    | GSamplerCube
    | GSampler2DArray
    | GSampler3D
    | GArray of GlslType * int
    | GStruct of string * (string * GlslType) list

type ActiveAttrib = {
    Name: string
    Location: int
    GlslTy: GlslType
    IrTy: Ty
}

type ActiveUniform = {
    Name: string
    GlslTy: GlslType
    ByteOffset: int
    ByteSize: int
    ArrayLength: int
    BlockIndex: int      // -1 for default-block / sampler, >= 0 for named UBO block
    TextureBinding: int  // >= 0 for samplers, -1 otherwise
}

type UniformBlockInfo = {
    Name: string
    Binding: int
    ByteSize: int
    Members: (string * GlslType * int * int) list // (name, ty, byteOffset, byteSize)
}

type CompiledShader = {
    Kernel: Kernel
    Inputs: ActiveAttrib list
    Outputs: ActiveAttrib list
    Uniforms: ActiveUniform list
    UniformBlocks: UniformBlockInfo list
    DefaultUboBytes: int
    Samplers: (string * int) list
}

type CompileOptions = {
    Stage: Stage
    ExplicitAttribLocations: Map<string, int>
    VaryingLocations: Map<string, int>
    DefaultUboBinding: int
    FirstTextureBinding: int
    FirstNamedUboBinding: int
}

let defaultOptions (stage: Stage) : CompileOptions = {
    Stage = stage
    ExplicitAttribLocations = Map.empty
    VaryingLocations = Map.empty
    DefaultUboBinding = 0
    FirstTextureBinding = 1
    FirstNamedUboBinding = 8
}

exception private GlslError of string
let private fail msg = raise (GlslError msg)

// --- Std140 layout helpers --------------------------------------------------

let private alignUp (v: int) (a: int) =
    if a <= 1 then v else ((v + a - 1) / a) * a

let rec private std140Align (t: GlslType) : int =
    match t with
    | GBool | GInt | GUint | GFloat -> 4
    | GVec (_, 2) -> 8
    | GVec (_, 3) | GVec (_, 4) -> 16
    | GMat _ -> 16
    | GArray _ -> 16
    | GStruct (_, fields) ->
        fields |> List.fold (fun acc (_, ft) -> max acc (std140Align ft)) 1 |> fun m -> alignUp m 16
    | _ -> 4

let rec private std140Size (t: GlslType) : int =
    match t with
    | GBool | GInt | GUint | GFloat -> 4
    | GVec (_, n) -> n * 4
    | GMat (cols, _) -> cols * 16
    | GArray (elem, n) -> n * (alignUp (std140Size elem) 16)
    | GStruct (_, fields) ->
        let mutable off = 0
        for (_, ft) in fields do
            off <- alignUp off (std140Align ft)
            off <- off + std140Size ft
        alignUp off (std140Align t)
    | _ -> 0

let private irTyOfScalarOrVec = function
    | GBool -> Some (Scalar Bool)
    | GInt -> Some (Scalar I32)
    | GUint -> Some (Scalar U32)
    | GFloat -> Some (Scalar F32)
    | GVec (s, n) -> Some (Vec (s, n))
    | _ -> None

let private isSampler = function
    | GSampler2D | GSamplerCube | GSampler2DArray | GSampler3D -> true
    | _ -> false

// --- Preprocessor -----------------------------------------------------------

type private MacroDef = { Params: string list option; Body: string }

let private stripComments (src: string) : string =
    let sb = StringBuilder(src.Length)
    let mutable i = 0
    let n = src.Length
    while i < n do
        if i + 1 < n && src.[i] = '/' && src.[i + 1] = '/' then
            i <- i + 2
            while i < n && src.[i] <> '\n' do i <- i + 1
        elif i + 1 < n && src.[i] = '/' && src.[i + 1] = '*' then
            i <- i + 2
            while i + 1 < n && not (src.[i] = '*' && src.[i + 1] = '/') do
                if src.[i] = '\n' then sb.Append('\n') |> ignore
                i <- i + 1
            if i + 1 < n then i <- i + 2
        else
            sb.Append(src.[i]) |> ignore
            i <- i + 1
    sb.ToString()

let private isIdentStart (c: char) = isAsciiLetter c || c = '_'
let private isIdentPart (c: char) = isAsciiLetter c || isAsciiDigit c || c = '_'

let private replaceDefined (macros: Dictionary<string, MacroDef>) (expr: string) : string =
    let sb = StringBuilder(expr.Length)
    let mutable i = 0
    while i < expr.Length do
        if i + 7 <= expr.Length && compareOrdinalSlice expr i "defined" 0 7 = 0 &&
           (i = 0 || not (isIdentPart expr.[i - 1])) &&
           (i + 7 = expr.Length || not (isIdentPart expr.[i + 7])) then
            let mutable j = i + 7
            while j < expr.Length && isAsciiSpace expr.[j] do j <- j + 1
            let hasParen = j < expr.Length && expr.[j] = '('
            if hasParen then
                j <- j + 1
                while j < expr.Length && isAsciiSpace expr.[j] do j <- j + 1
            let s = j
            if j < expr.Length && isIdentStart expr.[j] then
                while j < expr.Length && isIdentPart expr.[j] do j <- j + 1
                let name = expr.Substring(s, j - s)
                let mutable k = j
                if hasParen then
                    while k < expr.Length && isAsciiSpace expr.[k] do k <- k + 1
                    if k < expr.Length && expr.[k] = ')' then k <- k + 1
                sb.Append(if macros.ContainsKey name then "1" else "0") |> ignore
                i <- k
            else
                sb.Append(expr.[i]) |> ignore
                i <- i + 1
        else
            sb.Append(expr.[i]) |> ignore
            i <- i + 1
    sb.ToString()

let private replaceWordMap (body: string) (pMap: Dictionary<string, string>) : string =
    let sb = StringBuilder(body.Length)
    let mutable i = 0
    while i < body.Length do
        if isIdentStart body.[i] then
            let s = i
            while i < body.Length && isIdentPart body.[i] do i <- i + 1
            let w = body.Substring(s, i - s)
            match pMap.TryGetValue w with
            | true, v -> sb.Append(v) |> ignore
            | _ -> sb.Append(w) |> ignore
        else
            sb.Append(body.[i]) |> ignore
            i <- i + 1
    sb.ToString()

let private evalPpExpr (macros: Dictionary<string, MacroDef>) (expr: string) : bool =
    let expanded = replaceDefined macros expr
    // Tokenize simple integer expression
    let toks = List<string>()
    let mutable i = 0
    while i < expanded.Length do
        let c = expanded.[i]
        if isAsciiSpace c then i <- i + 1
        elif isAsciiDigit c then
            let s = i
            while i < expanded.Length && isAsciiAlphaNum expanded.[i] do i <- i + 1
            toks.Add(expanded.Substring(s, i - s))
        elif isAsciiLetter c || c = '_' then
            let s = i
            while i < expanded.Length && (isAsciiAlphaNum expanded.[i] || expanded.[i] = '_') do i <- i + 1
            let id = expanded.Substring(s, i - s)
            match macros.TryGetValue id with
            | true, md when md.Params.IsNone && not (isNullOrWs md.Body) -> toks.Add(trimWs md.Body)
            | _ -> toks.Add("0")
        elif i + 1 < expanded.Length &&
             (expanded.Substring(i, 2) = "&&" || expanded.Substring(i, 2) = "||" ||
              expanded.Substring(i, 2) = "==" || expanded.Substring(i, 2) = "!=" ||
              expanded.Substring(i, 2) = "<=" || expanded.Substring(i, 2) = ">=" ||
              expanded.Substring(i, 2) = "<<" || expanded.Substring(i, 2) = ">>") then
            toks.Add(expanded.Substring(i, 2)); i <- i + 2
        else
            toks.Add(string c); i <- i + 1
    let mutable p = 0
    let peek () = if p < toks.Count then toks.[p] else ""
    let eat () = let t = peek () in p <- p + 1; t
    let parseInt (s: string) =
        try
            if s.Length >= 2 && s.[0] = '0' && (s.[1] = 'x' || s.[1] = 'X') then int64 (parseHexUInt64 (s.Substring 2))
            else parseInt64Invariant (trimEndChars "uUlL" s)
        with _ -> 0L
    let rec pOr () =
        let mutable v = pAnd ()
        while peek () = "||" do eat () |> ignore; let r = pAnd () in v <- if v <> 0L || r <> 0L then 1L else 0L
        v
    and pAnd () =
        let mutable v = pBitOr ()
        while peek () = "&&" do eat () |> ignore; let r = pBitOr () in v <- if v <> 0L && r <> 0L then 1L else 0L
        v
    and pBitOr () =
        let mutable v = pBitXor ()
        while peek () = "|" do eat () |> ignore; v <- v ||| pBitXor ()
        v
    and pBitXor () =
        let mutable v = pBitAnd ()
        while peek () = "^" do eat () |> ignore; v <- v ^^^ pBitAnd ()
        v
    and pBitAnd () =
        let mutable v = pEq ()
        while peek () = "&" do eat () |> ignore; v <- v &&& pEq ()
        v
    and pEq () =
        let mutable v = pRel ()
        while peek () = "==" || peek () = "!=" do
            let op = eat ()
            let r = pRel ()
            v <- if (if op = "==" then v = r else v <> r) then 1L else 0L
        v
    and pRel () =
        let mutable v = pShift ()
        while peek () = "<" || peek () = ">" || peek () = "<=" || peek () = ">=" do
            let op = eat ()
            let r = pShift ()
            v <- if (match op with "<" -> v < r | ">" -> v > r | "<=" -> v <= r | _ -> v >= r) then 1L else 0L
        v
    and pShift () =
        let mutable v = pAdd ()
        while peek () = "<<" || peek () = ">>" do
            let op = eat ()
            let r = int (pAdd ())
            v <- if op = "<<" then v <<< r else v >>> r
        v
    and pAdd () =
        let mutable v = pMul ()
        while peek () = "+" || peek () = "-" do
            let op = eat ()
            let r = pMul ()
            v <- if op = "+" then v + r else v - r
        v
    and pMul () =
        let mutable v = pUnary ()
        while peek () = "*" || peek () = "/" || peek () = "%" do
            let op = eat ()
            let r = pUnary ()
            v <-
                if op = "*" then v * r
                elif r = 0L then 0L
                elif op = "/" then v / r
                else v % r
        v
    and pUnary () =
        match peek () with
        | "!" -> eat () |> ignore; if pUnary () = 0L then 1L else 0L
        | "-" -> eat () |> ignore; -(pUnary ())
        | "+" -> eat () |> ignore; pUnary ()
        | "~" -> eat () |> ignore; ~~~(pUnary ())
        | "(" ->
            eat () |> ignore
            let v = pOr ()
            if peek () = ")" then eat () |> ignore
            v
        | "" -> 0L
        | s -> eat () |> ignore; parseInt s
    pOr () <> 0L

let private expandMacros (macros: Dictionary<string, MacroDef>) (line: string) : string =
    let mutable cur = line
    let mutable iter = 0
    let mutable changed = true
    while changed && iter < 16 do
        changed <- false
        iter <- iter + 1
        let sb = StringBuilder(cur.Length)
        let mutable i = 0
        while i < cur.Length do
            let c = cur.[i]
            if isAsciiLetter c || c = '_' then
                let s = i
                while i < cur.Length && (isAsciiAlphaNum cur.[i] || cur.[i] = '_') do i <- i + 1
                let name = cur.Substring(s, i - s)
                match macros.TryGetValue name with
                | true, md ->
                    match md.Params with
                    | None ->
                        sb.Append(md.Body) |> ignore
                        changed <- true
                    | Some ps ->
                        let mutable j = i
                        while j < cur.Length && isAsciiSpace cur.[j] do j <- j + 1
                        if j < cur.Length && cur.[j] = '(' then
                            let args = List<string>()
                            let argSb = StringBuilder()
                            let mutable depth = 1
                            j <- j + 1
                            while j < cur.Length && depth > 0 do
                                let ch = cur.[j]
                                if ch = '(' then depth <- depth + 1; argSb.Append(ch) |> ignore
                                elif ch = ')' then
                                    depth <- depth - 1
                                    if depth = 0 then args.Add(trimWs (argSb.ToString()))
                                    else argSb.Append(ch) |> ignore
                                elif ch = ',' && depth = 1 then
                                    args.Add(trimWs (argSb.ToString()))
                                    argSb.Clear() |> ignore
                                else
                                    argSb.Append(ch) |> ignore
                                j <- j + 1
                            if depth = 0 then
                                let pMap = Dictionary<string, string>()
                                for k in 0 .. ps.Length - 1 do
                                    pMap.[ps.[k]] <- if k < args.Count then args.[k] else ""
                                let repl = replaceWordMap md.Body pMap
                                sb.Append(repl) |> ignore
                                i <- j
                                changed <- true
                            else
                                sb.Append(name) |> ignore
                        else
                            sb.Append(name) |> ignore
                | _ -> sb.Append(name) |> ignore
            else
                sb.Append(c) |> ignore
                i <- i + 1
        cur <- sb.ToString()
    cur

let private preprocess (source: string) : string * int =
    // Join backslash-newline continuations first
    let joined = source.Replace("\r\n", "\n").Replace("\\\n", " ")
    let cleaned = stripComments joined
    let lines = splitChar '\n' cleaned
    let macros = Dictionary<string, MacroDef>()
    macros.["GL_ES"] <- { Params = None; Body = "1" }
    let mutable version = 100
    macros.["__VERSION__"] <- { Params = None; Body = "100" }
    let stack = Stack<bool * bool>() // (parentActive, branchTakenOrActive)
    let isActive () =
        stack |> Seq.forall (fun (p, a) -> p && a)
    let out = StringBuilder(cleaned.Length)
    for rawLine in lines do
        let trimmed = trimStartWs rawLine
        if trimmed.StartsWith("#") then
            let dir = trimStartWs (trimmed.Substring(1))
            let mutable di = 0
            if dir.Length > 0 && isIdentStart dir.[0] then
                while di < dir.Length && isIdentPart dir.[di] do di <- di + 1
            let kw = dir.Substring(0, di)
            let rest = if di < dir.Length then trimWs (dir.Substring(di)) else ""
            match kw with
            | "version" ->
                let mutable vi = 0
                while vi < rest.Length && isAsciiDigit rest.[vi] do vi <- vi + 1
                if vi > 0 then
                    version <- int (parseInt64Invariant (rest.Substring(0, vi)))
                    macros.["__VERSION__"] <- { Params = None; Body = string version }
            | "ifdef" ->
                let parent = isActive ()
                let cond = parent && macros.ContainsKey((splitSpaceTab rest).[0])
                stack.Push(parent, cond)
            | "ifndef" ->
                let parent = isActive ()
                let cond = parent && not (macros.ContainsKey((splitSpaceTab rest).[0]))
                stack.Push(parent, cond)
            | "if" ->
                let parent = isActive ()
                let cond = parent && evalPpExpr macros rest
                stack.Push(parent, cond)
            | "elif" ->
                if stack.Count > 0 then
                    let (parent, taken) = stack.Pop()
                    let cond = parent && not taken && evalPpExpr macros rest
                    stack.Push(parent, cond)
            | "else" ->
                if stack.Count > 0 then
                    let (parent, taken) = stack.Pop()
                    stack.Push(parent, parent && not taken)
            | "endif" ->
                if stack.Count > 0 then stack.Pop() |> ignore
            | "define" when isActive () ->
                let mutable ni = 0
                if rest.Length > 0 && isIdentStart rest.[0] then
                    while ni < rest.Length && isIdentPart rest.[ni] do ni <- ni + 1
                if ni > 0 then
                    let mname = rest.Substring(0, ni)
                    if ni < rest.Length && rest.[ni] = '(' then
                        let closeIdx = rest.IndexOf(')', ni + 1)
                        if closeIdx > ni then
                            let pText = rest.Substring(ni + 1, closeIdx - ni - 1)
                            let ps = splitChar ',' pText |> Array.map trimWs |> Array.filter (fun s -> s <> "") |> Array.toList
                            let body = if closeIdx + 1 < rest.Length then trimStartWs (rest.Substring(closeIdx + 1)) else ""
                            macros.[mname] <- { Params = Some ps; Body = body }
                    elif ni = rest.Length then
                        macros.[mname] <- { Params = None; Body = "" }
                    elif isAsciiSpace rest.[ni] then
                        macros.[mname] <- { Params = None; Body = trimStartWs (rest.Substring(ni)) }
            | "undef" when isActive () ->
                macros.Remove((splitSpaceTab rest).[0]) |> ignore
            | _ -> ()
            out.Append('\n') |> ignore
        elif isActive () then
            out.Append(expandMacros macros rawLine).Append('\n') |> ignore
        else
            out.Append('\n') |> ignore
    out.ToString(), version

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
    let twoChar = set [ "++"; "--"; "+="; "-="; "*="; "/="; "%="; "=="; "!="; "<="; ">="; "&&"; "||"; "^^"; "<<"; ">>"; "&="; "|="; "^=" ]
    while i < n do
        let c = src.[i]
        if isAsciiSpace c then i <- i + 1
        elif isAsciiLetter c || c = '_' then
            let s = i
            while i < n && (isAsciiAlphaNum src.[i] || src.[i] = '_') do i <- i + 1
            let w = src.Substring(s, i - s)
            if w = "true" then toks.Add(TBool true)
            elif w = "false" then toks.Add(TBool false)
            else toks.Add(TIdent w)
        elif isAsciiDigit c || (c = '.' && i + 1 < n && isAsciiDigit src.[i + 1]) then
            let s = i
            let mutable isFloat = false
            let mutable isHex = false
            if c = '0' && i + 1 < n && (src.[i + 1] = 'x' || src.[i + 1] = 'X') then
                isHex <- true
                i <- i + 2
                while i < n && ((src.[i] >= '0' && src.[i] <= '9') || (src.[i] >= 'a' && src.[i] <= 'f') || (src.[i] >= 'A' && src.[i] <= 'F')) do i <- i + 1
            else
                while i < n && isAsciiDigit src.[i] do i <- i + 1
                if i < n && src.[i] = '.' then
                    isFloat <- true
                    i <- i + 1
                    while i < n && isAsciiDigit src.[i] do i <- i + 1
                if i < n && (src.[i] = 'e' || src.[i] = 'E') then
                    isFloat <- true
                    i <- i + 1
                    if i < n && (src.[i] = '+' || src.[i] = '-') then i <- i + 1
                    while i < n && isAsciiDigit src.[i] do i <- i + 1
            let mutable isUint = false
            if not isHex && i < n && (src.[i] = 'f' || src.[i] = 'F') then
                isFloat <- true; i <- i + 1
            elif i < n && (src.[i] = 'u' || src.[i] = 'U') then
                isUint <- true; i <- i + 1
            let raw =
                if isHex then trimEndChars "uU" (src.Substring(s, i - s))
                else trimEndChars "fFuU" (src.Substring(s, i - s))
            if isFloat then
                toks.Add(TFloat (parseSingleInvariant raw))
            elif isHex then
                let u = parseHexUInt32 (raw.Substring 2)
                if isUint then toks.Add(TUint u) else toks.Add(TInt (int32 u))
            elif isUint then
                toks.Add(TUint (parseUInt32Invariant raw))
            else
                let v = parseInt64Invariant raw
                toks.Add(TInt (int32 v))
        elif i + 2 < n && (src.Substring(i, 3) = "<<=" || src.Substring(i, 3) = ">>=") then
            toks.Add(TPunct (src.Substring(i, 3))); i <- i + 3
        elif i + 1 < n && twoChar.Contains(src.Substring(i, 2)) then
            toks.Add(TPunct (src.Substring(i, 2))); i <- i + 2
        else
            toks.Add(TPunct (string c)); i <- i + 1
    toks.Add(TEOF)
    toks.ToArray()

// --- AST --------------------------------------------------------------------

type private ParamQual = PIn | POut | PInOut

type private Expr =
    | EBool of bool
    | EInt of int32
    | EUint of uint32
    | EFloat of float32
    | EIdent of string
    | ECall of string * Expr list
    | EMember of Expr * string
    | EIndex of Expr * Expr
    | EUnary of string * Expr
    | EPost of string * Expr
    | EBinary of string * Expr * Expr
    | ETernary of Expr * Expr * Expr
    | EAssign of string * Expr * Expr

type private VarDecl = {
    Name: string
    TyName: string
    ArrayLen: int option
    Init: Expr option
}

type private Stmt =
    | SBlock of Stmt list
    | SVar of VarDecl list
    | SExpr of Expr
    | SIf of Expr * Stmt * Stmt option
    | SFor of Stmt option * Expr option * Expr option * Stmt
    | SWhile of Expr * Stmt
    | SDoWhile of Stmt * Expr
    | SSwitch of Expr * (Expr option * Stmt list) list
    | SBreak
    | SContinue
    | SReturn of Expr option
    | SDiscard
    | SEmpty

type private StorageQual = QNone | QConst | QIn | QOut | QUniform

type private GlobalVar = {
    Qual: StorageQual
    LayoutLoc: int option
    Name: string
    TyName: string
    ArrayLen: int option
    Init: Expr option
}

type private UboBlock = {
    Name: string
    InstanceName: string option
    Members: VarDecl list
}

type private StructDef = {
    Name: string
    Fields: (string * string * int option) list // (name, tyName, arrayLen)
}

type private FuncDef = {
    Name: string
    RetTy: string
    Params: (ParamQual * string * string * int option) list // (qual, tyName, name, arrayLen)
    Body: Stmt list
}

type private TopDecl =
    | TDStruct of StructDef
    | TDUbo of UboBlock
    | TDGlobal of GlobalVar
    | TDFunc of FuncDef

// --- Parser -----------------------------------------------------------------

let private typeKeywords =
    set [ "void"; "bool"; "int"; "uint"; "float"
          "vec2"; "vec3"; "vec4"; "ivec2"; "ivec3"; "ivec4"; "uvec2"; "uvec3"; "uvec4"; "bvec2"; "bvec3"; "bvec4"
          "mat2"; "mat3"; "mat4"; "mat2x2"; "mat2x3"; "mat2x4"; "mat3x2"; "mat3x3"; "mat3x4"; "mat4x2"; "mat4x3"; "mat4x4"
          "sampler2D"; "samplerCube"; "sampler2DArray"; "sampler3D"; "isampler2D"; "usampler2D" ]

let private qualifierKeywords =
    set [ "highp"; "mediump"; "lowp"; "flat"; "smooth"; "centroid"; "invariant"; "noperspective" ]

let private parse (toks: Tok[]) : TopDecl list =
    let mutable p = 0
    let structs = HashSet<string>()
    let peek () = if p < toks.Length then toks.[p] else TEOF
    let peekAt k = if p + k < toks.Length then toks.[p + k] else TEOF
    let eat () = let t = peek () in p <- p + 1; t
    let isPunct s = match peek () with TPunct x -> x = s | _ -> false
    let isIdent s = match peek () with TIdent x -> x = s | _ -> false
    let tryPunct s = if isPunct s then (p <- p + 1; true) else false
    let expectPunct s =
        match eat () with
        | TPunct x when x = s -> ()
        | _ -> fail (sprintf "expected '%s'" s)
    let expectIdent () =
        match eat () with
        | TIdent s -> s
        | _ -> fail "expected identifier"
    let skipQuals () =
        while (match peek () with TIdent w -> qualifierKeywords.Contains w | _ -> false) do
            p <- p + 1
    let isTypeName w = typeKeywords.Contains w || structs.Contains w
    let evalSimpleConst (e: Expr) : int =
        let rec ev = function
            | EInt i -> i
            | EUint u -> int u
            | EUnary("-", a) -> -(ev a)
            | EBinary("+", a, b) -> ev a + ev b
            | EBinary("-", a, b) -> ev a - ev b
            | EBinary("*", a, b) -> ev a * ev b
            | EBinary("/", a, b) -> ev a / ev b
            | _ -> fail "expected constant integer array size"
        ev e

    // Expressions
    let rec parseExpr () = parseComma ()
    and parseComma () =
        let mutable e = parseAssign ()
        while tryPunct "," do
            let r = parseAssign ()
            e <- EBinary(",", e, r)
        e
    and parseAssign () =
        let e = parseTernary ()
        match peek () with
        | TPunct op when op = "=" || op = "+=" || op = "-=" || op = "*=" || op = "/=" || op = "%=" || op = "&=" || op = "|=" || op = "^=" || op = "<<=" || op = ">>=" ->
            eat () |> ignore
            EAssign(op, e, parseAssign ())
        | _ -> e
    and parseTernary () =
        let c = parseLogOr ()
        if tryPunct "?" then
            let t = parseExpr ()
            expectPunct ":"
            let f = parseTernary ()
            ETernary(c, t, f)
        else c
    and parseBin next ops =
        let mutable l = next ()
        while (match peek () with TPunct op -> List.contains op ops | _ -> false) do
            let op = match eat () with TPunct s -> s | _ -> ""
            l <- EBinary(op, l, next ())
        l
    and parseLogOr () = parseBin parseLogXor [ "||" ]
    and parseLogXor () = parseBin parseLogAnd [ "^^" ]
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
        | TPunct op when op = "-" || op = "+" || op = "!" || op = "~" || op = "++" || op = "--" ->
            eat () |> ignore
            EUnary(op, parseUnary ())
        | _ -> parsePostfix ()
    and parsePostfix () =
        let mutable e = parsePrimary ()
        let mutable cont = true
        while cont do
            match peek () with
            | TPunct "." ->
                eat () |> ignore
                let m = expectIdent ()
                e <- EMember(e, m)
            | TPunct "[" ->
                eat () |> ignore
                let idx = parseExpr ()
                expectPunct "]"
                e <- EIndex(e, idx)
            | TPunct "++" ->
                eat () |> ignore
                e <- EPost("++", e)
            | TPunct "--" ->
                eat () |> ignore
                e <- EPost("--", e)
            | TPunct "(" ->
                // e.g. float[3](1.0, 2.0, 3.0)
                eat () |> ignore
                let args = parseArgList ()
                match e with
                | EIdent name -> e <- ECall(name, args)
                | EIndex (EIdent name, _) -> e <- ECall(name + "[]", args)
                | _ -> fail "invalid call target"
            | _ -> cont <- false
        e
    and parseArgList () =
        let args = List<Expr>()
        if not (isPunct ")") then
            args.Add(parseAssign ())
            while tryPunct "," do
                args.Add(parseAssign ())
        expectPunct ")"
        List.ofSeq args
    and parsePrimary () =
        match eat () with
        | TBool b -> EBool b
        | TInt i -> EInt i
        | TUint u -> EUint u
        | TFloat f -> EFloat f
        | TIdent name -> EIdent name
        | TPunct "(" ->
            let e = parseExpr ()
            expectPunct ")"
            e
        | _ -> fail "unexpected token in expression"

    let parseOptArray () : int option =
        if tryPunct "[" then
            if tryPunct "]" then Some -1
            else
                let sz = evalSimpleConst (parseAssign ())
                expectPunct "]"
                Some sz
        else None

    let parseLocalVarDecl (tyName: string) : VarDecl list =
        let decls = List<VarDecl>()
        let mutable more = true
        while more do
            let name = expectIdent ()
            let arr = parseOptArray ()
            let init = if tryPunct "=" then Some (parseAssign ()) else None
            decls.Add { Name = name; TyName = tyName; ArrayLen = arr; Init = init }
            more <- tryPunct ","
        expectPunct ";"
        List.ofSeq decls

    let rec parseStmt () : Stmt =
        if tryPunct ";" then SEmpty
        elif isPunct "{" then SBlock (parseBlock ())
        elif isIdent "if" then
            eat () |> ignore
            expectPunct "("
            let c = parseExpr ()
            expectPunct ")"
            let t = parseStmt ()
            let e = if isIdent "else" then (eat () |> ignore; Some (parseStmt ())) else None
            SIf(c, t, e)
        elif isIdent "for" then
            eat () |> ignore
            expectPunct "("
            let init =
                if tryPunct ";" then None
                else
                    skipQuals ()
                    let save = p
                    let isConst = isIdent "const"
                    if isConst then eat () |> ignore
                    match peek () with
                    | TIdent w when isTypeName w ->
                        eat () |> ignore
                        Some (SVar (parseLocalVarDecl w))
                    | _ ->
                        p <- save
                        let e = parseExpr ()
                        expectPunct ";"
                        Some (SExpr e)
            let cond = if isPunct ";" then None else Some (parseExpr ())
            expectPunct ";"
            let step = if isPunct ")" then None else Some (parseExpr ())
            expectPunct ")"
            let body = parseStmt ()
            SFor(init, cond, step, body)
        elif isIdent "while" then
            eat () |> ignore
            expectPunct "("
            let c = parseExpr ()
            expectPunct ")"
            SWhile(c, parseStmt ())
        elif isIdent "do" then
            eat () |> ignore
            let b = parseStmt ()
            if not (isIdent "while") then fail "expected 'while' after do body"
            eat () |> ignore
            expectPunct "("
            let c = parseExpr ()
            expectPunct ")"
            expectPunct ";"
            SDoWhile(b, c)
        elif isIdent "switch" then
            eat () |> ignore
            expectPunct "("
            let scr = parseExpr ()
            expectPunct ")"
            expectPunct "{"
            let cases = List<Expr option * Stmt list>()
            while not (isPunct "}") && peek () <> TEOF do
                let label =
                    if isIdent "case" then
                        eat () |> ignore
                        let e = parseExpr ()
                        expectPunct ":"
                        Some e
                    elif isIdent "default" then
                        eat () |> ignore
                        expectPunct ":"
                        None
                    else fail "expected 'case' or 'default' in switch"
                let body = List<Stmt>()
                while not (isPunct "}" || isIdent "case" || isIdent "default") && peek () <> TEOF do
                    body.Add(parseStmt ())
                cases.Add(label, List.ofSeq body)
            expectPunct "}"
            SSwitch(scr, List.ofSeq cases)
        elif isIdent "break" then eat () |> ignore; expectPunct ";"; SBreak
        elif isIdent "continue" then eat () |> ignore; expectPunct ";"; SContinue
        elif isIdent "discard" then eat () |> ignore; expectPunct ";"; SDiscard
        elif isIdent "return" then
            eat () |> ignore
            if tryPunct ";" then SReturn None
            else
                let e = parseExpr ()
                expectPunct ";"
                SReturn (Some e)
        else
            let save = p
            skipQuals ()
            if isIdent "const" then eat () |> ignore
            skipQuals ()
            match peek (), peekAt 1 with
            | TIdent w, TIdent _ when isTypeName w ->
                eat () |> ignore
                SVar (parseLocalVarDecl w)
            | _ ->
                p <- save
                let e = parseExpr ()
                expectPunct ";"
                SExpr e
    and parseBlock () : Stmt list =
        expectPunct "{"
        let ss = List<Stmt>()
        while not (isPunct "}") && peek () <> TEOF do
            ss.Add(parseStmt ())
        expectPunct "}"
        List.ofSeq ss

    let parseLayout () : int option =
        let mutable loc = None
        if isIdent "layout" then
            eat () |> ignore
            expectPunct "("
            while not (isPunct ")") && peek () <> TEOF do
                let k = expectIdent ()
                if tryPunct "=" then
                    let v = parseAssign ()
                    if k = "location" then loc <- Some (evalSimpleConst v)
                tryPunct "," |> ignore
            expectPunct ")"
        loc

    let decls = List<TopDecl>()
    while peek () <> TEOF do
        if tryPunct ";" then ()
        elif isIdent "precision" then
            while not (tryPunct ";") && peek () <> TEOF do eat () |> ignore
        else
            let mutable loc = parseLayout ()
            let mutable qual = QNone
            let mutable loopQ = true
            while loopQ do
                match peek () with
                | TIdent w when qualifierKeywords.Contains w -> eat () |> ignore
                | TIdent "layout" ->
                    match parseLayout () with
                    | Some l -> loc <- Some l
                    | None -> ()
                | TIdent "const" -> eat () |> ignore; qual <- QConst
                | TIdent "in" | TIdent "attribute" -> eat () |> ignore; qual <- QIn
                | TIdent "out" -> eat () |> ignore; qual <- QOut
                | TIdent "varying" -> eat () |> ignore; qual <- QOut // caller flips for Fragment
                | TIdent "uniform" -> eat () |> ignore; qual <- QUniform
                | _ -> loopQ <- false
            if isIdent "struct" then
                eat () |> ignore
                let sname = expectIdent ()
                expectPunct "{"
                let fields = List<string * string * int option>()
                while not (isPunct "}") && peek () <> TEOF do
                    skipQuals ()
                    let fty = expectIdent ()
                    let fname = expectIdent ()
                    let farr = parseOptArray ()
                    expectPunct ";"
                    fields.Add(fname, fty, farr)
                expectPunct "}"
                structs.Add sname |> ignore
                decls.Add(TDStruct { Name = sname; Fields = List.ofSeq fields })
                if not (tryPunct ";") then
                    let vname = expectIdent ()
                    let varr = parseOptArray ()
                    let init = if tryPunct "=" then Some (parseAssign ()) else None
                    expectPunct ";"
                    decls.Add(TDGlobal { Qual = qual; LayoutLoc = loc; Name = vname; TyName = sname; ArrayLen = varr; Init = init })
            else
                let tyOrBlock = expectIdent ()
                if qual = QUniform && isPunct "{" then
                    // Uniform block: layout(std140) uniform BlockName { ... } [inst];
                    expectPunct "{"
                    let members = List<VarDecl>()
                    while not (isPunct "}") && peek () <> TEOF do
                        skipQuals ()
                        let mty = expectIdent ()
                        let mutable more = true
                        while more do
                            let mname = expectIdent ()
                            let marr = parseOptArray ()
                            members.Add { Name = mname; TyName = mty; ArrayLen = marr; Init = None }
                            more <- tryPunct ","
                        expectPunct ";"
                    expectPunct "}"
                    let instName = if not (isPunct ";") then Some (expectIdent ()) else None
                    expectPunct ";"
                    decls.Add(TDUbo { Name = tyOrBlock; InstanceName = instName; Members = List.ofSeq members })
                elif isPunct ";" then
                    eat () |> ignore // e.g. `invariant gl_Position;`
                else
                    let name = expectIdent ()
                    if isPunct "(" then
                        // Function declaration or definition
                        eat () |> ignore
                        let ps = List<ParamQual * string * string * int option>()
                        if not (isPunct ")") then
                            let mutable more = true
                            while more do
                                skipQuals ()
                                let mutable pq = PIn
                                let mutable pqLoop = true
                                while pqLoop do
                                    match peek () with
                                    | TIdent "in" -> eat () |> ignore; pq <- PIn
                                    | TIdent "out" -> eat () |> ignore; pq <- POut
                                    | TIdent "inout" -> eat () |> ignore; pq <- PInOut
                                    | TIdent "const" -> eat () |> ignore; pq <- PIn
                                    | TIdent w when qualifierKeywords.Contains w -> eat () |> ignore
                                    | _ -> pqLoop <- false
                                let pty = expectIdent ()
                                if pty = "void" && isPunct ")" then ()
                                else
                                    let pname = if isPunct "," || isPunct ")" then "" else expectIdent ()
                                    let parr = parseOptArray ()
                                    ps.Add(pq, pty, pname, parr)
                                more <- tryPunct ","
                        expectPunct ")"
                        if tryPunct ";" then () // prototype
                        else
                            let body = parseBlock ()
                            decls.Add(TDFunc { Name = name; RetTy = tyOrBlock; Params = List.ofSeq ps; Body = body })
                    else
                        let mutable more = true
                        let mutable curName = name
                        while more do
                            let arr = parseOptArray ()
                            let init = if tryPunct "=" then Some (parseAssign ()) else None
                            decls.Add(TDGlobal { Qual = qual; LayoutLoc = loc; Name = curName; TyName = tyOrBlock; ArrayLen = arr; Init = init })
                            more <- tryPunct ","
                            if more then curName <- expectIdent ()
                        expectPunct ";"
    List.ofSeq decls

// --- Type resolution & IR lowering ------------------------------------------

let private resolveTyName (structDefs: Dictionary<string, (string * GlslType) list>) (name: string) : GlslType =
    match name with
    | "void" -> GVoid
    | "bool" -> GBool
    | "int" -> GInt
    | "uint" -> GUint
    | "float" -> GFloat
    | "vec2" -> GVec(F32, 2) | "vec3" -> GVec(F32, 3) | "vec4" -> GVec(F32, 4)
    | "ivec2" -> GVec(I32, 2) | "ivec3" -> GVec(I32, 3) | "ivec4" -> GVec(I32, 4)
    | "uvec2" -> GVec(U32, 2) | "uvec3" -> GVec(U32, 3) | "uvec4" -> GVec(U32, 4)
    | "bvec2" -> GVec(Bool, 2) | "bvec3" -> GVec(Bool, 3) | "bvec4" -> GVec(Bool, 4)
    | "mat2" | "mat2x2" -> GMat(2, 2) | "mat2x3" -> GMat(2, 3) | "mat2x4" -> GMat(2, 4)
    | "mat3x2" -> GMat(3, 2) | "mat3" | "mat3x3" -> GMat(3, 3) | "mat3x4" -> GMat(3, 4)
    | "mat4x2" -> GMat(4, 2) | "mat4x3" -> GMat(4, 3) | "mat4" | "mat4x4" -> GMat(4, 4)
    | "sampler2D" | "isampler2D" | "usampler2D" -> GSampler2D
    | "samplerCube" -> GSamplerCube
    | "sampler2DArray" -> GSampler2DArray
    | "sampler3D" -> GSampler3D
    | other ->
        match structDefs.TryGetValue other with
        | true, fields -> GStruct(other, fields)
        | _ -> fail (sprintf "unknown GLSL type '%s'" other)

type private RVal =
    | RVal of ValueId * Ty
    | RMat of (ValueId * int) list // columns: (vecId, rows)
    | RSampler of binding: int * GlslType
    | RArray of RVal[]
    | RStruct of name: string * (string * RVal) list
    | RVoid

type private Storage =
    | SLocal of ValueId * Ty
    | SMat of (ValueId * int) list // column AllocLocal slots
    | SArray of Storage[]
    | SStruct of string * (string * Storage) list
    | SInput of location: int * Ty * GlslType
    | SOutput of location: int * Ty * GlslType
    | SBuiltinIn of Builtin * Ty
    | SBuiltinOut of Builtin * Ty
    | SUniform of binding: int * baseOffset: int * GlslType * stride: int
    | SSampler of binding: int * GlslType
    | SDummy

let private swizzleIdx (c: char) =
    match c with
    | 'x' | 'r' | 's' -> 0
    | 'y' | 'g' | 't' -> 1
    | 'z' | 'b' | 'p' -> 2
    | 'w' | 'a' | 'q' -> 3
    | _ -> fail (sprintf "invalid swizzle component '%c'" c)

let private tyOfRVal = function
    | RVal (_, t) -> t
    | RMat ((_, r) :: _) -> Vec(F32, r)
    | _ -> fail "expected scalar or vector value"

let private scalarOfTy = function
    | Scalar s | Vec(s, _) -> s
    | Ptr _ -> fail "unexpected ptr type"

let private compCountOfTy = function
    | Scalar _ -> 1
    | Vec(_, n) -> n
    | Ptr _ -> 1

let private glslTyOfRVal = function
    | RVal (_, Scalar F32) -> GFloat
    | RVal (_, Scalar I32) -> GInt
    | RVal (_, Scalar U32) -> GUint
    | RVal (_, Scalar Bool) -> GBool
    | RVal (_, Vec(s, n)) -> GVec(s, n)
    | RMat cols -> GMat(cols.Length, snd cols.Head)
    | RSampler (_, t) -> t
    | RArray xs -> GArray(GVoid, xs.Length)
    | RStruct (n, _) -> GStruct(n, [])
    | RVoid -> GVoid

let compile (opts: CompileOptions) (source: string) : Result<CompiledShader, string> =
    try
        let ppSrc, version = preprocess source
        let toks = tokenize ppSrc
        let decls = parse toks
        let isVertex = match opts.Stage with Vertex -> true | _ -> false
        let isFragment = match opts.Stage with Fragment -> true | _ -> false

        let structDefs = Dictionary<string, (string * GlslType) list>()
        let funcs = List<FuncDef>()
        let globals = List<GlobalVar>()
        let uboBlocksRaw = List<UboBlock>()

        for d in decls do
            match d with
            | TDStruct sd ->
                let fs = sd.Fields |> List.map (fun (fn, ft, farr) ->
                    let baseT = resolveTyName structDefs ft
                    let t = match farr with Some n when n > 0 -> GArray(baseT, n) | _ -> baseT
                    fn, t)
                structDefs.[sd.Name] <- fs
            | TDUbo ub -> uboBlocksRaw.Add ub
            | TDGlobal g -> globals.Add g
            | TDFunc f -> funcs.Add f

        // Resource & reflection tables
        let inputs = List<ActiveAttrib>()
        let outputs = List<ActiveAttrib>()
        let uniforms = List<ActiveUniform>()
        let uniformBlocks = List<UniformBlockInfo>()
        let samplers = List<string * int>()
        let uniDecls = List<UniformDecl>()
        let texDecls = List<TextureDecl>()

        let usedInLocs = HashSet<int>()
        let usedOutLocs = HashSet<int>()
        let mutable nextTexBind = opts.FirstTextureBinding
        let mutable nextUboBind = opts.FirstNamedUboBinding
        let mutable defaultUboOff = 0
        let mutable hasDefaultUbo = false

        let allocLoc (preferred: int option) (explicit: Map<string, int>) (name: string) (used: HashSet<int>) =
            match preferred with
            | Some l -> used.Add l |> ignore; l
            | None ->
                match Map.tryFind name explicit with
                | Some l -> used.Add l |> ignore; l
                | None ->
                    let mutable l = 0
                    while used.Contains l do l <- l + 1
                    used.Add l |> ignore
                    l

        // Global storage map
        let globalEnv = Dictionary<string, Storage>()

        let addDefaultUniform (name: string) (gty: GlslType) =
            hasDefaultUbo <- true
            let align = std140Align gty
            defaultUboOff <- alignUp defaultUboOff align
            let off = defaultUboOff
            let sz = std140Size gty
            defaultUboOff <- off + sz
            let arrLen = match gty with GArray(_, n) -> n | _ -> 1
            uniforms.Add { Name = name; GlslTy = gty; ByteOffset = off; ByteSize = sz; ArrayLength = arrLen; BlockIndex = -1; TextureBinding = -1 }
            let stride = match gty with GArray(el, _) -> alignUp (std140Size el) 16 | _ -> sz
            SUniform(opts.DefaultUboBinding, off, gty, stride)

        let addSamplerUniform (name: string) (gty: GlslType) =
            let b = nextTexBind
            nextTexBind <- nextTexBind + 1
            texDecls.Add { Binding = b; Name = name }
            samplers.Add(name, b)
            uniforms.Add { Name = name; GlslTy = gty; ByteOffset = -1; ByteSize = 0; ArrayLength = 1; BlockIndex = -1; TextureBinding = b }
            SSampler(b, gty)

        // Note: ES 1.00 `varying` in Fragment shader was parsed as QOut; fix to QIn by checking syntax or option:
        // We already know the stage; in ES 1.00 `varying` is out in VS and in in FS.
        // For Fragment stage, distinguish `out vec4` vs `varying` by re-checking:
        // Actually our parser mapped `varying -> QOut`. In Fragment ES 1.00, we can handle `varying` directly if we tag it!
        // Quick clean pass: in Fragment ES 1.00 (version < 300), any global with QOut whose name is NOT in gl_FragColor is treated as QIn.
        let globalConsts = List<string * GlslType * Expr>()
        for g in globals do
            let baseTy = resolveTyName structDefs g.TyName
            let gty = match g.ArrayLen with Some n when n > 0 -> GArray(baseTy, n) | _ -> baseTy
            let effQual =
                if isFragment && version < 300 && g.Qual = QOut then QIn
                else g.Qual
            match effQual with
            | QIn ->
                let irTy =
                    match irTyOfScalarOrVec gty with
                    | Some t -> t
                    | None -> fail (sprintf "unsupported input type for '%s'" g.Name)
                let locMap = if isVertex then opts.ExplicitAttribLocations else opts.VaryingLocations
                let loc = allocLoc g.LayoutLoc locMap g.Name usedInLocs
                inputs.Add { Name = g.Name; Location = loc; GlslTy = gty; IrTy = irTy }
                globalEnv.[g.Name] <- SInput(loc, irTy, gty)
            | QOut ->
                let irTy =
                    match irTyOfScalarOrVec gty with
                    | Some t -> t
                    | None -> fail (sprintf "unsupported output type for '%s'" g.Name)
                let locMap = if isVertex then opts.VaryingLocations else Map.empty
                let loc = allocLoc g.LayoutLoc locMap g.Name usedOutLocs
                outputs.Add { Name = g.Name; Location = loc; GlslTy = gty; IrTy = irTy }
                globalEnv.[g.Name] <- SOutput(loc, irTy, gty)
            | QUniform ->
                if isSampler gty then
                    globalEnv.[g.Name] <- addSamplerUniform g.Name gty
                else
                    globalEnv.[g.Name] <- addDefaultUniform g.Name gty
            | QConst | QNone ->
                match g.Init with
                | Some init -> globalConsts.Add(g.Name, gty, init)
                | None -> globalConsts.Add(g.Name, gty, EFloat 0.0f)

        // Named UBO blocks
        for ub in uboBlocksRaw do
            let binding = nextUboBind
            nextUboBind <- nextUboBind + 1
            let blkIdx = uniformBlocks.Count
            let mutable off = 0
            let mems = List<string * GlslType * int * int>()
            let fieldStores = List<string * Storage>()
            for m in ub.Members do
                let bt = resolveTyName structDefs m.TyName
                let mt = match m.ArrayLen with Some n when n > 0 -> GArray(bt, n) | _ -> bt
                off <- alignUp off (std140Align mt)
                let sz = std140Size mt
                let stride = match mt with GArray(el, _) -> alignUp (std140Size el) 16 | _ -> sz
                mems.Add(m.Name, mt, off, sz)
                let st = SUniform(binding, off, mt, stride)
                fieldStores.Add(m.Name, st)
                let qName = match ub.InstanceName with Some inst -> inst + "." + m.Name | None -> m.Name
                let arrLen = match mt with GArray(_, n) -> n | _ -> 1
                uniforms.Add { Name = qName; GlslTy = mt; ByteOffset = off; ByteSize = sz; ArrayLength = arrLen; BlockIndex = blkIdx; TextureBinding = -1 }
                if ub.InstanceName.IsNone then
                    globalEnv.[m.Name] <- st
                off <- off + sz
            let totalSz = alignUp off 16
            uniformBlocks.Add { Name = ub.Name; Binding = binding; ByteSize = totalSz; Members = List.ofSeq mems }
            uniDecls.Add { Set = 0; Binding = binding; Ty = Vec(U32, 4); Name = ub.Name }
            match ub.InstanceName with
            | Some inst -> globalEnv.[inst] <- SStruct(ub.Name, List.ofSeq fieldStores)
            | None -> ()

        if hasDefaultUbo then
            uniDecls.Insert(0, { Set = 0; Binding = opts.DefaultUboBinding; Ty = Vec(U32, 4); Name = "__default_ubo" })

        // Built-in global variables
        if isVertex then
            globalEnv.["gl_Position"] <- SBuiltinOut(Builtin.Position, Vec(F32, 4))
            globalEnv.["gl_PointSize"] <- SDummy
            globalEnv.["gl_VertexID"] <- SBuiltinIn(Builtin.VertexIndex, Scalar I32)
            globalEnv.["gl_InstanceID"] <- SBuiltinIn(Builtin.InstanceIndex, Scalar I32)
        if isFragment then
            globalEnv.["gl_FragCoord"] <- SBuiltinIn(Builtin.FragCoord, Vec(F32, 4))
            globalEnv.["gl_FrontFacing"] <- SBuiltinIn(Builtin.FrontFacing, Scalar Bool)
            globalEnv.["gl_FragDepth"] <- SBuiltinOut(Builtin.FragDepth, Scalar F32)
            if source.Contains("gl_FragData") then
                let slots =
                    [| for idx in 0 .. 3 ->
                        if not (outputs |> Seq.exists (fun o -> o.Location = idx)) then
                            let loc = allocLoc (Some idx) Map.empty (sprintf "gl_FragData[%d]" idx) usedOutLocs
                            outputs.Add { Name = sprintf "gl_FragData[%d]" idx; Location = loc; GlslTy = GVec(F32, 4); IrTy = Vec(F32, 4) }
                        SOutput(idx, Vec(F32, 4), GVec(F32, 4)) |]
                globalEnv.["gl_FragData"] <- SArray slots
            if (version < 300 && not (source.Contains("gl_FragData"))) || source.Contains("gl_FragColor") then
                let loc = allocLoc (Some 0) Map.empty "gl_FragColor" usedOutLocs
                if not (outputs |> Seq.exists (fun o -> o.Location = 0)) then
                    outputs.Add { Name = "gl_FragColor"; Location = loc; GlslTy = GVec(F32, 4); IrTy = Vec(F32, 4) }
                globalEnv.["gl_FragColor"] <- SOutput(0, Vec(F32, 4), GVec(F32, 4))

        // --- IR emitter helpers ---
        let b = Builder()
        let scopes = Stack<Dictionary<string, Storage>>()
        let pushScope () = scopes.Push(Dictionary<string, Storage>())
        let popScope () = scopes.Pop() |> ignore
        let lookupVar (name: string) : Storage option =
            let mutable res = None
            for s in scopes do
                if res.IsNone then
                    match s.TryGetValue name with
                    | true, st -> res <- Some st
                    | _ -> ()
            if res.IsNone then
                match globalEnv.TryGetValue name with
                | true, st -> res <- Some st
                | _ -> ()
            res
        let defineVar (name: string) (st: Storage) =
            scopes.Peek().[name] <- st

        let constF32 f = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar F32, CF32 f)); id
        let constI32 i = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar I32, CI32 i)); id
        let constU32 u = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar U32, CU32 u)); id
        let constBool bv = let id = b.Fresh() in b.Emit(Instr.Const(id, Scalar Bool, CBool bv)); id
        let zeroOf = function
            | F32 -> constF32 0.0f | I32 -> constI32 0 | U32 -> constU32 0u | Bool -> constBool false
        let oneOf = function
            | F32 -> constF32 1.0f | I32 -> constI32 1 | U32 -> constU32 1u | Bool -> constBool true

        let emitBin (t: Ty) (op: BinOp) (x: ValueId) (y: ValueId) =
            let id = b.Fresh() in b.Emit(Instr.Bin(id, t, op, x, y)); id
        let emitUn (t: Ty) (op: UnOp) (x: ValueId) =
            let id = b.Fresh() in b.Emit(Instr.Un(id, t, op, x)); id
        let emitExtract (s: ScalarTy) (v: ValueId) (idx: int) =
            let id = b.Fresh() in b.Emit(Instr.Extract(id, Scalar s, v, idx)); id
        let emitInsert (t: Ty) (v: ValueId) (idx: int) (x: ValueId) =
            let id = b.Fresh() in b.Emit(Instr.Insert(id, t, v, idx, x)); id
        let emitCompose (t: Ty) (xs: ValueId list) =
            let id = b.Fresh() in b.Emit(Instr.Compose(id, t, xs)); id
        let emitSelect (t: Ty) (c: ValueId) (x: ValueId) (y: ValueId) =
            let id = b.Fresh() in b.Emit(Instr.Select(id, t, c, x, y)); id
        let emitAlloc (t: Ty) =
            let id = b.Fresh() in b.Emit(Instr.AllocLocal(id, t)); id
        let emitLoadLocal (t: Ty) (slot: ValueId) =
            let id = b.Fresh() in b.Emit(Instr.LoadLocal(id, t, slot)); id
        let emitStoreLocal (slot: ValueId) (x: ValueId) =
            b.Emit(Instr.StoreLocal(slot, x))

        let rec allocStorage (gty: GlslType) : Storage =
            match gty with
            | GMat (cols, rows) ->
                SMat [ for _ in 0 .. cols - 1 -> emitAlloc (Vec(F32, rows)), rows ]
            | GArray (elem, n) ->
                SArray [| for _ in 0 .. n - 1 -> allocStorage elem |]
            | GStruct (name, fields) ->
                SStruct(name, [ for (fn, ft) in fields -> fn, allocStorage ft ])
            | _ ->
                match irTyOfScalarOrVec gty with
                | Some t -> SLocal(emitAlloc t, t)
                | None -> fail "cannot allocate local of unsupported type"

        let rec defaultRVal (gty: GlslType) : RVal =
            match gty with
            | GFloat -> RVal(constF32 0.0f, Scalar F32)
            | GInt -> RVal(constI32 0, Scalar I32)
            | GUint -> RVal(constU32 0u, Scalar U32)
            | GBool -> RVal(constBool false, Scalar Bool)
            | GVec (s, n) ->
                let z = zeroOf s
                RVal(emitCompose (Vec(s, n)) (List.init n (fun _ -> z)), Vec(s, n))
            | GMat (cols, rows) ->
                let z = constF32 0.0f
                let col = emitCompose (Vec(F32, rows)) (List.init rows (fun _ -> z))
                RMat (List.init cols (fun _ -> (col, rows)))
            | GArray (el, n) ->
                RArray (Array.init n (fun _ -> defaultRVal el))
            | GStruct (n, fs) ->
                RStruct(n, fs |> List.map (fun (fn, ft) -> fn, defaultRVal ft))
            | _ -> RVoid

        let rec readUniformAt (binding: int) (byteOffId: ValueId) (gty: GlslType) : RVal =
            match gty with
            | GMat (cols, rows) ->
                RMat [
                    for c in 0 .. cols - 1 ->
                        let offId = if c = 0 then byteOffId else emitBin (Scalar I32) BinOp.Add byteOffId (constI32 (c * 16))
                        let vid = b.Fresh()
                        b.Emit(Instr.LoadUniformOffset(vid, Vec(F32, rows), 0, binding, offId))
                        vid, rows
                ]
            | GArray (el, n) ->
                let stride = alignUp (std140Size el) 16
                RArray [|
                    for i in 0 .. n - 1 ->
                        let offId = if i = 0 then byteOffId else emitBin (Scalar I32) BinOp.Add byteOffId (constI32 (i * stride))
                        readUniformAt binding offId el
                |]
            | GStruct (name, fields) ->
                let mutable rel = 0
                RStruct(name, [
                    for (fn, ft) in fields ->
                        rel <- alignUp rel (std140Align ft)
                        let offId = if rel = 0 then byteOffId else emitBin (Scalar I32) BinOp.Add byteOffId (constI32 rel)
                        rel <- rel + std140Size ft
                        fn, readUniformAt binding offId ft
                ])
            | _ ->
                match irTyOfScalarOrVec gty with
                | Some t ->
                    let vid = b.Fresh()
                    b.Emit(Instr.LoadUniformOffset(vid, t, 0, binding, byteOffId))
                    RVal(vid, t)
                | None -> fail "cannot read uniform of unsupported type"

        let outputShadows = Dictionary<int, ValueId>()
        let builtinOutShadows = Dictionary<Builtin, ValueId>()
        let rec loadStorage (st: Storage) : RVal =
            match st with
            | SLocal(slot, t) -> RVal(emitLoadLocal t slot, t)
            | SMat cols -> RMat [ for (slot, rows) in cols -> emitLoadLocal (Vec(F32, rows)) slot, rows ]
            | SArray els -> RArray (els |> Array.map loadStorage)
            | SStruct(n, fs) -> RStruct(n, fs |> List.map (fun (fn, s) -> fn, loadStorage s))
            | SInput(loc, t, _) ->
                let id = b.Fresh() in b.Emit(Instr.LoadInput(id, t, loc)); RVal(id, t)
            | SOutput(loc, t, _) ->
                match outputShadows.TryGetValue loc with
                | true, slot -> RVal(emitLoadLocal t slot, t)
                | _ -> fail (sprintf "cannot read output location %d (no shadow slot)" loc)
            | SBuiltinIn(btn, t) ->
                let id = b.Fresh() in b.Emit(Instr.LoadBuiltin(id, t, btn)); RVal(id, t)
            | SBuiltinOut(btn, t) ->
                match builtinOutShadows.TryGetValue btn with
                | true, slot -> RVal(emitLoadLocal t slot, t)
                | _ -> fail (sprintf "cannot read builtin output %s (no shadow slot)" (Print.builtin btn))
            | SUniform(binding, baseOff, gty, _) ->
                readUniformAt binding (constI32 baseOff) gty
            | SSampler(binding, gty) ->
                RSampler(binding, gty)
            | _ -> fail "cannot read storage"

        let splatScalar (v: ValueId) (s: ScalarTy) (n: int) : ValueId =
            if n = 1 then v
            else emitCompose (Vec(s, n)) (List.init n (fun _ -> v))

        let castScalar (v: ValueId) (fromS: ScalarTy) (toS: ScalarTy) : ValueId =
            if fromS = toS then v
            else
                match fromS, toS with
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

        let coerceTy (rv: RVal) (targetTy: Ty) : ValueId =
            match rv, targetTy with
            | RVal(id, t), dst when t = dst -> id
            | RVal(id, Scalar fs), Scalar ts -> castScalar id fs ts
            | RVal(id, Scalar fs), Vec(ts, n) -> splatScalar (castScalar id fs ts) ts n
            | RVal(id, Vec(fs, n)), Vec(ts, m) when n = m ->
                let cs = [ for i in 0 .. n - 1 -> castScalar (emitExtract fs id i) fs ts ]
                emitCompose (Vec(ts, n)) cs
            | RVal(id, _), _ -> id
            | _ -> fail "cannot coerce value to target type"

        let rec storeStorage (st: Storage) (rv: RVal) : unit =
            match st, rv with
            | SDummy, _ -> ()
            | SLocal(slot, t), _ ->
                emitStoreLocal slot (coerceTy rv t)
            | SOutput(loc, t, _), _ ->
                let v = coerceTy rv t
                match outputShadows.TryGetValue loc with
                | true, slot -> emitStoreLocal slot v
                | _ -> ()
                b.Emit(Instr.StoreOutput(loc, v))
            | SBuiltinOut(btn, t), _ ->
                let v = coerceTy rv t
                match builtinOutShadows.TryGetValue btn with
                | true, slot -> emitStoreLocal slot v
                | _ -> ()
                b.Emit(Instr.StoreBuiltin(btn, v))
            | SMat dstCols, RMat srcCols ->
                listIter2 (fun (slot, _) (vid, _) -> emitStoreLocal slot vid) dstCols srcCols
            | SArray dstEls, RArray srcEls ->
                for i in 0 .. min dstEls.Length srcEls.Length - 1 do
                    storeStorage dstEls.[i] srcEls.[i]
            | SStruct(_, dstFs), RStruct(_, srcFs) ->
                for (fn, dstS) in dstFs do
                    match srcFs |> List.tryFind (fun (sn, _) -> sn = fn) with
                    | Some (_, srv) -> storeStorage dstS srv
                    | None -> ()
            | _ -> fail "cannot store value into target storage"

        let extractComponents (rv: RVal) : (ValueId * ScalarTy) list =
            match rv with
            | RVal(id, Scalar s) -> [ id, s ]
            | RVal(id, Vec(s, n)) -> [ for i in 0 .. n - 1 -> emitExtract s id i, s ]
            | RMat cols ->
                [ for (vid, rows) in cols do
                    for i in 0 .. rows - 1 -> emitExtract F32 vid i, F32 ]
            | _ -> fail "cannot extract scalar components"

        let applyBinary (op: string) (lhs: RVal) (rhs: RVal) : RVal =
            // Matrix multiplication & ops
            match op, lhs, rhs with
            | "*", RMat cols, RVal(v, Vec(F32, vn)) when cols.Length = vn ->
                let rows = snd cols.Head
                let mutable acc =
                    let c0, _ = cols.[0]
                    let x0 = emitExtract F32 v 0
                    emitBin (Vec(F32, rows)) BinOp.Mul c0 x0
                for j in 1 .. cols.Length - 1 do
                    let cj, _ = cols.[j]
                    let xj = emitExtract F32 v j
                    let term = emitBin (Vec(F32, rows)) BinOp.Mul cj xj
                    acc <- emitBin (Vec(F32, rows)) BinOp.Add acc term
                RVal(acc, Vec(F32, rows))
            | "*", RVal(v, Vec(F32, _)), RMat cols ->
                let cs = [ for (cj, _) in cols -> emitBin (Scalar F32) BinOp.Dot v cj ]
                RVal(emitCompose (Vec(F32, cols.Length)) cs, Vec(F32, cols.Length))
            | "*", RMat aCols, RMat bCols ->
                let rows = snd aCols.Head
                let resCols =
                    [ for (bj, _) in bCols ->
                        let mutable acc = emitBin (Vec(F32, rows)) BinOp.Mul (fst aCols.[0]) (emitExtract F32 bj 0)
                        for k in 1 .. aCols.Length - 1 do
                            let term = emitBin (Vec(F32, rows)) BinOp.Mul (fst aCols.[k]) (emitExtract F32 bj k)
                            acc <- emitBin (Vec(F32, rows)) BinOp.Add acc term
                        acc, rows ]
                RMat resCols
            | ("*" | "+" | "-"), RMat cols, RVal(s, Scalar _) ->
                let rows = snd cols.Head
                let bop = match op with "*" -> BinOp.Mul | "+" -> BinOp.Add | _ -> BinOp.Sub
                let sf = castScalar s (scalarOfTy (tyOfRVal rhs)) F32
                let sv = splatScalar sf F32 rows
                RMat [ for (c, r) in cols -> emitBin (Vec(F32, r)) bop c sv, r ]
            | ("*" | "+" | "-"), RVal(s, Scalar _), RMat cols ->
                let rows = snd cols.Head
                let bop = match op with "*" -> BinOp.Mul | "+" -> BinOp.Add | _ -> BinOp.Sub
                let sf = castScalar s (scalarOfTy (tyOfRVal lhs)) F32
                let sv = splatScalar sf F32 rows
                RMat [ for (c, r) in cols -> emitBin (Vec(F32, r)) bop sv c, r ]
            | ("+" | "-"), RMat aCols, RMat bCols ->
                let bop = if op = "+" then BinOp.Add else BinOp.Sub
                RMat (listMap2 (fun (a, r) (c, _) -> emitBin (Vec(F32, r)) bop a c, r) aCols bCols)
            | _, RVal(lv, lt), RVal(rv, rt) ->
                if op = "," then rhs
                else
                // Align scalar/vec and numeric types
                let ls = scalarOfTy lt
                let rs = scalarOfTy rt
                let targetScalar =
                    if ls = rs then ls
                    elif ls = F32 || rs = F32 then F32
                    elif ls = U32 || rs = U32 then U32
                    else I32
                let ln = compCountOfTy lt
                let rn = compCountOfTy rt
                let n = max ln rn
                let opTy = if n = 1 then Scalar targetScalar else Vec(targetScalar, n)
                let lCo = coerceTy lhs opTy
                let rCo = coerceTy rhs opTy
                match op with
                | "+" -> RVal(emitBin opTy BinOp.Add lCo rCo, opTy)
                | "-" -> RVal(emitBin opTy BinOp.Sub lCo rCo, opTy)
                | "*" -> RVal(emitBin opTy BinOp.Mul lCo rCo, opTy)
                | "/" -> RVal(emitBin opTy BinOp.Div lCo rCo, opTy)
                | "%" ->
                    if targetScalar = F32 then
                        // mod(x, y) = x - y * floor(x / y)
                        let q = emitBin opTy BinOp.Div lCo rCo
                        let fl = emitUn opTy UnOp.Floor q
                        RVal(emitBin opTy BinOp.Sub lCo (emitBin opTy BinOp.Mul rCo fl), opTy)
                    else RVal(emitBin opTy BinOp.Rem lCo rCo, opTy)
                | "&" -> RVal(emitBin opTy BinOp.And lCo rCo, opTy)
                | "|" -> RVal(emitBin opTy BinOp.Or lCo rCo, opTy)
                | "^" -> RVal(emitBin opTy BinOp.Xor lCo rCo, opTy)
                | "<<" -> RVal(emitBin opTy BinOp.Shl lCo rCo, opTy)
                | ">>" ->
                    let bop = if targetScalar = U32 then BinOp.LShr else BinOp.AShr
                    RVal(emitBin opTy bop lCo rCo, opTy)
                | "&&" -> RVal(emitBin (Scalar Bool) BinOp.And (coerceTy lhs (Scalar Bool)) (coerceTy rhs (Scalar Bool)), Scalar Bool)
                | "||" -> RVal(emitBin (Scalar Bool) BinOp.Or (coerceTy lhs (Scalar Bool)) (coerceTy rhs (Scalar Bool)), Scalar Bool)
                | "^^" -> RVal(emitBin (Scalar Bool) BinOp.Xor (coerceTy lhs (Scalar Bool)) (coerceTy rhs (Scalar Bool)), Scalar Bool)
                | "==" | "!=" | "<" | "<=" | ">" | ">=" ->
                    let bop =
                        match op with
                        | "==" -> BinOp.Eq | "!=" -> BinOp.Ne | "<" -> BinOp.Lt
                        | "<=" -> BinOp.Le | ">" -> BinOp.Gt | _ -> BinOp.Ge
                    if n = 1 then
                        RVal(emitBin (Scalar Bool) bop lCo rCo, Scalar Bool)
                    else
                        let bTy = Vec(Bool, n)
                        let res = emitBin bTy bop lCo rCo
                        // In GLSL, == and != return scalar bool (all/any)
                        if op = "==" then
                            let mutable acc = emitExtract Bool res 0
                            for i in 1 .. n - 1 do acc <- emitBin (Scalar Bool) BinOp.And acc (emitExtract Bool res i)
                            RVal(acc, Scalar Bool)
                        elif op = "!=" then
                            let mutable acc = emitExtract Bool res 0
                            for i in 1 .. n - 1 do acc <- emitBin (Scalar Bool) BinOp.Or acc (emitExtract Bool res i)
                            RVal(acc, Scalar Bool)
                        else RVal(res, bTy)
                | _ -> fail (sprintf "unsupported binary op '%s'" op)
            | _ -> fail (sprintf "unsupported binary op '%s'" op)

        let constructType (name: string) (args: RVal list) : RVal option =
            match name with
            | "float" | "int" | "uint" | "bool" ->
                let ts = match name with "float" -> F32 | "int" -> I32 | "uint" -> U32 | _ -> Bool
                let (v, fs) = (extractComponents args.Head).Head
                Some (RVal(castScalar v fs ts, Scalar ts))
            | "vec2" | "vec3" | "vec4" | "ivec2" | "ivec3" | "ivec4" | "uvec2" | "uvec3" | "uvec4" | "bvec2" | "bvec3" | "bvec4" ->
                let ts =
                    if name.StartsWith "i" then I32
                    elif name.StartsWith "u" then U32
                    elif name.StartsWith "b" then Bool
                    else F32
                let n = int (name.[name.Length - 1] - '0')
                let comps = args |> List.collect extractComponents
                let vals =
                    if comps.Length = 1 then
                        let (v, fs) = comps.Head
                        List.init n (fun _ -> castScalar v fs ts)
                    elif comps.Length >= n then
                        comps |> List.take n |> List.map (fun (v, fs) -> castScalar v fs ts)
                    else
                        fail (sprintf "%s constructor expects %d components, got %d" name n comps.Length)
                Some (RVal(emitCompose (Vec(ts, n)) vals, Vec(ts, n)))
            | "mat2" | "mat3" | "mat4" | "mat2x2" | "mat3x3" | "mat4x4" ->
                let dim = int (name.[3] - '0')
                match args with
                | [ RMat srcCols ] ->
                    // mat3(mat4) or mat4(mat3)
                    let cols =
                        [ for c in 0 .. dim - 1 ->
                            let cs =
                                [ for r in 0 .. dim - 1 ->
                                    if c < srcCols.Length && r < snd srcCols.[c] then
                                        emitExtract F32 (fst srcCols.[c]) r
                                    elif c = r then constF32 1.0f
                                    else constF32 0.0f ]
                            emitCompose (Vec(F32, dim)) cs, dim ]
                    Some (RMat cols)
                | [ RVal(sv, Scalar fs) ] ->
                    let d = castScalar sv fs F32
                    let z = constF32 0.0f
                    let cols =
                        [ for c in 0 .. dim - 1 ->
                            emitCompose (Vec(F32, dim)) [ for r in 0 .. dim - 1 -> if r = c then d else z ], dim ]
                    Some (RMat cols)
                | _ ->
                    let comps = args |> List.collect extractComponents |> List.map (fun (v, fs) -> castScalar v fs F32)
                    if comps.Length < dim * dim then
                        fail (sprintf "%s constructor expects %d floats, got %d" name (dim * dim) comps.Length)
                    let cols =
                        [ for c in 0 .. dim - 1 ->
                            emitCompose (Vec(F32, dim)) [ for r in 0 .. dim - 1 -> comps.[c * dim + r] ], dim ]
                    Some (RMat cols)
            | other ->
                match structDefs.TryGetValue other with
                | true, fields ->
                    if args.Length <> fields.Length then fail (sprintf "struct %s expects %d args" other fields.Length)
                    Some (RStruct(other, listMap2 (fun (fn, _) v -> fn, v) fields args))
                | _ -> None

        let matTranspose (cols: (ValueId * int) list) : RVal =
            let nCols = cols.Length
            let nRows = snd cols.Head
            let resCols =
                [ for r in 0 .. nRows - 1 ->
                    let elems = [ for c in 0 .. nCols - 1 -> emitExtract F32 (fst cols.[c]) r ]
                    emitCompose (Vec(F32, nCols)) elems, nCols ]
            RMat resCols

        let matDet (cols: (ValueId * int) list) : ValueId =
            let el c r = emitExtract F32 (fst cols.[c]) r
            let sub a c = emitBin (Scalar F32) BinOp.Sub a c
            let add a c = emitBin (Scalar F32) BinOp.Add a c
            let mul a c = emitBin (Scalar F32) BinOp.Mul a c
            match cols.Length with
            | 2 -> sub (mul (el 0 0) (el 1 1)) (mul (el 1 0) (el 0 1))
            | 3 ->
                let a0 = mul (el 0 0) (sub (mul (el 1 1) (el 2 2)) (mul (el 2 1) (el 1 2)))
                let a1 = mul (el 1 0) (sub (mul (el 0 1) (el 2 2)) (mul (el 2 1) (el 0 2)))
                let a2 = mul (el 2 0) (sub (mul (el 0 1) (el 1 2)) (mul (el 1 1) (el 0 2)))
                add (sub a0 a1) a2
            | _ -> fail "determinant only implemented for mat2/mat3"

        let matInverse (cols: (ValueId * int) list) : RVal =
            let el c r = emitExtract F32 (fst cols.[c]) r
            let sub a c = emitBin (Scalar F32) BinOp.Sub a c
            let add a c = emitBin (Scalar F32) BinOp.Add a c
            let mul a c = emitBin (Scalar F32) BinOp.Mul a c
            let neg a = emitUn (Scalar F32) UnOp.Neg a
            let rcp a = emitUn (Scalar F32) UnOp.Rcp a
            match cols.Length with
            | 2 ->
                let invD = rcp (matDet cols)
                let c0 = emitCompose (Vec(F32, 2)) [ mul (el 1 1) invD; mul (neg (el 0 1)) invD ]
                let c1 = emitCompose (Vec(F32, 2)) [ mul (neg (el 1 0)) invD; mul (el 0 0) invD ]
                RMat [ c0, 2; c1, 2 ]
            | 3 ->
                let invD = rcp (matDet cols)
                let cof c r =
                    let c1, c2 = (c + 1) % 3, (c + 2) % 3
                    let r1, r2 = (r + 1) % 3, (r + 2) % 3
                    mul (sub (mul (el c1 r1) (el c2 r2)) (mul (el c2 r1) (el c1 r2))) invD
                // Inverse is transpose of cofactor matrix / det
                RMat [ for c in 0 .. 2 -> emitCompose (Vec(F32, 3)) [ for r in 0 .. 2 -> cof r c ], 3 ]
            | _ -> fail "inverse only implemented for mat2/mat3"

        // --- Statement / expression lowering with function inlining ---
        let mutable inlineDepth = 0
        let returnSlotStack = Stack<(Storage option * ValueId option)>() // (retSlot, returnedFlagSlot)

        let rec evalExpr (e: Expr) : RVal =
            match e with
            | EBool bv -> RVal(constBool bv, Scalar Bool)
            | EInt i -> RVal(constI32 i, Scalar I32)
            | EUint u -> RVal(constU32 u, Scalar U32)
            | EFloat f -> RVal(constF32 f, Scalar F32)
            | EIdent name ->
                match lookupVar name with
                | Some st -> loadStorage st
                | None -> fail (sprintf "undeclared identifier '%s'" name)
            | EMember (target, m) ->
                match evalExpr target with
                | RStruct (_, fields) ->
                    match fields |> List.tryFind (fun (fn, _) -> fn = m) with
                    | Some (_, v) -> v
                    | None -> fail (sprintf "unknown struct member '%s'" m)
                | RVal (id, t) ->
                    let s = scalarOfTy t
                    if m.Length = 1 then
                        RVal(emitExtract s id (swizzleIdx m.[0]), Scalar s)
                    else
                        let cs = [ for ch in m -> emitExtract s id (swizzleIdx ch) ]
                        RVal(emitCompose (Vec(s, m.Length)) cs, Vec(s, m.Length))
                | _ -> fail (sprintf "cannot access member '.%s'" m)
            | EIndex (target, idxE) ->
                let idxV = evalExpr idxE
                let idxI = coerceTy idxV (Scalar I32)
                let constIdx = match idxE with EInt i -> Some i | EUint u -> Some (int u) | _ -> None
                match evalExpr target with
                | RArray els ->
                    match constIdx with
                    | Some i when i >= 0 && i < els.Length -> els.[i]
                    | _ ->
                        let mutable acc = els.[els.Length - 1]
                        for i in els.Length - 2 .. -1 .. 0 do
                            let eq = emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)
                            match acc, els.[i] with
                            | RVal(av, at), RVal(iv, _) -> acc <- RVal(emitSelect at eq iv av, at)
                            | _ -> fail "dynamic array indexing only supports scalar/vec elements"
                        acc
                | RMat cols ->
                    match constIdx with
                    | Some i when i >= 0 && i < cols.Length ->
                        let (vid, rows) = cols.[i]
                        RVal(vid, Vec(F32, rows))
                    | _ ->
                        let rows = snd cols.Head
                        let mutable acc = fst cols.[cols.Length - 1]
                        for i in cols.Length - 2 .. -1 .. 0 do
                            let eq = emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)
                            acc <- emitSelect (Vec(F32, rows)) eq (fst cols.[i]) acc
                        RVal(acc, Vec(F32, rows))
                | RVal (vid, Vec(s, n)) ->
                    match constIdx with
                    | Some i -> RVal(emitExtract s vid i, Scalar s)
                    | None ->
                        let mutable acc = emitExtract s vid (n - 1)
                        for i in n - 2 .. -1 .. 0 do
                            let eq = emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)
                            acc <- emitSelect (Scalar s) eq (emitExtract s vid i) acc
                        RVal(acc, Scalar s)
                | _ -> fail "cannot index value"
            | EUnary (op, inner) ->
                match op with
                | "++" | "--" ->
                    let delta = if op = "++" then 1 else -1
                    let cur = evalExpr inner
                    let t = tyOfRVal cur
                    let one = match scalarOfTy t with F32 -> RVal(constF32 (float32 delta), Scalar F32) | U32 -> RVal(constU32 (uint32 delta), Scalar U32) | _ -> RVal(constI32 delta, Scalar I32)
                    let next = applyBinary "+" cur one
                    assignTo inner next
                    next
                | _ ->
                    let v = evalExpr inner
                    match op, v with
                    | "+", _ -> v
                    | "-", RVal(id, t) -> RVal(emitUn t UnOp.Neg id, t)
                    | "-", RMat cols -> RMat [ for (c, r) in cols -> emitUn (Vec(F32, r)) UnOp.Neg c, r ]
                    | "!", RVal(id, t) -> RVal(emitUn t UnOp.Not id, t)
                    | "~", RVal(id, t) -> RVal(emitUn t UnOp.BitNot id, t)
                    | _ -> fail (sprintf "unsupported unary op '%s'" op)
            | EPost (op, inner) ->
                let cur = evalExpr inner
                let delta = if op = "++" then 1 else -1
                let t = tyOfRVal cur
                let one = match scalarOfTy t with F32 -> RVal(constF32 (float32 delta), Scalar F32) | U32 -> RVal(constU32 (uint32 delta), Scalar U32) | _ -> RVal(constI32 delta, Scalar I32)
                let next = applyBinary "+" cur one
                assignTo inner next
                cur
            | EBinary (op, l, r) ->
                applyBinary op (evalExpr l) (evalExpr r)
            | ETernary (c, t, f) ->
                let cv = coerceTy (evalExpr c) (Scalar Bool)
                let tv = evalExpr t
                let fv = evalExpr f
                match tv, fv with
                | RVal(_, tt), RVal(_, _) ->
                    RVal(emitSelect tt cv (coerceTy tv tt) (coerceTy fv tt), tt)
                | RMat tcs, RMat fcs ->
                    RMat (listMap2 (fun (tc, r) (fc, _) -> emitSelect (Vec(F32, r)) cv tc fc, r) tcs fcs)
                | _ -> fail "ternary operands must have compatible types"
            | EAssign (op, lhs, rhs) ->
                let rv = evalExpr rhs
                let finalVal =
                    if op = "=" then rv
                    else
                        let bop = op.Substring(0, op.Length - 1)
                        applyBinary bop (evalExpr lhs) rv
                assignTo lhs finalVal
                finalVal
            | ECall (name, argExprs) ->
                evalCall name argExprs

        and evalCall (name: string) (argExprs: Expr list) : RVal =
            // Check user-defined function first
            let userFn = funcs |> Seq.tryFind (fun f -> f.Name = name && f.Params.Length = argExprs.Length)
            match userFn with
            | Some fn when name <> "main" ->
                if inlineDepth > 16 then fail (sprintf "recursion or excessive inlining depth in '%s'" name)
                inlineDepth <- inlineDepth + 1
                let retGty = resolveTyName structDefs fn.RetTy
                let retSlot = if retGty = GVoid then None else Some (allocStorage retGty)
                let flagSlot = emitAlloc (Scalar Bool)
                emitStoreLocal flagSlot (constBool false)
                let argVals = argExprs |> List.map evalExpr
                pushScope ()
                let outBindings = List<Expr * Storage>()
                listIter2 (fun (pq, ptyName, pname, parr) (aExpr, aVal) ->
                    let baseT = resolveTyName structDefs ptyName
                    let pt = match parr with Some n when n > 0 -> GArray(baseT, n) | _ -> baseT
                    if isSampler pt then
                        match aVal with
                        | RSampler(bIdx, st) -> defineVar pname (SSampler(bIdx, st))
                        | _ -> fail "expected sampler argument"
                    else
                        let slot = allocStorage pt
                        if pq <> POut then storeStorage slot aVal
                        defineVar pname slot
                        if pq = POut || pq = PInOut then outBindings.Add(aExpr, slot)
                ) fn.Params (listZip argExprs argVals)
                returnSlotStack.Push(retSlot, Some flagSlot)
                execStmtList fn.Body
                returnSlotStack.Pop() |> ignore
                let outVals = [ for (aExpr, slot) in outBindings -> aExpr, loadStorage slot ]
                let retVal = match retSlot with Some s -> loadStorage s | None -> RVoid
                popScope ()
                inlineDepth <- inlineDepth - 1
                for (aExpr, v) in outVals do
                    assignTo aExpr v
                retVal
            | _ ->
                let args = argExprs |> List.map evalExpr
                match constructType name args with
                | Some v -> v
                | None -> evalBuiltinCall name args

        and evalBuiltinCall (name: string) (args: RVal list) : RVal =
            let unaryF32 op =
                match args with
                | [ RVal(x, t) ] ->
                    let ft = match t with Scalar _ -> Scalar F32 | Vec(_, n) -> Vec(F32, n) | _ -> t
                    RVal(emitUn ft op (coerceTy args.Head ft), ft)
                | _ -> fail (sprintf "%s expects 1 arg" name)
            let unarySame op =
                match args with
                | [ RVal(x, t) ] -> RVal(emitUn t op x, t)
                | _ -> fail (sprintf "%s expects 1 arg" name)
            let binF32 op =
                match args with
                | [ a; c ] ->
                    let t = match tyOfRVal a, tyOfRVal c with Vec(_, n), _ | _, Vec(_, n) -> Vec(F32, n) | _ -> Scalar F32
                    RVal(emitBin t op (coerceTy a t) (coerceTy c t), t)
                | _ -> fail (sprintf "%s expects 2 args" name)
            let binSame op =
                match args with
                | [ a; c ] ->
                    let at, ct = tyOfRVal a, tyOfRVal c
                    let n = max (compCountOfTy at) (compCountOfTy ct)
                    let s = scalarOfTy at
                    let t = if n = 1 then Scalar s else Vec(s, n)
                    RVal(emitBin t op (coerceTy a t) (coerceTy c t), t)
                | _ -> fail (sprintf "%s expects 2 args" name)
            match name with
            | "radians" ->
                let k = constF32 (float32 (Math.PI / 180.0))
                applyBinary "*" args.Head (RVal(k, Scalar F32))
            | "degrees" ->
                let k = constF32 (float32 (180.0 / Math.PI))
                applyBinary "*" args.Head (RVal(k, Scalar F32))
            | "sin" -> unaryF32 UnOp.Sin
            | "cos" -> unaryF32 UnOp.Cos
            | "tan" -> unaryF32 UnOp.Tan
            | "asin" -> unaryF32 UnOp.Asin
            | "acos" -> unaryF32 UnOp.Acos
            | "atan" when args.Length = 1 -> unaryF32 UnOp.Atan
            | "atan" when args.Length = 2 -> binF32 BinOp.Atan2
            | "pow" -> binF32 BinOp.Pow
            | "exp2" -> unaryF32 UnOp.Exp2
            | "log2" -> unaryF32 UnOp.Log2
            | "exp" ->
                let log2e = constF32 1.4426950408889634f
                let p = applyBinary "*" args.Head (RVal(log2e, Scalar F32))
                let t = tyOfRVal p
                RVal(emitUn t UnOp.Exp2 (coerceTy p t), t)
            | "log" ->
                let ln2 = constF32 0.6931471805599453f
                let t = tyOfRVal args.Head
                let l = emitUn t UnOp.Log2 (coerceTy args.Head t)
                applyBinary "*" (RVal(l, t)) (RVal(ln2, Scalar F32))
            | "sqrt" -> unaryF32 UnOp.Sqrt
            | "inversesqrt" -> unaryF32 UnOp.Rsqrt
            | "abs" -> unarySame UnOp.Abs
            | "sign" -> unarySame UnOp.Sign
            | "floor" -> unaryF32 UnOp.Floor
            | "ceil" -> unaryF32 UnOp.Ceil
            | "trunc" -> unaryF32 UnOp.Trunc
            | "round" | "roundEven" -> unaryF32 UnOp.Round
            | "fract" -> unaryF32 UnOp.Fract
            | "mod" -> applyBinary "%" args.[0] args.[1]
            | "min" -> binSame BinOp.Min
            | "max" -> binSame BinOp.Max
            | "clamp" ->
                let x, lo, hi = args.[0], args.[1], args.[2]
                let n = max (compCountOfTy (tyOfRVal x)) (max (compCountOfTy (tyOfRVal lo)) (compCountOfTy (tyOfRVal hi)))
                let s = scalarOfTy (tyOfRVal x)
                let t = if n = 1 then Scalar s else Vec(s, n)
                let m = emitBin t BinOp.Max (coerceTy x t) (coerceTy lo t)
                RVal(emitBin t BinOp.Min m (coerceTy hi t), t)
            | "mix" ->
                let x, y, a = args.[0], args.[1], args.[2]
                let n = max (compCountOfTy (tyOfRVal x)) (compCountOfTy (tyOfRVal y))
                let t = if n = 1 then Scalar F32 else Vec(F32, n)
                let xv, yv, av = coerceTy x t, coerceTy y t, coerceTy a t
                let diff = emitBin t BinOp.Sub yv xv
                RVal(emitBin t BinOp.Add xv (emitBin t BinOp.Mul diff av), t)
            | "step" -> binF32 BinOp.Step
            | "smoothstep" ->
                let e0, e1, x = args.[0], args.[1], args.[2]
                let n = max (compCountOfTy (tyOfRVal x)) (max (compCountOfTy (tyOfRVal e0)) (compCountOfTy (tyOfRVal e1)))
                let t = if n = 1 then Scalar F32 else Vec(F32, n)
                let num = emitBin t BinOp.Sub (coerceTy x t) (coerceTy e0 t)
                let den = emitBin t BinOp.Sub (coerceTy e1 t) (coerceTy e0 t)
                let raw = emitBin t BinOp.Div num den
                let z = splatScalar (constF32 0.0f) F32 n
                let o = splatScalar (constF32 1.0f) F32 n
                let tCl = emitBin t BinOp.Min (emitBin t BinOp.Max raw z) o
                let c3 = splatScalar (constF32 3.0f) F32 n
                let c2 = splatScalar (constF32 2.0f) F32 n
                let inner = emitBin t BinOp.Sub c3 (emitBin t BinOp.Mul c2 tCl)
                RVal(emitBin t BinOp.Mul (emitBin t BinOp.Mul tCl tCl) inner, t)
            | "length" ->
                let v = args.Head
                RVal(emitUn (Scalar F32) UnOp.Length (coerceTy v (tyOfRVal v)), Scalar F32)
            | "distance" ->
                let t = tyOfRVal args.[0]
                RVal(emitBin (Scalar F32) BinOp.Distance (coerceTy args.[0] t) (coerceTy args.[1] t), Scalar F32)
            | "dot" ->
                let t = tyOfRVal args.[0]
                match t with
                | Scalar F32 -> applyBinary "*" args.[0] args.[1]
                | _ -> RVal(emitBin (Scalar F32) BinOp.Dot (coerceTy args.[0] t) (coerceTy args.[1] t), Scalar F32)
            | "cross" ->
                RVal(emitBin (Vec(F32, 3)) BinOp.Cross (coerceTy args.[0] (Vec(F32, 3))) (coerceTy args.[1] (Vec(F32, 3))), Vec(F32, 3))
            | "normalize" ->
                let t = tyOfRVal args.Head
                RVal(emitUn t UnOp.Normalize (coerceTy args.Head t), t)
            | "reflect" ->
                let t = tyOfRVal args.[0]
                RVal(emitBin t BinOp.Reflect (coerceTy args.[0] t) (coerceTy args.[1] t), t)
            | "refract" ->
                let iV, nV, eta = args.[0], args.[1], args.[2]
                let t = tyOfRVal iV
                let iv, nv, ev = coerceTy iV t, coerceTy nV t, coerceTy eta (Scalar F32)
                let ndi = emitBin (Scalar F32) BinOp.Dot nv iv
                let k = emitBin (Scalar F32) BinOp.Sub (constF32 1.0f) (emitBin (Scalar F32) BinOp.Mul (emitBin (Scalar F32) BinOp.Mul ev ev) (emitBin (Scalar F32) BinOp.Sub (constF32 1.0f) (emitBin (Scalar F32) BinOp.Mul ndi ndi)))
                let cond = emitBin (Scalar Bool) BinOp.Lt k (constF32 0.0f)
                let zero = splatScalar (constF32 0.0f) F32 (compCountOfTy t)
                let term1 = emitBin t BinOp.Mul iv (splatScalar ev F32 (compCountOfTy t))
                let s = emitBin (Scalar F32) BinOp.Add (emitBin (Scalar F32) BinOp.Mul ev ndi) (emitUn (Scalar F32) UnOp.Sqrt (emitBin (Scalar F32) BinOp.Max k (constF32 0.0f)))
                let term2 = emitBin t BinOp.Mul nv (splatScalar s F32 (compCountOfTy t))
                let r = emitBin t BinOp.Sub term1 term2
                RVal(emitSelect t cond zero r, t)
            | "transpose" ->
                match args.Head with RMat cols -> matTranspose cols | _ -> fail "transpose expects matrix"
            | "determinant" ->
                match args.Head with RMat cols -> RVal(matDet cols, Scalar F32) | _ -> fail "determinant expects matrix"
            | "inverse" ->
                match args.Head with RMat cols -> matInverse cols | _ -> fail "inverse expects matrix"
            | "dFdx" ->
                let t = tyOfRVal args.Head
                let id = b.Fresh() in b.Emit(Instr.Dfdx(id, t, coerceTy args.Head t)); RVal(id, t)
            | "dFdy" ->
                let t = tyOfRVal args.Head
                let id = b.Fresh() in b.Emit(Instr.Dfdy(id, t, coerceTy args.Head t)); RVal(id, t)
            | "fwidth" ->
                let t = tyOfRVal args.Head
                let x = coerceTy args.Head t
                let dx = b.Fresh() in b.Emit(Instr.Dfdx(dx, t, x))
                let dy = b.Fresh() in b.Emit(Instr.Dfdy(dy, t, x))
                RVal(emitBin t BinOp.Add (emitUn t UnOp.Abs dx) (emitUn t UnOp.Abs dy), t)
            | "floatBitsToInt" ->
                let t = tyOfRVal args.Head
                let dstT = match t with Vec(_, n) -> Vec(I32, n) | _ -> Scalar I32
                let srcT = match t with Vec(_, n) -> Vec(F32, n) | _ -> Scalar F32
                RVal(emitUn dstT UnOp.BitcastFToI (coerceTy args.Head srcT), dstT)
            | "floatBitsToUint" ->
                let t = tyOfRVal args.Head
                let dstT = match t with Vec(_, n) -> Vec(U32, n) | _ -> Scalar U32
                let srcT = match t with Vec(_, n) -> Vec(F32, n) | _ -> Scalar F32
                RVal(emitUn dstT UnOp.BitcastFToU (coerceTy args.Head srcT), dstT)
            | "intBitsToFloat" ->
                let t = tyOfRVal args.Head
                let dstT = match t with Vec(_, n) -> Vec(F32, n) | _ -> Scalar F32
                let srcT = match t with Vec(_, n) -> Vec(I32, n) | _ -> Scalar I32
                RVal(emitUn dstT UnOp.BitcastIToF (coerceTy args.Head srcT), dstT)
            | "uintBitsToFloat" ->
                let t = tyOfRVal args.Head
                let dstT = match t with Vec(_, n) -> Vec(F32, n) | _ -> Scalar F32
                let srcT = match t with Vec(_, n) -> Vec(U32, n) | _ -> Scalar U32
                RVal(emitUn dstT UnOp.BitcastUToF (coerceTy args.Head srcT), dstT)
            | "texture" | "texture2D" | "textureProj" ->
                match args with
                | RSampler(binding, GSampler2DArray) :: uvw :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.SampleTexture(id, Vec(F32, 4), binding, coerceTy uvw (Vec(F32, 3))))
                    RVal(id, Vec(F32, 4))
                | RSampler(binding, _) :: uv :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.SampleTexture(id, Vec(F32, 4), binding, coerceTy uv (Vec(F32, 2))))
                    RVal(id, Vec(F32, 4))
                | _ -> fail (sprintf "%s expects (sampler, uv)" name)
            | "textureLod" | "texture2DLodEXT" ->
                match args with
                | RSampler(binding, GSampler2DArray) :: uvw :: lod :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.SampleTextureLod(id, Vec(F32, 4), binding, coerceTy uvw (Vec(F32, 3)), coerceTy lod (Scalar F32)))
                    RVal(id, Vec(F32, 4))
                | RSampler(binding, _) :: uv :: lod :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.SampleTextureLod(id, Vec(F32, 4), binding, coerceTy uv (Vec(F32, 2)), coerceTy lod (Scalar F32)))
                    RVal(id, Vec(F32, 4))
                | _ -> fail (sprintf "%s expects (sampler, uv, lod)" name)
            | "textureGrad" ->
                match args with
                | RSampler(binding, sty) :: coord :: ddx :: ddy :: _ ->
                    let ddxV = coerceTy ddx (Vec(F32, 2))
                    let ddyV = coerceTy ddy (Vec(F32, 2))
                    let len2X = emitBin (Scalar F32) BinOp.Dot ddxV ddxV
                    let len2Y = emitBin (Scalar F32) BinOp.Dot ddyV ddyV
                    let maxLen2 = emitBin (Scalar F32) BinOp.Max len2X len2Y
                    let clamped = emitBin (Scalar F32) BinOp.Max maxLen2 (constF32 1e-12f)
                    let lod = emitBin (Scalar F32) BinOp.Mul (emitUn (Scalar F32) UnOp.Log2 clamped) (constF32 0.5f)
                    let coordTy = if sty = GSampler2DArray then Vec(F32, 3) else Vec(F32, 2)
                    let id = b.Fresh()
                    b.Emit(Instr.SampleTextureLod(id, Vec(F32, 4), binding, coerceTy coord coordTy, lod))
                    RVal(id, Vec(F32, 4))
                | _ -> fail "textureGrad expects (sampler, coord, dPdx, dPdy)"
            | "texelFetch" ->
                match args with
                | RSampler(binding, GSampler2DArray) :: coord :: lod :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.TexelFetch(id, Vec(F32, 4), binding, coerceTy coord (Vec(I32, 3)), coerceTy lod (Scalar I32)))
                    RVal(id, Vec(F32, 4))
                | RSampler(binding, _) :: coord :: lod :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.TexelFetch(id, Vec(F32, 4), binding, coerceTy coord (Vec(I32, 2)), coerceTy lod (Scalar I32)))
                    RVal(id, Vec(F32, 4))
                | _ -> fail "texelFetch expects (sampler, ivec2/ivec3, lod)"
            | "textureSize" ->
                match args with
                | RSampler(binding, GSampler2DArray) :: lod :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.TextureSize(id, Vec(I32, 3), binding, coerceTy lod (Scalar I32)))
                    RVal(id, Vec(I32, 3))
                | RSampler(binding, _) :: lod :: _ ->
                    let id = b.Fresh()
                    b.Emit(Instr.TextureSize(id, Vec(I32, 2), binding, coerceTy lod (Scalar I32)))
                    RVal(id, Vec(I32, 2))
                | _ -> fail "textureSize expects (sampler, lod)"
            | "any" ->
                let v = args.Head
                let n = compCountOfTy (tyOfRVal v)
                let id = coerceTy v (if n = 1 then Scalar Bool else Vec(Bool, n))
                if n = 1 then RVal(id, Scalar Bool)
                else
                    let mutable acc = emitExtract Bool id 0
                    for i in 1 .. n - 1 do acc <- emitBin (Scalar Bool) BinOp.Or acc (emitExtract Bool id i)
                    RVal(acc, Scalar Bool)
            | "all" ->
                let v = args.Head
                let n = compCountOfTy (tyOfRVal v)
                let id = coerceTy v (if n = 1 then Scalar Bool else Vec(Bool, n))
                if n = 1 then RVal(id, Scalar Bool)
                else
                    let mutable acc = emitExtract Bool id 0
                    for i in 1 .. n - 1 do acc <- emitBin (Scalar Bool) BinOp.And acc (emitExtract Bool id i)
                    RVal(acc, Scalar Bool)
            | "not" -> unarySame UnOp.Not
            | other -> fail (sprintf "unsupported GLSL built-in function '%s'" other)

        and assignTo (lhs: Expr) (rv: RVal) : unit =
            match lhs with
            | EIdent name ->
                match lookupVar name with
                | Some st -> storeStorage st rv
                | None -> fail (sprintf "undeclared assignment target '%s'" name)
            | EMember (target, m) ->
                match resolveLStorage target with
                | SStruct(_, fields) ->
                    match fields |> List.tryFind (fun (fn, _) -> fn = m) with
                    | Some (_, st) -> storeStorage st rv
                    | None -> fail (sprintf "unknown struct member '%s'" m)
                | baseSt ->
                    let cur = loadStorage baseSt
                    match cur with
                    | RVal(baseId, (Vec(s, _) as bt)) ->
                        let mutable v = baseId
                        let srcComps = extractComponents rv
                        for i in 0 .. m.Length - 1 do
                            let ci = swizzleIdx m.[i]
                            let (sv, sf) = if i < srcComps.Length then srcComps.[i] else srcComps.Head
                            v <- emitInsert bt v ci (castScalar sv sf s)
                        storeStorage baseSt (RVal(v, bt))
                    | _ -> fail (sprintf "cannot swizzle-assign '%s'" m)
            | EIndex (target, idxE) ->
                let constIdx = match idxE with EInt i -> Some i | EUint u -> Some (int u) | _ -> None
                let st = resolveLStorage target
                match st with
                | SArray els ->
                    match constIdx with
                    | Some i when i >= 0 && i < els.Length -> storeStorage els.[i] rv
                    | _ ->
                        let idxI = coerceTy (evalExpr idxE) (Scalar I32)
                        for i in 0 .. els.Length - 1 do
                            let eq = emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)
                            let cur = loadStorage els.[i]
                            match cur, rv with
                            | RVal(cv, ct), _ -> storeStorage els.[i] (RVal(emitSelect ct eq (coerceTy rv ct) cv, ct))
                            | _ -> fail "dynamic array element assign requires scalar/vec"
                | SMat cols ->
                    match constIdx with
                    | Some i when i >= 0 && i < cols.Length ->
                        let (slot, rows) = cols.[i]
                        emitStoreLocal slot (coerceTy rv (Vec(F32, rows)))
                    | _ ->
                        let idxI = coerceTy (evalExpr idxE) (Scalar I32)
                        for i in 0 .. cols.Length - 1 do
                            let (slot, rows) = cols.[i]
                            let eq = emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)
                            let cur = emitLoadLocal (Vec(F32, rows)) slot
                            emitStoreLocal slot (emitSelect (Vec(F32, rows)) eq (coerceTy rv (Vec(F32, rows))) cur)
                | _ ->
                    let cur = loadStorage st
                    match cur with
                    | RVal(baseId, (Vec(s, _) as vt)) ->
                        let sv = coerceTy rv (Scalar s)
                        match constIdx with
                        | Some i -> storeStorage st (RVal(emitInsert vt baseId i sv, vt))
                        | None ->
                            let idxI = coerceTy (evalExpr idxE) (Scalar I32)
                            let mutable v = baseId
                            for i in 0 .. compCountOfTy vt - 1 do
                                let eq = emitBin (Scalar Bool) BinOp.Eq idxI (constI32 i)
                                let curC = emitExtract s v i
                                v <- emitInsert vt v i (emitSelect (Scalar s) eq sv curC)
                            storeStorage st (RVal(v, vt))
                    | _ -> fail "invalid indexed assignment target"
            | _ -> fail "invalid assignment target"

        and resolveLStorage (e: Expr) : Storage =
            match e with
            | EIdent name ->
                match lookupVar name with
                | Some st -> st
                | None -> fail (sprintf "undeclared lvalue '%s'" name)
            | EMember (t, m) ->
                match resolveLStorage t with
                | SStruct(_, fields) ->
                    match fields |> List.tryFind (fun (fn, _) -> fn = m) with
                    | Some (_, s) -> s
                    | None -> fail (sprintf "unknown member '%s'" m)
                | _ -> fail (sprintf "cannot take storage of '.%s'" m)
            | EIndex (t, idxE) ->
                match resolveLStorage t, idxE with
                | SArray els, EInt i -> els.[i]
                | SMat cols, EInt i -> SLocal(fst cols.[i], Vec(F32, snd cols.[i]))
                | _ -> fail "nested dynamic lvalue indexing unsupported"
            | _ -> fail "invalid lvalue"

        and captureBlock (f: unit -> unit) : Block =
            let outer = b.Take()
            f ()
            let inner = b.Take()
            for ins in outer.Instrs do b.Emit ins
            inner

        and execStmtList (ss: Stmt list) : unit =
            for s in ss do
                if returnSlotStack.Count > 0 then
                    match returnSlotStack.Peek() with
                    | _, Some flag ->
                        let returned = emitLoadLocal (Scalar Bool) flag
                        let notRet = emitUn (Scalar Bool) UnOp.Not returned
                        let body = captureBlock (fun () -> execStmt s)
                        b.Emit(Instr.If(notRet, body, { Instrs = [] }))
                    | _ -> execStmt s
                else
                    execStmt s

        and execStmt (s: Stmt) : unit =
            match s with
            | SEmpty -> ()
            | SBlock ss ->
                pushScope ()
                execStmtList ss
                popScope ()
            | SVar decls ->
                for d in decls do
                    let bt = resolveTyName structDefs d.TyName
                    let gty = match d.ArrayLen with Some n when n > 0 -> GArray(bt, n) | _ -> bt
                    let st = allocStorage gty
                    match d.Init with
                    | Some init -> storeStorage st (evalExpr init)
                    | None -> ()
                    defineVar d.Name st
            | SExpr e -> evalExpr e |> ignore
            | SIf (cond, t, fOpt) ->
                let cv = coerceTy (evalExpr cond) (Scalar Bool)
                let tBlk = captureBlock (fun () -> execStmt t)
                let fBlk = captureBlock (fun () -> match fOpt with Some f -> execStmt f | None -> ())
                b.Emit(Instr.If(cv, tBlk, fBlk))
            | SWhile (cond, body) ->
                let blk = captureBlock (fun () ->
                    let cv = coerceTy (evalExpr cond) (Scalar Bool)
                    let exitBlk = captureBlock (fun () -> b.Emit Instr.Break)
                    b.Emit(Instr.If(cv, { Instrs = [] }, exitBlk))
                    execStmt body)
                b.Emit(Instr.Loop blk)
            | SDoWhile (body, cond) ->
                let blk = captureBlock (fun () ->
                    execStmt body
                    let cv = coerceTy (evalExpr cond) (Scalar Bool)
                    let exitBlk = captureBlock (fun () -> b.Emit Instr.Break)
                    b.Emit(Instr.If(cv, { Instrs = [] }, exitBlk)))
                b.Emit(Instr.Loop blk)
            | SFor (initOpt, condOpt, stepOpt, body) ->
                pushScope ()
                match initOpt with Some i -> execStmt i | None -> ()
                let blk = captureBlock (fun () ->
                    match condOpt with
                    | Some c ->
                        let cv = coerceTy (evalExpr c) (Scalar Bool)
                        let exitBlk = captureBlock (fun () -> b.Emit Instr.Break)
                        b.Emit(Instr.If(cv, { Instrs = [] }, exitBlk))
                    | None -> ()
                    execStmt body
                    match stepOpt with Some st -> evalExpr st |> ignore | None -> ())
                b.Emit(Instr.Loop blk)
                popScope ()
            | SSwitch (scr, cases) ->
                let sv = evalExpr scr
                let stripTrailingBreak (stmts: Stmt list) =
                    stmts |> List.filter (function SBreak -> false | _ -> true)
                let rec buildCases = function
                    | [] -> ()
                    | (None, body) :: rest ->
                        execStmtList (stripTrailingBreak body)
                        buildCases rest
                    | (Some caseExpr, body) :: rest ->
                        let cv = coerceTy (applyBinary "==" sv (evalExpr caseExpr)) (Scalar Bool)
                        let tBlk = captureBlock (fun () -> execStmtList (stripTrailingBreak body))
                        let fBlk = captureBlock (fun () -> buildCases rest)
                        b.Emit(Instr.If(cv, tBlk, fBlk))
                buildCases cases
            | SBreak -> b.Emit Instr.Break
            | SContinue -> b.Emit Instr.Continue
            | SDiscard -> b.Emit Instr.Discard
            | SReturn eOpt ->
                if returnSlotStack.Count > 0 then
                    let (retSlot, flagSlot) = returnSlotStack.Peek()
                    match retSlot, eOpt with
                    | Some slot, Some e -> storeStorage slot (evalExpr e)
                    | _ -> ()
                    match flagSlot with
                    | Some f -> emitStoreLocal f (constBool true)
                    | None -> ()
                else
                    b.Emit Instr.Return

        // Compile `main`
        let mainFn =
            match funcs |> Seq.tryFind (fun f -> f.Name = "main") with
            | Some f -> f
            | None -> fail "GLSL shader missing 'void main()'"

        pushScope ()
        // Allocate shadow locals for all output/builtin-output variables so GLSL
        // code can read back from `out` variables and `gl_Position` in the same stage.
        for kv in globalEnv do
            match kv.Value with
            | SOutput(loc, t, _) when not (outputShadows.ContainsKey loc) ->
                outputShadows.[loc] <- emitAlloc t
            | SBuiltinOut(btn, t) when not (builtinOutShadows.ContainsKey btn) ->
                builtinOutShadows.[btn] <- emitAlloc t
            | _ -> ()
        for (gn, gty, init) in globalConsts do
            let st = allocStorage gty
            storeStorage st (evalExpr init)
            defineVar gn st
        execStmtList mainFn.Body
        popScope ()
        b.Emit Instr.Return

        let kernel : Kernel = {
            Name = match opts.Stage with Vertex -> "glsl_vs" | Fragment -> "glsl_fs" | Compute _ -> "glsl_cs"
            Stage = opts.Stage
            Inputs = inputs |> Seq.map (fun a -> ({ Index = a.Location; Ty = a.IrTy; Name = a.Name } : InputDecl)) |> Seq.toList
            Outputs = outputs |> Seq.map (fun a -> ({ Index = a.Location; Ty = a.IrTy; Name = a.Name } : OutputDecl)) |> Seq.toList
            Uniforms = List.ofSeq uniDecls
            Buffers = []
            Textures = List.ofSeq texDecls
            Body = b.Take()
            NextId = b.NextId
            SharedBytes = 0
        }

        match Validate.kernel kernel with
        | Error e -> Error (sprintf "GLSL lowered invalid IR: %s" e)
        | Ok () ->
            Ok {
                Kernel = kernel
                Inputs = List.ofSeq inputs
                Outputs = List.ofSeq outputs
                Uniforms = List.ofSeq uniforms
                UniformBlocks = List.ofSeq uniformBlocks
                DefaultUboBytes = alignUp defaultUboOff 16
                Samplers = List.ofSeq samplers
            }
    with
    | GlslError msg -> Error (sprintf "GLSL error: %s" msg)
    | ex -> Error (sprintf "GLSL internal error: %s" ex.Message)
