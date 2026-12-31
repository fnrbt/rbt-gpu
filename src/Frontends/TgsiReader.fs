module Gpu.TgsiReader

open System
open System.Collections.Generic
open Gpu.RbtCompat
open Gpu.Ir

// Gallium TGSI text reader -> Gpu.Ir.Kernel (GLES 2.0 & GLES 3.0 / VirGL v2).
//
// Combines full GLES 3.0 support (multi-UBO CONST[0..14][idx], SV[INSTANCEID/VERTEXID],
// full integer ALU, 2D/2D_ARRAY/CUBE textures with TEX/TXB/TXL/TXF/TXD/TXQ, 4-target MRT
// OUT COLOR[0..3]) with structured control flow (IF/UIF/ELSE/ENDIF, BGNLOOP/ENDLOOP/BRK/CONT),
// KILL/KILL_IF, _SAT modifier, gl_FragCoord origin metadata, and packed vertex decoding.

exception private InvalidShader of string
let private reject message = raise (InvalidShader message)
let private check condition message = if not condition then reject message

let private maxText = 262144
let private maxLine = 1024
let private maxInstructions = 4096
/// Far above what the other limits allow a supported shader to need.
let private maxTokens = 262144u
/// Maximum UBO constant buffer slot index (0..14 = 15 UBO slots >= 12 required by GLES 3.0).
let private maxConstantSlot = 14
/// Maximum fragment MRT color targets (OUT COLOR[0..3]).
let private maxColorAttachments = 4

[<RequireQualifiedAccess>]
type private File = In | Out | Temp | Imm | Const | Sv | Addr

[<RequireQualifiedAccess>]
type private TexTarget = D2 | D2Array | Cube

/// Value of one register component. Moves only copy these, without emitting IR.
[<RequireQualifiedAccess>]
type private Lane =
    /// Outside the declaration's mask: neither readable nor writable.
    | Undeclared
    | Unwritten
    | ConstF32 of float32
    | ConstI32 of int32
    | ConstU32 of uint32
    | Component of source:ValueId * scalar:ScalarTy * width:int * channel:int

let private float4 = Vec(F32,4)
let private typedVec (s:ScalarTy) (n:int) = if n = 1 then Scalar s else Vec(s,n)
let private floats n = typedVec F32 n
let private componentsOf (s:ScalarTy) (id:ValueId) (n:int) = Array.init n (fun i -> Lane.Component(id,s,n,i))
let private components id n = componentsOf F32 id n
let private allLanes = [|0;1;2;3|]

let private isFloatConst = function Lane.ConstF32 _ -> true | _ -> false
let private isIntConst = function Lane.ConstI32 _ -> true | _ -> false
let private isUintConst = function Lane.ConstU32 _ -> true | _ -> false

/// Whether the lanes are exactly the components of vector `id` with scalar type `s`, in order.
let private isWhole (s:ScalarTy) (id:ValueId) (lanes:Lane[]) =
    let matches i =
        match lanes[i] with
        | Lane.Component(source,scalar,width,channel) -> source = id && scalar = s && width = lanes.Length && channel = i
        | _ -> false
    let mutable i = 0
    while i < lanes.Length && matches i do i <- i+1
    i = lanes.Length

// Varying locations: GENERIC[0..15] then COLOR[0..1] (at 16..17).
let private positionLocation = -1
let private fragCoordLocation = -2
let private faceLocation = -3
let private psizeLocation = -4
let private maxGenericLocations = 16

/// A partial mask is part of the name, so that linking also compares masks.
let private varyingName location (mask:int[]) =
    let name =
        if location < maxGenericLocations then "GENERIC" + string location
        else "COLOR" + string (location - maxGenericLocations)
    if mask.Length = 4 then name else name + "_" + String(mask |> Array.map (fun i -> "xyzw"[i]))

/// Set 0 binding for a constant buffer slot.
/// Slot 0 keeps the legacy bindings (16 fragment, 17 vertex); UBO slots 1..14 use
/// disjoint bindings 18..31 (fragment) and 33..46 (vertex).
let constantSlotBinding (isVertex:bool) (slot:int) : int =
    if slot = 0 then (if isVertex then 17 else 16)
    elif isVertex then 32 + slot
    else 18 + slot

[<RequireQualifiedAccess>]
type private CfFrame =
    | IfThen of parent: ResizeArray<Instr> * cond: ValueId * thenInstrs: ResizeArray<Instr>
    | IfElse of parent: ResizeArray<Instr> * cond: ValueId * thenInstrs: ResizeArray<Instr> * elseInstrs: ResizeArray<Instr>
    | LoopBody of parent: ResizeArray<Instr> * bodyInstrs: ResizeArray<Instr>

/// Single forward pass over one line. The text has no control characters, so NUL
/// can stand for the end of the line.
type private Scanner(line:string) =
    let mutable pos = 0
    let peek () = if pos < line.Length then line[pos] else '\000'
    let channel () = "xyzw".IndexOf(peek())
    let digits () =
        let start = pos
        while isAsciiDigit(peek()) do pos <- pos+1
        check (pos > start) "expected digits"
    member _.AtDigit = isAsciiDigit(peek())
    member _.Skip() = while peek() = ' ' do pos <- pos+1
    member _.Try(c:char) =
        let found = (peek() = c)
        if found then pos <- pos+1
        found
    member this.Expect(c:char) = check (this.Try(c)) "unexpected or missing punctuation"
    /// Consume a leading `[slot]` when followed by another `[` (e.g. `CONST[1][0]`).
    member this.TryDimension(limit:int) : struct(bool*int) =
        let saved = pos
        if this.Try('[') && isAsciiDigit(peek()) then
            let mutable scan = pos
            while scan < line.Length && isAsciiDigit(line[scan]) do scan <- scan + 1
            if scan + 1 < line.Length && line[scan] = ']' && line[scan + 1] = '[' then
                let slot = this.Nat(limit)
                this.Expect(']')
                struct(true, slot)
            else
                pos <- saved
                struct(false, 0)
        else
            pos <- saved
            struct(false, 0)
    member this.Space() =
        this.Expect(' ')
        this.Skip()
    /// Consume an optional comma before a further operand or qualifier.
    member this.More() =
        this.Skip()
        let found = this.Try(',')
        if found then this.Skip()
        found
    member this.Comma() = check (this.More()) "missing operand or qualifier"
    member this.Done() =
        this.Skip()
        check (pos = line.Length) "unexpected trailing text"
    member _.Word() =
        let start = pos
        check (isAsciiLetterUpper(peek())) "expected a keyword"
        while isAsciiLetterUpper(peek()) || isAsciiDigit(peek()) || peek() = '_' do pos <- pos+1
        line.Substring(start,pos-start)
    /// Limits fit in 32 bits, so checking every digit also excludes overflow.
    member private _.Decimal(limit:uint32) : uint32 =
        let start = pos
        let mutable n = 0UL
        check (isAsciiDigit(peek())) "expected a number"
        while isAsciiDigit(peek()) do
            n <- n*10UL + (uint64 (peek()) - uint64 '0')
            check (n <= uint64 limit) ("number " + string n + " out of range (limit " + string limit + ")")
            pos <- pos+1
        check (pos = start+1 || line[start] <> '0') "number has leading zeros"
        uint32 n
    member this.Nat(limit:int) : int = int (this.Decimal(uint32 limit))
    member this.UInt32Val() : uint32 = this.Decimal UInt32.MaxValue
    member this.Int32Val() : int32 =
        let neg = this.Try('-')
        if not neg then this.Try('+') |> ignore
        let limit = if neg then 0x80000000u else uint32 Int32.MaxValue
        let mag = this.Decimal limit
        if neg then int32 (0u - mag) else int32 mag
    member _.Channels() =
        let found = ResizeArray<int>()
        while channel() >= 0 do
            found.Add(channel())
            pos <- pos+1
        found.ToArray()
    member this.Mask() =
        if this.Try('.') then
            let mask = this.Channels()
            let mutable asc = mask.Length > 0
            for i = 1 to mask.Length - 1 do
                if mask.[i - 1] >= mask.[i] then asc <- false
            check asc "invalid write mask"
            mask
        else allLanes
    member this.Swizzle() =
        if this.Try('.') then
            let swizzle = this.Channels()
            check (swizzle.Length >= 1 && swizzle.Length <= 4) "invalid swizzle"
            if swizzle.Length = 4 then swizzle
            else
                let last = swizzle[swizzle.Length - 1]
                Array.init 4 (fun i -> if i < swizzle.Length then swizzle[i] else last)
        else allLanes
    /// A finite decimal number, or the bits of one as 0x and eight digits.
    member this.Float() : float32 =
        let start = pos
        let mutable x = 0f
        if compareOrdinalSlice line pos "0x" 0 2 = 0 then
            pos <- pos+2
            while isAsciiHexDigit(peek()) do pos <- pos+1
            check (pos-start = 10) "expected eight hexadecimal digits"
            let bits = parseHexUInt32(line.Substring(start+2,8))
            x <- uint32BitsToSingle bits
        else
            let sign () = if not (this.Try('-')) then this.Try('+') |> ignore
            sign()
            digits()
            if this.Try('.') then digits()
            if this.Try('e') || this.Try('E') then
                sign()
                digits()
            let number = line.Substring(start,pos-start)
            let okNum, parsedNum = tryParseSingleInvariant number
            check okNum "invalid number"
            x <- parsedNum
        check (singleIsFinite x) "immediate is not finite"
        x
    /// Scan a texture target: `2D`, `2D_ARRAY`, or `CUBE`.
    member this.TexTarget() : TexTarget =
        this.Comma()
        if this.Try('2') && this.Try('D') then
            if this.Try('_') then
                let suffix = this.Word()
                if suffix = "ARRAY" then TexTarget.D2Array
                elif suffix = "RECT" then TexTarget.D2
                else reject ("unsupported texture target 2D_" + suffix)
            else
                TexTarget.D2
        else
            let w = this.Word()
            if w = "CUBE" || w = "SHADOWCUBE" then TexTarget.Cube
            elif w = "SHADOW2D" || w = "RECT" then TexTarget.D2
            elif w = "SHADOW2D_ARRAY" then TexTarget.D2Array
            else reject ("unsupported texture target " + w)

let private fileOf word =
    match word with
    | "IN" -> File.In
    | "OUT" -> File.Out
    | "TEMP" -> File.Temp
    | "IMM" -> File.Imm
    | "CONST" -> File.Const
    | "SV" -> File.Sv
    | "ADDR" -> File.Addr
    | _ -> reject ("unsupported register file " + word)

let private lastIndex file =
    match file with
    | File.In | File.Out -> 15
    | File.Temp -> 511
    | File.Imm -> 255
    | File.Const -> 1023
    | File.Sv -> 7
    | File.Addr -> 3

/// Set 0 binding of sampler slot 0, and the last slot. Slots are tracked in 32-bit masks.
let private textureLayout vertex = if vertex then struct(8,7) else struct(0,15)

/// A bracketed index or inclusive range.
let private scanRange (s:Scanner) limit =
    s.Expect('[')
    let first = s.Nat(limit)
    let last =
        if s.Try('.') then
            s.Expect('.')
            s.Nat(limit)
        else first
    s.Expect(']')
    check (first <= last) "reversed register range"
    struct(first,last)

/// `capacity` bounds the binary TGSI words that the text assembles to.
/// Returns `(Kernel, perSlotConstantBytes, fragCoordLowerLeft)`.
let private lower stage flipY (capacity:uint32) (text:string) : struct(Kernel*int[]*bool) =
    let vertex =
        match stage with
        | Vertex -> true
        | Fragment -> false
        | Compute _ -> reject "compute shaders are not supported"
    check (not (isNull text) && text.Length <= maxText) "missing or oversized shader text"
    let mutable printable = true
    for i = 0 to text.Length - 1 do
        let c = text.[i]
        if not (c = '\n' || (c >= ' ' && c <= '~')) then printable <- false
    check printable "shader text is not printable ASCII"
    check (capacity <= maxTokens) "token count out of range"
    let remaining = ref capacity
    let charge words =
        check (words <= remaining.Value) "token count is too small for the shader"
        remaining.Value <- remaining.Value - words
    charge 2u // header and processor

    let lines = splitChar '\n' text
    let expectedHdr = if vertex then "VERT" else "FRAG"
    check (lines[0] = expectedHdr) ("shader header does not match the stage (exp=" + expectedHdr + " got=" + (if lines[0].Length > 24 then lines[0].Substring(0, 24) else lines[0]) + " len=" + string text.Length + ")")

    // Pre-scan for registers written inside structured control flow (IF/UIF/BGNLOOP).
    let cfWritten = HashSet<struct(File*int*int)>()
    let mutable scanDepth = 0
    for number in 1 .. lines.Length - 1 do
        let line = lines[number]
        let mutable p = 0
        while p < line.Length && line[p] = ' ' do p <- p + 1
        if p < line.Length && isAsciiDigit line[p] then
            while p < line.Length && isAsciiDigit line[p] do p <- p + 1
            if p < line.Length && line[p] = ':' then
                p <- p + 1
                while p < line.Length && line[p] = ' ' do p <- p + 1
        let w0 = p
        while p < line.Length && (isAsciiLetterUpper line[p] || isAsciiDigit line[p] || line[p] = '_') do p <- p + 1
        let op = line.Substring(w0, p - w0)
        match op with
        | "IF" | "UIF" | "BGNLOOP" -> scanDepth <- scanDepth + 1
        | "ENDIF" | "ENDLOOP" -> if scanDepth > 0 then scanDepth <- scanDepth - 1
        | "" | "PROPERTY" | "DCL" | "IMM" | "ELSE" | "BRK" | "CONT" | "KILL" | "KILL_IF" | "NOP" | "END" -> ()
        | _ when scanDepth > 0 ->
            while p < line.Length && line[p] = ' ' do p <- p + 1
            let d0 = p
            while p < line.Length && isAsciiLetterUpper line[p] do p <- p + 1
            let regFile = line.Substring(d0, p - d0)
            if (regFile = "TEMP" || regFile = "OUT" || regFile = "ADDR") && p < line.Length && line[p] = '[' then
                p <- p + 1
                let n0 = p
                while p < line.Length && isAsciiDigit line[p] do p <- p + 1
                if p > n0 && p < line.Length && line[p] = ']' then
                    let okIdx, idx = tryParseInt32Invariant (line.Substring(n0, p - n0))
                    if okIdx && idx >= 0 then
                        let rf = if regFile = "TEMP" then File.Temp elif regFile = "OUT" then File.Out else File.Addr
                        cfWritten.Add(struct(rf, 0, idx)) |> ignore
        | _ -> ()

    let builder = Builder()
    let rootBlock = ResizeArray<Instr>()
    let mutable curBlock = rootBlock
    let cfStack = Stack<CfFrame>()
    let emit (instr: Instr) = curBlock.Add instr
    let value (make:ValueId -> Instr) : ValueId =
        let id = builder.Fresh()
        emit (make id)
        id
    let valueRoot (make:ValueId -> Instr) : ValueId =
        let id = builder.Fresh()
        rootBlock.Add(make id)
        id

    // Keyed by (File, slot, index) where slot=0 for all files except CONST[slot][idx].
    let registers = Dictionary<struct(File*int*int),Lane[]>()
    let locals = Dictionary<struct(File*int*int),ValueId>()
    let declaredLanes = Dictionary<struct(File*int*int),bool[]>()
    let writtenLanes = Dictionary<struct(File*int*int),bool[]>()
    let dirtyInBlock = HashSet<struct(File*int*int)>()
    let needsReload = HashSet<struct(File*int*int)>()
    let zeroVec4 =
        lazy (valueRoot (fun id -> Instr.Const(id,float4,CVec [CF32 0f;CF32 0f;CF32 0f;CF32 0f])))
    let constF32Cache = Dictionary<uint32,ValueId>()
    let constF32 (x:float32) : ValueId =
        let bits = singleToUInt32Bits x
        match constF32Cache.TryGetValue bits with
        | true, id -> id
        | _ ->
            let id = valueRoot (fun v -> Instr.Const(v,Scalar F32,CF32 x))
            constF32Cache.Add(bits, id)
            id
    let constU32Cache = Dictionary<uint32,ValueId>()
    let constU32 (x:uint32) : ValueId =
        match constU32Cache.TryGetValue x with
        | true, id -> id
        | _ ->
            let id = valueRoot (fun v -> Instr.Const(v,Scalar U32,CU32 x))
            constU32Cache.Add(x, id)
            id
    let constI32Cache = Dictionary<int32,ValueId>()
    let constI32 (x:int32) : ValueId =
        match constI32Cache.TryGetValue x with
        | true, id -> id
        | _ ->
            let id = valueRoot (fun v -> Instr.Const(v,Scalar I32,CI32 x))
            constI32Cache.Add(x, id)
            id

    let inputs = ResizeArray<InputDecl>()
    /// Location and output register, one per semantic.
    let outputs = Dictionary<int,int>()
    let properties = HashSet<string>()
    let extractedStack = Stack<Dictionary<struct(ValueId*ScalarTy*int),ValueId>>()
    extractedStack.Push(Dictionary<struct(ValueId*ScalarTy*int),ValueId>())
    let pushScope () = extractedStack.Push(Dictionary<struct(ValueId*ScalarTy*int),ValueId>())
    let popScope () = extractedStack.Pop() |> ignore
    let tryFindExtracted key =
        let mutable found = false
        let mutable res = 0
        for scope in extractedStack do
            if not found then
                match scope.TryGetValue key with
                | true, x -> found <- true; res <- x
                | _ -> ()
        if found then ValueSome res else ValueNone

    let struct(textureBase,lastSlot) = textureLayout vertex
    // Slot masks: declared SAMP and SVIEW, and those sampled.
    let samplers = ref 0u
    let views = ref 0u
    let sampled = ref 0u
    let viewTargets = Dictionary<int, TexTarget>()
    // Per-slot constant declarations & max bytes read (`CONST[0..14][0..1023]`).
    let declaredConstants = Array.init (maxConstantSlot + 1) (fun _ -> Array.zeroCreate<bool> (lastIndex File.Const + 1))
    let maxDeclaredConst = Array.create (maxConstantSlot + 1) (-1)
    let constantBytes = Array.zeroCreate<int> (maxConstantSlot + 1)
    let mutable fragCoordLowerLeft = false
    let mutable fragCoordInteger = false
    let mutable usesFragCoord = false

    // --- typed value coercion helpers ---
    let bitcastScalar (srcTy:ScalarTy) (dstTy:ScalarTy) (v:ValueId) : ValueId =
        if srcTy = dstTy then v
        else
            match srcTy, dstTy with
            | F32, I32 -> value (fun id -> Instr.Un(id, Scalar I32, UnOp.BitcastFToI, v))
            | F32, U32 -> value (fun id -> Instr.Un(id, Scalar U32, UnOp.BitcastFToU, v))
            | I32, F32 -> value (fun id -> Instr.Un(id, Scalar F32, UnOp.BitcastIToF, v))
            | U32, F32 -> value (fun id -> Instr.Un(id, Scalar F32, UnOp.BitcastUToF, v))
            | I32, U32 ->
                let f = value (fun id -> Instr.Un(id, Scalar F32, UnOp.BitcastIToF, v))
                value (fun id -> Instr.Un(id, Scalar U32, UnOp.BitcastFToU, f))
            | U32, I32 ->
                let f = value (fun id -> Instr.Un(id, Scalar F32, UnOp.BitcastUToF, v))
                value (fun id -> Instr.Un(id, Scalar I32, UnOp.BitcastFToI, f))
            | Bool, U32 ->
                let z = constU32 0u
                let o = constU32 0xFFFFFFFFu
                value (fun id -> Instr.Select(id, Scalar U32, v, o, z))
            | Bool, I32 ->
                let z = constI32 0
                let o = constI32 -1
                value (fun id -> Instr.Select(id, Scalar I32, v, o, z))
            | Bool, F32 ->
                let z = constU32 0u
                let o = constU32 0xFFFFFFFFu
                let m = value (fun id -> Instr.Select(id, Scalar U32, v, o, z))
                value (fun id -> Instr.Un(id, Scalar F32, UnOp.BitcastUToF, m))
            | U32, Bool ->
                let z = constU32 0u
                value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, v, z))
            | I32, Bool ->
                let z = constI32 0
                value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, v, z))
            | F32, Bool ->
                let bits = value (fun id -> Instr.Un(id, Scalar U32, UnOp.BitcastFToU, v))
                let z = constU32 0u
                value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, bits, z))
            | _ -> v

    let scalarAs (dstTy:ScalarTy) (lane:Lane) : ValueId =
        match lane with
        | Lane.Undeclared | Lane.Unwritten -> reject "component is never written"
        | Lane.ConstF32 x ->
            match dstTy with
            | F32 -> constF32 x
            | I32 -> constI32 (singleToInt32Bits x)
            | U32 -> constU32 (singleToUInt32Bits x)
            | Bool -> value (fun v -> Instr.Const(v, Scalar Bool, CBool (singleToUInt32Bits x <> 0u)))
        | Lane.ConstI32 i ->
            match dstTy with
            | I32 -> constI32 i
            | U32 -> constU32 (uint32 i)
            | F32 ->
                let f = int32BitsToSingle i
                check (singleIsFinite f) "immediate is not finite"
                constF32 f
            | Bool -> value (fun v -> Instr.Const(v, Scalar Bool, CBool (i <> 0)))
        | Lane.ConstU32 u ->
            match dstTy with
            | U32 -> constU32 u
            | I32 -> constI32 (int32 u)
            | F32 ->
                let f = uint32BitsToSingle u
                check (singleIsFinite f) "immediate is not finite"
                constF32 f
            | Bool -> value (fun v -> Instr.Const(v, Scalar Bool, CBool (u <> 0u)))
        | Lane.Component(id, srcTy, 1, _) -> bitcastScalar srcTy dstTy id
        | Lane.Component(id, srcTy, _, channel) ->
            let key = struct(id, srcTy, channel)
            let raw =
                match tryFindExtracted key with
                | ValueSome x -> x
                | ValueNone ->
                    let x = value (fun v -> Instr.Extract(v, Scalar srcTy, id, channel))
                    extractedStack.Peek().Add(key, x)
                    x
            bitcastScalar srcTy dstTy raw

    let scalar lane = scalarAs F32 lane

    /// One value holding all lanes as `dstTy`, reusing an existing vector where possible.
    let gatherAs (dstTy:ScalarTy) (lanes:Lane[]) : ValueId =
        let n = lanes.Length
        match lanes[0] with
        | first when n = 1 -> scalarAs dstTy first
        | Lane.Component(id, srcTy, _, _) when srcTy = dstTy && isWhole dstTy id lanes -> id
        | Lane.ConstF32 _ when dstTy = F32 && Array.forall isFloatConst lanes ->
            let constants = lanes |> Array.choose (function Lane.ConstF32 x -> Some (CF32 x) | _ -> None)
            value (fun v -> Instr.Const(v, typedVec F32 n, CVec (List.ofArray constants)))
        | Lane.ConstI32 _ when dstTy = I32 && Array.forall isIntConst lanes ->
            let constants = lanes |> Array.choose (function Lane.ConstI32 x -> Some (CI32 x) | _ -> None)
            value (fun v -> Instr.Const(v, typedVec I32 n, CVec (List.ofArray constants)))
        | Lane.ConstU32 _ when dstTy = U32 && Array.forall isUintConst lanes ->
            let constants = lanes |> Array.choose (function Lane.ConstU32 x -> Some (CU32 x) | _ -> None)
            value (fun v -> Instr.Const(v, typedVec U32 n, CVec (List.ofArray constants)))
        | _ ->
            let parts = lanes |> Array.map (scalarAs dstTy) |> List.ofArray
            value (fun v -> Instr.Compose(v, typedVec dstTy n, parts))

    let gather lanes = gatherAs F32 lanes

    let ensureLoaded key =
        if needsReload.Remove key then
            let slot = locals[key]
            let loaded = value (fun v -> Instr.LoadLocal(v,float4,slot))
            let decl = declaredLanes[key]
            let lanes = registers[key]
            for i in 0..3 do
                lanes[i] <- if decl[i] then Lane.Component(loaded,F32,4,i) else Lane.Undeclared
    let flushKey key =
        let slot = locals[key]
        let lanes = registers[key]
        let flushLanes = lanes |> Array.map (function Lane.Undeclared | Lane.Unwritten -> Lane.ConstF32 0f | l -> l)
        emit (Instr.StoreLocal(slot,gather flushLanes))
    let flushAllDirty () =
        if dirtyInBlock.Count > 0 then
            for key in dirtyInBlock do
                flushKey key
            dirtyInBlock.Clear()
    let invalidateCfWritten () =
        for key in locals.Keys do
            needsReload.Add key |> ignore

    let binTyped (s:ScalarTy) (resTy:ScalarTy) op (x:Lane[]) (y:Lane[]) =
        let n = x.Length
        let a = gatherAs s x
        let b = gatherAs s y
        componentsOf resTy (value (fun v -> Instr.Bin(v, typedVec resTy n, op, a, b))) n

    let bin op (x:Lane[]) (y:Lane[]) = binTyped F32 F32 op x y

    let unTyped (s:ScalarTy) (resTy:ScalarTy) op (x:Lane[]) =
        let n = x.Length
        let a = gatherAs s x
        componentsOf resTy (value (fun v -> Instr.Un(v, typedVec resTy n, op, a))) n

    let negate (x:Lane[]) =
        if Array.forall isFloatConst x then
            x |> Array.map (function Lane.ConstF32 c -> Lane.ConstF32 (-c) | lane -> lane)
        else
            unTyped F32 F32 UnOp.Neg x

    let absLanes (x:Lane[]) =
        if Array.forall isFloatConst x then
            x |> Array.map (function Lane.ConstF32 c -> Lane.ConstF32 (abs c) | lane -> lane)
        else
            unTyped F32 F32 UnOp.Abs x

    let saturate (x:Lane[]) =
        let zeros = Array.create x.Length (Lane.ConstF32 0f)
        let ones = Array.create x.Length (Lane.ConstF32 1f)
        bin BinOp.Min (bin BinOp.Max x zeros) ones

    let compareFloat01 op (x:Lane[]) (y:Lane[]) =
        Array.init x.Length (fun i ->
            let a = scalar x[i]
            let b = scalar y[i]
            let c = value (fun v -> Instr.Bin(v,Scalar Bool,op,a,b))
            let one = constF32 1f
            let zero = constF32 0f
            Lane.Component(value (fun v -> Instr.Select(v,Scalar F32,c,one,zero)),F32,1,0))

    // --- declarations ---
    let property (s:Scanner) =
        charge 2u
        s.Space()
        let name = s.Word()
        check (properties.Add name) "duplicate property"
        s.Space()
        match name with
        | "NEXT_SHADER" when vertex -> check (s.Word() = "FRAG") "unsupported next shader stage"
        | "FS_COLOR0_WRITES_ALL_CBUFS" when not vertex -> s.Nat(1) |> ignore
        | "MUL_ZERO_WINS" -> s.Nat(1) |> ignore
        | "FS_EARLY_DEPTH_STENCIL" when not vertex -> s.Nat(1) |> ignore
        | "FS_COORD_ORIGIN" when not vertex ->
            let v = s.Word()
            if v = "UPPER_LEFT" then fragCoordLowerLeft <- false
            elif v = "LOWER_LEFT" then fragCoordLowerLeft <- true
            else reject ("unsupported property FS_COORD_ORIGIN " + v)
        | "FS_COORD_PIXEL_CENTER" when not vertex ->
            let v = s.Word()
            if v = "HALF_INTEGER" then fragCoordInteger <- false
            elif v = "INTEGER" then fragCoordInteger <- true
            else reject ("unsupported property FS_COORD_PIXEL_CENTER " + v)
        | "FS_DEPTH_LAYOUT" when not vertex ->
            if s.AtDigit then s.Nat(3) |> ignore else s.Word() |> ignore
        | _ -> reject ("unsupported property " + name)
        s.Done()

    let semantic (s:Scanner) file =
        charge 1u
        s.Comma()
        let name = s.Word()
        let index =
            if s.Try('[') then
                let index = s.Nat(255)
                s.Expect(']')
                index
            else 0
        match name with
        | "POSITION" when vertex && file = File.Out && index = 0 -> positionLocation
        | "POSITION" when not vertex && file = File.In && index = 0 -> fragCoordLocation
        | "FACE" when not vertex && file = File.In && index = 0 -> faceLocation
        | "COLOR" when not vertex && file = File.Out && index < maxColorAttachments -> index
        | "GENERIC" when (vertex || file = File.In) && index < maxGenericLocations -> index
        | "COLOR" when (vertex || file = File.In) && index < 2 -> maxGenericLocations + index
        | "PSIZE" when vertex && file = File.Out && index = 0 -> psizeLocation
        | _ -> reject ("unsupported semantic " + name)

    /// Add the slots of a SAMP or SVIEW declaration to `declared`.
    let declareSlots (s:Scanner) (declared:uint32 ref) =
        let struct(first,last) = scanRange s lastSlot
        let slots = ((1u <<< (last-first+1)) - 1u) <<< first
        check (declared.Value &&& slots = 0u) "duplicate sampler or sampler view declaration"
        declared.Value <- declared.Value ||| slots
        struct(first, last)

    /// `CONST[i]` (slot 0) or `CONST[slot][i]` (`slot` in `0..14`).
    let constantDimension (s:Scanner) =
        let struct(hasDim, slot) = s.TryDimension maxConstantSlot
        if hasDim then charge 1u
        slot

    let declareConstants (s:Scanner) =
        let slot = constantDimension s
        let struct(first,last) = scanRange s (lastIndex File.Const)
        check (s.Mask().Length = 4) "partial register declaration"
        for i in first..last do
            check (not declaredConstants[slot].[i]) "duplicate register declaration"
            declaredConstants[slot].[i] <- true
        if last > maxDeclaredConst[slot] then maxDeclaredConst[slot] <- last

    let declareSv (s:Scanner) =
        let struct(first,last) = scanRange s (lastIndex File.Sv)
        check (first = last) "system value register range is not supported"
        charge 1u
        s.Comma()
        let svName = s.Word()
        let builtin =
            match svName with
            | "INSTANCEID" when vertex -> Builtin.InstanceIndex
            | "VERTEXID" when vertex -> Builtin.VertexIndex
            | "FACE" when not vertex -> Builtin.FrontFacing
            | _ -> reject ("unsupported system value semantic " + svName)
        let ty = if builtin = Builtin.FrontFacing then Bool else I32
        let v = valueRoot (fun id -> Instr.LoadBuiltin(id, Scalar ty, builtin))
        let lanes = Array.create 4 (Lane.Component(v, ty, 1, 0))
        check (dictTryAdd registers (struct(File.Sv, 0, first)) lanes) "duplicate register declaration"

    let declareRegister (s:Scanner) file =
        check (file <> File.Imm) "immediates are not declared with DCL"
        if file = File.Sv then declareSv s
        else
            let struct(first,last) = scanRange s (lastIndex file)
            let mask = s.Mask()
            let varying = (file = File.Out || (file = File.In && not vertex))
            check (not varying || first = last) "register range with a semantic"
            // Only the interface between the stages can be partial, which excludes POSITION below.
            let interstage = (file = (if vertex then File.Out else File.In))
            check (mask.Length = 4 || interstage) "partial register declaration"
            for i in first..last do
                let lanes = Array.create 4 Lane.Undeclared
                let decl = Array.create 4 false
                for lane in mask do
                    lanes[lane] <- Lane.Unwritten
                    decl[lane] <- true
                let key = struct(file, 0, i)
                check (dictTryAdd registers key lanes) "duplicate register declaration"
                if cfWritten.Contains key then
                    let slot = valueRoot (fun v -> Instr.AllocLocal(v, float4))
                    rootBlock.Add(Instr.StoreLocal(slot, zeroVec4.Value))
                    locals.Add(key, slot)
                    declaredLanes.Add(key, decl)
                    writtenLanes.Add(key, Array.create 4 false)
            /// Load the declared lanes, which are packed in increasing order.
            let load register location name =
                let mutable dupInput = false
                for d in inputs do if d.Index = location then dupInput <- true
                check (not dupInput) "duplicate input semantic"
                let width = mask.Length
                inputs.Add { Index=location; Ty=floats width; Name=name }
                let v = valueRoot (fun v -> Instr.LoadInput(v, floats width, location))
                let lanes = registers[struct(file, 0, register)]
                mask |> Array.iteri (fun channel lane -> lanes[lane] <- Lane.Component(v, F32, width, channel))
            match file with
            | File.In when vertex -> for i in first..last do load i i ("ATTRIBUTE" + string i)
            | File.In ->
                let location = semantic s file
                if location = fragCoordLocation then
                    check (not usesFragCoord) "duplicate input semantic"
                    usesFragCoord <- true
                    if s.More() then
                        charge 1u
                        let interp = s.Word()
                        check (interp = "LINEAR" || interp = "NOPERSPECTIVE" || interp = "PERSPECTIVE") ("unsupported interpolation " + interp)
                    let raw = valueRoot (fun id -> Instr.LoadBuiltin(id, float4, Builtin.FragCoord))
                    let coords =
                        if fragCoordInteger then
                            let rawLanes = components raw 4
                            let half = constF32 0.5f
                            let subHalf idx =
                                let c = valueRoot (fun v -> Instr.Extract(v, Scalar F32, raw, idx))
                                Lane.Component(valueRoot (fun v -> Instr.Bin(v, Scalar F32, BinOp.Sub, c, half)), F32, 1, 0)
                            [| subHalf 0; subHalf 1; rawLanes[2]; rawLanes[3] |]
                        else components raw 4
                    let lanes = registers[struct(file, 0, first)]
                    for lane in mask do lanes[lane] <- coords[lane]
                elif location = faceLocation then
                    if s.More() then
                        charge 1u
                        let interp = s.Word()
                        check (interp = "CONSTANT" || interp = "LINEAR") ("unsupported interpolation " + interp)
                    let v = valueRoot (fun id -> Instr.LoadBuiltin(id, Scalar Bool, Builtin.FrontFacing))
                    let lanes = registers[struct(file, 0, first)]
                    for lane in mask do lanes[lane] <- Lane.Component(v, Bool, 1, 0)
                else
                    charge 1u // interpolation
                    s.Comma()
                    let interp = s.Word()
                    check (interp = "PERSPECTIVE" || interp = "LINEAR" || interp = "CONSTANT" || interp = "NOPERSPECTIVE") ("unsupported interpolation " + interp)
                    if s.More() then
                        // Optional CENTROID / SAMPLE qualifier
                        s.Word() |> ignore
                    load first location (varyingName location mask)
            | File.Out ->
                let location = semantic s file
                check (mask.Length = 4 || location <> positionLocation) "partial position declaration"
                check (not (outputs.ContainsKey location)) "duplicate output semantic"
                outputs.Add(location, first)
            | _ ->
                while s.More() do
                    let q = s.Word()
                    if q = "LOCAL" then ()
                    elif q = "ARRAY" then
                        s.Expect('(')
                        s.Nat(255) |> ignore
                        s.Expect(')')
                    else reject ("unsupported temporary qualifier " + q)

    let declare (s:Scanner) =
        charge 2u // declaration and range
        s.Space()
        match s.Word() with
        | "SAMP" -> declareSlots s samplers |> ignore
        | "SVIEW" ->
            charge 1u // target and return types
            let struct(first, last) = declareSlots s views
            let target = s.TexTarget()
            s.Comma()
            let retTy = s.Word()
            check (retTy = "FLOAT" || retTy = "SINT" || retTy = "UINT") "unsupported texture return type"
            for slot in first .. last do viewTargets.[slot] <- target
        | "CONST" -> declareConstants s
        | word -> declareRegister s (fileOf word)
        s.Done()

    let mutable immediates = 0
    let immediate (s:Scanner) index =
        charge 5u
        s.Expect('[')
        check (s.Nat(lastIndex File.Imm) = index) "immediate out of sequence"
        s.Expect(']')
        s.Space()
        let immKind = s.Word()
        check (immKind = "FLT32" || immKind = "UINT32" || immKind = "INT32") "unsupported immediate type"
        s.Skip()
        s.Expect('{')
        let lanes = Array.create 4 Lane.Unwritten
        for i in 0..3 do
            if i > 0 then s.Comma() else s.Skip()
            lanes[i] <-
                match immKind with
                | "FLT32" -> Lane.ConstF32 (s.Float())
                | "INT32" -> Lane.ConstI32 (s.Int32Val())
                | _ -> Lane.ConstU32 (s.UInt32Val())
        s.Skip()
        s.Expect('}')
        s.Done()
        registers.Add(struct(File.Imm, 0, index), lanes)

    // --- instructions ---
    let registerRef (s:Scanner) =
        charge 1u
        let file = fileOf (s.Word())
        let slot = if file = File.Const then constantDimension s else 0
        s.Expect('[')
        let index = s.Nat(lastIndex file)
        s.Expect(']')
        struct(file, slot, index)

    let register (s:Scanner) =
        charge 1u
        let file = fileOf (s.Word())
        let slot = if file = File.Const then constantDimension s else 0
        s.Expect('[')
        if file = File.Const && not s.AtDigit then
            // Indirect constant buffer indexing: CONST[slot][ADDR[a].c + k]
            check (s.Word() = "ADDR") "expected ADDR in indirect index"
            s.Expect('[')
            let addrIdx = s.Nat(lastIndex File.Addr)
            s.Expect(']')
            let addrSwz = s.Swizzle()
            let baseOff =
                if s.Try('+') then s.Nat(lastIndex File.Const)
                elif s.Try('-') then -(s.Nat(lastIndex File.Const))
                else 0
            s.Expect(']')
            check (maxDeclaredConst[slot] >= 0) "undeclared constant buffer for indirect load"
            let addrKey = struct(File.Addr, 0, addrIdx)
            if locals.ContainsKey addrKey then ensureLoaded addrKey
            let addrLanes =
                match registers.TryGetValue addrKey with
                | true, l -> l
                | _ -> reject "undeclared address register"
            let addrVal = scalarAs I32 addrLanes[addrSwz[0]]
            let idxVal =
                if baseOff = 0 then addrVal
                else
                    let b = constI32 baseOff
                    value (fun v -> Instr.Bin(v, Scalar I32, BinOp.Add, addrVal, b))
            let sh4 = constI32 4
            let offBytes = value (fun v -> Instr.Bin(v, Scalar I32, BinOp.Shl, idxVal, sh4))
            let binding = constantSlotBinding vertex slot
            let lanes = components (value (fun v -> Instr.LoadUniformOffset(v, float4, 0, binding, offBytes))) 4
            constantBytes[slot] <- max constantBytes[slot] ((maxDeclaredConst[slot] + 1) * 16)
            struct(file, lanes)
        else
            let index = s.Nat(lastIndex file)
            s.Expect(']')
            let key = struct(file, slot, index)
            if locals.ContainsKey key then ensureLoaded key
            match registers.TryGetValue key with
            | true, lanes -> struct(file, lanes)
            | _ when file = File.Const && declaredConstants[slot].[index] ->
                let binding = constantSlotBinding vertex slot
                let offset = constI32 (index * 16)
                let lanes = components (valueRoot (fun v -> Instr.LoadUniformOffset(v, float4, 0, binding, offset))) 4
                registers.Add(key, lanes)
                constantBytes[slot] <- max constantBytes[slot] ((index + 1) * 16)
                struct(file, lanes)
            | _ -> reject "undeclared register"

    let parseSourceOperandNoComma (s:Scanner) =
        let negated = s.Try('-')
        let isAbs = s.Try('|')
        let struct(_, lanes) = register s
        let swizzle = s.Swizzle()
        if isAbs then s.Expect('|')
        struct(negated, isAbs, lanes, swizzle)

    let parseSourceOperand (s:Scanner) =
        s.Comma()
        parseSourceOperandNoComma s

    let evalSourceOperand (struct(negated, isAbs, lanes:Lane[], swizzle:int[])) (mask:int[]) : Lane[] =
        let x = mask |> Array.map (fun i -> lanes[swizzle[i]])
        check (x |> Array.forall (fun lane -> lane <> Lane.Undeclared && lane <> Lane.Unwritten)) "read of an undeclared or unwritten component"
        let x = if isAbs then absLanes x else x
        if negated then negate x else x

    let source (s:Scanner) (mask:int[]) : Lane[] =
        evalSourceOperand (parseSourceOperand s) mask

    let sourceNoComma (s:Scanner) (mask:int[]) : Lane[] =
        evalSourceOperand (parseSourceOperandNoComma s) mask

    let scanSamplerAndTarget (s:Scanner) : struct(int * TexTarget) =
        s.Comma()
        check (s.Word() = "SAMP") "expected a sampler"
        s.Expect('[')
        let slot = s.Nat(lastSlot)
        s.Expect(']')
        let target = s.TexTarget()
        check (samplers.Value &&& (1u <<< slot) <> 0u) "undeclared sampler"
        match viewTargets.TryGetValue slot with
        | true, declTarget -> check (declTarget = target) "texture target mismatch with SVIEW"
        | _ -> ()
        sampled.Value <- sampled.Value ||| (1u <<< slot)
        struct(slot, target)

    let sampleTex (s:Scanner) : Lane[] =
        charge 2u
        let coordOp = parseSourceOperand s
        let struct(slot, target) = scanSamplerAndTarget s
        match target with
        | TexTarget.D2 ->
            let coord = gather (evalSourceOperand coordOp [|0;1|])
            components (value (fun v -> Instr.SampleTexture(v, float4, textureBase + slot, coord))) 4
        | TexTarget.D2Array ->
            let coord = gather (evalSourceOperand coordOp [|0;1;2|])
            components (value (fun v -> Instr.SampleTexture(v, float4, textureBase + slot, coord))) 4
        | TexTarget.Cube ->
            let dir = gather (evalSourceOperand coordOp [|0;1;2|])
            if not vertex then
                components (value (fun v -> Instr.SampleCubeWithSampler(v, float4, textureBase + slot, 47 + textureBase + slot, dir))) 4
            else
                components (value (fun v -> Instr.SampleTexture(v, float4, textureBase + slot, dir))) 4

    let sampleTxl (s:Scanner) : Lane[] =
        charge 2u
        let coordOp = parseSourceOperand s
        let struct(slot, target) = scanSamplerAndTarget s
        if target = TexTarget.Cube && not vertex then
            let dir = gather (evalSourceOperand coordOp [|0;1;2|])
            components (value (fun v -> Instr.SampleCubeWithSampler(v, float4, textureBase + slot, 47 + textureBase + slot, dir))) 4
        else
            let coord, lod =
                match target with
                | TexTarget.D2 ->
                    let c = evalSourceOperand coordOp [|0;1;3|]
                    gather [| c[0]; c[1] |], scalar c[2]
                | TexTarget.D2Array | TexTarget.Cube ->
                    let c = evalSourceOperand coordOp allLanes
                    gather [| c[0]; c[1]; c[2] |], scalar c[3]
            components (value (fun v -> Instr.SampleTextureLod(v, float4, textureBase + slot, coord, lod))) 4

    let sampleTxf (s:Scanner) : Lane[] =
        charge 2u
        let coordOp = parseSourceOperand s
        let struct(slot, target) = scanSamplerAndTarget s
        let coord, lod =
            match target with
            | TexTarget.D2 ->
                let c = evalSourceOperand coordOp [|0;1;3|]
                gatherAs I32 [| c[0]; c[1] |], scalarAs I32 c[2]
            | TexTarget.D2Array | TexTarget.Cube ->
                let c = evalSourceOperand coordOp allLanes
                gatherAs I32 [| c[0]; c[1]; c[2] |], scalarAs I32 c[3]
        components (value (fun v -> Instr.TexelFetch(v, float4, textureBase + slot, coord, lod))) 4

    let sampleTxd (s:Scanner) : Lane[] =
        charge 4u
        let coordOp = parseSourceOperand s
        let ddxOp = parseSourceOperand s
        let ddyOp = parseSourceOperand s
        let struct(slot, target) = scanSamplerAndTarget s
        if target = TexTarget.Cube && not vertex then
            let dir = gather (evalSourceOperand coordOp [|0;1;2|])
            components (value (fun v -> Instr.SampleCubeWithSampler(v, float4, textureBase + slot, 47 + textureBase + slot, dir))) 4
        else
            let coord =
                match target with
                | TexTarget.D2 -> gather (evalSourceOperand coordOp [|0;1|])
                | TexTarget.D2Array | TexTarget.Cube -> gather (evalSourceOperand coordOp [|0;1;2|])
            let dxV = gather (evalSourceOperand ddxOp [|0;1|])
            let dyV = gather (evalSourceOperand ddyOp [|0;1|])
            let len2X = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Dot, dxV, dxV))
            let len2Y = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Dot, dyV, dyV))
            let maxLen2 = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Max, len2X, len2Y))
            let eps = constF32 1e-12f
            let clamped = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Max, maxLen2, eps))
            let logV = value (fun v -> Instr.Un(v, Scalar F32, UnOp.Log2, clamped))
            let half = constF32 0.5f
            let lod = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Mul, logV, half))
            components (value (fun v -> Instr.SampleTextureLod(v, float4, textureBase + slot, coord, lod))) 4

    let sampleTxq (s:Scanner) : Lane[] =
        charge 2u
        let lod = source s [|0|]
        let struct(slot, target) = scanSamplerAndTarget s
        let lodV = scalarAs I32 lod[0]
        let width = match target with TexTarget.D2 | TexTarget.Cube -> 2 | TexTarget.D2Array -> 3
        let res = value (fun v -> Instr.TextureSize(v, typedVec I32 width, textureBase + slot, lodV))
        let zero = Lane.ConstI32 0
        Array.init 4 (fun i -> if i < width then Lane.Component(res, I32, width, i) else zero)

    let dotOp n (s:Scanner) (mask:int[]) =
        let lanes = Array.init n id
        let a = gather (source s lanes)
        let b = gather (source s lanes)
        let d = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Dot, a, b))
        Array.create mask.Length (Lane.Component(d, F32, 1, 0))

    let instruction (s:Scanner) (opcode:string) =
        if opcode = "KILL" then
            check (not vertex) "KILL is only valid in fragment shaders"
            s.Done()
            emit Instr.Discard
        elif opcode = "KILL_IF" then
            check (not vertex) "KILL_IF is only valid in fragment shaders"
            s.Space()
            let x = sourceNoComma s allLanes
            s.Done()
            let zero = constF32 0f
            let lt i = value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Lt,scalar x[i],zero))
            let c01 = value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Or,lt 0,lt 1))
            let c23 = value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Or,lt 2,lt 3))
            let anyNeg = value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Or,c01,c23))
            emit (Instr.If(anyNeg,{ Instrs=[Instr.Discard] },{ Instrs=[] }))
        elif opcode = "IF" || opcode = "UIF" then
            check (cfStack.Count < 16) "control flow nesting too deep"
            s.Space()
            let x = sourceNoComma s [|0|]
            s.Skip()
            if s.Try(':') then s.Nat(maxInstructions) |> ignore
            s.Done()
            let cond =
                if opcode = "UIF" then
                    let bits = scalarAs U32 x[0]
                    let zero = constU32 0u
                    value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Ne,bits,zero))
                else
                    let zero = constF32 0f
                    value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Ne,scalar x[0],zero))
            flushAllDirty ()
            pushScope ()
            invalidateCfWritten ()
            let thenInstrs = ResizeArray<Instr>()
            cfStack.Push(CfFrame.IfThen(curBlock,cond,thenInstrs))
            curBlock <- thenInstrs
        elif opcode = "ELSE" then
            s.Skip()
            if s.Try(':') then s.Nat(maxInstructions) |> ignore
            s.Done()
            check (cfStack.Count > 0) "ELSE without IF"
            match cfStack.Pop() with
            | CfFrame.IfThen(parent,cond,thenInstrs) ->
                flushAllDirty ()
                popScope ()
                pushScope ()
                invalidateCfWritten ()
                let elseInstrs = ResizeArray<Instr>()
                cfStack.Push(CfFrame.IfElse(parent,cond,thenInstrs,elseInstrs))
                curBlock <- elseInstrs
            | _ -> reject "misplaced ELSE"
        elif opcode = "ENDIF" then
            s.Done()
            check (cfStack.Count > 0) "ENDIF without IF"
            match cfStack.Pop() with
            | CfFrame.IfThen(parent,cond,thenInstrs) ->
                flushAllDirty ()
                popScope ()
                curBlock <- parent
                emit (Instr.If(cond,{ Instrs=List.ofSeq thenInstrs },{ Instrs=[] }))
                invalidateCfWritten ()
            | CfFrame.IfElse(parent,cond,thenInstrs,elseInstrs) ->
                flushAllDirty ()
                popScope ()
                curBlock <- parent
                emit (Instr.If(cond,{ Instrs=List.ofSeq thenInstrs },{ Instrs=List.ofSeq elseInstrs }))
                invalidateCfWritten ()
            | _ -> reject "misplaced ENDIF"
        elif opcode = "BGNLOOP" then
            check (cfStack.Count < 16) "control flow nesting too deep"
            s.Skip()
            if s.Try(':') then s.Nat(maxInstructions) |> ignore
            s.Done()
            flushAllDirty ()
            pushScope ()
            invalidateCfWritten ()
            let bodyInstrs = ResizeArray<Instr>()
            cfStack.Push(CfFrame.LoopBody(curBlock,bodyInstrs))
            curBlock <- bodyInstrs
        elif opcode = "ENDLOOP" then
            s.Skip()
            if s.Try(':') then s.Nat(maxInstructions) |> ignore
            s.Done()
            check (cfStack.Count > 0) "ENDLOOP without BGNLOOP"
            match cfStack.Pop() with
            | CfFrame.LoopBody(parent,bodyInstrs) ->
                flushAllDirty ()
                popScope ()
                curBlock <- parent
                emit (Instr.Loop({ Instrs=List.ofSeq bodyInstrs }))
                invalidateCfWritten ()
            | _ -> reject "misplaced ENDLOOP"
        elif opcode = "BRK" then
            s.Done()
            let mutable inLoop = false
            for fr in cfStack do match fr with CfFrame.LoopBody _ -> inLoop <- true | _ -> ()
            check inLoop "BRK outside loop"
            flushAllDirty ()
            emit Instr.Break
        elif opcode = "CONT" then
            s.Done()
            let mutable inLoop = false
            for fr in cfStack do match fr with CfFrame.LoopBody _ -> inLoop <- true | _ -> ()
            check inLoop "CONT outside loop"
            flushAllDirty ()
            emit Instr.Continue
        elif opcode = "NOP" then
            s.Done()
        else
            s.Space()
            let struct(file, slot, index) = registerRef s
            check (file = File.Out || file = File.Temp || file = File.Addr) "register file is not writable"
            let key = struct(file, slot, index)
            let target =
                match registers.TryGetValue key with
                | true, lanes -> lanes
                | _ -> reject "undeclared register"
            let mask = s.Mask()
            check (mask |> Array.forall (fun lane -> target[lane] <> Lane.Undeclared)) "write to an undeclared component"
            let sat = opcode.Length > 4 && compareOrdinalSlice opcode (opcode.Length - 4) "_SAT" 0 4 = 0
            let baseOp = if sat then opcode.Substring(0, opcode.Length - 4) else opcode
            let scalarOp op =
                let x = source s [|0|]
                let r = unTyped F32 F32 op x
                Array.create mask.Length r[0]
            let result =
                match baseOp with
                | "MOV" -> source s mask
                // --- Float ALU ---
                | "ADD" -> bin BinOp.Add (source s mask) (source s mask)
                | "SUB" -> bin BinOp.Sub (source s mask) (source s mask)
                | "MUL" -> bin BinOp.Mul (source s mask) (source s mask)
                | "DIV" -> bin BinOp.Div (source s mask) (source s mask)
                | "MIN" -> bin BinOp.Min (source s mask) (source s mask)
                | "MAX" -> bin BinOp.Max (source s mask) (source s mask)
                | "MAD" | "FMA" ->
                    let x = source s mask
                    let y = source s mask
                    let z = source s mask
                    bin BinOp.Add (bin BinOp.Mul x y) z
                | "LRP" ->
                    let t = source s mask
                    let a = source s mask
                    let b = source s mask
                    bin BinOp.Add b (bin BinOp.Mul t (bin BinOp.Sub a b))
                | "ABS" -> absLanes (source s mask)
                | "SSG" -> unTyped F32 F32 UnOp.Sign (source s mask)
                | "RCP" -> scalarOp UnOp.Rcp
                | "RSQ" -> scalarOp UnOp.Rsqrt
                | "SQRT" -> scalarOp UnOp.Sqrt
                | "EX2" -> scalarOp UnOp.Exp2
                | "LG2" -> scalarOp UnOp.Log2
                | "SIN" -> scalarOp UnOp.Sin
                | "COS" -> scalarOp UnOp.Cos
                | "FLR" -> unTyped F32 F32 UnOp.Floor (source s mask)
                | "CEIL" -> unTyped F32 F32 UnOp.Ceil (source s mask)
                | "FRC" -> unTyped F32 F32 UnOp.Fract (source s mask)
                | "TRUNC" -> unTyped F32 F32 UnOp.Trunc (source s mask)
                | "ROUND" -> unTyped F32 F32 UnOp.Round (source s mask)
                | "POW" ->
                    let a = scalar ((source s [|0|])[0])
                    let b = scalar ((source s [|0|])[0])
                    let p = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Pow, a, b))
                    Array.create mask.Length (Lane.Component(p, F32, 1, 0))
                | "DP2" -> dotOp 2 s mask
                | "DP2A" ->
                    let d = dotOp 2 s [|0|]
                    let c = source s [|0|]
                    let sum = bin BinOp.Add d c
                    Array.create mask.Length sum[0]
                | "DP3" -> dotOp 3 s mask
                | "DP4" -> dotOp 4 s mask
                | "XPD" ->
                    let a = gather (source s [|0;1;2|])
                    let b = gather (source s [|0;1;2|])
                    let c = components (value (fun v -> Instr.Bin(v,Vec(F32,3),BinOp.Cross,a,b))) 3
                    mask |> Array.map (fun lane -> if lane < 3 then c[lane] else Lane.ConstF32 1f)
                | "CMP" ->
                    let cond = source s mask
                    let a = source s mask
                    let b = source s mask
                    Array.init mask.Length (fun i ->
                        let x = scalar cond[i]
                        let zero = constF32 0f
                        let lt = value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Lt,x,zero))
                        Lane.Component(value (fun v -> Instr.Select(v,Scalar F32,lt,scalar a[i],scalar b[i])),F32,1,0))
                | "SLT" -> compareFloat01 BinOp.Lt (source s mask) (source s mask)
                | "SLE" -> compareFloat01 BinOp.Le (source s mask) (source s mask)
                | "SGE" -> compareFloat01 BinOp.Ge (source s mask) (source s mask)
                | "SGT" -> compareFloat01 BinOp.Gt (source s mask) (source s mask)
                | "SEQ" -> compareFloat01 BinOp.Eq (source s mask) (source s mask)
                | "SNE" -> compareFloat01 BinOp.Ne (source s mask) (source s mask)
                | "FSLT" -> binTyped F32 Bool BinOp.Lt (source s mask) (source s mask)
                | "FSGE" -> binTyped F32 Bool BinOp.Ge (source s mask) (source s mask)
                | "FSEQ" -> binTyped F32 Bool BinOp.Eq (source s mask) (source s mask)
                | "FSNE" -> binTyped F32 Bool BinOp.Ne (source s mask) (source s mask)
                | "DDX" | "DDX_FINE" ->
                    check (not vertex) "DDX is only valid in fragment shaders"
                    let x = gather (source s mask)
                    components (value (fun v -> Instr.Dfdx(v, floats mask.Length, x))) mask.Length
                | "DDY" | "DDY_FINE" ->
                    check (not vertex) "DDY is only valid in fragment shaders"
                    let x = gather (source s mask)
                    components (value (fun v -> Instr.Dfdy(v, floats mask.Length, x))) mask.Length
                // --- Integer ALU (GLES 3.0) ---
                | "IADD" -> binTyped I32 I32 BinOp.Add (source s mask) (source s mask)
                | "UADD" -> binTyped U32 U32 BinOp.Add (source s mask) (source s mask)
                | "IMUL" -> binTyped I32 I32 BinOp.Mul (source s mask) (source s mask)
                | "UMUL" -> binTyped U32 U32 BinOp.Mul (source s mask) (source s mask)
                | "IMAD" ->
                    let x = source s mask
                    let y = source s mask
                    let z = source s mask
                    binTyped I32 I32 BinOp.Add (binTyped I32 I32 BinOp.Mul x y) z
                | "UMAD" ->
                    let x = source s mask
                    let y = source s mask
                    let z = source s mask
                    binTyped U32 U32 BinOp.Add (binTyped U32 U32 BinOp.Mul x y) z
                | "IDIV" -> binTyped I32 I32 BinOp.Div (source s mask) (source s mask)
                | "UDIV" -> binTyped U32 U32 BinOp.Div (source s mask) (source s mask)
                | "MOD"  -> binTyped I32 I32 BinOp.Rem (source s mask) (source s mask)
                | "UMOD" -> binTyped U32 U32 BinOp.Rem (source s mask) (source s mask)
                | "INEG" -> unTyped I32 I32 UnOp.Neg (source s mask)
                | "IABS" -> unTyped I32 I32 UnOp.Abs (source s mask)
                | "ISSG" ->
                    let x = source s mask
                    let zero = constI32 0
                    let one = constI32 1
                    let negOne = constI32 -1
                    Array.init mask.Length (fun i ->
                        let v = scalarAs I32 x[i]
                        let gt = value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Gt, v, zero))
                        let lt = value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Lt, v, zero))
                        let negOrZero = value (fun id -> Instr.Select(id, Scalar I32, lt, negOne, zero))
                        Lane.Component(value (fun id -> Instr.Select(id, Scalar I32, gt, one, negOrZero)), I32, 1, 0))
                | "IMIN" -> binTyped I32 I32 BinOp.Min (source s mask) (source s mask)
                | "IMAX" -> binTyped I32 I32 BinOp.Max (source s mask) (source s mask)
                | "UMIN" -> binTyped U32 U32 BinOp.Min (source s mask) (source s mask)
                | "UMAX" -> binTyped U32 U32 BinOp.Max (source s mask) (source s mask)
                | "ISLT" -> binTyped I32 Bool BinOp.Lt (source s mask) (source s mask)
                | "USLT" -> binTyped U32 Bool BinOp.Lt (source s mask) (source s mask)
                | "ISGE" -> binTyped I32 Bool BinOp.Ge (source s mask) (source s mask)
                | "USGE" -> binTyped U32 Bool BinOp.Ge (source s mask) (source s mask)
                | "USEQ" -> binTyped U32 Bool BinOp.Eq (source s mask) (source s mask)
                | "USNE" -> binTyped U32 Bool BinOp.Ne (source s mask) (source s mask)
                | "AND"  -> binTyped U32 U32 BinOp.And (source s mask) (source s mask)
                | "OR"   -> binTyped U32 U32 BinOp.Or  (source s mask) (source s mask)
                | "XOR"  -> binTyped U32 U32 BinOp.Xor (source s mask) (source s mask)
                | "NOT"  -> unTyped U32 U32 UnOp.BitNot (source s mask)
                | "SHL"  -> binTyped U32 U32 BinOp.Shl  (source s mask) (source s mask)
                | "ISHR" -> binTyped I32 I32 BinOp.AShr (source s mask) (source s mask)
                | "USHR" -> binTyped U32 U32 BinOp.LShr (source s mask) (source s mask)
                | "I2F"  -> unTyped I32 F32 UnOp.IToF (source s mask)
                | "U2F"  -> unTyped U32 F32 UnOp.UToF (source s mask)
                | "F2I"  -> unTyped F32 I32 UnOp.FToI (source s mask)
                | "F2U"  -> unTyped F32 U32 UnOp.FToU (source s mask)
                | "ARL"  -> unTyped F32 I32 UnOp.FToI (unTyped F32 F32 UnOp.Floor (source s mask))
                | "ARR"  -> unTyped F32 I32 UnOp.FToI (unTyped F32 F32 UnOp.Round (source s mask))
                | "UARL" ->
                    let x = source s mask
                    Array.init mask.Length (fun i -> Lane.Component(scalarAs I32 x[i], I32, 1, 0))
                | "UCMP" ->
                    let c = source s mask
                    let a = source s mask
                    let b = source s mask
                    Array.init mask.Length (fun i ->
                        let cond = scalarAs Bool c[i]
                        let av = scalarAs U32 a[i]
                        let bv = scalarAs U32 b[i]
                        Lane.Component(value (fun v -> Instr.Select(v, Scalar U32, cond, av, bv)), U32, 1, 0))
                // --- Textures (2D, 2D_ARRAY, CUBE) ---
                | "TEX" | "TXB" ->
                    let texel = sampleTex s
                    mask |> Array.map (fun i -> texel[i])
                | "TXL" ->
                    let texel = sampleTxl s
                    mask |> Array.map (fun i -> texel[i])
                | "TXF" ->
                    let texel = sampleTxf s
                    mask |> Array.map (fun i -> texel[i])
                | "TXD" ->
                    let texel = sampleTxd s
                    mask |> Array.map (fun i -> texel[i])
                | "TXQ" ->
                    let sz = sampleTxq s
                    mask |> Array.map (fun i -> sz[i])
                | _ -> reject ("unsupported instruction " + opcode)
            let result = if sat then saturate result else result
            s.Done()
            if locals.ContainsKey key then
                if mask.Length < 4 then ensureLoaded key
                else needsReload.Remove key |> ignore
                mask |> Array.iteri (fun i lane ->
                    target[lane] <- result[i]
                    writtenLanes[key][lane] <- true)
                dirtyInBlock.Add key |> ignore
            else
                // Every source is read by now, so MOV TEMP[0].xy, TEMP[0].yxzw swaps.
                mask |> Array.iteri (fun i lane -> target[lane] <- result[i])

    // --- program: properties, declarations mixed with immediates, instructions, END ---
    let mutable section = 0
    let mutable instructions = 0
    let mutable labels = false
    let mutable ended = false
    let mutable lastLine = ""
    try
      for number in 1 .. lines.Length-1 do
        let line = lines[number]
        lastLine <- line
        if ended then check (line = "" && number = lines.Length-1) "unexpected text after END"
        else
            check (line.Length <= maxLine) "line too long"
            let s = Scanner(line)
            s.Skip()
            let labelled = s.AtDigit
            if labelled then
                check (s.Nat(maxInstructions) = instructions) "instruction label out of sequence"
                s.Expect(':')
                s.Skip()
            let keyword = s.Word()
            let next = match keyword with "PROPERTY" -> 0 | "DCL" | "IMM" -> 1 | _ -> 2
            check (next >= section && (next = 2 || not labelled)) "misplaced line"
            if next = 2 then
                charge 1u // instruction or END, without operands
                if section < 2 then
                    labels <- labelled
                    check (samplers.Value = views.Value) "samplers and sampler views do not match"
                check (labelled = labels) "inconsistent instruction labels"
            section <- next
            match keyword with
            | "PROPERTY" -> property s
            | "DCL" -> declare s
            | "IMM" ->
                immediate s immediates
                immediates <- immediates+1
            | "END" ->
                s.Done()
                check (cfStack.Count = 0) "unclosed control flow block"
                ended <- true
            | opcode ->
                check (instructions < maxInstructions) "too many instructions"
                instruction s opcode
                instructions <- instructions+1
    with InvalidShader reason ->
        raise (InvalidShader (reason + " @ `" + lastLine + "`"))
    check ended "missing END"

    // --- outputs ---
    check (outputs.ContainsKey(if vertex then positionLocation else 0)) "missing position or color output"
    let results = ResizeArray<OutputDecl>()
    let outKeys = Array.zeroCreate<int> outputs.Count
    let mutable oki = 0
    for k in outputs.Keys do outKeys.[oki] <- k; oki <- oki + 1
    arraySortInPlaceInt outKeys
    for location in outKeys do
        let index = outputs.[location]
        let key = struct(File.Out, 0, index)
        if locals.ContainsKey key then
            ensureLoaded key
        let rawLanes = registers[key]
        let lanes =
            Array.init rawLanes.Length (fun i ->
                let l = rawLanes.[i]
                if l = Lane.Unwritten then
                    if i = 3 && (location = positionLocation || (not vertex && location >= 0)) then Lane.ConstF32 1f
                    else Lane.ConstF32 0f
                else l)
        if location = positionLocation then
            // GL clips z to -w..w, the IR to 0..w.
            let x = scalar lanes[0]
            let y = scalar (if flipY then (negate [|lanes[1]|])[0] else lanes[1])
            let w = scalar lanes[3]
            let sum = bin BinOp.Add [|lanes[2]|] [|Lane.Component(w, F32, 1, 0)|]
            let z = gather (bin BinOp.Mul sum [|Lane.ConstF32 0.5f|])
            let position = value (fun v -> Instr.Compose(v,float4,[x;y;z;w]))
            emit (Instr.StoreBuiltin(Builtin.Position,position))
        elif location = psizeLocation then
            () // Point size output ignored when points are 1px
        else
            // Undeclared lanes are never written, so the rest are the declared mask.
            let mask = allLanes |> Array.filter (fun lane -> lanes[lane] <> Lane.Undeclared)
            let outName = if vertex then varyingName location mask else "COLOR" + string location
            results.Add { Index=location; Ty=floats mask.Length; Name=outName }
            emit (Instr.StoreOutput(location, gather (mask |> Array.map (fun lane -> lanes[lane]))))

    let textures : TextureDecl list =
        [ if sampled.Value <> 0u then
            for slot in 0..lastSlot do
                if sampled.Value &&& (1u <<< slot) <> 0u then
                    { Binding=textureBase+slot; Name="SAMP" + string slot } ]
    let uniforms : UniformDecl list =
        [ for slot in 0 .. maxConstantSlot do
            if constantBytes[slot] > 0 then
                { Set = 0
                  Binding = constantSlotBinding vertex slot
                  Ty = float4
                  Name = if slot = 0 then "CONST" else "CONST" + string slot } ]
    let kernel =
        { Name="main"; Stage=stage; Inputs=List.ofSeq inputs; Outputs=List.ofSeq results
          Uniforms=uniforms; Buffers=[]; Textures=textures; Body={ Instrs=List.ofSeq rootBlock }; NextId=builder.NextId; SharedBytes=0 }
    struct(kernel, constantBytes, (not vertex && usesFragCoord && fragCoordLowerLeft))

let private translateWithFullMetadata stage flipY capacity text : Result<struct(Kernel*int[]*bool),string> =
    try
        let struct(kernel, constantBytes, lowerLeft) = lower stage flipY capacity text
        Validate.kernel kernel |> resultMap (fun () -> struct(kernel, constantBytes, lowerLeft))
    with InvalidShader reason -> Error ("TGSI: " + reason)

let private translateWithUniformLayout stage flipY capacity text : Result<struct(Kernel*int[]),string> =
    translateWithFullMetadata stage flipY capacity text |> resultMap (fun (struct(k, cb, _)) -> struct(k, cb))

let private translateWithMetadata stage flipY capacity text : Result<struct(Kernel*int*bool),string> =
    translateWithFullMetadata stage flipY capacity text |> resultMap (fun (struct(k, cb, ll)) -> struct(k, cb[0], ll))

let private translate stage flipY capacity text : Result<Kernel,string> =
    translateWithUniformLayout stage flipY capacity text |> resultMap (fun (struct(kernel,_)) -> kernel)

let readVertex (flipY:bool) (text:string) : Result<Kernel,string> = translate Vertex flipY maxTokens text
let read (stage:Stage) (text:string) : Result<Kernel,string> = translate stage false maxTokens text
let readCounted (stage:Stage) (tokenCount:uint32) (text:string) : Result<Kernel,string> = translate stage false tokenCount text

let readCountedWithLayout (stage:Stage) (tokenCount:uint32) (text:string) : Result<struct (Kernel * int),string> =
    translateWithUniformLayout stage false tokenCount text
    |> resultMap (fun (struct(kernel, bytes)) -> struct(kernel, bytes[0]))

let readCountedWithMetadata (stage:Stage) (tokenCount:uint32) (text:string) : Result<struct (Kernel * int * bool),string> =
    translateWithMetadata stage false tokenCount text

let readCountedWithUniformLayout (stage:Stage) (tokenCount:uint32) (text:string) : Result<struct (Kernel * int[]),string> =
    translateWithUniformLayout stage false tokenCount text

let readCountedWithUniformLayoutAndMetadata (stage:Stage) (tokenCount:uint32) (text:string) : Result<struct (Kernel * int[] * bool),string> =
    translateWithFullMetadata stage false tokenCount text

[<RequireQualifiedAccess>]
type VertexInputDecode =
    | None
    | Float of width: int
    | U16x2 of normalized: bool
    | S16x2 of normalized: bool
    | U16x4 of normalized: bool
    | S16x4 of normalized: bool
    | U8x4Scaled
    | S8x4 of normalized: bool
    | Int of width: int
    | Uint of width: int
    | U16Int of width: int
    | S16Int of width: int
    | U8Int of width: int
    | S8Int of width: int
    | F16 of width: int
    | U10_10_10_2 of normalized: bool
    | S10_10_10_2 of normalized: bool
    | U10_10_10_2Int

/// Specialize the vec4 attributes of a vertex shader from this reader to the actual vertex
/// formats fetched, unpacking packed 16-bit and 8-bit integer attributes in IR when needed.
let specializeVertexInputsDecoded (kernel:Kernel) (decodes:VertexInputDecode[]) : Result<Kernel,string> =
    try
        check (kernel.Stage = Vertex) "expected a vertex shader"
        check (not (isNull decodes) && decodes.Length <= lastIndex File.In + 1) "missing or oversized vertex input widths"
        for input in kernel.Inputs do
            check (input.Ty = float4) "vertex inputs are already specialized"
            check (input.Index >= 0 && input.Index < decodes.Length) "missing vertex input width"
            match decodes[input.Index] with
            | VertexInputDecode.Float w
            | VertexInputDecode.Int w
            | VertexInputDecode.Uint w
            | VertexInputDecode.U16Int w
            | VertexInputDecode.S16Int w
            | VertexInputDecode.U8Int w
            | VertexInputDecode.S8Int w
            | VertexInputDecode.F16 w when w >= 1 && w <= 4 -> ()
            | VertexInputDecode.U16x2 _
            | VertexInputDecode.S16x2 _
            | VertexInputDecode.U16x4 _
            | VertexInputDecode.S16x4 _
            | VertexInputDecode.U8x4Scaled
            | VertexInputDecode.S8x4 _
            | VertexInputDecode.U10_10_10_2 _
            | VertexInputDecode.S10_10_10_2 _
            | VertexInputDecode.U10_10_10_2Int -> ()
            | _ -> reject "unsupported vertex input width"
        let rec checkNoNestedLoadInput (blk: Block) =
            for i in blk.Instrs do
                match i with
                | Instr.LoadInput _ -> reject "nested vertex input load"
                | Instr.If(_, t, e) -> checkNoNestedLoadInput t; checkNoNestedLoadInput e
                | Instr.Loop b -> checkNoNestedLoadInput b
                | _ -> ()
        for instr in kernel.Body.Instrs do
            match instr with
            | Instr.LoadInput(_,ty,location) ->
                check (ty = float4) "vertex inputs are already specialized"
                check (kernel.Inputs |> List.exists (fun input -> input.Index = location)) "undeclared vertex input"
            | Instr.If(_, t, e) -> checkNoNestedLoadInput t; checkNoNestedLoadInput e
            | Instr.Loop b -> checkNoNestedLoadInput b
            | _ -> ()
        let inputTy = function
            | VertexInputDecode.Float w -> floats w
            | VertexInputDecode.Int w -> typedVec I32 w
            | VertexInputDecode.Uint w -> typedVec U32 w
            | VertexInputDecode.U16x2 _ | VertexInputDecode.U8x4Scaled
            | VertexInputDecode.U8Int _ | VertexInputDecode.U10_10_10_2 _ | VertexInputDecode.U10_10_10_2Int -> Scalar U32
            | VertexInputDecode.S16x2 _ | VertexInputDecode.S8x4 _
            | VertexInputDecode.S8Int _ | VertexInputDecode.S10_10_10_2 _ -> Scalar I32
            | VertexInputDecode.U16Int w | VertexInputDecode.F16 w -> if w <= 2 then Scalar U32 else Vec(U32, 2)
            | VertexInputDecode.S16Int w -> if w <= 2 then Scalar I32 else Vec(I32, 2)
            | VertexInputDecode.U16x4 _ -> Vec(U32, 2)
            | VertexInputDecode.S16x4 _ -> Vec(I32, 2)
            | VertexInputDecode.None -> reject "unsupported vertex input width"
        if kernel.Inputs |> List.forall (fun input -> decodes[input.Index] = VertexInputDecode.Float 4) then Ok kernel
        else
            let body = ResizeArray<Instr>()
            let next = ref kernel.NextId
            let value (make:ValueId -> Instr) : ValueId =
                let id = next.Value
                next.Value <- id+1
                body.Add(make id)
                id
            let zero = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 0f)))
            let one = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 1f)))
            let negOne = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 -1f)))
            let unpackU16Pair (word: ValueId) (norm: bool) =
                let mask = value (fun v -> Instr.Const(v,Scalar U32,CU32 0xFFFFu))
                let sh16 = value (fun v -> Instr.Const(v,Scalar U32,CU32 16u))
                let loU = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,word,mask))
                let hiU = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,word,sh16))
                let loF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.UToF,loU))
                let hiF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.UToF,hiU))
                if norm then
                    let inv = value (fun v -> Instr.Const(v,Scalar F32,CF32 (1f / 65535f)))
                    struct(value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Mul,loF,inv)),
                           value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Mul,hiF,inv)))
                else struct(loF, hiF)
            let unpackS16Pair (word: ValueId) (norm: bool) =
                let sh16 = value (fun v -> Instr.Const(v,Scalar I32,CI32 16))
                let loShl = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.Shl,word,sh16))
                let loI = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,loShl,sh16))
                let hiI = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,word,sh16))
                let loF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.IToF,loI))
                let hiF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.IToF,hiI))
                if norm then
                    let inv = value (fun v -> Instr.Const(v,Scalar F32,CF32 (1f / 32767f)))
                    let loS = value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Mul,loF,inv))
                    let hiS = value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Mul,hiF,inv))
                    struct(value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Max,loS,negOne.Force())),
                           value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Max,hiS,negOne.Force())))
                else struct(loF, hiF)
            for instr in kernel.Body.Instrs do
                match instr with
                | Instr.LoadInput(id,_,location) ->
                    match decodes[location] with
                    | VertexInputDecode.Float 4 -> body.Add instr
                    | VertexInputDecode.Float width ->
                        let loaded = value (fun v -> Instr.LoadInput(v,floats width,location))
                        let lane i =
                            if i >= width then (if i = 3 then one.Force() else zero.Force())
                            elif width = 1 then loaded
                            else value (fun v -> Instr.Extract(v,Scalar F32,loaded,i))
                        body.Add(Instr.Compose(id,float4,List.init 4 lane))
                    | VertexInputDecode.Int width ->
                        let loaded = value (fun v -> Instr.LoadInput(v,typedVec I32 width,location))
                        let lane i =
                            if i >= width then (if i = 3 then one.Force() else zero.Force())
                            else
                                let c = if width = 1 then loaded else value (fun v -> Instr.Extract(v,Scalar I32,loaded,i))
                                value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,c))
                        body.Add(Instr.Compose(id,float4,List.init 4 lane))
                    | VertexInputDecode.Uint width ->
                        let loaded = value (fun v -> Instr.LoadInput(v,typedVec U32 width,location))
                        let lane i =
                            if i >= width then (if i = 3 then one.Force() else zero.Force())
                            else
                                let c = if width = 1 then loaded else value (fun v -> Instr.Extract(v,Scalar U32,loaded,i))
                                value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,c))
                        body.Add(Instr.Compose(id,float4,List.init 4 lane))
                    | VertexInputDecode.U16x2 norm ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar U32,location))
                        let struct(lo, hi) = unpackU16Pair raw norm
                        body.Add(Instr.Compose(id,float4,[lo; hi; zero.Force(); one.Force()]))
                    | VertexInputDecode.S16x2 norm ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar I32,location))
                        let struct(lo, hi) = unpackS16Pair raw norm
                        body.Add(Instr.Compose(id,float4,[lo; hi; zero.Force(); one.Force()]))
                    | VertexInputDecode.U16x4 norm ->
                        let raw = value (fun v -> Instr.LoadInput(v,Vec(U32,2),location))
                        let w0 = value (fun v -> Instr.Extract(v,Scalar U32,raw,0))
                        let w1 = value (fun v -> Instr.Extract(v,Scalar U32,raw,1))
                        let struct(c0, c1) = unpackU16Pair w0 norm
                        let struct(c2, c3) = unpackU16Pair w1 norm
                        body.Add(Instr.Compose(id,float4,[c0; c1; c2; c3]))
                    | VertexInputDecode.S16x4 norm ->
                        let raw = value (fun v -> Instr.LoadInput(v,Vec(I32,2),location))
                        let w0 = value (fun v -> Instr.Extract(v,Scalar I32,raw,0))
                        let w1 = value (fun v -> Instr.Extract(v,Scalar I32,raw,1))
                        let struct(c0, c1) = unpackS16Pair w0 norm
                        let struct(c2, c3) = unpackS16Pair w1 norm
                        body.Add(Instr.Compose(id,float4,[c0; c1; c2; c3]))
                    | VertexInputDecode.U8x4Scaled ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar U32,location))
                        let mask = value (fun v -> Instr.Const(v,Scalar U32,CU32 0xFFu))
                        let lane shift =
                            let shifted =
                                if shift = 0u then raw
                                else
                                    let sh = value (fun v -> Instr.Const(v,Scalar U32,CU32 shift))
                                    value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,raw,sh))
                            let b = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,shifted,mask))
                            value (fun v -> Instr.Un(v,Scalar F32,UnOp.UToF,b))
                        body.Add(Instr.Compose(id,float4,[lane 0u; lane 8u; lane 16u; lane 24u]))
                    | VertexInputDecode.S8x4 norm ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar I32,location))
                        let sh24 = value (fun v -> Instr.Const(v,Scalar I32,CI32 24))
                        let inv = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 (1f / 127f))))
                        let lane shLeft =
                            let s =
                                if shLeft = 0 then raw
                                else
                                    let sh = value (fun v -> Instr.Const(v,Scalar I32,CI32 shLeft))
                                    value (fun v -> Instr.Bin(v,Scalar I32,BinOp.Shl,raw,sh))
                            let vI = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,s,sh24))
                            let vF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.IToF,vI))
                            if norm then
                                let sc = value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Mul,vF,inv.Force()))
                                value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Max,sc,negOne.Force()))
                            else vF
                        body.Add(Instr.Compose(id,float4,[lane 24; lane 16; lane 8; lane 0]))
                    | VertexInputDecode.U16Int width ->
                        let mask = value (fun v -> Instr.Const(v,Scalar U32,CU32 0xFFFFu))
                        let sh16 = value (fun v -> Instr.Const(v,Scalar U32,CU32 16u))
                        let zeroU = value (fun v -> Instr.Const(v,Scalar U32,CU32 0u))
                        let oneU = value (fun v -> Instr.Const(v,Scalar U32,CU32 1u))
                        let zF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,zeroU))
                        let oF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,oneU))
                        let pair (word: ValueId) =
                            let lo = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,word,mask))
                            let hi = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,word,sh16))
                            struct(value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,lo)),
                                   value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,hi)))
                        if width <= 2 then
                            let raw = value (fun v -> Instr.LoadInput(v,Scalar U32,location))
                            let struct(c0, c1) = pair raw
                            body.Add(Instr.Compose(id,float4,[c0; (if width >= 2 then c1 else zF); zF; oF]))
                        else
                            let raw = value (fun v -> Instr.LoadInput(v,Vec(U32,2),location))
                            let w0 = value (fun v -> Instr.Extract(v,Scalar U32,raw,0))
                            let w1 = value (fun v -> Instr.Extract(v,Scalar U32,raw,1))
                            let struct(c0, c1) = pair w0
                            let struct(c2, c3) = pair w1
                            body.Add(Instr.Compose(id,float4,[c0; c1; c2; (if width >= 4 then c3 else oF)]))
                    | VertexInputDecode.S16Int width ->
                        let sh16 = value (fun v -> Instr.Const(v,Scalar I32,CI32 16))
                        let zeroI = value (fun v -> Instr.Const(v,Scalar I32,CI32 0))
                        let oneI = value (fun v -> Instr.Const(v,Scalar I32,CI32 1))
                        let zF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,zeroI))
                        let oF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,oneI))
                        let pair (word: ValueId) =
                            let loShl = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.Shl,word,sh16))
                            let lo = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,loShl,sh16))
                            let hi = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,word,sh16))
                            struct(value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,lo)),
                                   value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,hi)))
                        if width <= 2 then
                            let raw = value (fun v -> Instr.LoadInput(v,Scalar I32,location))
                            let struct(c0, c1) = pair raw
                            body.Add(Instr.Compose(id,float4,[c0; (if width >= 2 then c1 else zF); zF; oF]))
                        else
                            let raw = value (fun v -> Instr.LoadInput(v,Vec(I32,2),location))
                            let w0 = value (fun v -> Instr.Extract(v,Scalar I32,raw,0))
                            let w1 = value (fun v -> Instr.Extract(v,Scalar I32,raw,1))
                            let struct(c0, c1) = pair w0
                            let struct(c2, c3) = pair w1
                            body.Add(Instr.Compose(id,float4,[c0; c1; c2; (if width >= 4 then c3 else oF)]))
                    | VertexInputDecode.U8Int width ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar U32,location))
                        let mask = value (fun v -> Instr.Const(v,Scalar U32,CU32 0xFFu))
                        let zeroU = value (fun v -> Instr.Const(v,Scalar U32,CU32 0u))
                        let oneU = value (fun v -> Instr.Const(v,Scalar U32,CU32 1u))
                        let zF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,zeroU))
                        let oF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,oneU))
                        let lane i =
                            if i >= width then (if i = 3 then oF else zF)
                            else
                                let shift = uint32 (i * 8)
                                let shifted =
                                    if shift = 0u then raw
                                    else
                                        let sh = value (fun v -> Instr.Const(v,Scalar U32,CU32 shift))
                                        value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,raw,sh))
                                let b = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,shifted,mask))
                                value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,b))
                        body.Add(Instr.Compose(id,float4,List.init 4 lane))
                    | VertexInputDecode.S8Int width ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar I32,location))
                        let sh24 = value (fun v -> Instr.Const(v,Scalar I32,CI32 24))
                        let zeroI = value (fun v -> Instr.Const(v,Scalar I32,CI32 0))
                        let oneI = value (fun v -> Instr.Const(v,Scalar I32,CI32 1))
                        let zF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,zeroI))
                        let oF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,oneI))
                        let lane i =
                            if i >= width then (if i = 3 then oF else zF)
                            else
                                let shLeft = 24 - i * 8
                                let s =
                                    if shLeft = 0 then raw
                                    else
                                        let sh = value (fun v -> Instr.Const(v,Scalar I32,CI32 shLeft))
                                        value (fun v -> Instr.Bin(v,Scalar I32,BinOp.Shl,raw,sh))
                                let vI = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,s,sh24))
                                value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastIToF,vI))
                        body.Add(Instr.Compose(id,float4,List.init 4 lane))
                    | VertexInputDecode.U10_10_10_2 norm ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar U32,location))
                        let mask10 = value (fun v -> Instr.Const(v,Scalar U32,CU32 0x3FFu))
                        let mask2 = value (fun v -> Instr.Const(v,Scalar U32,CU32 0x3u))
                        let inv10 = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 (1f / 1023f))))
                        let inv2 = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 (1f / 3f))))
                        let lane shift mask isAlpha =
                            let shifted =
                                if shift = 0u then raw
                                else
                                    let sh = value (fun v -> Instr.Const(v,Scalar U32,CU32 shift))
                                    value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,raw,sh))
                            let u = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,shifted,mask))
                            let f = value (fun v -> Instr.Un(v,Scalar F32,UnOp.UToF,u))
                            if norm then
                                value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Mul,f,(if isAlpha then inv2.Force() else inv10.Force())))
                            else f
                        body.Add(Instr.Compose(id,float4,[lane 0u mask10 false; lane 10u mask10 false; lane 20u mask10 false; lane 30u mask2 true]))
                    | VertexInputDecode.S10_10_10_2 norm ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar I32,location))
                        let sh22 = value (fun v -> Instr.Const(v,Scalar I32,CI32 22))
                        let sh30 = value (fun v -> Instr.Const(v,Scalar I32,CI32 30))
                        let inv10 = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 (1f / 511f))))
                        let lane10 shLeft =
                            let s =
                                let sh = value (fun v -> Instr.Const(v,Scalar I32,CI32 shLeft))
                                value (fun v -> Instr.Bin(v,Scalar I32,BinOp.Shl,raw,sh))
                            let vi = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,s,sh22))
                            let vf = value (fun v -> Instr.Un(v,Scalar F32,UnOp.IToF,vi))
                            if norm then
                                let sc = value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Mul,vf,inv10.Force()))
                                value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Max,sc,negOne.Force()))
                            else vf
                        let aI = value (fun v -> Instr.Bin(v,Scalar I32,BinOp.AShr,raw,sh30))
                        let aF = value (fun v -> Instr.Un(v,Scalar F32,UnOp.IToF,aI))
                        let aOut = if norm then value (fun v -> Instr.Bin(v,Scalar F32,BinOp.Max,aF,negOne.Force())) else aF
                        body.Add(Instr.Compose(id,float4,[lane10 22; lane10 12; lane10 2; aOut]))
                    | VertexInputDecode.U10_10_10_2Int ->
                        let raw = value (fun v -> Instr.LoadInput(v,Scalar U32,location))
                        let mask10 = value (fun v -> Instr.Const(v,Scalar U32,CU32 0x3FFu))
                        let mask2 = value (fun v -> Instr.Const(v,Scalar U32,CU32 0x3u))
                        let lane shift mask =
                            let shifted =
                                if shift = 0u then raw
                                else
                                    let sh = value (fun v -> Instr.Const(v,Scalar U32,CU32 shift))
                                    value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,raw,sh))
                            let u = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,shifted,mask))
                            value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,u))
                        body.Add(Instr.Compose(id,float4,[lane 0u mask10; lane 10u mask10; lane 20u mask10; lane 30u mask2]))
                    | VertexInputDecode.F16 width ->
                        let unpackF16 (h: ValueId) =
                            let mSign = value (fun v -> Instr.Const(v,Scalar U32,CU32 0x8000u))
                            let mExp = value (fun v -> Instr.Const(v,Scalar U32,CU32 0x1Fu))
                            let mMant = value (fun v -> Instr.Const(v,Scalar U32,CU32 0x3FFu))
                            let c16 = value (fun v -> Instr.Const(v,Scalar U32,CU32 16u))
                            let c10 = value (fun v -> Instr.Const(v,Scalar U32,CU32 10u))
                            let c13 = value (fun v -> Instr.Const(v,Scalar U32,CU32 13u))
                            let c23 = value (fun v -> Instr.Const(v,Scalar U32,CU32 23u))
                            let c112 = value (fun v -> Instr.Const(v,Scalar U32,CU32 112u))
                            let c0 = value (fun v -> Instr.Const(v,Scalar U32,CU32 0u))
                            let sBit = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,h,mSign))
                            let s32 = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.Shl,sBit,c16))
                            let eShift = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,h,c10))
                            let exp = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,eShift,mExp))
                            let mant = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,h,mMant))
                            let expBias = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.Add,exp,c112))
                            let e32 = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.Shl,expBias,c23))
                            let m32 = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.Shl,mant,c13))
                            let em = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.Or,e32,m32))
                            let normBits = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.Or,s32,em))
                            let isZero = value (fun v -> Instr.Bin(v,Scalar Bool,BinOp.Eq,exp,c0))
                            let bits = value (fun v -> Instr.Select(v,Scalar U32,isZero,s32,normBits))
                            value (fun v -> Instr.Un(v,Scalar F32,UnOp.BitcastUToF,bits))
                        let mask16 = value (fun v -> Instr.Const(v,Scalar U32,CU32 0xFFFFu))
                        let sh16 = value (fun v -> Instr.Const(v,Scalar U32,CU32 16u))
                        let pair (word: ValueId) =
                            let lo = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.And,word,mask16))
                            let hi = value (fun v -> Instr.Bin(v,Scalar U32,BinOp.LShr,word,sh16))
                            struct(unpackF16 lo, unpackF16 hi)
                        if width <= 2 then
                            let raw = value (fun v -> Instr.LoadInput(v,Scalar U32,location))
                            let struct(c0, c1) = pair raw
                            body.Add(Instr.Compose(id,float4,[c0; (if width >= 2 then c1 else zero.Force()); zero.Force(); one.Force()]))
                        else
                            let raw = value (fun v -> Instr.LoadInput(v,Vec(U32,2),location))
                            let w0 = value (fun v -> Instr.Extract(v,Scalar U32,raw,0))
                            let w1 = value (fun v -> Instr.Extract(v,Scalar U32,raw,1))
                            let struct(c0, c1) = pair w0
                            let struct(c2, c3) = pair w1
                            body.Add(Instr.Compose(id,float4,[c0; c1; c2; (if width >= 4 then c3 else one.Force())]))
                    | VertexInputDecode.None -> reject "unsupported vertex input width"
                | _ -> body.Add instr
            let narrow (input:InputDecl) : InputDecl = { input with Ty=inputTy decodes[input.Index] }
            let specialized =
                { kernel with
                    Inputs=List.map narrow kernel.Inputs
                    Body={ Instrs=List.ofSeq body }
                    NextId=next.Value }
            Validate.kernel specialized |> resultMap (fun () -> specialized)
    with InvalidShader reason -> Error ("TGSI: " + reason)

let specializeVertexInputs (kernel:Kernel) (widths:int[]) : Result<Kernel,string> =
    if isNull widths then Error "TGSI: missing or oversized vertex input widths"
    else
        let decodes = widths |> Array.map (fun w -> if w >= 1 && w <= 4 then VertexInputDecode.Float w else VertexInputDecode.None)
        specializeVertexInputsDecoded kernel decodes

/// Check that the vertex shader writes every varying the fragment shader reads, and that
/// the stages sample disjoint texture bindings.
let link (vs:Kernel) (fs:Kernel) : Result<unit,string> =
    let written (i:InputDecl) =
        vs.Outputs |> List.exists (fun o -> o.Index = i.Index && o.Ty = i.Ty && o.Name = i.Name)
    let aliased (t:TextureDecl) = vs.Textures |> List.exists (fun v -> v.Binding = t.Binding)
    match vs.Stage,fs.Stage with
    | Vertex,Fragment when not (List.forall written fs.Inputs) -> Error "TGSI: fragment input has no matching vertex output"
    | Vertex,Fragment when List.exists aliased fs.Textures -> Error "TGSI: vertex and fragment texture bindings overlap"
    | Vertex,Fragment -> Ok ()
    | _ -> Error "TGSI: expected a vertex and a fragment shader"
