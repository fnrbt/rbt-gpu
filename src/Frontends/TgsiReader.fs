module Gpu.TgsiReader

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat

// Gallium TGSI text reader -> Gpu.Ir.Kernel (GLES 2.0 & GLES 3.0 / VirGL v2).
//
// Supports:
//  - Explicit vertex/fragment locations (`IN[0..15]`, `GENERIC[0..15]`, `COLOR[0..3]` MRT),
//    interpolation modes (`PERSPECTIVE`, `LINEAR`, `CONSTANT`),
//  - Multi-UBO constant buffers (`CONST[0..14][idx]`),
//  - System values (`SV[INSTANCEID]`, `SV[VERTEXID]`, fragment `POSITION` / `FACE`),
//  - Float & Integer ALU (`MOV`, `ADD`, `SUB`, `MUL`, `MAD`, `DIV`, `RCP`, `RSQ`, `SQRT`,
//    `DP2`, `DP3`, `DP4`, `MIN`, `MAX`, `FLR`, `CEIL`, `FRC`, `TRUNC`, `ROUND`, `SIN`, `COS`,
//    `EX2`, `LG2`, `POW`, `FSLT`, `FSGE`, `FSEQ`, `FSNE`, `SLT`, `SGE`, `SEQ`, `SNE`, `LRP`,
//    `DDX`, `DDY`, `KILL`, `IADD`, `UADD`, `IMUL`, `UMUL`, `IDIV`, `UDIV`, `MOD`, `UMOD`,
//    `INEG`, `IABS`, `IMIN`, `IMAX`, `UMIN`, `UMAX`, `ISLT`, `USLT`, `ISGE`, `USGE`, `USEQ`,
//    `USNE`, `AND`, `OR`, `XOR`, `NOT`, `SHL`, `ISHR`, `USHR`, `I2F`, `U2F`, `F2I`, `F2U`,
//    `UCMP`, `IMAD`, `UMAD`),
//  - 2D & 2D_ARRAY textures (`TEX`, `TXL`, `TXF`, `TXD`, `TXQ`).

exception private InvalidShader of string
let private reject message = raise (InvalidShader message)
let private check condition message = if not condition then reject message

let private maxText = 65536
let private maxLine = 1024
let private maxInstructions = 1024
/// Far above what the other limits allow a supported shader to need.
let private maxTokens = 65536u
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
let private depthLocation = -4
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
    /// Returns `(hasDim, slot)`.
    member this.TryDimension(limit:int) : struct(bool*int) =
        let saved = pos
        if this.Try('[') then
            if isAsciiDigit(peek()) then
                let slot = this.Nat(limit)
                if this.Try(']') && peek() = '[' then
                    struct(true, slot)
                else
                    pos <- saved
                    struct(false, 0)
            else
                pos <- saved
                struct(false, 0)
        else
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
            check (n <= uint64 limit) "number out of range"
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
            check (mask.Length > 0 && mask |> arrayPairwise |> Array.forall (fun (a,b) -> a < b)) "invalid write mask"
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
            let bits = parseHexUInt32 (line.Substring(start+2,8))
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
            let ok, parsed = tryParseSingleInvariant number
            check ok "invalid number"
            x <- parsed
        check (singleIsFinite x) "immediate is not finite"
        x
    /// Scan a texture target: `2D`, `2D_ARRAY`, or `CUBE`.
    member this.TexTarget() : TexTarget =
        this.Comma()
        if this.Try('2') then
            check (this.Try('D')) "unsupported texture target"
            if this.Try('_') then
                check (this.Word() = "ARRAY") "unsupported texture target"
                TexTarget.D2Array
            else
                TexTarget.D2
        else
            check (this.Word() = "CUBE") "unsupported texture target"
            TexTarget.Cube

let private fileOf word =
    match word with
    | "IN" -> File.In
    | "OUT" -> File.Out
    | "TEMP" -> File.Temp
    | "IMM" -> File.Imm
    | "CONST" -> File.Const
    | "SV" -> File.Sv
    | "ADDR" -> File.Addr
    | _ -> reject "unsupported register file"

let private lastIndex file =
    match file with
    | File.In | File.Out -> 15
    | File.Temp | File.Imm -> 63
    | File.Const -> 255
    | File.Sv -> 7
    | File.Addr -> 1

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
/// Returns `(Kernel, perSlotConstantBytes)` where `perSlotConstantBytes[slot]` is the byte
/// size needed for `CONST[slot]` (`slot` in `0..maxConstantSlot`).
let private lower stage flipY (capacity:uint32) (text:string) : struct(Kernel*int[]) =
    let vertex =
        match stage with
        | Vertex -> true
        | Fragment -> false
        | Compute _ -> reject "compute shaders are not supported"
    check (not (isNull text) && text.Length <= maxText) "missing or oversized shader text"
    check (text |> Seq.forall (fun c -> c = '\n' || (c >= ' ' && c <= '~'))) "shader text is not printable ASCII"
    check (capacity <= maxTokens) "token count out of range"
    let remaining = ref capacity
    let charge words =
        check (words <= remaining.Value) "token count is too small for the shader"
        remaining.Value <- remaining.Value - words
    charge 2u // header and processor

    let builder = Builder()
    let prologue = ResizeArray<Instr>()
    let blockEmit = ref (fun (ins: Instr) -> builder.Emit ins)
    let value (make:ValueId -> Instr) : ValueId =
        let id = builder.Fresh()
        blockEmit.Value (make id)
        id
    // Keyed by (File, slot, index) where slot=0 for all files except CONST[slot][idx].
    let registers = Dictionary<struct(File*int*int),Lane[]>()
    let promoted = ref false
    let localSlots = Dictionary<struct(File*int*int*int), ValueId>()
    let inputs = ResizeArray<InputDecl>()
    /// Location and output register, one per semantic.
    let outputs = Dictionary<int,int>()
    let properties = HashSet<string>()
    let extracted = Dictionary<struct(ValueId*ScalarTy*int),ValueId>()
    let struct(textureBase,lastSlot) = textureLayout vertex
    // Slot masks: declared SAMP and SVIEW, and those sampled.
    let samplers = ref 0u
    let views = ref 0u
    let sampled = ref 0u
    let viewTargets = Dictionary<int, TexTarget>()
    // Per-slot constant declarations & max bytes read (`CONST[0..14][0..255]`).
    let declaredConstants = Array.init (maxConstantSlot + 1) (fun _ -> Array.zeroCreate<bool> (lastIndex File.Const + 1))
    let constantBytes = Array.zeroCreate<int> (maxConstantSlot + 1)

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
                let z = value (fun id -> Instr.Const(id, Scalar U32, CU32 0u))
                let o = value (fun id -> Instr.Const(id, Scalar U32, CU32 0xFFFFFFFFu))
                value (fun id -> Instr.Select(id, Scalar U32, v, o, z))
            | Bool, I32 ->
                let z = value (fun id -> Instr.Const(id, Scalar I32, CI32 0))
                let o = value (fun id -> Instr.Const(id, Scalar I32, CI32 -1))
                value (fun id -> Instr.Select(id, Scalar I32, v, o, z))
            | Bool, F32 ->
                let z = value (fun id -> Instr.Const(id, Scalar F32, CF32 0.0f))
                let o = value (fun id -> Instr.Const(id, Scalar F32, CF32 1.0f))
                value (fun id -> Instr.Select(id, Scalar F32, v, o, z))
            | U32, Bool ->
                let z = value (fun id -> Instr.Const(id, Scalar U32, CU32 0u))
                value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, v, z))
            | I32, Bool ->
                let z = value (fun id -> Instr.Const(id, Scalar I32, CI32 0))
                value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, v, z))
            | F32, Bool ->
                let z = value (fun id -> Instr.Const(id, Scalar F32, CF32 0.0f))
                value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, v, z))
            | _ -> v

    let scalarAs (dstTy:ScalarTy) (lane:Lane) : ValueId =
        match lane with
        | Lane.Undeclared | Lane.Unwritten -> reject "component is never written"
        | Lane.ConstF32 x ->
            match dstTy with
            | F32 -> value (fun v -> Instr.Const(v, Scalar F32, CF32 x))
            | I32 -> value (fun v -> Instr.Const(v, Scalar I32, CI32 (singleToInt32Bits x)))
            | U32 -> value (fun v -> Instr.Const(v, Scalar U32, CU32 (singleToUInt32Bits x)))
            | Bool -> value (fun v -> Instr.Const(v, Scalar Bool, CBool (singleToUInt32Bits x <> 0u)))
        | Lane.ConstI32 i ->
            match dstTy with
            | I32 -> value (fun v -> Instr.Const(v, Scalar I32, CI32 i))
            | U32 -> value (fun v -> Instr.Const(v, Scalar U32, CU32 (uint32 i)))
            | F32 ->
                let f = int32BitsToSingle i
                check (singleIsFinite f) "immediate is not finite"
                value (fun v -> Instr.Const(v, Scalar F32, CF32 f))
            | Bool -> value (fun v -> Instr.Const(v, Scalar Bool, CBool (i <> 0)))
        | Lane.ConstU32 u ->
            match dstTy with
            | U32 -> value (fun v -> Instr.Const(v, Scalar U32, CU32 u))
            | I32 -> value (fun v -> Instr.Const(v, Scalar I32, CI32 (int32 u)))
            | F32 ->
                let f = uint32BitsToSingle u
                check (singleIsFinite f) "immediate is not finite"
                value (fun v -> Instr.Const(v, Scalar F32, CF32 f))
            | Bool -> value (fun v -> Instr.Const(v, Scalar Bool, CBool (u <> 0u)))
        | Lane.Component(id, srcTy, 1, _) -> bitcastScalar srcTy dstTy id
        | Lane.Component(id, srcTy, _, channel) ->
            let key = struct(id, srcTy, channel)
            let raw =
                match extracted.TryGetValue key with
                | true, x -> x
                | _ ->
                    let x = value (fun v -> Instr.Extract(v, Scalar srcTy, id, channel))
                    extracted.Add(key, x)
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
        let n = x.Length
        if Array.forall isFloatConst x then
            x |> Array.map (function Lane.ConstF32 c -> Lane.ConstF32 (-c) | lane -> lane)
        else
            unTyped F32 F32 UnOp.Neg x

    let absLanes (x:Lane[]) =
        let n = x.Length
        if Array.forall isFloatConst x then
            x |> Array.map (function Lane.ConstF32 c -> Lane.ConstF32 (abs c) | lane -> lane)
        else
            unTyped F32 F32 UnOp.Abs x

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
        | "FS_COORD_ORIGIN" | "FS_COORD_PIXEL_CENTER" when not vertex -> s.Word() |> ignore
        | "FS_DEPTH_LAYOUT" when not vertex ->
            if s.AtDigit then s.Nat(3) |> ignore else s.Word() |> ignore
        | _ -> reject "unsupported property"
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
        | "POSITION" when not vertex && file = File.Out && index = 0 -> depthLocation
        | "POSITION" when not vertex && file = File.In && index = 0 -> fragCoordLocation
        | "FACE" when not vertex && file = File.In && index = 0 -> faceLocation
        | "COLOR" when not vertex && file = File.Out && index < maxColorAttachments -> index
        | "GENERIC" when (vertex || file = File.In) && index < maxGenericLocations -> index
        | "COLOR" when (vertex || file = File.In) && index < 2 -> maxGenericLocations + index
        | _ -> reject "unsupported semantic"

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
            | _ -> reject "unsupported system value semantic"
        let v = value (fun id -> Instr.LoadBuiltin(id, Scalar I32, builtin))
        let lanes = Array.create 4 (Lane.Component(v, I32, 1, 0))
        check (dictTryAdd registers (struct(File.Sv, 0, first)) lanes) "duplicate register declaration"

    let declareRegister (s:Scanner) file =
        check (file <> File.Imm) "immediates are not declared with DCL"
        if file = File.Sv then declareSv s
        else
            let struct(first,last) = scanRange s (lastIndex file)
            let mask = s.Mask()
            let varying = (file = File.Out || (file = File.In && not vertex))
            check (not varying || first = last) "register range with a semantic"
            // Only the interface between the stages (or fragment depth OUT.z) can be partial.
            let interstage = (file = (if vertex then File.Out else File.In)) || (not vertex && file = File.Out && mask = [|2|])
            check (mask.Length = 4 || interstage) "partial register declaration"
            for i in first..last do
                let lanes = Array.create 4 Lane.Undeclared
                for lane in mask do lanes[lane] <- Lane.Unwritten
                check (dictTryAdd registers (struct(file, 0, i)) lanes) "duplicate register declaration"
            /// Load the declared lanes, which are packed in increasing order.
            let load register location name =
                check (inputs |> Seq.forall (fun d -> d.Index <> location)) "duplicate input semantic"
                let width = mask.Length
                inputs.Add { Index=location; Ty=floats width; Name=name }
                let v = value (fun v -> Instr.LoadInput(v, floats width, location))
                let lanes = registers[struct(file, 0, register)]
                mask |> Array.iteri (fun channel lane -> lanes[lane] <- Lane.Component(v, F32, width, channel))
            match file with
            | File.In when vertex -> for i in first..last do load i i ("ATTRIBUTE" + string i)
            | File.In ->
                let location = semantic s file
                if location = fragCoordLocation then
                    if s.More() then
                        charge 1u
                        let _ = s.Word()
                        ()
                    let v = value (fun id -> Instr.LoadBuiltin(id, float4, Builtin.FragCoord))
                    let lanes = registers[struct(file, 0, first)]
                    for lane in mask do lanes[lane] <- Lane.Component(v, F32, 4, lane)
                elif location = faceLocation then
                    if s.More() then
                        charge 1u
                        check (s.Word() = "CONSTANT") "unsupported interpolation"
                    let v = value (fun id -> Instr.LoadBuiltin(id, Scalar Bool, Builtin.FrontFacing))
                    let posOne = value (fun id -> Instr.Const(id, Scalar F32, CF32 1.0f))
                    let negOne = value (fun id -> Instr.Const(id, Scalar F32, CF32 -1.0f))
                    let faceF = value (fun id -> Instr.Select(id, Scalar F32, v, posOne, negOne))
                    let lanes = registers[struct(file, 0, first)]
                    for lane in mask do lanes[lane] <- Lane.Component(faceF, F32, 1, 0)
                else
                    charge 1u // interpolation
                    s.Comma()
                    let interp = s.Word()
                    check (interp = "PERSPECTIVE" || interp = "LINEAR" || interp = "CONSTANT") "unsupported interpolation"
                    load first location (varyingName location mask)
            | File.Out ->
                let location = semantic s file
                check (mask.Length = 4 || (location <> positionLocation && (location <> depthLocation || mask = [|2|]))) "partial position declaration"
                check (not (outputs.ContainsKey location)) "duplicate output semantic"
                outputs.Add(location, first)
            | _ -> if s.More() then check (s.Word() = "LOCAL") "unsupported temporary qualifier"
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

    // --- mutable register promotion for structured control flow ---
    let isMutableFile = function File.Temp | File.Out | File.Addr -> true | _ -> false

    let ensureLocal (file: File) (idx: int) (lane: int) : ValueId =
        let key = struct(file, 0, idx, lane)
        match localSlots.TryGetValue key with
        | true, slot -> slot
        | _ ->
            let slot = builder.Fresh()
            prologue.Add(Instr.AllocLocal(slot, Scalar U32))
            let z = builder.Fresh()
            prologue.Add(Instr.Const(z, Scalar U32, CU32 0u))
            prologue.Add(Instr.StoreLocal(slot, z))
            localSlots.[key] <- slot
            slot

    let storeLocalLane (file: File) (idx: int) (lane: int) (v: Lane) =
        let slot = ensureLocal file idx lane
        let u = scalarAs U32 v
        blockEmit.Value (Instr.StoreLocal(slot, u))

    let loadLocalLane (file: File) (idx: int) (lane: int) : Lane =
        let slot = ensureLocal file idx lane
        let u = value (fun id -> Instr.LoadLocal(id, Scalar U32, slot))
        Lane.Component(u, U32, 1, 0)

    let promote () =
        if not promoted.Value then
            promoted.Value <- true
            for KeyValue(struct(file, slot, idx), lanes) in registers do
                if isMutableFile file && slot = 0 then
                    for l in 0 .. 3 do
                        match lanes[l] with
                        | Lane.Undeclared | Lane.Unwritten -> ()
                        | existing ->
                            storeLocalLane file idx l existing
                            lanes[l] <- Lane.ConstU32 0u

    // --- instructions ---
    /// A source or destination operand: one word, including its modifiers.
    let register (s:Scanner) : struct(File * int * Lane[]) =
        charge 1u
        let file = fileOf (s.Word())
        let slot = if file = File.Const then constantDimension s else 0
        s.Expect('[')
        if file = File.Const && not s.AtDigit then
            let addrFile = fileOf (s.Word())
            check (addrFile = File.Addr) "expected ADDR in relative constant index"
            s.Expect('[')
            let addrIdx = s.Nat(lastIndex File.Addr)
            s.Expect(']')
            let addrSwz = s.Swizzle()
            s.Expect(']')
            let addrLanes =
                match registers.TryGetValue(struct(File.Addr, 0, addrIdx)) with
                | true, al -> al
                | _ -> reject "undeclared address register"
            let addrVal =
                if promoted.Value then loadLocalLane File.Addr addrIdx addrSwz[0]
                else addrLanes[addrSwz[0]]
            let idxI = scalarAs I32 addrVal
            let sixteen = value (fun v -> Instr.Const(v, Scalar I32, CI32 16))
            let byteOff = value (fun v -> Instr.Bin(v, Scalar I32, BinOp.Mul, idxI, sixteen))
            let binding = constantSlotBinding vertex slot
            let lanes = components (value (fun v -> Instr.LoadUniformOffset(v, float4, 0, binding, byteOff))) 4
            constantBytes[slot] <- max constantBytes[slot] (16 * 256)
            struct(file, 0, lanes)
        else
            let index = s.Nat(lastIndex file)
            s.Expect(']')
            match registers.TryGetValue(struct(file, slot, index)) with
            | true, lanes -> struct(file, index, lanes)
            | _ when file = File.Const && declaredConstants[slot].[index] ->
                let binding = constantSlotBinding vertex slot
                let offset = value (fun v -> Instr.Const(v, Scalar I32, CI32(index * 16)))
                let lanes = components (value (fun v -> Instr.LoadUniformOffset(v, float4, 0, binding, offset))) 4
                if not promoted.Value then registers.Add(struct(file, slot, index), lanes)
                constantBytes[slot] <- max constantBytes[slot] ((index + 1) * 16)
                struct(file, index, lanes)
            | _ -> reject "undeclared register"

    let parseSourceOperand (s:Scanner) =
        s.Comma()
        let negated = s.Try('-')
        let isAbs = s.Try('|')
        let struct(file, idx, lanes) = register s
        let swizzle = s.Swizzle()
        if isAbs then s.Expect('|')
        struct(negated, isAbs, file, idx, lanes, swizzle)

    let evalSourceOperand (struct(negated, isAbs, file, idx, lanes:Lane[], swizzle:int[])) (mask:int[]) : Lane[] =
        let x = mask |> Array.map (fun i ->
            let ch = swizzle[i]
            let raw = lanes[ch]
            check (raw <> Lane.Undeclared) "read of an undeclared or unwritten component"
            if promoted.Value && isMutableFile file then
                loadLocalLane file idx ch
            else
                check (raw <> Lane.Unwritten) "read of an undeclared or unwritten component"
                raw)
        let x = if isAbs then absLanes x else x
        if negated then negate x else x

    /// The components selected for each written lane, copied out of the register.
    let source (s:Scanner) (mask:int[]) : Lane[] =
        evalSourceOperand (parseSourceOperand s) mask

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
        | TexTarget.Cube ->
            let dir = gather (evalSourceOperand coordOp [|0;1;2|])
            components (value (fun v -> Instr.SampleCubeWithSampler(v, float4, textureBase + slot, 64 + slot, dir))) 4
        | TexTarget.D2 ->
            let coord = gather (evalSourceOperand coordOp [|0;1|])
            components (value (fun v -> Instr.SampleTexture(v, float4, textureBase + slot, coord))) 4
        | TexTarget.D2Array ->
            let coord = gather (evalSourceOperand coordOp [|0;1;2|])
            components (value (fun v -> Instr.SampleTexture(v, float4, textureBase + slot, coord))) 4

    let sampleTxl (s:Scanner) : Lane[] =
        charge 2u
        let coordOp = parseSourceOperand s
        let struct(slot, target) = scanSamplerAndTarget s
        let coord, lod =
            match target with
            | TexTarget.D2 ->
                let c = evalSourceOperand coordOp [|0;1;3|]
                gather [| c[0]; c[1] |], scalar c[2]
            | TexTarget.D2Array ->
                let c = evalSourceOperand coordOp allLanes
                gather [| c[0]; c[1]; c[2] |], scalar c[3]
            | TexTarget.Cube -> reject "TXL not supported on CUBE"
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
            | TexTarget.D2Array ->
                let c = evalSourceOperand coordOp allLanes
                gatherAs I32 [| c[0]; c[1]; c[2] |], scalarAs I32 c[3]
            | TexTarget.Cube -> reject "TXF not supported on CUBE"
        components (value (fun v -> Instr.TexelFetch(v, float4, textureBase + slot, coord, lod))) 4

    let sampleTxd (s:Scanner) : Lane[] =
        charge 4u
        let coordOp = parseSourceOperand s
        let ddxOp = parseSourceOperand s
        let ddyOp = parseSourceOperand s
        let struct(slot, target) = scanSamplerAndTarget s
        let coord =
            match target with
            | TexTarget.D2 -> gather (evalSourceOperand coordOp [|0;1|])
            | TexTarget.D2Array -> gather (evalSourceOperand coordOp [|0;1;2|])
            | TexTarget.Cube -> reject "TXD not supported on CUBE"
        let dxV = gather (evalSourceOperand ddxOp [|0;1|])
        let dyV = gather (evalSourceOperand ddyOp [|0;1|])
        let len2X = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Dot, dxV, dxV))
        let len2Y = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Dot, dyV, dyV))
        let maxLen2 = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Max, len2X, len2Y))
        let eps = value (fun v -> Instr.Const(v, Scalar F32, CF32 1e-12f))
        let clamped = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Max, maxLen2, eps))
        let logV = value (fun v -> Instr.Un(v, Scalar F32, UnOp.Log2, clamped))
        let half = value (fun v -> Instr.Const(v, Scalar F32, CF32 0.5f))
        let lod = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Mul, logV, half))
        components (value (fun v -> Instr.SampleTextureLod(v, float4, textureBase + slot, coord, lod))) 4

    let sampleTxq (s:Scanner) : Lane[] =
        charge 2u
        let lod = source s [|0|]
        let struct(slot, target) = scanSamplerAndTarget s
        let lodV = scalarAs I32 lod[0]
        let width = match target with TexTarget.D2 -> 2 | TexTarget.D2Array -> 3 | TexTarget.Cube -> 2
        let res = value (fun v -> Instr.TextureSize(v, typedVec I32 width, textureBase + slot, lodV))
        let zero = Lane.ConstI32 0
        Array.init 4 (fun i -> if i < width then Lane.Component(res, I32, width, i) else zero)

    let dotOp n (s:Scanner) (mask:int[]) =
        let lanes = Array.init n id
        let a = gather (source s lanes)
        let b = gather (source s lanes)
        let d = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Dot, a, b))
        Array.create mask.Length (Lane.Component(d, F32, 1, 0))

    // Control-flow block stack for UIF/IF/ELSE/ENDIF and BGNLOOP/ENDLOOP
    let cfStack = Stack<int * ValueId * ResizeArray<Instr> * ResizeArray<Instr> option * (Instr -> unit)>()
    let loopDepth = ref 0

    let instruction (s:Scanner) opcode =
        match opcode with
        | "KILL" ->
            check (not vertex) "KILL is only valid in fragment shaders"
            s.Done()
            blockEmit.Value Instr.Discard
        | "RET" ->
            s.Done()
            if cfStack.Count > 0 then blockEmit.Value Instr.Return
        | "UIF" | "IF" ->
            promote ()
            s.Space()
            let negated = s.Try('-')
            let isAbs = s.Try('|')
            let struct(file, idx, lanes) = register s
            let swz = s.Swizzle()
            if isAbs then s.Expect('|')
            s.Done()
            let raw = evalSourceOperand (struct(negated, isAbs, file, idx, lanes, swz)) [|0|]
            let cond =
                if opcode = "UIF" then scalarAs Bool raw[0]
                else
                    let fv = scalarAs F32 raw[0]
                    let z = value (fun id -> Instr.Const(id, Scalar F32, CF32 0.0f))
                    value (fun id -> Instr.Bin(id, Scalar Bool, BinOp.Ne, fv, z))
            let prevEmit = blockEmit.Value
            let thenList = ResizeArray<Instr>()
            blockEmit.Value <- (fun ins -> thenList.Add ins)
            cfStack.Push(0, cond, thenList, None, prevEmit)
        | "ELSE" ->
            s.Done()
            check (cfStack.Count > 0) "ELSE without IF"
            let (kind, cond, thenList, elseOpt, prevEmit) = cfStack.Pop()
            check (kind = 0 && elseOpt.IsNone) "unexpected ELSE"
            let elseList = ResizeArray<Instr>()
            blockEmit.Value <- (fun ins -> elseList.Add ins)
            cfStack.Push(0, cond, thenList, Some elseList, prevEmit)
        | "ENDIF" ->
            s.Done()
            check (cfStack.Count > 0) "ENDIF without IF"
            let (kind, cond, thenList, elseOpt, prevEmit) = cfStack.Pop()
            check (kind = 0) "ENDIF does not match IF"
            blockEmit.Value <- prevEmit
            let elseInstrs = match elseOpt with Some el -> List.ofSeq el | None -> []
            blockEmit.Value (Instr.If(cond, { Instrs = List.ofSeq thenList }, { Instrs = elseInstrs }))
        | "BGNLOOP" ->
            promote ()
            s.Done()
            let prevEmit = blockEmit.Value
            let bodyList = ResizeArray<Instr>()
            blockEmit.Value <- (fun ins -> bodyList.Add ins)
            loopDepth.Value <- loopDepth.Value + 1
            cfStack.Push(1, 0, bodyList, None, prevEmit)
        | "ENDLOOP" ->
            s.Done()
            check (cfStack.Count > 0) "ENDLOOP without BGNLOOP"
            let (kind, _, bodyList, _, prevEmit) = cfStack.Pop()
            check (kind = 1) "ENDLOOP does not match BGNLOOP"
            loopDepth.Value <- loopDepth.Value - 1
            blockEmit.Value <- prevEmit
            blockEmit.Value (Instr.Loop { Instrs = List.ofSeq bodyList })
        | "BRK" ->
            s.Done()
            check (loopDepth.Value > 0) "BRK outside loop"
            blockEmit.Value Instr.Break
        | "CONT" ->
            s.Done()
            check (loopDepth.Value > 0) "CONT outside loop"
            blockEmit.Value Instr.Continue
        | _ ->
            s.Space()
            let struct(file, targetIdx, target) = register s
            check (file = File.Out || file = File.Temp || (file = File.Addr && opcode = "UARL")) "register file is not writable"
            let mask = s.Mask()
            check (mask |> Array.forall (fun lane -> target[lane] <> Lane.Undeclared)) "write to an undeclared component"
            let result =
                match opcode with
                | "MOV" | "UARL" -> source s mask
                // --- Float ALU ---
                | "ADD" -> bin BinOp.Add (source s mask) (source s mask)
                | "SUB" -> bin BinOp.Sub (source s mask) (source s mask)
                | "MUL" -> bin BinOp.Mul (source s mask) (source s mask)
                | "DIV" -> bin BinOp.Div (source s mask) (source s mask)
                | "MIN" -> bin BinOp.Min (source s mask) (source s mask)
                | "MAX" -> bin BinOp.Max (source s mask) (source s mask)
                | "MAD" ->
                    let x = source s mask
                    let y = source s mask
                    let z = source s mask
                    bin BinOp.Add (bin BinOp.Mul x y) z
                | "LRP" ->
                    let t = source s mask
                    let a = source s mask
                    let b = source s mask
                    bin BinOp.Add b (bin BinOp.Mul t (bin BinOp.Sub a b))
                | "RCP" -> unTyped F32 F32 UnOp.Rcp (source s mask)
                | "RSQ" -> unTyped F32 F32 UnOp.Rsqrt (source s mask)
                | "SQRT" -> unTyped F32 F32 UnOp.Sqrt (source s mask)
                | "FLR" -> unTyped F32 F32 UnOp.Floor (source s mask)
                | "CEIL" -> unTyped F32 F32 UnOp.Ceil (source s mask)
                | "FRC" -> unTyped F32 F32 UnOp.Fract (source s mask)
                | "TRUNC" -> unTyped F32 F32 UnOp.Trunc (source s mask)
                | "ROUND" -> unTyped F32 F32 UnOp.Round (source s mask)
                | "SSG" -> unTyped F32 F32 UnOp.Sign (source s mask)
                | "SIN" -> unTyped F32 F32 UnOp.Sin (source s mask)
                | "COS" -> unTyped F32 F32 UnOp.Cos (source s mask)
                | "EX2" -> unTyped F32 F32 UnOp.Exp2 (source s mask)
                | "LG2" -> unTyped F32 F32 UnOp.Log2 (source s mask)
                | "POW" ->
                    let a = scalar ((source s [|0|])[0])
                    let b = scalar ((source s [|0|])[0])
                    let p = value (fun v -> Instr.Bin(v, Scalar F32, BinOp.Pow, a, b))
                    Array.create mask.Length (Lane.Component(p, F32, 1, 0))
                | "DP2" -> dotOp 2 s mask
                | "DP3" -> dotOp 3 s mask
                | "DP4" -> dotOp 4 s mask
                | "FSLT" | "SLT" -> binTyped F32 Bool BinOp.Lt (source s mask) (source s mask)
                | "FSGE" | "SGE" -> binTyped F32 Bool BinOp.Ge (source s mask) (source s mask)
                | "FSEQ" | "SEQ" -> binTyped F32 Bool BinOp.Eq (source s mask) (source s mask)
                | "FSNE" | "SNE" -> binTyped F32 Bool BinOp.Ne (source s mask) (source s mask)
                | "DDX" ->
                    let x = gather (source s mask)
                    components (value (fun v -> Instr.Dfdx(v, floats mask.Length, x))) mask.Length
                | "DDY" ->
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
                | "UCMP" ->
                    let c = source s mask
                    let a = source s mask
                    let b = source s mask
                    Array.init mask.Length (fun i ->
                        let cond = scalarAs Bool c[i]
                        let av = scalarAs F32 a[i]
                        let bv = scalarAs F32 b[i]
                        Lane.Component(value (fun v -> Instr.Select(v, Scalar F32, cond, av, bv)), F32, 1, 0))
                | "CMP" ->
                    let c = source s mask
                    let a = source s mask
                    let b = source s mask
                    Array.init mask.Length (fun i ->
                        let cv = scalarAs F32 c[i]
                        let z = value (fun v -> Instr.Const(v, Scalar F32, CF32 0.0f))
                        let cond = value (fun v -> Instr.Bin(v, Scalar Bool, BinOp.Lt, cv, z))
                        let av = scalarAs F32 a[i]
                        let bv = scalarAs F32 b[i]
                        Lane.Component(value (fun v -> Instr.Select(v, Scalar F32, cond, av, bv)), F32, 1, 0))
                // --- Textures (2D & 2D_ARRAY) ---
                | "TEX" ->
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
                | _ -> reject "unsupported instruction"
            s.Done()
            // Every source is read by now, so MOV TEMP[0].xy, TEMP[0].yxzw swaps.
            if promoted.Value && isMutableFile file then
                mask |> Array.iteri (fun i lane ->
                    storeLocalLane file targetIdx lane result[i]
                    target[lane] <- Lane.ConstU32 0u)
            else
                mask |> Array.iteri (fun i lane -> target[lane] <- result[i])

    // --- program: properties, declarations mixed with immediates, instructions, END ---
    let lines = splitChar '\n' text
    check (lines[0] = (if vertex then "VERT" else "FRAG")) "shader header does not match the stage"
    let mutable section = 0
    let mutable instructions = 0
    /// Set by the first instruction (or END); the rest must agree.
    let mutable labels = false
    let mutable ended = false
    for number in 1 .. lines.Length-1 do
        let line = lines[number]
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
                ended <- true
            | opcode ->
                check (instructions < maxInstructions) "too many instructions"
                instruction s opcode
                instructions <- instructions+1
    check ended "missing END"
    check (cfStack.Count = 0) "unclosed control flow block"

    // --- outputs ---
    if vertex then check (outputs.ContainsKey positionLocation) "missing position or color output"
    let results = ResizeArray<OutputDecl>()
    let outputEntries = ResizeArray<int * int>()
    for KeyValue(location,index) in outputs do outputEntries.Add(location, index)
    let sortedOutputs = outputEntries.ToArray() |> Array.sortBy fst
    for location, index in sortedOutputs do
        let lanes = registers[struct(File.Out, 0, index)]
        let readOutLane l =
            if promoted.Value then loadLocalLane File.Out index l
            else
                match lanes[l] with
                | Lane.Unwritten -> Lane.ConstF32 (if l = 3 then 1.0f else 0.0f)
                | v -> v
        let anyWritten = lanes |> Array.exists (fun l -> l <> Lane.Undeclared && l <> Lane.Unwritten)
        check anyWritten "output is not completely written"
        if location = positionLocation then
            // GL clips z to -w..w, the IR to 0..w.
            let x = scalar (readOutLane 0)
            let y = scalar (if flipY then (negate [|readOutLane 1|])[0] else readOutLane 1)
            let w = scalar (readOutLane 3)
            let sum = bin BinOp.Add [|readOutLane 2|] [|Lane.Component(w, F32, 1, 0)|]
            let z = gather (bin BinOp.Mul sum [|Lane.ConstF32 0.5f|])
            let position = value (fun v -> Instr.Compose(v,float4,[x;y;z;w]))
            blockEmit.Value (Instr.StoreBuiltin(Builtin.Position,position))
        elif location = depthLocation then
            blockEmit.Value (Instr.StoreBuiltin(Builtin.FragDepth, scalar (readOutLane 2)))
        else
            // Undeclared lanes are never written, so the rest are the declared mask.
            let mask = allLanes |> Array.filter (fun lane -> lanes[lane] <> Lane.Undeclared)
            let outName = if vertex then varyingName location mask else "COLOR" + string location
            results.Add { Index=location; Ty=floats mask.Length; Name=outName }
            blockEmit.Value (Instr.StoreOutput(location, gather (mask |> Array.map readOutLane)))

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
    let mainBody = builder.Take()
    let fullBody =
        if prologue.Count = 0 then mainBody
        else { Instrs = List.ofSeq prologue @ mainBody.Instrs }
    let kernel =
        { Name="main"; Stage=stage; Inputs=List.ofSeq inputs; Outputs=List.ofSeq results
          Uniforms=uniforms; Buffers=[]; Textures=textures; Body=fullBody; NextId=builder.NextId; SharedBytes=0 }
    struct(kernel, constantBytes)

let private translateWithUniformLayout stage flipY capacity text : Result<struct(Kernel*int[]),string> =
    try
        let struct(kernel, constantBytes) = lower stage flipY capacity text
        Validate.kernel kernel |> resultMap (fun () -> struct(kernel, constantBytes))
    with InvalidShader reason -> Error ("TGSI: " + reason)

let private translate stage flipY capacity text : Result<Kernel,string> =
    translateWithUniformLayout stage flipY capacity text |> resultMap (fun (struct(kernel,_)) -> kernel)

/// Translate a vertex shader, optionally negating clip-space y for targets whose
/// origin is at the opposite edge.
let readVertex (flipY:bool) (text:string) : Result<Kernel,string> = translate Vertex flipY maxTokens text

/// Translate TGSI text (without its NUL terminator) of the given stage to IR.
let read (stage:Stage) (text:string) : Result<Kernel,string> = translate stage false maxTokens text

/// Like `read`, also requiring that the shader's binary TGSI fits the num_tokens
/// advertised by VirGL. That is a capacity, so it may exceed the exact size.
let readCounted (stage:Stage) (tokenCount:uint32) (text:string) : Result<Kernel,string> =
    translate stage false tokenCount text

/// Like `readCounted`, also returning the bytes that must be bound at the stage's constant
/// binding 0 (set 0; 16 for fragment, 17 for vertex): 16 for each vec4 up to the highest
/// one read, or 0 if none is.
let readCountedWithLayout (stage:Stage) (tokenCount:uint32) (text:string) : Result<struct (Kernel * int),string> =
    translateWithUniformLayout stage false tokenCount text
    |> resultMap (fun (struct(kernel, bytes)) -> struct(kernel, bytes[0]))

/// Like `readCountedWithLayout`, returning the full per-slot constant buffer byte sizes
/// for `CONST[0..14]` (supporting multi-UBO GLES 3.0 shaders).
let readCountedWithUniformLayout (stage:Stage) (tokenCount:uint32) (text:string) : Result<struct (Kernel * int[]),string> =
    translateWithUniformLayout stage false tokenCount text

/// Narrow the vec4 attributes of a vertex shader from this reader to the float32 components
/// actually fetched: `widths` holds 1 to 4 for each input location, ignoring unused ones.
/// Missing components read as in GL: 0 for y and z, 1 for w.
let specializeVertexInputs (kernel:Kernel) (widths:int[]) : Result<Kernel,string> =
    try
        check (kernel.Stage = Vertex) "expected a vertex shader"
        check (not (isNull widths) && widths.Length <= lastIndex File.In + 1) "missing or oversized vertex input widths"
        for input in kernel.Inputs do
            check (input.Ty = float4) "vertex inputs are already specialized"
            check (input.Index >= 0 && input.Index < widths.Length) "missing vertex input width"
            check (widths[input.Index] >= 1 && widths[input.Index] <= 4) "unsupported vertex input width"
        for instr in kernel.Body.Instrs do
            match instr with
            | Instr.LoadInput(_,ty,location) ->
                check (ty = float4) "vertex inputs are already specialized"
                check (kernel.Inputs |> List.exists (fun input -> input.Index = location)) "undeclared vertex input"
            | Instr.If _ | Instr.Loop _ -> reject "expected a straight-line vertex shader"
            | _ -> ()
        if kernel.Inputs |> List.forall (fun input -> widths[input.Index] = 4) then Ok kernel
        else
            let body = ResizeArray<Instr>()
            let next = ref kernel.NextId
            let value (make:ValueId -> Instr) : ValueId =
                let id = next.Value
                next.Value <- id+1
                body.Add(make id)
                id
            // Emitted at the first use, which dominates the others in straight-line code.
            let zero = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 0f)))
            let one = lazy (value (fun v -> Instr.Const(v,Scalar F32,CF32 1f)))
            for instr in kernel.Body.Instrs do
                match instr with
                | Instr.LoadInput(id,_,location) when widths[location] < 4 ->
                    let width = widths[location]
                    let loaded = value (fun v -> Instr.LoadInput(v,floats width,location))
                    let lane i =
                        if i >= width then (if i = 3 then one.Force() else zero.Force())
                        elif width = 1 then loaded
                        else value (fun v -> Instr.Extract(v,Scalar F32,loaded,i))
                    // Keeping the original id leaves every consumer unchanged.
                    body.Add(Instr.Compose(id,float4,List.init 4 lane))
                | _ -> body.Add instr
            let narrow (input:InputDecl) : InputDecl = { input with Ty=floats widths[input.Index] }
            let specialized =
                { kernel with
                    Inputs=List.map narrow kernel.Inputs
                    Body={ Instrs=List.ofSeq body }
                    NextId=next.Value }
            Validate.kernel specialized |> resultMap (fun () -> specialized)
    with InvalidShader reason -> Error ("TGSI: " + reason)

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
