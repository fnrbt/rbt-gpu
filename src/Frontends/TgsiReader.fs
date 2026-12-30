module Gpu.TgsiReader

open System
open System.Collections.Generic
open System.Globalization
open Gpu.Ir

// Straight-line subset of the text written by Mesa's tgsi_dump: float4 registers,
// MOV/ADD/MUL/MAD, TEX from 2D float textures, directly indexed constants of
// buffer 0, perspective varyings and one color target. Anything else fails the entire
// translation.

exception private InvalidShader of string
let private reject message = raise (InvalidShader message)
let private check condition message = if not condition then reject message

let private maxText = 65536
let private maxLine = 1024
let private maxInstructions = 256
/// Far above what the other limits allow a supported shader to need.
let private maxTokens = 65536u

[<RequireQualifiedAccess>]
type private File = In | Out | Temp | Imm | Const

/// Value of one register component. Moves only copy these, without emitting IR.
[<RequireQualifiedAccess>]
type private Lane =
    /// Outside the declaration's mask: neither readable nor writable.
    | Undeclared
    | Unwritten
    | Constant of float32
    | Component of source:ValueId * width:int * channel:int

let private float4 = Vec(F32,4)
let private floats n = if n = 1 then Scalar F32 else Vec(F32,n)
let private components id n = Array.init n (fun i -> Lane.Component(id,n,i))
let private allLanes = [|0;1;2;3|]
let private isConstant lane = match lane with Lane.Constant _ -> true | _ -> false
/// Whether the lanes are exactly the components of vector `id`, in order.
let private isWhole (id:ValueId) (lanes:Lane[]) =
    let matches i =
        match lanes[i] with
        | Lane.Component(source,width,channel) -> source = id && width = lanes.Length && channel = i
        | _ -> false
    let mutable i = 0
    while i < lanes.Length && matches i do i <- i+1
    i = lanes.Length

// Varying locations: GENERIC[0..7] then COLOR[0..1].
let private positionLocation = -1
/// A partial mask is part of the name, so that linking also compares masks.
let private varyingName location (mask:int[]) =
    let name = if location < 8 then "GENERIC" + string location else "COLOR" + string (location-8)
    if mask.Length = 4 then name else name + "_" + String(mask |> Array.map (fun i -> "xyzw"[i]))

/// Single forward pass over one line. The text has no control characters, so NUL
/// can stand for the end of the line.
type private Scanner(line:string) =
    let mutable pos = 0
    let peek () = if pos < line.Length then line[pos] else '\000'
    let channel () = "xyzw".IndexOf(peek())
    let digits () =
        let start = pos
        while Char.IsAsciiDigit(peek()) do pos <- pos+1
        check (pos > start) "expected digits"
    member _.AtDigit = Char.IsAsciiDigit(peek())
    member _.Skip() = while peek() = ' ' do pos <- pos+1
    member _.Try(c:char) =
        let found = (peek() = c)
        if found then pos <- pos+1
        found
    member this.Expect(c:char) = check (this.Try(c)) "unexpected or missing punctuation"
    /// Consume a literal [0] that is followed by a further bracket.
    member _.TryZeroDimension() =
        let found = String.CompareOrdinal(line,pos,"[0][",0,4) = 0
        if found then pos <- pos+3
        found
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
        check (Char.IsAsciiLetterUpper(peek())) "expected a keyword"
        while Char.IsAsciiLetterUpper(peek()) || Char.IsAsciiDigit(peek()) || peek() = '_' do pos <- pos+1
        line.Substring(start,pos-start)
    /// Limits fit in 32 bits, so checking every digit also excludes overflow.
    member private _.Decimal(limit:uint32) : uint32 =
        let start = pos
        let mutable n = 0UL
        check (Char.IsAsciiDigit(peek())) "expected a number"
        while Char.IsAsciiDigit(peek()) do
            n <- n*10UL + (uint64 (peek()) - uint64 '0')
            check (n <= uint64 limit) "number out of range"
            pos <- pos+1
        check (pos = start+1 || line[start] <> '0') "number has leading zeros"
        uint32 n
    member this.Nat(limit:int) : int = int (this.Decimal(uint32 limit))
    member _.Channels() =
        let found = ResizeArray<int>()
        while channel() >= 0 do
            found.Add(channel())
            pos <- pos+1
        found.ToArray()
    member this.Mask() =
        if this.Try('.') then
            let mask = this.Channels()
            check (mask.Length > 0 && mask |> Array.pairwise |> Array.forall (fun (a,b) -> a < b)) "invalid write mask"
            mask
        else allLanes
    member this.Swizzle() =
        if this.Try('.') then
            let swizzle = this.Channels()
            check (swizzle.Length = 4) "invalid swizzle"
            swizzle
        else allLanes
    /// A finite decimal number, or the bits of one as 0x and eight digits.
    member this.Float() : float32 =
        let start = pos
        let mutable x = 0f
        if String.CompareOrdinal(line,pos,"0x",0,2) = 0 then
            pos <- pos+2
            while Char.IsAsciiHexDigit(peek()) do pos <- pos+1
            check (pos-start = 10) "expected eight hexadecimal digits"
            let bits = UInt32.Parse(line.Substring(start+2,8),NumberStyles.AllowHexSpecifier,CultureInfo.InvariantCulture)
            x <- BitConverter.UInt32BitsToSingle bits
        else
            let sign () = if not (this.Try('-')) then this.Try('+') |> ignore
            sign()
            digits()
            if this.Try('.') then digits()
            if this.Try('e') || this.Try('E') then
                sign()
                digits()
            let number = line.Substring(start,pos-start)
            check (Single.TryParse(number,NumberStyles.Float,CultureInfo.InvariantCulture,&x)) "invalid number"
        check (Single.IsFinite x) "immediate is not finite"
        x
    /// The bits of a finite float32, written as an unsigned decimal integer.
    member this.FloatBits() : float32 =
        let x = BitConverter.UInt32BitsToSingle(this.Decimal UInt32.MaxValue)
        check (Single.IsFinite x) "immediate is not finite"
        x

let private fileOf word =
    match word with
    | "IN" -> File.In
    | "OUT" -> File.Out
    | "TEMP" -> File.Temp
    | "IMM" -> File.Imm
    | "CONST" -> File.Const
    | _ -> reject "unsupported register file"

let private lastIndex file =
    match file with
    | File.In | File.Out -> 15
    | File.Temp | File.Imm -> 63
    | File.Const -> 255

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
/// The only supported texture target. It starts with a digit, so it is not a Word.
let private scan2D (s:Scanner) =
    s.Comma()
    check (s.Try('2') && s.Try('D')) "unsupported texture target"

/// `capacity` bounds the binary TGSI words that the text assembles to. Also returns the
/// bytes that must be bound for the constants read.
let private lower stage flipY (capacity:uint32) (text:string) : struct(Kernel*int) =
    let vertex =
        match stage with
        | Vertex -> true
        | Fragment -> false
        | Compute _ -> reject "compute shaders are not supported"
    check (not (isNull text) && text.Length <= maxText) "missing or oversized shader text"
    check (text |> String.forall (fun c -> c = '\n' || (c >= ' ' && c <= '~'))) "shader text is not printable ASCII"
    check (capacity <= maxTokens) "token count out of range"
    let remaining = ref capacity
    let charge words =
        check (words <= remaining.Value) "token count is too small for the shader"
        remaining.Value <- remaining.Value - words
    charge 2u // header and processor

    let builder = Builder()
    let value (make:ValueId -> Instr) : ValueId =
        let id = builder.Fresh()
        builder.Emit(make id)
        id
    let registers = Dictionary<struct(File*int),Lane[]>()
    let inputs = ResizeArray<InputDecl>()
    /// Location and output register, one per semantic.
    let outputs = SortedDictionary<int,int>()
    let properties = HashSet<string>()
    let extracted = Dictionary<struct(ValueId*int),ValueId>()
    let struct(textureBase,lastSlot) = textureLayout vertex
    // Slot masks: declared SAMP and SVIEW, and those sampled by TEX.
    let samplers = ref 0u
    let views = ref 0u
    let sampled = ref 0u
    // Constants are only added to `registers`, and loaded, by their first read.
    let constantBinding = if vertex then 17 else 16
    let declaredConstants = System.Collections.BitArray(lastIndex File.Const + 1)
    let constantBytes = ref 0

    // --- values ---
    let scalar lane : ValueId =
        match lane with
        | Lane.Undeclared | Lane.Unwritten -> reject "component is never written"
        | Lane.Constant x -> value (fun v -> Instr.Const(v,Scalar F32,CF32 x))
        | Lane.Component(id,1,_) -> id
        | Lane.Component(id,_,channel) ->
            let key = struct(id,channel)
            match extracted.TryGetValue key with
            | true,x -> x
            | _ ->
                let x = value (fun v -> Instr.Extract(v,Scalar F32,id,channel))
                extracted.Add(key,x)
                x
    /// One value holding all lanes, reusing an existing vector where possible.
    let gather (lanes:Lane[]) : ValueId =
        let n = lanes.Length
        match lanes[0] with
        | first when n = 1 -> scalar first
        | Lane.Component(id,_,_) when isWhole id lanes -> id
        | Lane.Constant _ when Array.forall isConstant lanes ->
            let constants = lanes |> Array.choose (function Lane.Constant x -> Some (CF32 x) | _ -> None)
            value (fun v -> Instr.Const(v,floats n,CVec (List.ofArray constants)))
        | _ ->
            let parts = lanes |> Array.map scalar |> List.ofArray
            value (fun v -> Instr.Compose(v,floats n,parts))
    let bin op (x:Lane[]) (y:Lane[]) =
        let n = x.Length
        let a = gather x
        let b = gather y
        components (value (fun v -> Instr.Bin(v,floats n,op,a,b))) n
    let negate (x:Lane[]) =
        let n = x.Length
        if Array.forall isConstant x then
            x |> Array.map (function Lane.Constant c -> Lane.Constant (-c) | lane -> lane)
        else
            let a = gather x
            components (value (fun v -> Instr.Un(v,floats n,UnOp.Neg,a))) n

    // --- declarations ---
    let property (s:Scanner) =
        charge 2u
        s.Space()
        let name = s.Word()
        check (properties.Add name) "duplicate property"
        s.Space()
        match name with
        | "NEXT_SHADER" when vertex -> check (s.Word() = "FRAG") "unsupported next shader stage"
        // With a single color target both values mean the same.
        | "FS_COLOR0_WRITES_ALL_CBUFS" when not vertex -> s.Nat(1) |> ignore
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
        | "COLOR" when not vertex && file = File.Out && index = 0 -> 0
        | "GENERIC" when (vertex || file = File.In) && index < 8 -> index
        | "COLOR" when (vertex || file = File.In) && index < 2 -> 8+index
        | _ -> reject "unsupported semantic"
    /// Add the slots of a SAMP or SVIEW declaration to `declared`.
    let declareSlots (s:Scanner) (declared:uint32 ref) =
        let struct(first,last) = scanRange s lastSlot
        let slots = ((1u <<< (last-first+1)) - 1u) <<< first
        check (declared.Value &&& slots = 0u) "duplicate sampler or sampler view declaration"
        declared.Value <- declared.Value ||| slots
    /// CONST[i] and CONST[0][i] are the same register, but the latter has a dimension token.
    let constantDimension (s:Scanner) = if s.TryZeroDimension() then charge 1u
    let declareConstants (s:Scanner) =
        constantDimension s
        let struct(first,last) = scanRange s (lastIndex File.Const)
        check (s.Mask().Length = 4) "partial register declaration"
        for i in first..last do
            check (not declaredConstants[i]) "duplicate register declaration"
            declaredConstants[i] <- true
    let declareRegister (s:Scanner) file =
        check (file <> File.Imm) "immediates are not declared with DCL"
        let struct(first,last) = scanRange s (lastIndex file)
        let mask = s.Mask()
        let varying = (file = File.Out || (file = File.In && not vertex))
        check (not varying || first = last) "register range with a semantic"
        // Only the interface between the stages can be partial, which excludes POSITION below.
        let interstage = (file = (if vertex then File.Out else File.In))
        check (mask.Length = 4 || interstage) "partial register declaration"
        for i in first..last do
            let lanes = Array.create 4 Lane.Undeclared
            for lane in mask do lanes[lane] <- Lane.Unwritten
            check (registers.TryAdd(struct(file,i),lanes)) "duplicate register declaration"
        /// Load the declared lanes, which are packed in increasing order.
        let load register location name =
            check (inputs.TrueForAll(fun d -> d.Index <> location)) "duplicate input semantic"
            let width = mask.Length
            inputs.Add { Index=location; Ty=floats width; Name=name }
            let v = value (fun v -> Instr.LoadInput(v,floats width,location))
            let lanes = registers[struct(file,register)]
            mask |> Array.iteri (fun channel lane -> lanes[lane] <- Lane.Component(v,width,channel))
        match file with
        | File.In when vertex -> for i in first..last do load i i ("ATTRIBUTE" + string i)
        | File.In ->
            let location = semantic s file
            charge 1u // interpolation
            s.Comma()
            check (s.Word() = "PERSPECTIVE") "unsupported interpolation"
            load first location (varyingName location mask)
        | File.Out ->
            let location = semantic s file
            check (mask.Length = 4 || location <> positionLocation) "partial position declaration"
            check (not (outputs.ContainsKey location)) "duplicate output semantic"
            outputs.Add(location,first)
        | _ -> if s.More() then check (s.Word() = "LOCAL") "unsupported temporary qualifier"
    let declare (s:Scanner) =
        charge 2u // declaration and range
        s.Space()
        match s.Word() with
        | "SAMP" -> declareSlots s samplers
        | "SVIEW" ->
            charge 1u // target and return types
            declareSlots s views
            scan2D s
            s.Comma()
            check (s.Word() = "FLOAT") "unsupported texture return type"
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
        // Registers are untyped: Mesa also dumps float immediates as UINT32 bits.
        let bits =
            match s.Word() with
            | "FLT32" -> false
            | "UINT32" -> true
            | _ -> reject "unsupported immediate type"
        s.Skip()
        s.Expect('{')
        let lanes = Array.create 4 Lane.Unwritten
        for i in 0..3 do
            if i > 0 then s.Comma() else s.Skip()
            lanes[i] <- Lane.Constant(if bits then s.FloatBits() else s.Float())
        s.Skip()
        s.Expect('}')
        s.Done()
        registers.Add(struct(File.Imm,index),lanes)

    // --- instructions ---
    /// A source or destination operand: one word, including its modifiers.
    let register (s:Scanner) =
        charge 1u
        let file = fileOf (s.Word())
        if file = File.Const then constantDimension s
        s.Expect('[')
        let index = s.Nat(lastIndex file)
        s.Expect(']')
        match registers.TryGetValue(struct(file,index)) with
        | true,lanes -> struct(file,lanes)
        | _ when file = File.Const && declaredConstants[index] ->
            let offset = value (fun v -> Instr.Const(v,Scalar I32,CI32(index*16)))
            let lanes = components (value (fun v -> Instr.LoadUniformOffset(v,float4,0,constantBinding,offset))) 4
            registers.Add(struct(file,index),lanes)
            constantBytes.Value <- max constantBytes.Value ((index+1)*16)
            struct(file,lanes)
        | _ -> reject "undeclared register"
    /// The components selected for each written lane, copied out of the register.
    let source (s:Scanner) (mask:int[]) : Lane[] =
        s.Comma()
        let negated = s.Try('-')
        let struct(_,lanes) = register s
        let swizzle = s.Swizzle()
        let x = mask |> Array.map (fun i -> lanes[swizzle[i]])
        check (x |> Array.forall (fun lane -> lane <> Lane.Undeclared && lane <> Lane.Unwritten)) "read of an undeclared or unwritten component"
        if negated then negate x else x
    /// All four lanes of a texel, sampled at the xy of the swizzled source.
    let sample (s:Scanner) : Lane[] =
        charge 2u // texture token and sampler operand
        let coordinates = source s [|0;1|]
        s.Comma()
        check (s.Word() = "SAMP") "expected a sampler"
        s.Expect('[')
        let slot = s.Nat(lastSlot)
        s.Expect(']')
        scan2D s
        // SAMP and SVIEW declare the same slots, as checked before any instruction.
        check (samplers.Value &&& (1u <<< slot) <> 0u) "undeclared sampler"
        sampled.Value <- sampled.Value ||| (1u <<< slot)
        let uv = gather coordinates
        components (value (fun v -> Instr.SampleTexture(v,float4,textureBase+slot,uv))) 4
    let instruction (s:Scanner) opcode =
        s.Space()
        let struct(file,target) = register s
        check (file = File.Out || file = File.Temp) "register file is not writable"
        let mask = s.Mask()
        check (mask |> Array.forall (fun lane -> target[lane] <> Lane.Undeclared)) "write to an undeclared component"
        let result =
            match opcode with
            | "MOV" -> source s mask
            | "ADD" | "MUL" ->
                let x = source s mask
                let y = source s mask
                bin (if opcode = "ADD" then BinOp.Add else BinOp.Mul) x y
            | "MAD" ->
                let x = source s mask
                let y = source s mask
                let z = source s mask
                bin BinOp.Add (bin BinOp.Mul x y) z
            | "TEX" ->
                let texel = sample s
                mask |> Array.map (fun i -> texel[i])
            | _ -> reject "unsupported instruction"
        s.Done()
        // Every source is read by now, so MOV TEMP[0].xy, TEMP[0].yxzw swaps.
        mask |> Array.iteri (fun i lane -> target[lane] <- result[i])

    // --- program: properties, declarations mixed with immediates, instructions, END ---
    let lines = text.Split('\n')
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

    // --- outputs ---
    check (outputs.ContainsKey(if vertex then positionLocation else 0)) "missing position or color output"
    let results = ResizeArray<OutputDecl>()
    for KeyValue(location,index) in outputs do
        let lanes = registers[struct(File.Out,index)]
        check (not (Array.contains Lane.Unwritten lanes)) "output is not completely written"
        if location = positionLocation then
            // GL clips z to -w..w, the IR to 0..w.
            let x = scalar lanes[0]
            let y = scalar (if flipY then (negate [|lanes[1]|])[0] else lanes[1])
            let w = scalar lanes[3]
            let sum = bin BinOp.Add [|lanes[2]|] [|Lane.Component(w,1,0)|]
            let z = gather (bin BinOp.Mul sum [|Lane.Constant 0.5f|])
            let position = value (fun v -> Instr.Compose(v,float4,[x;y;z;w]))
            builder.Emit(Instr.StoreBuiltin(Builtin.Position,position))
        else
            // Undeclared lanes are never written, so the rest are the declared mask.
            let mask = allLanes |> Array.filter (fun lane -> lanes[lane] <> Lane.Undeclared)
            results.Add { Index=location; Ty=floats mask.Length; Name=(if vertex then varyingName location mask else "COLOR0") }
            builder.Emit(Instr.StoreOutput(location,gather (mask |> Array.map (fun lane -> lanes[lane]))))

    let textures : TextureDecl list =
        [ if sampled.Value <> 0u then
            for slot in 0..lastSlot do
                if sampled.Value &&& (1u <<< slot) <> 0u then
                    { Binding=textureBase+slot; Name="SAMP" + string slot } ]
    let uniforms : UniformDecl list =
        if constantBytes.Value > 0 then [{ Set=0; Binding=constantBinding; Ty=float4; Name="CONST" }] else []
    let kernel =
        { Name="main"; Stage=stage; Inputs=List.ofSeq inputs; Outputs=List.ofSeq results
          Uniforms=uniforms; Buffers=[]; Textures=textures; Body=builder.Take(); NextId=builder.NextId; SharedBytes=0 }
    struct(kernel,constantBytes.Value)

let private translateWithLayout stage flipY capacity text : Result<struct(Kernel*int),string> =
    try
        let struct(kernel,constantBytes) = lower stage flipY capacity text
        Validate.kernel kernel |> Result.map (fun () -> struct(kernel,constantBytes))
    with InvalidShader reason -> Error ("TGSI: " + reason)

let private translate stage flipY capacity text : Result<Kernel,string> =
    translateWithLayout stage flipY capacity text |> Result.map (fun (struct(kernel,_)) -> kernel)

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
/// binding (set 0; 16 for fragment, 17 for vertex): 16 for each vec4 up to the highest
/// one read, or 0 if none is.
let readCountedWithLayout (stage:Stage) (tokenCount:uint32) (text:string) : Result<struct (Kernel * int),string> =
    translateWithLayout stage false tokenCount text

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
            Validate.kernel specialized |> Result.map (fun () -> specialized)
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
