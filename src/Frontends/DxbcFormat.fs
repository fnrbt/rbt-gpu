module internal Gpu.DxbcFormat

open System
open System.Buffers.Binary
open System.Collections.Generic
open Gpu.Ir

exception InvalidShader of string
let reject message = raise (InvalidShader message)
let check condition message = if not condition then reject message
let bits shift mask (word:uint32) = int (word >>> shift) &&& mask
let word (bytes:byte[]) offset = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset,4))

// Signature records are indexed by register components, not by declaration order.
// The second mask is read for inputs and never-written for outputs.
type Semantic = {
    Name:string; Index:int; SystemValue:int; Kind:ScalarTy; Register:int; Mask:int; Usage:int
}

// SV_Depth is written through its own register file, not a numbered output.
let depthRegister = -1

let private signature (bytes:byte[]) start size (tag:string) =
    let get offset = int (word bytes (start+offset))
    let extended = tag = "ISG1" || tag = "OSG1"
    let stream = extended || tag = "OSG5"
    let stride = if extended then 32 elif stream then 28 else 24
    check (size >= 8) "truncated signature"
    let count,first = get 0,get 4
    check (first = 8 && count >= 0 && count <= 128 && count <= (size-first)/stride) "invalid signature table"
    let occupied = Array.zeroCreate<int> 32
    let names = HashSet<struct(string*int)>()
    [for i in 0 .. count-1 do
        let entry = first+i*stride
        if stream then check (get entry = 0) "unsupported signature stream"
        let p = if stream then entry+4 else entry
        if extended then check (get (p+24) = 0) "unsupported signature precision"
        let n = get p
        check (n >= first+count*stride && n < size) "invalid semantic name offset"
        let mutable stop = n
        while stop < size && bytes[start+stop] <> 0uy do
            check (bytes[start+stop] >= 33uy && bytes[start+stop] < 127uy && stop-n < 255) "invalid semantic name"
            stop <- stop+1
        check (stop > n && stop < size) "missing semantic name or terminator"
        let name = Text.Encoding.ASCII.GetString(bytes,start+n,stop-n)
        let index,systemValue = get (p+4),get (p+8)
        check (index >= 0 && names.Add(struct(name.ToUpperInvariant(),index))) "invalid or duplicate semantic"
        let kind = match get (p+12) with 1 -> U32 | 2 -> I32 | 3 -> F32 | _ -> reject "invalid signature component type"
        let reg,flags = get (p+16),get (p+20)
        let mask = flags &&& 15
        check (flags &&& ~~~0xf0f = 0 && mask <> 0) "invalid signature mask"
        if reg = depthRegister then
            // FXC leaves the system value zero here; D3D_NAME_DEPTH is 65.
            check (tag.StartsWith("OSG",StringComparison.Ordinal) && name.Equals("SV_Depth",StringComparison.OrdinalIgnoreCase) &&
                   index = 0 && kind = F32 && mask = 1 && (systemValue = 0 || systemValue = 65)) "unsupported signature register"
        else
            check (reg >= 0 && reg < 32) "invalid signature register"
            check (occupied[reg] &&& mask = 0) "overlapping signature components"
            occupied[reg] <- occupied[reg] ||| mask
        yield { Name=name; Index=index; SystemValue=systemValue; Kind=kind; Register=reg; Mask=mask; Usage=flags >>> 8 }]

// Validate every chunk's extent before inspecting its contents. Debug/reflection
// data and the compiler's checksum are not trusted as validation of executable code.
let container (bytes:byte[]) =
    check (not (isNull bytes) && bytes.Length >= 32 && word bytes 0 = 0x43425844u) "missing DXBC header"
    let get offset = int (word bytes offset)
    check (get 20 = 1 && get 24 = bytes.Length) "invalid DXBC version or size"
    let count = get 28
    check (count > 0 && count <= 1024 && count <= (bytes.Length-32)/4) "invalid chunk count"
    let offsets = Array.init count (fun i -> get (32+4*i))
    Array.sortInPlace offsets
    let mutable limit = 32+4*count
    let mutable inputs,outputs,code = None,None,None
    for p in offsets do
        check (p >= limit && p%4 = 0 && p <= bytes.Length-8) "overlapping or invalid chunk offset"
        let size = get (p+4)
        check (size >= 0 && size <= bytes.Length-p-8) "invalid chunk size"
        limit <- p+8+size
        match Text.Encoding.ASCII.GetString(bytes,p,4) with
        | "ISGN" | "ISG1" as tag ->
            check inputs.IsNone "duplicate input signature"
            inputs <- Some (signature bytes (p+8) size tag)
        | "OSGN" | "OSG5" | "OSG1" as tag ->
            check outputs.IsNone "duplicate output signature"
            outputs <- Some (signature bytes (p+8) size tag)
        | "SHDR" | "SHEX" ->
            check (code.IsNone && size >= 12 && size%4 = 0 && get (p+12) = size/4) "duplicate or invalid shader code"
            code <- Some (p+8,limit)
        | "DXIL" -> reject "DXIL is not tokenized DXBC"
        | _ -> ()
    match code with
    | Some (start,finish) -> start,finish,defaultArg inputs [],defaultArg outputs []
    | None -> reject "missing SHDR/SHEX chunk"

// D3D10_SB_OPERAND_TOKENIZED_PROGRAM_FORMAT: indices are immediate DWORDs,
// except that a constant buffer row may add one temp or input component.
// Other relative registers, precisions and chained modifiers need different IR.
type Register = Temp | Input | Output | Imm | Sampler | Resource | Constant | Null | Uav | Thread | Group | Local | Flat | Depth

[<Struct>]
type Operand = {
    File:Register; Index:int; Row:int; Token:uint32; Modifier:int; Literal:int
    /// Register component added (modulo 2^32) to Row.
    Relative:struct(Register*int*int) voption
} with
    member x.Width = bits 0 3 x.Token
    member x.Mode = bits 2 3 x.Token
    member x.Mask = bits 4 15 x.Token
    member x.Plain = x.Token &&& 0xfffu = 0u && x.Modifier = 0
    member x.Destination = x.Token &&& 0xf0fu = 2u && x.Mask <> 0 && x.Modifier = 0
    member x.Channel lane =
        match x.Width,x.Mode with
        | 1,0 -> 0
        | 2,1 -> bits (4+2*lane) 3 x.Token
        | 2,2 -> bits 4 3 x.Token
        | _ -> reject "expected source swizzle or component selection"

// Each instruction has an independent read limit so missing operands cannot
// consume the following instruction. Literal vectors stay in the bytecode.
type Cursor(bytes:byte[],start:int,finish:int,model:int) =
    let mutable pos = start
    let mutable limit = start
    // SM5.1 IDs are local to each register file, not device binding numbers.
    let ranges = if model = 0x51 then Dictionary<struct(Register*int),struct(int*int)>() else null
    member _.Position = pos
    member _.Opcode() =
        check (pos = limit && pos < finish) "invalid instruction length"
        let token = word bytes pos
        let length = bits 24 127 token * 4
        check (length > 0 && length <= finish-pos) "invalid instruction extent"
        limit <- pos+length
        pos <- pos+4
        token
    member _.Done() = check (pos = limit) "unexpected trailing instruction words"
    member _.Read() =
        check (pos < limit) "truncated instruction operand"
        let v = word bytes pos
        pos <- pos+4
        v
    member private this.ReadOperand(declaration:bool) =
        let token = this.Read()
        let file,legacyDims =
            match bits 12 255 token with
            | 0 -> Temp,1 | 1 -> Input,1 | 2 -> Output,1 | 4 -> Imm,0
            | 6 -> Sampler,1 | 7 -> Resource,1 | 8 -> Constant,2 | 12 -> Depth,0 | 13 -> Null,0
            | 30 -> Uav,1 | 32 -> Thread,0 | 33 -> Group,0 | 34 -> Local,0 | 36 -> Flat,0
            | _ -> reject "unsupported register file"
        let descriptor = match file with Sampler | Resource | Constant | Uav -> true | _ -> false
        check (not declaration || (descriptor && token < 0x80000000u)) "invalid descriptor declaration"
        let ranged = model = 0x51 && descriptor
        let dims = if not ranged then legacyDims elif declaration then 3 else legacyDims+1
        // Index representations: 0 = immediate, 2 = relative, 3 = immediate + relative.
        let rowShift = 19+3*dims
        let relative = if file = Constant && not declaration then bits rowShift 7 token else 0
        check (relative = 0 || relative = 2 || relative = 3) "unsupported register address representation"
        check (bits 20 3 token = dims && token &&& 0x7fc00000u = (uint32 relative <<< rowShift)) "invalid or relative register address"
        let modifier =
            if token < 0x80000000u then 0 else
            let ext = this.Read()
            check (ext &&& ~~~0xc0u = 1u) "unsupported operand extension"
            bits 6 3 ext
        // DCL: id, lower, upper (inclusive). Uses: id, absolute slot[, CB row].
        let id = if ranged then int (this.Read()) else 0
        let index = if legacyDims > 0 then int (this.Read()) else 0
        let row = if relative <> 2 && (legacyDims > 1 || (ranged && declaration)) then int (this.Read()) else 0
        // A relative base wraps like the address itself, e.g. cb0[r0.x - 1].
        check (id >= 0 && index >= 0 && (row >= 0 || relative <> 0)) "invalid register index or unsupported unbounded range"
        let address =
            if relative = 0 then ValueNone else
            // Exactly r#.c or v#.c: this excludes modifiers and any deeper nesting.
            let nested = this.Read()
            check (nested &&& ~~~0x1030u = 0x0010000au) "unsupported relative address operand"
            let register = int (this.Read())
            check (register >= 0) "invalid relative address register"
            ValueSome(struct((if nested &&& 0x1000u = 0u then Temp else Input),register,bits 4 3 nested))
        if ranged then
            let key = struct(file,id)
            if declaration then
                check (index <= row && ranges.TryAdd(key,struct(index,row))) "reversed or duplicate descriptor range"
            else
                match ranges.TryGetValue key with
                | true,struct(first,last) when index >= first && index <= last -> ()
                | _ -> reject "undeclared descriptor ID or slot outside its range"
        let literal = pos
        let width,mode = bits 0 3 token,bits 2 3 token
        check (match width,mode with
               | (0 | 1),0 -> token &&& 0xff0u = 0u
               | 2,0 -> token &&& 0xf00u = 0u
               | 2,1 -> true
               | 2,2 -> token &&& 0xfc0u = 0u
               | _ -> false) "invalid operand components"
        if file = Imm then
            check ((width = 1 || width = 2) && token &&& 0xffcu = 0u) "invalid literal"
            let length = if width = 1 then 4 else 16
            check (length <= limit-pos) "truncated literal"
            pos <- pos+length
        if file = Depth then check (token &&& 0xfffu = 1u && modifier = 0) "invalid depth operand"
        // FXC emits identity-swizzled SM5.1 descriptors even for samplers.
        // Normalize those to the plain declaration form used by the IR reader,
        // and the scalar oDepth operand to an ordinary .x write mask.
        let token =
            if file = Depth then (token &&& ~~~0xfffu) ||| 0x12u
            elif declaration && ranged && file <> Constant && token &&& 0xfffu = 0xe46u then token &&& ~~~0xfffu
            else token
        { File=file; Index=index; Row=row; Token=token; Modifier=modifier; Literal=literal; Relative=address }
    member this.Operand() = this.ReadOperand(false)
    member this.Declaration() = this.ReadOperand(true)
    member this.ConstantRows(r:Operand) =
        check (r.Token &&& 0x80000fffu = 0xe46u) "invalid constant buffer declaration"
        if model = 0x51 then int (this.Read()) else r.Row
    member this.Bindings(r:Operand) =
        // Space follows any view-specific return type, stride, or CB size.
        // The device ABI has only space 0, with disjoint fixed slot windows.
        let last =
            if model <> 0x51 then r.Index else
            check (this.Read() = 0u) "unsupported nonzero register space"
            r.Row
        let count =
            match r.File with
            | Uav -> 8 | Resource -> 128 | Sampler -> 16 | Constant -> 14
            | _ -> reject "invalid descriptor file"
        check (last < count) "descriptor range exceeds binding window"
        seq { r.Index .. last }
