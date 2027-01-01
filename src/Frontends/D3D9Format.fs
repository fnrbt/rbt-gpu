module internal Gpu.D3D9Format

open System.Collections.Generic
open Gpu.DxbcFormat

// Direct3D 9 shader model 2/3 token stream (d3d9types.h). Unlike DXBC there is
// no container or checksum: a version DWORD, instructions, and an end token.
[<RequireQualifiedAccess>]
type Reg =
    | Temp | Input | Const | Address | Texture | RastOut | AttrOut | TexOut
    | ConstInt | ConstBool | ColorOut | DepthOut | Sampler | Loop | Misc | Predicate

[<Struct>]
type Dest = { File:Reg; Index:int; Mask:int; Saturate:bool }

[<Struct>]
type Source = {
    File:Reg; Index:int; Swizzle:int; Modifier:int
    /// Address register component (or aL) added to Index.
    Relative:struct(Reg*int) voption
} with
    member x.Channel lane = (x.Swizzle >>> (2*lane)) &&& 3
    member x.Replicate = x.Swizzle = (x.Swizzle &&& 3)*0x55

/// D3DSPSM values which are legal in shader models 2 and 3.
module Modifier =
    let [<Literal>] Plain = 0
    let [<Literal>] Neg = 1
    let [<Literal>] Abs = 11
    let [<Literal>] AbsNeg = 12
    let [<Literal>] Not = 13

let [<Literal>] EndOpcode = 0xffff
/// Instruction token flag: a predicate source follows the destination.
let [<Literal>] PredicatedFlag = 0x10000000u

let constantCount pixel major = if not pixel then 256 elif major = 3 then 224 else 32

// Bits 0-10 hold the register number. The type is split between bits 28-30
// (low part) and 11-12 (high part). Its meaning and range depend on the profile.
let private register pixel major minor token =
    check (token >= 0x80000000u && token &&& 0xc000u = 0u) "invalid parameter token"
    let index = bits 0 2047 token
    let sm3 = major = 3
    let sm2x = major = 2 && minor >= 1
    let ext = sm3 || sm2x
    let flow = ext || not pixel
    let file,count =
        match bits 28 7 token ||| (bits 11 3 token <<< 3) with
        | 0 -> Reg.Temp,(if ext then 32 else 12)
        | 1 -> Reg.Input,(if not pixel then 16 elif sm3 then 10 else 2)
        | 2 -> Reg.Const,(if pixel && sm2x then 224 else constantCount pixel major)
        | 3 when not pixel -> Reg.Address,1
        | 3 when not sm3 -> Reg.Texture,8
        | 4 when not pixel && not sm3 -> Reg.RastOut,3
        | 5 when not pixel && not sm3 -> Reg.AttrOut,2
        | 6 when not pixel -> Reg.TexOut,(if sm3 then 12 else 8)
        | 7 when flow -> Reg.ConstInt,16
        | 8 when pixel -> Reg.ColorOut,4
        | 9 when pixel -> Reg.DepthOut,1
        | 10 when pixel -> Reg.Sampler,16
        | 10 when sm3 -> Reg.Sampler,4
        | 14 when flow -> Reg.ConstBool,16
        | 15 when flow -> Reg.Loop,1
        | 17 when pixel && sm3 -> Reg.Misc,2
        | 19 when ext -> Reg.Predicate,1
        | _ -> reject "unsupported register type for this profile"
    check (index < count) "register index out of range"
    struct(file,index)

// Each instruction has an independent read limit, so a missing operand cannot
// consume the following instruction.
type Cursor(bytes:byte[],pixel:bool,major:int,minor:int) =
    let mutable pos = 4
    let mutable limit = 4
    /// Start of each comment run to the instruction after it, once revisiting.
    let mutable comments : Dictionary<int,int> voption = ValueNone
    /// Position of the next instruction, once the current one is done.
    member _.Position = pos
    /// Continue at an instruction boundary returned by Position.
    member _.Seek position =
        pos <- position
        limit <- position
    /// Ignore the remaining operands of the current instruction.
    member _.Skip() = pos <- limit
    /// Instructions from here on may be read repeatedly. Comments do not count
    /// towards the instruction limit, so each run may only be walked once.
    member _.Revisit() = comments <- ValueSome(Dictionary<int,int>())
    /// Advance over comments to the next instruction (or the end token).
    member _.Opcode() =
        check (pos = limit) "invalid instruction length"
        let next () =
            check (pos < bytes.Length) "missing end token"
            let token = word bytes pos
            pos <- pos+4
            token
        let start = pos
        let mutable token = next()
        if token &&& 0xffffu = 0xfffeu then
            match comments with
            | ValueSome known when known.ContainsKey start ->
                pos <- known[start]
                token <- next()
            | _ ->
                while token &&& 0xffffu = 0xfffeu do
                    check (token < 0x80000000u) "invalid comment token"
                    let size = 4*bits 16 0x7fff token
                    check (size <= bytes.Length-pos) "truncated comment"
                    pos <- pos+size
                    token <- next()
                match comments with
                | ValueSome known -> known.Add(start,pos-4)
                | ValueNone -> ()
        if bits 0 0xffff token = EndOpcode then
            check (token = 0xffffu && pos = bytes.Length) "invalid end token or trailing data"
            limit <- pos
        else
            let flags = token &&& 0xf0000000u
            check (flags = 0u || ((major = 3 || (major = 2 && minor >= 1)) && flags = PredicatedFlag)) "unsupported predication, co-issue or reserved instruction flags"
            let size = 4*bits 24 15 token
            check (size <= bytes.Length-pos) "invalid instruction extent"
            limit <- pos+size
        token
    member _.Done() = check (pos = limit) "unexpected trailing instruction words"
    member _.Read() =
        check (pos < limit) "truncated instruction operand"
        let v = word bytes pos
        pos <- pos+4
        v
    /// Label operand of call, callnz and label: l# without modifier or swizzle.
    member this.Label() : int =
        let token = this.Read()
        check (token &&& 0xfffff800u = 0xa0e41000u) "expected label"
        let index = bits 0 2047 token
        check (major = 3 || index < 16) "label index out of range"
        index
    member this.Dest() : Dest =
        let token = this.Read()
        let struct(file,index) = register pixel major minor token
        check (token &&& 0x0f002000u = 0u) "unsupported destination shift or relative address"
        // 1 = saturate, 2 = partial precision (only a hint), 4 = centroid.
        let modifier,mask = bits 20 15 token,bits 16 15 token
        check (modifier <= 3) "unsupported centroid or destination modifier"
        check (modifier = 0 || file <> Reg.Predicate) "predicate destination cannot have a modifier"
        let saturate = modifier &&& 1 <> 0
        check (not saturate || pixel || major = 3 || minor > 0) "saturate is not available in vs_2_0"
        check (mask <> 0) "empty write mask"
        { File=file; Index=index; Mask=mask; Saturate=saturate }
    member this.Source() : Source =
        let token = this.Read()
        let struct(file,index) = register pixel major minor token
        let modifier = bits 24 15 token
        let boolean = (file = Reg.ConstBool || file = Reg.Predicate)
        let valid =
            match modifier with
            | Modifier.Plain -> true
            | Modifier.Neg -> not boolean
            | Modifier.Abs | Modifier.AbsNeg -> (major = 3 || (major = 2 && minor >= 1)) && not boolean
            | Modifier.Not -> boolean
            | _ -> false
        check valid "unsupported source modifier"
        let relative =
            if token &&& 0x2000u = 0u then ValueNone else
            check (file = Reg.Const && not pixel) "relative addressing is only supported for vertex constants"
            let address = this.Read()
            let struct(source,_) = register pixel major minor address
            check (address &&& 0x0f002000u = 0u) "invalid relative address operand"
            let swizzle = bits 16 255 address
            match source with
            | Reg.Address ->
                check (swizzle = (swizzle &&& 3)*0x55) "relative address requires a single component"
                ValueSome(struct(source,swizzle &&& 3))
            | Reg.Loop -> ValueSome(struct(source,0))
            | _ -> reject "invalid relative address register"
        { File=file; Index=index; Swizzle=bits 16 255 token; Modifier=modifier; Relative=relative }
