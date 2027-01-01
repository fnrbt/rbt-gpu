module Gpu.D3D9Reader

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.DxbcFormat
open Gpu.DxbcAlu
open Gpu.D3D9Format
open Gpu.D3D9Alu

// Bindings in set 0. Pixel textures and samplers use the DXBC reader's windows;
// the float constant file is one packed float4 array per stage. Vertex samplers
// have their own windows, because vertex s0 and pixel s0 are independent.
let textureBinding sampler = 8 + sampler
let samplerBinding sampler = 136 + sampler
let vertexConstantBinding = 152
let pixelConstantBinding = 153
let vertexTextureBinding sampler = 24 + sampler
let vertexSamplerBinding sampler = 154 + sampler

// Slots connecting vertex outputs to pixel inputs. Vertex shader inputs use
// the v# number and pixel shader outputs the oC# number instead.
let texcoordSlot index = index
let colorSlot index = 8 + index
let private fogSlot = 10
/// Raw depth (z,0,0,1) for table fog. Unlike FOG0 it is never clamped.
let private fogDepthSlot = 11

/// Fixed-function fog appended to a ps_2_0 shader: the source of its factor.
/// The fog color is c32.rgb, just past the constants a ps_2_0 shader can name.
/// Table fog takes z from FOGDEPTH.x (see decodeFogVertex) and its parameters
/// from c33: x = start, y = end, z = density. All factors are saturated.
[<RequireQualifiedAccess>]
type PixelFog =
    /// Factor 0: the fog color replaces oC0.rgb.
    | Zero
    /// COLOR1.w
    | SpecularAlpha
    /// FOG0.x, already clamped per vertex.
    | VertexFog
    /// (end-z)/(end-start), or 0 for every z if start = end.
    | Linear
    /// exp(-density*z)
    | Exp
    /// exp(-(density*z)^2)
    | Exp2

let private fogColorOffset = 16*32
let private fogParameterOffset = 16*33
let private positionSlot = -1
let private depthSlot = -2
let private float4 = Vec(F32,4)

let private usageNames =
    [|"POSITION";"BLENDWEIGHT";"BLENDINDICES";"NORMAL";"PSIZE";"TEXCOORD";"TANGENT"
      "BINORMAL";"TESSFACTOR";"POSITIONT";"COLOR";"FOG";"DEPTH";"SAMPLE"|]

let private varyingSlot usage index =
    match usage with
    | 5 when index < 8 -> texcoordSlot index
    | 10 when index < 2 -> colorSlot index
    | _ -> reject "unsupported varying semantic (expected TEXCOORD0-7 or COLOR0-1)"

let private varyingName slot =
    if slot = fogSlot then "FOG0"
    elif slot = fogDepthSlot then "FOGDEPTH"
    elif slot < 8 then "TEXCOORD" + string slot
    else "COLOR" + string (slot-8)

// None means the edge is unreachable. A register component is readable after a
// join only if every edge that can reach it has written the component.
let private join (a:Set<int> option) (b:Set<int> option) =
    match a,b with
    | Some x,Some y -> Some (Set.intersect x y)
    | None,x | x,None -> x

let private lower (fog:PixelFog voption) fogDepth (bytes:byte[]) : Kernel =
    check (not (isNull bytes) && bytes.Length >= 8 && bytes.Length%4 = 0) "truncated or misaligned shader"
    let pixel,major,minor =
        match word bytes 0 with
        | 0xfffe0200u -> false,2,0
        | 0xfffe0201u -> false,2,1
        | 0xfffe0300u -> false,3,0
        | 0xffff0200u -> true,2,0
        | 0xffff0201u -> true,2,1
        | 0xffff0300u -> true,3,0
        | _ -> reject "expected vs_2_0, vs_2_x, ps_2_0, ps_2_x, vs_3_0 or ps_3_0"
    let sm3 = (major = 3)
    let sm2x = (major = 2 && minor >= 1)
    let ext = sm3 || sm2x
    check (fog.IsNone || (pixel && not sm3)) "pixel fog requires ps_2_0/ps_2_x"
    check (not (fogDepth && pixel)) "fog depth requires a vertex shader"
    let cursor = Cursor(bytes,pixel,major,minor)
    let e = Emitter()
    let inputs,results,textures = ResizeArray<InputDecl>(),ResizeArray<OutputDecl>(),ResizeArray<TextureDecl>()
    let floats,ints,bools = Dictionary<int,float32[]>(),Dictionary<int,int[]>(),Dictionary<int,bool>()
    let samplers,inputSlots = HashSet<int>(),HashSet<int>()
    /// Bit s# is set for each declared cube sampler, and for each not sampled yet.
    let mutable cubes,unusedCubes = 0,0
    let vertexSemantics,declared = HashSet<struct(int*int)>(),HashSet<struct(Reg*int)>()
    /// Output slot to its register and the components which have to be written.
    /// In vs_3_0 several slots can share a register, with disjoint components.
    let outputs = Dictionary<int,struct(Reg*int*int)>()
    /// All declared components of each vs_3_0 output register.
    let outputMasks = Array.zeroCreate<int> 12
    let written = HashSet<struct(Reg*int*int)>()
    let mutable usesConstants = false
    let mutable executing = false

    // Straight-line code and immutable inputs stay in SSA. The first branch or
    // loop spills the written components to function locals, allocated up front.
    let registers = Dictionary<struct(Reg*int*int),Value>()
    let locals = Dictionary<struct(Reg*int*int),int>()
    let prologue = ResizeArray<Instr>()
    let mutable promoted = false
    let mutable defined : Set<int> option = Some Set.empty
    let readOnly file = (file = Reg.Input || file = Reg.Texture || file = Reg.Misc)
    let store key (x:Value) =
        let id =
            match locals.TryGetValue key with
            | true,id -> id
            | _ ->
                let id = e.Fresh()
                locals.Add(key,id)
                prologue.Add(Instr.AllocLocal(id,Scalar x.Kind))
                id
        e.Add(Instr.StoreLocal(id,x.Id))
        defined <- defined |> Option.map (Set.add id)
    let promote () =
        if not promoted then
            promoted <- true
            for KeyValue(key,x) in registers do
                let struct(file,_,_) = key
                if not (readOnly file) then store key x
    // The predicate register holds Bool components, all others F32.
    let get file index lane : Value =
        let key = struct(file,index,lane)
        if promoted && not (readOnly file) then
            match locals.TryGetValue key with
            | true,id when Set.contains id defined.Value ->
                let kind = if file = Reg.Predicate then Bool else F32
                e.Value(kind,fun v -> Instr.LoadLocal(v,Scalar kind,id))
            | _ -> reject "register component not written on all paths"
        else
            match registers.TryGetValue key with
            | true,x -> x
            | _ -> reject "undeclared or unwritten register component"

    // --- predication ---
    let mutable predicated = false
    /// Predicate operand of the current instruction, set once dest has read it.
    let mutable guard : Source voption = ValueNone
    let condition (s:Source) lane =
        let x = get Reg.Predicate 0 (s.Channel lane)
        if s.Modifier = Modifier.Not then e.Un(UnOp.Not,x) else x
    let predicate () =
        let s : Source = cursor.Source()
        check (s.File = Reg.Predicate && (s.Swizzle = 0xe4 || s.Replicate)) "expected p0 with an identity or replicate swizzle"
        s
    // A predicated write keeps the old component where its predicate is false, so
    // that component must already be readable. Everything else is unconditional:
    // derivatives and texture samples stay in uniform control flow.
    let write (d:Dest) lane (x:Value) =
        let key = struct(d.File,d.Index,lane)
        let x =
            match guard with
            | ValueSome s -> e.Select(condition s lane,x,get d.File d.Index lane)
            | ValueNone -> x
        written.Add key |> ignore
        if promoted then store key x else registers[key] <- x

    // --- constants ---
    let constantBinding = if pixel then pixelConstantBinding else vertexConstantBinding
    let load (offset:Value) =
        usesConstants <- true
        e.Value(F32,fun v -> Instr.LoadUniformOffset(v,Scalar F32,0,constantBinding,offset.Id))
    let loadVec4 (offset:Value) =
        usesConstants <- true
        e.Value(F32,fun v -> Instr.LoadUniformOffset(v,float4,0,constantBinding,offset.Id))
    let vec4Const (a:float32) (b:float32) (c:float32) (d:float32) =
        e.Value(F32,fun v -> Instr.Const(v,float4,CVec [CF32 a; CF32 b; CF32 c; CF32 d]))
    let selectVec4 (cnd:Value) (a:Value) (b:Value) =
        e.Value(F32,fun v -> Instr.Select(v,float4,cnd.Id,a.Id,b.Id))
    let mutable loopCounter : Value voption = ValueNone // aL
    let constCache = Dictionary<int, Value>()
    let mutable constScope : List<int> = List<int>()
    // Per relative operand: resolved vec4 row (range-checked and DEF-shadowed).
    // Kept across straight-line instructions in the same basic block until a0 is written
    // or control flow changes, so position/normal/tangent share the same load.
    let addresses = Dictionary<struct(int*struct(Reg*int)),Value>()
    let relativeRow index (relative:struct(Reg*int)) =
        let key = struct(index,relative)
        match addresses.TryGetValue key with
        | true,x -> x
        | _ ->
            let struct(file,lane) = relative
            let register =
                if file <> Reg.Loop then get file 0 lane else
                match loopCounter with
                | ValueSome x -> x
                | ValueNone -> reject "aL used outside a loop"
            // Test the range in floating point: NaN and huge addresses are then
            // invalid too, and only an in-range row is ever converted.
            let row = if index = 0 then register else e.Add(register,e.Float(float32 index))
            let zero,count = e.Float 0f,e.Float 256f
            let valid = e.Lt(e.Select(e.Ge(row,zero),row,count),count)
            let safe = e.Convert(U32,UnOp.FToU,e.Select(valid,row,zero))
            let offset = e.Mul(safe,e.Uint 16u)
            let data = loadVec4 offset
            let mutable v = selectVec4 valid data (vec4Const 0f 0f 0f 0f)
            for KeyValue(i,values) in floats do
                let hit = e.Eq(row,e.Float(float32 i))
                v <- selectVec4 hit (vec4Const values[0] values[1] values[2] values[3]) v
            addresses.Add(key,v)
            v
    let constant (s:Source) channel =
        match s.Relative with
        | ValueNone ->
            match floats.TryGetValue s.Index with
            | true,values -> e.Float(values[channel])
            | _ ->
                let ckey = s.Index * 4 + channel
                match constCache.TryGetValue ckey with
                | true, v -> v
                | _ ->
                    let v = load (e.Uint(uint32 (16*s.Index + 4*channel)))
                    constCache.[ckey] <- v
                    constScope.Add ckey
                    v
        | ValueSome relative ->
            let v = relativeRow s.Index relative
            e.Extract(v.Id, channel)
    let read (s:Source) lane : Value =
        let channel = s.Channel lane
        let x =
            match s.File with
            | Reg.Temp | Reg.Input | Reg.Texture | Reg.Misc -> get s.File s.Index channel
            | Reg.Const -> constant s channel
            | _ -> reject "register file is not readable here"
        let x = if s.Modifier = Modifier.Abs || s.Modifier = Modifier.AbsNeg then e.Un(UnOp.Abs,x) else x
        if s.Modifier = Modifier.Neg || s.Modifier = Modifier.AbsNeg then e.Un(UnOp.Neg,x) else x

    // --- destinations ---
    let dest () : Dest =
        let d : Dest =
            let d : Dest = cursor.Dest()
            if d.File = Reg.RastOut && d.Index = 1 then
                // oFog is scalar, encoded with either an x or a full mask. Both
                // write x only, so never evaluate (or read) the other lanes.
                check (d.Mask = 1 || d.Mask = 15) "oFog requires an x-only or full write mask"
                { d with Mask=1 }
            else d
        let implicit slot required = Gpu.RbtCompat.dictTryAdd outputs slot (struct(d.File,d.Index,required)) |> ignore
        match d.File with
        | Reg.Temp | Reg.Address -> ()
        | Reg.RastOut when d.Index = 0 -> implicit positionSlot 15
        | Reg.RastOut when d.Index = 1 -> implicit fogSlot 1
        | Reg.RastOut -> reject "oPts is not supported"
        | Reg.AttrOut -> implicit (colorSlot d.Index) 0
        | Reg.TexOut when not sm3 -> implicit (texcoordSlot d.Index) 0
        | Reg.TexOut -> check (d.Mask &&& outputMasks[d.Index] = d.Mask) "undeclared output component"
        | Reg.ColorOut -> implicit d.Index 15
        | Reg.DepthOut -> implicit depthSlot 1
        | _ -> reject "register file is not writable" // includes p0: only setp writes it
        if predicated then guard <- ValueSome(predicate())
        d
    let source () : Source = cursor.Source()
    let alu = lowerAlu e pixel major minor source dest read write

    let textureOf index = if pixel then textureBinding index else vertexTextureBinding index
    let samplerOf index = if pixel then samplerBinding index else vertexSamplerBinding index

    // --- declarations ---
    // Only ps_3_0 can split an input register between semantics. Each semantic
    // stays in the components it was declared with.
    let declareInput (d:Dest) slot name =
        let first = declared.Add(struct(d.File,d.Index))
        check (first || (pixel && sm3)) "duplicate input register declaration"
        check (inputSlots.Add slot) "duplicate input semantic"
        for i in lanes d.Mask do
            check (not (registers.ContainsKey(struct(d.File,d.Index,i)))) "overlapping input declaration"
        inputs.Add { Index=slot; Ty=float4; Name=name }
        let v = e.Value(F32,fun v -> Instr.LoadInput(v,float4,slot))
        for i in lanes d.Mask do registers[struct(d.File,d.Index,i)] <- e.Extract(v.Id,i)
    let declare () =
        let token = cursor.Read()
        let d = cursor.Dest()
        check (token >= 0x80000000u && not d.Saturate) "invalid declaration"
        if d.File = Reg.Sampler then
            let cube = (pixel && token = 0x98000000u)
            check ((cube || token = 0x90000000u) && d.Mask = 15) "only 2D samplers and pixel shader cube samplers are supported"
            check (samplers.Add d.Index) "duplicate sampler declaration"
            if cube then
                cubes <- cubes ||| (1 <<< d.Index)
                unusedCubes <- unusedCubes ||| (1 <<< d.Index)
            textures.Add { Binding=textureOf d.Index; Name="s" + string d.Index }
        else
            check (token &&& 0x7ff0ffe0u = 0u) "invalid declaration usage"
            let usage,index = bits 0 31 token,bits 16 15 token
            // Registers with a fixed meaning carry no usage.
            let plain () = check (token = 0x80000000u) "unexpected usage in declaration"
            match d.File with
            | Reg.Input when not pixel ->
                check (usage < usageNames.Length && usage <> 9 && usage <> 13) "unsupported vertex input usage"
                check (vertexSemantics.Add(struct(usage,index))) "duplicate vertex input semantic"
                declareInput d d.Index (usageNames[usage] + string index)
            | Reg.Input when sm3 ->
                // Only pixel inputs can name FOG0; vs_2_0 writes it through oFog.
                let fog = (usage = 11 && index = 0)
                check (not fog || d.Mask = 1) "fog input requires an x-only mask"
                let slot = if fog then fogSlot else varyingSlot usage index
                declareInput d slot (varyingName slot)
            | Reg.Input | Reg.Texture ->
                plain()
                let slot = if d.File = Reg.Input then colorSlot d.Index else texcoordSlot d.Index
                declareInput d slot (varyingName slot)
            | Reg.TexOut when sm3 ->
                let slot =
                    if fogDepth && (usage = 11 || d.Index = 11) then
                        // o11 is reserved, so compare both raw tokens, hints included.
                        check (token = 0x8000000bu && word bytes (cursor.Position-4) = 0xe001000bu)
                            "fog depth must be declared as dcl_fog0 o11.x, alone in o11"
                        fogDepthSlot
                    elif usage = 0 && index = 0 then positionSlot
                    else varyingSlot usage index
                check (slot <> positionSlot || d.Mask = 15) "position output requires four components"
                check (Gpu.RbtCompat.dictTryAdd outputs slot (struct(d.File,d.Index,d.Mask))) "duplicate output semantic"
                check (outputMasks[d.Index] &&& d.Mask = 0) "overlapping output declaration"
                outputMasks[d.Index] <- outputMasks[d.Index] ||| d.Mask
            | Reg.Misc ->
                plain()
                check (declared.Add(struct(d.File,d.Index))) "duplicate declaration"
                if d.Index = 0 then
                    // vPos is the integer pixel position, without the half-pixel center.
                    check (d.Mask &&& 12 = 0) "vPos has only x and y"
                    let position = e.Value(F32,fun v -> Instr.LoadBuiltin(v,float4,Builtin.FragCoord))
                    for i in lanes d.Mask do
                        registers[struct(d.File,0,i)] <- e.Un(UnOp.Floor,e.Extract(position.Id,i))
                else
                    let front = e.Value(Bool,fun v -> Instr.LoadBuiltin(v,Scalar Bool,Builtin.FrontFacing))
                    // D3D clip-space Y is flipped into device space while pipelines keep FrontFace.CCW
                    // with swapped cull modes, so Builtin.FrontFacing is inverted relative to D3D vFace.
                    let face = e.Select(front,e.Float(-1f),e.Float(1f))
                    for i in 0..3 do registers[struct(d.File,1,i)] <- face
            | _ -> reject "invalid register in declaration"
    let define opcode =
        let d = cursor.Dest()
        let file =
            match opcode with
            | 81 -> Reg.Const
            | 48 -> Reg.ConstInt
            | _ -> Reg.ConstBool
        check (d.File = file && d.Mask = 15 && not d.Saturate) "invalid constant definition"
        let added =
            match opcode with
            | 81 -> Gpu.RbtCompat.dictTryAdd floats d.Index (Array.init 4 (fun _ -> Gpu.RbtCompat.uint32BitsToSingle(cursor.Read())))
            | 48 -> Gpu.RbtCompat.dictTryAdd ints d.Index (Array.init 4 (fun _ -> int (cursor.Read())))
            | _ ->
                let value = cursor.Read()
                check (value <= 1u) "invalid boolean constant"
                Gpu.RbtCompat.dictTryAdd bools d.Index (value = 1u)
        check added "duplicate constant definition"

    // --- textures ---
    /// Isotropic LOD for the (u,v) gradients along x and y, from the base level size.
    let gradientLod texture (ux,vx) (uy,vy) =
        let level = e.Value(I32,fun v -> Instr.Const(v,Scalar I32,CI32 0))
        let size = e.Value(I32,fun v -> Instr.TextureSize(v,Vec(I32,2),texture,level.Id))
        let extent i = e.Convert(F32,UnOp.IToF,e.Value(I32,fun v -> Instr.Extract(v,Scalar I32,size.Id,i)))
        let width,height = extent 0,extent 1
        let squared (u:Value) (v:Value) =
            let x,y = e.Mul(u,width),e.Mul(v,height)
            e.Add(e.Mul(x,x),e.Mul(y,y))
        let rho2 = e.Bin(BinOp.Max,squared ux vx,squared uy vy)
        // The smallest normal number stands in for zero (and NaN). Its LOD is -63,
        // so every legal bias still leaves it magnified.
        let least = e.Float 1.17549435e-38f
        e.Mul(e.Float 0.5f,e.Un(UnOp.Log2,e.Select(e.Ge(rho2,least),rho2,least)))
    /// Plain texld from a cube. The direction is xyz; w is never read.
    let sampleCube opcode control (d:Dest) (coord:Source) (sampler:Source) =
        check (opcode = 66 && control = 0) "cube samplers only support plain texld"
        unusedCubes <- unusedCubes &&& ~~~(1 <<< sampler.Index)
        let direction = e.Compose [for i in 0..2 -> read coord i]
        let texture,state = textureOf sampler.Index,samplerOf sampler.Index
        let texel = e.Value(F32,fun v -> Instr.SampleCubeWithSampler(v,float4,texture,state,direction.Id))
        assign e write d (fun i -> e.Extract(texel.Id,sampler.Channel i))
    /// texld, texldp (control 1), texldb (control 2), texldd (93) and texldl (95).
    let sample depth opcode control =
        check (control = 0 || (opcode = 66 && (control = 1 || (control = 2 && ext)))) "unsupported texture instruction controls"
        check (control <> 2 || depth = 0) "texldb requires uniform control flow"
        let d = dest()
        check (d.File <> Reg.Address) "invalid texture destination"
        let coord,sampler = source(),source()
        check (sampler.File = Reg.Sampler && sampler.Modifier = Modifier.Plain && samplers.Contains sampler.Index) "expected declared sampler"
        if cubes &&& (1 <<< sampler.Index) <> 0 then sampleCube opcode control d coord sampler else
        let x,y = read coord 0,read coord 1
        let uv =
            if control <> 1 then e.Compose [x;y] else
            let w = read coord 3
            e.Compose [e.Bin(BinOp.Div,x,w);e.Bin(BinOp.Div,y,w)]
        let texture,state = textureOf sampler.Index,samplerOf sampler.Index
        let atLod (lod:Value) = e.Value(F32,fun v -> Instr.SampleTextureLodWithSampler(v,float4,texture,state,uv.Id,lod.Id))
        let texel =
            match opcode with
            | 93 ->
                let dx,dy = source(),source()
                let gradient (s:Source) = read s 0,read s 1
                atLod (gradientLod texture (gradient dx) (gradient dy))
            | 95 -> atLod (read coord 3)
            | _ when control = 2 ->
                let dx = e.Value(F32,fun v -> Instr.Dfdx(v,Scalar F32,x.Id)),e.Value(F32,fun v -> Instr.Dfdx(v,Scalar F32,y.Id))
                let dy = e.Value(F32,fun v -> Instr.Dfdy(v,Scalar F32,x.Id)),e.Value(F32,fun v -> Instr.Dfdy(v,Scalar F32,y.Id))
                atLod (e.Add(gradientLod texture dx dy,read coord 3))
            | _ -> e.Value(F32,fun v -> Instr.SampleTextureWithSampler(v,float4,texture,state,uv.Id))
        assign e write d (fun i -> e.Extract(texel.Id,sampler.Channel i))

    // A killed pixel keeps running so that its quad can still take derivatives
    // (including those of texld). IR Discard ends the invocation, so postpone it.
    let mutable killed : int voption = ValueNone
    let texkill () =
        let d = cursor.Dest()
        check ((d.File = Reg.Temp || readOnly d.File) && not d.Saturate) "invalid texkill operand"
        let zero = e.Float 0f
        let kill =
            lanes d.Mask
            |> List.map (fun i -> e.Lt(get d.File d.Index i,zero))
            |> Gpu.RbtCompat.listReduce (fun a b -> e.Bin(BinOp.Or,a,b))
        let slot =
            match killed with
            | ValueSome slot -> slot
            | ValueNone ->
                let slot,no = e.Fresh(),e.Fresh()
                prologue.Add(Instr.AllocLocal(slot,Scalar Bool))
                prologue.Add(Instr.Const(no,Scalar Bool,CBool false))
                prologue.Add(Instr.StoreLocal(slot,no))
                killed <- ValueSome slot
                slot
        let body,() = e.Capture(fun () -> e.Add(Instr.StoreLocal(slot,(e.Bool true).Id)))
        e.Add(Instr.If(kill.Id,body,{ Instrs=[] }))

    // --- control flow ---
    let empty : Block = { Instrs=[] }
    /// D3DSPC comparison, shared by if_comp, break_comp and setp_comp.
    let test control (x:Value) (y:Value) =
        match control with
        | 1 -> e.Lt(y,x)
        | 2 -> e.Eq(x,y)
        | 3 -> e.Ge(x,y)
        | 4 -> e.Lt(x,y)
        | 5 -> e.Bin(BinOp.Ne,x,y)
        | 6 -> e.Ge(y,x)
        | _ -> reject "invalid comparison"
    let compare control =
        let a,b = source(),source()
        let x,y = scalar read a,scalar read b
        test control x y
    // setp_comp p0.mask, a, b: one comparison per written component
    let setp control =
        let d = cursor.Dest()
        check (d.File = Reg.Predicate) "setp requires a predicate destination"
        let a,b = source(),source()
        assign e write d (fun i -> test control (read a i) (read b i))
    /// [!]p0.c as the condition of if and breakp.
    let flag (s:Source) =
        check (s.File = Reg.Predicate && s.Replicate) "expected p0 with a replicate swizzle"
        condition s 0
    let boolean () =
        let s = source()
        if s.File = Reg.Predicate then flag s else
        check (s.File = Reg.ConstBool) "expected boolean constant or predicate"
        match bools.TryGetValue s.Index with
        | true,value -> e.Bool(value <> (s.Modifier = Modifier.Not))
        | _ -> reject "boolean constant without DEFB"
    /// Only instructions with an ordinary destination can be predicated.
    let predicable opcode =
        match opcode with
        | 0                                                        // nop
        | 25 | 26 | 27 | 28 | 29 | 30                              // call, callnz, loop, ret, endloop, label
        | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 96               // rep, endrep, if, ifc, else, endif, break, breakc, breakp
        | 31 | 47 | 48 | 81                                        // dcl, defb, defi, def
        | 65 | 94 -> false                                         // texkill, setp
        | _ -> true
    let mutable instructions = 0

    // --- subroutines ---
    // Calls are inlined by decoding the callee again at each call site. A call
    // only goes forward, so call graphs are acyclic.
    let maxInstructions = 32768
    /// Label to the position of its body, indexed at the first call.
    let mutable functions : Dictionary<int,int> voption = ValueNone
    /// Index everything after the first call, and bound the expanded program
    /// before inlining any of it. The bodies are only checked when inlined,
    /// which happens to all of them, because unused labels are rejected here.
    let indexFunctions first : Dictionary<int,int> =
        cursor.Revisit()
        let bodies = Dictionary<int,int>()
        let labels = Dictionary<int,int>() // label to function, 0 until it is defined
        // Expanded size of each function. Function 0 is main: so far, with this call.
        let sizes = ResizeArray<int>()
        sizes.Add instructions
        let calls = ResizeArray<struct(int*int)>() // caller, label; in order of the callers
        let call label =
            match labels.TryGetValue label with
            | true,callee when callee > 0 -> reject "backward or recursive call"
            | _ -> labels[label] <- 0
            calls.Add(struct(sizes.Count-1,label))
        call first
        // Every instruction is executed at least once, so the source itself has
        // to fit the budget. Stop there instead of indexing an oversized one.
        let mutable seen = instructions
        let mutable returned = false
        let mutable ended = false
        while not ended do
            let token = cursor.Opcode()
            let opcode = bits 0 0xffff token
            if opcode = EndOpcode || opcode = 30 then check returned "function does not end in ret"
            else check (not returned) "instruction after ret"
            match opcode with
            | EndOpcode -> ended <- true
            | 30 ->
                check (token = 0x0100001eu) "malformed label instruction"
                let label = cursor.Label()
                match labels.TryGetValue label with
                | true,0 -> labels[label] <- sizes.Count
                | true,_ -> reject "duplicate label"
                | _ -> reject "unused label" // all possible callers precede it
                bodies.Add(label,cursor.Position)
                sizes.Add 0
                returned <- false
            | _ ->
                seen <- seen+1
                check (seen <= maxInstructions) "too many instructions"
                sizes[sizes.Count-1] <- sizes[sizes.Count-1]+1
                if opcode = 25 || opcode = 26 then call (cursor.Label())
                returned <- (opcode = 28)
                cursor.Skip()
        check (labels.Count = bodies.Count) "call to undefined label"
        // Callees follow their callers, so in reverse each callee is complete
        // before its size and call depth are added to a caller.
        let depths = Array.zeroCreate<int> sizes.Count
        for i = calls.Count-1 downto 0 do
            let struct(caller,label) = calls[i]
            let callee = labels[label]
            sizes[caller] <- sizes[caller]+sizes[callee]
            check (sizes[caller] <= maxInstructions) "too many instructions"
            depths[caller] <- max (depths[caller]) (depths[callee]+1)
        check (depths[0] <= (if sm3 then 4 else 1)) "call nesting limit exceeded"
        bodies

    // Parse nested regions in one pass, returning the opcode which closed the
    // region. Each loop owns a join of its break edges.
    let rec block depth loops (exits:Set<int> option ref option) : int =
        check (depth <= 64) "control flow nesting limit exceeded"
        let prevScope = constScope
        let localScope = List<int>()
        constScope <- localScope
        addresses.Clear()
        let mutable stop = -1
        while stop < 0 do
            let token = cursor.Opcode()
            let opcode,control = bits 0 0xffff token,bits 16 255 token
            if opcode = 46 || opcode = 25 || opcode = 26 || opcode = 27 || opcode = 38 || opcode = 40 || opcode = 41 || opcode = 45 || opcode = 96 then
                addresses.Clear()
            // An end token closing main counts; one after main's ret is not read here.
            instructions <- instructions+1
            check (instructions <= maxInstructions) "too many instructions"
            if opcode = EndOpcode then stop <- EndOpcode else
            check (control = 0 || opcode = 41 || opcode = 45 || opcode = 66 || opcode = 94) "unsupported instruction controls"
            predicated <- token &&& PredicatedFlag <> 0u
            guard <- ValueNone
            check (not predicated || predicable opcode) "instruction cannot be predicated"
            let declaration = (opcode = 31 || opcode = 47 || opcode = 48 || opcode = 81)
            check (not declaration || not executing) "declaration after executable instructions"
            if not declaration then executing <- true
            match opcode with
            | 29 | 39 | 42 | 43 -> stop <- opcode
            | 28 when ext || not pixel -> stop <- opcode // ret only closes a whole function
            | 30 -> reject "label without a preceding ret"
            | _ when defined.IsNone -> reject "instruction after unconditional break"
            | 0 -> ()
            | 31 -> declare()
            | 47 | 48 | 81 -> define opcode
            | 25 | 26 when ext || not pixel -> call depth loops opcode
            | 40 when ext || not pixel -> conditional depth loops exits (boolean()) // if [!]b# or if [!]p0.c
            | 41 when ext -> conditional depth loops exits (compare control)
            | 27 | 38 when ext || not pixel -> repeat depth loops opcode
            | 44 when ext ->
                leave exits
                defined <- None
            | 45 when ext -> leaveIf exits (compare control)
            | 96 when ext -> leaveIf exits (flag (source())) // breakp [!]p0.c
            | 94 when ext -> setp control
            | 65 when pixel -> texkill()
            | 66 when pixel -> sample depth opcode control
            | 93 when pixel && ext -> sample depth opcode control
            | 95 when sm3 -> sample depth opcode control
            | _ -> alu opcode
            cursor.Done()
        for k in localScope do constCache.Remove k |> ignore
        constScope <- prevScope
        addresses.Clear()
        stop
    // call l# or callnz l#, [!]b# or [!]p0.c. The callee works on the caller's
    // registers and aL. It counts towards the caller's loop nesting, but cannot
    // break out of the caller's loops.
    and call depth loops opcode =
        let label = cursor.Label()
        let condition = if opcode = 26 then ValueSome(boolean()) else ValueNone
        cursor.Done()
        let resume = cursor.Position
        let bodies =
            match functions with
            | ValueSome bodies -> bodies
            | ValueNone ->
                let bodies = indexFunctions label
                functions <- ValueSome bodies
                bodies
        let inlined depth =
            cursor.Seek(bodies[label])
            check (block depth loops None = 28) "unexpected control flow delimiter in subroutine"
            cursor.Seek resume
        match condition with
        | ValueNone -> inlined depth
        | ValueSome x ->
            promote()
            let entry = defined
            let body,() = e.Capture(fun () -> inlined (depth+1))
            defined <- join entry defined
            e.Add(Instr.If(x.Id,body,empty))
    and leave exits =
        match exits with
        | None -> reject "break outside loop"
        | Some breaks ->
            breaks.Value <- join breaks.Value defined
            e.Add Instr.Break
    and leaveIf exits (condition:Value) =
        let body,() = e.Capture(fun () -> leave exits)
        e.Add(Instr.If(condition.Id,body,empty))
    and conditional depth loops exits (condition:Value) =
        promote()
        let entry = defined
        let yes,marker = e.Capture(fun () -> block (depth+1) loops exits)
        let afterYes = defined
        defined <- entry
        let no,last =
            if marker = 42 then e.Capture(fun () -> block (depth+1) loops exits)
            else empty,marker
        check (last = 43) "expected endif"
        defined <- join afterYes defined
        e.Add(Instr.If(condition.Id,yes,no))
    // REP and LOOP counts are DEFI literals, so every loop is finite. Emit an
    // IR loop instead of unrolling, which would multiply nested bodies.
    and repeat depth loops opcode =
        check (loops < (if sm3 then 4 else 1)) "loop nesting limit exceeded"
        let indexed = (opcode = 27)
        if indexed then
            let register = source()
            check (register.File = Reg.Loop && register.Modifier = Modifier.Plain) "expected aL"
        let s = source()
        check (s.File = Reg.ConstInt && s.Modifier = Modifier.Plain && s.Swizzle = 0xe4) "expected integer constant"
        let values =
            match ints.TryGetValue s.Index with
            | true,values -> values
            | _ -> reject "integer constant without DEFI"
        let count,first,step = values[0],values[1],values[2]
        check (count >= 0 && count <= 255) "invalid loop count"
        check (not indexed || (first >= 0 && first <= 255 && step >= -128 && step <= 127)) "invalid loop start or step"
        promote()
        let slot = e.Fresh()
        prologue.Add(Instr.AllocLocal(slot,Scalar U32))
        e.Add(Instr.StoreLocal(slot,(e.Uint 0u).Id))
        let entry,outer = defined,loopCounter
        let breaks : Set<int> option ref = ref None
        let body,marker =
            e.Capture(fun () ->
                let i = e.Value(U32,fun v -> Instr.LoadLocal(v,Scalar U32,slot))
                let finished = e.Ge(i,e.Uint(uint32 count))
                e.Add(Instr.If(finished.Id,{ Instrs=[Instr.Break] },empty))
                e.Add(Instr.StoreLocal(slot,e.Add(i,e.Uint 1u).Id))
                if indexed then
                    let offset = e.Mul(e.Convert(F32,UnOp.UToF,i),e.Float(float32 step))
                    loopCounter <- ValueSome(e.Add(e.Float(float32 first),offset))
                block (depth+1) (loops+1) (Some breaks))
        loopCounter <- outer
        check (marker = (if indexed then 29 else 39)) "expected end of loop"
        // The count is static: a nonzero one completes the body or breaks.
        defined <- if count = 0 then entry else join breaks.Value defined
        e.Add(Instr.Loop body)

    let marker = block 0 0 None
    check (marker = EndOpcode || marker = 28) "unexpected control flow delimiter"
    // With calls, indexFunctions has already checked everything after main.
    if marker = 28 && functions.IsNone then
        check (bits 0 0xffff (cursor.Opcode()) = EndOpcode) "instruction or unused label after ret"
    // The IR only knows a texture is a cube from its samples, so an unused cube
    // would silently become 2D.
    check (unusedCubes = 0) "unused cube sampler declaration"

    // --- outputs ---
    match killed with
    | ValueSome slot ->
        let dead = e.Value(Bool,fun v -> Instr.LoadLocal(v,Scalar Bool,slot))
        e.Add(Instr.If(dead.Id,{ Instrs=[Instr.Discard] },empty))
    | ValueNone -> ()
    if pixel then check (outputs.Count > 0) "pixel shader writes no output"
    else check (outputs.ContainsKey positionSlot) "missing vertex position"
    if fogDepth && sm3 then check (outputs.ContainsKey fogDepthSlot) "missing fog depth declaration"
    if fog.IsSome then
        let optional slot = if outputs.ContainsKey slot then 1 else 0
        check (outputs.ContainsKey 0 && outputs.Count = 1 + optional 1 + optional depthSlot)
            "pixel fog requires oC0, optionally with oC1, as the only color outputs"
    let ordered =
        [for KeyValue(slot,struct(file,index,required)) in outputs -> struct(slot,required,file,index)]
        |> List.sortBy (fun (struct(slot,_,_,_)) -> slot)
    for struct(slot,required,file,index) in ordered do
        // Varyings are always float4. Components the shader never mentions
        // (oT0.xy, dcl_texcoord o1.xy) become (0,0,0,1); ones written on only
        // some paths are rejected by get. Written components outside a declared
        // mask belong to another semantic in the same register.
        let channel i =
            if required &&& (1 <<< i) <> 0 || (required = 0 && written.Contains(struct(file,index,i))) then
                let x = get file index i
                // vs_2_0 colors and fog are clamped per vertex, before interpolation.
                // Clamping in the pixel shader instead would change the gradient.
                if file = Reg.AttrOut || slot = fogSlot && not pixel then e.Saturate x
                elif pixel && slot >= 0 then
                    // Sanitize NaN -> 0 and clamp +-Inf HDR spikes on pixel outputs to prevent white sparkles.
                    let finite = e.Eq(x, x)
                    let clamped = e.Bin(BinOp.Max, e.Bin(BinOp.Min, x, e.Float 65504f), e.Float -65504f)
                    e.Select(finite, clamped, e.Float 0f)
                else x
            else e.Float(if i = 3 then 1f else 0f)
        if slot = depthSlot then e.Add(Instr.StoreBuiltin(Builtin.FragDepth,(channel 0).Id))
        else
            let color = [for i in 0..3 -> channel i]
            let color =
                match fog with
                // Fog applies to oC0 only; oC1 keeps the shader's values.
                | ValueSome kind when slot = 0 ->
                    // Load the varying anew instead of going through registers, where
                    // the shader may have declared only other components of it.
                    let varying slot lane =
                        if inputSlots.Add slot then inputs.Add { Index=slot; Ty=float4; Name=varyingName slot }
                        let v = e.Value(F32,fun v -> Instr.LoadInput(v,float4,slot))
                        e.Extract(v.Id,lane)
                    let parameter lane = load (e.Uint(uint32 (fogParameterOffset + 4*lane)))
                    // exp(-x) = exp2(-log2(e)*x)
                    let decay x = e.Saturate(e.Un(UnOp.Exp2,e.Mul(x,e.Float(-1.442695041f))))
                    let opticalDepth () =
                        let z = varying fogDepthSlot 0
                        e.Mul(parameter 2,z)
                    let factor =
                        match kind with
                        | PixelFog.Zero -> ValueNone
                        | PixelFog.SpecularAlpha -> ValueSome(varying (colorSlot 1) 3)
                        | PixelFog.VertexFog -> ValueSome(varying fogSlot 0)
                        | PixelFog.Linear ->
                            let z = varying fogDepthSlot 0
                            let first,last = parameter 0,parameter 1
                            let range,zero = e.Bin(BinOp.Sub,last,first),e.Float 0f
                            // Select is eager, so keep zero out of the divisor as well.
                            let flat = e.Eq(range,zero)
                            let divisor = e.Select(flat,e.Float 1f,range)
                            let ramp = e.Saturate(e.Bin(BinOp.Div,e.Bin(BinOp.Sub,last,z),divisor))
                            ValueSome(e.Select(flat,zero,ramp))
                        | PixelFog.Exp -> ValueSome(decay (opticalDepth()))
                        | PixelFog.Exp2 ->
                            let x = opticalDepth()
                            ValueSome(decay (e.Mul(x,x)))
                    color |> List.mapi (fun i x ->
                        if i = 3 then x else
                        let target = load (e.Uint(uint32 (fogColorOffset + 4*i)))
                        match factor with
                        | ValueNone -> target
                        | ValueSome f -> e.Add(e.Mul(e.Bin(BinOp.Sub,x,target),f),target))
                | _ -> color
            let v = e.Compose color
            if slot = positionSlot then e.Add(Instr.StoreBuiltin(Builtin.Position,v.Id))
            else
                results.Add { Index=slot; Ty=float4; Name=(if pixel then "COLOR" + string slot else varyingName slot) }
                e.Add(Instr.StoreOutput(slot,v.Id))
    // vs_2_0 has no register for the fog depth: store post-divide clip depth
    // oPos.z / oPos.w (Z-fog, in [0, 1]) rather than raw pre-divide oPos.z,
    // guarding w = 0 against division by zero. vs_3_0 declares o11.x instead.
    if fogDepth && not sm3 then
        let z,w = get Reg.RastOut 0 2,get Reg.RastOut 0 3
        let zero = e.Float 0f
        let wZero = e.Eq(w,zero)
        let safeW = e.Select(wZero,e.Float 1f,w)
        let depth = e.Select(wZero,z,e.Bin(BinOp.Div,z,safeW))
        let v = e.Compose [depth;zero;zero;e.Float 1f]
        results.Add { Index=fogDepthSlot; Ty=float4; Name=varyingName fogDepthSlot }
        e.Add(Instr.StoreOutput(fogDepthSlot,v.Id))

    let uniforms : UniformDecl list =
        if usesConstants then [{ Set=0; Binding=constantBinding; Ty=float4; Name="c" }] else []
    { Name="main"; Stage=(if pixel then Fragment else Vertex); Inputs=List.ofSeq inputs; Outputs=List.ofSeq results
      Uniforms=uniforms; Buffers=[]; Textures=List.ofSeq textures
      Body={ Instrs=List.ofSeq prologue @ e.Body }; NextId=e.NextId; SharedBytes=0 }

let private decode fog fogDepth bytes : Result<Kernel,string> =
    try
        let kernel = lower fog fogDepth bytes
        Validate.kernel kernel |> Gpu.RbtCompat.resultMap (fun () -> kernel)
    with InvalidShader reason -> Error ("D3D9: " + reason)

/// Decode raw little-endian vs_2_0, ps_2_0, vs_3_0 or ps_3_0 tokens directly to
/// IR. Unsupported or malformed instructions fail the entire translation.
let decodeBytes (bytes:byte[]) : Result<Kernel,string> = decode ValueNone false bytes

/// Decode a ps_2_0 shader writing oC0 and optionally oC1, and blend oC0.rgb with
/// the fog color in c32 after texkill. oC0.a, oC1 and depth are unchanged. The
/// bound constant file must extend through c32, or c33 for table fog.
let decodeWithFog (source:PixelFog) (bytes:byte[]) : Result<Kernel,string> = decode (ValueSome source) false bytes

/// Decode a vertex shader for table fog, adding the raw depth varying FOGDEPTH.
/// It is oPos.z in vs_2_0. A vs_3_0 shader must declare dcl_fog0 o11.x, alone in
/// o11, and write it on all paths.
let decodeFogVertex (bytes:byte[]) : Result<Kernel,string> = decode ValueNone true bytes
