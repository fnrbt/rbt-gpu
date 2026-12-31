module Gpu.DxbcReader

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.DxbcFormat
open Gpu.DxbcAlu

// D3D11 has independent register spaces; the IR device has one namespace in set 0.
let uavBinding index = index
let resourceBinding index = 8 + index
let samplerBinding index = 136 + index
let constantBinding index = 152 + index

let private ty kind width = if width = 1 then Scalar kind else Vec(kind,width)
let private slot (s:Semantic) = s.Name + string s.Index

type private View = Texture2D | Raw | Structured of int

// None means the edge is unreachable. A lane is readable after a join only
// if every incoming edge that can reach it has initialized the lane.
let private join a b =
    match a,b with
    | Some x,Some y -> Some (Set.intersect x y)
    | None,x | x,None -> x

// Whether a pixel shader both discards and takes explicit or implicit derivatives
// (deriv_rtx, deriv_rty, or sample with implicit LOD). The main decoder validates
// instruction lengths; this only has to stay in bounds.
let private discardsWithDerivatives bytes start finish =
    let mutable p = start
    let mutable derivative = false
    let mutable discard = false
    while p < finish do
        let token = word bytes p
        match bits 0 2047 token with
        | 11 | 12 | 69 -> derivative <- true
        | 13 -> discard <- true
        | _ -> ()
        p <- p + 4*max 1 (bits 24 127 token)
    derivative && discard

let private lower bytes =
    let start,finish,ins,outs = container bytes
    let version = word bytes start
    let model,stage = bits 0 65535 version,bits 16 65535 version
    check (model = 0x40 || model = 0x41 || model = 0x50 || model = 0x51) "expected shader model 4.0, 4.1, 5.0 or 5.1"
    check (stage = 0 || stage = 1 || (stage = 5 && model >= 0x50 && ins.IsEmpty && outs.IsEmpty)) "unsupported shader stage or signatures"
    let ps,vs,cs = stage = 0,stage = 1,stage = 5
    let mutable code = ResizeArray<Instr>()
    let mutable nextId = 0
    let cursor = Cursor(bytes,start+8,finish,model)
    let operand () = cursor.Operand()
    let inputs,outputs = ResizeArray<InputDecl>(),ResizeArray<OutputDecl>()
    let uniforms,buffers,textures = ResizeArray<UniformDecl>(),ResizeArray<BufferDecl>(),ResizeArray<TextureDecl>()
    let views = Dictionary<int,View>()
    let samplers = HashSet<int>()
    let constants = Dictionary<int,int>()
    let dynamicConstants = HashSet<int>()
    let registers = Dictionary<struct(Register*int*int),Value>()
    let inputMasks,outputMasks = Array.zeroCreate<int> 32,Array.zeroCreate<int> 32
    let mutable groupSize = None
    let mutable temps = -1
    let mutable flags,executing,returned,flattened = false,false,false,false
    let mutable depthDeclared = false
    let fresh () =
        check (nextId < 1000000) "shader exceeds IR storage limit"
        let id = nextId
        nextId <- nextId+1
        id
    let emit make =
        let id = fresh()
        code.Add(make id)
        id
    let value kind make = { Id=emit make; Kind=kind }
    let literal kind data =
        let c =
            match kind with
            | F32 -> CF32(Gpu.RbtCompat.uint32BitsToSingle data)
            | I32 -> CI32(int data)
            | U32 -> CU32 data
            | Bool -> reject "invalid literal type"
        value kind (fun v -> Instr.Const(v,Scalar kind,c))
    let uint = literal U32
    let unary kind op x = value kind (fun v -> Instr.Un(v,Scalar kind,op,x.Id))
    let bin op x y =
        let kind =
            match op with
            | BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Ge -> Bool
            | _ -> x.Kind
        value kind (fun v -> Instr.Bin(v,Scalar kind,op,x.Id,y.Id))
    let select c x y = value x.Kind (fun v -> Instr.Select(v,Scalar x.Kind,c.Id,x.Id,y.Id))
    let cast kind x =
        match x.Kind,kind with
        | a,b when a = b -> x
        | F32,U32 -> unary U32 UnOp.BitcastFToU x
        | F32,I32 -> unary I32 UnOp.BitcastFToI x
        | U32,F32 -> unary F32 UnOp.BitcastUToF x
        | I32,F32 -> unary F32 UnOp.BitcastIToF x
        | U32,I32 -> unary F32 UnOp.BitcastUToF x |> unary I32 UnOp.BitcastFToI
        | I32,U32 -> unary F32 UnOp.BitcastIToF x |> unary U32 UnOp.BitcastFToU
        | _ -> reject "invalid register bitcast"
    let extract kind source i = value kind (fun v -> Instr.Extract(v,Scalar kind,source,i))
    let compose kind (xs:Value list) =
        match xs with
        | [x] -> x.Id
        | _ -> emit (fun v -> Instr.Compose(v,Vec(kind,xs.Length),List.map (fun x -> x.Id) xs))
    // Straight-line code and immutable inputs stay in SSA. At the first
    // branch/loop, spill only written temp/output components to function
    // locals. Store raw bits, since subsequent paths can change numeric type.
    let mutable locals : Dictionary<struct(Register*int*int),int> = null
    let mutable allocations = []
    let mutable defined : Set<int> option = Some Set.empty
    let store key x =
        let id =
            match locals.TryGetValue key with
            | true,v -> v
            | _ ->
                let v = fresh()
                locals.Add(key,v)
                allocations <- Instr.AllocLocal(v,Scalar U32)::allocations
                v
        code.Add(Instr.StoreLocal(id,(cast U32 x).Id))
        defined <- Some (defined.Value.Add id)
    let writable file = file = Temp || file = Output || file = Depth
    let promote () =
        if isNull locals then
            locals <- Dictionary()
            for KeyValue(key,x) in registers do
                let struct(file,_,_) = key
                if writable file then store key x
    let put file index lane x =
        let key = struct(file,index,lane)
        if isNull locals then registers[key] <- x else store key x
    let get file index lane =
        let key = struct(file,index,lane)
        if not (isNull locals) && writable file then
            match locals.TryGetValue key with
            | true,id when defined.Value.Contains id -> value U32 (fun v -> Instr.LoadLocal(v,Scalar U32,id))
            | _ -> reject "register component not written on all paths"
        else
            match registers.TryGetValue key with
            | true,x -> x
            | _ -> reject "undeclared or unwritten register component"
    let builtin name = value U32 (fun v -> Instr.LoadBuiltin(v,Scalar U32,name))
    // D3D keeps a discarded pixel running so that its quad can still take
    // derivatives. IR Discard ends the invocation, so postpone it in that case.
    let killed =
        if ps && discardsWithDerivatives bytes (start+8) finish then
            let slot,no = fresh(),fresh()
            allocations <- [Instr.AllocLocal(slot,Scalar Bool);Instr.Const(no,Scalar Bool,CBool false);Instr.StoreLocal(slot,no)]
            Some slot
        else None
    let systemInput (r:Operand) =
        let ids =
            match r.File with
            | Thread -> [|Builtin.GlobalInvocationIdX;Builtin.GlobalInvocationIdY;Builtin.GlobalInvocationIdZ|]
            | Group -> [|Builtin.WorkgroupIdX;Builtin.WorkgroupIdY;Builtin.WorkgroupIdZ|]
            | Local -> [|Builtin.WorkitemIdX;Builtin.WorkitemIdY;Builtin.WorkitemIdZ|]
            | _ -> reject "invalid compute input"
        check (r.Destination && r.Mask <= 7) "invalid compute input mask"
        for i in lanes r.Mask do
            check (not (registers.ContainsKey(struct(r.File,0,i)))) "duplicate compute input"
            put r.File 0 i (builtin ids[i])
    let declareIO opcode (r:Operand) =
        if cs then
            check (opcode = 95) "invalid compute declaration"
            if r.File = Flat then
                check (not flattened && r.Width = 1 && r.Modifier = 0) "invalid flattened group index declaration"
                flattened <- true
            else systemInput r
        elif r.File = Depth then
            check (ps && opcode = 101 && not depthDeclared && outs |> List.exists (fun s -> s.Register = depthRegister)) "invalid depth declaration"
            depthDeclared <- true
        else
            let input = opcode < 101
            let masks,signature = if input then inputMasks,ins else outputMasks,outs
            check (r.File = (if input then Input else Output) && r.Destination && r.Index < 32) "invalid graphics declaration"
            check (not input || ps = (opcode >= 98)) "stage mismatch in input declaration"
            let system = if opcode = 95 || opcode = 98 || opcode = 101 then 0 else int (cursor.Read())
            // Front facing is the only generated pixel system value we provide.
            check (not ps || not input || (opcode = 99) = (system = 9)) "unsupported pixel system value declaration"
            let mutable covered = 0
            for s in signature do
                if s.Register = r.Index && s.Mask &&& r.Mask <> 0 then
                    let expected = if not input && ps && s.SystemValue = 64 then 0 else s.SystemValue
                    check (expected = system) "declaration/signature semantic mismatch"
                    covered <- covered ||| s.Mask
            check (covered &&& r.Mask = r.Mask && masks[r.Index] &&& r.Mask = 0) "duplicate declaration or signature mask mismatch"
            masks[r.Index] <- masks[r.Index] ||| r.Mask
    let targets = outs |> List.filter (fun s -> s.Register <> depthRegister)
    let initIO () =
        if flattened then
            let sx,sy,_ = groupSize.Value
            let combine size index rest = bin BinOp.Add (builtin index) (bin BinOp.Mul (uint (uint32 size)) rest)
            let yz = combine sy Builtin.WorkitemIdY (builtin Builtin.WorkitemIdZ)
            put Flat 0 0 (combine sx Builtin.WorkitemIdX yz)
        for s in ins do
            let mask = s.Mask &&& inputMasks[s.Register]
            check (s.Usage &&& ~~~mask = 0) "missing input declaration"
            if mask <> 0 then
                let channels = lanes s.Mask
                let t = ty s.Kind channels.Length
                let id =
                    match s.SystemValue with
                    | 0 ->
                        check (not (Seq.exists (fun (i:InputDecl) -> i.Index = s.Register) inputs)) "packed input semantics not supported"
                        inputs.Add { Index=s.Register; Ty=t; Name=slot s }
                        emit (fun v -> Instr.LoadInput(v,t,s.Register))
                    | 1 when ps && t = Vec(F32,4) && Gpu.RbtCompat.equalsIgnoreCaseAscii s.Name "SV_Position" ->
                        emit (fun v -> Instr.LoadBuiltin(v,t,Builtin.FragCoord))
                    | 6 | 8 when vs && t = Scalar U32 ->
                        let name,id = if s.SystemValue = 6 then "SV_VertexID",Builtin.VertexIndex else "SV_InstanceID",Builtin.InstanceIndex
                        check (Gpu.RbtCompat.equalsIgnoreCaseAscii s.Name name && s.Index = 0) "mismatched vertex system semantic"
                        (builtin id).Id
                    | 9 when ps && t = Scalar U32 && s.Index = 0 && Gpu.RbtCompat.equalsIgnoreCaseAscii s.Name "SV_IsFrontFace" ->
                        // DXBC booleans are all-ones masks, unlike an IR Bool.
                        // D3D clip-space Y is flipped into device space while pipelines keep FrontFace.CCW,
                        // so Builtin.FrontFacing is inverted relative to D3D SV_IsFrontFace.
                        let front = value Bool (fun v -> Instr.LoadBuiltin(v,Scalar Bool,Builtin.FrontFacing))
                        (select front (uint 0u) (uint 0xffffffffu)).Id
                    | _ -> reject "unsupported system input"
                for j,i in Gpu.RbtCompat.listIndexed channels do
                    if mask &&& (1 <<< i) <> 0 then
                        put Input s.Register i (if channels.Length = 1 then { Id=id; Kind=s.Kind } else extract s.Kind id j)
        let mutable position = false
        check (depthDeclared || targets.Length = outs.Length) "missing or misplaced depth declaration"
        for s in targets do
            check (s.Mask &&& outputMasks[s.Register] = s.Mask) "missing output declaration"
            let t = ty s.Kind (lanes s.Mask).Length
            match s.SystemValue with
            | 1 when vs && not position && Gpu.RbtCompat.equalsIgnoreCaseAscii s.Name "SV_Position" && t = Vec(F32,4) ->
                position <- true
            | 0 | 64 when (vs && s.SystemValue = 0) || (ps && s.Register < 8 && s.Index = s.Register && Gpu.RbtCompat.equalsIgnoreCaseAscii s.Name "SV_Target") ->
                check (not (Seq.exists (fun (o:OutputDecl) -> o.Index = s.Register) outputs)) "packed output semantics not supported"
                outputs.Add { Index=s.Register; Ty=t; Name=slot s }
            | _ -> reject "unsupported system output"
        check (not vs || position) "missing SV_Position"
    let mutable returnCount = 0
    let finishIO () =
        returnCount <- returnCount+1
        match killed with
        | Some slot ->
            let dead = value Bool (fun v -> Instr.LoadLocal(v,Scalar Bool,slot))
            code.Add(Instr.If(dead.Id,{ Instrs=[Instr.Discard] },{ Instrs=[] }))
        | None -> ()
        if depthDeclared then code.Add(Instr.StoreBuiltin(Builtin.FragDepth,(cast F32 (get Depth 0 0)).Id))
        for s in targets do
            let components = [for i in lanes s.Mask -> cast s.Kind (get Output s.Register i)]
            let id = compose s.Kind components
            if s.SystemValue = 1 then code.Add(Instr.StoreBuiltin(Builtin.Position,id))
            else code.Add(Instr.StoreOutput(s.Register,id))
    // Out-of-range constant rows read as zero. Clamp the address as well, so
    // that no provider sees an invalid (or wrapped) offset. An operand belongs
    // to one instruction; compute its address once for all components.
    let addresses = Dictionary<int,struct(Value*Value)>()
    let constantRow (r:Operand) file index lane =
        match addresses.TryGetValue r.Literal with
        | true,x -> x
        | _ ->
            let offset = get file index lane |> cast U32
            let row = if r.Row = 0 then offset else bin BinOp.Add offset (uint (uint32 r.Row))
            let valid = bin BinOp.Lt row (uint (uint32 constants[r.Index]))
            let address = struct(valid,bin BinOp.Mul (select valid row (uint 0u)) (uint 16u))
            addresses.Add(r.Literal,address)
            address
    let read kind (r:Operand) lane =
        let natural =
            match r.File with
            | Imm -> literal kind (word bytes (r.Literal + (if r.Width = 1 then 0 else 4*lane)))
            | Constant ->
                check (constants.ContainsKey r.Index) "undeclared constant buffer"
                let load (offset:Value) = value kind (fun v -> Instr.LoadUniformOffset(v,Scalar kind,0,constantBinding r.Index,offset.Id))
                let channel = 4*r.Channel lane
                match r.Relative with
                | ValueNone ->
                    check (r.Row < constants[r.Index]) "invalid constant buffer address"
                    load (uint (uint32 (16*r.Row + channel)))
                | ValueSome(struct(file,index,source)) ->
                    check (dynamicConstants.Contains r.Index) "relative address into immediate-indexed constant buffer"
                    let struct(valid,address) = constantRow r file index source
                    let data = load (if channel = 0 then address else bin BinOp.Add address (uint (uint32 channel)))
                    select valid data (literal kind 0u)
            | Flat when r.Width = 1 -> get Flat 0 0 |> cast kind
            | Temp | Input | Thread | Group | Local ->
                check (r.Width = 2) "invalid source width"
                get r.File r.Index (r.Channel lane) |> cast kind
            | _ -> reject "invalid arithmetic source"
        check (r.Modifier = 0 || kind = F32 || (kind = I32 && r.Modifier = 1)) "invalid operand modifier"
        let x = if r.Modifier >= 2 then unary kind UnOp.Abs natural else natural
        if r.Modifier % 2 = 1 then unary kind UnOp.Neg x else x
    let validateDest (d:Operand) =
        check (d.Destination && (match d.File with
                                 | Temp -> d.Index < temps
                                 | Output -> d.Index < 32 && outputMasks[d.Index] &&& d.Mask = d.Mask
                                 | Depth -> depthDeclared
                                 | _ -> false)) "invalid write mask or destination register"
    let dest () =
        let d = operand()
        validateDest d
        d
    // Read *all* selected lanes before publishing any writes (mov r0.xy,r0.yx).
    let assign (d:Operand) evaluate =
        let results = [for i in lanes d.Mask -> i,evaluate i]
        for i,x in results do put d.File d.Index i x
    let binding file index =
        match file with
        | Uav when cs && index < 8 -> uavBinding index
        | Resource when index < 128 -> resourceBinding index
        | _ -> reject "invalid resource register"
    let declareView opcode =
        let r = cursor.Declaration()
        let write = opcode = 157 || opcode = 158
        check (r.Plain && r.File = (if write then Uav else Resource)) "invalid resource declaration"
        let view =
            match opcode with
            | 88 ->
                check (cursor.Read() = 0x5555u) "expected float Texture2D"
                Texture2D
            | 157 | 161 -> Raw
            | _ ->
                let stride = int (cursor.Read())
                check (stride > 0 && stride <= 2048 && stride%4 = 0) "invalid structured stride"
                Structured stride
        for i in cursor.Bindings(r) do
            let index = binding r.File i
            check (Gpu.RbtCompat.dictTryAdd views index view) "duplicate resource declaration"
            if view = Texture2D then textures.Add { Binding=index; Name="t" + string i }
            else buffers.Add { Binding=index; ElementTy=Scalar U32; Name=(if write then "u" else "t") + string i }
    let bufferOp opcode extension =
        let store,structured = opcode%2 = 0,opcode >= 167
        let d = if store then operand() else dest()
        let index = operand()
        let field = if structured then Some (operand()) else None
        let source = operand()
        let resource = if store then d else source
        let slot = binding resource.File resource.Index
        check (views.ContainsKey slot && resource.Modifier = 0) "undeclared or modified buffer"
        if store then check (d.File = Uav && d.Destination && (d.Mask &&& (d.Mask+1)) = 0) "invalid buffer store mask"
        else check (resource.Width = 2) "invalid buffer load swizzle"
        check (index.Width = 1 || (index.Width = 2 && index.Mode = 2)) "expected scalar buffer index"
        let relative = read U32 index 0
        let baseOffset,byteOffset,stride =
            match views[slot],field with
            | Raw,None ->
                if index.File = Imm then check (word bytes index.Literal % 4u = 0u) "unaligned raw buffer address"
                relative,0,16
            | Structured size,Some address ->
                check (address.File = Imm && address.Width = 1 && address.Modifier = 0) "expected immediate field offset"
                let offset = int (word bytes address.Literal)
                check (offset >= 0 && offset < size && offset%4 = 0) "invalid structured field offset"
                bin BinOp.Mul relative (uint (uint32 size)),offset,size
            | _ -> reject "buffer instruction/view mismatch"
        if extension <> 0u then
            let expected = if structured then 0x80000302u ||| (uint32 stride <<< 11) else 0x800002c2u
            check (extension = expected) "buffer dimension/stride annotation mismatch"
        let address channel =
            let offset = byteOffset + 4*channel
            check (offset < stride) "buffer access crosses element boundary"
            if index.File = Imm then
                let scale = if structured then stride else 1
                check (uint64 (word bytes index.Literal) * uint64 scale + uint64 offset <= 0xfffffffcuL) "buffer address overflow"
            if offset = 0 then baseOffset.Id else (bin BinOp.Add baseOffset (uint (uint32 offset))).Id
        if store then
            for i in lanes d.Mask do code.Add(Instr.StoreBuffer(slot,address i,(read U32 source i).Id))
        else
            assign d (fun i ->
                let offset = address (source.Channel i)
                value U32 (fun v -> Instr.LoadBuffer(v,Scalar U32,slot,offset)))
    let sample opcode =
        let d = dest()
        let coord,tex,samp = operand(),operand(),operand()
        let tb,sb = binding tex.File tex.Index,samplerBinding samp.Index
        check (views.ContainsKey tb && views[tb] = Texture2D && tex.Modifier = 0 && tex.Width = 2) "expected declared Texture2D"
        check (samp.File = Sampler && samp.Plain && samplers.Contains sb) "expected declared sampler"
        let uv = compose F32 [read F32 coord 0;read F32 coord 1]
        let t = Vec(F32,4)
        let result =
            if opcode = 69 then
                check ps "implicit texture LOD outside pixel shader"
                emit (fun v -> Instr.SampleTextureWithSampler(v,t,tb,sb,uv))
            else
                let lod = read F32 (operand()) 0
                emit (fun v -> Instr.SampleTextureLodWithSampler(v,t,tb,sb,uv,lod.Id))
        assign d (fun i -> extract F32 result (tex.Channel i))
    // Texture2D.Load: xy are signed texel coordinates, w is the mip level and z
    // is unused. D3D returns zero outside the level, the IR leaves it undefined.
    // The IR cannot query the level count, so the mip itself has to exist.
    let fetch struct(du,dv) =
        let d = dest()
        let coord,tex = operand(),operand()
        let tb = binding tex.File tex.Index
        check (views.ContainsKey tb && views[tb] = Texture2D && tex.Modifier = 0 && tex.Width = 2) "expected declared Texture2D"
        let shifted lane by =
            let x = read I32 coord lane
            if by = 0 then x else bin BinOp.Add x (literal I32 (uint32 by))
        let x,y,mip = shifted 0 du,shifted 1 dv,read I32 coord 3
        let zero = literal I32 0u
        let size = emit (fun v -> Instr.TextureSize(v,Vec(I32,2),tb,mip.Id))
        let inside p n = bin BinOp.And (bin BinOp.Ge p zero) (bin BinOp.Lt p (extract I32 size n))
        let valid = bin BinOp.And (inside x 0) (inside y 1)
        let position = compose I32 [select valid x zero;select valid y zero]
        let texel = emit (fun v -> Instr.TexelFetch(v,Vec(F32,4),tb,position,mip.Id))
        assign d (fun i -> select valid (extract F32 texel (tex.Channel i)) (literal F32 0u))
    let derivative opcode (x:Value) =
        check ps "derivative outside pixel shader"
        value F32 (fun v -> if opcode = 11 then Instr.Dfdx(v,Scalar F32,x.Id) else Instr.Dfdy(v,Scalar F32,x.Id))
    let alu = lowerAlu operand validateDest read get put literal unary bin select cast derivative
    let ordinary token opcode control declaration =
        // An immediate texel offset (signed 4-bit u, v, w) precedes the others.
        let mutable extended = token >= 0x80000000u
        let mutable first = if extended then cursor.Read() else 0u
        let mutable offsets = struct(0,0)
        if extended && opcode = 45 && first &&& 0x3fu = 1u then
            check (first &&& 0x7ffe01ffu = 1u) "invalid Texture2D load offset"
            let signed shift = (bits shift 15 first ^^^ 8) - 8
            offsets <- struct(signed 9,signed 13)
            extended <- first >= 0x80000000u
            if extended then first <- cursor.Read()
        // FXC annotates SM5 loads with the dimension, structured stride and
        // component return types. Check these against the declared view.
        let extension =
            if not extended then 0u else
            let dimension,returns = first,cursor.Read()
            check (model = 0x50 && dimension >= 0x80000000u) "invalid resource extension"
            match opcode with
            | 45 | 69 | 72 when dimension = 0x800000c2u && returns = 0x00155543u -> dimension
            | 165 | 167 when returns = 0x00199983u -> dimension
            | _ -> reject "unsupported instruction extension"
        if declaration then
            check (not executing) "late declaration"
            match opcode with
            | 106 ->
                check (not flags && control &&& ~~~25 = 0) "invalid or unsupported global flags"
                flags <- true
            | 104 ->
                check (temps = -1 && control = 0) "invalid temporary declaration"
                temps <- int (cursor.Read())
                check (temps >= 0 && temps <= 4096) "invalid temporary count"
            | 155 ->
                check (cs && groupSize.IsNone && control = 0) "invalid thread group declaration"
                let x,y,z = int (cursor.Read()),int (cursor.Read()),int (cursor.Read())
                check (x > 0 && y > 0 && z > 0 && x <= 1024 && y <= 1024 && z <= 64 && x*y*z <= 1024) "invalid thread group size"
                groupSize <- Some (x,y,z)
            | 88 | 157 | 158 | 161 | 162 ->
                check (control = (if opcode = 88 then 3 else 0)) "unsupported resource dimension or flags"
                declareView opcode
            | 89 ->
                let r = cursor.Declaration()
                let rows = cursor.ConstantRows(r)
                // Control 1 is dynamicIndexed, which permits relative rows.
                check (control <= 1 && r.File = Constant && rows > 0 && rows <= 4096) "invalid constant buffer declaration"
                for i in cursor.Bindings(r) do
                    check (i < 14 && Gpu.RbtCompat.dictTryAdd constants i rows) "invalid or duplicate constant buffer"
                    if control = 1 then dynamicConstants.Add i |> ignore
                    uniforms.Add { Name="b" + string i; Ty=Vec(F32,4); Binding=constantBinding i; Set=0 }
            | 90 ->
                let r = cursor.Declaration()
                check (control = 0 && r.File = Sampler && r.Plain) "invalid sampler declaration"
                for i in cursor.Bindings(r) do
                    check (i < 16 && samplers.Add(samplerBinding i)) "invalid or duplicate sampler"
            | op when op >= 95 && op <= 103 ->
                let supported =
                    match op with
                    | 98 -> control = 2 // linear
                    | 99 -> control = 1 // constant
                    | 100 -> control = 2 || control = 4
                    | _ -> control = 0
                check supported "unsupported interpolation or declaration controls"
                declareIO opcode (operand())
            | _ -> reject "unsupported declaration"
        else
            match opcode with
            | 58 when control = 0 -> ()
            | 45 when control = 0 -> fetch offsets
            | 69 | 72 when control = 0 -> sample opcode
            | 165 | 166 | 167 | 168 when control = 0 -> bufferOp opcode extension
            | _ ->
                check (control = 0 || control = 4) "unsupported instruction controls"
                alu opcode (control = 4)
    let test control =
        check (control = 0 || control = 128) "invalid condition controls"
        let r = operand()
        check (r.Width = 1 || (r.Width = 2 && r.Mode = 2)) "expected scalar condition"
        let op = if control = 0 then BinOp.Eq else BinOp.Ne
        (bin op (read U32 r 0) (uint 0u)).Id
    let empty = { Instrs=[] }
    let capture action =
        let parent = code
        code <- ResizeArray()
        let result = action()
        let body = { Instrs=List.ofSeq code }
        code <- parent
        body,result
    // Parse nested regions in one pass. Each loop owns a join of its break
    // edges; continue/back edges cannot initialize anything on first entry.
    let rec block depth (exits:Set<int> option ref option) =
        check (depth <= 64) "control flow nesting limit exceeded"
        let mutable stop = -1
        while stop < 0 && cursor.Position < finish do
            check (not returned) "instructions after return"
            let token = cursor.Opcode()
            let opcode,control = bits 0 2047 token,bits 11 8191 token
            check (model >= 0x50 || opcode <= 106) "SM5 opcode in SM4 shader"
            let declaration = (opcode >= 88 && opcode <= 106) || (opcode >= 155 && opcode <= 162)
            if not declaration && not executing then
                check (not cs || groupSize.IsSome) "missing thread group declaration"
                initIO()
                executing <- true
            let plain () = check (control = 0 && token < 0x80000000u) "invalid flow controls"
            let condition () =
                check (token < 0x80000000u) "invalid conditional extension"
                test control
            match opcode with
            | 18 | 21 | 22 ->
                plain()
                stop <- opcode
            | 62 ->
                plain()
                check (defined.IsSome || depth = 0) "unreachable return"
                if defined.IsSome then
                    finishIO()
                    if depth <> 0 then code.Add Instr.Return
                defined <- None
                returned <- depth = 0
            | _ when defined.IsNone -> reject "instruction after unconditional transfer"
            | 31 ->
                let cond = condition()
                cursor.Done()
                promote()
                let entry = defined
                let yes,marker = capture (fun () -> block (depth+1) exits)
                let afterYes = defined
                defined <- entry
                let no,last =
                    if marker = 18 then capture (fun () -> block (depth+1) exits)
                    else empty,marker
                check (last = 21) "expected endif"
                defined <- join afterYes defined
                code.Add(Instr.If(cond,yes,no))
            | 48 ->
                plain()
                cursor.Done()
                promote()
                let breaks = ref None
                let before = returnCount
                let body,marker = capture (fun () -> block (depth+1) (Some breaks))
                check (marker = 22) "expected endloop"
                check (breaks.Value.IsSome || returnCount <> before) "loop has no break or return"
                defined <- breaks.Value
                code.Add(Instr.Loop body)
            | 2 | 3 | 7 | 8 | 13 | 63 ->
                let conditional = opcode <> 2 && opcode <> 7
                let cond = if conditional then condition() else (plain(); -1)
                let transfer () =
                    match opcode with
                    | 13 ->
                        check ps "discard outside pixel shader"
                        match killed with
                        | Some slot ->
                            let yes = emit (fun v -> Instr.Const(v,Scalar Bool,CBool true))
                            code.Add(Instr.StoreLocal(slot,yes))
                        | None -> code.Add Instr.Discard
                    | 63 ->
                        finishIO()
                        code.Add Instr.Return
                    | _ ->
                        match exits with
                        | None -> reject "break or continue outside loop"
                        | Some breaks when opcode <= 3 ->
                            breaks.Value <- join breaks.Value defined
                            code.Add Instr.Break
                        | Some _ -> code.Add Instr.Continue
                if conditional then
                    let body,() = capture transfer
                    code.Add(Instr.If(cond,body,empty))
                else
                    transfer()
                    defined <- None
            | _ -> ordinary token opcode control declaration
            cursor.Done()
        stop
    check (block 0 None = -1) "unexpected control flow delimiter"
    check returned "missing return"
    let shaderStage = match groupSize with Some size -> Compute size | _ when vs -> Vertex | _ -> Fragment
    { Name="main"; Stage=shaderStage; Inputs=List.ofSeq inputs; Outputs=List.ofSeq outputs
      Uniforms=List.ofSeq uniforms; Textures=List.ofSeq textures; Buffers=List.ofSeq buffers
      Body={ Instrs=allocations @ List.ofSeq code }; NextId=nextId; SharedBytes=0 }

/// Decode a little-endian SM4/5 DXBC container directly to IR. Unsupported
/// instructions and invalid register accesses fail the entire translation.
let decodeBytes (bytes:byte[]) : Result<Kernel,string> =
    try
        let kernel = lower bytes
        Validate.kernel kernel |> Gpu.RbtCompat.resultMap (fun () -> kernel)
    with InvalidShader reason -> Error ("DXBC: " + reason)
