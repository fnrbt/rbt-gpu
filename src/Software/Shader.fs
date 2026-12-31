module internal Rbt.Gpu.Software.Shader

open System
#if !RBT
open System.Numerics
#endif
open Gpu.RbtCompat
open System.Collections.Generic
open Rbt.Gpu.Device
open Gpu.Ir
open Rbt.Gpu.Software.Memory

type Shader = {
    Kernel: Kernel
    Code: Instr[]
    Jump: int[]
    Types: Ty[]
    Constants: Vector4[]
    InputCount: int
    OutputCount: int
    Quad: bool
    CubeSamples: struct(int*int)[] // (texture, sampler) bindings
    FlatTextures: int[]
}

let private constant ty c =
    let one = function
        | CF32 f when kind ty = F32 -> f
        | CI32 i when kind ty = I32 -> word (uint32 i)
        | CU32 u when kind ty = U32 -> word u
        | CBool b when kind ty = Bool -> boolean b
        | _ -> invalidOp "Invalid constant type"
    match c with
    | CVec xs ->
        require (xs.Length = width ty) "Constant width mismatch"
        let mutable v = Vector4.Zero
        let mutable i = 0
        for x in xs do
            v[i] <- one x
            i <- i+1
        v
    | _ ->
        require (width ty = 1) "Expected vector constant"
        scalar (one c)

// Branch destinations are fixed once. A suspended invocation only needs its PC and registers.
let compile (k:Kernel) =
    match Validate.kernel k with Error e -> invalidOp e | Ok () -> ()
    let k = Lower.matrixProducts k
    require (k.NextId >= 0 && k.NextId <= 1000000 && k.SharedBytes >= 0 && k.SharedBytes <= 65536) "Shader storage limit exceeded"
    let compute =
        match k.Stage with
        | Compute(x,y,z) ->
            require (x <= 1024 && y <= 1024 && z <= 1024 && x*y*z <= 1024) "Workgroup too large"
            require (k.Inputs.IsEmpty && k.Outputs.IsEmpty) "Compute shaders cannot use graphics slots"
            true
        | _ -> false
    let slots entries =
        let d = Dictionary<int,Ty>()
        let mutable count = 0
        for i,t in entries do
            require (i >= 0 && i < 64 && dictTryAdd d i t) "Invalid or duplicate shader location"
            width t |> ignore
            count <- max count (i+1)
        d,count
    let inputs,ni = slots [for i in k.Inputs -> i.Index,i.Ty]
    let outputs,no = slots [for o in k.Outputs -> o.Index,o.Ty]
    let code,jump = ResizeArray<Instr>(),ResizeArray<int>()
    let types = Array.create k.NextId (Scalar Bool)
    let constants = Array.zeroCreate<Vector4> k.NextId
    // Core validates ID uniqueness and declaration order. An ID created in a branch
    // or loop must also dominate its uses; otherwise another lane's stale data can leak.
    let visible = HashSet<int>()
    let scope = Stack<int>()
    let slotsOnly = HashSet<int>()
    let useId v =
        require (visible.Contains v && not (slotsOnly.Contains v)) "Value is not in scope"
        v
    let mutable quad = false
    let mutable position = false
    let emit ins dst =
        code.Add ins
        jump.Add dst
    let define v t =
        require (v >= 0 && v < k.NextId) "Value ID outside register file"
        width t |> ignore
        types[v] <- t
        visible.Add v |> ignore
        scope.Push v
    let expect v t = require (types[v] = t) "Shader operand type mismatch"
    let offset v = require (types[v] = Scalar I32 || types[v] = Scalar U32) "Expected integer offset"
    let shared () = require (compute && k.SharedBytes > 0) "Expected compute shared memory"
    let rec lower start (breaks:ResizeArray<int>) (block:Block) =
        let outer = scope.Count
        for i in block.Instrs do
            match i with
            | Instr.If(c,_,_) -> useId c |> ignore
            | Instr.Loop _ -> ()
            | Instr.LoadLocal(_,_,slot) -> require (visible.Contains slot) "Local is out of scope"
            | Instr.StoreLocal(slot,x) ->
                require (visible.Contains slot) "Local is out of scope"
                useId x |> ignore
            | Instr.AllocLocal(slot,_) -> slotsOnly.Add slot |> ignore
            | _ -> Optimize.mapInstr useId i |> ignore
            let pc = code.Count
            emit i (pc+1)
            match i with
            | Instr.If(c,t,e) ->
                expect c (Scalar Bool)
                lower start breaks t
                let skip = code.Count
                emit Instr.Continue 0
                jump[pc] <- code.Count
                lower start breaks e
                jump[skip] <- code.Count
            | Instr.Loop body ->
                let exits = ResizeArray<int>()
                lower pc exits body
                emit Instr.Continue pc
                for p in exits do jump[p] <- code.Count
            | Instr.Break -> breaks.Add pc
            | Instr.Continue -> jump[pc] <- start
            | Instr.Return | Instr.Discard -> ()
            | Instr.MatrixTimesVector _ -> invalidOp "Matrix product was not lowered"
            | Instr.Barrier -> require compute "Barrier outside compute shader"
            | Instr.Const(v,t,c) -> define v t; constants[v] <- constant t c
            | Instr.Bin(v,t,op,a,b) ->
                define v t
                let x,y = types[a],types[b]
                let n = max (width x) (width y)
                require (kind x = kind y && (width x = 1 || width y = 1 || x = y)) "Binary operand mismatch"
                let result s = if n = 1 then Scalar s else Vec(s,n)
                match op with
                | BinOp.Eq | BinOp.Ne | BinOp.Lt | BinOp.Le | BinOp.Gt | BinOp.Ge -> expect v (result Bool)
                | BinOp.Distance | BinOp.Dot ->
                    require (kind x = F32 && x = y) "Expected floating-point vectors"
                    expect v (Scalar F32)
                | BinOp.Cross -> for id in [v;a;b] do expect id (Vec(F32,3))
                | BinOp.Reflect ->
                    require (x = y && x = t && kind t = F32) "Expected matching float operands"
                | BinOp.Pow | BinOp.Atan2 | BinOp.Step ->
                    require (kind x = F32) "Expected float"
                    expect v (result F32)
                | BinOp.And | BinOp.Or | BinOp.Xor | BinOp.Shl | BinOp.LShr | BinOp.AShr ->
                    require (kind x <> F32) "Expected integer"
                    expect v (result (kind x))
                | _ ->
                    require (kind x <> Bool) "Invalid boolean arithmetic"
                    expect v (result (kind x))
            | Instr.Un(v,t,op,x) ->
                define v t
                let n = width types[x]
                let conversion src dst = require (kind types[x] = src && kind t = dst && width t = n) "Invalid conversion"
                match op with
                | UnOp.FToI | UnOp.BitcastFToI -> conversion F32 I32
                | UnOp.FToU | UnOp.BitcastFToU -> conversion F32 U32
                | UnOp.IToF | UnOp.BitcastIToF -> conversion I32 F32
                | UnOp.UToF | UnOp.BitcastUToF -> conversion U32 F32
                | UnOp.Length -> require (kind types[x] = F32 && t = Scalar F32) "Invalid length"
                | UnOp.UnpackHalf2x16 | UnOp.UnpackBfloat2x16 ->
                    require (types[x] = Scalar U32 && t = Vec(F32, 2)) "Invalid half/bf16 unpack"
                | UnOp.PackHalf2x16 ->
                    require (types[x] = Vec(F32, 2) && t = Scalar U32) "Invalid half pack"
                | UnOp.UnpackInt8x4 ->
                    require (types[x] = Scalar U32 && t = Vec(F32, 4)) "Invalid int8x4 unpack"
                | UnOp.Not -> conversion Bool Bool
                | UnOp.BitNot -> require (kind t = I32 || kind t = U32) "Expected integer"; expect x t
                | UnOp.Neg | UnOp.Abs | UnOp.Sign -> expect x t
                | _ -> conversion F32 F32
            | Instr.Extract(v,t,x,j) ->
                define v t
                require (j >= 0 && j < width types[x] && t = Scalar(kind types[x])) "Invalid extract"
            | Instr.Insert(v,t,x,j,y) ->
                define v t
                expect x t
                expect y (Scalar (kind t))
                require (j >= 0 && j < width t) "Invalid insert"
            | Instr.Compose(v,t,xs) ->
                define v t
                require (List.sumBy (fun x -> width types[x]) xs = width t && List.forall (fun x -> kind types[x] = kind t) xs) "Invalid compose"
            | Instr.Select(v,t,c,x,y) ->
                define v t
                expect x t
                expect y t
                require (kind types[c] = Bool && (width types[c] = 1 || width types[c] = width t)) "Invalid selection"
            | Instr.AllocLocal(v,t) -> define v t
            | Instr.LoadLocal(v,t,x) -> define v t; expect x t
            | Instr.StoreLocal(x,y) -> expect x types[y]
            | Instr.LoadInput(v,t,s) -> define v t; expect v inputs[s]
            | Instr.StoreOutput(s,v) -> expect v outputs[s]
            | Instr.StoreBuiltin(Builtin.Position,x) -> expect x (Vec(F32,4)); position <- true
            | Instr.StoreBuiltin(_,x) -> expect x (Scalar F32)
            | Instr.LoadBuiltin(v,t,b) ->
                define v t
                match b with
                | Builtin.FragCoord -> expect v (Vec(F32,4))
                | Builtin.FrontFacing -> expect v (Scalar Bool)
                | _ -> offset v
            | Instr.LoadUniform(v,t,_,_) -> define v t
            | Instr.LoadUniformOffset(v,t,_,_,o) | Instr.LoadBuffer(v,t,_,o) -> define v t; offset o
            | Instr.StoreBuffer(_,o,_) -> offset o
            | Instr.LoadShared(v,t,o) -> shared (); define v t; offset o
            | Instr.StoreShared(o,_) -> shared (); offset o
            | Instr.AtomicBuffer(v,t,_,_,o,x) | Instr.AtomicShared(v,t,_,o,x) ->
                match i with Instr.AtomicShared _ -> shared () | _ -> ()
                define v t
                offset o
                offset v
                expect x t
            | Instr.Dfdx(v,t,x) | Instr.Dfdy(v,t,x) ->
                define v t
                expect x t
                require (kind t = F32) "Expected float derivative"
                quad <- true
            | Instr.SampleTexture(v,t,_,uv) | Instr.SampleTextureWithSampler(v,t,_,_,uv)
            | Instr.SampleTextureLod(v,t,_,uv,_) | Instr.SampleTextureLodWithSampler(v,t,_,_,uv,_) ->
                define v t
                require (kind t = F32 && kind types[uv] = F32 && width types[uv] <= 3) "Invalid texture sample"
                match i with
                | Instr.SampleTextureLod(_,_,_,_,l) | Instr.SampleTextureLodWithSampler(_,_,_,_,_,l) -> expect l (Scalar F32)
                | _ -> if k.Stage = Fragment then quad <- true
            | Instr.SampleCubeWithSampler(v,t,_,_,_) -> define v t
            | Instr.TextureSize(v,t,_,l) -> define v t; offset l; require (width t <= 3 && (kind t = I32 || kind t = U32)) "Invalid texture size"
            | (Instr.LoadImage(v,_,_,c) | Instr.TexelFetch(v,_,_,c,_) | Instr.StoreImage(_,c,v)) as op ->
                match op with
                | Instr.LoadImage(_,ty,_,_) -> define v ty
                | Instr.TexelFetch(_,ty,_,_,l) -> define v ty; offset l
                | _ -> ()
                require (kind types[v] = F32 && width types[c] <= 3 && (kind types[c] = I32 || kind types[c] = U32)) "Invalid image access"
            | Instr.SubgroupShuffle(v,t,_,x,lane) ->
                require compute "SubgroupShuffle outside compute shader"
                define v t; expect x t; offset lane
            | Instr.SubgroupAdd(v,t,x) | Instr.SubgroupMax(v,t,x) ->
                require compute "Subgroup reduction outside compute shader"
                define v t; expect x t
            | Instr.SubgroupBroadcast(v,t,x,lane) ->
                require compute "SubgroupBroadcast outside compute shader"
                define v t; expect x t; offset lane
            | Instr.MatrixMulAcc(v,t,_,_,_,_,c) ->
                require compute "MatrixMulAcc outside compute shader"
                define v t; expect c t
        while scope.Count > outer do visible.Remove(scope.Pop()) |> ignore
    lower 0 (ResizeArray()) k.Body
    require (k.Stage <> Stage.Vertex || position) "Vertex shader does not write Position"
    let cubes = TextureOps.cubeBindings k
    { Kernel=k; Code=code.ToArray(); Jump=jump.ToArray(); Types=types; Constants=constants; InputCount=ni; OutputCount=no; Quad=quad
      CubeSamples=[| for t,s in TextureOps.cubeSamples k -> struct(t,s) |]
      FlatTextures=[| for t in k.Textures do if not (cubes.Contains t.Binding) then t.Binding |] }

// Checks every texture the shader may use, whether or not an invocation reaches the access.
let validateTextures (shader:Shader) (bindings:Bindings) =
    for struct(t,s) in shader.CubeSamples do
        match bindings[struct(0,t)] with
        | CubeMap _ -> ()
        | _ -> invalidOp "Expected cube texture"
        match bindings[struct(0,s)] with
        | Filter d when CubeRules.validSampler d -> ()
        | _ -> invalidOp "Unsupported cube sampler"
    for t in shader.FlatTextures do
        match bindings.TryGetValue(struct(0,t)) with
        | true,CubeMap _ -> invalidOp "Expected 2D texture"
        | _ -> ()

let validateLayout (layouts: BindGroupLayoutEntry[][]) entry (shader:Shader) =
    require (String.IsNullOrEmpty entry || entry = "main" || entry = shader.Kernel.Name) "Unknown entry point"
    let stage = match shader.Kernel.Stage with Stage.Vertex -> ShaderStage.Vertex | Fragment -> ShaderStage.Fragment | Compute _ -> ShaderStage.Compute
    let lookup s b =
        require (s >= 0 && s < layouts.Length && b >= 0) "Invalid descriptor set or binding"
        match layouts[s] |> Array.tryFind (fun e -> e.Binding = uint32 b) with
        | Some e when e.Visibility &&& stage <> ShaderStage.None -> e.Type
        | _ -> invalidOp "Missing or invisible shader binding"
    let check b t = require (lookup 0 b = t) "Binding type mismatch"
    for i in shader.Code do
        match i with
        | Instr.LoadUniform(_,_,s,b) | Instr.LoadUniformOffset(_,_,s,b,_) -> require (lookup s b = UniformBuffer) "Expected uniform buffer"
        | Instr.LoadBuffer(_,_,b,_) -> match lookup 0 b with StorageBuffer _ -> () | _ -> invalidOp "Expected storage buffer"
        | Instr.StoreBuffer(b,_,_) | Instr.AtomicBuffer(_,_,_,b,_,_) -> check b (StorageBuffer false)
        | Instr.LoadImage(_,_,b,_) | Instr.StoreImage(b,_,_) -> check b StorageTexture
        | Instr.SampleTexture(_,_,b,_) | Instr.SampleTextureLod(_,_,b,_,_) -> check b CombinedImageSampler
        | Instr.SampleTextureWithSampler(_,_,b,s,_) | Instr.SampleTextureLodWithSampler(_,_,b,s,_,_)
        | Instr.SampleCubeWithSampler(_,_,b,s,_) -> check b SampledTexture; check s Sampler
        | Instr.TextureSize(_,_,b,_) | Instr.TexelFetch(_,_,b,_,_) ->
            match lookup 0 b with SampledTexture | CombinedImageSampler -> () | _ -> invalidOp "Expected sampled texture"
        | _ -> ()
