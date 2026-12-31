/// Lower graphics stages to a single buffer-only compute dispatch. One lane
/// owns a pixel throughout the draw, so ordered blending and depth need no atomics.
module internal Gpu.ShaderRaster

open System
open System.Collections.Generic
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Device

// Group zero: packed color at 0, float depth at 1, resources at 2 and up.
// Buffer slices are (binding, byte offset, bytes available from offset).
type Sampled = { Binding:int; Offset:int; Width:int; Height:int; Format:TextureFormat }
type Draw = {
    Pipeline: RenderPipelineDescriptor
    VS: Kernel
    PS: Kernel option
    Width: int
    Height: int
    Viewport: single*single*single*single*single*single
    Scissor: int*int*int*int
    BlendConstant: Color4
    Vertices: (int*int*int) array
    Index: (int*int*IndexFormat) option
    Uniforms: Map<int*int,int*int*int>
    Textures: Map<int,Sampled>
    Samplers: Map<int,SamplerDescriptor>
    Count: int
    Instances: int
    First: int
    BaseVertex: int
    FirstInstance: int
}

let private check ok message = if not ok then invalidArg "draw" message
let private width = function Scalar _ -> 1 | Vec(_,n) -> n | Ptr _ -> invalidOp "Pointer input"
let private kind = function Scalar t | Vec(t,_) -> t | Ptr _ -> invalidOp "Pointer input"
let private i = Scalar I32
let private s = Scalar F32
let private b = Scalar Bool

// Scalarize while inlining. This also eliminates all the register shuffles
// for Compose/Extract and leaves only 32-bit accesses in the compute ABI.
type private Code() =
    let mutable next = 0
    let mutable code = ResizeArray<Instr>()
    let buffers = Dictionary<int,Ty>()
    let unsigned = HashSet<int>()
    let block f =
        let parent = code
        code <- ResizeArray()
        f ()
        let result = { Instrs = List.ofSeq code }
        code <- parent
        result
    let emit make =
        let v = next
        next <- next+1
        code.Add(make v)
        v
    let value ty make =
        let id = emit make
        if ty = Scalar U32 then unsigned.Add id |> ignore
        id
    member _.Id = emit (fun v -> Instr.LoadBuiltin(v,i,Builtin.GlobalInvocationIdX))
    member _.Branch cond yes no = code.Add(Instr.If(cond,block yes,block no))
    member c.When cond yes = c.Branch cond yes ignore
    member _.Loop body = code.Add(Instr.Loop(block body))
    member _.Control op = code.Add op
    member _.Const t x = value t (fun v -> Instr.Const(v,t,x))
    member c.I x = c.Const i (CI32 x)
    member c.F x = c.Const s (CF32 x)
    member _.Bin t op x y = value t (fun v -> Instr.Bin(v,t,op,x,y))
    member _.Un t op x = value t (fun v -> Instr.Un(v,t,op,x))
    member _.Sel t cond x y = value t (fun v -> Instr.Select(v,t,cond,x,y))
    member c.Signed x =
        if unsigned.Contains x then c.Un i UnOp.BitcastFToI (c.Un s UnOp.BitcastUToF x) else x
    member _.Local t = emit (fun v -> Instr.AllocLocal(v,t))
    member _.Read t slot = value t (fun v -> Instr.LoadLocal(v,t,slot))
    member _.Write slot x = code.Add(Instr.StoreLocal(slot,x))
    member _.Load t binding offset =
        buffers[binding] <- t
        value t (fun v -> Instr.LoadBuffer(v,t,binding,offset))
    member _.Store t binding offset x =
        buffers[binding] <- t
        code.Add(Instr.StoreBuffer(binding,offset,x))
    member c.Add x y = c.Bin s BinOp.Add x y
    member c.Sub x y = c.Bin s BinOp.Sub x y
    member c.Mul x y = c.Bin s BinOp.Mul x y
    member c.Div x y = c.Bin s BinOp.Div x y
    member c.Cmp op x y = c.Bin b op x y
    member c.And x y = c.Cmp BinOp.And x y
    member c.Or x y = c.Cmp BinOp.Or x y
    member c.Offset x n = if n = 0 then x else c.Bin i BinOp.Add x (c.I n)
    member c.Scale x n = if n = 1 then x else c.Bin i BinOp.Mul x (c.I n)
    member c.Clamp t x lo hi = c.Bin t BinOp.Min (c.Bin t BinOp.Max x lo) hi
    member c.Saturate x = c.Clamp s x (c.F 0.f) (c.F 1.f)
    member c.InRange x lo hi = c.And (c.Cmp BinOp.Ge x lo) (c.Cmp BinOp.Le x hi)
    member _.Finish() =
        code.Add Instr.Return
        { Name="main"; Stage=Compute(64,1,1); Inputs=[]; Outputs=[]; Uniforms=[]; Textures=[]
          Buffers=[for (n,t) in (let a = ResizeArray() in (for KeyValue(n,t) in buffers do a.Add(n,t)); a.ToArray() |> Array.sortBy fst) -> { Binding=n; Name = "bo" + string n; ElementTy=t }]
          SharedBytes=0; NextId=next; Body={ Instrs=List.ofSeq code } }

let clearKernel (pixels:int) (value:uint32) =
    check (pixels > 0 && pixels <= Int32.MaxValue/4) "Invalid clear size"
    let c = Code()
    let id = c.Id
    c.When (c.Cmp BinOp.Lt id (c.I pixels)) (fun () -> c.Store i 0 (c.Scale id 4) (c.I (int value)))
    c.Finish()

let private shift format n =
    match format with
    | RGBA8Unorm -> 8*n
    | BGRA8Unorm -> 8*(if n < 3 then 2-n else n)
    | _ -> invalidArg "format" "Expected a linear RGBA8 or BGRA8 target"

let private unpack (c:Code) format word n =
    let k = shift format n
    let x = if k = 0 then word else c.Bin i BinOp.LShr word (c.I k)
    let channel = c.Bin i BinOp.And x (c.I 255)
    c.Mul (c.Un s UnOp.IToF channel) (c.F (1.f/255.f))

let private blend (c:Code) (target:ColorTargetState) (constant:Color4) dst (src:int[]) =
    let dest = Array.init 4 (fun n -> lazy (unpack c target.Format dst n))
    let channel n =
        let factor = function
            | Zero -> c.F 0.f | One -> c.F 1.f
            | Src -> src[n] | OneMinusSrc -> c.Sub (c.F 1.f) src[n]
            | Dst -> dest[n].Value | OneMinusDst -> c.Sub (c.F 1.f) dest[n].Value
            | SrcAlpha -> src[3] | OneMinusSrcAlpha -> c.Sub (c.F 1.f) src[3]
            | DstAlpha -> dest[3].Value | OneMinusDstAlpha -> c.Sub (c.F 1.f) dest[3].Value
            | (Constant | OneMinusConstant) as f ->
                let x = [|constant.R;constant.G;constant.B;constant.A|].[n]
                c.F (if f = Constant then x else 1.f-x)
        match target.Blend with
        | Option.None -> src[n]
        | Some state ->
            let comp = if n = 3 then state.Alpha else state.Color
            match comp.Operation with
            | BlendOperation.Min -> c.Bin s BinOp.Min src[n] dest[n].Value
            | BlendOperation.Max -> c.Bin s BinOp.Max src[n] dest[n].Value
            | op ->
                let term f value = if f = Zero then c.F 0.f elif f = One then value() else c.Mul (value()) (factor f)
                let a = term comp.SrcFactor (fun () -> src[n])
                let d = term comp.DstFactor (fun () -> dest[n].Value)
                if op = Add then c.Add a d elif op = Subtract then c.Sub a d else c.Sub d a
    let mutable mask = 0
    let mutable packed = c.I 0
    for n = 0 to 3 do
        if uint32 target.WriteMask &&& (1u <<< n) <> 0u then
            let k = shift target.Format n
            mask <- mask ||| (255 <<< k)
            let x = c.Add (c.Mul (c.Saturate (channel n)) (c.F 255.f)) (c.F 0.5f)
            let bits = c.Un i UnOp.FToI x
            packed <- c.Bin i BinOp.Or packed (if k=0 then bits else c.Bin i BinOp.Shl bits (c.I k))
    if mask = -1 then packed else c.Bin i BinOp.Or packed (c.Bin i BinOp.And dst (c.I (~~~mask)))

let private texel (c:Code) (tex:Sampled) x y =
    check (tex.Width > 0 && tex.Height > 0 && tex.Offset >= 0 && tex.Offset%4=0 &&
           int64 tex.Width * int64 tex.Height <= int64 ((Int32.MaxValue-tex.Offset)/4)) "Invalid sampled image"
    let index = c.Bin i BinOp.Add (c.Scale y tex.Width) x
    let word = c.Load i tex.Binding (c.Offset (c.Scale index 4) tex.Offset)
    Array.init 4 (unpack c tex.Format word)

let private sample (c:Code) (tex:Sampled) (sampler:SamplerDescriptor) (uv:int[]) lod =
    check sampler.Compare.IsNone "Comparison sampling requires a depth image"
    let filtered linear =
        let axis mode size coord =
            let p = c.Mul coord (c.F (single size))
            let p = if linear then c.Sub p (c.F 0.5f) else p
            let origin = c.Un s UnOp.Floor p
            let wrap x =
                let raw =
                    match mode with
                    | ClampToEdge -> c.Un i UnOp.FToI x
                    | Repeat | MirrorRepeat ->
                        let period = c.F (single size * (if mode=Repeat then 1.f else 2.f))
                        let r = c.Sub x (c.Mul period (c.Un s UnOp.Floor (c.Div x period)))
                        let z = c.Un i UnOp.FToI r
                        if mode=Repeat then z else c.Bin i BinOp.Min z (c.Bin i BinOp.Sub (c.I (2*size-1)) z)
                // Clamp the final integer even for non-finite coordinates and rounding at seams.
                c.Clamp i raw (c.I 0) (c.I (size-1))
            let a = wrap origin
            if linear then a,wrap (c.Add origin (c.F 1.f)),c.Sub p origin else a,a,a
        let x,u,fx = axis sampler.AddressModeU tex.Width uv[0]
        let y,v,fy = axis sampler.AddressModeV tex.Height uv[1]
        let fetch = texel c tex
        if not linear then fetch x y else
        let lerp t = arrayMap2 (fun a d -> c.Add a (c.Mul t (c.Sub d a)))
        lerp fy (lerp fx (fetch x y) (fetch u y)) (lerp fx (fetch x v) (fetch u v))
    match lod with
    | Some level when sampler.MagFilter <> sampler.MinFilter ->
        let minify = c.Cmp BinOp.Gt level (c.F 0.f)
        arrayMap2 (c.Sel s minify) (filtered (sampler.MinFilter=Linear)) (filtered (sampler.MagFilter=Linear))
    | _ ->
        check (lod.IsSome || sampler.MagFilter=sampler.MinFilter) "Implicit derivatives require matching min/mag filters"
        filtered (sampler.MagFilter=Linear)

let private vertexInput (c:Code) (d:Draw) vertex instance location ty =
    let slot,layout,a =
        let mutable found : (int * VertexBufferLayout * VertexAttribute) option = Option.None
        for n = 0 to d.Pipeline.VertexBuffers.Length - 1 do
            if found.IsNone then
                let layout = d.Pipeline.VertexBuffers.[n]
                for attr in layout.Attributes do
                    if found.IsNone && int attr.ShaderLocation = location then
                        found <- Some(n, layout, attr)
        match found with
        | Some res -> res
        | Option.None -> invalidOp "Missing vertex attribute"
    let binding,offset,length = d.Vertices[slot]
    let count,scalar =
        match a.Format with
        | Float32 -> 1,F32 | Float32x2 -> 2,F32 | Float32x3 -> 3,F32 | Float32x4 | Unorm8x4 -> 4,F32
        | VertexFormat.Int32 -> 1,I32 | Int32x2 -> 2,I32 | Int32x3 -> 3,I32 | Int32x4 -> 4,I32
        | VertexFormat.Uint32 -> 1,U32 | Uint32x2 -> 2,U32 | Uint32x3 -> 3,U32 | Uint32x4 -> 4,U32
    let bytes = if a.Format=Unorm8x4 then 4 else count*4
    check (scalar=kind ty && offset>=0 && offset%4=0 && length>=bytes && length<=Int32.MaxValue-offset &&
           a.Offset<=uint64 (length-bytes) && a.Offset%4UL=0UL && layout.ArrayStride<=uint64 Int32.MaxValue && layout.ArrayStride%4UL=0UL) "Invalid vertex input"
    let stride = int layout.ArrayStride
    let index = if layout.StepMode=Instance then instance else vertex
    let baseOffset = offset+int a.Offset
    let valid,address =
        if stride=0 then Option.None,c.I baseOffset else
        let ok = c.InRange index (c.I 0) (c.I ((length-bytes-int a.Offset)/stride))
        Some ok,c.Offset (c.Scale (c.Sel i ok index (c.I 0)) stride) baseOffset
    let literal n = match scalar with F32 -> c.F (single n) | U32 -> c.Const (Scalar U32) (CU32 (uint32 n)) | _ -> c.I n
    let packed = lazy (c.Load i binding address)
    Array.init (width ty) (fun k ->
        if k>=count then literal (if k=3 then 1 else 0) else
        let v = if a.Format=Unorm8x4 then unpack c RGBA8Unorm packed.Value k else c.Load (Scalar scalar) binding (c.Offset address (4*k))
        match valid with Some ok -> c.Sel (Scalar scalar) ok v (literal 0) | _ -> v)

let private uniform (c:Code) (d:Draw) ty set binding dynamicOffset =
    let bo,start,length = d.Uniforms[set,binding]
    let last = length - 4*width ty
    check (last>=0 && start>=0 && start%4=0 && length<=Int32.MaxValue-start) "Invalid uniform range"
    let address,valid =
        match dynamicOffset with
        | Option.None -> c.I start,Option.None
        | Some off ->
            let ok = c.And (c.InRange off (c.I 0) (c.I last)) (c.Cmp BinOp.Eq (c.Bin i BinOp.And off (c.I 3)) (c.I 0))
            c.Offset (c.Sel i ok off (c.I 0)) start,Some ok
    let t = Scalar(kind ty)
    Array.init (width ty) (fun n ->
        let value = c.Load t bo (c.Offset address (n*4))
        match valid with
        | Option.None -> value
        | Some ok ->
            let zero = match kind ty with F32 -> CF32 0.f | I32 -> CI32 0 | U32 -> CU32 0u | Bool -> CBool false
            c.Sel t ok value (c.Const t zero))

let private stage (c:Code) (d:Draw) (shader:Kernel) input builtin initialDepth =
    let values = Dictionary<int,int[]>()
    let get id = values[id]
    let scalar id = (get id)[0]
    let put id xs = values[id] <- xs
    let rec contains predicate block =
        block.Instrs |> List.exists (fun op ->
            predicate op ||
            (match op with
             | Instr.If(_,a,z) -> contains predicate a || contains predicate z
             | Instr.Loop a -> contains predicate a
             | _ -> false))
    // A return exits only the inlined stage, never the pixel or triangle loop.
    // Drop top-level returns (frontends may emit a second implicit one).
    let rec takeBeforeReturn acc = function
        | [] -> List.rev acc
        | Instr.Return :: _ -> List.rev acc
        | x :: rest -> takeBeforeReturn (x :: acc) rest
    let body = { Instrs = takeBeforeReturn [] shader.Body.Instrs }
    let exits = contains (function Instr.Discard | Instr.Return -> true | _ -> false)
    let early = exits body
    let conditional = early || (body.Instrs |> List.exists (function Instr.If _ | Instr.Loop _ -> true | _ -> false))
    let unwind =
        if early && contains (function Instr.Loop inner -> exits inner | _ -> false) body then
            let slot = c.Local b
            c.Write slot (c.Const b (CBool false))
            Some slot
        else Option.None
    let discard =
        if contains ((=) Instr.Discard) body then
            let slot = c.Local b
            c.Write slot (c.Const b (CBool true))
            Some slot
        else Option.None
    let outputs = Dictionary<int,int[]>()
    let allocate location ty = outputs[location] <- Array.init (width ty) (fun _ -> c.Local (Scalar(kind ty)))
    if conditional then
        for o in shader.Outputs do allocate o.Index o.Ty
        if shader.Stage=Stage.Vertex then allocate -1 (Vec(F32,4))
        elif contains (function Instr.StoreBuiltin(Builtin.FragDepth,_) -> true | _ -> false) body then
            allocate -1 s
            c.Write outputs[-1].[0] initialDepth
    let store n id = if conditional then arrayIter2 c.Write outputs[n] (get id) else outputs[n] <- get id
    let lane (xs:int[]) n = if xs.Length=1 then xs[0] else xs[n]
    let dot x y = arrayMap2 c.Mul x y |> arrayReduce c.Add
    let unary ty op xs =
        match op with
        | UnOp.Length -> [|c.Un s UnOp.Sqrt (dot xs xs)|]
        | UnOp.Normalize -> let r = c.Un s UnOp.Rsqrt (dot xs xs) in Array.map (c.Mul r) xs
        | _ -> Array.map (c.Un (Scalar(kind ty)) op) xs
    let binary ty op x y =
        match op with
        | BinOp.Dot -> [|dot x y|]
        | BinOp.Distance -> let v = arrayMap2 c.Sub x y in [|c.Un s UnOp.Sqrt (dot v v)|]
        | BinOp.Reflect -> let k = c.Mul (c.F 2.f) (dot x y) in arrayMap2 (fun a n -> c.Sub a (c.Mul k n)) x y
        | BinOp.Cross -> Array.init 3 (fun n ->
            let j,k = (n+1)%3,(n+2)%3
            c.Sub (c.Mul x[j] y[k]) (c.Mul x[k] y[j]))
        | _ -> Array.init (width ty) (fun n -> c.Bin (Scalar(kind ty)) op (lane x n) (lane y n))
    let sampleAt v t tb sb uv lod =
        let rgba = sample c d.Textures[tb] d.Samplers[sb] (get uv) lod
        put v rgba[..width t-1]
    let rec lower block =
        for op in block.Instrs do
            match op with
            | Instr.Const(v,t,CVec xs) -> put v (xs |> List.map (c.Const (Scalar(kind t))) |> List.toArray)
            | Instr.Const(v,t,x) -> put v [|c.Const t x|]
            | Instr.LoadInput(v,t,n) -> put v (input n t)
            | Instr.LoadBuiltin(v,t,n) -> put v (builtin n t)
            | Instr.StoreOutput(n,x) -> store n x
            | Instr.StoreBuiltin(Builtin.Position,x) | Instr.StoreBuiltin(Builtin.FragDepth,x) -> store -1 x
            | Instr.Bin(v,t,op,x,y) -> put v (binary t op (get x) (get y))
            | Instr.Un(v,t,op,x) -> put v (unary t op (get x))
            | Instr.Select(v,t,cond,x,y) -> put v (Array.init (width t) (fun n -> c.Sel (Scalar(kind t)) (lane (get cond) n) (lane (get x) n) (lane (get y) n)))
            | Instr.Extract(v,_,x,k) -> put v [|(get x)[k]|]
            | Instr.Insert(v,_,x,k,y) ->
                let xs = Array.copy (get x)
                xs[k] <- scalar y
                put v xs
            | Instr.Compose(v,_,xs) -> put v (Array.concat (Seq.map get xs))
            | Instr.AllocLocal(v,t) -> put v (Array.init (width t) (fun _ -> c.Local (Scalar(kind t))))
            | Instr.LoadLocal(v,t,slot) -> put v (Array.map (c.Read (Scalar(kind t))) (get slot))
            | Instr.StoreLocal(slot,x) -> arrayIter2 c.Write (get slot) (get x)
            | Instr.LoadUniform(v,t,set,slot) -> put v (uniform c d t set slot Option.None)
            | Instr.LoadUniformOffset(v,t,set,slot,off) -> put v (uniform c d t set slot (Some(c.Signed (scalar off))))
            | Instr.SampleTexture(v,t,tb,uv) -> sampleAt v t tb tb uv Option.None
            | Instr.SampleTextureWithSampler(v,t,tb,sb,uv) -> sampleAt v t tb sb uv Option.None
            | Instr.SampleTextureLod(v,t,tb,uv,lod) -> sampleAt v t tb tb uv (Some(scalar lod))
            | Instr.SampleTextureLodWithSampler(v,t,tb,sb,uv,lod) -> sampleAt v t tb sb uv (Some(scalar lod))
            | Instr.TextureSize(v,_,tb,_) -> let tex = d.Textures[tb] in put v [|c.I tex.Width;c.I tex.Height|]
            | Instr.TexelFetch(v,t,tb,coord,lod) ->
                let tex,xy = d.Textures[tb],Array.map c.Signed (get coord)
                let x,y = c.Clamp i xy[0] (c.I 0) (c.I (tex.Width-1)),c.Clamp i xy[1] (c.I 0) (c.I (tex.Height-1))
                let valid = c.And (c.Cmp BinOp.Eq (c.Signed (scalar lod)) (c.I 0)) (c.And (c.Cmp BinOp.Eq x xy[0]) (c.Cmp BinOp.Eq y xy[1]))
                let rgba = texel c tex x y
                put v (Array.init (width t) (fun n -> c.Sel s valid rgba[n] (c.F 0.f)))
            | Instr.If(test,yes,no) -> c.Branch (scalar test) (fun () -> lower yes) (fun () -> lower no)
            | Instr.Loop inner ->
                c.Loop (fun () -> lower inner)
                if unwind.IsSome && exits inner then
                    c.When (c.Read b unwind.Value) (fun () -> c.Control Instr.Break)
            | Instr.Break | Instr.Continue -> c.Control op
            | Instr.Discard | Instr.Return ->
                if op=Instr.Discard then c.Write discard.Value (c.Const b (CBool false))
                unwind |> Option.iter (fun slot -> c.Write slot (c.Const b (CBool true)))
                c.Control Instr.Break
            | _ -> invalidArg "shader" "Unsupported graphics instruction"
    if early then c.Loop (fun () -> lower body; c.Control Instr.Break)
    else lower body
    let read n t = if conditional then Array.map (c.Read (Scalar(kind t))) outputs[n] else outputs[n]
    let special = if outputs.ContainsKey -1 then read -1 s else [|initialDepth|]
    let result = shader.Outputs |> List.map (fun o -> o.Index,read o.Index o.Ty) |> Map.ofList
    special,result,Option.map (c.Read b) discard

let private vertex (c:Code) (d:Draw) instance cursor =
    let n = c.Offset cursor d.First
    let vertex =
        match d.Index with
        | Option.None -> n
        | Some(bo,start,format) ->
            let raw =
                match format with
                | IndexFormat.Uint32 -> c.Load i bo (c.Offset (c.Scale n 4) start)
                | IndexFormat.Uint16 ->
                    let address = c.Offset (c.Scale n 2) start
                    let word = c.Load i bo (c.Bin i BinOp.And address (c.I -4))
                    let shift = c.Scale (c.Bin i BinOp.And address (c.I 2)) 8
                    c.Bin i BinOp.And (c.Bin i BinOp.LShr word shift) (c.I 65535)
            c.Offset raw d.BaseVertex
    let builtin which ty =
        let value = match which with Builtin.VertexIndex -> vertex | Builtin.InstanceIndex -> instance | _ -> invalidOp "Invalid vertex builtin"
        if ty=Scalar U32 then [|c.Un ty UnOp.BitcastFToU (c.Un s UnOp.BitcastIToF value)|] else [|value|]
    let p,vary,_ = stage c d d.VS (vertexInput c d vertex instance) builtin -1
    check (p.Length=4) "Vertex shader must write position"
    p,vary

let private fragment (c:Code) (d:Draw) color depth front fx fy z area (wa,wb,wc) (a:Map<int,int[]>,bb:Map<int,int[]>,cc:Map<int,int[]>) =
    let sum = c.Add (c.Add wa wb) wc
    // Anchor the interpolant at vertex A: a constant attribute must stay
    // constant even when the hardware reciprocal is only approximate.
    let weights =
        match d.PS with
        | Some shader when shader.Inputs |> List.exists (fun x -> kind x.Ty=F32) ->
            let one = c.F 1.f
            let r = c.Div one sum
            let inverse = c.Add r (c.Mul r (c.Sub one (c.Mul r sum)))
            c.Mul wb inverse,c.Mul wc inverse
        | _ -> -1,-1
    let u,v = weights
    let input n t =
        if kind t<>F32 then a[n] else
        Array.init (width t) (fun k ->
            let origin = a[n].[k]
            c.Add origin (c.Add (c.Mul u (c.Sub bb[n].[k] origin)) (c.Mul v (c.Sub cc[n].[k] origin))))
    let builtin which _ =
        match which with
        | Builtin.FragCoord -> [|fx;fy;z;c.Div sum area|]
        | Builtin.FrontFacing -> [|front|]
        | _ -> invalidOp "Invalid fragment builtin"
    let output,rgba,alive =
        match d.PS with
        | Some shader -> stage c d shader input builtin z
        | Option.None -> [|z|],Map.empty,Option.None
    let value = if output[0]=z then z else c.Saturate output[0]
    let test =
        match d.Pipeline.DepthStencil with
        | Option.None -> alive
        | Some ds ->
            let cmp op = c.Cmp op value (c.Read s depth)
            let pass =
                match ds.DepthCompare with
                | Never -> c.Const b (CBool false) | Always -> c.Const b (CBool true)
                | Less -> cmp BinOp.Lt | LessEqual -> cmp BinOp.Le | Greater -> cmp BinOp.Gt
                | GreaterEqual -> cmp BinOp.Ge | Equal -> cmp BinOp.Eq | NotEqual -> cmp BinOp.Ne
            Some (match alive with Some flag -> c.And flag pass | _ -> pass)
    let commit () =
        if d.Pipeline.DepthStencil |> Option.exists (fun ds -> ds.DepthWriteEnabled) then c.Write depth value
        match Map.tryFind 0 rgba with
        | Some src ->
            let target = d.Pipeline.Targets[0]
            let src = if src.Length=4 then src else Array.init 4 (fun k -> if k<src.Length then src[k] else c.F (if k=3 then 1.f else 0.f))
            c.Write color (blend c target d.BlendConstant (c.Read i color) src)
        | _ -> ()
    match test with Some ok -> c.When ok commit | _ -> commit()

let private rasterize (c:Code) (d:Draw) color depth instance cursor fx fy x y =
    let prim = d.Pipeline.Primitive
    let a,va = vertex c d instance cursor
    let p,vp = vertex c d instance (c.Offset cursor 1)
    let q,vq = vertex c d instance (c.Offset cursor 2)
    // Homogeneous edge planes, as in ComputeRaster.kernel, but in the
    // device's positive-height viewport (+Y down). No division by vertex W.
    let edge (u:int[]) (v:int[]) =
        let det j k = c.Sub (c.Mul u[j] v[k]) (c.Mul u[k] v[j])
        det 1 3,det 3 0,det 0 1
    let eval (u,v,w) m n r = c.Add (c.Add (c.Mul u m) (c.Mul v n)) (c.Mul w r)
    let pq = edge p q
    let det = eval pq a[0] a[1] a[3]
    let zero,one = c.F 0.f,c.F 1.f
    let sign = c.Sel s (c.Cmp BinOp.Lt det zero) (c.F -1.f) one
    let area = c.Mul sign det
    let facing =
        if prim.Topology=TriangleStrip then
            let odd = c.Cmp BinOp.Ne (c.Bin i BinOp.And cursor (c.I 1)) (c.I 0)
            c.Sel s odd (c.Sub zero det) det
        else det
    let front = c.Cmp (if prim.FrontFace=CCW then BinOp.Lt else BinOp.Gt) facing zero
    let weight ((u,v,_) as plane) =
        let e = c.Mul sign (eval plane x y one)
        let dx,negDy = c.Mul sign v,c.Mul sign u
        let inclusive = c.Or (c.Cmp BinOp.Gt negDy zero) (c.And (c.Cmp BinOp.Eq negDy zero) (c.Cmp BinOp.Gt dx zero))
        e,c.Or (c.Cmp BinOp.Gt e zero) (c.And (c.Cmp BinOp.Eq e zero) inclusive)
    let wa,ia = weight pq
    let wb,ib = weight (edge q a)
    let wc,ic = weight (edge a p)
    let valid = c.Cmp BinOp.Gt area zero
    let visible = match prim.CullMode with Back -> c.And valid front | Front -> c.And valid (c.Un b UnOp.Not front) | _ -> valid
    c.When (c.And (c.And ia ib) (c.And ic visible)) (fun () ->
        let numerator = eval (wa,wb,wc) a[2] p[2] q[2]
        c.When (c.InRange numerator zero area) (fun () ->
            // Correct the quotient using its residual. Approximate divide
            // otherwise perturbs depth equalities, including the far plane.
            let invArea = c.Div one area
            let approx = c.Mul numerator invArea
            let z = c.Add approx (c.Mul invArea (c.Sub numerator (c.Mul area approx)))
            let _,_,_,_,near,far = d.Viewport
            let z = if near=0.f && far=1.f then z else c.Add (c.F near) (c.Mul z (c.F (far-near)))
            fragment c d color depth front fx fy z area (wa,wb,wc) (va,vp,vq)))

// Expand matrix products once per draw kernel; the vertex stage is inlined three times.
// Matrix-free shaders come back unchanged and keep the original draw.
let private lowerMatrices (d:Draw) =
    let vs = Lower.matrixProducts d.VS
    let d = if obj.ReferenceEquals(vs,d.VS) then d else { d with VS=vs }
    match d.PS with
    | Some shader ->
        let ps = Lower.matrixProducts shader
        if obj.ReferenceEquals(ps,shader) then d else { d with PS=Some ps }
    | Option.None -> d

let drawKernel (d:Draw) =
    let vx,vy,vw,vh,_,_ = d.Viewport
    let sx,sy,sw,sh = d.Scissor
    check (d.Width>0 && d.Height>0 && int64 d.Width*int64 d.Height <= int64 (Int32.MaxValue/4)) "Invalid framebuffer"
    check (vw>0.f && vh>0.f && sx>=0 && sy>=0 && sw>=0 && sh>=0 && sx<=d.Width-sw && sy<=d.Height-sh) "Invalid viewport/scissor"
    check (d.VS.Stage=Stage.Vertex && Option.forall (fun k -> k.Stage=Fragment) d.PS) "Invalid shader stage"
    check (d.Pipeline.Targets.Length<=1 && (d.PS.IsSome || d.Pipeline.Targets.Length=0)) "Expected at most one color target"
    check (Option.forall (fun (ds:DepthStencilState) -> ds.Format=Depth32Float) d.Pipeline.DepthStencil) "Expected Depth32Float"
    check (d.Count>=0 && d.Instances>=0 && d.First>=0 && d.First<=Int32.MaxValue-d.Count) "Invalid draw range"
    let step = match d.Pipeline.Primitive.Topology with TriangleList -> 3 | TriangleStrip -> 1 | _ -> invalidArg "draw" "Expected triangles"
    let d = lowerMatrices d
    let c = Code()
    let id = c.Id
    let row = c.Bin i BinOp.Div id (c.I d.Width)
    let col = c.Bin i BinOp.Sub id (c.Scale row d.Width)
    let center n = c.Add (c.Un s UnOp.IToF n) (c.F 0.5f)
    let fx,fy = center col,center row
    let axis pos origin size = c.Sub (c.Mul (c.Sub pos (c.F origin)) (c.F (2.f/size))) (c.F 1.f)
    let x,y = axis fx vx vw,axis fy vy vh
    let active = c.And (c.InRange col (c.I sx) (c.I (sx+sw-1))) (c.InRange row (c.I sy) (c.I (sy+sh-1)))
    let inside z = c.InRange z (c.F -1.f) (c.F 1.f)
    c.When (c.And active (c.And (inside x) (inside y))) (fun () ->
        let pixel = c.Scale id 4
        let state t binding =
            let slot = c.Local t
            c.Write slot (c.Load t binding pixel)
            slot
        let color = if d.Pipeline.Targets.Length>0 then state i 0 else -1
        let depth = if d.Pipeline.DepthStencil.IsSome then state s 1 else -1
        let repeat count stride body =
            if count>0 && count<=stride then body (c.I 0)
            elif count>0 then
                let slot = c.Local i
                c.Write slot (c.I 0)
                c.Loop (fun () ->
                    let n = c.Read i slot
                    c.When (c.Cmp BinOp.Ge n (c.I count)) (fun () -> c.Control Instr.Break)
                    body n
                    c.Write slot (c.Offset n stride))
        repeat d.Instances 1 (fun inst ->
            let instance = c.Offset inst d.FirstInstance
            repeat (d.Count-2) step (fun cursor -> rasterize c d color depth instance cursor fx fy x y))
        if color>=0 then c.Store i 0 pixel (c.Read i color)
        if d.Pipeline.DepthStencil |> Option.exists (fun ds -> ds.DepthWriteEnabled) then c.Store s 1 pixel (c.Read s depth))
    c.Finish()
