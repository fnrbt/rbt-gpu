module internal Rbt.Gpu.Software.Raster

open System
open System.Numerics
open System.Collections.Generic
open Rbt.Gpu.Device
open Gpu.Ir
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Shader
open Rbt.Gpu.Software.Execution

type Pipeline = { Desc: RenderPipelineDescriptor; VS: Shader; FS: Shader option }
type Target = { Colors: Image[]; Depth: Image option; W: int; H: int }
type Viewport = { X: float32; Y: float32; W: float32; H: float32; Near: float32; Far: float32 }
type Scissor = { Left: int; Top: int; Right: int; Bottom: int }
type Draw = {
    Pipeline: Pipeline
    Bindings: Bindings
    Vertices: Slice[]
    Indices: (IndexFormat * Slice) option
    Viewport: Viewport
    Scissor: Scissor
    Blend: Vector4
    Count: int
    Instances: int
    First: uint32
    Base: int
    FirstInstance: uint32
}

let private attributeType = function
    | Float32 -> Scalar F32 | Float32x2 -> Vec(F32,2) | Float32x3 -> Vec(F32,3) | Float32x4 | Unorm8x4 -> Vec(F32,4)
    | VertexFormat.Int32 -> Scalar I32 | Int32x2 -> Vec(I32,2) | Int32x3 -> Vec(I32,3) | Int32x4 -> Vec(I32,4)
    | VertexFormat.Uint32 -> Scalar U32 | Uint32x2 -> Vec(U32,2) | Uint32x3 -> Vec(U32,3) | Uint32x4 -> Vec(U32,4)

let pipeline (desc:RenderPipelineDescriptor) layouts vs fs =
    require (vs.Kernel.Stage = Stage.Vertex) "Expected vertex shader"
    validateLayout layouts desc.VertexEntryPoint vs
    let attrs = Dictionary<uint32,Ty>()
    let buffers = desc.VertexBuffers |> Array.map (fun b ->
        require (b.ArrayStride <= uint64 Int32.MaxValue) "Invalid vertex stride"
        for a in b.Attributes do
            require (a.ShaderLocation < 64u && a.Offset <= uint64 Int32.MaxValue && attrs.TryAdd(a.ShaderLocation,attributeType a.Format)) "Invalid vertex attribute"
        { b with Attributes=Array.copy b.Attributes })
    for i in vs.Kernel.Inputs do
        match attrs.TryGetValue(uint32 i.Index) with
        | true,t when i.Ty = t -> ()
        | _ -> invalidOp "Missing or incompatible vertex input"
    for t in desc.Targets do require (not (depthFormat t.Format) && uint32 t.WriteMask <= 15u) "Invalid color target"
    desc.DepthStencil |> Option.iter (fun d -> require (depthFormat d.Format) "Invalid depth target")
    match fs with
    | Some f ->
        require (f.Kernel.Stage = Fragment) "Expected fragment shader"
        validateLayout layouts desc.FragmentEntryPoint f
        for i in f.Kernel.Inputs do
            require (vs.Kernel.Outputs |> List.exists (fun o -> o.Index = i.Index && o.Ty = i.Ty)) "Mismatched vertex/fragment interface"
        for o in f.Kernel.Outputs do require (o.Index < desc.Targets.Length && kind o.Ty = F32) "Invalid fragment target"
    | Option.None -> require (desc.Targets.Length = 0) "Color pipeline requires fragment shader"
    { VS=vs; FS=fs; Desc={desc with VertexBuffers=buffers; Targets=Array.copy desc.Targets; BindGroupLayouts=Array.copy desc.BindGroupLayouts} }

let compatible (p:Pipeline) (target:Target) =
    require (p.Desc.Targets.Length = target.Colors.Length && Array.forall2 (fun (a:ColorTargetState) (b:Image) -> a.Format = b.Format) p.Desc.Targets target.Colors) "Mismatched color attachments"
    match p.Desc.DepthStencil,target.Depth with
    | Some d,Some t when d.Format = t.Format -> ()
    | Option.None,_ -> ()
    | _ -> invalidOp "Missing or incompatible depth attachment"

let private compareDepth op a b =
    match op with
    | Never -> false | Less -> a < b | Equal -> a = b | LessEqual -> a <= b
    | Greater -> a > b | NotEqual -> a <> b | GreaterEqual -> a >= b | Always -> true

let private factor f (src:Vector4) (dst:Vector4) (constant:Vector4) =
    match f with
    | Zero -> Vector4.Zero | One -> Vector4.One
    | Src -> src | OneMinusSrc -> Vector4.One-src
    | Dst -> dst | OneMinusDst -> Vector4.One-dst
    | SrcAlpha -> Vector4(src.W) | OneMinusSrcAlpha -> Vector4(1f-src.W)
    | DstAlpha -> Vector4(dst.W) | OneMinusDstAlpha -> Vector4(1f-dst.W)
    | Constant -> constant | OneMinusConstant -> Vector4.One-constant

let private blend (state:BlendComponent) src dst constant =
    match state.Operation with
    | BlendOperation.Min -> Vector4.Min(src,dst)
    | BlendOperation.Max -> Vector4.Max(src,dst)
    | op ->
        let a = src * factor state.SrcFactor src dst constant
        let b = dst * factor state.DstFactor src dst constant
        if op = BlendOperation.Add then a+b elif op = Subtract then a-b else b-a

let private store (d:Draw) (target:Target) x y z (outputs:Vector4[]) =
    let pass =
        match d.Pipeline.Desc.DepthStencil,target.Depth with
        | Some ds,Some t ->
            let depth = Math.Clamp(z,0f,1f)
            let rounded =
                match t.Format with
                | Depth16Unorm -> round (depth*65535f)/65535f
                | Depth24Plus | Depth24PlusStencil8 -> round (depth*16777215f)/16777215f
                | _ -> depth
            let ok = compareDepth ds.DepthCompare rounded (t.Read(x,y).X)
            if ok && ds.DepthWriteEnabled then t.Write(x,y,scalar rounded,ColorWriteMask.All)
            ok
        | _ -> true
    if pass then
        match d.Pipeline.FS with
        | Option.None -> ()
        | Some f ->
            for o in f.Kernel.Outputs do
                let t = target.Colors[o.Index]
                let state = d.Pipeline.Desc.Targets[o.Index]
                let src = outputs[o.Index]
                let mutable result = src
                match state.Blend with
                | Option.None -> ()
                | Some b ->
                    let dst = t.Read(x,y)
                    result <- blend b.Color src dst d.Blend
                    result.W <- (blend b.Alpha src dst d.Blend).W
                t.Write(x,y,result,state.WriteMask)

[<Struct>]
type private Vertex = { Pos: Vector4; Vary: Vector4[] }

let private vertex (d:Draw) (lanes:Lane[]) instance index =
    let p = d.Pipeline
    let lane = lanes[0]
    let raw =
        match d.Indices with
        | Option.None -> index
        | Some (fmt,buf) ->
            let n = if fmt = IndexFormat.Uint16 then 2 else 4
            let off = buf.Start + n * int index
            if n = 2 then uint32 (read16 buf.Bytes off) else read32 buf.Bytes off
    let id = int64 raw + int64 d.Base
    require (id >= 0L && id <= int64 UInt32.MaxValue) "Invalid base vertex"
    lane.Index <- uint32 id
    lane.Instance <- instance
    lane.Position <- Vector4.Zero
    for slot = 0 to d.Vertices.Length-1 do
        let b = d.Vertices[slot]
        let layout = p.Desc.VertexBuffers[slot]
        let i = if layout.StepMode = VertexStepMode.Instance then uint64 instance else uint64 id
        for a in layout.Attributes do
            if int a.ShaderLocation < lane.Inputs.Length then
                let offset = layout.ArrayStride*i+a.Offset
                let n = width (attributeType a.Format)
                range b.Size offset (if a.Format = Unorm8x4 then 4UL else uint64 (n*4))
                let v =
                    if a.Format = Unorm8x4 then
                        let j = b.Start+int offset
                        Vector4(float32 b.Bytes[j],float32 b.Bytes[j+1],float32 b.Bytes[j+2],float32 b.Bytes[j+3])/255f
                    else b.Read(int offset,n)
                lane.Inputs[int a.ShaderLocation] <- v
    run p.VS d.Bindings Unchecked.defaultof<Slice> lanes
    { Pos=lane.Position; Vary=Array.copy lane.Outputs }

let private distance (v:Vertex) plane =
    let p = v.Pos
    match plane with
    | 0 -> p.W+p.X | 1 -> p.W-p.X | 2 -> p.W+p.Y | 3 -> p.W-p.Y
    | 4 -> p.Z | _ -> p.W-p.Z

let private intersect a b (da:float32) (db:float32) =
    let t = da/(da-db)
    { Pos=Vector4.Lerp(a.Pos,b.Pos,t); Vary=Array.map2 (fun x y -> Vector4.Lerp(x,y,t)) a.Vary b.Vary }

let private project (vp:Viewport) v =
    let p = v.Pos
    let w = 1f / p.W
    Vector4(vp.X+(p.X*w+1f)*vp.W*0.5f,vp.Y+(p.Y*w+1f)*vp.H*0.5f,vp.Near+p.Z*w*(vp.Far-vp.Near),w)

let private edge (a:Vector4) (b:Vector4) x y = (b.X-a.X)*(y-a.Y)-(b.Y-a.Y)*(x-a.X)
let private inclusive (a:Vector4) (b:Vector4) = b.Y < a.Y || (b.Y = a.Y && b.X > a.X)
let private inside e topLeft = e > 0f || (e = 0f && topLeft)

// Pixel centers, positive-height viewport, Vulkan clip volume (-w..w, -w..w, 0..w).
// Interpolate the reciprocal of w and z/w in screen space; other floats use perspective weights.
let private rasterize (target:Target) (d:Draw) (lanes:Lane[]) provoking count a b c =
    let pa,pb,pc = project d.Viewport a,project d.Viewport b,project d.Viewport c
    let signedArea = edge pa pb pc.X pc.Y
    let prim = d.Pipeline.Desc.Primitive
    let front = count <> 3 || ((signedArea < 0f) = (prim.FrontFace = CCW))
    let culled = count = 3 && (signedArea = 0f || (front && prim.CullMode = Front) || (not front && prim.CullMode = Back))
    if not culled && pa.W > 0f && pb.W > 0f && pc.W > 0f then
        let reverse = count = 3 && signedArea < 0f
        let pb,pc,b,c = if reverse then pc,pb,c,b else pb,pc,b,c
        let area = abs signedArea
        let ab,bc,ca = inclusive pa pb,inclusive pb pc,inclusive pc pa
        let dx,dy = pb.X-pa.X,pb.Y-pa.Y
        let length2 = dx*dx+dy*dy
        let pad = if count = 3 then 0f else 0.5f
        let minX = max d.Scissor.Left (int (floor (min pa.X (min pb.X pc.X)-pad)))
        let minY = max d.Scissor.Top (int (floor (min pa.Y (min pb.Y pc.Y)-pad)))
        let maxX = min d.Scissor.Right (int (ceil (max pa.X (max pb.X pc.X)+pad)))
        let maxY = min d.Scissor.Bottom (int (ceil (max pa.Y (max pb.Y pc.Y)+pad)))
        let step = if lanes.Length = 4 then 2 else 1
        for y in minY/step*step .. step .. maxY-1 do
            for x in minX/step*step .. step .. maxX-1 do
                let mutable any = false
                for i = 0 to max 0 (lanes.Length-1) do
                    let ix,iy = x+i%2,y+i/2
                    let fx,fy = float32 ix+0.5f,float32 iy+0.5f
                    let struct(covered,u,v,w) =
                        match count with
                        | 1 -> struct(ix = int (floor pa.X) && iy = int (floor pa.Y),1f,0f,0f)
                        | 2 ->
                            let t = ((fx-pa.X)*dx+(fy-pa.Y)*dy)/length2
                            let cross = edge pa pb fx fy
                            let radius = sqrt length2*0.5f
                            struct(t >= 0f && t < 1f && cross >= -radius && cross < radius,1f-t,t,0f)
                        | _ ->
                            let e0,e1,e2 = edge pb pc fx fy,edge pc pa fx fy,edge pa pb fx fy
                            struct(inside e0 bc && inside e1 ca && inside e2 ab,e0/area,e1/area,e2/area)
                    let active = covered && ix >= minX && ix < maxX && iy >= minY && iy < maxY
                    let z = u*pa.Z+v*pb.Z+w*pc.Z
                    if lanes.Length = 0 then
                        if active then store d target ix iy z Array.empty
                    else
                        let lane = lanes[i]
                        lane.Helper <- not active
                        any <- any || active
                        if active || step = 2 then
                            let l,m,n = u*pa.W,v*pb.W,w*pc.W
                            let invW = l+m+n
                            lane.Position <- Vector4(fx,fy,z,invW)
                            lane.Depth <- z
                            lane.Front <- front
                            for input in d.Pipeline.FS.Value.Kernel.Inputs do
                                let j = input.Index
                                lane.Inputs[j] <-
                                    if kind input.Ty <> F32 then provoking.Vary[j]
                                    else (a.Vary[j]*l+b.Vary[j]*m+c.Vary[j]*n)/invW
                if any then
                    run d.Pipeline.FS.Value d.Bindings Unchecked.defaultof<Slice> lanes
                    for i = 0 to lanes.Length-1 do
                        let l = lanes[i]
                        if not l.Helper then store d target (x+i%2) (y+i/2) l.Depth l.Outputs

let draw target (d:Draw) =
    let vs = [|Lane d.Pipeline.VS|]
    let fs = match d.Pipeline.FS with Some f -> Array.init (if f.Quad then 4 else 1) (fun _ -> Lane f) | Option.None -> Array.empty
    let render = rasterize target d fs
    let triangle a b c =
        let mutable polygon = [|a;b;c|]
        for plane = 0 to 5 do
            if polygon |> Array.exists (fun p -> distance p plane < 0f) then
                let clipped = ResizeArray<Vertex>()
                let mutable prev = Array.last polygon
                for v in polygon do
                    let d0,d1 = distance prev plane,distance v plane
                    if (d0 >= 0f) <> (d1 >= 0f) then clipped.Add(intersect prev v d0 d1)
                    if d1 >= 0f then clipped.Add v
                    prev <- v
                polygon <- clipped.ToArray()
        for i = 2 to polygon.Length-1 do render a 3 polygon[0] polygon[i-1] polygon[i]
    let line a b =
        let mutable p,q = a,b
        let mutable valid = true
        for plane = 0 to 5 do
            let da,db = distance p plane,distance q plane
            if da < 0f && db < 0f then valid <- false
            elif da < 0f then p <- intersect p q da db
            elif db < 0f then q <- intersect p q da db
        if valid then render a 2 p q q
    for instance = 0 to d.Instances-1 do
        let get i = vertex d vs (d.FirstInstance+uint32 instance) (d.First+uint32 i)
        match d.Pipeline.Desc.Primitive.Topology with
        | TriangleList -> for i in 0 .. 3 .. d.Count-3 do triangle (get i) (get (i+1)) (get (i+2))
        | TriangleStrip when d.Count >= 3 ->
            let mutable a,b = get 0,get 1
            for i = 2 to d.Count-1 do
                let c = get i
                if i%2 = 0 then triangle a b c else triangle a c b
                a <- b
                b <- c
        | LineList -> for i in 0 .. 2 .. d.Count-2 do line (get i) (get (i+1))
        | LineStrip when d.Count >= 2 ->
            let mutable a = get 0
            for i = 1 to d.Count-1 do
                let b = get i
                line a b
                a <- b
        | PointList ->
            for i = 0 to d.Count-1 do
                let v = get i
                let mutable valid = true
                for plane = 0 to 5 do valid <- valid && distance v plane >= 0f
                if valid then render v 1 v v v
        | _ -> ()
