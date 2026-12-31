module internal Rbt.Gpu.Software.Raster

open System
#if !RBT
open System.Numerics
#endif
open System.Collections.Generic
open Rbt.Gpu.Device
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Shader
open Rbt.Gpu.Software.Execution

type Pipeline = { Desc: RenderPipelineDescriptor; VS: Shader; FS: Shader option; Stencil: StencilState option }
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
    StencilRefFront: byte
    StencilRefBack: byte
    DepthBiasConstant: float32
    DepthBiasSlope: float32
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

let pipeline (desc:RenderPipelineDescriptor) (stencil:StencilState option) layouts vs fs =
    require (vs.Kernel.Stage = Stage.Vertex) "Expected vertex shader"
    validateLayout layouts desc.VertexEntryPoint vs
    let attrs = Dictionary<uint32,Ty>()
    let buffers = desc.VertexBuffers |> Array.map (fun b ->
        require (b.ArrayStride <= uint64 Int32.MaxValue) "Invalid vertex stride"
        for a in b.Attributes do
            require (a.ShaderLocation < 64u && a.Offset <= uint64 Int32.MaxValue && dictTryAdd attrs a.ShaderLocation (attributeType a.Format)) "Invalid vertex attribute"
        { b with Attributes=Array.copy b.Attributes })
    for i in vs.Kernel.Inputs do
        match attrs.TryGetValue(uint32 i.Index) with
        | true,t when i.Ty = t -> ()
        | _ -> invalidOp "Missing or incompatible vertex input"
    for t in desc.Targets do require (not (depthFormat t.Format) && uint32 t.WriteMask <= 15u) "Invalid color target"
    desc.DepthStencil |> Option.iter (fun d -> require (depthFormat d.Format) "Invalid depth target")
    if stencil.IsSome then
        match desc.DepthStencil with
        | Some d when d.Format = Depth24PlusStencil8 -> ()
        | _ -> invalidOp "Stencil pipeline requires Depth24PlusStencil8 attachment"
    match fs with
    | Some f ->
        require (f.Kernel.Stage = Fragment) "Expected fragment shader"
        validateLayout layouts desc.FragmentEntryPoint f
        // Only fragment shaders can sample cubes.
        for struct(t,_) in f.CubeSamples do
            require (not (Array.contains t vs.FlatTextures)) "Texture binding is 2D in the vertex shader and cube in the fragment shader"
        for i in f.Kernel.Inputs do
            require (vs.Kernel.Outputs |> List.exists (fun o -> o.Index = i.Index && o.Ty = i.Ty)) "Mismatched vertex/fragment interface"
        for o in f.Kernel.Outputs do require (o.Index < desc.Targets.Length && kind o.Ty = F32) "Invalid fragment target"
    | Option.None -> require (desc.Targets.Length = 0) "Color pipeline requires fragment shader"
    { VS=vs; FS=fs; Stencil=stencil; Desc={desc with VertexBuffers=buffers; Targets=Array.copy desc.Targets; BindGroupLayouts=Array.copy desc.BindGroupLayouts} }

let compatible (p:Pipeline) (target:Target) =
    require (p.Desc.Targets.Length = target.Colors.Length && arrayForall2 (fun (a:ColorTargetState) (b:Image) -> a.Format = b.Format) p.Desc.Targets target.Colors) "Mismatched color attachments"
    match p.Desc.DepthStencil,target.Depth with
    | Some d,Some t when d.Format = t.Format -> ()
    | Option.None,_ -> ()
    | _ -> invalidOp "Missing or incompatible depth attachment"

let private compareDepth op a b =
    match op with
    | Never -> false | Less -> a < b | Equal -> a = b | LessEqual -> a <= b
    | Greater -> a > b | NotEqual -> a <> b | GreaterEqual -> a >= b | Always -> true

// `one` is full scale: 1 for float blending, 255 for UNORM8 blending.
let private factor f (one:Vector4) (src:Vector4) (dst:Vector4) (constant:Vector4) =
    match f with
    | Zero -> Vector4.Zero | One -> one
    | Src -> src | OneMinusSrc -> Vector4.Subtract(one, src)
    | Dst -> dst | OneMinusDst -> Vector4.Subtract(one, dst)
    | SrcAlpha -> Vector4(src.W) | OneMinusSrcAlpha -> Vector4.Subtract(one, Vector4(src.W))
    | DstAlpha -> Vector4(dst.W) | OneMinusDstAlpha -> Vector4.Subtract(one, Vector4(dst.W))
    | Constant -> constant | OneMinusConstant -> Vector4.Subtract(one, constant)

// Fixed-point operands are integers in 0..255. Each product is rounded back to that range
// before the add or subtract; Image.Write clamps the final result.
let private blendComponent (state:BlendComponent) fixedPoint (src:Vector4) (dst:Vector4) (constant:Vector4) =
    match state.Operation with
    | BlendOperation.Min -> Vector4.Min(src,dst)
    | BlendOperation.Max -> Vector4.Max(src,dst)
    | op ->
        let one = if fixedPoint then Vector4(255f) else Vector4.One
        let mutable a = Vector4.Multiply(src, factor state.SrcFactor one src dst constant)
        let mutable b = Vector4.Multiply(dst, factor state.DstFactor one src dst constant)
        if fixedPoint then
            a <- Vector4.Round(Vector4.Divide(a, 255f))
            b <- Vector4.Round(Vector4.Divide(b, 255f))
        match op with
        | BlendOperation.Add -> Vector4.Add(a, b)
        | BlendOperation.Subtract -> Vector4.Subtract(a, b)
        | _ -> Vector4.Subtract(b, a)

let private blend (state:BlendState) fixedPoint (src:Vector4) (dst:Vector4) (constant:Vector4) =
    let mutable result = blendComponent state.Color fixedPoint src dst constant
    if state.Alpha <> state.Color then
        result.W <- (blendComponent state.Alpha fixedPoint src dst constant).W
    result

// Normalized targets clamp blend inputs to 0..1; NaN becomes 0.
let private saturate (v:Vector4) = Vector4.MinNumber(Vector4.MaxNumber(v,Vector4.Zero),Vector4.One)
let private toUnorm8 v = Vector4.Round(Vector4.Multiply(saturate v, 255f))

let private compareStencil op (refVal:byte) (curVal:byte) =
    match op with
    | Never -> false | Less -> refVal < curVal | Equal -> refVal = curVal | LessEqual -> refVal <= curVal
    | Greater -> refVal > curVal | NotEqual -> refVal <> curVal | GreaterEqual -> refVal >= curVal | Always -> true

let private applyStencilOp op (cur:byte) (refVal:byte) : byte =
    match op with
    | StencilOperation.Keep -> cur
    | StencilOperation.Zero -> 0uy
    | StencilOperation.Replace -> refVal
    | StencilOperation.IncrementClamp -> if cur = 255uy then 255uy else cur + 1uy
    | StencilOperation.DecrementClamp -> if cur = 0uy then 0uy else cur - 1uy
    | StencilOperation.Invert -> ~~~cur
    | StencilOperation.IncrementWrap -> byte ((int cur + 1) &&& 0xFF)
    | StencilOperation.DecrementWrap -> byte ((int cur - 1) &&& 0xFF)

let private store (d:Draw) (target:Target) x y z (front:bool) (maxSlope:float32) (outputs:Vector4[]) =
    let pass =
        match d.Pipeline.Desc.DepthStencil,target.Depth with
        | Some ds,Some t ->
            let biasedZ =
                if d.DepthBiasConstant = 0f && d.DepthBiasSlope = 0f then z
                else
                    let r =
                        match t.Format with
                        | Depth16Unorm -> 1f / 65535f
                        | Depth24Plus | Depth24PlusStencil8 -> 1f / 16777215f
                        | _ -> 1e-6f
                    z + d.DepthBiasConstant * r + d.DepthBiasSlope * maxSlope
            let depth = mathFClamp biasedZ 0f 1f
            let rounded =
                match t.Format with
                | Depth16Unorm -> round (depth*65535f)/65535f
                | Depth24Plus | Depth24PlusStencil8 -> round (depth*16777215f)/16777215f
                | _ -> depth
            let stencilOff = t.Offset(x, y) + 3
            let writeStencil (face:StencilFaceState) (cur:byte) (refVal:byte) (op:StencilOperation) =
                if face.WriteMask <> 0uy then
                    let next = applyStencilOp op cur refVal
                    t.Data[stencilOff] <- (cur &&& (~~~face.WriteMask)) ||| (next &&& face.WriteMask)
            match d.Pipeline.Stencil with
            | Some st when t.Format = Depth24PlusStencil8 ->
                let face = if front then st.Front else st.Back
                let refVal = if front then d.StencilRefFront else d.StencilRefBack
                let cur = t.Data[stencilOff]
                let sOk = compareStencil face.Compare (refVal &&& face.ReadMask) (cur &&& face.ReadMask)
                if not sOk then
                    writeStencil face cur refVal face.FailOp
                    false
                else
                    let dOk = compareDepth ds.DepthCompare rounded (t.Read(x,y).X)
                    if dOk then
                        if ds.DepthWriteEnabled then t.Write(x,y,scalar rounded,ColorWriteMask.All)
                        writeStencil face cur refVal face.PassOp
                        true
                    else
                        writeStencil face cur refVal face.DepthFailOp
                        false
            | _ ->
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
                let result =
                    match state.Blend with
                    | Option.None -> src
                    | Some b when unorm8 t.Format ->
                        Vector4.Multiply(blend b true (toUnorm8 src) (t.ReadUnorm8(x,y)) (toUnorm8 d.Blend), unorm8Scale)
                    | Some b when srgb t.Format ->
                        blend b false (saturate src) (t.Read(x,y)) (saturate d.Blend)
                    | Some b -> blend b false src (t.Read(x,y)) d.Blend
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
                        Vector4.Multiply(Vector4(float32 b.Bytes[j],float32 b.Bytes[j+1],float32 b.Bytes[j+2],float32 b.Bytes[j+3]), unorm8Scale)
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
    { Pos=Vector4.Lerp(a.Pos,b.Pos,t); Vary=arrayMap2 (fun x y -> Vector4.Lerp(x,y,t)) a.Vary b.Vary }

let private project (vp:Viewport) v =
    let p = v.Pos
    let w = 1f / p.W
    Vector4(vp.X+(p.X*w+1f)*vp.W*0.5f,vp.Y+(p.Y*w+1f)*vp.H*0.5f,vp.Near+p.Z*w*(vp.Far-vp.Near),w)

let private edge (a:Vector4) (b:Vector4) x y = (b.X-a.X)*(y-a.Y)-(b.Y-a.Y)*(x-a.X)

let private shade (target:Target) (d:Draw) (lanes:Lane[]) x y (maxSlope:float32) =
    run d.Pipeline.FS.Value d.Bindings Unchecked.defaultof<Slice> lanes
    for i = 0 to lanes.Length-1 do
        let l = lanes[i]
        if not l.Helper then store d target (x+i%2) (y+i/2) l.Depth l.Front maxSlope l.Outputs

// Triangle edge in 24.8-style fixed point, relative to pixel centers. For a triangle of positive
// area, inclusive edges are the top and left ones.
[<Struct>]
type private SnappedEdge =
    { AX: int64; AY: int64; DX: int64; DY: int64; Inclusive: bool }
    // Exact sign of DX*(y-AY)-DY*(x-AX). `narrow` promises every difference is below 2^31, so the
    // products fit in int64. The largest viewports need 128-bit products.
    member e.Side(narrow:bool,x:int64,y:int64) : int =
        if narrow then compare (e.DX*(y-e.AY)) (e.DY*(x-e.AX))
        else compareMul128 e.DX (y-e.AY) e.DY (x-e.AX)
    member e.Covers(narrow:bool,x:int64,y:int64) =
        let side = e.Side(narrow,x,y)
        side > 0 || (side = 0 && e.Inclusive)

let private snappedEdge (ax:int64) (ay:int64) (bx:int64) (by:int64) : SnappedEdge =
    { AX=ax; AY=ay; DX=bx-ax; DY=by-ay; Inclusive = (by < ay || (by = ay && bx > ax)) }

// 1/256 pixel units, nearest even, with pixel centers at multiples of 256.
let private snap (v:float32) = int64 (Math.Round((double v-0.5)*256.0))

// Four components that are affine in the integer pixel index.
[<Struct>]
type private Plane = { Intercept: Vector4; StepX: Vector4; StepY: Vector4 }

let private evaluate (p:Plane) (x:Vector4) (y:Vector4) =
    Vector4.FusedMultiplyAdd(p.StepY,y,Vector4.FusedMultiplyAdd(p.StepX,x,p.Intercept))

// Unsnapped position of vertex a, and the edge deltas a-b and c-a divided by the determinant.
[<Struct>]
type private PlaneSetup = { OriginX: float32; OriginY: float32; DX01: float32; DY01: float32; DX20: float32; DY20: float32 }

let private determinant (a:Vector4) (b:Vector4) (c:Vector4) = (a.X-b.X)*(c.Y-a.Y)-(a.Y-b.Y)*(c.X-a.X)

// Snapping can give area to a triangle whose unsnapped determinant has no finite reciprocal.
// Its pixels must still be covered, so its planes are constant at vertex a.
let private planeSetup (a:Vector4) (b:Vector4) (c:Vector4) : PlaneSetup =
    let reciprocal = 1f/determinant a b c
    let scale = if singleIsFinite reciprocal then reciprocal else 0f
    { OriginX=a.X-0.5f; OriginY=a.Y-0.5f
      DX01=(a.X-b.X)*scale; DY01=(a.Y-b.Y)*scale
      DX20=(c.X-a.X)*scale; DY20=(c.Y-a.Y)*scale }

let private plane (s:PlaneSetup) (a:Vector4) (b:Vector4) (c:Vector4) : Plane =
    let ab = Vector4.Subtract(a, b)
    let ca = Vector4.Subtract(c, a)
    let stepX = Vector4.Subtract(Vector4.Multiply(ab, s.DY20), Vector4.Multiply(ca, s.DY01))
    let stepY = Vector4.Subtract(Vector4.Multiply(ca, s.DX01), Vector4.Multiply(ab, s.DX20))
    { Intercept=Vector4.Subtract(a, Vector4.Add(Vector4.Multiply(stepX, s.OriginX), Vector4.Multiply(stepY, s.OriginY))); StepX=stepX; StepY=stepY }

let private projectTriangle (vp:Viewport) (v:Vertex) =
    let mutable p = project vp v
    let halfW,halfH = vp.W*0.5f,vp.H*0.5f
    p.X <- mathFFma (v.Pos.X*p.W) halfW (vp.X+halfW)
    p.Y <- mathFFma (v.Pos.Y*p.W) halfH (vp.Y+halfH)
    p

let private drawable (p:Vector4) = p.W > 0f && singleIsFinite p.W && singleIsFinite p.X && singleIsFinite p.Y

// Pixel centers, positive-height viewport, Vulkan clip volume (-w..w, -w..w, 0..w).
// Coverage, facing and culling use snapped positions; interpolation uses unsnapped ones.
// z/w, 1/w and varyings over w are affine in screen space. `planes` is scratch, by input index.
let private rasterizeTriangle (target:Target) (d:Draw) (lanes:Lane[]) (planes:Plane[]) (provoking:Vertex) (a:Vertex) (b:Vertex) (c:Vertex) =
    let pa = projectTriangle d.Viewport a
    let pb = projectTriangle d.Viewport b
    let pc = projectTriangle d.Viewport c
    if drawable pa && drawable pb && drawable pc then
        let ax,ay = snap pa.X,snap pa.Y
        let bx,by = snap pb.X,snap pb.Y
        let cx,cy = snap pc.X,snap pc.Y
        let left,right = min ax (min bx cx),max ax (max bx cx)
        let top,bottom = min ay (min by cy),max ay (max by cy)
        let narrow = max (right-left) (bottom-top) < (1L <<< 31)
        let area = (snappedEdge ax ay bx by).Side(narrow,cx,cy)
        let prim = d.Pipeline.Desc.Primitive
        let front = (area < 0) = (prim.FrontFace = CCW)
        let culled = area = 0 || (front && prim.CullMode = Front) || (not front && prim.CullMode = Back)
        // Pixel indices whose centers lie in the snapped bounds; maxima are exclusive.
        let minX = max d.Scissor.Left (int ((left+255L) >>> 8))
        let minY = max d.Scissor.Top (int ((top+255L) >>> 8))
        let maxX = min d.Scissor.Right (int (right >>> 8)+1)
        let maxY = min d.Scissor.Bottom (int (bottom >>> 8)+1)
        if not culled && minX < maxX && minY < maxY then
            // Wind the edges for positive area.
            let reverse = area < 0
            let e0 = if reverse then snappedEdge ax ay cx cy else snappedEdge ax ay bx by
            let e1 = if reverse then snappedEdge cx cy bx by else snappedEdge bx by cx cy
            let e2 = if reverse then snappedEdge bx by ax ay else snappedEdge cx cy ax ay
            // Planes use the opposite winding: a positive unsnapped determinant. Exchange the second
            // and third vertices so the first (provoking) vertex stays the plane origin.
            let swap = not (determinant pa pb pc > 0f)
            let p1 = if swap then pc else pb
            let p2 = if swap then pb else pc
            let v1 = if swap then c else b
            let v2 = if swap then b else c
            let setup = planeSetup pa p1 p2
            let position = plane setup pa p1 p2
            let maxSlope = max (abs position.StepX.Z) (abs position.StepY.Z)
            match d.Pipeline.FS with
            | Some f ->
                for input in f.Kernel.Inputs do
                    if kind input.Ty = F32 then
                        let j = input.Index
                        planes[j] <- plane setup (Vector4.Multiply(a.Vary[j], pa.W)) (Vector4.Multiply(v1.Vary[j], p1.W)) (Vector4.Multiply(v2.Vary[j], p2.W))
            | Option.None -> ()
            let step = if lanes.Length = 4 then 2 else 1
            for y in minY/step*step .. step .. maxY-1 do
                for x in minX/step*step .. step .. maxX-1 do
                    let mutable any = false
                    for i = 0 to max 0 (lanes.Length-1) do
                        let ix,iy = x+i%2,y+i/2
                        let sx,sy = int64 ix <<< 8,int64 iy <<< 8
                        // Test bounds first: `narrow` only holds for samples inside them.
                        let active =
                            ix >= minX && ix < maxX && iy >= minY && iy < maxY
                            && e0.Covers(narrow,sx,sy) && e1.Covers(narrow,sx,sy) && e2.Covers(narrow,sx,sy)
                        if lanes.Length > 0 then
                            lanes[i].Helper <- not active
                            any <- any || active
                        if active || step = 2 then
                            let px,py = Vector4(float32 ix),Vector4(float32 iy)
                            let pos = evaluate position px py
                            if lanes.Length = 0 then store d target ix iy pos.Z front maxSlope Array.empty
                            else
                                let lane = lanes[i]
                                let w = 1f/pos.W
                                lane.Position <- Vector4(float32 ix+0.5f,float32 iy+0.5f,pos.Z,pos.W)
                                lane.Depth <- pos.Z
                                lane.Front <- front
                                for input in d.Pipeline.FS.Value.Kernel.Inputs do
                                    let j = input.Index
                                    lane.Inputs[j] <-
                                        if kind input.Ty <> F32 then provoking.Vary[j]
                                        else Vector4.Multiply(evaluate planes[j] px py, w)
                    if any then shade target d lanes x y maxSlope

// Points (count 1, a = b) and lines (count 2), using perspective weights.
let private rasterize (target:Target) (d:Draw) (lanes:Lane[]) provoking count a b =
    let pa,pb = project d.Viewport a,project d.Viewport b
    if pa.W > 0f && pb.W > 0f then
        let dx,dy = pb.X-pa.X,pb.Y-pa.Y
        let length2 = dx*dx+dy*dy
        let minX = max d.Scissor.Left (int (floor (min pa.X pb.X-0.5f)))
        let minY = max d.Scissor.Top (int (floor (min pa.Y pb.Y-0.5f)))
        let maxX = min d.Scissor.Right (int (ceil (max pa.X pb.X+0.5f)))
        let maxY = min d.Scissor.Bottom (int (ceil (max pa.Y pb.Y+0.5f)))
        let step = if lanes.Length = 4 then 2 else 1
        for y in minY/step*step .. step .. maxY-1 do
            for x in minX/step*step .. step .. maxX-1 do
                let mutable any = false
                for i = 0 to max 0 (lanes.Length-1) do
                    let ix,iy = x+i%2,y+i/2
                    let fx,fy = float32 ix+0.5f,float32 iy+0.5f
                    let struct(covered,u,v) =
                        if count = 1 then struct(ix = int (floor pa.X) && iy = int (floor pa.Y),1f,0f)
                        else
                            let t = ((fx-pa.X)*dx+(fy-pa.Y)*dy)/length2
                            let cross = edge pa pb fx fy
                            let radius = sqrt length2*0.5f
                            struct(t >= 0f && t < 1f && cross >= -radius && cross < radius,1f-t,t)
                    let active = covered && ix >= minX && ix < maxX && iy >= minY && iy < maxY
                    let z = u*pa.Z+v*pb.Z
                    if lanes.Length = 0 then
                        if active then store d target ix iy z true 0f Array.empty
                    else
                        let lane = lanes[i]
                        lane.Helper <- not active
                        any <- any || active
                        if active || step = 2 then
                            let l,m = u*pa.W,v*pb.W
                            let invW = l+m
                            lane.Position <- Vector4(fx,fy,z,invW)
                            lane.Depth <- z
                            lane.Front <- true
                            for input in d.Pipeline.FS.Value.Kernel.Inputs do
                                let j = input.Index
                                lane.Inputs[j] <-
                                    if kind input.Ty <> F32 then provoking.Vary[j]
                                    else Vector4.Divide(Vector4.Add(Vector4.Multiply(a.Vary[j], l), Vector4.Multiply(b.Vary[j], m)), invW)
                if any then shade target d lanes x y 0f

let draw target (d:Draw) =
    let vs = [|Lane d.Pipeline.VS|]
    let fs = match d.Pipeline.FS with Some f -> Array.init (if f.Quad then 4 else 1) (fun _ -> Lane f) | Option.None -> Array.empty
    let planes = if fs.Length = 0 then Array.empty else Array.zeroCreate<Plane> fs[0].Inputs.Length
    let triangle a b c =
        let mutable polygon = [|a;b;c|]
        for plane = 0 to 5 do
            if polygon |> Array.exists (fun p -> distance p plane < 0f) then
                let clipped = ResizeArray<Vertex>()
                let mutable prev = polygon.[polygon.Length - 1]
                for v in polygon do
                    let d0,d1 = distance prev plane,distance v plane
                    // Always from the inside vertex, so triangles sharing an edge get the same point.
                    if d0 >= 0f && d1 < 0f then clipped.Add(intersect prev v d0 d1)
                    elif d1 >= 0f && d0 < 0f then clipped.Add(intersect v prev d1 d0)
                    if d1 >= 0f then clipped.Add v
                    prev <- v
                polygon <- clipped.ToArray()
        for i = 2 to polygon.Length-1 do rasterizeTriangle target d fs planes a polygon[0] polygon[i-1] polygon[i]
    let line a b =
        let mutable p,q = a,b
        let mutable valid = true
        for plane = 0 to 5 do
            let da,db = distance p plane,distance q plane
            if da < 0f && db < 0f then valid <- false
            elif da < 0f then p <- intersect p q da db
            elif db < 0f then q <- intersect p q da db
        if valid then rasterize target d fs a 2 p q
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
                if valid then rasterize target d fs v 1 v v
        | _ -> ()
