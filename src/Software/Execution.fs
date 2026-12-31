module internal Rbt.Gpu.Software.Execution

open System
#if !RBT
open System.Numerics
#endif
open Gpu.Ir
open Gpu.RbtCompat
open Rbt.Gpu.Device
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Shader

let private binary ty op x y =
    let a,b = bits x,bits y
    let signed = ty = I32
    let fp = ty = F32
    match op with
    | BinOp.Add -> if fp then x+y else word (a+b)
    | BinOp.Sub -> if fp then x-y else word (a-b)
    | BinOp.Mul -> if fp then x*y else word (a*b)
    | BinOp.Div | BinOp.Rem ->
        let div = op = BinOp.Div
        if fp then (if div then x/y else x%y)
        else
            require (b <> 0u) "Integer division by zero"
            if signed then
                let l,r = int64 (int a),int64 (int b)
                word (uint32 (if div then l/r else l%r))
            else word (if div then a/b else a%b)
    | BinOp.And -> word (a &&& b)
    | BinOp.Or -> word (a ||| b)
    | BinOp.Xor -> word (a ^^^ b)
    | BinOp.Shl -> word (a <<< int b)
    | BinOp.LShr -> word (a >>> int b)
    | BinOp.AShr -> word (uint32 (int a >>> int b))
    | BinOp.Eq -> boolean (if fp then x=y else a=b)
    | BinOp.Ne -> boolean (if fp then x<>y else a<>b)
    | BinOp.Lt -> boolean (if fp then x<y elif signed then int a<int b else a<b)
    | BinOp.Le -> boolean (if fp then x<=y elif signed then int a<=int b else a<=b)
    | BinOp.Gt -> boolean (if fp then x>y elif signed then int a>int b else a>b)
    | BinOp.Ge -> boolean (if fp then x>=y elif signed then int a>=int b else a>=b)
    | BinOp.Min -> if fp then singleMinNumber x y elif signed then word (uint32 (min (int a) (int b))) else word (min a b)
    | BinOp.Max -> if fp then singleMaxNumber x y elif signed then word (uint32 (max (int a) (int b))) else word (max a b)
    | BinOp.Pow -> mathFPow x y
    | BinOp.Atan2 -> mathFAtan2 x y
    | BinOp.Step -> if y < x then 0f else 1f
    | _ -> invalidOp "Expected component-wise operation"

let private unary ty op x =
    match op with
    | UnOp.Not -> boolean (bits x = 0u)
    | UnOp.BitNot -> word (~~~(bits x))
    | UnOp.Neg -> if ty = F32 then -x else word (0u - bits x)
    | UnOp.Abs -> if ty = F32 then abs x elif ty = I32 && integer x < 0 then word (0u-bits x) else x
    | UnOp.Sign ->
        if ty = F32 then
            if singleIsNaN x then x
            elif x > 0f then 1f
            elif x < 0f then -1f
            else 0f
        elif ty = I32 then
            let iv = integer x
            word (uint32 (if iv > 0 then 1 elif iv < 0 then -1 else 0))
        else word (min 1u (bits x))
    | UnOp.Sqrt -> sqrt x
    | UnOp.Rsqrt -> 1f/sqrt x
    | UnOp.Rcp -> 1f/x
    | UnOp.Floor -> floor x
    | UnOp.Ceil -> ceil x
    | UnOp.Trunc -> truncate x
    | UnOp.Sin -> sin x
    | UnOp.Cos -> cos x
    | UnOp.Exp2 -> mathFPow 2f x
    | UnOp.Log2 -> mathFLog2 x
    | UnOp.Tan -> tan x
    | UnOp.Asin -> asin x
    | UnOp.Acos -> acos x
    | UnOp.Atan -> atan x
    | UnOp.Fract -> x - floor x
    | UnOp.Round -> round x
    | UnOp.FToI -> word (uint32 (int x))
    | UnOp.FToU -> word (uint32 x)
    | UnOp.IToF -> float32 (integer x)
    | UnOp.UToF -> float32 (bits x)
    | UnOp.BitcastFToI | UnOp.BitcastFToU | UnOp.BitcastIToF | UnOp.BitcastUToF -> x
    | _ -> invalidOp "Expected component-wise operation"

let private dot n (a:Vector4) (b:Vector4) =
    let mutable result = 0f
    for i = 0 to n-1 do result <- result+a[i]*b[i]
    result

let private bin op t tx ty (x:Vector4) (y:Vector4) =
    let n = width tx
    match op with
    | BinOp.Dot -> scalar (dot n x y)
    | BinOp.Distance -> let d = Vector4.Subtract(x, y) in scalar (sqrt (dot n d d))
    | BinOp.Reflect -> Vector4.Subtract(x, Vector4.Multiply(2f * dot n x y, y))
    | BinOp.Cross -> Vector4(x.Y*y.Z-x.Z*y.Y,x.Z*y.X-x.X*y.Z,x.X*y.Y-x.Y*y.X,0f)
    | _ ->
        let mutable v = Vector4.Zero
        for i = 0 to width t-1 do
            v[i] <- binary (kind tx) op x[if n = 1 then 0 else i] y[if width ty = 1 then 0 else i]
        v

let private un op t tx (x:Vector4) =
    match op with
    | UnOp.Length -> scalar (sqrt (dot (width tx) x x))
    | UnOp.Normalize -> Vector4.Divide(x, sqrt (dot (width tx) x x))
    | _ ->
        let mutable v = Vector4.Zero
        for i = 0 to width t-1 do v[i] <- unary (kind tx) op x[i]
        v

let private atomic (mem:Slice) offset t op operand helper =
    require ((offset ||| mem.Start) &&& 3 = 0) "Misaligned atomic access"
    let old = mem.Read(offset,1)
    if not helper then
        let result =
            match op with
            | AXchg -> operand
            | _ ->
                let b =
                    match op with
                    | AAdd -> BinOp.Add | AMin -> BinOp.Min | AMax -> BinOp.Max
                    | AAnd -> BinOp.And | AOr -> BinOp.Or | AXor -> BinOp.Xor
                    | AXchg -> invalidOp "Unexpected exchange"
                binary (kind t) b old.X operand
        mem.Write(offset,1,scalar result)
    old

type Lane(shader:Shader) =
    member val Reg = Array.zeroCreate<Vector4> shader.Kernel.NextId
    member val Inputs = Array.zeroCreate<Vector4> shader.InputCount
    member val Outputs = Array.zeroCreate<Vector4> shader.OutputCount
    member val PC = 0 with get,set
    member val Steps = 0 with get,set
    member val Position = Vector4.Zero with get,set
    member val Depth = 0f with get,set
    member val Front = true with get,set
    member val Helper = false with get,set
    member val Index = 0u with get,set
    member val Instance = 0u with get,set
    member val Local = struct(0,0,0) with get,set
    member val Group = struct(0,0,0) with get,set
    member val Groups = struct(0,0,0) with get,set
    member l.Builtin(stage,b) =
        match b with
        | Builtin.VertexIndex -> scalar (word l.Index)
        | Builtin.InstanceIndex -> scalar (word l.Instance)
        | Builtin.FragCoord -> l.Position
        | Builtin.FrontFacing -> scalar (boolean l.Front)
        | _ ->
            let struct(x,y,z) = l.Local
            let struct(a,bg,c) = l.Group
            let struct(nx,ny,nz) = l.Groups
            let sx,sy,sz = match stage with Compute size -> size | _ -> invalidOp "Expected compute shader"
            let v =
                match b with
                | Builtin.WorkitemIdX -> x | Builtin.WorkitemIdY -> y | Builtin.WorkitemIdZ -> z
                | Builtin.WorkgroupIdX -> a | Builtin.WorkgroupIdY -> bg | Builtin.WorkgroupIdZ -> c
                | Builtin.GlobalInvocationIdX -> a*sx+x | Builtin.GlobalInvocationIdY -> bg*sy+y | Builtin.GlobalInvocationIdZ -> c*sz+z
                | Builtin.NumWorkgroupsX -> nx | Builtin.NumWorkgroupsY -> ny | Builtin.NumWorkgroupsZ -> nz
                | _ -> invalidOp "Unexpected builtin"
            scalar (word (uint32 v))

let private buffer (bindings:Bindings) s b =
    match bindings[struct(s,b)] with Storage m -> m | _ -> invalidOp "Expected buffer"
let private textureLayer (bindings:Bindings) b (layer:int) =
    match bindings[struct(0,b)] with
    | Texture(t,_) -> t
    | ArrayTexture(ls,_) -> ls[mathClampInt layer 0 (ls.Length - 1)]
    | _ -> invalidOp "Expected image"
let private textureDims (bindings:Bindings) b =
    match bindings[struct(0,b)] with
    | Texture(t,_) -> t.Width, t.Height, 1
    | ArrayTexture(ls,_) -> ls[0].Width, ls[0].Height, ls.Length
    | _ -> invalidOp "Expected image"
let private cube (bindings:Bindings) b =
    match bindings[struct(0,b)] with CubeMap faces -> faces | _ -> invalidOp "Expected cube texture"
let private sampler (bindings:Bindings) b =
    match bindings[struct(0,b)] with Filter s | Texture(_,Some s) | ArrayTexture(_,Some s) -> s | _ -> invalidOp "Expected sampler"

let private runUntilSync (p:Shader) (bindings:Bindings) (shared:Slice) (lane:Lane) =
    let r = lane.Reg
    let mutable pc = lane.PC
    let mutable pause = false
    while pc < p.Code.Length && not pause do
        lane.Steps <- lane.Steps+1
        require (lane.Steps <= 10000000) "Shader invocation exceeded instruction budget"
        let mutable next = pc+1
        match p.Code[pc] with
        | Instr.Const(v,_,_) -> r[v] <- p.Constants[v]
        | Instr.Bin(v,t,op,a,b) -> r[v] <- bin op t p.Types[a] p.Types[b] r[a] r[b]
        | Instr.Un(v,t,op,x) -> r[v] <- un op t p.Types[x] r[x]
        | Instr.Extract(v,_,x,j) -> r[v] <- scalar r[x].[j]
        | Instr.Insert(v,_,x,j,y) ->
            let src = r[x]
            let mutable a = Vector4(src.X, src.Y, src.Z, src.W)
            a[j] <- r[y].X
            r[v] <- a
        | Instr.Compose(v,_,xs) ->
            let mutable a = Vector4.Zero
            let mutable j = 0
            for x in xs do
                for i = 0 to width p.Types[x]-1 do
                    a[j] <- r[x].[i]
                    j <- j+1
            r[v] <- a
        | Instr.Select(v,t,c,x,y) ->
            if width p.Types[c] = 1 then r[v] <- if bits r[c].X <> 0u then r[x] else r[y]
            else
                let src = r[y]
                let mutable a = Vector4(src.X, src.Y, src.Z, src.W)
                for i = 0 to width t-1 do if bits r[c].[i] <> 0u then a[i] <- r[x].[i]
                r[v] <- a
        | Instr.AllocLocal(v,_) -> r[v] <- Vector4.Zero
        | Instr.LoadLocal(v,_,x) | Instr.StoreLocal(v,x) -> r[v] <- r[x]
        | Instr.LoadInput(v,_,j) -> r[v] <- lane.Inputs[j]
        | Instr.StoreOutput(j,v) -> lane.Outputs[j] <- r[v]
        | Instr.LoadBuiltin(v,_,b) -> r[v] <- lane.Builtin(p.Kernel.Stage,b)
        | Instr.StoreBuiltin(Builtin.Position,x) -> lane.Position <- r[x]
        | Instr.StoreBuiltin(_,x) -> lane.Depth <- r[x].X
        | Instr.LoadUniform(v,t,s,b) -> r[v] <- (buffer bindings s b).Read(0,width t)
        | Instr.LoadUniformOffset(v,t,s,b,o) -> r[v] <- (buffer bindings s b).Read(integer r[o].X,width t)
        | Instr.LoadBuffer(v,t,b,o) -> r[v] <- (buffer bindings 0 b).Read(integer r[o].X,width t)
        | Instr.StoreBuffer(b,o,x) -> if not lane.Helper then (buffer bindings 0 b).Write(integer r[o].X,width p.Types[x],r[x])
        | Instr.LoadShared(v,t,o) -> r[v] <- shared.Read(integer r[o].X,width t)
        | Instr.StoreShared(o,x) -> shared.Write(integer r[o].X,width p.Types[x],r[x])
        | Instr.AtomicBuffer(v,t,op,b,o,x) -> r[v] <- atomic (buffer bindings 0 b) (integer r[o].X) t op r[x].X lane.Helper
        | Instr.AtomicShared(v,t,op,o,x) -> r[v] <- atomic shared (integer r[o].X) t op r[x].X false
        | Instr.LoadImage(v,_,b,c) | Instr.TexelFetch(v,_,b,c,_) ->
            match p.Code[pc] with Instr.TexelFetch(_,_,_,_,l) -> require (bits r[l].X = 0u) "Invalid mip" | _ -> ()
            let layer = if width p.Types[c] >= 3 then integer r[c].Z else 0
            r[v] <- (textureLayer bindings b layer).Read(integer r[c].X,integer r[c].Y)
        | Instr.StoreImage(b,c,x) ->
            if not lane.Helper then (textureLayer bindings b 0).Write(integer r[c].X,integer r[c].Y,r[x],ColorWriteMask.All)
        | Instr.TextureSize(v,_,b,l) ->
            require (bits r[l].X = 0u) "Invalid mip"
            let tw,th,tl = textureDims bindings b
            r[v] <- Vector4(word (uint32 tw),word (uint32 th),word (uint32 tl),0f)
        | Instr.SampleTextureLod(v,_,b,c,l) ->
            let layer = if width p.Types[c] >= 3 then int (round r[c].Z) else 0
            r[v] <- sample (textureLayer bindings b layer) (sampler bindings b) r[c] r[l].X
        | Instr.SampleTextureLodWithSampler(v,_,b,s,c,l) ->
            let layer = if width p.Types[c] >= 3 then int (round r[c].Z) else 0
            r[v] <- sample (textureLayer bindings b layer) (sampler bindings s) r[c] r[l].X
        | Instr.SampleCubeWithSampler(v,_,b,_,d) -> r[v] <- sampleCube (cube bindings b) r[d]
        | Instr.SampleTexture(v,_,b,c) when not p.Quad ->
            let layer = if width p.Types[c] >= 3 then int (round r[c].Z) else 0
            r[v] <- sample (textureLayer bindings b layer) (sampler bindings b) r[c] 0f
        | Instr.SampleTextureWithSampler(v,_,b,s,c) when not p.Quad ->
            let layer = if width p.Types[c] >= 3 then int (round r[c].Z) else 0
            r[v] <- sample (textureLayer bindings b layer) (sampler bindings s) r[c] 0f
        | Instr.SampleTexture _ | Instr.SampleTextureWithSampler _ | Instr.Dfdx _ | Instr.Dfdy _ | Instr.Barrier ->
            pause <- true
            next <- pc
        | Instr.Loop _ -> ()
        | Instr.If(c,_,_) -> if bits r[c].X = 0u then next <- p.Jump[pc]
        | Instr.Break | Instr.Continue -> next <- p.Jump[pc]
        | Instr.Discard -> lane.Helper <- true; next <- p.Code.Length
        | Instr.Return -> next <- p.Code.Length
        | Instr.MatrixTimesVector _ -> invalidOp "Matrix product was not lowered"
        pc <- next
    lane.PC <- pc

let private derivative (lanes:Lane[]) i axis x =
    let lo = i &&& (~~~axis)
    Vector4.Subtract(lanes[lo+axis].Reg[x], lanes[lo].Reg[x])

let run p bindings shared (lanes:Lane[]) =
    for l in lanes do
        l.PC <- 0
        l.Steps <- 0
        for oi = 0 to l.Outputs.Length - 1 do l.Outputs.[oi] <- Vector4.Zero
    let mutable running = true
    while running do
        for l in lanes do runUntilSync p bindings shared l
        let pc = lanes[0].PC
        for l in lanes do require (l.PC = pc) "Divergent workgroup barrier or fragment derivative"
        if pc = p.Code.Length then running <- false
        else
            for i = 0 to lanes.Length-1 do
                let l = lanes[i]
                match p.Code[pc] with
                | Instr.Barrier -> ()
                | Instr.Dfdx(v,_,x) -> l.Reg[v] <- derivative lanes i 1 x
                | Instr.Dfdy(v,_,x) -> l.Reg[v] <- derivative lanes i 2 x
                | (Instr.SampleTexture(v,_,b,c) | Instr.SampleTextureWithSampler(v,_,b,_,c)) as ins ->
                    let layer = if width p.Types[c] >= 3 then int (round l.Reg[c].Z) else 0
                    let t = textureLayer bindings b layer
                    let s = sampler bindings (match ins with Instr.SampleTextureWithSampler(_,_,_,sb,_) -> sb | _ -> b)
                    let scale = Vector4(float32 t.Width,float32 t.Height,0f,0f)
                    let dx,dy = Vector4.Multiply(derivative lanes i 1 c, scale), Vector4.Multiply(derivative lanes i 2 c, scale)
                    let rho = max (dx.LengthSquared()) (dy.LengthSquared())
                    l.Reg[v] <- sample t s l.Reg[c] (rho-1f)
                | _ -> invalidOp "Unexpected synchronization point"
                l.PC <- pc+1

let dispatch (p:Shader) bindings nx ny nz =
    let x,y,z = match p.Kernel.Stage with Compute size -> size | _ -> invalidOp "Not a compute pipeline"
    require (int64 p.Kernel.NextId * int64 (x*y*z) <= 16777216L) "Workgroup register limit exceeded"
    let lanes = Array.init (x*y*z) (fun i ->
        let l = Lane p
        l.Local <- struct(i%x,(i/x)%y,i/(x*y))
        l.Groups <- struct(nx,ny,nz)
        l)
    let shared = { Bytes=Array.zeroCreate p.Kernel.SharedBytes; Start=0; Size=p.Kernel.SharedBytes }
    for gz = 0 to nz-1 do
        for gy = 0 to ny-1 do
            for gx = 0 to nx-1 do
                for si = 0 to shared.Bytes.Length - 1 do shared.Bytes.[si] <- 0uy
                for l in lanes do l.Group <- struct(gx,gy,gz)
                run p bindings shared lanes
