// dotnet fsi tests/SpirVUpstream.fsx <directory containing cube.vert.inc and cube.frag.inc>
// Runs the unmodified Khronos cube demo shaders through the SPIR-V reader, the IR codec and the
// software executor. Expectations are derived from the GLSL (cube.vert, cube.frag), not from the IR.
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/SpirVReader.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open System.IO
open System.Numerics
open System.Text.RegularExpressions
open Gpu
open Gpu.Ir
open Rbt.Gpu.Device
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

let upstream =
    match fsi.CommandLineArgs with
    | [|_;dir|] -> dir
    | _ ->
        eprintfn "usage: dotnet fsi SpirVUpstream.fsx <upstream shader directory>"
        exit 2

/// Comma-separated 32-bit hex words. Only // comments are dropped; anything else unexpected fails.
let readWords name =
    let source = File.ReadAllText(Path.Combine(upstream,name))
    Regex.Replace(source,"//[^\n]*","").Split(',')
    |> Array.map (fun token ->
        let token = token.Trim()
        if not (Regex.IsMatch(token,"^0x[0-9a-fA-F]{8}$")) then failwithf "%s: bad word '%s'" name token
        Convert.ToUInt32(token,16))

let vert,frag = readWords "cube.vert.inc",readWords "cube.frag.inc"

let ok = function Ok value -> value | Error (message:string) -> failwith message

let load (stage:Stage) words : Kernel =
    let kernel = SpirVReader.decodeStageEntry stage "main" words |> ok
    let copy = IrBinary.encode kernel |> IrBinary.decode |> ok
    if copy.Stage <> stage then failwithf "expected stage %A, got %A" stage copy.Stage
    copy

let private invoke kernel (bindings:Bindings) count (setup:int -> Lane -> unit) =
    let shader = Shader.compile kernel
    let lanes = Array.init count (fun i -> let lane = Lane shader in setup i lane; lane)
    run shader bindings Unchecked.defaultof<Slice> lanes
    lanes

/// The negated <= makes NaN fail.
let expectClose label tolerance (expected:float[]) (actual:Vector4) =
    expected |> Array.iteri (fun c e ->
        if not (abs (float actual.[c] - e) <= tolerance) then
            failwithf "%s, component %d: expected %A, got %A" label c expected actual)

// --- vertex --------------------------------------------------------------------

let testVertex () =
    // Every value and intermediate is a small dyadic rational, so float32 results must be exact.
    let columns = [[|2f;0.5f;-1f;0.25f|]; [|-3f;4f;0.75f;1f|]; [|1.5f;-2f;5f;-0.5f|]; [|7f;-6f;3f;2f|]]
    let mvp = Array.concat columns
    let position i = [| float32 i-11f; float32 (i*i%17)*0.5f; 3f-float32 i*0.25f; float32 (1+i%3) |]
    let attr i = [| float32 i*0.125f; 1f-float32 i*0.0625f; -7f-float32 i; float32 (i%5) |]
    // std140: mat4 at 0, position[36] at 64, attr[36] at 640.
    let data =
        Array.concat [mvp; Array.collect position [|0..35|]; Array.collect attr [|0..35|]]
        |> Array.collect BitConverter.GetBytes
    let bindings = Bindings()
    bindings[struct(0,0)] <- Storage { Bytes=data; Start=0; Size=data.Length }
    let lanes = invoke (load Stage.Vertex vert) bindings 36 (fun i lane -> lane.Index <- uint32 i)
    for i in 0..35 do
        let p = position i
        let clip = Array.init 4 (fun row -> Seq.sum (seq { for col in 0..3 -> float mvp[col*4+row] * float p[col] }))
        expectClose $"vertex {i} gl_Position" 0.0 clip lanes[i].Position
        expectClose $"vertex {i} texcoord" 0.0 (Array.map float (attr i)) lanes[i].Outputs[0]
        expectClose $"vertex {i} frag_pos" 0.0 clip[..2] lanes[i].Outputs[1]

// --- fragment ------------------------------------------------------------------

// 2x2, row by row. Under the lights below, channels land on both sides of the sRGB threshold.
let texels = [| [|0.001f; 0.004f; 0.5f; 0.25f|]; [|0.9f; 0.003f; 0.0048f; 0.75f|]
                [|0.0043f; 0.2f; 0.002f; 1f|];   [|0.05f; 0f; 0.7f; 0.5f|] |]

let threshold = 0.0031308
let srgb x = if x <= threshold then x*12.92 else 1.055*Math.Pow(x,1.0/2.4)-0.055

let lighting (dx:float[]) (dy:float[]) =
    let x = dx[1]*dy[2]-dx[2]*dy[1]
    let y = dx[2]*dy[0]-dx[0]*dy[2]
    let z = dx[0]*dy[1]-dx[1]*dy[0]
    max 0.0 ((0.424*x+0.566*y+0.707*z)/sqrt (x*x+y*y+z*z))

let testFragment () =
    let kernel = load Stage.Fragment frag
    let image : Image =
        { Width=2; Height=2; Format=RGBA32Float
          Data=texels |> Array.concat |> Array.collect BitConverter.GetBytes }
    // Per lane: u, v and the texel that they select under the address mode, worked out by hand.
    let clamped = [| 0.25f,0.25f,0; 1.25f,0.25f,1; 0.25f,1.75f,2; 0.75f,0.75f,3 |]
    let repeated = [| 1.75f,0.25f,1; 1.25f,0.25f,0; 1.75f,-0.25f,3; 0.25f,1.75f,2 |]
    let cases =
        [ "facing", ClampToEdge, clamped, [|1.0;0.0;0.0|], [|0.0;1.0;0.0|]
          "tilted", Repeat, repeated, [|0.25;0.0;-0.5|], [|0.0;0.5;-0.5|]   // normal along (2,1,1)
          "backface", ClampToEdge, clamped, [|0.0;1.0;0.0|], [|1.0;0.0;0.0|] ]
    let origin = [|3.0;-2.0;0.5|]
    let seen = ResizeArray<float>()
    for name,mode,coords,dx,dy in cases do
        let sampler : SamplerDescriptor =
            { AddressModeU=mode; AddressModeV=mode; AddressModeW=mode
              MagFilter=Nearest; MinFilter=Nearest; MipmapFilter=Nearest
              MaxAnisotropy=1f; Compare=Option.None }
        let bindings = Bindings()
        bindings[struct(0,1)] <- Texture(image,Some sampler)
        let lanes =
            invoke kernel bindings 4 (fun i lane ->
                let u,v,_ = coords[i]
                // A planar quad, so coarse and fine derivatives agree.
                let at c = float32 (origin[c] + float (i &&& 1) * dx[c] + float (i >>> 1) * dy[c])
                lane.Inputs[0] <- Vector4(u,v,99f,-99f)
                lane.Inputs[1] <- Vector4(at 0,at 1,at 2,0f))
        let light = lighting dx dy
        if (name = "backface") <> (light = 0.0) then failwithf "%s: bad test geometry, light %g" name light
        for i in 0..3 do
            let _,_,texel = coords[i]
            let linear = texels[texel] |> Array.map (fun t -> light * float t)
            seen.AddRange(linear[..2])
            let expected = [| srgb linear[0]; srgb linear[1]; srgb linear[2]; linear[3] |]
            expectClose $"{name}, lane {i}" (if light = 0.0 then 0.0 else 2e-6) expected lanes[i].Outputs[0]
    // Keep the data honest: both branches must be exercised close to the threshold.
    if not (seen.Exists(fun x -> x > 0.0028 && x <= threshold) && seen.Exists(fun x -> x > threshold && x < 0.0035)) then
        failwith "test data no longer straddles the sRGB threshold"

// --- rejection -----------------------------------------------------------------

let expectError name stage entry words =
    match SpirVReader.decodeStageEntry stage entry words with
    | Error (_:string) -> ()
    | Ok (_:Kernel) -> failwithf "%s was accepted" name

/// Instructions after the five-word header, each including its opcode word.
let instructions (words:uint32[]) =
    let rec go i found =
        if i = words.Length then List.rev found
        else
            let n = int (words[i] >>> 16)
            if n = 0 || i+n > words.Length then failwithf "malformed instruction at word %d" i
            go (i+n) (words[i..i+n-1]::found)
    go 5 []

let is opcode (ins:uint32[]) = ins[0] &&& 0xffffu = opcode

/// Edit the first matching instruction. Operands are found by structure, never by a fixed ID.
let patch pick edit (words:uint32[]) =
    let all = instructions words
    let at = List.findIndex pick all
    let result = Array.concat (words[..4] :: List.mapi (fun i ins -> if i = at then edit ins else ins) all)
    if result = words then failwith "patch changed nothing"
    result

let testRejection () =
    expectError "vertex module as fragment" Stage.Fragment "main" vert
    expectError "fragment module as vertex" Stage.Vertex "main" frag
    expectError "unknown vertex entry" Stage.Vertex "missing" vert
    expectError "unknown fragment entry" Stage.Fragment "missing" frag

    // OpFunctionCall: result type, result, callee, arguments
    let call = is 57u
    let calls = instructions frag |> List.filter call
    let other = calls |> List.find (fun c -> c[3] <> calls.Head[3] && c[1] <> calls.Head[1])
    let bad name pick edit = expectError name Stage.Fragment "main" (patch pick edit frag)
    bad "call to a helper with another signature" call (Array.updateAt 3 other[3])
    bad "call with the wrong result type" call (Array.updateAt 1 other[1])
    bad "call with a missing argument" call (fun ins ->
        let n = ins.Length-1
        Array.updateAt 0 (uint32 n <<< 16 ||| 57u) ins[..n-1])
    // OpFunctionParameter: type, result
    let parameters = instructions frag |> List.filter (is 55u)
    let otherType = parameters |> List.find (fun p -> p[1] <> parameters.Head[1]) |> Array.item 1
    bad "parameter that contradicts its function type" (is 55u) (Array.updateAt 1 otherType)

    let find pick = instructions vert |> List.find pick
    let bad name pick edit = expectError name Stage.Vertex "main" (patch pick edit vert)
    // OpTypeMatrix: result, column type, columns. OpTypeStruct: result, members.
    let matrix = find (is 24u)
    bad "matrix member retyped as a vector" (fun i -> is 30u i && i.Length > 2 && i[2] = matrix[1]) (Array.updateAt 2 matrix[2])
    // OpTypeVector: result, component type, count. OpMatrixTimesVector: result type, result, operands.
    let vec3 = find (fun i -> is 23u i && i[3] = 3u)
    bad "mat4 * vec4 yielding vec3" (is 145u) (Array.updateAt 1 vec3[1])

testVertex ()
testFragment ()
testRejection ()
printfn "SPIR-V reader: upstream cube vertex and fragment shaders passed"
