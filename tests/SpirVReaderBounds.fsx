// dotnet fsi tests/SpirVReaderBounds.fsx
//
// Loops, helper calls, entry selection, inexpressible semantics and hostile-input limits of SpirVReader.
// Run under a timeout and memory limit: an unguarded reader can overflow its
// stack (which kills FSI) or expand about a million values on the gates below.
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/SpirVReader.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs"

open System
open System.Numerics
open Gpu
open Rbt.Gpu.Software
open Rbt.Gpu.Software.Memory
open Rbt.Gpu.Software.Execution

// --- Hand assembly (opcode numbers from the SPIR-V specification) ---------------

let op opcode operands = (uint32 (List.length operands + 1) <<< 16 ||| opcode)::operands
let text (s:string) =
    let bytes = Array.zeroCreate<byte> ((s.Length/4+1)*4)
    Text.Encoding.ASCII.GetBytes(s,0,s.Length,bytes,0) |> ignore
    [for i in 0..4..bytes.Length-4 -> BitConverter.ToUInt32(bytes,i)]
let f32 (x:float32) = BitConverter.ToUInt32(BitConverter.GetBytes(x),0)

let fn result id ty = op 54u [result;id;0u;ty]
let param ty id = op 55u [ty;id]
let fnEnd = op 56u []
let call ty id callee args = op 57u (ty::id::callee::args)
let local ptrTy id = op 59u [ptrTy;id;7u]
let load ty id ptr = op 61u [ty;id;ptr]
let store ptr value = op 62u [ptr;value]
let label id = op 248u [id]
let branch target = op 249u [target]
let branchIf cond yes no = op 250u [cond;yes;no]
let ret = op 253u []
let retValue id = op 254u [id]
let constant ty id bits = op 43u [ty;id;bits]
let iadd id a b = op 128u [8u;id;a;b]
let fadd id a b = op 129u [7u;id;a;b]
let fmul id a b = op 133u [7u;id;a;b]
let iless id a b = op 177u [9u;id;a;b]

// Execution models: 0 Vertex, 4 Fragment, 5 GLCompute. Every ID used here is < 1000.
// The preamble holds further capabilities, then extended instruction imports.
let assembleWith preamble entries sections =
    [|yield! [0x07230203u;0x00010000u;0u;1000u;0u]
      yield! op 17u [1u]                                    // Capability Shader
      yield! preamble
      yield! op 14u [0u;1u]                                 // Logical GLSL450
      for model,id,name,io in entries do yield! op 15u ([model;id] @ text name @ io)
      for model,id,_,_ in entries do
          if model = 4u then yield! op 16u [id;7u]          // OriginUpperLeft
          if model = 5u then yield! op 16u [id;17u;1u;1u;1u] // LocalSize
      yield! List.concat sections|]
let assemble entries sections = assembleWith [] entries sections

let types =
    List.concat [
        op 19u [5u]; op 33u [6u;5u]                         // void; void()
        op 22u [7u;32u]; op 21u [8u;32u;1u]; op 20u [9u]    // f32; i32; bool
        op 32u [10u;1u;7u]; op 32u [11u;3u;7u]              // Input/Output f32*
        op 32u [12u;7u;7u]; op 32u [13u;7u;8u]              // Function f32*/i32*
        op 33u [14u;7u;7u]; op 33u [15u;5u;12u;12u]         // f32(f32); void(f32*,f32*)
        op 23u [27u;7u;4u]; op 32u [28u;3u;27u]             // vec4; Output vec4*
        constant 8u 20u 0u; constant 8u 21u 1u; constant 8u 26u 2u
        constant 7u 23u (f32 0f); constant 7u 24u (f32 1f); constant 7u 25u (f32 2f) ]

// layout(location=0) in float %3; layout(location=0) out float %4;
let ioLocations = op 71u [3u;30u;0u] @ op 71u [4u;30u;0u]
let ioVariables = op 59u [10u;3u;1u] @ op 59u [11u;4u;3u]
let shaderWith preamble annotations decls functions =
    assembleWith preamble [4u,2u,"main",[3u;4u]]
        [ioLocations; List.concat annotations; types; ioVariables; List.concat decls; List.concat functions]
let shader annotations decls functions = shaderWith [] annotations decls functions
let main body = fn 5u 2u 6u @ label 40u @ List.concat body @ fnEnd
let copyInput = [load 7u 41u 3u; store 4u 41u]
let copyShader decls = shader [] decls [main (copyInput @ [ret])]

// --- Checks ---------------------------------------------------------------------

let failures = ResizeArray<string>()
let check name test =
    try test () with e -> failures.Add(sprintf "%s: %s" name e.Message)

let decoded = function Ok k -> k | Error msg -> failwithf "valid module rejected: %s" msg
let rejected = function
    | Error msg when not (String.IsNullOrWhiteSpace msg) -> ()
    | Error _ -> failwith "rejected without a diagnostic"
    | Ok (_:Ir.Kernel) -> failwith "invalid module accepted"

let input = 1.5f
let internal executeWith (value:Vector4) kernel =   // Lane is internal
    let p = Shader.compile kernel
    let lane = Lane p
    lane.Inputs[0] <- value
    run p (Bindings()) Unchecked.defaultof<Slice> [|lane|]
    lane
let internal execute kernel = executeWith (Vector4(input,0f,0f,0f)) kernel
let produces (expected:float32) kernel =
    let actual = (execute kernel).Outputs[0].X
    if actual <> expected then failwithf "expected %g, got %g" expected actual   // NaN also fails
let accept name expected words =
    check name (fun () -> SpirVReader.decode words |> decoded |> produces expected)
// Each mutation is tested beside the valid module it was derived from.
let gate name expected good bad =
    accept (name + " (valid base)") expected good
    for detail,words in bad do
        check (sprintf "%s: %s" name detail) (fun () -> SpirVReader.decode words |> rejected)

// --- Structured loops -------------------------------------------------------------

// for (i=0; i<6; i++) { if (i==2) continue; sum += i; } y = sum*x;
// Skipping the continue block on the early branch would never terminate.
accept "variable loop with early continue" (13f*input) (
    shader [] [constant 8u 22u 6u] [main [
        local 13u 41u; local 12u 42u
        store 41u 20u; store 42u 23u; load 7u 43u 3u; branch 44u
        label 44u; op 246u [52u;51u;0u]; branch 45u          // LoopMerge merge continue
        label 45u; load 8u 46u 41u; iless 47u 46u 22u; branchIf 47u 48u 52u
        label 48u; load 8u 49u 41u; op 170u [9u;50u;49u;26u] // IEqual
        op 247u [53u;0u]; branchIf 50u 51u 53u               // SelectionMerge
        label 53u; load 8u 54u 41u; op 111u [7u;55u;54u]     // ConvertSToF
        load 7u 56u 42u; fadd 57u 56u 55u; store 42u 57u; branch 51u
        label 51u; load 8u 58u 41u; iadd 59u 58u 21u; store 41u 59u; branch 44u
        label 52u; load 7u 60u 42u; fmul 61u 60u 43u; store 4u 61u; ret ]])

// a,b = 0,x; for (i=0; i<n; i++) a,b = b,a+b; y = a;
// Needs parallel phi copies, a body value on the back edge and a header value after the loop.
let fibonacci n =
    shader [] [constant 8u 22u n] [main [
        load 7u 41u 3u; branch 42u
        label 42u
        op 245u [8u;43u;20u;40u;51u;49u]                     // Phi i
        op 245u [7u;44u;23u;40u;45u;49u]                     // Phi a
        op 245u [7u;45u;41u;40u;48u;49u]                     // Phi b
        iless 46u 43u 22u; op 246u [50u;49u;0u]; branchIf 46u 47u 50u
        label 47u; fadd 48u 44u 45u; branch 49u
        label 49u; iadd 51u 43u 21u; branch 42u
        label 50u; store 4u 44u; ret ]]
for n,factor in [0u,0f; 1u,1f; 6u,8f] do
    accept (sprintf "phi loop, %d iterations" n) (factor*input) (fibonacci n)

// --- Helper calls -----------------------------------------------------------------

// float f(float a) { float t = 1; t += a; return t*2; } y = f(x) + f(f(x));
accept "locals are fresh for each call" 17f (
    shader [] [] [
        main [load 7u 41u 3u; call 7u 42u 100u [41u]; call 7u 43u 100u [41u]; call 7u 44u 100u [43u]
              fadd 45u 42u 44u; store 4u 45u; ret]
        fn 7u 100u 14u; param 7u 101u; label 102u
        op 59u [12u;103u;7u;24u]                             // initialized local
        load 7u 104u 103u; fadd 105u 104u 101u; store 103u 105u
        load 7u 106u 103u; fmul 107u 106u 25u; retValue 107u; fnEnd ])

// void f(inout float p, inout float q) { p += 1; q *= 2; } v=x; w=2; f(v,v); f(v,w); y = v*w;
accept "pointer arguments alias caller storage" 24f (
    shader [op 71u [101u;20u]; op 71u [102u;20u]] [] [       // Decorate Aliased
        main [local 12u 42u; local 12u 43u
              load 7u 41u 3u; store 42u 41u; store 43u 25u
              call 5u 44u 100u [42u;42u]; call 5u 45u 100u [42u;43u]
              load 7u 46u 42u; load 7u 47u 43u; fmul 48u 46u 47u; store 4u 48u; ret]
        fn 5u 100u 15u; param 12u 101u; param 12u 102u; label 103u
        load 7u 104u 101u; fadd 105u 104u 24u; store 101u 105u
        load 7u 106u 102u; fmul 107u 106u 25u; store 102u 107u; ret; fnEnd ])

// float f(float a) { if (a > 1) return a*2; return a+1; } y = f(x) + f(1);
accept "early return leaves only the helper" 5f (
    shader [] [] [
        main [load 7u 41u 3u; call 7u 42u 100u [41u]; call 7u 43u 100u [24u]
              fadd 44u 42u 43u; store 4u 44u; ret]
        fn 7u 100u 14u; param 7u 101u; label 102u
        op 186u [9u;103u;101u;24u]                           // FOrdGreaterThan
        op 247u [105u;0u]; branchIf 103u 104u 105u
        label 104u; fmul 106u 101u 25u; retValue 106u
        label 105u; fadd 107u 101u 24u; retValue 107u; fnEnd ])

// --- Entry selection ----------------------------------------------------------------

// Vertex: Position=(x,0,0,1), y=x+1. Fragment: y=x*2.
let vertexEntry name = 0u,2u,name,[3u;4u;29u]
let fragmentEntry name = 4u,60u,name,[3u;4u]
let stagesWith preamble modes entries =
    assembleWith preamble entries [
        modes
        ioLocations; op 71u [29u;11u;0u]; types; ioVariables // BuiltIn Position
        op 59u [28u;29u;3u]
        main [load 7u 41u 3u; op 80u [27u;42u;41u;23u;23u;24u]; store 29u 42u
              fadd 43u 41u 24u; store 4u 43u; ret]
        fn 5u 60u 6u; label 61u; load 7u 62u 3u; fmul 63u 62u 25u; store 4u 63u; ret; fnEnd ]
let stages entries = stagesWith [] [] entries
let isVertex (kernel:Ir.Kernel) =
    if kernel.Stage <> Ir.Stage.Vertex then failwithf "expected Vertex, got %A" kernel.Stage
    let lane = execute kernel
    if lane.Outputs[0].X <> input+1f || lane.Position <> Vector4(input,0f,0f,1f) then
        failwithf "wrong vertex results %A %A" lane.Outputs[0] lane.Position
let isFragment (kernel:Ir.Kernel) =
    if kernel.Stage <> Ir.Stage.Fragment then failwithf "expected Fragment, got %A" kernel.Stage
    produces (input*2f) kernel

for order,entries in ["vertex first",[vertexEntry "main";fragmentEntry "main"]
                      "fragment first",[fragmentEntry "main";vertexEntry "main"]] do
    let words = stages entries
    check ("same-name Vertex, " + order) (fun () ->
        SpirVReader.decodeStageEntry Ir.Stage.Vertex "main" words |> decoded |> isVertex)
    check ("same-name Fragment, " + order) (fun () ->
        SpirVReader.decodeStageEntry Ir.Stage.Fragment "main" words |> decoded |> isFragment)
    check ("ambiguous decodeEntry, " + order) (fun () -> SpirVReader.decodeEntry "main" words |> rejected)
    check ("unknown stage entry, " + order) (fun () ->
        SpirVReader.decodeStageEntry Ir.Stage.Vertex "other" words |> rejected)

check "unique names" (fun () ->
    let words = stages [vertexEntry "vs";fragmentEntry "fs"]
    SpirVReader.decodeEntry "vs" words |> decoded |> isVertex
    SpirVReader.decodeEntry "fs" words |> decoded |> isFragment
    SpirVReader.decodeStageEntry Ir.Stage.Vertex "fs" words |> rejected)

// Execution modes matter only to the entry they are on: Vertex is %2, Fragment is %60.
let withMode operands =
    let floatControls = op 17u [4468u] @ op 10u (text "SPV_KHR_float_controls") // Capability RoundingModeRTZ
    stagesWith floatControls (op 16u operands) [vertexEntry "main";fragmentEntry "main"]
let rejectedFor (reason:string) = function
    | Error (msg:string) when msg.Contains(reason) -> ()
    | Error msg -> failwithf "expected '%s', got: %s" reason msg
    | Ok (_:Ir.Kernel) -> failwith "invalid module accepted"
let selectMain stage words = SpirVReader.decodeStageEntry stage "main" words
let unsupportedMode,otherStage = "unsupported execution mode","execution mode of another stage"
for detail,reason,operands in [
    "RoundingModeRTZ",unsupportedMode,[4463u;32u]
    "OriginLowerLeft",unsupportedMode,[8u]
    "unknown",unsupportedMode,[0xffffu]
    "LocalSize",otherStage,[17u;1u;1u;1u] ] do
    check (sprintf "mode on Fragment: %s" detail) (fun () ->
        let words = withMode (60u::operands)
        selectMain Ir.Stage.Vertex words |> decoded |> isVertex
        selectMain Ir.Stage.Fragment words |> rejectedFor reason)
for detail,reason,operands in [
    "RoundingModeRTZ",unsupportedMode,[4463u;32u]
    "OriginUpperLeft",otherStage,[7u] ] do
    check (sprintf "mode on Vertex: %s" detail) (fun () ->
        let words = withMode (2u::operands)
        selectMain Ir.Stage.Fragment words |> decoded |> isFragment
        selectMain Ir.Stage.Vertex words |> rejectedFor reason)
check "DepthReplacing" (fun () ->
    selectMain Ir.Stage.Fragment (withMode [60u;12u]) |> decoded |> isFragment)
check "OriginUpperLeft with an operand" (fun () ->
    selectMain Ir.Stage.Fragment (withMode [60u;7u;0u]) |> rejectedFor "malformed")

// assemble already gives the entry a valid LocalSize 1 1 1; `size` follows it.
let computeSize size =
    assemble [5u,2u,"main",[]] [size; types; main [ret]]
check "LocalSize (valid base)" (fun () ->
    let kernel = SpirVReader.decode (computeSize []) |> decoded
    if kernel.Stage <> Ir.Stage.Compute (1,1,1) then failwithf "wrong stage %A" kernel.Stage)
for detail,reason,size in [
    "zero","workgroup size",[1u;0u;1u]
    "out of range","workgroup size",[1u;1u;0x80000000u]
    "missing operand","malformed LocalSize",[1u;1u]
    "extra operand","malformed LocalSize",[1u;1u;1u;1u] ] do
    check ("LocalSize: " + detail) (fun () ->
        SpirVReader.decode (computeSize (op 16u (2u::17u::size))) |> rejectedFor reason)

// Each stage has its own location-0 variables, with incompatible types:
// Vertex: float %3 -> float %4 (y=x+1) and Position %29. Fragment: vec4 %32 -> vec4 %33 (y=x+x).
// Helper %100 reads the Vertex input and is not called by either valid entry.
let vertexIO,fragmentIO = [3u;4u;29u],[32u;33u]
let separateIO arrange vertexIO fragmentIO vertexExtra fragmentExtra =
    assemble (arrange [0u,2u,"main",vertexIO; 4u,60u,"main",fragmentIO]) [
        ioLocations; op 71u [32u;30u;0u]; op 71u [33u;30u;0u]; op 71u [29u;11u;0u]
        types; op 32u [31u;1u;27u]                           // Input vec4*
        ioVariables; op 59u [28u;29u;3u]; op 59u [31u;32u;1u]; op 59u [28u;33u;3u]
        main [load 7u 41u 3u; op 80u [27u;42u;41u;23u;23u;24u]; store 29u 42u
              fadd 43u 41u 24u; store 4u 43u; vertexExtra; ret]
        fn 5u 60u 6u; label 61u; load 27u 62u 32u; op 129u [27u;63u;62u;62u]; store 33u 63u
        fragmentExtra; ret; fnEnd
        fn 7u 100u 14u; param 7u 101u; label 102u
        load 7u 103u 3u; fadd 104u 103u 101u; retValue 104u; fnEnd ]

let hasInterface ty (kernel:Ir.Kernel) =
    let inputs = [for i in kernel.Inputs -> i.Index,i.Ty]
    let outputs = [for o in kernel.Outputs -> o.Index,o.Ty]
    if inputs <> [0,ty] || outputs <> [0,ty] then
        failwithf "expected only %A at location 0, got inputs %A, outputs %A" ty inputs outputs
let internal hasSingleSlots (lane:Lane) =
    if lane.Inputs.Length <> 1 || lane.Outputs.Length <> 1 then
        failwithf "expected one input and output slot, got %d and %d" lane.Inputs.Length lane.Outputs.Length

for order,arrange in ["vertex first",id; "fragment first",List.rev] do
    let select stage words = SpirVReader.decodeStageEntry stage "main" words
    let words = separateIO arrange vertexIO fragmentIO [] []
    check ("separate Vertex interface, " + order) (fun () ->
        let kernel = select Ir.Stage.Vertex words |> decoded
        hasInterface (Ir.Ty.Scalar Ir.F32) kernel
        hasSingleSlots (execute kernel)
        isVertex kernel)
    check ("separate Fragment interface, " + order) (fun () ->
        let kernel = select Ir.Stage.Fragment words |> decoded
        if kernel.Stage <> Ir.Stage.Fragment then failwithf "expected Fragment, got %A" kernel.Stage
        hasInterface (Ir.Ty.Vec(Ir.F32,4)) kernel
        let value = Vector4(1.5f,-2f,3f,4f)
        let lane = executeWith value kernel
        hasSingleSlots lane
        if lane.Outputs[0] <> value+value then failwithf "wrong fragment result %A" lane.Outputs[0])
    // The base module is accepted above; each case below references an unlisted variable.
    for detail,stage,vertexIO,fragmentIO,vertexExtra,fragmentExtra in [
        "Vertex input",Ir.Stage.Vertex,[4u;29u],fragmentIO,[],[]
        "Vertex output",Ir.Stage.Vertex,[3u;29u],fragmentIO,[],[]
        "Fragment input",Ir.Stage.Fragment,vertexIO,[33u],[],[]
        "Fragment output",Ir.Stage.Fragment,vertexIO,[32u],[],[]
        "Fragment variable in Vertex",Ir.Stage.Vertex,vertexIO,fragmentIO,load 27u 44u 32u,[]
        "Vertex variable in Fragment",Ir.Stage.Fragment,vertexIO,fragmentIO,[],load 7u 64u 3u
        "Vertex variable in called helper",Ir.Stage.Fragment,vertexIO,fragmentIO,[],call 7u 64u 100u [24u] ] do
        check (sprintf "omitted interface: %s, %s" detail order) (fun () ->
            separateIO arrange vertexIO fragmentIO vertexExtra fragmentExtra |> select stage |> rejected)

// --- Cyclic declarations --------------------------------------------------------------

// struct S { float v; }; S s = %71; y = s.v;
let structConstant constants =
    shader [] ([op 30u [70u;7u]; op 32u [76u;7u;70u]] @ constants) [
        main [op 59u [76u;42u;7u;71u]; op 65u [12u;43u;42u;20u]; load 7u 44u 43u; store 4u 44u; ret]]
gate "constant cycle" 1f (structConstant [op 44u [70u;71u;24u]]) [
    "self", structConstant [op 44u [70u;71u;71u]]
    "mutual", structConstant [op 44u [70u;71u;73u]; op 44u [70u;73u;71u]] ]

let structType field = copyShader [op 30u [70u;field]]
gate "struct cycle" input (structType 7u) ["self", structType 70u]
let arrayType element = copyShader [op 28u [74u;element;21u]]
gate "array cycle" input (arrayType 7u) ["self", arrayType 74u]
let structAndArray field = copyShader [op 30u [70u;field]; op 28u [74u;70u;21u]]
gate "struct/array cycle" input (structAndArray 7u) ["mutual", structAndArray 74u]
let arrayLength lengthTy = copyShader [constant lengthTy 75u 2u; op 28u [74u;7u;75u]]
gate "array length cycle" input (arrayLength 8u) ["length typed by its own array", arrayLength 74u]

// --- Dimensions and expansion -----------------------------------------------------------

let vectorType n = copyShader [op 23u [70u;7u;n]]
gate "vector width" input (vectorType 3u) [for n in [0u;5u;0x40000000u] -> string n, vectorType n]
let matrixType n = copyShader [op 24u [70u;27u;n]]
gate "matrix columns" input (matrixType 4u) [for n in [0u;5u;0x40000000u] -> string n, matrixType n]

let withLocal ptrTy decls = shader [] decls [main (local ptrTy 42u :: copyInput @ [ret])]
// The largest length just exceeds the software shader's 1,000,000-value limit.
let localArray n = withLocal 77u [constant 8u 75u n; op 28u [74u;7u;75u]; op 32u [77u;7u;74u]]
gate "local array length" input (localArray 4u) [
    for n in [0u;0xffffffffu;1048577u] -> string (int n), localArray n]

// Nested 16-member structs: five short declarations describe 16^5 scalars.
let structTree depth =
    withLocal 96u [
        for level in 0u..depth-1u do
            op 30u ((80u+level)::List.replicate 16 (if level = 0u then 7u else 79u+level))
        op 32u [96u;7u;79u+depth] ]
gate "aggregate expansion" input (structTree 1u) ["16^5 leaves", structTree 5u]

// shared float a[n][n]; a[1][2] = 1; at n=65536 the byte size is 2^34, which wraps to zero in 32 bits.
// The access matters: shared memory is only allocated for variables that the entry point uses.
let sharedArray n =
    assemble [5u,2u,"main",[]] [
        types; constant 8u 90u n; op 28u [91u;7u;90u]; op 28u [92u;91u;90u]
        op 32u [93u;4u;92u]; op 32u [95u;4u;7u]; op 59u [93u;94u;4u]
        main [op 65u [95u;41u;94u;21u;26u]; store 41u 24u; ret] ]
check "shared array (valid base)" (fun () ->
    let p = SpirVReader.decode (sharedArray 4u) |> decoded |> Shader.compile
    if p.Kernel.SharedBytes <> 64 then failwithf "expected 64 shared bytes, got %d" p.Kernel.SharedBytes)
check "shared array size overflow" (fun () -> SpirVReader.decode (sharedArray 65536u) |> rejected)

// --- Control flow -------------------------------------------------------------------------

// 40 -> 43 -> 44 -> 45, with the three branch targets variable.
let blocks a b c =
    shader [] [] [main (copyInput @ [branch a; label 43u; branch b; label 44u; branch c; label 45u; ret])]
gate "branches" input (blocks 43u 44u 45u) [
    "missing target", blocks 43u 44u 999u
    "self cycle", blocks 43u 43u 45u
    "two-block cycle", blocks 43u 44u 43u
    "branch to entry block", blocks 43u 44u 40u ]

let unreachableBlock id = shader [] [] [main (copyInput @ [branch 43u; label 43u; ret; label id; ret])]
gate "labels" input (unreachableBlock 44u) ["duplicate", unreachableBlock 43u]

let ending tail = shader [] [] [main (copyInput @ tail)]
gate "block termination" input (ending [ret]) [
    "duplicate return", ending [ret;ret]
    "branch after return", ending [ret;branch 43u;label 43u;ret]
    "instruction after return", ending [ret;store 4u 41u]
    "missing terminator", ending [] ]

// --- Recursion and inlining budget -----------------------------------------------------------

// float leaf(float a) { return a+1; }
let leaf id = List.concat [fn 7u id 14u; param 7u (id+1u); label (id+2u); fadd (id+3u) (id+1u) 24u; retValue (id+3u); fnEnd]
// float caller(float a) { return callee(a) + ... + callee(a); }
let caller id callee count =
    let result i = id+3u+i
    let sum i = if i = 0u then result 0u else id+3u+count+i
    List.concat [
        fn 7u id 14u; param 7u (id+1u); label (id+2u)
        List.concat [for i in 0u..count-1u -> call 7u (result i) callee [id+1u]]
        List.concat [for i in 1u..count-1u -> fadd (sum i) (sum (i-1u)) (result i)]
        retValue (sum (count-1u)); fnEnd ]
let callShader helpers =
    shader [] [] (main [load 7u 41u 3u; call 7u 42u 100u [41u]; store 4u 42u; ret]::helpers)
// `depth` nested helpers below main, each calling the next `count` times.
let chain depth count =
    let id level = 100u+20u*level
    callShader [
        for level in 0u..depth-2u do caller (id level) (id (level+1u)) count
        leaf (id (depth-1u)) ]

gate "recursion" (input+1f) (callShader [caller 100u 120u 1u; leaf 120u]) [
    "direct", callShader [caller 100u 100u 1u; leaf 120u]
    "mutual", callShader [caller 100u 120u 1u; caller 120u 100u 1u]
    "three-way", callShader [caller 100u 120u 1u; caller 120u 140u 1u; caller 140u 100u 1u] ]
// 15 and 17 are on the same side of the limit whether or not main counts as a level.
gate "call depth" (input+1f) (chain 15u 1u) ["17 helpers", chain 17u 1u]
// Nine levels stay within the depth limit but inline to 5^8 leaves, over a million values.
gate "inlining fan-out" (25f*(input+1f)) (chain 3u 5u) ["5^8 leaves", chain 9u 5u]

// --- Signatures and returns --------------------------------------------------------------------

// The helper ignores its argument, so only signature checks can notice a bad one.
type Signature =
    { Result:uint32; Params:uint32 list; Return:uint32 list
      CallResult:uint32; Callee:uint32; Args:uint32 list; MainReturn:uint32 list }
let valid =
    { Result=7u; Params=param 7u 101u; Return=retValue 25u
      CallResult=7u; Callee=100u; Args=[41u]; MainReturn=ret }
let signature s =
    shader [] [] [
        main [load 7u 41u 3u; call s.CallResult 42u s.Callee s.Args; store 4u 42u; s.MainReturn]
        fn s.Result 100u 14u; s.Params; label 102u; s.Return; fnEnd ]
gate "signature" 2f (signature valid) [
    "missing argument", signature { valid with Args=[] }
    "extra argument", signature { valid with Args=[41u;41u] }
    "argument type", signature { valid with Args=[20u] }
    "call result type", signature { valid with CallResult=8u }
    "unknown callee", signature { valid with Callee=999u }
    "function result type", signature { valid with Result=8u }
    "missing parameter", signature { valid with Params=[] }
    "extra parameter", signature { valid with Params=param 7u 101u @ param 7u 103u }
    "parameter type", signature { valid with Params=param 8u 101u }
    "return value type", signature { valid with Return=retValue 20u }
    "unknown return value", signature { valid with Return=retValue 999u }
    "void return from float function", signature { valid with Return=ret }
    "value return from void function", signature { valid with MainReturn=retValue 24u } ]

// --- Constant types ------------------------------------------------------------------------------

let scalarConstant operands = copyShader [op 43u operands]
gate "scalar constant" input (scalarConstant [8u;75u;1u]) [
    "void type", scalarConstant [5u;75u;1u]
    "bool type", scalarConstant [9u;75u;1u]
    "function type", scalarConstant [14u;75u;1u]
    "vector type", scalarConstant [27u;75u;1u]
    "unknown type", scalarConstant [999u;75u;1u]
    "missing literal", scalarConstant [8u;75u]
    "extra literal", scalarConstant [8u;75u;1u;0u] ]
let trueConstant ty = copyShader [op 41u [ty;75u]]
gate "boolean constant" input (trueConstant 9u) ["integer type", trueConstant 8u]
let vectorConstant members = copyShader [op 44u (27u::75u::members)]
gate "vector constant" input (vectorConstant [23u;24u;25u;24u]) [
    "too few members", vectorConstant [23u;24u;25u]
    "too many members", vectorConstant [23u;24u;25u;24u;23u]
    "member type", vectorConstant [23u;24u;25u;20u]
    "unknown member", vectorConstant [23u;24u;25u;999u] ]

// --- Semantics that the IR cannot express -----------------------------------------------------------

// Every module here is valid SPIR-V. Each rejected one differs from an accepted one only in the
// decoration or instruction number that the IR has no way to preserve.

// y = x*2 + 1, with the product in %42 and the sum in %43.
let mulAdd annotations =
    shader annotations [] [main [load 7u 41u 3u; fmul 42u 41u 25u; fadd 43u 42u 24u; store 4u 43u; ret]]
accept "explicit multiply and add" (input*2f+1f) (mulAdd [])
for name,target in ["multiply",42u; "add",43u] do
    // RelaxedPrecision (0) may be ignored, so decorating the result is not itself an error.
    gate ("decorated " + name) (input*2f+1f) (mulAdd [op 71u [target;0u]]) [
        "NoContraction", mulAdd [op 71u [target;42u]] ]

// y = instruction(x, 2, 1). FMix (46) takes the same operands as Fma (50): x*(1-1) + 2*1 = 2.
let ternaryExt instruction =
    shaderWith (op 11u (70u::text "GLSL.std.450")) [] [] [   // ExtInstImport
        main [load 7u 41u 3u; op 12u [7u;42u;70u;instruction;41u;25u;24u]; store 4u 42u; ret]]
gate "GLSL.std.450 ternary" 2f (ternaryExt 46u) ["Fma", ternaryExt 50u]

// y = derivative(x). Fine and Coarse need Capability DerivativeControl (51), which the base has too.
let derivativeOf opcode =
    shaderWith (op 17u [51u]) [] [] [main [load 7u 41u 3u; op opcode [7u;42u;41u]; store 4u 42u; ret]]
for name,standard,fine,coarse,expected in ["DPdx",207u,210u,213u,2f; "DPdy",208u,211u,214u,5f] do
    check (name + " (valid base)") (fun () ->
        let p = SpirVReader.decode (derivativeOf standard) |> decoded |> Shader.compile
        let lanes = Array.init 4 (fun _ -> Lane p)
        // Linear over the quad, so the result does not depend on how the default mode is implemented.
        [1f;3f;6f;8f] |> List.iteri (fun i x -> lanes[i].Inputs[0] <- Vector4(x,0f,0f,0f))
        run p (Bindings()) Unchecked.defaultof<Slice> lanes
        let actual = [for lane in lanes -> lane.Outputs[0].X]
        if actual <> List.replicate 4 expected then failwithf "expected %g in each lane, got %A" expected actual)
    for mode,opcode in ["Fine",fine; "Coarse",coarse] do
        check (name + mode) (fun () -> SpirVReader.decode (derivativeOf opcode) |> rejected)

if failures.Count > 0 then
    for failure in failures do eprintfn "FAIL %s" failure
    eprintfn "SPIR-V reader bounds: %d checks failed" failures.Count
    exit 1
printfn "SPIR-V reader: loops, helper calls, entry selection and hostile-input bounds passed"
