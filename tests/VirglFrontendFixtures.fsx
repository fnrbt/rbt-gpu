// Mesa captures from tests/virgl-input and what checks of their replay share.
// The loading script references the VirGL frontend and loads the VirGL backend first.

open System
open System.IO
open System.Text
open System.Text.Json
open Gpu.Virgl

type Context = Rbt.Gpu.Frontends.Virgl.Context

let ensure label condition = if not condition then failwith label
let ok label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

// --- guest fixtures -------------------------------------------------------------

/// Numeric fields are in the argument order of the matching Context method.
type GuestEvent =
    | Create of uint32[]
    | Put of uint32[] * byte[]
    | Submit of uint32[]
    | Unref of uint32

/// Rgba is what glReadPixels returned: RGBA8, bottom row first.
type Fixture = { Name: string; Width: int; Target: uint32; Events: GuestEvent[]; Rgba: byte[] }

/// Size of every captured target.
let targetWidth, targetHeight = 32, 24

let readFixture name = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "virgl-input", name))

let parseFixture name (json: string) : Fixture =
    use document = JsonDocument.Parse json
    let hex (element: JsonElement) (field: string) = Convert.FromHexString(element.GetProperty(field).GetString())
    let numbers (element: JsonElement) (fields: string[]) =
        fields |> Array.map (fun field -> element.GetProperty(field).GetUInt32())
    let event (element: JsonElement) =
        match element.GetProperty("op").GetString() with
        | "create" ->
            Create(numbers element [| "handle"; "target"; "format"; "bind"; "width"; "height"; "depth"
                                      "array_size"; "last_level"; "nr_samples"; "flags" |])
        | "put" ->
            Put(numbers element [| "handle"; "level"; "x"; "y"; "z"; "width"; "height"; "depth"
                                   "stride"; "layer_stride" |], hex element "data")
        | "submit" ->
            let bytes = hex element "data"
            ensure (name + " has unaligned command bytes") (bytes.Length % 4 = 0)
            Submit(Array.init (bytes.Length / 4) (fun i -> BitConverter.ToUInt32(bytes, 4 * i)))
        | "unref" -> Unref(element.GetProperty("handle").GetUInt32())
        | op -> failwithf "Unknown fixture event %s" op
    let root = document.RootElement
    let width, height = root.GetProperty("width").GetInt32(), root.GetProperty("height").GetInt32()
    let rgba = hex root "rgba"
    ensure (name + " has the wrong output dimensions")
        (width = targetWidth && height = targetHeight && rgba.Length = 4 * width * height)
    { Name = name
      Width = width
      Target = root.GetProperty("target").GetUInt32()
      Events = [| for element in root.GetProperty("events").EnumerateArray() do yield event element |]
      Rgba = rgba }

let loadFixture name = parseFixture name (readFixture name)

let streams (fixture: Fixture) = [ for event in fixture.Events do match event with Submit words -> yield words | _ -> () ]

let attempt (ctx: Context) event : Result<unit, string> =
    match event with
    | Create f -> ctx.CreateResource(f.[0], f.[1], f.[2], f.[3], f.[4], f.[5], f.[6], f.[7], f.[8], f.[9], f.[10])
    | Put(f, data) -> ctx.TransferWrite(f.[0], f.[1], f.[2], f.[3], f.[4], f.[5], f.[6], f.[7], f.[8], f.[9], data)
    | Submit words -> ctx.Submit words
    | Unref handle -> ctx.DestroyResource handle

let apply (ctx: Context) event = attempt ctx event |> ok "Guest event"

/// Exact bytes in exact order: no channel, row or alpha normalization.
let assertPixels label (fixture: Fixture) (expected: byte[]) (actual: byte[]) =
    ensure (sprintf "%s: got %d bytes, expected %d" label actual.Length expected.Length) (actual.Length = expected.Length)
    let mutable wrong = 0
    let mutable first = 0
    for i in 0 .. expected.Length - 1 do
        if expected.[i] <> actual.[i] then
            if wrong = 0 then first <- i
            wrong <- wrong + 1
    if wrong > 0 then
        failwithf "%s: %d bytes differ, first at x=%d row=%d channel=%d: expected %d, got %d"
            label wrong (first / 4 % fixture.Width) (first / 4 / fixture.Width) (first % 4) expected.[first] actual.[first]

/// Read the fixture's target back and compare all of it.
let shows (ctx: Context) (fixture: Fixture) label expected =
    ctx.Readback fixture.Target |> ok label |> assertPixels label fixture expected

let red, green, blue = [| 255uy; 0uy; 0uy; 255uy |], [| 0uy; 255uy; 0uy; 255uy |], [| 0uy; 0uy; 255uy; 255uy |]

/// Pixels that are not background.
let covered (rgba: byte[]) = rgba |> Array.chunkBySize 4 |> Array.filter (fun pixel -> pixel <> blue) |> Array.length

// --- native evidence ----------------------------------------------------------------

let packets words = decodeAndValidateStream words |> ok "VirGL stream"

let hasDraw (words: uint32[]) =
    packets words |> List.exists (fun p ->
        p.Cmd = ContextCmd.DrawVbo && words.[p.Offset + 2] > 0u && words.[p.Offset + 5] > 0u)

/// Stage and TGSI text, without padding, of each shader a stream creates.
let shadersIn (words: uint32[]) =
    packets words
    |> List.filter (fun p -> p.Cmd = ContextCmd.CreateObject && p.ObjType = ObjectType.Shader)
    |> List.map (fun p ->
        let text = Array.zeroCreate<byte> (4 * (p.PayloadLen - 5))
        Buffer.BlockCopy(words, 4 * (p.Offset + 6), text, 0, text.Length)
        words.[p.Offset + 2], Encoding.ASCII.GetString(text).Split('\000').[0])

let bothStages = set [ Pipe.ShaderVertex; Pipe.ShaderFragment ]
let stagesOf shaders = shaders |> List.map fst |> Set.ofList

/// Only shader bodies tell a passthrough apart: a recompiled stream can legitimately
/// contain the same DRAW_VBO, and other packets, as the guest's.
let passedThrough (guest: uint32[] list) (backend: uint32[] list) =
    let guestShaders = List.collect shadersIn guest
    backend |> List.collect shadersIn |> List.filter (fun shader -> List.contains shader guestShaders) |> stagesOf

let assertTranslated (fixture: Fixture) (observed: ResizeArray<uint32[] * byte[]>) =
    let guest = streams fixture
    ensure "Guest never draws" (List.exists hasDraw guest)
    // The check must catch both raw guest shaders, or passing it means nothing.
    ensure "Passthrough check misses a raw guest shader" (passedThrough guest guest = bothStages)
    ensure "Backend received a raw guest shader" (passedThrough guest (observed |> Seq.map fst |> List.ofSeq)).IsEmpty
