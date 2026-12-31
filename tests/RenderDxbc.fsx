// dotnet fsi tests/RenderDxbc.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs"
#load "../src/Frontends/DxbcFormat.fs" "../src/Frontends/DxbcAlu.fs" "../src/Frontends/DxbcReader.fs" "DxbcFixtures.fsx"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "../src/Render/Protocol.fs" "../src/Render/Codec.fs" "../src/Render/Client.fs" "../src/Render/Provider.fs" "../src/Render/Service.fs"

open System.IO
open System.Text
open Rbt.Gpu
open Rbt.Gpu.Render

let unwrap label = function Ok value -> value | Error message -> failwithf "%s: %s" label message

let software () = Software.SoftwareDevice.create () |> unwrap "software device"
let session () = new Service.Session(software (), None, decodeDxbc = Gpu.DxbcReader.decodeBytes)
let strictSession () = new Service.Session(software (), None)

/// Written by hand because Codec.encode refuses to emit anything but RGIR.
/// Handles are 1, 2, ... in blob order.
let createShaders (blobs: byte[] list) =
    use stream = new MemoryStream()
    use w = new BinaryWriter(stream)
    w.Write "RGCS"B
    w.Write 1us // version
    w.Write 0us // flags
    w.Write blobs.Length
    blobs |> List.iteri (fun i blob ->
        let label = Encoding.UTF8.GetBytes "fxc"
        w.Write 0x000Cus
        w.Write(uint64 (i + 1))
        w.Write blob.Length
        w.Write blob
        w.Write label.Length
        w.Write label)
    w.Flush()
    stream.ToArray()

let destroyShaders ids =
    [| for id in ids -> Protocol.Command.DestroyShaderModule { Id = id } |]
    |> Codec.encode
    |> unwrap "encode destroy"

let submit (target: Service.Session) serial commands =
    let batch: Protocol.Batch = { Serial = serial; Commands = commands; Grants = [||] }
    let frame = Service.encode batch 0u |> unwrap "encode frame"
    target.Submit(serial, frame, frame.Length)

let accept label outcome =
    match outcome with
    | Ok Service.Output.Done -> ()
    | other -> failwithf "%s: expected Done, got %A" label other

let reject label outcome =
    match outcome with
    | Error _ -> ()
    | Ok output -> failwithf "%s: accepted with %A" label output

let shaders = ["colorVertex", DxbcFixtures.colorVertex; "colorPixel", DxbcFixtures.colorPixel]

let registration () =
    use target = session ()
    submit target 1UL (createShaders (List.map snd shaders)) |> accept "create FXC shaders"
    // Destroying an unknown handle fails, so this proves both were registered.
    submit target 2UL (destroyShaders [1UL; 2UL]) |> accept "destroy FXC shaders"
    submit target 3UL (destroyShaders [1UL]) |> reject "second destroy"
    printfn "PASS: raw FXC shaders register and are destroyed by a later submission"

let malformed () =
    for name, blob in shaders do
        // The outer stream stays well formed; only the DXBC container is damaged.
        let missingReturn = Array.copy blob
        let last = blob.Length - 4
        if blob.[last..] <> [|0x3euy; 0uy; 0uy; 1uy|] then failwithf "%s does not end in ret" name
        missingReturn.[last] <- 0x3auy // nop
        for label, bytes in ["magic only", blob.[0..3]
                             "truncated", blob.[0..blob.Length-2]
                             "missing return", missingReturn] do
            // A failed batch closes its session, so each case gets its own.
            use target = session ()
            submit target 1UL (createShaders [bytes]) |> reject (sprintf "%s: %s" name label)
    printfn "PASS: malformed DXBC is rejected"

let strict () =
    for name, blob in shaders do
        // The same shader as RGIR is accepted, so only the container is at fault.
        let rgir = Gpu.DxbcReader.decodeBytes blob |> unwrap name |> Gpu.IrBinary.encode
        do
            use target = strictSession ()
            submit target 1UL (createShaders [rgir]) |> accept (name + " as RGIR")
        use target = strictSession ()
        submit target 1UL (createShaders [blob]) |> reject (name + " without a DXBC decoder")
    printfn "PASS: RGIR-only session rejects raw FXC"

registration ()
malformed ()
strict ()
