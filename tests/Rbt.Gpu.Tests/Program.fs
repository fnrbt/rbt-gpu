module Gpu.TestProgram

[<EntryPoint>]
let main argv =
    match Array.toList argv with
    | [ "pack-gen9"; directory ] ->
        System.IO.Directory.CreateDirectory(directory) |> ignore
        for name, bytes in Gpu.IntelBackendTests.gen9SamplePackages () do
            System.IO.File.WriteAllBytes(System.IO.Path.Combine(directory, name + ".gkp"), bytes)
        0
    | "test" :: f :: _ -> Gpu.Tests.runAll f
    | "test" :: _      -> Gpu.Tests.runAll ""
    | f :: _           -> Gpu.Tests.runAll f
    | []               -> Gpu.Tests.runAll ""
