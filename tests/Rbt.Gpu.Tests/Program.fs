module Gpu.TestProgram

[<EntryPoint>]
let main argv =
    match Array.toList argv with
    | "test" :: f :: _ -> Gpu.Tests.runAll f
    | "test" :: _      -> Gpu.Tests.runAll ""
    | f :: _           -> Gpu.Tests.runAll f
    | []               -> Gpu.Tests.runAll ""
