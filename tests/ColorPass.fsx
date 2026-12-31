// dotnet fsi tests/ColorPass.fsx
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs" "../src/Core/IrBinary.fs" "../src/Core/Device.fs" "../src/Core/ColorPass.fs"
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "ColorPassFixture.fs"

do
    use device = match Rbt.Gpu.Software.SoftwareDevice.create () with Ok d -> d | Error e -> failwith e
    ColorPassFixture.malformed device
    ColorPassFixture.run device
