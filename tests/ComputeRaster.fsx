// dotnet fsi tests/ComputeRaster.fsx  (Gen9, Gen12 and software)
// dotnet fsi --define:VULKAN tests/ComputeRaster.fsx  (including Mesa lavapipe)
#load "../src/Core/RbtCompat.fs" "../src/Core/Ir.fs"
#load "../src/Core/IrBinary.fs"
#load "../src/Core/Device.fs"
#load "../src/Backends/ComputeRaster.fs"
#if !VULKAN
#load "../src/Software/Memory.fs" "../src/Software/Shader.fs" "../src/Software/Execution.fs" "../src/Software/Raster.fs" "../src/Software/SoftwareDevice.fs"
#load "../src/Intel/IntelCompat.fs" "../src/Intel/Gen12Types.fs"
#load "../src/Intel/Gen12Tables.fs"
#load "../src/Intel/Gen12Decode.fs"
#load "../src/Intel/Gen9Encode.fs"
#load "../src/Intel/Gen12Print.fs"
#load "../src/Intel/Gen12Encode.fs"
#load "../src/Intel/Gen12Swsb.fs"
#load "../src/Intel/Gen12Math.fs"
#load "../src/Intel/Gen12Emu.fs"
#load "../src/Intel/LegacyEu.fs"
#load "../src/Intel/Gen12Payload.fs"
#load "../src/Intel/Gen12Package.fs"
#load "../src/Backends/IntelBackend.fs"
#load "../src/Backends/AmdGcn3.fs"
#load "../src/Backends/AmdEmu.fs"
#load "../src/Backends/AmdBackend.fs"
#load "../src/Backends/Rdna.fs"
#load "../src/Backends/Nvidia.fs"
#load "../src/Backends/ShaderRaster.fs"
#load "../src/Backends/HardwareRender.fs"
#load "../src/Backends/HardwareDevices.fs"
open Rbt.Gpu.Hardware
#else
#load "../src/Backends/SpirV.fs"
#load "../src/Vulkan/VkNative.fs"
#load "../src/Vulkan/VulkanDevice.fs"
#endif

open System
open Rbt.Gpu.Device
open Rbt.Gpu.ComputeRaster

let vertex x y z w color : Vertex = { X=x; Y=y; Z=z; W=w; Color=color }
let red = { R=1.f; G=0.f; B=0.f; A=1.f }
let green = { R=0.f; G=1.f; B=0.f; A=0.5f }
let blue = { R=0.f; G=0.f; B=1.f; A=0.25f }

// Independent reference: divide vertices first, then solve in 2D screen
// space with double precision. Projected Z is affine; attributes are not.
let reference width height (vertices: Vertex[]) =
    let pixels = Array.init (width * height) (fun _ -> [|0.;0.;0.;0.;1.|])
    let screen (v:Vertex) =
        (1. + double v.X / double v.W) * double width * 0.5,
        (1. - double v.Y / double v.W) * double height * 0.5
    let edge (x,y) (u,v) (p,q) = (u-x)*(q-y) - (v-y)*(p-x)
    let inclusive (x,y) (u,v) = v < y || (v = y && u > x)
    for n in 0 .. 3 .. vertices.Length - 1 do
        let a,b,c = vertices[n],vertices[n+1],vertices[n+2]
        let a,b,c = if edge (screen a) (screen b) (screen c) < 0. then a,c,b else a,b,c
        let p,q,r = screen a,screen b,screen c
        let area = edge p q r
        if area > 0. then
            for row = 0 to height-1 do
                for col = 0 to width-1 do
                    let center = double col + 0.5, double row + 0.5
                    let side x y =
                        let e = edge x y center
                        e > 0. || (e = 0. && inclusive x y), e / area
                    let ca,la = side q r
                    let cb,lb = side r p
                    let cc,lc = side p q
                    if ca && cb && cc then
                        let weighted f = la * double (f a) / double a.W + lb * double (f b) / double b.W + lc * double (f c) / double c.W
                        let z = weighted (fun v -> v.Z)
                        let pixel = pixels[row * width + col]
                        if z >= 0. && z < pixel[4] then
                            let invW = weighted (fun _ -> 1.f)
                            pixel[0] <- weighted (fun v -> v.Color.R) / invW
                            pixel[1] <- weighted (fun v -> v.Color.G) / invW
                            pixel[2] <- weighted (fun v -> v.Color.B) / invW
                            pixel[3] <- weighted (fun v -> v.Color.A) / invW
                            pixel[4] <- z
    pixels

let run (device:IGpuDevice) =
    let check label w h (input:Vertex[]) expectedGeometry =
        match Gpu.Ir.Validate.kernel (kernel w h input.Length) with
        | Error e -> failwith e
        | Ok () -> ()
        let expected = reference w h expectedGeometry
        let actual = render device w h input
        if actual.Length <> w*h*20 then failwithf "%s: wrong readback size" label
        for n = 0 to expected.Length-1 do
            for k = 0 to 4 do
                let value = double (BitConverter.ToSingle(actual, n*20 + 4*k))
                let wanted = expected[n][k]
                if not (abs (value - wanted) < 0.00004) then
                    failwithf "%s (%d,%d), channel %d: expected %g, got %g" label (n%w) (n/w) k wanted value
    let scene label w h triangles = check label w h triangles triangles
    scene "clear" 1 1 [||]
    let gradient = [| vertex -0.87f -0.83f 0.15f 1.f red; vertex 1.55f -1.3f 1.6f 2.f green; vertex -0.15f 3.5f 1.7f 4.f blue |]
    let background = [| vertex -1.f -1.f 0.48f 1.f blue; vertex -1.f 3.f 0.48f 1.f blue; vertex 3.f -1.f 0.48f 1.f blue |]
    scene "perspective" 13 9 gradient
    scene "nearer wins" 13 9 (Array.append gradient background)
    scene "reverse order" 13 9 (Array.append background gradient)
    scene "reverse winding" 13 9 (Array.rev gradient)
    scene "depth clipping" 13 9 [| { gradient[0] with Z = -0.7f }; gradient[1]; { gradient[2] with Z = 7.f } |]
    scene "degenerate" 3 5 [| gradient[0]; gradient[0]; gradient[1] |]
    scene "equal depth" 5 5 (Array.append background (background |> Array.map (fun v -> { v with Color=red })))
    let v x y color = vertex x y 0.5f 1.f color
    scene "shared diagonal" 8 8 [| v -1.f -1.f red; v 1.f -1.f red; v 1.f 1.f red
                                   v -1.f -1.f green; v 1.f 1.f green; v -1.f 1.f green |]
    // The near plane intersects both edges halfway before reaching the eye.
    let a,b = v -0.5f -0.75f red, v 0.5f -0.75f green
    let behind = vertex 0.f 0.875f -0.5f -0.25f blue
    let ca = vertex -0.25f 0.0625f 0.f 0.375f { R=0.5f; G=0.f; B=0.5f; A=0.625f }
    let cb = vertex 0.25f 0.0625f 0.f 0.375f { R=0.f; G=0.5f; B=0.5f; A=0.375f }
    check "eye crossing" 13 9 [|a;b;behind|] [|a;b;cb; a;cb;ca|]
    printfn "Compute raster matched independent reference on %s" device.DeviceName

for w,h,count in [0,1,3; 1,-1,3; 1,1,2; 1,1,-3; Int32.MaxValue,Int32.MaxValue,3; 1,1,Int32.MaxValue-1] do
    try
        kernel w h count |> ignore
        failwithf "Accepted invalid dimensions/count: %d,%d,%d" w h count
    with :? ArgumentException -> ()

let test () =
#if !VULKAN
    use cpu =
        match Rbt.Gpu.Software.SoftwareDevice.create () with
        | Ok device -> device
        | Error message -> failwith message
    run cpu
    use bdw = new IntelGen8Device(Gen8EmuTransport())
    run bdw
    use icl = new IntelGen11Device(Gen11EmuTransport())
    run icl
    use arc = new IntelXeHpgDevice(XeHpgEmuTransport())
    run arc
    use xe = new IntelGen12Device(Gen12EmuTransport())
    run xe
    use device = new IntelGen9Device(Gen9EmuTransport())
#else
    use device =
#if VENUS
        match Rbt.Gpu.Vulkan.VulkanDevice.createVenus() with
#else
        match Rbt.Gpu.Vulkan.VulkanDevice.create() with
#endif
        | Ok device -> device
        | Error e -> failwith e
#endif
    run device

test ()
