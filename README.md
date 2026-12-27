# rbt-gpu

Portable GPU shader IR, compiler backends, WebGPU-shaped device abstraction, Linux Vulkan driver, and (upcoming) GLES3 state machine shared by both Linux (`browser`, `rbt-renderer`) and `rbt-os`.

## Architecture (strict one-way DAG)

- **`src/Core` (`Rbt.Gpu.Core`)**:
  - `Gpu.Ir`: Unified `Vertex | Fragment | Compute` typed SSA shader IR, validator, optimizer (CSE), and reference interpreter.
  - `Gpu.IrBinary`: Deterministic, bounds-checked `"RGIR"` binary codec for crossing `Shm/1` / `CapRPC` boundaries and caching.
  - `Rbt.Gpu.Device`: WebGPU-shaped `IGpuDevice` (`Gpu3D/1`) resource, pipeline, and command-encoder API.
- **`src/Intel` (`Rbt.Gpu.Intel`)**: Intel Gen9/9.5 and Gen12 EU encoding, decoding, emulation and GKP packaging; Gen12 disassembler and SWSB scheduler.
- **`src/Software` (`Rbt.Gpu.Software`)**: CPU compute and rasterization via `SoftwareDevice.create ()`, without a Vulkan runtime.
- **`src/Backends` (`Rbt.Gpu.Backends`)**:
  - `AmdGcnDevice` targets GCN3, Polaris and Vega wave64 pointwise addition and multiplication. `AmdEmuTransport()` executes the ISA on CPU.
  - `AmdRdnaDevice` uses `Gpu.Rdna` and `libLLVM.so.21.1` to compile wave32 compute for RDNA 1–3. `NvidiaDevice` emits PTX for Maxwell–Ampere; a CUDA user-space loader must assemble or JIT the module before hardware submission.
  - `Gpu.IntelBackend.compileGen8Kernel`, `compileGen9Kernel`, `compileGen11Kernel` and `compileKernel` target Broadwell, Gen9/9.5, Ice Lake and Xe-LP. Pre-Xe uses SIMD16 buffer compute; images, shared memory, barriers and register spills are unsupported.
  - `IntelGen8Device`, `IntelGen9Device`, `IntelGen11Device`, `IntelGen12Device` and `IntelXeHpgDevice` each have a matching CPU transport, e.g. `Gen11EmuTransport()` or `XeHpgEmuTransport()`. DG2 uses SIMD16 buffer compute with hardware-generated local X, not a GKP v1 media walker.
  - `Rbt.Gpu.Hardware.IComputeTransport<'Dispatch>` separates device-specific launch packets from buffer and fence operations. Reject mismatched targets before submission. PCI, DMA, interrupts and recovery belong to the driver. The compiler and emulators do not imply physical driver support.
  - `Rbt.Gpu.ComputeRaster.render` draws colored triangles with depth through buffer compute, not a fixed-function render pass.
  - `Gpu.SpirV`: Vulkan 1.0 SPIR-V emitter for `Compute`, `Vertex`, and `Fragment` shaders (with `GLSL.std.450`).
  - `Gpu.Mobile.compile` generates Mali Bifrost/Valhall or Adreno 6xx/7xx native buffer compute code offline. Build the optional Linux compiler with `src/Mobile/build.sh` (Meson, Ninja, C/C++, Python Mako and PyYAML, Bison, Flex, libdrm, zlib, zstd and expat development files). Set `LD_LIBRARY_PATH` to the printed directory; run `dotnet fsi tests/MobileCompiler.fsx`. This uses pinned Mesa compilers, not a Vulkan driver or a device emulator.
- **`src/Frontends` (`Rbt.Gpu.Frontends`)**:
  - `Gpu.Quotation`: F# quotation frontend (compute).
  - Planned: GLSL ES 3.00 (M2) and WGSL (M3).
- **`src/Vulkan` (`Rbt.Gpu.Vulkan`)**: Pure-F# P/Invoke `IGpuDevice` implementation over `libvulkan.so.1` (hardware GPU or Lavapipe software fallback).
  - `VulkanDevice.createVenus()` requires the Mesa Venus ICD and never substitutes a different driver. Run `dotnet fsi --define:VULKAN --define:VENUS tests/ComputeRaster.fsx` inside a Venus guest or with a configured Venus vtest server.
- **`tests/Rbt.Gpu.Tests`**: Ported AMD GCN3, Intel Gen12, and Quotation tests, `IrBinary` round-trip/validator tests, and live Vulkan compute + graphics integration tests.

Run `dotnet run --project tests/Rbt.Gpu.Tests -- test hw_intel` for compute and readback, or `dotnet run --project tests/Rbt.Gpu.Tests -- pack-gen9 out` to generate Gen9 GKP diagnostic packages.

## Milestones

- **M1**: Repo setup, extended `Gpu.Ir`, `IrBinary`, `IGpuDevice`, full `SpirV` (`Compute | Vertex | Fragment`), and Linux Vulkan `IGpuDevice` verified end-to-end.
- **M2**: Pure-F# GLSL ES 3.00 -> `Gpu.Ir` compiler + `Rbt.Gpu.Gles3` state machine + `browser` `WebGL2RenderingContext`.
- **M3**: Pure-F# WGSL -> `Gpu.Ir` compiler + `browser` WebGPU bindings.
- **M4**: `rbt-os` native `Gpu3D/1` drivers (AMD / Intel / VirGL) + `webzdoom` E2E stress test.
