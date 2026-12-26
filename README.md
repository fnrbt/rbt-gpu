# rbt-gpu

Portable GPU shader IR, compiler backends, WebGPU-shaped device abstraction, Linux Vulkan driver, and (upcoming) GLES3 state machine shared by both Linux (`browser`, `rbt-renderer`) and `rbt-os`.

## Architecture (strict one-way DAG)

- **`src/Core` (`Rbt.Gpu.Core`)**:
  - `Gpu.Ir`: Unified `Vertex | Fragment | Compute` typed SSA shader IR, validator, optimizer (CSE), and reference interpreter.
  - `Gpu.IrBinary`: Deterministic, bounds-checked `"RGIR"` binary codec for crossing `Shm/1` / `CapRPC` boundaries and caching.
  - `Rbt.Gpu.Device`: WebGPU-shaped `IGpuDevice` (`Gpu3D/1`) resource, pipeline, and command-encoder API.
- **`src/Intel` (`Rbt.Gpu.Intel`)**: Standalone Intel Gen12 (Xe-LP) EU ISA decoder, disassembler, encoder, SWSB scheduler, GKP packager, and emulator.
- **`src/Backends` (`Rbt.Gpu.Backends`)**:
  - `Gpu.AmdGcn3` / `Gpu.AmdEmu` / `Gpu.AmdBackend`: AMD GCN3 (Polaris) ISA & backend.
  - `Gpu.IntelGen12` / `Gpu.IntelEmu` / `Gpu.IntelBackend`: Intel Gen12 compute lowering.
  - `Gpu.SpirV`: Vulkan 1.0 SPIR-V emitter for `Compute`, `Vertex`, and `Fragment` shaders (with `GLSL.std.450`).
- **`src/Frontends` (`Rbt.Gpu.Frontends`)**:
  - `Gpu.Quotation`: F# quotation frontend (compute).
  - Planned: GLSL ES 3.00 (M2) and WGSL (M3).
- **`src/Vulkan` (`Rbt.Gpu.Vulkan`)**: Pure-F# P/Invoke `IGpuDevice` implementation over `libvulkan.so.1` (hardware GPU or Lavapipe software fallback).
- **`tests/Rbt.Gpu.Tests`**: Ported AMD GCN3, Intel Gen12, and Quotation tests, `IrBinary` round-trip/validator tests, and live Vulkan compute + graphics integration tests.

## Milestones

- **M1**: Repo setup, extended `Gpu.Ir`, `IrBinary`, `IGpuDevice`, full `SpirV` (`Compute | Vertex | Fragment`), and Linux Vulkan `IGpuDevice` verified end-to-end.
- **M2**: Pure-F# GLSL ES 3.00 -> `Gpu.Ir` compiler + `Rbt.Gpu.Gles3` state machine + `browser` `WebGL2RenderingContext`.
- **M3**: Pure-F# WGSL -> `Gpu.Ir` compiler + `browser` WebGPU bindings.
- **M4**: `rbt-os` native `Gpu3D/1` drivers (AMD / Intel / VirGL) + `webzdoom` E2E stress test.
