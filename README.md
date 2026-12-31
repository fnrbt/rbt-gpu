# rbt-gpu

Freestanding pure-F# universal GPU translator and optimizer shared across `rbt-os`, `browser`, and `rbt-renderer`.

Compiles with zero C and zero LLVM dependencies into a single shared-`.text` freestanding `.rbo` module (`Rbt.Gpu.rbo`) as well as standard `.NET 10` libraries.

---

## Architecture

```text
  FRONTENDS (any API / guest)              MIDDLE-END (Rbt.Compiler.Core)           BACKENDS (any silicon / host)
  ───────────────────────────              ──────────────────────────────           ─────────────────────────────
  F# Quotations · GLSL ES 3 · WGSL ──┐                                         ┌──► Intel Gen8/9/11/12/Xe ISA
  D3D9 SM 3.0 · DXBC SM 4/5        ──┤     Gpu.Ir (typed SSA)                  ├──► AMD GCN 3/4 · Vega · RDNA 1–3
  DXIL SM 6+ (LLVM bitcode)        ──┼──►  Core SSA Opts + SimtOpt             ├──► Apple Silicon AGX (M1–M3) + MSL
  SPIR-V · VirtIO-GPU Venus        ──┤     (Divergence, Scalarize,             ├──► NVIDIA PTX / SASS (Maxwell–Ampere)
  Apple AIR (.metallib) · PVG      ──┤      Post-Dom Structured EXEC)          ├──► Vulkan / SPIR-V (Linux host)
  TGSI · VirGL (legacy compat)     ──┘                                         ├──► VirtIO-GPU Venus (KVM / HVF)
                                                                               ├──► Apple PVG + AirWriter (macOS HVF)
                                                                               └──► VirGL (compat) · Software CPU
```

- **Strict one-way DAG**: `Core` → `Ir` (`Gpu.Ir` + `IrBinary` `"RGIR"` + `SimtOpt` over `Rbt.Compiler.Core`) → `Frontends` / `Backends` → `Render` (fused single-pass `IGpuDevice` / `Gpu3D/1` draw pipeline) → `DirectGpuContext` (shared-`.text` `Rbt.Gpu.rbo`).
- **Shared LLVM bitcode engine**: `LlvmBitcode.fs` powers both D3D12 (`DxilReader.fs`) and Apple Metal (`AirReader.fs` + `AirWriter.fs`) without embedding LLVM.
- **Bidirectional paravirtualization**: both **VirtIO-GPU Venus (`capset=4`)** and **Apple ParavirtualizedGraphics (`PVG`)** are implemented on **both sides** (guest backend and host frontend).

---

## Support Matrix

### Shader & Command Frontends (In → `Gpu.Ir`)

| Frontend | Module(s) | Scope | Status |
|---|---|---|---|
| **D3D9 SM 3.0** | `D3D9Reader.fs`, `D3D9Alu.fs` | VS/PS 2.0–3.0, relative constants | Verified (Win32/Crysis + unit suite) |
| **D3D10/11 DXBC** | `DxbcReader.fs`, `DxbcAlu.fs` | SM 4.0–5.0 VS/PS/CS | Verified (DX11 + unit suite) |
| **D3D12 DXIL** | `LlvmBitcode.fs`, `DxilReader.fs` | SM 6.0+ VS/PS/CS via pure-F# LLVM bitcode | Verified bit-exact live on Vulkan |
| **SPIR-V / Vulkan** | `SpirVReader.fs` | Compute, Vertex, Fragment | Verified bit-exact live on Vulkan |
| **VirtIO-GPU Venus** | `VenusProtocol.fs`, `VenusHost.fs` | `capset=4` Vulkan/SPIR-V ring host | Verified (KVM / Linux / Waydroid target) |
| **Apple AIR / Metal** | `LlvmBitcode.fs`, `AirReader.fs` | `.metallib` (`MTLB`) & raw bitcode VS/FS/CS | Verified bit-exact on real M1 `.metallib`s |
| **Apple PVG Host** | `PvgHost.fs` | `PGDevice` / `PVGT` v1 macOS guest frontend | Verified bit-exact live on Vulkan + AGX |
| **GLSL ES 3.00** | `Glsl.fs`, `src/Gles3/` | WebGL 2 / GLES 3.0 state machine & shaders | Verified |
| **WGSL** | `Wgsl.fs` | WebGPU shaders | Verified |
| **F# Quotations** | `Quotation.fs` | Native F# compute kernels | Verified |
| **TGSI / VirGL** | `TgsiReader.fs`, `Frontends/Virgl.fs` | Legacy OpenGL / GLES 3.0 guest compat | Verified (Waydroid GLES 3.0 live) |

### Hardware, Paravirt & Software Backends (`Gpu.Ir` → Out)

| Backend | Module(s) | Targets | Status |
|---|---|---|---|
| **Intel Gen / Xe** | `src/Intel/`, `IntelBackend.fs`, `IntelGen12.fs` | Gen8 Broadwell, Gen9/9.5 (UHD 630), Gen11, Gen12/Xe-LP, Xe-HPG/LPG | ISA + GKP + emulators + bare-metal transport |
| **AMD GCN 3/4 & Vega** | `AmdGcn3.fs`, `AmdBackend.fs`, `AmdEmu.fs` | Tonga (`gfx802`), Polaris, Vega (wave64) | ISA + `AmdEmu` + bare-metal Tonga oracle |
| **AMD RDNA 1–3** | `Rdna.fs` | Navi 1x–3x (wave32) | Wave32 compute compiler |
| **Apple Silicon AGX** | `src/Agx/`, `src/Metal/` | M1 (`G13G`), M2/M3 (`G14G`) native ISA + MSL | ISA + MSL verified on real `.metallib`s |
| **NVIDIA** | `Nvidia.fs`, `NvidiaPush.fs`, `NvidiaSassBackend.fs` | Maxwell–Ampere PTX / SASS | Compiler + pushbuffer backend |
| **Vulkan (Host)** | `SpirV.fs`, `src/Vulkan/` | `libvulkan.so.1` (Intel/AMD/Lavapipe) | Primary live hardware oracle (437/437 tests) |
| **VirtIO-GPU Venus** | `VenusProtocol.fs`, `VenusDevice.fs` | `capset=4` lock-free SPSC ring (1 submit/frame) | Verified bit-exact live on Intel Vulkan |
| **Apple PVG Guest** | `AirWriter.fs`, `PvgDevice.fs` | Pure-F# `MTLB` emitter + `apple-gfx` transport | Verified bit-exact loopback + live M1 probe |
| **VirGL (Compat)** | `Backends/Virgl.fs`, `VirglDevice.fs`, `VirglGpu1.fs` | `virtio-gpu` 3D legacy compat | Live KVM desktop + fused UBO ring |
| **Mobile (Offline)** | `Mobile.fs`, `src/Mobile/` | Mali Bifrost/Valhall, Adreno 6xx/7xx | Optional offline Mesa compiler bridge |
| **Software CPU** | `src/Software/`, `ShaderRaster.fs`, `ComputeRaster.fs` | Reference interpreter, CPU compute & raster | Verified (zero-GPU fallback) |

---

## Middle-End Optimization (`SimtOpt.fs`)

Interleaves general-purpose `Rbt.Compiler.Core` SSA passes with GPU SIMT passes before backend lowering:

1. `Core.Opt` constant folding & dead-instruction elimination
2. `Divergence` — fixed-point SIMT uniformity/divergence analysis with post-dominator control dependence
3. `Scalarize` — hoists wave-uniform expressions out of divergent branches into SGPRs (`-35.5%` aggregate VGPRs across 17 multi-frontend shaders)
4. `ExecMask` — post-dominator structured `ExecPush`/`ExecElse`/`ExecPop` reconvergence (zero `EXEC` overhead on uniform branches)

---

## Building & Testing

```bash
# Full test suite (pin Intel Vulkan ICD on multi-GPU hosts)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  dotnet run --project tests/Rbt.Gpu.Tests -c Release

# Specific subsystem tests
dotnet run --project tests/Rbt.Gpu.Tests -- test hw_intel
dotnet run --project tests/Rbt.Gpu.Tests -- test pvg
```
