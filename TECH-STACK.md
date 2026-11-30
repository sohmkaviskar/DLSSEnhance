# Technology Stack

All technologies below are verified directly against [Cargo.toml](Cargo.toml), [rust-toolchain.toml](rust-toolchain.toml), `src/*.rs`, `engine/`, and `models/`.

---

## Languages & Toolchain

| Technology | Version / Spec | Purpose |
| --- | --- | --- |
| **Rust** | Edition 2021 (`stable-x86_64-pc-windows-gnullvm`) | Core application, CLI, GUI, image/depth/upscale pipelines, and FFI orchestration |
| **LLVM-MinGW (UCRT)** | `x86_64-pc-windows-gnullvm` target | Linking Windows x64 binaries (`lld`, `dlltool`) without requiring MSVC Build Tools |

---

## Frameworks & Rust Crates

| Crate | Version | Purpose |
| --- | --- | --- |
| **`eframe` / `egui`** | `0.31` | Native Windows OpenGL/WGL desktop window, dark-mode studio UI, split wipe, and 3D parallax `Mesh` rendering |
| **`ort`** | `2.0.0-rc.10` (resolved `2.0.0-rc.15`) | ONNX Runtime bindings (`load-dynamic`, `directml`, `half` features) for GPU-accelerated depth and upscaling |
| **`image`** | `0.25` | Decoding/encoding `PNG`, `JPEG`, `TIFF`, `WebP`, `BMP`, and CPU resize filters (`Lanczos3`, `CatmullRom`, `Triangle`, `Nearest`) |
| **`half`** | `2.4` | `f16` conversion for FP16 ONNX tensors and `RGBA16F`/`RG16F` plane serialization |
| **`libloading`** | `0.8` | Runtime dynamic loading of `engine/te_dlss5_native.dll` and symbol binding |
| **`windows-sys`** | `0.59` | `Win32_System_LibraryLoader::SetDllDirectoryW` so Windows resolves DLL dependencies from `engine\` |
| **`rfd`** | `0.15` | Native Windows file open, save, multi-file batch, and folder selection dialogs |
| **`clap`** | `4.5` (`derive`) | CLI argument parsing (`<input> <output>`, `--probe`, `--frames`, `--upscale`, etc.) |
| **`serde` / `serde_json`** | `1.0` | JSON configuration serialization for `te_nr_create` and custom preset files (`presets/*.json`) |

---

## Native Libraries & Runtime Integrations

| Component | Location | Purpose |
| --- | --- | --- |
| **`te_dlss5_native.dll`** | `engine/` | Native D3D12/NGX bridge (from `ComfyUI-DLSS5-VideoSuite`) exposing `te_nr_create`, `te_nr_process_rgba`, `te_nr_process_rgba_guided`, `te_nr_reset`, `te_nr_destroy`, `te_nr_last_error` |
| **`nvngx_dlssnr.dll`** | `engine/` | NVIDIA DLSS 5 Neural Rendering (NGX Feature 18, RenoDX Ada-patched) runtime |
| **`nvngx_dlss.dll`** | `engine/` | NVIDIA DLSS Super Resolution runtime required alongside `nvngx_dlssnr.dll` |
| **`renodx-dlss5.addon64`** | `engine/` | RenoDX DirectX 12 hook / bypass addon |
| **`onnxruntime.dll` & `onnxruntime_providers_shared.dll`** | `engine/` | Microsoft ONNX Runtime (`1.24.4` DirectML) loaded dynamically by `ort` |
| **`ffmpeg` & `ffprobe`** | System `PATH` | External CLI subprocesses for video metadata probing, raw `rgba` frame decoding, and `libx264` + audio mux encoding |

---

## AI Models

| Model File | Location | Purpose |
| --- | --- | --- |
| **`depth_anything_v2.onnx`** | `models/` | `onnx-community/depth-anything-v2-base` (`model_fp16.onnx`, ~194.6 MB); estimates inverse relative depth (`518×518` input) |
| **`4x-UltraSharp-fp16-opset17.onnx`** | `models/` | Default FP16 4× super-resolution ONNX model (~33.6 MB) executed via tiled DirectML |
| **`4x-UltraSharpV2_fp32_op17.onnx`** | `models/` | Alternative FP32 4× super-resolution ONNX model (~51.8 MB), selectable via `--upscaler-model` |

---

## Backend & Database

- **None**: DLSS Enhance is a local, single-user desktop/CLI application with no backend server or database. Custom presets are stored locally as JSON files in `presets/`.
