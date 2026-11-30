# DLSS Enhance (`DLSS 5 Studio`)

A Windows x64 desktop studio and CLI application written in Rust for running **NVIDIA DLSS 5 Neural Rendering (NGX Feature 18)** on still images, image batches, and video sequences, paired with **Depth Anything V2** 3D depth estimation and tiled **4× UltraSharp** ONNX super-resolution.

![DLSS 5 Studio](DLSSEnhance.jpg)

---

## Problem It Solves

NVIDIA's DLSS 5 Neural Rendering runtime (`nvngx_dlssnr.dll`) is designed for real-time 3D game engines that supply Direct3D 12 textures, hardware depth buffers, and motion vectors across consecutive frames. Still photos and video files lack a 3D engine context, hardware Z-buffers, and an interactive workflow for tuning neural parameters, preventing shadow lift, or combining neural enhancement with AI upscaling.

## Solution

**DLSS Enhance** bridges 2D media to the D3D12/NGX neural rendering pipeline:
1. **3D Depth Guidance**: Estimates a normalized inverse relative depth map (`R32_FLOAT`, near = `1.0`, far = `0.0`) from any 2D image using **Depth Anything V2** (`models/depth_anything_v2.onnx`) via ONNX Runtime (`ort`).
2. **Native D3D12/NGX Bridge**: Dynamically loads `engine/te_dlss5_native.dll` (the native D3D12/NGX bridge from `ComfyUI-DLSS5-VideoSuite`), which initializes D3D12 and evaluates NGX Feature 18 (`nvngx_dlssnr.dll` + `nvngx_dlss.dll` + `renodx-dlss5.addon64`) across multiple passes on a persistent handle so temporal history settles.
3. **Shadow-Safe Post-Processing & Upscaling**: Preserves near-black shadow levels (`< 28` sRGB), optionally upscales `2×` or `4×` via tiled **4× UltraSharp** ONNX inference, and provides on-demand linear-light colour grading (`Exposure`, `Contrast`, `Saturation`).

---

## Main Features

- **Desktop GUI (`DLSS 5 Studio`) & CLI**: Launch with no arguments for the `eframe` dark-mode studio UI, or pass `<input> <output>` arguments for headless CLI execution.
- **RenoDX-Style DLSS-NR Controls**: Presets (`Off`, `Preset #1–#3`, plus custom saved JSON presets), `Model A / B / C` (`style` `0 / 1 / 2`), `Overall Intensity`, `Structure Intensity`, `Global Tone`, `Local Tone`, `Character Mask`, `Skin Structure`, and `Pass Count` (`1–16`).
- **Depth Mask Preview & Shaping**: Generate and inspect the Depth Anything V2 mask before running DLSS 5, with live `Contrast`, `Near Clamp`, `Far Clamp`, and `Invert` controls.
- **Tiled AI Upscaling**: Optional `2×` or `4×` super-resolution using `4x-UltraSharp-fp16-opset17.onnx` (or `4x-UltraSharpV2_fp32_op17.onnx`) with fixed `384×384` clamp-padded tiles and overlap blending.
- **Interactive Viewport**: `Split` (draggable before/after wipe), `Original`, `Enhanced`, `Depth`, and `3D` (depth-displaced parallax mesh), with mouse-wheel zoom (`1×–8×`) and drag-to-pan.
- **Batch & Video Processing**: Multi-file batch export (`<name>_dlss5.png`) and FFmpeg-backed `.mp4` video enhancement using a persistent `NrSession` across frames with original audio preserved.

---

## Technology Stack

- **Language & Toolchain**: Rust (Edition 2021), `stable-x86_64-pc-windows-gnullvm` + `LLVM-MinGW`
- **GUI & File Dialogs**: `eframe` / `egui` `0.31`, `rfd` `0.15`
- **AI Inference**: `ort` `2.0.0-rc.15` (`load-dynamic`, `directml`, `half`) with `onnxruntime.dll` (`1.24.4` DirectML)
- **DLSS 5 Runtime**: `te_dlss5_native.dll`, `nvngx_dlssnr.dll`, `nvngx_dlss.dll`, `renodx-dlss5.addon64` (loaded via `libloading` `0.8`)
- **Image & Video**: `image` `0.25`, `half` `2.4`, `ffmpeg` / `ffprobe` CLI

---

## How It Works (Architecture Overview)

```text
Input Image / Video Frame (RGBA8)
   ├──► Depth Anything V2 (ort + DirectML) ──► Reshape (Contrast/Clamp/Invert) ──► R32_FLOAT Depth
   │
   └──► Scaling (optional 25%–200%, Linear/sRGB)
           │
           ▼
   NrSession (engine/te_dlss5_native.dll ──► D3D12 + nvngx_dlssnr.dll)
   Evaluates N passes on persistent handle (with near-black shadow floor lock)
           │
           ├──► Optional RGB Residual / Resize reconstruction
           ├──► Optional Tiled 4× UltraSharp ONNX Upscaler (Off / 2× / 4×)
           └──► On-demand Linear Colour Grade (Exposure / Contrast / Saturation)
                   │
                   ▼
           Viewport (Split / 3D / Depth) or PNG / JPEG / Split / MP4 Export
```

---

## Installation & Setup

### Prerequisites
- **OS**: Windows 10/11 x64
- **GPU**: NVIDIA RTX GPU (tested on RTX 4050 Laptop GPU with Ada-patched `nvngx_dlssnr.dll`)
- **FFmpeg** (for Video mode): `ffmpeg` and `ffprobe` available on `PATH`
- **Build Toolchain** (if building from source): Rust `stable-x86_64-pc-windows-gnullvm` + `LLVM-MinGW` (no MSVC C++ Build Tools required)

### Runtime Layout
Place the compiled `dlss_enhance.exe` alongside `engine\` and `models\`:
- `engine\`: `te_dlss5_native.dll`, `nvngx_dlssnr.dll`, `nvngx_dlss.dll`, `renodx-dlss5.addon64`, `onnxruntime.dll`, `onnxruntime_providers_shared.dll`
- `models\`: `depth_anything_v2.onnx`, `4x-UltraSharp-fp16-opset17.onnx` (and/or `4x-UltraSharpV2_fp32_op17.onnx`)

### Running
- **GUI**: Double-click `dlss_enhance.exe` or run `cargo run --release`
- **CLI**:
  ```powershell
  dlss_enhance.exe --probe
  dlss_enhance.exe photo.jpg out.png --frames 8 --upscale 2
  ```

---

## Current Development Status

**Active / Functional Prototype**:
- Still-image CLI, `DLSS 5 Studio` desktop GUI, Depth Anything V2 guidance, tiled `2×`/`4×` UltraSharp upscaling, linear colour grading, batch processing, FFmpeg video processing, custom JSON presets, split export, and 3D parallax view are all implemented and compiled cleanly (`cargo test` passes, release binary built at `dlss_enhance.exe`).
- See [FEATURES.md](FEATURES.md) for exact details on implemented vs. partially implemented behaviors.
