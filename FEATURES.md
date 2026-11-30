# Features

This document lists all implemented, partially implemented, and planned features in **DLSS Enhance**, verified against the Rust source in `src/`.

---

## Implemented Features

### 1. Dual-Mode Entry Point (`src/main.rs`)
- **GUI Mode**: Launching `dlss_enhance.exe` with no positional arguments opens the `DLSS 5 Studio` desktop window (`1180×760`, minimum `840×560`).
- **CLI Mode**: Passing `<INPUT> <OUTPUT>` runs the headless still-image pipeline with `--frames`, `--intensity`, `--local-tone`, `--local-structure`, `--style`, `--upscale <1|2|4>`, `--no-depth`, `--dump-planes <DIR>`, `--engine-dir`, `--depth-model`, and `--upscaler-model`.
- **Runtime Probe (`--probe`)**: Verifies presence of `nvngx_dlss.dll`, `nvngx_dlssnr.dll`, `renodx-dlss5.addon64`, and `te_dlss5_native.dll`, and confirms `te_dlss5_native.dll` loads with its expected exports.
- **Asset Path Resolution**: `resolve_asset_path` locates `engine\` and `models\` relative to the current working directory or up to 4 ancestor directories from the executable.

### 2. DLSS 5 Neural Rendering Bridge (`src/harness.rs`)
- Dynamically loads `engine\te_dlss5_native.dll` via `libloading` after setting `SetDllDirectoryW` to `engine\`.
- Exposes `NrSession` (RAII wrapper around `te_nr_create`, `te_nr_process_rgba`, `te_nr_process_rgba_guided`, `te_nr_reset`, `te_nr_destroy`, `te_nr_last_error`).
- Evaluates `--frames` consecutive passes on the same handle (`run_still_passes`) so DLSS 5 temporal history settles on still images.
- Applies a near-black shadow preservation blend for pixels with `max(R, G, B) < 28` to prevent 8-bit DLSS output from lifting pure blacks into a grey floor.

### 3. Depth Anything V2 Guidance & Shaping (`src/depth.rs`)
- Runs `models/depth_anything_v2.onnx` via `ort` (with `DirectML` execution provider and a process-wide `OnceLock` `Environment` singleton).
- Automatically detects `Float16` vs `Float32` ONNX input/output tensors, resizes input to `518×518` with ImageNet normalization, and bilinearly resizes and min-max normalizes the output to `[0.0, 1.0]` `R32_FLOAT`.
- **Depth Mask Controls**: `Generate Depth Preview` runs depth estimation without running DLSS 5; `Contrast` (`0.2–3.0`), `Near Clamp` (`0.2–1.0`), `Far Clamp` (`0.0–0.8`), and `Invert Depth` reshape the cached depth buffer live in the **Depth** view and pass the shaped buffer to DLSS 5.

### 4. Tiled ONNX AI Upscaling (`src/upscale.rs`)
- Supports `Off (1×)`, `2×` (4× model + `Lanczos3` downsample), and `4×` using `models/4x-UltraSharp-fp16-opset17.onnx` (or `4x-UltraSharpV2_fp32_op17.onnx` / `models/upscaler.onnx`).
- Uses fixed `384×384` clamp-to-edge padded tiles with `16px` overlap and linear feather blending so DirectML compiles the GPU graph once and avoids tile seams.
- Caches the loaded ONNX `Session` in a `Mutex<Option<CachedUpscaler>>` across runs.

### 5. Pre-Pass Resolution Scaling & Reconstruction (`src/scaling.rs`)
- **Resolution Scale**: `25%–200%` internal processing scale.
- **Scaling Domain**: `Linear` (piecewise sRGB ↔ linear conversion around resize) or `sRGB`.
- **Filters**: Downsample (`Area` / `Lanczos3`, `Bilinear`, `Nearest`) and Upsample (`Bilinear`, `Bicubic` / `CatmullRom`, `Nearest`).
- **Scale Reconstruction**: `RGB residual` (adds the upsampled neural delta `processed_scaled - input_scaled` back onto the full-res original) or `Processed` (direct resize).

### 6. Post-DLSS Linear Colour Grade (`src/grade.rs`)
- Applies `Exposure` (`-2.0` to `+2.0` EV), `Contrast` (`0.5` to `1.5` around `0.18` linear mid-grey), and Rec.709 `Saturation` (`0.0` to `2.0`) in linear light.
- Applied on-demand via **Enhance**, **Apply Grade**, or **Export** (avoiding UI lag on large 2×/4× upscaled images).

### 7. Interactive Studio Viewport & Exports (`src/ui.rs`)
- **Drag-and-drop** or **Open** (`PNG`, `JPEG`, `TIFF`, `WebP`, `BMP`).
- **View Modes**: `Split` (draggable before/after wipe), `Original`, `Enhanced`, `Depth`, and `3D` (64×64 depth-displaced `egui::Mesh` parallax view with drag-to-orbit and `3D Parallax` strength slider).
- **Zoom & Pan**: `Fit`, `2×`, `4×` toolbar pills, mouse-wheel zoom (`1×–8×`), and `Shift+Drag` / right-drag / middle-drag pan.
- **Exports**: `Export` (full enhanced image) and `Export Split` (side-by-side `[Original | Enhanced]` comparison PNG/JPEG).

### 8. Batch Processing, Video Mode & Custom Presets (`src/ui.rs`, `src/video.rs`, `src/presets.rs`)
- **Batch**: Multi-file selection + output folder picker; saves `<stem>_dlss5.png` with per-file progress on a background thread.
- **Video**: Uses `ffprobe` + dual `ffmpeg` pipes (raw `rgba` decode → persistent `NrSession` across frames → `libx264` `-crf 16` encode with original audio stream copied via `-c:a copy`).
- **Presets**: Built-in `Off`, `Preset #1`, `Preset #2`, `Preset #3`, plus saving/loading named JSON presets under `presets/`.

---

## Partially Implemented / Nuanced Behaviors

- **`Character Mask` and `Skin Structure`**: Serialized into the JSON configuration passed to `te_nr_create`, but string inspection of `te_dlss5_native.dll` only confirmed `runtimeDir`, `style`, `intensity`, `localToneStrength`, and `localStructureStrength`. Whether `te_dlss5_native.dll` honors `characterMask` and `skinStructureStrength` is unverified.
- **`Global Tone`**: Implemented in `src/ui.rs` by multiplying the post-DLSS linear `Contrast` factor (`effective_grade()`) rather than as an NGX Feature 18 parameter.
- **Raw Plane Contract (`src/contract.rs`)**: `--dump-planes` writes `colour.bin` (`RGBA16F`), `depth.bin` (`R32_FLOAT`), and `motion.bin` (`RG16F` zeros) per `Overview.md`, but `te_dlss5_native.dll` operates on in-memory `RGBA8` + `R32_FLOAT` buffers rather than reading those `.bin` files.
- **Video Motion Vectors**: `video.rs` passes `null` for motion vectors (`process_frame` uses `std::ptr::null()` for motion) and relies on `NrSession` temporal accumulation across frames.

---

## Planned Features (from `Overview.md` and Design Discussions)

- **Optical Flow Motion Vectors**: Providing `RG16F` / optical-flow motion vectors for video sequences.
- **Out-of-Process `dlss5_eval.exe` + ReShade `dxgi.dll` Harness**: The original `Overview.md` architecture using `nvsdk_ngx_s` and ReShade's `dxgi.dll` (not used because `dlss5_eval.exe` and ReShade `dxgi.dll` were not present in the workspace).
- **External GGUF Diffusion Upscaler Integration**: Optional `std::process::Command` wrapper for `kandinsky-imagesr-gguf` (`sd.cpp` / `gguf.exe`) if a standalone GGUF runner is supplied.
