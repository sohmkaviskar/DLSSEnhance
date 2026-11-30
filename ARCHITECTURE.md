# Architecture

## Directory Structure

```text
c:\DLSS Enhance\
├── Cargo.toml                  # Crate manifest and dependencies
├── Cargo.lock                  # Locked dependency versions
├── rust-toolchain.toml         # Pinned to stable-x86_64-pc-windows-gnullvm
├── Overview.md                 # Original design notes (MSVC + dlss5_eval.exe concept)
├── README.md                   # Project overview and setup
├── FEATURES.md                 # Implemented, partial, and planned features
├── TECH-STACK.md               # Verified languages, crates, DLLs, and models
├── ARCHITECTURE.md             # System architecture and data flow
├── dlss_enhance.exe            # Release binary (GUI + CLI)
├── src/
│   ├── main.rs                 # CLI parser, asset path resolution, GUI launcher
│   ├── ui.rs                   # eframe/egui studio UI, worker threads, split/3D viewports
│   ├── harness.rs              # libloading FFI wrapper (NrSession) for te_dlss5_native.dll
│   ├── depth.rs                # Depth Anything V2 ONNX inference & depth reshaping
│   ├── upscale.rs              # Tiled ONNX super-resolution (384×384 fixed tiles + session cache)
│   ├── scaling.rs              # Pre-pass resize (Linear/sRGB) & RGB residual reconstruction
│   ├── grade.rs                # Post-DLSS linear exposure, contrast, and saturation
│   ├── image_io.rs             # Image load/save, IEC 61966-2-1 sRGB ↔ linear, RGBA16F packing
│   ├── contract.rs             # Raw colour.bin / depth.bin / motion.bin plane exporter
│   ├── presets.rs              # JSON preset persistence under presets/
│   └── video.rs                # FFmpeg/ffprobe raw RGBA video pipeline with persistent NrSession
├── engine/                     # Native runtime DLLs (D3D12/NGX + DirectML ONNX Runtime)
├── models/                     # ONNX models (Depth Anything V2, 4x-UltraSharp)
└── DLSS5 Raw Files/            # Original downloaded DLSS 5 / RenoDX / te_dlss5_native bundle
```

---

## Major Components

1. **Entry & Asset Resolution (`src/main.rs`)**:
   - Parses CLI flags via `clap`.
   - Calls `resolve_asset_path` to locate `engine\` and `models\` relative to the working directory or executable ancestors.
   - Calls `harness::set_dll_dir` at startup so `onnxruntime.dll`, `te_dlss5_native.dll`, and NGX DLLs resolve cleanly.
   - Routes to `--probe`, headless CLI conversion, or `eframe::run_native` (`DlssStudioApp`).

2. **Desktop Studio & Background Workers (`src/ui.rs`)**:
   - Owns UI state, GPU textures (`tex_original`, `tex_enhanced`, `tex_depth`), viewport interactions (Split wipe, Zoom/Pan, 3D parallax `Mesh`), and `std::sync::mpsc` worker channels.
   - All heavy work (`Generate Depth Preview`, `Enhance`, `Batch`, `Video`) runs on spawned `std::thread` workers and streams `WorkerEvent` progress back to the UI thread.

3. **DLSS 5 Native FFI Bridge (`src/harness.rs`)**:
   - Wraps `te_dlss5_native.dll` in `NrSession` (`te_nr_create` → `te_nr_process_rgba_guided` / `te_nr_process_rgba` → `te_nr_destroy` on `Drop`).
   - Passes configuration as a UTF-8 JSON string (`runtimeDir`, `style`, `intensity`, `localToneStrength`, `localStructureStrength`, `characterMask`, `skinStructureStrength`, `guidance`, `depthInterval`).
   - Preserves temporal history across multiple still-image passes (`--frames`) or consecutive video frames.

4. **ONNX Runtime Subsystem (`src/depth.rs`, `src/upscale.rs`)**:
   - Shares a single process-wide `ort::environment::Environment` via `OnceLock` (`get_ort_env`), initialized dynamically from `engine/onnxruntime.dll`.
   - `depth.rs` runs single-shot `518×518` inference and caches raw depth so `reshape_depth` can adjust contrast/clamp/invert without re-running ONNX.
   - `upscale.rs` caches the upscaler `Session` in a `Mutex<Option<CachedUpscaler>>` and pads every tile to `384×384` so DirectML compiles its GPU graph once.

5. **Video Pipeline (`src/video.rs`)**:
   - Probes stream dimensions, frame rate, and packet count via `ffprobe`.
   - Pipes decoded `rgba` frames from `ffmpeg` stdout into a single persistent `NrSession` (evaluating frame 1 twice to prime temporal history), optionally runs depth estimation and upscaling, applies linear grading, and pipes `rgba` frames to a second `ffmpeg` encoder (`libx264`, `-crf 16`, `-c:a copy`).

---

## Data Flow

```text
  [Image File / Video Frame]
             │
             ▼  image_io::load_image_rgba8 / ffmpeg stdout
         [RGBA8 sRGB]
             │
             ├──(if scale != 100%)──► scaling::resize_rgba8 ──► [input_scaled]
             │
             ├──► depth::estimate_depth (ort DirectML) ──► depth::reshape_depth ──► [R32_FLOAT]
             │
             ▼
  NrSession::process_frame (te_dlss5_native.dll + nvngx_dlssnr.dll)
             │  (N passes on still, or 1 pass/frame on video + shadow floor lock)
             ▼
         [RGBA8 Enhanced]
             │
             ├──(if scale != 100% && RGB residual)──► scaling::reconstruct_rgb_residual
             │
             ├──(if upscale 2× / 4×)──► upscale::upscale_image (384×384 tiled DirectML)
             │
             ├──► grade::apply_grade (Linear Exposure / Contrast / Saturation)
             │
             ▼
  [egui Texture / PNG / JPEG / Side-by-Side Split / MP4]
```

---

## Key Technical Decisions

- **`te_dlss5_native.dll` In-Process FFI vs. `dlss5_eval.exe`**: [Overview.md](Overview.md) originally outlined an out-of-process `dlss5_eval.exe` harness paired with ReShade's `dxgi.dll`. Because neither binary was present while `te_dlss5_native.dll` was supplied in `DLSS5 Raw Files/`, the app wraps `te_dlss5_native.dll` directly via `libloading` (`NrSession`).
- **`stable-x86_64-pc-windows-gnullvm` + `ort` `load-dynamic`**: Chosen so the entire Rust binary builds without requiring Visual Studio C++ Build Tools (`link.exe`) or static `onnxruntime.lib`.
- **Direct sRGB `RGBA8` + Near-Black Shadow Lock**: `te_dlss5_native.dll` expects 8-bit sRGB `RGBA8` (unlike the `RGBA16F` linear contract in `Overview.md`). Converting 8-bit pixels to linear and back caused 12.92× amplification of `1/255` rounding in pure blacks (`0 → 13`), producing grey haze; keeping `RGBA8` sRGB and blending near-black pixels (`max < 28`) preserves true black levels.
- **Fixed `384×384` Tile Padding for DirectML**: Variable edge tile shapes force DirectML to recompile GPU shaders per shape. Clamp-padding every tile to `384×384` keeps shader compilation to a single pass.
- **Singleton `ORT_ENV` & On-Demand Grading**: `ort 2.0` allows only one `Environment` per process (`OnceLock`), and deferring `apply_grade` to **Enhance** / **Apply Grade** / **Export** avoids UI stalls on 2×/4× upscaled textures.
