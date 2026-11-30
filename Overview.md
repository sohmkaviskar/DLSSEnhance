# Rust app for the DLSS 5 files

A Rust app can drive the DLSS 5 neural renderer. Rust owns the window and the image pipeline. A small C++ program is the only process that loads the DLSS files.

The neural pass is not a model you load from Rust. `nvngx_dlssnr.dll` is an NGX snippet. The RenoDX add-on injects it into a DLSS Super Resolution evaluation by hooking `NGX_D3D12_EVALUATE_DLSS`. The app does not "call DLSS 5". It builds a fake DLAA frame from a still image and lets the add-on run.

`DLSS5-Image-Converter/` in this folder is a working example of that split (Python UI, C++ harness). The Rust app follows the same split.

## What has to be true

- Windows x64, an RTX GPU. DLSS is required.
- The evaluating process creates a Direct3D 12 device, a swapchain, and presents a frame, so ReShade can attach.
- The NGX feature handle stays alive across frames. Temporal history lives in that handle. A new process starts from nothing.
- The four runtime files sit in the evaluating exe's directory. NGX loads `nvngx_dlss*.dll` from there. ReShade loads any `.addon64` beside its `dxgi.dll`.

| File | Role |
| --- | --- |
| `nvngx_dlss.dll` | DLSS Super Resolution runtime |
| `nvngx_dlssnr.dll` | Neural-rendering snippet. The real model is about 158 MB; anything far smaller is a stub. |
| `renodx-dlss5.addon64` | RenoDX add-on. Any `*.addon64` counts; copy it in under this name. |
| `dxgi.dll` | ReShade. It must export `ReShadeRegisterAddon`. Windows' own `dxgi.dll` does not. |

Mixing a runtime from one source with an add-on from another produces `NR is unavailable in this session`. Keep a matched set together. These files are yours to supply. The app does not download them.

A browser page, WebGPU, WASM, Linux, or macOS cannot load these DLLs. A Vulkan-only app misses this add-on's D3D12 hook.

## Process split

```
your-app.exe            Rust: window, files, depth, colour planes
    |  stdin / stdout, one line each way, UTF-8
    v
dlss5_eval.exe          C++: D3D12 + NGX. Links nvsdk_ngx_s from the DLSS SDK.
    folder beside it:
      nvngx_dlss.dll
      nvngx_dlssnr.dll
      renodx-dlss5.addon64
      dxgi.dll
```

Put the four files next to `dlss5_eval.exe`, not next to the Rust exe. The Rust process never calls NGX, so a crash inside DLSS does not take the window down.

Linking `nvsdk_ngx_s` straight into the Rust binary is possible later. It is a worse first step: same pixels, and you re-debug the swapchain hook and NGX init inside the Rust process.

## The frame contract

A DLAA evaluation wants four inputs. Render size equals output size.

| Input | Game source | Here |
| --- | --- | --- |
| Colour | Backbuffer | The photo, sRGB-decoded to linear, `RGBA16F`, alpha = 1. Raw little-endian. |
| Depth | Hardware depth | Depth Anything V2 as reversed-Z `R32_FLOAT`. Near = 1, far = 0. |
| Motion vectors | Velocity buffer | Zeros for a still. `RG16F`, two float16 per pixel, in pixels. |
| Jitter | Sub-pixel projection offset | Optional Halton offset. `0, 0` is valid. |

Linear colour matters. The neural pass reads light. Gamma-encoded values make shadows look like mid-grey and get lifted too far.

Depth Anything V2 emits normalised inverse relative depth (near = 1, far = 0). Games almost universally use reversed-Z with an infinite far plane, which is the same curve. Pass that plane through with `--reversed-depth`. Do not convert it to metric depth and re-project it.

Motion stays zero on a still. Non-zero vectors tell DLSS that the frame moved, so it rejects its own history and smears.

One evaluation is a weak pass. Repeat the same still on the same feature handle so the accumulator can settle. `--frames 1` comes back as plain DLAA with almost no neural contribution.

## Harness command

```
dlss5_eval.exe --width W --height H --frames 8 --reversed-depth --depth depth.bin --motion motion.bin
```

| Flag | Meaning |
| --- | --- |
| `--width`, `--height` | Required, in pixels. |
| `--frames` | How many times the still is evaluated on one feature handle. |
| `--depth`, `--motion` | Paths to the raw planes. |
| `--reversed-depth` | Depth is reversed-Z (near = 1, far = 0). |
| `--intensity`, `--skin`, `--local-tone`, `--structure` | Neural strengths. |
| `--probe` | Runtime check only. Prints whether each piece loaded. |
| `--colour-shmem <name> <bytes>` | Optional. Colour arrives through a named file mapping instead of a file per frame. |

Paths on the command line must survive non-ASCII folders. The harness rebuilds `argv` from the UTF-16 command line for that reason. Colour and output paths travel on stdin as UTF-8.

## Line protocol

One line each way. Paths are unquoted and may contain spaces. The harness reads the fixed numeric fields off the end of the line. Do not add quotes.

```
<- READY <notes>
-> DEPTH <depth.bin>                  optional, sequence mode
<- DEPTH_OK
-> MOTION <motion.bin>                optional, sequence mode
<- MOTION_OK
-> FRAME <colour.bin> <jitter_x> <jitter_y> <reset 0|1>
<- FRAME_OK <index>
-> WRITE <out.bin>
<- WRITE_OK <bytes>
-> QUIT
<- BYE
```

`RESET` is 1 on the first frame only. Resetting again throws away the history the extra frames exist to build.

A line that starts with `ERROR` aborts the run. Show that text as-is. The harness has more context about an NGX failure than the UI does.

`READY` is printed only after the DLSS feature exists. Silence or a hang before `READY` means DLSS died during startup, almost always the driver refusing this build. The files were already loaded by then.

Read stdout on its own thread. A full pipe deadlocks the child.

`out.bin` is linear `RGBA16F`. Encode it back to sRGB to save PNG, JPEG, or TIFF.

For a probe you want all of these at 1: `dlss_available`, `reshade_proxy_loaded`, `dlssnr_module_loaded`. `dlssnr_module_loaded: 0` with everything else at 1 means the file was found and the add-on refused it.

## What Rust owns

The DLSS files do not estimate depth, encode video, grade colour, or build a 3D scene.

1. Load the image. Decode sRGB to linear with the piecewise sRGB curve. Write `colour.bin` as `RGBA16F`.
2. Depth. Run Depth Anything V2 from an ONNX file with ONNX Runtime (`ort`), on CUDA or DirectML. Write `depth.bin` as float32. Show this mask before spending a DLSS pass.
3. Motion. Write `motion.bin` as `RG16F` zeros for a still.
4. Spawn `dlss5_eval.exe` once per conversion and speak the protocol.
5. Read `out.bin`, encode to sRGB, save.
6. Grade (exposure, contrast, saturation) on the returned linear image. Grading never goes back through DLSS.

Video, later: decode with FFmpeg, send a new colour plane per frame on the same long-lived harness, and replace depth or motion with `DEPTH` / `MOTION` when they change. Startup is about 3.5 s and a sequence should pay it once.

The 3D tab, later: a separate renderer. DLSS only produces the image that renderer starts from.

## Layout

```
src/
  main.rs            window
  image_io.rs        load, sRGB <-> linear, save
  depth.rs           Depth Anything ONNX
  contract.rs        write colour.bin, depth.bin, motion.bin
  harness.rs         spawn dlss5_eval, speak the protocol
  grade.rs           sliders on the returned image
engine/
  dlss5_eval.exe
  nvngx_dlss.dll
  nvngx_dlssnr.dll
  renodx-dlss5.addon64
  dxgi.dll
models/
  depth_anything_v2.onnx
```

Build the Rust app with the MSVC toolchain (`x86_64-pc-windows-msvc`) and ship it beside `engine/`.

Crates that fit: `eframe` (or `gpui` / `slint`) for the window, `image` and `exr` for files, `half` for float16, `ort` for depth. `std::process::Command` is enough for the harness.

## Order to build

1. **Still image, no window.** `cargo run -- photo.jpg out.png` writes the three planes, drives the protocol, and saves the result. Compare that file with the example app on the same photo before writing any UI.
2. **Window.** Drag-and-drop, a before/after wipe, a pass count, and a progress line. Conversion runs off the UI thread.
3. **Depth preview.** Show the mask first, with a contrast slider that re-shapes the plane you already have.
4. **Grade.** Exposure, contrast, and saturation after the pass.
5. **Video, then the 3D view.**

Stop at step 1 until a still round-trips. Everything after that is the same harness call with a different front end.
