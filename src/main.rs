mod contract;
mod depth;
mod grade;
mod harness;
mod image_io;
mod presets;
mod scaling;
mod ui;
mod upscale;
mod video;

use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "dlss_enhance", about = "DLSS 5 Neural Rendering CLI (Step 1)")]
struct Cli {
    /// Input image path (PNG, JPEG, TIFF, etc.)
    input: Option<PathBuf>,
    /// Output image path
    output: Option<PathBuf>,

    /// Number of DLSS 5 evaluation passes on the same handle
    #[arg(long, default_value_t = 8)]
    frames: u32,

    /// Neural rendering intensity
    #[arg(long, default_value_t = 1.0)]
    intensity: f32,

    /// Local tone strength
    #[arg(long, default_value_t = 1.0)]
    local_tone: f32,

    /// Local structure strength
    #[arg(long, default_value_t = 1.0)]
    local_structure: f32,

    /// Neural style preset index
    #[arg(long, default_value_t = 0)]
    style: u32,

    /// Directory containing te_dlss5_native.dll and nvngx_dlss*.dll
    #[arg(long, default_value = "engine")]
    engine_dir: PathBuf,

    /// Path to depth_anything_v2.onnx
    #[arg(long, default_value = "models/depth_anything_v2.onnx")]
    depth_model: PathBuf,

    /// Path to AI upscaler ONNX model
    #[arg(long, default_value = "models/4x-UltraSharp-fp16-opset17.onnx")]
    upscaler_model: PathBuf,

    /// AI upscaler factor (1, 2, or 4)
    #[arg(long, default_value_t = 1)]
    upscale: u32,

    /// Skip Depth Anything V2 and use a flat 0.5 depth buffer (smoke test)
    #[arg(long)]
    no_depth: bool,

    /// Optional directory to dump raw colour.bin, depth.bin, motion.bin
    #[arg(long)]
    dump_planes: Option<PathBuf>,

    /// Probe engine DLLs only and exit
    #[arg(long)]
    probe: bool,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn resolve_asset_path(p: PathBuf) -> PathBuf {
    if p.exists() || p.is_absolute() {
        return p;
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..4 {
            if let Some(d) = dir {
                let candidate = d.join(&p);
                if candidate.exists() {
                    return candidate;
                }
                dir = d.parent();
            }
        }
    }
    p
}

fn run() -> Result<(), String> {
    let mut cli = Cli::parse();
    cli.engine_dir = resolve_asset_path(cli.engine_dir);
    if let Ok(abs_engine) = std::path::absolute(&cli.engine_dir) {
        harness::set_dll_dir(&abs_engine);
    }
    cli.depth_model = resolve_asset_path(cli.depth_model);
    cli.upscaler_model = resolve_asset_path(cli.upscaler_model);
    for candidate in [
        "models/4x-UltraSharp-fp16-opset17.onnx",
        "models/4x-UltraSharpV2_fp32_op17.onnx",
        "models/upscaler.onnx",
    ] {
        if !cli.upscaler_model.exists() {
            let p = resolve_asset_path(PathBuf::from(candidate));
            if p.exists() {
                cli.upscaler_model = p;
                break;
            }
        }
    }

    if cli.probe {
        return harness::probe_engine(&cli.engine_dir);
    }

    if cli.input.is_none() && cli.output.is_none() {
        let options = eframe::NativeOptions {
            viewport: eframe::egui::ViewportBuilder::default()
                .with_inner_size([1180.0, 760.0])
                .with_min_inner_size([840.0, 560.0])
                .with_title("DLSS 5 Studio"),
            ..Default::default()
        };
        let engine_dir = cli.engine_dir.clone();
        let depth_model = cli.depth_model.clone();
        let upscaler_model = cli.upscaler_model.clone();
        return eframe::run_native(
            "DLSS 5 Studio",
            options,
            Box::new(move |cc| {
                Ok(Box::new(ui::DlssStudioApp::new(
                    cc,
                    engine_dir,
                    depth_model,
                    upscaler_model,
                )))
            }),
        )
        .map_err(|e| format!("failed to launch GUI: {e}"));
    }

    let input = cli
        .input
        .ok_or_else(|| "missing <INPUT> image path (or pass --probe)".to_string())?;
    let output = cli
        .output
        .ok_or_else(|| "missing <OUTPUT> image path".to_string())?;

    let (w, h, rgba8) = image_io::load_image_rgba8(&input)?;
    println!("Loaded {} ({w}x{h})", input.display());

    let depth_plane = if cli.no_depth {
        println!("Using flat 0.5 depth plane (--no-depth)");
        depth::flat_depth(w, h, 0.5)
    } else {
        println!("Estimating depth with {}...", cli.depth_model.display());
        depth::estimate_depth(&cli.depth_model, w, h, &rgba8)?
    };

    if let Some(ref dir) = cli.dump_planes {
        let colour16f = image_io::rgba8_to_linear_rgba16f(&rgba8);
        contract::write_planes(dir, &colour16f, &depth_plane, w, h)?;
        println!("Wrote raw planes to {}", dir.display());
    }

    let settings = harness::NrSettings {
        intensity: cli.intensity,
        local_tone: cli.local_tone,
        local_structure: cli.local_structure,
        style: cli.style,
        character_mask: true,
        skin_strength: 0.98,
    };

    println!("Running {} DLSS 5 pass(es)...", cli.frames);
    let out_rgba = harness::run_still_passes(
        &cli.engine_dir,
        w,
        h,
        &rgba8,
        Some(&depth_plane),
        cli.frames,
        &settings,
    )?;

    let upscale_mode = match cli.upscale {
        2 => upscale::UpscaleMode::X2,
        4 => upscale::UpscaleMode::X4,
        _ => upscale::UpscaleMode::Off,
    };
    let (out_w, out_h, out_rgba) = upscale::upscale_image(
        &cli.upscaler_model,
        w,
        h,
        &out_rgba,
        upscale_mode,
        |idx, total| println!("Upscaling tile {idx}/{total}..."),
    )?;

    image_io::save_rgba8(&output, out_w, out_h, &out_rgba)?;
    println!("Saved {}", output.display());
    Ok(())
}
