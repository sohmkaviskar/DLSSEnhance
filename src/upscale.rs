use crate::depth::get_ort_env;
use half::f16;
use image::{imageops::FilterType, DynamicImage, ImageBuffer, Rgba};
use ort::ep::DirectML;
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const TILE_SIZE: u32 = 384;
const TILE_OVERLAP: u32 = 16;

struct CachedUpscaler {
    model_path: PathBuf,
    session: Session,
    input_is_f16: bool,
    input_name: String,
}

static UPSCALER_CACHE: OnceLock<Mutex<Option<CachedUpscaler>>> = OnceLock::new();

#[derive(Clone, Copy, PartialEq)]
pub enum UpscaleMode {
    Off,
    X2,
    X4,
}

/// Runs a tiled ONNX super-resolution model (e.g. `4x-UltraSharpV2_fp32_op17.onnx`)
/// via DirectML, padding every tile to a fixed `TILE_SIZE × TILE_SIZE` so DirectML
/// compiles the GPU graph only once, returning `(out_w, out_h, rgba8)`.
pub fn upscale_image<F>(
    model_path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    mode: UpscaleMode,
    mut on_progress: F,
) -> Result<(u32, u32, Vec<u8>), String>
where
    F: FnMut(usize, usize),
{
    if mode == UpscaleMode::Off {
        return Ok((width, height, rgba8.to_vec()));
    }

    let cache_mutex = UPSCALER_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache_mutex
        .lock()
        .map_err(|_| "upscaler session mutex poisoned".to_string())?;

    let needs_load = guard
        .as_ref()
        .map(|c| c.model_path != model_path)
        .unwrap_or(true);
    if needs_load {
        let env = get_ort_env(model_path)?;
        let session = Session::builder(env)
            .map_err(|e| format!("upscaler session builder failed: {e}"))?
            .with_execution_providers([DirectML::default().build()])
            .map_err(|e| format!("failed to configure DirectML EP for upscaler: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("failed to load upscaler model {}: {e}", model_path.display()))?;
        let input_is_f16 = matches!(
            session.inputs()[0].dtype(),
            ValueType::Tensor {
                ty: TensorElementType::Float16,
                ..
            }
        );
        let input_name = session.inputs()[0].name().to_string();
        *guard = Some(CachedUpscaler {
            model_path: model_path.to_path_buf(),
            session,
            input_is_f16,
            input_name,
        });
    }

    let cached = guard.as_mut().expect("upscaler session initialized");
    let step = TILE_SIZE.saturating_sub(TILE_OVERLAP * 2).max(64);
    let tiles_x = width.div_ceil(step).max(1) as usize;
    let tiles_y = height.div_ceil(step).max(1) as usize;
    let total_tiles = tiles_x * tiles_y;

    let mut native_scale: Option<u32> = None;
    let mut out_rgb_accum: Vec<f32> = Vec::new();
    let mut out_weight_accum: Vec<f32> = Vec::new();
    let mut full_out_w = 0u32;
    let mut full_out_h = 0u32;

    let mut tile_idx = 0usize;
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            tile_idx += 1;
            on_progress(tile_idx, total_tiles);

            let x0 = (tx as u32 * step).saturating_sub(TILE_OVERLAP);
            let y0 = (ty as u32 * step).saturating_sub(TILE_OVERLAP);
            let x1 = ((tx as u32 + 1) * step + TILE_OVERLAP).min(width);
            let y1 = ((ty as u32 + 1) * step + TILE_OVERLAP).min(height);
            let valid_tw = x1 - x0;
            let valid_th = y1 - y0;

            // Always run a fixed TILE_SIZE × TILE_SIZE tensor (clamp-to-edge padded)
            // so DirectML never recompiles shaders for edge tiles.
            let (out_tile, otw, _oth) = run_fixed_tile(
                &mut cached.session,
                &cached.input_name,
                cached.input_is_f16,
                rgba8,
                width,
                height,
                x0,
                y0,
            )?;

            let scale = *native_scale.get_or_insert_with(|| (otw / TILE_SIZE).max(1));
            if full_out_w == 0 {
                full_out_w = width * scale;
                full_out_h = height * scale;
                let npix = (full_out_w as usize) * (full_out_h as usize);
                out_rgb_accum = vec![0.0f32; npix * 3];
                out_weight_accum = vec![0.0f32; npix];
            }

            let valid_ow = valid_tw * scale;
            let valid_oh = valid_th * scale;
            let pad_left = if tx == 0 { 0 } else { TILE_OVERLAP * scale };
            let pad_top = if ty == 0 { 0 } else { TILE_OVERLAP * scale };
            let pad_right = if x1 == width { 0 } else { TILE_OVERLAP * scale };
            let pad_bottom = if y1 == height { 0 } else { TILE_OVERLAP * scale };

            let ox0 = x0 * scale;
            let oy0 = y0 * scale;

            for ly in 0..valid_oh {
                let wy = blend_weight(ly, valid_oh, pad_top, pad_bottom);
                let gy = oy0 + ly;
                if gy >= full_out_h {
                    continue;
                }
                for lx in 0..valid_ow {
                    let wx = blend_weight(lx, valid_ow, pad_left, pad_right);
                    let w = (wx * wy).max(1e-4);
                    let gx = ox0 + lx;
                    if gx >= full_out_w {
                        continue;
                    }
                    let src_i = (ly * otw + lx) as usize;
                    let dst_i = (gy * full_out_w + gx) as usize;
                    out_rgb_accum[dst_i * 3] += out_tile[src_i * 3] * w;
                    out_rgb_accum[dst_i * 3 + 1] += out_tile[src_i * 3 + 1] * w;
                    out_rgb_accum[dst_i * 3 + 2] += out_tile[src_i * 3 + 2] * w;
                    out_weight_accum[dst_i] += w;
                }
            }
        }
    }

    let mut out_rgba = vec![255u8; (full_out_w as usize) * (full_out_h as usize) * 4];
    for i in 0..out_weight_accum.len() {
        let w = out_weight_accum[i].max(1e-6);
        out_rgba[i * 4] = (out_rgb_accum[i * 3] / w * 255.0).round().clamp(0.0, 255.0) as u8;
        out_rgba[i * 4 + 1] =
            (out_rgb_accum[i * 3 + 1] / w * 255.0).round().clamp(0.0, 255.0) as u8;
        out_rgba[i * 4 + 2] =
            (out_rgb_accum[i * 3 + 2] / w * 255.0).round().clamp(0.0, 255.0) as u8;
        out_rgba[i * 4 + 3] = 255;
    }

    if mode == UpscaleMode::X2 && native_scale.unwrap_or(4) != 2 {
        let target_w = width * 2;
        let target_h = height * 2;
        let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(full_out_w, full_out_h, out_rgba)
            .ok_or_else(|| "invalid upscaled RGBA8 buffer".to_string())?;
        let resized = DynamicImage::ImageRgba8(img)
            .resize_exact(target_w, target_h, FilterType::Lanczos3)
            .to_rgba8()
            .into_raw();
        return Ok((target_w, target_h, resized));
    }

    Ok((full_out_w, full_out_h, out_rgba))
}

fn blend_weight(pos: u32, len: u32, pad_start: u32, pad_end: u32) -> f32 {
    let mut w = 1.0f32;
    if pad_start > 0 && pos < pad_start {
        w = w.min((pos as f32 + 0.5) / pad_start as f32);
    }
    if pad_end > 0 && pos + pad_end >= len {
        let dist = len.saturating_sub(1).saturating_sub(pos);
        w = w.min((dist as f32 + 0.5) / pad_end as f32);
    }
    w.clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_tile(
    session: &mut Session,
    input_name: &str,
    input_is_f16: bool,
    rgba8: &[u8],
    full_w: u32,
    full_h: u32,
    x0: u32,
    y0: u32,
) -> Result<(Vec<f32>, u32, u32), String> {
    let hw = (TILE_SIZE * TILE_SIZE) as usize;
    let shape = [1usize, 3, TILE_SIZE as usize, TILE_SIZE as usize];
    let mut nchw_f32 = vec![0.0f32; 3 * hw];

    for y in 0..TILE_SIZE {
        let sy = (y0 + y).min(full_h - 1);
        for x in 0..TILE_SIZE {
            let sx = (x0 + x).min(full_w - 1);
            let src_idx = ((sy * full_w + sx) * 4) as usize;
            let dst_idx = (y * TILE_SIZE + x) as usize;
            nchw_f32[dst_idx] = rgba8[src_idx] as f32 / 255.0;
            nchw_f32[hw + dst_idx] = rgba8[src_idx + 1] as f32 / 255.0;
            nchw_f32[2 * hw + dst_idx] = rgba8[src_idx + 2] as f32 / 255.0;
        }
    }

    let outputs = if input_is_f16 {
        let nchw_f16: Vec<f16> = nchw_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let tensor = Tensor::from_array((shape, nchw_f16))
            .map_err(|e| format!("failed to build upscaler f16 tensor: {e}"))?;
        session
            .run(ort::inputs![input_name => tensor])
            .map_err(|e| format!("upscaler inference failed: {e}"))?
    } else {
        let tensor = Tensor::from_array((shape, nchw_f32))
            .map_err(|e| format!("failed to build upscaler f32 tensor: {e}"))?;
        session
            .run(ort::inputs![input_name => tensor])
            .map_err(|e| format!("upscaler inference failed: {e}"))?
    };

    let (out_shape, out_nchw): (Vec<usize>, Vec<f32>) =
        if let Ok((s, slice)) = outputs[0].try_extract_tensor::<f16>() {
            (
                s.iter().map(|&d| d as usize).collect(),
                slice.iter().map(|v| v.to_f32()).collect(),
            )
        } else if let Ok((s, slice)) = outputs[0].try_extract_tensor::<f32>() {
            (s.iter().map(|&d| d as usize).collect(), slice.to_vec())
        } else {
            return Err("unsupported upscaler output tensor type".to_string());
        };

    if out_shape.len() != 4 || out_shape[1] != 3 {
        return Err(format!("unexpected upscaler output shape: {out_shape:?}"));
    }
    let oth = out_shape[2] as u32;
    let otw = out_shape[3] as u32;
    let ohw = (otw * oth) as usize;
    let mut rgb = vec![0.0f32; ohw * 3];
    for i in 0..ohw {
        rgb[i * 3] = out_nchw[i].clamp(0.0, 1.0);
        rgb[i * 3 + 1] = out_nchw[ohw + i].clamp(0.0, 1.0);
        rgb[i * 3 + 2] = out_nchw[2 * ohw + i].clamp(0.0, 1.0);
    }
    Ok((rgb, otw, oth))
}
