use half::f16;
use image::{imageops::FilterType, DynamicImage, ImageBuffer, Rgba};
use ort::environment::Environment;
use ort::ep::DirectML;
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};
use std::path::Path;
use std::sync::OnceLock;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const TARGET_SIZE: u32 = 518;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

pub(crate) fn get_ort_env(model_path: &Path) -> Result<&'static Environment, String> {
    let res = ORT_ENV.get_or_init(|| {
        let ort_dll = model_path
            .parent()
            .and_then(|p| p.parent())
            .map(|root| root.join("engine").join("onnxruntime.dll"))
            .filter(|p| p.is_file());
        if let Some(dll) = ort_dll {
            ort::init_from(dll)
                .map_err(|e| format!("ort init_from failed: {e}"))?
                .build()
                .map_err(|e| format!("ort environment build failed: {e}"))
        } else {
            ort::init()
                .build()
                .map_err(|e| format!("ort environment build failed: {e}"))
        }
    });
    res.as_ref().map_err(|e| e.clone())
}

/// Parameters for reshaping the normalized `[0.0, 1.0]` depth mask.
#[derive(Clone, Copy, PartialEq)]
pub struct DepthShape {
    pub contrast: f32,
    pub near_clamp: f32,
    pub far_clamp: f32,
    pub invert: bool,
}

impl Default for DepthShape {
    fn default() -> Self {
        Self {
            contrast: 1.0,
            near_clamp: 1.0,
            far_clamp: 0.0,
            invert: false,
        }
    }
}

/// Reshapes a normalized `[0.0, 1.0]` depth plane with contrast, far/near clamp, and invert.
pub fn reshape_depth(raw: &[f32], shape: DepthShape) -> Vec<f32> {
    let lo = shape.far_clamp.min(shape.near_clamp - 0.01);
    let hi = shape.near_clamp.max(lo + 0.01);
    let span = (hi - lo).max(1e-4);
    raw.iter()
        .map(|&v| {
            let mut d = ((v - lo) / span).clamp(0.0, 1.0);
            d = ((d - 0.5) * shape.contrast + 0.5).clamp(0.0, 1.0);
            if shape.invert {
                d = 1.0 - d;
            }
            d
        })
        .collect()
}

/// Returns a constant reversed-Z depth buffer (`R32_FLOAT`) for smoke testing.
pub fn flat_depth(width: u32, height: u32, value: f32) -> Vec<f32> {
    vec![value; (width as usize) * (height as usize)]
}

/// Runs Depth Anything V2 (`depth_anything_v2.onnx`) to produce a normalized
/// inverse relative depth plane (`R32_FLOAT`, near = 1.0, far = 0.0).
pub fn estimate_depth(
    model_path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Result<Vec<f32>, String> {
    let env = get_ort_env(model_path)?;

    let mut session = Session::builder(env)
        .map_err(|e| format!("ort session builder failed: {e}"))?
        .with_execution_providers([DirectML::default().build()])
        .map_err(|e| format!("failed to configure DirectML EP: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("failed to load ONNX model {}: {e}", model_path.display()))?;

    let input_is_f16 = matches!(
        session.inputs()[0].dtype(),
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        }
    );

    let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width, height, rgba8.to_vec())
        .ok_or_else(|| "invalid RGBA8 dimensions for depth estimation".to_string())?;
    let resized = DynamicImage::ImageRgba8(img)
        .resize_exact(TARGET_SIZE, TARGET_SIZE, FilterType::Triangle)
        .to_rgb8();

    let hw = (TARGET_SIZE * TARGET_SIZE) as usize;
    let shape = [1usize, 3, TARGET_SIZE as usize, TARGET_SIZE as usize];
    let mut nchw_f32 = vec![0.0f32; 3 * hw];
    for (idx, px) in resized.pixels().enumerate() {
        for c in 0..3 {
            let norm = (px[c] as f32 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            nchw_f32[c * hw + idx] = norm;
        }
    }

    let input_name = session.inputs()[0].name().to_string();
    let outputs = if input_is_f16 {
        let nchw_f16: Vec<f16> = nchw_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let tensor = Tensor::from_array((shape, nchw_f16))
            .map_err(|e| format!("failed to build f16 input tensor: {e}"))?;
        session
            .run(ort::inputs![input_name => tensor])
            .map_err(|e| format!("ONNX inference failed: {e}"))?
    } else {
        let tensor = Tensor::from_array((shape, nchw_f32))
            .map_err(|e| format!("failed to build f32 input tensor: {e}"))?;
        session
            .run(ort::inputs![input_name => tensor])
            .map_err(|e| format!("ONNX inference failed: {e}"))?
    };

    let raw_depth: Vec<f32> = if let Ok((_, slice)) = outputs[0].try_extract_tensor::<f16>() {
        slice.iter().map(|v| v.to_f32()).collect()
    } else if let Ok((_, slice)) = outputs[0].try_extract_tensor::<f32>() {
        slice.to_vec()
    } else {
        return Err("unsupported ONNX output tensor type (expected f16 or f32)".to_string());
    };

    if raw_depth.len() != hw {
        return Err(format!(
            "unexpected depth output length: got {}, expected {hw}",
            raw_depth.len()
        ));
    }

    Ok(resize_and_normalize_depth(&raw_depth, TARGET_SIZE, TARGET_SIZE, width, height))
}

fn resize_and_normalize_depth(
    src: &[f32],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
) -> Vec<f32> {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in src {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let span = (max_v - min_v).max(1e-6);

    let mut out = vec![0.0f32; (dw as usize) * (dh as usize)];
    for y in 0..dh {
        let sy = (y as f32 + 0.5) * (sh as f32) / (dh as f32) - 0.5;
        let y0 = (sy.floor() as i32).clamp(0, sh as i32 - 1) as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f32).clamp(0.0, 1.0);

        for x in 0..dw {
            let sx = (x as f32 + 0.5) * (sw as f32) / (dw as f32) - 0.5;
            let x0 = (sx.floor() as i32).clamp(0, sw as i32 - 1) as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = (sx - x0 as f32).clamp(0.0, 1.0);

            let v00 = src[(y0 * sw + x0) as usize];
            let v10 = src[(y0 * sw + x1) as usize];
            let v01 = src[(y1 * sw + x0) as usize];
            let v11 = src[(y1 * sw + x1) as usize];

            let v0 = v00 + (v10 - v00) * fx;
            let v1 = v01 + (v11 - v01) * fx;
            let v = v0 + (v1 - v0) * fy;

            out[(y * dw + x) as usize] = ((v - min_v) / span).clamp(0.0, 1.0);
        }
    }
    out
}
