use half::f16;
use image::{ImageBuffer, Rgba, RgbaImage};
use std::path::Path;

/// Decodes a single sRGB channel in `[0.0, 1.0]` to linear light using the
/// piecewise IEC 61966-2-1 transfer function.
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Encodes a single linear-light channel in `[0.0, 1.0]` to sRGB using the
/// piecewise IEC 61966-2-1 transfer function.
#[allow(dead_code)]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Loads an image from disk and returns `(width, height, rgba8)` in sRGB.
pub fn load_image_rgba8(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::open(path)
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    Ok((w, h, img.into_raw()))
}

/// Saves an `RGBA8` buffer to disk.
pub fn save_rgba8(path: &Path, width: u32, height: u32, rgba8: &[u8]) -> Result<(), String> {
    let buf: RgbaImage = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width, height, rgba8.to_vec())
        .ok_or_else(|| format!("invalid RGBA8 buffer size for {width}x{height}"))?;
    buf.save(path)
        .map_err(|e| format!("failed to save image {}: {e}", path.display()))
}

/// Converts sRGB `RGBA8` pixels to little-endian linear `RGBA16F` bytes (alpha = 1.0).
pub fn rgba8_to_linear_rgba16f(rgba8: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba8.len() * 2);
    for px in rgba8.chunks_exact(4) {
        for &c in &px[..3] {
            let lin = srgb_to_linear(c as f32 / 255.0);
            out.extend_from_slice(&f16::from_f32(lin).to_le_bytes());
        }
        out.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_linear_roundtrip() {
        for i in 0..=255 {
            let srgb = i as f32 / 255.0;
            let roundtrip = linear_to_srgb(srgb_to_linear(srgb));
            assert!((srgb - roundtrip).abs() < 1e-5, "failed at {i}");
        }
    }

    #[test]
    fn rgba16f_pack_size() {
        let rgba = [128u8, 64, 32, 255, 0, 255, 128, 255];
        let packed = rgba8_to_linear_rgba16f(&rgba);
        assert_eq!(packed.len(), 16);
    }
}
