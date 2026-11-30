use crate::image_io::{linear_to_srgb, srgb_to_linear};
use image::{imageops::FilterType, DynamicImage, ImageBuffer, Rgba};

#[derive(Clone, Copy, PartialEq)]
pub enum ScalingDomain {
    Linear,
    Srgb,
}

#[derive(Clone, Copy, PartialEq)]
pub enum DownsampleFilter {
    Area,
    Bilinear,
    Nearest,
}

#[derive(Clone, Copy, PartialEq)]
pub enum UpsampleFilter {
    Bilinear,
    Bicubic,
    Nearest,
}

#[derive(Clone, Copy, PartialEq)]
pub enum ScaleReconstruction {
    RgbResidual,
    ProcessedImage,
}

#[derive(Clone, Copy, PartialEq)]
pub struct ScalingConfig {
    pub scale_percent: u32,
    pub domain: ScalingDomain,
    pub downsample: DownsampleFilter,
    pub upsample: UpsampleFilter,
    pub reconstruction: ScaleReconstruction,
}

impl Default for ScalingConfig {
    fn default() -> Self {
        Self {
            scale_percent: 100,
            domain: ScalingDomain::Linear,
            downsample: DownsampleFilter::Area,
            upsample: UpsampleFilter::Bilinear,
            reconstruction: ScaleReconstruction::RgbResidual,
        }
    }
}

pub fn scaled_dimensions(w: u32, h: u32, scale_percent: u32) -> (u32, u32) {
    let s = (scale_percent as f32 / 100.0).clamp(0.25, 2.0);
    let sw = ((w as f32 * s).round() as u32).max(16);
    let sh = ((h as f32 * s).round() as u32).max(16);
    (sw, sh)
}

pub fn resize_rgba8(
    rgba: &[u8],
    w: u32,
    h: u32,
    dst_w: u32,
    dst_h: u32,
    filter: FilterType,
    domain: ScalingDomain,
) -> Vec<u8> {
    if w == dst_w && h == dst_h {
        return rgba.to_vec();
    }
    let src_buf = match domain {
        ScalingDomain::Srgb => rgba.to_vec(),
        ScalingDomain::Linear => {
            let mut lin = Vec::with_capacity(rgba.len());
            for px in rgba.chunks_exact(4) {
                lin.push((srgb_to_linear(px[0] as f32 / 255.0) * 255.0).round() as u8);
                lin.push((srgb_to_linear(px[1] as f32 / 255.0) * 255.0).round() as u8);
                lin.push((srgb_to_linear(px[2] as f32 / 255.0) * 255.0).round() as u8);
                lin.push(px[3]);
            }
            lin
        }
    };

    let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(w, h, src_buf)
        .expect("valid RGBA8 buffer");
    let mut out = DynamicImage::ImageRgba8(img)
        .resize_exact(dst_w, dst_h, filter)
        .to_rgba8()
        .into_raw();

    if domain == ScalingDomain::Linear {
        for px in out.chunks_exact_mut(4) {
            px[0] = (linear_to_srgb(px[0] as f32 / 255.0) * 255.0).round() as u8;
            px[1] = (linear_to_srgb(px[1] as f32 / 255.0) * 255.0).round() as u8;
            px[2] = (linear_to_srgb(px[2] as f32 / 255.0) * 255.0).round() as u8;
        }
    }
    out
}

pub fn downsample_filter(f: DownsampleFilter) -> FilterType {
    match f {
        DownsampleFilter::Area => FilterType::Lanczos3,
        DownsampleFilter::Bilinear => FilterType::Triangle,
        DownsampleFilter::Nearest => FilterType::Nearest,
    }
}

pub fn upsample_filter(f: UpsampleFilter) -> FilterType {
    match f {
        UpsampleFilter::Bilinear => FilterType::Triangle,
        UpsampleFilter::Bicubic => FilterType::CatmullRom,
        UpsampleFilter::Nearest => FilterType::Nearest,
    }
}

/// Reconstructs full-resolution output by adding the upsampled neural delta
/// `(processed_scaled - input_scaled)` onto `orig_full`.
pub fn reconstruct_rgb_residual(
    orig_full: &[u8],
    input_scaled: &[u8],
    processed_scaled: &[u8],
    sw: u32,
    sh: u32,
    full_w: u32,
    full_h: u32,
    upsample: FilterType,
    domain: ScalingDomain,
) -> Vec<u8> {
    let up_in = resize_rgba8(input_scaled, sw, sh, full_w, full_h, upsample, domain);
    let up_proc = resize_rgba8(processed_scaled, sw, sh, full_w, full_h, upsample, domain);
    let mut out = Vec::with_capacity(orig_full.len());
    for ((o, i), p) in orig_full
        .chunks_exact(4)
        .zip(up_in.chunks_exact(4))
        .zip(up_proc.chunks_exact(4))
    {
        for c in 0..3 {
            let v = o[c] as i32 + (p[c] as i32 - i[c] as i32);
            out.push(v.clamp(0, 255) as u8);
        }
        out.push(o[3]);
    }
    out
}
