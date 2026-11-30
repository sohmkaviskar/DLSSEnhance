use crate::image_io::{linear_to_srgb, srgb_to_linear};

/// Post-DLSS linear-light colour grading parameters.
#[derive(Clone, Copy, PartialEq)]
pub struct GradeParams {
    pub exposure_ev: f32,
    pub contrast: f32,
    pub saturation: f32,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            contrast: 1.0,
            saturation: 1.0,
        }
    }
}

/// Applies exposure (in stops), linear contrast around mid-grey (0.18), and
/// Rec.709 saturation to an sRGB `RGBA8` buffer in linear light.
pub fn apply_grade(rgba8: &[u8], params: GradeParams) -> Vec<u8> {
    if (params.exposure_ev - 0.0).abs() < 1e-4
        && (params.contrast - 1.0).abs() < 1e-4
        && (params.saturation - 1.0).abs() < 1e-4
    {
        return rgba8.to_vec();
    }

    let exp_mul = 2.0f32.powf(params.exposure_ev);
    let mut out = Vec::with_capacity(rgba8.len());

    for px in rgba8.chunks_exact(4) {
        let mut r = srgb_to_linear(px[0] as f32 / 255.0) * exp_mul;
        let mut g = srgb_to_linear(px[1] as f32 / 255.0) * exp_mul;
        let mut b = srgb_to_linear(px[2] as f32 / 255.0) * exp_mul;

        // Contrast around 18% linear mid-grey
        r = (r - 0.18) * params.contrast + 0.18;
        g = (g - 0.18) * params.contrast + 0.18;
        b = (b - 0.18) * params.contrast + 0.18;

        // Rec.709 luma saturation
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = luma + (r - luma) * params.saturation;
        g = luma + (g - luma) * params.saturation;
        b = luma + (b - luma) * params.saturation;

        out.push((linear_to_srgb(r) * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((linear_to_srgb(g) * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((linear_to_srgb(b) * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push(px[3]);
    }
    out
}
