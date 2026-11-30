use half::f16;
use std::fs;
use std::path::Path;

/// Writes the raw `colour.bin` (`RGBA16F`), `depth.bin` (`R32_FLOAT`), and
/// `motion.bin` (`RG16F` zeros) planes described by the Overview frame contract.
pub fn write_planes(
    dir: &Path,
    colour_rgba16f: &[u8],
    depth_r32f: &[f32],
    width: u32,
    height: u32,
) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create planes dir {}: {e}", dir.display()))?;

    fs::write(dir.join("colour.bin"), colour_rgba16f)
        .map_err(|e| format!("failed to write colour.bin: {e}"))?;

    let mut depth_bytes = Vec::with_capacity(depth_r32f.len() * 4);
    for &d in depth_r32f {
        depth_bytes.extend_from_slice(&d.to_le_bytes());
    }
    fs::write(dir.join("depth.bin"), &depth_bytes)
        .map_err(|e| format!("failed to write depth.bin: {e}"))?;

    let motion_len = (width as usize) * (height as usize) * 4; // 2x f16 per pixel
    let zero_f16 = f16::from_f32(0.0).to_le_bytes();
    let mut motion_bytes = Vec::with_capacity(motion_len);
    for _ in 0..(width as usize * height as usize * 2) {
        motion_bytes.extend_from_slice(&zero_f16);
    }
    fs::write(dir.join("motion.bin"), &motion_bytes)
        .map_err(|e| format!("failed to write motion.bin: {e}"))?;

    Ok(())
}
