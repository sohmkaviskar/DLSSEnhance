use crate::depth::{self, DepthShape};
use crate::grade::{apply_grade, GradeParams};
use crate::harness::{NrSession, NrSettings};
use crate::upscale::{self, UpscaleMode};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

struct VideoInfo {
    width: u32,
    height: u32,
    fps: String,
    total_frames: u64,
}

fn probe_video(input: &Path) -> Result<VideoInfo, String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_packets",
            "-of",
            "csv=p=0",
        ])
        .arg(input)
        .output()
        .map_err(|e| format!("failed to run ffprobe (is FFmpeg on PATH?): {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = line.trim().split(',').collect();
    if parts.len() < 3 {
        return Err(format!("unexpected ffprobe output: {line}"));
    }
    let width: u32 = parts[0]
        .parse()
        .map_err(|_| format!("invalid width in ffprobe: {}", parts[0]))?;
    let height: u32 = parts[1]
        .parse()
        .map_err(|_| format!("invalid height in ffprobe: {}", parts[1]))?;
    let fps = parts[2].to_string();
    let total_frames = parts.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    Ok(VideoInfo {
        width,
        height,
        fps,
        total_frames,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn process_video<F>(
    input: &Path,
    output: &Path,
    engine_dir: &Path,
    depth_model: &Path,
    upscaler_model: &Path,
    settings: &NrSettings,
    use_depth: bool,
    depth_shape: DepthShape,
    upscale_mode: UpscaleMode,
    grade: GradeParams,
    mut on_progress: F,
) -> Result<u64, String>
where
    F: FnMut(u64, u64),
{
    let info = probe_video(input)?;
    let frame_bytes = (info.width as usize) * (info.height as usize) * 4;

    let out_scale = match upscale_mode {
        UpscaleMode::Off => 1,
        UpscaleMode::X2 => 2,
        UpscaleMode::X4 => 4,
    };
    let out_w = info.width * out_scale;
    let out_h = info.height * out_scale;

    let mut decoder = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(input)
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn ffmpeg decoder: {e}"))?;

    let mut encoder = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{out_w}x{out_h}"),
            "-r",
            &info.fps,
            "-i",
            "-",
            "-i",
        ])
        .arg(input)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-c:a",
            "copy",
        ])
        .arg(output)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn ffmpeg encoder: {e}"))?;

    let mut dec_out = decoder.stdout.take().ok_or("missing decoder stdout")?;
    let mut enc_in = encoder.stdin.take().ok_or("missing encoder stdin")?;

    let mut session = NrSession::new(engine_dir, info.width, info.height, settings)?;
    let mut frame_buf = vec![0u8; frame_bytes];
    let mut frame_idx: u64 = 0;

    loop {
        if let Err(e) = dec_out.read_exact(&mut frame_buf) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(format!("ffmpeg read failed: {e}"));
        }
        frame_idx += 1;
        on_progress(frame_idx, info.total_frames);

        let depth_plane = if use_depth {
            let raw = depth::estimate_depth(depth_model, info.width, info.height, &frame_buf)?;
            depth::reshape_depth(&raw, depth_shape)
        } else {
            depth::flat_depth(info.width, info.height, 0.5)
        };

        let mut enhanced = session.process_frame(&frame_buf, Some(&depth_plane))?;
        // On the very first frame, evaluate twice so temporal accumulator initializes cleanly.
        if frame_idx == 1 {
            enhanced = session.process_frame(&frame_buf, Some(&depth_plane))?;
        }

        let (_, _, upscaled) = upscale::upscale_image(
            upscaler_model,
            info.width,
            info.height,
            &enhanced,
            upscale_mode,
            |_, _| {},
        )?;

        let graded = apply_grade(&upscaled, grade);
        enc_in
            .write_all(&graded)
            .map_err(|e| format!("ffmpeg write failed: {e}"))?;
    }

    drop(enc_in);
    let dec_status = decoder
        .wait()
        .map_err(|e| format!("decoder wait failed: {e}"))?;
    let enc_status = encoder
        .wait()
        .map_err(|e| format!("encoder wait failed: {e}"))?;

    if !dec_status.success() {
        return Err("ffmpeg decoder exited with an error".to_string());
    }
    if !enc_status.success() {
        return Err("ffmpeg encoder exited with an error".to_string());
    }
    Ok(frame_idx)
}
