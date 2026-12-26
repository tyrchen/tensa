//! Hardware-accelerated VideoToolbox / FFmpeg H.264 MP4 muxer for Wan 2.2 video frames.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    io::Write as _,
    path::Path,
    process::{Command, Stdio},
};

use crate::core::{Result, RgbFrame, WanError};

/// Encodes a sequence of equal-sized RGB24 [`RgbFrame`]s into a browser-compatible H.264 MP4
/// (`yuv420p`, `+faststart`).
///
/// Uses Apple Silicon's hardware `h264_videotoolbox` on macOS with automatic fallback to
/// `libx264`, and `libx264` on Linux / CUDA hosts.
///
/// # Errors
/// Returns [`WanError::Muxer`] if `frames` is empty or `ffmpeg` fails.
pub fn mux_rgb_frames_to_mp4(output_mp4: &Path, frames: &[RgbFrame], fps: f32) -> Result<()> {
    let first = frames
        .first()
        .ok_or_else(|| WanError::Muxer("cannot mux zero video frames".to_owned()))?;
    let width = first.width;
    let height = first.height;

    if let Some(parent) = output_mp4.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    if cfg!(target_os = "macos") {
        run_ffmpeg(output_mp4, frames, width, height, fps, true)
            .or_else(|_| run_ffmpeg(output_mp4, frames, width, height, fps, false))
    } else {
        run_ffmpeg(output_mp4, frames, width, height, fps, false)
    }
}

fn run_ffmpeg(
    output_mp4: &Path,
    frames: &[RgbFrame],
    width: usize,
    height: usize,
    fps: f32,
    use_videotoolbox: bool,
) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &format!("{fps:.3}"),
        "-i",
        "pipe:0",
    ]);

    if use_videotoolbox {
        cmd.args(["-c:v", "h264_videotoolbox", "-q:v", "65"]);
    } else {
        cmd.args(["-c:v", "libx264", "-crf", "18", "-preset", "fast"]);
    }

    cmd.args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        .arg(output_mp4)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| WanError::Muxer(format!("failed to spawn ffmpeg: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        for frame in frames {
            stdin.write_all(&frame.rgb).map_err(|e| {
                WanError::Muxer(format!("failed writing RGB24 frame to ffmpeg: {e}"))
            })?;
        }
    }

    let out = child
        .wait_with_output()
        .map_err(|e| WanError::Muxer(format!("ffmpeg wait failed: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(WanError::Muxer(format!("ffmpeg failed: {stderr}")));
    }
    Ok(())
}
