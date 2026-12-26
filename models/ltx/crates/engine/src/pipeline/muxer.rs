//! WAV writer and hardware-accelerated VideoToolbox / FFmpeg MP4 muxer.

#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
use std::{
    fs::File,
    io::Write as _,
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
};

use crate::{
    pipeline::PipelineError,
    vae::{AudioOutput, DecodedVideoFrames},
};

/// Streaming hardware-accelerated MP4 muxer (`clade:DES-421` P2.3) that pipes RGB24 frame
/// chunks directly into Apple Silicon `h264_videotoolbox` (via `ffmpeg`) while the Video VAE
/// decodes subsequent temporal windows.
pub struct StreamingMp4Muxer {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    wav_tmp: Option<PathBuf>,
}

impl std::fmt::Debug for StreamingMp4Muxer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingMp4Muxer")
            .field("active", &self.child.is_some())
            .field("has_audio", &self.wav_tmp.is_some())
            .finish()
    }
}

impl StreamingMp4Muxer {
    /// Starts a streaming `ffmpeg` encoder (`h264_videotoolbox`) targeting `output_mp4`.
    ///
    /// # Errors
    /// Returns [`PipelineError::Muxer`] or [`PipelineError::Io`] if WAV creation or `ffmpeg` spawn
    /// fails.
    pub fn start(
        output_mp4: &Path,
        width: usize,
        height: usize,
        fps: f32,
        audio: Option<&AudioOutput>,
    ) -> Result<Self, PipelineError> {
        let wav_tmp = audio
            .map(|a| -> Result<_, PipelineError> {
                let wav_path = output_mp4.with_extension("tmp.wav");
                write_wav_stereo_16bit(&wav_path, a)?;
                Ok(wav_path)
            })
            .transpose()?;

        let use_videotoolbox = cfg!(target_os = "macos");
        let mut child = spawn_ffmpeg(
            output_mp4,
            width,
            height,
            wav_tmp.as_deref(),
            fps,
            use_videotoolbox,
        )?;
        let stdin = child.stdin.take();
        Ok(Self {
            child: Some(child),
            stdin,
            wav_tmp,
        })
    }

    /// Writes a contiguous slice of RGB24 pixel frame bytes to the running `ffmpeg` encoder.
    ///
    /// # Errors
    /// Returns [`PipelineError::Muxer`] if writing to the encoder pipe fails.
    pub fn write_rgb24(&mut self, rgb24: &[u8]) -> Result<(), PipelineError> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| PipelineError::Muxer("ffmpeg stdin already closed".to_owned()))?;
        stdin.write_all(rgb24).map_err(|e| {
            PipelineError::Muxer(format!("failed writing video frames to ffmpeg: {e}"))
        })
    }

    /// Closes the frame stream, waits for `ffmpeg` to finalize `+faststart`, and removes any temp
    /// WAV.
    ///
    /// # Errors
    /// Returns [`PipelineError::Muxer`] if `ffmpeg` exits with a non-zero status.
    pub fn finish(mut self) -> Result<(), PipelineError> {
        drop(self.stdin.take());
        let child = self
            .child
            .take()
            .ok_or_else(|| PipelineError::Muxer("ffmpeg process already finished".to_owned()))?;
        let out = child
            .wait_with_output()
            .map_err(|e| PipelineError::Muxer(format!("ffmpeg wait failed: {e}")))?;
        if let Some(wav_path) = self.wav_tmp.take() {
            let _ = std::fs::remove_file(wav_path);
        }
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(PipelineError::Muxer(format!("ffmpeg failed: {stderr}")));
        }
        Ok(())
    }
}

impl Drop for StreamingMp4Muxer {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(wav_path) = self.wav_tmp.take() {
            let _ = std::fs::remove_file(wav_path);
        }
    }
}

/// Writes interleaved stereo FP32 PCM samples as a standard 16-bit PCM WAV file.
///
/// # Errors
/// Returns [`PipelineError::Io`] on write failure.
pub fn write_wav_stereo_16bit(path: &Path, audio: &AudioOutput) -> Result<(), PipelineError> {
    let mut f = File::create(path)?;
    let num_samples = audio.interleaved_pcm.len();
    let data_bytes = u32::try_from(num_samples * 2).unwrap_or(u32::MAX);
    let byte_rate = audio.sample_rate * u32::from(audio.channels) * 2;
    let block_align = audio.channels * 2;

    f.write_all(b"RIFF")?;
    f.write_all(&(36u32.saturating_add(data_bytes)).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&audio.channels.to_le_bytes())?;
    f.write_all(&audio.sample_rate.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;

    let mut pcm_bytes = Vec::with_capacity(num_samples * 2);
    for &s in &audio.interleaved_pcm {
        #[allow(clippy::cast_possible_truncation)]
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        pcm_bytes.extend_from_slice(&q.to_le_bytes());
    }
    f.write_all(&pcm_bytes)?;
    Ok(())
}

/// Encodes RGB24 frames (and optional 48 kHz stereo audio) into a browser-ready MP4 file.
/// Uses Apple Silicon's hardware `h264_videotoolbox` Media Engine first, falling back to `libx264`.
///
/// # Errors
/// Returns [`PipelineError::Muxer`] if `ffmpeg` is missing or fails.
pub fn mux_mp4(
    output_mp4: &Path,
    frames: &DecodedVideoFrames,
    audio: Option<&AudioOutput>,
    fps: f32,
) -> Result<(), PipelineError> {
    let wav_tmp = audio
        .map(|a| -> Result<_, PipelineError> {
            let wav_path = output_mp4.with_extension("tmp.wav");
            write_wav_stereo_16bit(&wav_path, a)?;
            Ok(wav_path)
        })
        .transpose()?;

    // Try Apple Silicon hardware Media Engine (`h264_videotoolbox`) first; fallback to `libx264`.
    let res = run_ffmpeg(output_mp4, frames, wav_tmp.as_deref(), fps, true)
        .or_else(|_| run_ffmpeg(output_mp4, frames, wav_tmp.as_deref(), fps, false));

    if let Some(wav_path) = wav_tmp {
        let _ = std::fs::remove_file(wav_path);
    }
    res
}

fn spawn_ffmpeg(
    output_mp4: &Path,
    width: usize,
    height: usize,
    wav_path: Option<&Path>,
    fps: f32,
    use_videotoolbox: bool,
) -> Result<Child, PipelineError> {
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

    if let Some(wp) = wav_path {
        cmd.arg("-i").arg(wp);
    }

    if use_videotoolbox {
        cmd.args(["-c:v", "h264_videotoolbox", "-q:v", "65"]);
    } else {
        cmd.args(["-c:v", "libx264", "-crf", "18", "-preset", "fast"]);
    }

    cmd.args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"]);
    if wav_path.is_some() {
        cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
    }
    cmd.arg(output_mp4)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    cmd.spawn()
        .map_err(|e| PipelineError::Muxer(format!("failed to spawn ffmpeg: {e}")))
}

fn run_ffmpeg(
    output_mp4: &Path,
    frames: &DecodedVideoFrames,
    wav_path: Option<&Path>,
    fps: f32,
    use_videotoolbox: bool,
) -> Result<(), PipelineError> {
    let mut child = spawn_ffmpeg(
        output_mp4,
        frames.width,
        frames.height,
        wav_path,
        fps,
        use_videotoolbox,
    )?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&frames.rgb24).map_err(|e| {
            PipelineError::Muxer(format!("failed writing video frames to ffmpeg: {e}"))
        })?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| PipelineError::Muxer(format!("ffmpeg wait failed: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(PipelineError::Muxer(format!("ffmpeg failed: {stderr}")));
    }
    Ok(())
}
