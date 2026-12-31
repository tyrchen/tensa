//! Incremental H.264 MP4 & Fragmented MP4 (`fMP4`) muxer for streaming playback
//! (`clade:DES-578` §6).
//!
//! Guarantees zero zombie `ffmpeg` processes via [`Drop`] cleanup and zero stderr pipe deadlocks
//! via a bounded background stderr drainer thread.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    io::{Read as _, Write as _},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, SyncSender},
    thread::{self, JoinHandle},
};

use crate::{
    core::error::{MovieRollError, Result},
    vae::RgbFrame,
};

/// Maximum stderr bytes captured from `ffmpeg` for error diagnostics (`64 KiB`).
const MAX_STDERR_BYTES: usize = 64 * 1024;

/// MP4 container packaging strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuxMode {
    /// Standard `+faststart` MP4 (optimal once all chunks have finished).
    FastStartMp4,
    /// Fragmented MP4 (`frag_keyframe+empty_moov+default_base_moof`) playable while chunks
    /// are still streaming out of MovieRoll.
    FragmentedMp4,
}

/// Incremental piped `ffmpeg` muxer accepting decoded [`RgbFrame`] chunks as they arrive.
///
/// Frame writes run asynchronously on a dedicated background writer thread (bounded channel) so
/// H.264 encoding overlaps with the next GPU DiT/VAE round instead of stalling the pipeline.
/// Dropping this handle before [`Self::finish`] closes stdin, terminates `ffmpeg`, and reaps the
/// child process so errors or cooperative cancellations never leak zombie processes.
#[derive(Debug)]
pub struct StreamingMp4Muxer {
    width: usize,
    height: usize,
    child: Child,
    tx: Option<SyncSender<Vec<RgbFrame>>>,
    writer_thread: Option<JoinHandle<Result<()>>>,
    stderr_thread: Option<JoinHandle<String>>,
    frames_written: usize,
    finished: bool,
}

impl StreamingMp4Muxer {
    /// Spawns an incremental H.264 muxer writing to `output_mp4`.
    ///
    /// Uses Apple Silicon `h264_videotoolbox` on macOS when available and `libx264` elsewhere.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`], [`MovieRollError::Io`], or
    /// [`MovieRollError::Invariant`] if parameters are invalid or `ffmpeg` cannot start.
    pub fn start(
        output_mp4: &Path,
        width: usize,
        height: usize,
        fps: f32,
        mode: MuxMode,
    ) -> Result<Self> {
        if width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 {
            return Err(MovieRollError::InvalidConfig(format!(
                "muxer requires positive width/height and finite fps > 0 (got {width}x{height} @ \
                 {fps})"
            )));
        }
        if let Some(parent) = output_mp4.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| MovieRollError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let use_vt = cfg!(target_os = "macos") && probe_videotoolbox_available();
        let mut child = spawn_ffmpeg(output_mp4, width, height, fps, mode, use_vt)?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| MovieRollError::Invariant("ffmpeg stdin missing".to_owned()))?;
        let (tx, rx) = mpsc::sync_channel::<Vec<RgbFrame>>(4);
        let writer_thread = thread::spawn(move || -> Result<()> {
            while let Ok(frames) = rx.recv() {
                for frame in frames {
                    stdin.write_all(&frame.rgb).map_err(|e| {
                        MovieRollError::Invariant(format!(
                            "failed writing RGB frame to ffmpeg: {e}"
                        ))
                    })?;
                }
                stdin.flush().map_err(|e| {
                    MovieRollError::Invariant(format!("failed flushing ffmpeg stdin: {e}"))
                })?;
            }
            Ok(())
        });
        let stderr_thread = child.stderr.take().map(|mut pipe| {
            thread::spawn(move || {
                let mut captured = Vec::new();
                let mut chunk = [0u8; 4096];
                while let Ok(n) = pipe.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    let remaining = MAX_STDERR_BYTES.saturating_sub(captured.len());
                    if remaining > 0 {
                        let take = n.min(remaining);
                        if let Some(slice) = chunk.get(..take) {
                            captured.extend_from_slice(slice);
                        }
                    }
                }
                String::from_utf8_lossy(&captured).into_owned()
            })
        });
        Ok(Self {
            width,
            height,
            child,
            tx: Some(tx),
            writer_thread: Some(writer_thread),
            stderr_thread,
            frames_written: 0,
            finished: false,
        })
    }

    /// Queues one decoded chunk of RGB24 frames into the asynchronous `ffmpeg` writer.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on frame dimension mismatch or closed writer channel.
    pub fn push_frames(&mut self, frames: &[RgbFrame]) -> Result<()> {
        self.push_frames_owned(frames.to_vec())
    }

    /// Zero-copy variant of [`Self::push_frames`] moving `frames` directly to the async writer.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on frame dimension mismatch or closed writer channel.
    pub fn push_frames_owned(&mut self, frames: Vec<RgbFrame>) -> Result<()> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("muxer already finalized".to_owned()))?;
        for frame in &frames {
            if frame.width != self.width || frame.height != self.height {
                return Err(MovieRollError::Invariant(format!(
                    "muxer expected {}x{} frame, got {}x{}",
                    self.width, self.height, frame.width, frame.height
                )));
            }
        }
        let n = frames.len();
        tx.send(frames).map_err(|e| {
            MovieRollError::Invariant(format!("failed queuing RGB frames to ffmpeg writer: {e}"))
        })?;
        self.frames_written += n;
        Ok(())
    }

    /// Number of video frames pushed so far.
    #[must_use]
    pub const fn frames_written(&self) -> usize {
        self.frames_written
    }

    /// Closes the pipe and waits for `ffmpeg` to finalize the container cleanly.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if writing fails or `ffmpeg` exits non-zero.
    pub fn finish(mut self) -> Result<usize> {
        drop(self.tx.take());
        let write_res = self
            .writer_thread
            .take()
            .map_or(Ok(()), |h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(MovieRollError::Invariant(
                    "ffmpeg writer thread panicked".to_owned(),
                )),
            });
        let status = self
            .child
            .wait()
            .map_err(|e| MovieRollError::Invariant(format!("ffmpeg wait failed: {e}")))?;
        self.finished = true;
        let stderr = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        write_res?;
        if !status.success() {
            return Err(MovieRollError::Invariant(format!(
                "ffmpeg muxing failed ({status}): {stderr}"
            )));
        }
        Ok(self.frames_written)
    }
}

impl Drop for StreamingMp4Muxer {
    fn drop(&mut self) {
        if !self.finished {
            drop(self.tx.take());
            let _ = self.child.kill();
            let _ = self.child.wait();
            if let Some(handle) = self.writer_thread.take() {
                let _ = handle.join();
            }
            if let Some(handle) = self.stderr_thread.take() {
                let _ = handle.join();
            }
            self.finished = true;
        }
    }
}

fn probe_videotoolbox_available() -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-encoders"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .is_ok_and(|o| {
            o.status.success() && String::from_utf8_lossy(&o.stdout).contains("h264_videotoolbox")
        })
}

fn spawn_ffmpeg(
    output_mp4: &Path,
    width: usize,
    height: usize,
    fps: f32,
    mode: MuxMode,
    use_videotoolbox: bool,
) -> Result<Child> {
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
        cmd.args([
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
        ]);
    }
    let movflags = match mode {
        MuxMode::FastStartMp4 => "+faststart",
        MuxMode::FragmentedMp4 => "frag_keyframe+empty_moov+default_base_moof",
    };
    cmd.args(["-pix_fmt", "yuv420p", "-movflags", movflags])
        .arg(output_mp4)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    cmd.spawn().map_err(|e| {
        MovieRollError::Invariant(format!("failed to spawn ffmpeg ({use_videotoolbox}): {e}"))
    })
}
