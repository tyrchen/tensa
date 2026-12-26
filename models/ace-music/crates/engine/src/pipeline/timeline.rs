//! Absolute music-token, latent, and 48 kHz PCM streaming timeline scheduler (`clade:DES-438`).
//!
//! Matches upstream `acemusic/timeline.py` verbatim:
//! - Window 0 = `256` frames (`10.24 s`) for fast TTFA in streamed mode (or `768` if fixed)
//! - Subsequent windows = `[prev - 256, prev + 512)` (`768` frames = `30.72 s`), `240` locked +
//!   `16` redo transition frames
//! - Exact linear PCM crossfade (`linspace(0, 1, fade)`) across the acoustic overlap seam.

use crate::{
    core::{CONTEXT_FRAMES, DEFAULT_REDO_FRAMES, HOP_FRAMES, SAMPLES_PER_FRAME, WINDOW_FRAMES},
    decoder::StereoPcm,
    dit::DIT_LATENT_CHANNELS,
    pipeline::error::{PipelineError, PipelineResult},
};

/// Trailing codec padding samples trimmed from each decoded window (`480` = 1 STFT hop).
pub const CODEC_TAIL_SAMPLES: usize = 480;

/// One scheduled `DiT` denoising window in absolute music-token frame coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// Inclusive start frame index.
    pub start: usize,
    /// Exclusive end frame index.
    pub end: usize,
    /// Leading overlap frame count copied from prior latents (`0` on window 0, `256` thereafter).
    pub overlap: usize,
    /// Transition frames linearly blended at the tail of overlap (`16` default).
    pub redo: usize,
    /// Whether this window reaches the final end-of-song frame.
    pub is_final: bool,
}

impl Window {
    /// Total latent frames in this window (`end - start`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Whether this window has zero frames.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Locked prefix frame count (`overlap - redo`, normally `240`).
    #[must_use]
    pub const fn locked(&self) -> usize {
        self.overlap.saturating_sub(self.redo)
    }

    /// Absolute 48 kHz sample boundary safe to publish immediately before the next window arrives.
    #[must_use]
    pub const fn stable_pcm_end(&self) -> usize {
        let stable_frames = if self.is_final {
            self.end
        } else {
            self.end.saturating_sub(CONTEXT_FRAMES)
        };
        stable_frames.saturating_mul(SAMPLES_PER_FRAME)
    }
}

/// Stateful streaming timeline tracking committed stereo PCM, editable overlap tail, and
/// accumulated `128`-channel audio latents.
#[derive(Debug, Clone)]
pub struct Timeline {
    redo_frames: usize,
    fixed_window: bool,
    latents: Vec<f32>,
    latent_frames: usize,
    committed_samples: usize,
    pending_left: Vec<f32>,
    pending_right: Vec<f32>,
}

impl Timeline {
    /// Creates a new timeline with `redo_frames` (`12`, `16`, or `32`; default `16`).
    ///
    /// # Errors
    /// Returns [`PipelineError::Timeline`] if `redo_frames` is not one of `12`, `16`, or `32`.
    pub fn new(redo_frames: usize, fixed_window: bool) -> PipelineResult<Self> {
        if !matches!(redo_frames, 12 | 16 | 32) {
            return Err(PipelineError::Timeline(format!(
                "redo_frames must be 12, 16, or 32; got {redo_frames}"
            )));
        }
        Ok(Self {
            redo_frames,
            fixed_window,
            latents: Vec::new(),
            latent_frames: 0,
            committed_samples: 0,
            pending_left: Vec::new(),
            pending_right: Vec::new(),
        })
    }

    /// Creates a standard streaming timeline (`redo_frames = 16`, fast 256-frame first window).
    #[must_use]
    pub fn streaming_default() -> Self {
        Self {
            redo_frames: DEFAULT_REDO_FRAMES,
            fixed_window: false,
            latents: Vec::new(),
            latent_frames: 0,
            committed_samples: 0,
            pending_left: Vec::new(),
            pending_right: Vec::new(),
        }
    }

    /// Total latent frames accepted so far.
    #[must_use]
    pub const fn latent_frames(&self) -> usize {
        self.latent_frames
    }

    /// Total stereo PCM samples committed to downstream consumers so far.
    #[must_use]
    pub const fn committed_samples(&self) -> usize {
        self.committed_samples
    }

    /// Computes the next ready [`Window`] given `available_tokens` and whether the LM stream is
    /// `closed` (EOS reached).
    #[must_use]
    pub fn next_window(&self, available_tokens: usize, closed: bool) -> Option<Window> {
        let previous = self.latent_frames;
        if available_tokens <= previous {
            return None;
        }
        let overlap = previous.min(CONTEXT_FRAMES);
        let target = if self.fixed_window {
            previous
                .saturating_sub(overlap)
                .saturating_add(WINDOW_FRAMES)
        } else if previous > 0 {
            previous.saturating_add(HOP_FRAMES)
        } else {
            CONTEXT_FRAMES
        };
        if !closed && available_tokens < target {
            return None;
        }
        let end = available_tokens.min(target);
        let redo = overlap.min(self.redo_frames);
        Some(Window {
            start: previous.saturating_sub(overlap),
            end,
            overlap,
            redo,
            is_final: closed && end == available_tokens,
        })
    }

    /// Copies the reference overlap latents `[window.overlap * 128]` required by `DiT`
    /// continuation.
    #[must_use]
    pub fn reference(&self, window: Window) -> Vec<f32> {
        if window.overlap == 0 {
            return Vec::new();
        }
        let begin = window.start.saturating_mul(DIT_LATENT_CHANNELS);
        let end = (window.start + window.overlap).saturating_mul(DIT_LATENT_CHANNELS);
        self.latents
            .get(begin..end)
            .map_or_default(ToOwned::to_owned)
    }

    /// Accepts a denoised latent window `[window.len() * 128]` and its decoded stereo PCM, applies
    /// exact linear crossfade across the editable overlap seam, and returns `(sample_offset,
    /// newly_committed_pcm)`.
    ///
    /// # Errors
    /// Returns [`PipelineError::Timeline`] on stale window, invalid shape, non-finite values, or
    /// modified locked prefix latents.
    #[allow(clippy::too_many_lines)]
    pub fn accept(
        &mut self,
        window: Window,
        latent: &[f32],
        pcm: &StereoPcm,
        pcm_start: usize,
        codec_tail: usize,
    ) -> PipelineResult<(usize, StereoPcm)> {
        if self.latent_frames != window.start.saturating_add(window.overlap) {
            return Err(PipelineError::Timeline(format!(
                "stale DiT window: timeline has {} frames, window expects {}",
                self.latent_frames,
                window.start.saturating_add(window.overlap)
            )));
        }
        let length = window.len();
        let expected_latent = length.saturating_mul(DIT_LATENT_CHANNELS);
        if latent.len() != expected_latent {
            return Err(PipelineError::Timeline(format!(
                "latent len {} != expected {expected_latent}",
                latent.len()
            )));
        }
        if codec_tail != 0 && codec_tail != CODEC_TAIL_SAMPLES {
            return Err(PipelineError::Timeline(format!(
                "invalid codec_tail {codec_tail} (expected 0 or {CODEC_TAIL_SAMPLES})"
            )));
        }
        let expected_samples = length
            .saturating_mul(SAMPLES_PER_FRAME)
            .saturating_sub(codec_tail);
        if pcm_start > expected_samples
            || pcm.left.len() != expected_samples.saturating_sub(pcm_start)
            || pcm.right.len() != pcm.left.len()
        {
            return Err(PipelineError::Timeline(format!(
                "invalid PCM range: pcm_len=({}, {}), expected {} (pcm_start={pcm_start})",
                pcm.left.len(),
                pcm.right.len(),
                expected_samples.saturating_sub(pcm_start)
            )));
        }
        if latent.iter().any(|v| !v.is_finite())
            || pcm.left.iter().any(|v| !v.is_finite())
            || pcm.right.iter().any(|v| !v.is_finite())
        {
            return Err(PipelineError::Timeline(
                "non-finite latent or PCM sample".to_owned(),
            ));
        }

        // Verify locked prefix invariance (`clade:RES-186` §4.3).
        let locked_elems = window.locked().saturating_mul(DIT_LATENT_CHANNELS);
        if locked_elems > 0 {
            let ref_start = window.start.saturating_mul(DIT_LATENT_CHANNELS);
            let ref_slice = self
                .latents
                .get(ref_start..ref_start + locked_elems)
                .ok_or_else(|| PipelineError::Timeline("missing reference prefix".to_owned()))?;
            let got_slice = latent
                .get(..locked_elems)
                .ok_or_else(|| PipelineError::Timeline("latent shorter than locked".to_owned()))?;
            if ref_slice
                .iter()
                .zip(got_slice.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(PipelineError::Timeline(
                    "locked prefix latents were modified".to_owned(),
                ));
            }
        }

        let base_sample = window
            .start
            .saturating_mul(SAMPLES_PER_FRAME)
            .saturating_add(pcm_start);
        if self.committed_samples < base_sample {
            return Err(PipelineError::Timeline(format!(
                "decoded window starts at sample {base_sample} past committed {}",
                self.committed_samples
            )));
        }
        let offset = self.committed_samples - base_sample;
        if offset > pcm.left.len() {
            return Err(PipelineError::Timeline(format!(
                "decoded window length {} does not cover offset {offset}",
                pcm.left.len()
            )));
        }

        let mut cont_l = pcm
            .left
            .get(offset..)
            .ok_or_else(|| PipelineError::Timeline("left slice out of range".to_owned()))?
            .to_vec();
        let mut cont_r = pcm
            .right
            .get(offset..)
            .ok_or_else(|| PipelineError::Timeline("right slice out of range".to_owned()))?
            .to_vec();

        // Linear crossfade across the editable overlap seam (`np.linspace(0, 1, fade)`).
        let fade = self.pending_left.len().min(cont_l.len());
        if fade > 0 {
            #[allow(clippy::cast_precision_loss)]
            let denom = if fade > 1 { (fade - 1) as f32 } else { 1.0f32 };
            for i in 0..fade {
                #[allow(clippy::cast_precision_loss)]
                let w = if fade == 1 { 0.0 } else { (i as f32) / denom };
                let inv_w = 1.0 - w;
                if let (Some(cl), Some(&pl), Some(cr), Some(&pr)) = (
                    cont_l.get_mut(i),
                    self.pending_left.get(i),
                    cont_r.get_mut(i),
                    self.pending_right.get(i),
                ) {
                    *cl = inv_w * pl + w * *cl;
                    *cr = inv_w * pr + w * *cr;
                }
            }
        }

        let stable_end = window.stable_pcm_end();
        let count = cont_l
            .len()
            .min(stable_end.saturating_sub(self.committed_samples));
        let begin = self.committed_samples;
        self.committed_samples = self.committed_samples.saturating_add(count);

        let next_pending_l = cont_l.split_off(count);
        let next_pending_r = cont_r.split_off(count);
        self.pending_left = next_pending_l;
        self.pending_right = next_pending_r;

        // Replace latents from `window.start` onward.
        self.latents
            .truncate(window.start.saturating_mul(DIT_LATENT_CHANNELS));
        self.latents.extend_from_slice(latent);
        self.latent_frames = window.end;

        Ok((
            begin,
            StereoPcm {
                left: cont_l,
                right: cont_r,
            },
        ))
    }

    /// Releases any remaining pending PCM tail when EOS lands cleanly on an already-rendered
    /// window.
    #[must_use]
    pub fn finish(&mut self) -> (usize, StereoPcm) {
        let begin = self.committed_samples;
        let left = std::mem::take(&mut self.pending_left);
        let right = std::mem::take(&mut self.pending_right);
        self.committed_samples = self.committed_samples.saturating_add(left.len());
        (begin, StereoPcm { left, right })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_schedule_fast_first_window_and_crossfade_streaming_seams() -> PipelineResult<()>
    {
        let mut tl = Timeline::streaming_default();

        // Not enough tokens yet for 256-frame window 0 while open
        assert!(tl.next_window(128, false).is_none());

        // Window 0: [0, 256), overlap=0, redo=0, not final
        let w0 = tl
            .next_window(256, false)
            .ok_or_else(|| PipelineError::Timeline("expected w0".to_owned()))?;
        assert_eq!(w0.start, 0);
        assert_eq!(w0.end, 256);
        assert_eq!(w0.overlap, 0);
        assert_eq!(w0.redo, 0);
        assert!(!w0.is_final);

        let lat0 = vec![1.0f32; w0.len() * DIT_LATENT_CHANNELS];
        let n0 = w0.len() * SAMPLES_PER_FRAME;
        let pcm0 = StereoPcm {
            left: vec![0.25f32; n0],
            right: vec![-0.25f32; n0],
        };
        let (off0, pub0) = tl.accept(w0, &lat0, &pcm0, 0, 0)?;
        assert_eq!(off0, 0);
        // Window 0 holds all 256 frames as editable overlap until window 1 arrives.
        assert_eq!(pub0.left.len(), 0);
        assert_eq!(tl.latent_frames(), 256);

        // Window 1: [0, 768), overlap=256, redo=16, locked=240, not final
        let w1 = tl
            .next_window(768, false)
            .ok_or_else(|| PipelineError::Timeline("expected w1".to_owned()))?;
        assert_eq!(w1.start, 0);
        assert_eq!(w1.end, 768);
        assert_eq!(w1.overlap, 256);
        assert_eq!(w1.redo, 16);
        assert_eq!(w1.locked(), 240);

        let mut lat1 = vec![2.0f32; w1.len() * DIT_LATENT_CHANNELS];
        let ref1 = tl.reference(w1);
        let locked_elems = w1.locked() * DIT_LATENT_CHANNELS;
        if let (Some(dst), Some(src)) = (lat1.get_mut(..locked_elems), ref1.get(..locked_elems)) {
            dst.copy_from_slice(src);
        }
        let n1 = w1.len() * SAMPLES_PER_FRAME;
        let pcm1 = StereoPcm {
            left: vec![0.75f32; n1],
            right: vec![0.75f32; n1],
        };
        let (off1, pub1) = tl.accept(w1, &lat1, &pcm1, 0, 0)?;
        assert_eq!(off1, 0);
        assert_eq!(pub1.left.len(), 512 * SAMPLES_PER_FRAME);
        // Verify exact linear crossfade ramp across the 256-frame overlap seam:
        // sample 0 -> 0.25 (old pending), end of fade -> 0.75 (new continuation).
        let fade_len = 256 * SAMPLES_PER_FRAME;
        assert!(pub1.left.first().is_some_and(|&v| (v - 0.25).abs() < 1e-6));
        assert!(
            pub1.left
                .get(fade_len / 2)
                .is_some_and(|&v| (v - 0.5).abs() < 1e-4)
        );
        assert!(
            pub1.left
                .get(fade_len - 1)
                .is_some_and(|&v| (v - 0.75).abs() < 1e-6)
        );

        // Final window: [512, 900), closed=true -> publishes all remaining audio cleanly.
        let w2 = tl
            .next_window(900, true)
            .ok_or_else(|| PipelineError::Timeline("expected w2".to_owned()))?;
        assert_eq!(w2.start, 512);
        assert_eq!(w2.end, 900);
        assert!(w2.is_final);
        let mut lat2 = vec![3.0f32; w2.len() * DIT_LATENT_CHANNELS];
        let ref2 = tl.reference(w2);
        if let (Some(dst), Some(src)) = (lat2.get_mut(..locked_elems), ref2.get(..locked_elems)) {
            dst.copy_from_slice(src);
        }
        let n2 = w2.len() * SAMPLES_PER_FRAME;
        let pcm2 = StereoPcm {
            left: vec![0.5f32; n2],
            right: vec![0.5f32; n2],
        };
        let (off2, pub2) = tl.accept(w2, &lat2, &pcm2, 0, 0)?;
        assert_eq!(off2, 512 * SAMPLES_PER_FRAME);
        assert_eq!(pub2.left.len(), (900 - 512) * SAMPLES_PER_FRAME);
        assert_eq!(tl.committed_samples(), 900 * SAMPLES_PER_FRAME);
        Ok(())
    }

    #[test]
    fn test_should_reject_tampered_locked_prefix() -> PipelineResult<()> {
        let mut tl = Timeline::streaming_default();
        let w0 = tl
            .next_window(256, false)
            .ok_or_else(|| PipelineError::Timeline("expected w0".to_owned()))?;
        let lat0 = vec![1.0f32; w0.len() * DIT_LATENT_CHANNELS];
        let pcm0 = StereoPcm {
            left: vec![0.0; w0.len() * SAMPLES_PER_FRAME],
            right: vec![0.0; w0.len() * SAMPLES_PER_FRAME],
        };
        let _ = tl.accept(w0, &lat0, &pcm0, 0, 0)?;

        let w1 = tl
            .next_window(768, false)
            .ok_or_else(|| PipelineError::Timeline("expected w1".to_owned()))?;
        // Deliberately wrong locked prefix (2.0 instead of 1.0)
        let bad_lat1 = vec![2.0f32; w1.len() * DIT_LATENT_CHANNELS];
        let pcm1 = StereoPcm {
            left: vec![0.0; w1.len() * SAMPLES_PER_FRAME],
            right: vec![0.0; w1.len() * SAMPLES_PER_FRAME],
        };
        let res = tl.accept(w1, &bad_lat1, &pcm1, 0, 0);
        assert!(matches!(res, Err(PipelineError::Timeline(_))));
        Ok(())
    }
}
