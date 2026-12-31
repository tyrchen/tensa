//! Temporal streaming state (`ConvTCache` and `AttentionTCache`) for HunyuanVideo-1.5's
//! 16x16x4 32-channel Causal 3D VAE (`movieroll/models/autoencoders/streaming_vae.py`,
//! `clade:DES-578` §5).

#[cfg(any(target_os = "macos", feature = "cuda"))]
use std::sync::Arc;

#[cfg(any(target_os = "macos", feature = "cuda"))]
use crate::gpu::SharedBuffer;

/// Default exact bottleneck attention frame budget (`32` latent frames = 8 seconds @ 16 fps).
///
/// Beyond this budget, [`AttentionTCache`] slides its causal window so 30s–60s streaming decodes
/// maintain constant bottleneck latency and bounded attention scratch VRAM.
pub const DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES: usize = 32;

/// Last `kernel_t - 1` input frames cached for one streaming `CausalConv3d` layer.
#[derive(Debug, Clone, Default)]
pub struct ConvTCache {
    /// Cached temporal tail in `[T_hist, H, W, C]` row-major layout.
    pub frames: Vec<f32>,
    /// Number of cached temporal frames (`<= kernel_t - 1`).
    pub num_frames: usize,
}

impl ConvTCache {
    /// Updates the cache with the trailing `keep_frames` frames of `chunk` (`[T, H, W, C]`).
    pub fn update(
        &mut self,
        chunk: &[f32],
        chunk_frames: usize,
        elems_per_frame: usize,
        keep_frames: usize,
    ) {
        if keep_frames == 0 || chunk_frames == 0 || elems_per_frame == 0 {
            return;
        }
        let take = chunk_frames.min(keep_frames);
        let tail_start = (chunk_frames - take) * elems_per_frame;
        if let Some(tail) = chunk.get(tail_start..) {
            if take == keep_frames || self.num_frames == 0 {
                self.frames.clear();
                self.frames.extend_from_slice(tail);
                self.num_frames = take;
            } else {
                let keep_old = keep_frames.saturating_sub(take).min(self.num_frames);
                let old_start = (self.num_frames - keep_old) * elems_per_frame;
                let mut merged = Vec::with_capacity((keep_old + take) * elems_per_frame);
                if let Some(old_tail) = self.frames.get(old_start..) {
                    merged.extend_from_slice(old_tail);
                }
                merged.extend_from_slice(tail);
                self.frames = merged;
                self.num_frames = keep_old + take;
            }
        }
    }

    /// Clears cached history frames.
    pub fn clear(&mut self) {
        self.frames.clear();
        self.num_frames = 0;
    }
}

/// Projected K/V history of the VAE bottleneck `AttnBlock`.
#[derive(Debug, Clone)]
pub struct AttentionTCache {
    /// Maximum latent frames retained before sliding-window eviction.
    pub max_frames: usize,
    /// Number of latent frames currently stored.
    pub num_frames: usize,
    /// Spatial-temporal elements per latent frame (`H * W * C`).
    pub elems_per_frame: usize,
    /// Flattened cached keys (`[num_frames, H * W * C]`).
    pub key: Vec<f32>,
    /// Flattened cached values (`[num_frames, H * W * C]`).
    pub value: Vec<f32>,
}

impl Default for AttentionTCache {
    fn default() -> Self {
        Self::new(DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES)
    }
}

impl AttentionTCache {
    /// Creates an empty attention cache with `max_frames` retention capacity.
    #[must_use]
    pub const fn new(max_frames: usize) -> Self {
        Self {
            max_frames,
            num_frames: 0,
            elems_per_frame: 0,
            key: Vec::new(),
            value: Vec::new(),
        }
    }

    /// Appends `(k, v)` for `frames` new latent frames and trims to `max_frames` if exceeded.
    pub fn append(&mut self, k: &[f32], v: &[f32], frames: usize, elems_per_frame: usize) {
        if frames == 0 || elems_per_frame == 0 {
            return;
        }
        self.elems_per_frame = elems_per_frame;
        self.key.extend_from_slice(k);
        self.value.extend_from_slice(v);
        self.num_frames += frames;

        if self.max_frames > 0 && self.num_frames > self.max_frames {
            let drop_frames = self.num_frames - self.max_frames;
            let drop_elems = drop_frames * elems_per_frame;
            if drop_elems < self.key.len() {
                self.key.drain(0..drop_elems);
                self.value.drain(0..drop_elems);
                self.num_frames = self.max_frames;
            }
        }
    }

    /// Clears cached K/V history.
    pub fn clear(&mut self) {
        self.key.clear();
        self.value.clear();
        self.num_frames = 0;
    }
}

/// Complete non-persistent streaming state owned by one active video rollout's VAE decoder.
#[derive(Debug, Clone)]
pub struct DecoderStreamState {
    /// Whether the very first latent frame (which maps 1 -> 1 pixel frame before 4x temporal
    /// upsampling applies to subsequent frames) has already been decoded.
    pub first_chunk_decoded: bool,
    /// Per-layer temporal convolution caches (host fallback).
    pub conv_caches: Vec<ConvTCache>,
    /// Per-layer GPU-resident BF16 temporal tail buffers `(buf, num_frames)`, eliminating
    /// multi-GB PCIe D2H/H2D round-trips and CPU-GPU syncs across streaming chunks.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    pub(crate) gpu_conv_caches: Vec<Option<(Arc<SharedBuffer>, usize)>>,
    /// GPU-resident BF16 bottleneck attention K/V cache `(k_buf, v_buf, num_frames)`.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    pub(crate) gpu_attn_cache: Option<(Arc<SharedBuffer>, Arc<SharedBuffer>, usize)>,
    /// Bottleneck attention K/V cache.
    pub attn_cache: AttentionTCache,
}

impl DecoderStreamState {
    /// Creates fresh streaming state for `num_conv_layers` causal convolutions.
    #[must_use]
    pub fn new(num_conv_layers: usize, max_attn_frames: usize) -> Self {
        Self {
            first_chunk_decoded: false,
            conv_caches: vec![ConvTCache::default(); num_conv_layers],
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            gpu_conv_caches: vec![None; num_conv_layers],
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            gpu_attn_cache: None,
            attn_cache: AttentionTCache::new(max_attn_frames),
        }
    }

    /// Resets all streaming caches for a new video.
    pub fn reset(&mut self) {
        self.first_chunk_decoded = false;
        for c in &mut self.conv_caches {
            c.clear();
        }
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        for g in &mut self.gpu_conv_caches {
            *g = None;
        }
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        {
            self.gpu_attn_cache = None;
        }
        self.attn_cache.clear();
    }
}
