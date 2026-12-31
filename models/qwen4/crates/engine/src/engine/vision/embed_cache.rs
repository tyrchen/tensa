use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use half::bf16;
use tensa_qwen4_backend::{Backend, DeviceBuffer};

use crate::engine::{
    error::{EngineError, Result},
    model::Qwen4Model,
    vision_preprocess::PreparedQwen4Image,
};

/// Default memory budget (`128 MiB`) for [`VisionEmbedCache`] (holds ~32 1024x1024 images).
pub const DEFAULT_VISION_EMBED_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Cache key identifying one preprocessed image's merged visual embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisionEmbedKey {
    /// BLAKE3 digest of raw image bytes.
    pub digest: [u8; 32],
    /// Patch grid height (`target_h / patch_size`).
    pub grid_h: u32,
    /// Patch grid width (`target_w / patch_size`).
    pub grid_w: u32,
}

#[derive(Debug)]
struct VisionEmbedEntry {
    key: VisionEmbedKey,
    embeds: Arc<Vec<bf16>>,
    bytes: usize,
}

/// Bounded LRU cache of post-merger BF16 visual embeddings (`[num_vision_tokens * hidden_size]`),
/// skipping the 27-layer ViT on repeated multi-turn questions about the same image even when the
/// system prompt changes (`clade:DES-508`).
#[derive(Debug)]
pub struct VisionEmbedCache {
    max_bytes: usize,
    total_bytes: usize,
    entries: VecDeque<VisionEmbedEntry>,
}

impl VisionEmbedCache {
    /// Creates a new bounded LRU cache with capacity `max_bytes` (`0` disables caching).
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    /// Looks up cached embeddings by `(digest, grid_h, grid_w)` and promotes hits to MRU.
    #[must_use]
    pub fn get(&mut self, key: VisionEmbedKey) -> Option<Arc<Vec<bf16>>> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        let entry = self.entries.remove(pos)?;
        let out = Arc::clone(&entry.embeds);
        self.entries.push_back(entry);
        Some(out)
    }

    /// Inserts or refreshes one image's BF16 embeddings, evicting LRU entries to stay within
    /// `max_bytes`.
    pub fn insert(&mut self, key: VisionEmbedKey, embeds: Arc<Vec<bf16>>) {
        let bytes = embeds.len().saturating_mul(2);
        if self.max_bytes == 0 || bytes == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while self.total_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(victim) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(victim.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries
            .push_back(VisionEmbedEntry { key, embeds, bytes });
    }

    /// Resolves embeddings for a slice of images using the LRU cache, batch-encoding only cache
    /// misses through `model.encode_images_with_quantum`, and returns the concatenated BF16 vector
    /// ready for [`Qwen4Model::prefill_with_visual_embeds`].
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors for uncached images.
    pub fn resolve_or_encode<B: Backend>(
        &mut self,
        model: &Qwen4Model<B>,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
    ) -> Result<Vec<bf16>> {
        let Some(v) =
            self.resolve_or_encode_with_yield(model, images, layers_per_quantum, None, || {})?
        else {
            return Err(EngineError::InvalidInput(
                "vision embedding resolution cancelled unexpectedly".to_owned(),
            ));
        };
        Ok(v)
    }

    /// Cancellable, cooperatively yielding variant of [`Self::resolve_or_encode`]
    /// (`clade:DES-508`).
    ///
    /// Returns `Ok(None)` immediately if `cancel` fires before or between ViT layer quanta, and
    /// invokes `on_quantum` between layer quanta so concurrent decode sessions keep streaming.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors for uncached images.
    pub fn resolve_or_encode_with_yield<B: Backend, F: FnMut()>(
        &mut self,
        model: &Qwen4Model<B>,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        cancel: Option<&AtomicBool>,
        on_quantum: F,
    ) -> Result<Option<Vec<bf16>>> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        let d = model.config().text_config.hidden_size as usize;
        let total_tokens: usize = images.iter().map(|im| im.num_vision_tokens).sum();
        let mut resolved: Vec<Option<Arc<Vec<bf16>>>> = Vec::with_capacity(images.len());
        let mut miss_indices = Vec::new();
        let mut miss_images = Vec::new();

        for (idx, im) in images.iter().enumerate() {
            let key = VisionEmbedKey {
                digest: im.digest,
                grid_h: im.grid_h,
                grid_w: im.grid_w,
            };
            if let Some(hit) = self.get(key) {
                resolved.push(Some(hit));
            } else {
                resolved.push(None);
                miss_indices.push(idx);
                miss_images.push(im.clone());
            }
        }

        if !miss_images.is_empty() {
            let Some(buf) = model.encode_images_with_quantum_cancellable(
                &miss_images,
                layers_per_quantum,
                cancel,
                on_quantum,
            )?
            else {
                return Ok(None);
            };
            let mut packed = vec![bf16::ZERO; buf.len_bytes() / 2];
            buf.read_into(&mut packed)?;

            let mut off = 0_usize;
            for (&orig_idx, im) in miss_indices.iter().zip(miss_images.iter()) {
                let len = im.num_vision_tokens * d;
                let slice = Arc::new(packed[off..off + len].to_vec());
                off += len;
                let key = VisionEmbedKey {
                    digest: im.digest,
                    grid_h: im.grid_h,
                    grid_w: im.grid_w,
                };
                self.insert(key, Arc::clone(&slice));
                resolved[orig_idx] = Some(slice);
            }
        }

        let mut out = Vec::with_capacity(total_tokens * d);
        for embs in resolved.into_iter().flatten() {
            out.extend_from_slice(&embs);
        }
        Ok(Some(out))
    }

    /// Current cached byte usage.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of cached images.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no images are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::super::{compute_chunk_block_pos0, normalize_patch_embed_weight};
    use crate::{
        core::ImageSpanMeta,
        engine::{config::VisionConfig, mrope::compute_mrope_positions},
    };

    #[test]
    fn test_should_transpose_mlx_patch_embed_to_pytorch_order() {
        let vcfg: VisionConfig = serde_json::from_str(
            r#"{"hidden_size": 2, "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2}"#,
        )
        .expect("cfg");
        // Shape MLX: [O=2, T=2, Ph=2, Pw=2, C=3] -> 48 elements
        let mut mlx = Vec::with_capacity(48);
        for o in 0..2 {
            for t in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        for c in 0..3 {
                            let val = (o * 100 + c * 10 + t * 4 + y * 2 + x) as f32;
                            mlx.push(bf16::from_f32(val));
                        }
                    }
                }
            }
        }
        let norm = normalize_patch_embed_weight(&[2, 2, 2, 2, 3], &mlx, &vcfg).expect("norm");
        // Check PyTorch order [O=2, C=3, T=2, Ph=2, Pw=2]
        for o in 0..2 {
            for c in 0..3 {
                for t in 0..2 {
                    for y in 0..2 {
                        for x in 0..2 {
                            let idx = (((o * 3 + c) * 2 + t) * 2 + y) * 2 + x;
                            let expected = (o * 100 + c * 10 + t * 4 + y * 2 + x) as f32;
                            assert_eq!(norm[idx], bf16::from_f32(expected));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_track_group_start_mrope_across_chunk_boundaries() {
        // Text(2) + Image(grid 1x4x4 -> 4 tokens at idx 2..6) + Text(4) -> total 10 tokens.
        // Split across chunk0=[0..5) and chunk1=[5..10) so block1=[4..8) straddles the chunk
        // boundary AND starts inside the image at idx 4!
        let spans = vec![ImageSpanMeta {
            token_start: 2,
            num_tokens: 4,
            grid_t: 1,
            grid_h: 4,
            grid_w: 4,
            digest: [7; 32],
        }];
        let mrope = compute_mrope_positions(10, &spans, 2, 0).expect("mrope");
        // Token 4 is inside image at (t=2, h=3, w=2)
        assert_eq!(mrope.at(4), Some([2, 3, 2]));

        let (bp0, pend0) = compute_chunk_block_pos0(&mrope, 0, 5, 0, 4, [0, 0, 0]);
        // Chunk 0 completes block 0 (starts at idx 0 -> [0, 0, 0]), pending block starts at idx 4
        // -> [2, 3, 2]
        assert_eq!(bp0, vec![0, 0, 0]);
        assert_eq!(pend0, [2, 3, 2]);

        let (bp1, pend1) = compute_chunk_block_pos0(&mrope, 5, 5, 5, 4, pend0);
        // Chunk 1 completes block 1 (starts at idx 4 -> [2, 3, 2])!
        // Pending tail is tokens [8, 9] starting at idx 8 (text pos 6 -> [6, 6, 6]).
        assert_eq!(bp1, vec![2, 3, 2]);
        assert_eq!(pend1, mrope.at(8).expect("idx 8"));
    }
}
