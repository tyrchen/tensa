//! Scratch workspaces and LRU cross-request state-prefix KV cache for [`StrandsDeciderModel`].

use std::collections::HashMap;

use tensa_core::{Backend, Placement};

use super::RopeCache;
use crate::{
    config::{Gemma4DeciderTextConfig, LayerAttentionType},
    error::Result,
    vision::{PreparedImage, VisionScratch},
};

/// Monotonically-grown GPU activation scratchpad for zero-allocation steady-state inference.
pub(super) struct TextScratch<B: Backend> {
    pub(super) cap_seq: usize,
    pub(super) cap_q: usize,
    // Primary working buffers
    pub(super) hidden: B::Buffer,
    pub(super) hidden_sliced: B::Buffer,
    pub(super) norm: B::Buffer,
    pub(super) qkv: B::Buffer,
    pub(super) q: B::Buffer,
    pub(super) k: B::Buffer,
    pub(super) v: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) o_out: B::Buffer,
    pub(super) gate_up: B::Buffer,
    pub(super) ff_mid: B::Buffer,
    // Shared KV buffers (for sliding & full layers)
    pub(super) shared_sl_k: B::Buffer,
    pub(super) shared_sl_v: B::Buffer,
    pub(super) shared_fl_k: B::Buffer,
    pub(super) shared_fl_v: B::Buffer,
    // Optional PLE scratch buffers
    pub(super) ple_tok: Option<B::Buffer>,
    pub(super) ple_ctx: Option<B::Buffer>,
    pub(super) ple_layer_major: Option<B::Buffer>,
    pub(super) ple_sliced: Option<B::Buffer>,
    pub(super) ple_gate: Option<B::Buffer>,
    // Vision -> text embedding scatter staging buffer (`[max_soft_tokens, D]`)
    pub(super) vision_embeds: Option<B::Buffer>,
    // Reusable host-visible readout buffer (`[cap_q, D]`)
    pub(super) out_host: B::Buffer,
}

impl<B: Backend> TextScratch<B> {
    pub(super) fn allocate(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        cap_seq: usize,
        cap_q: usize,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let max_kv_heads = tc.num_key_value_heads.max(fl_kv_h);
        let max_kv_dim = (max_kv_heads * tc.head_dim).max(max_kv_heads * tc.global_head_dim);
        let max_qkv_dim = (n_heads * tc.head_dim + 2 * tc.num_key_value_heads * tc.head_dim)
            .max(n_heads * tc.global_head_dim + 2 * fl_kv_h * tc.global_head_dim);

        let max_inter_non_shared = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_shared = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let mlp_elems = (cap_seq * max_inter_non_shared).max(cap_q * max_inter_shared);

        let (ple_tok, ple_ctx, ple_layer_major, ple_sliced, ple_gate) = if ple_dim > 0 {
            let ple_total = cap_seq * num_layers * ple_dim;
            (
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(num_layers * cap_q * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
            )
        } else {
            (None, None, None, None, None)
        };

        let vision_embeds = if has_vision {
            // 280 soft tokens max per image (reserve up to 512 for safety).
            Some(dev.alloc_buffer(512 * d * 2, Placement::Device)?)
        } else {
            None
        };

        Ok(Self {
            cap_seq,
            cap_q,
            hidden: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            hidden_sliced: dev.alloc_buffer(cap_q * d * 2, Placement::Device)?,
            norm: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(cap_seq * max_qkv_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            o_out: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(mlp_elems * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(mlp_elems * 2, Placement::Device)?,
            shared_sl_k: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_sl_v: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_k: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_v: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_sliced,
            ple_gate,
            vision_embeds,
            out_host: dev.alloc_buffer(cap_q * d * 2, Placement::Host)?,
        })
    }

    pub(super) fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        need_seq: usize,
        need_q: usize,
    ) -> Result<()> {
        if need_seq <= self.cap_seq && need_q <= self.cap_q {
            return Ok(());
        }
        let next_seq = need_seq.max(self.cap_seq).next_power_of_two().max(512);
        let next_q = need_q.max(self.cap_q).next_power_of_two().max(32);
        *self = Self::allocate(dev, tc, has_vision, next_seq, next_q)?;
        Ok(())
    }
}

/// Collision-resistant key identifying an exact tokenized state + prepared image batch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct StateCacheKey {
    pub(super) digest: [u8; 32],
    pub(super) state_len: usize,
    pub(super) num_images: usize,
}

impl StateCacheKey {
    pub(super) fn compute(state_ids: &[u32], images: &[PreparedImage]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"strands-decider-state-kv-v1");
        h.update(&(state_ids.len() as u64).to_le_bytes());
        for &id in state_ids {
            h.update(&id.to_le_bytes());
        }
        h.update(&(images.len() as u64).to_le_bytes());
        for im in images {
            h.update(&(im.span_start as u64).to_le_bytes());
            h.update(&(im.num_soft_tokens as u64).to_le_bytes());
            h.update(&(im.patch_w as u64).to_le_bytes());
            h.update(&(im.patch_h as u64).to_le_bytes());
            h.update(&(im.patches_bf16.len() as u64).to_le_bytes());
            for &v in &im.patches_bf16 {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        Self {
            digest: *h.finalize().as_bytes(),
            state_len: state_ids.len(),
            num_images: images.len(),
        }
    }
}

/// GPU-resident state prefix KV snapshot across layers `0..first_kv_shared_layer`.
pub(super) struct CachedStateKv<Buf> {
    pub(super) k: Vec<Buf>,
    pub(super) v: Vec<Buf>,
    pub(super) sl_state_src: usize,
    pub(super) fl_state_src: usize,
    pub(super) bytes: usize,
    pub(super) last_used: u64,
}

impl<Buf> CachedStateKv<Buf> {
    pub(super) fn estimate_bytes(tc: &Gemma4DeciderTextConfig, state_len: usize) -> usize {
        if state_len == 0 {
            return 0;
        }
        let first_shared = tc.first_kv_shared_layer();
        (0..first_shared)
            .map(|l| {
                let (hd, kvh, _) = tc.layer_attn_dims(l);
                state_len
                    .saturating_mul(kvh)
                    .saturating_mul(hd)
                    .saturating_mul(4)
            })
            .fold(0_usize, usize::saturating_add)
    }

    pub(super) fn allocate<B: Backend<Buffer = Buf>>(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        state_len: usize,
    ) -> Result<Self> {
        let first_shared = tc.first_kv_shared_layer();
        let mut k = Vec::with_capacity(first_shared);
        let mut v = Vec::with_capacity(first_shared);
        let mut sl_state_src = 0_usize;
        let mut fl_state_src = 0_usize;
        let mut bytes = 0_usize;
        for l in 0..first_shared {
            if tc.stores_shared_kv(l) {
                match tc.layer_types[l] {
                    LayerAttentionType::SlidingAttention => sl_state_src = l,
                    LayerAttentionType::FullAttention => fl_state_src = l,
                }
            }
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let buf_bytes = (state_len * kvh * hd * 2).max(64);
            k.push(dev.alloc_buffer(buf_bytes, Placement::Device)?);
            v.push(dev.alloc_buffer(buf_bytes, Placement::Device)?);
            bytes = bytes.saturating_add(buf_bytes * 2);
        }
        Ok(Self {
            k,
            v,
            sl_state_src,
            fl_state_src,
            bytes,
            last_used: 0,
        })
    }
}

/// Bounded LRU cache of GPU-resident state prefix KV tensors.
pub(super) struct StateKvCache<Buf> {
    pub(super) entries: HashMap<StateCacheKey, CachedStateKv<Buf>>,
    pub(super) total_bytes: usize,
    pub(super) max_bytes: usize,
    pub(super) max_entries: usize,
    pub(super) clock: u64,
}

impl<Buf> StateKvCache<Buf> {
    pub(super) fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            max_bytes,
            max_entries,
            clock: 0,
        }
    }

    pub(super) const fn can_cache(&self, entry_bytes: usize) -> bool {
        entry_bytes > 0 && entry_bytes <= self.max_bytes && self.max_entries > 0
    }

    pub(super) fn get(&mut self, key: &StateCacheKey) -> Option<&CachedStateKv<Buf>> {
        if !self.entries.contains_key(key) {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_used = tick;
        }
        self.entries.get(key)
    }

    pub(super) fn insert(&mut self, key: StateCacheKey, mut entry: CachedStateKv<Buf>) {
        if !self.can_cache(entry.bytes) {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while (self.total_bytes.saturating_add(entry.bytes) > self.max_bytes
            || self.entries.len() >= self.max_entries)
            && let Some(victim_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
        {
            if let Some(victim) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(victim.bytes);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        self.total_bytes = self.total_bytes.saturating_add(entry.bytes);
        self.entries.insert(key, entry);
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }
}

pub(super) struct RuntimeScratch<B: Backend> {
    pub(super) rope: RopeCache<B>,
    pub(super) text: TextScratch<B>,
    pub(super) vision: Option<VisionScratch<B>>,
    pub(super) state_kv: StateKvCache<B::Buffer>,
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::{CachedStateKv, StateCacheKey, StateKvCache};
    use crate::vision::PreparedImage;

    fn dummy_entry(bytes: usize) -> CachedStateKv<()> {
        CachedStateKv {
            k: Vec::new(),
            v: Vec::new(),
            sl_state_src: 0,
            fl_state_src: 0,
            bytes,
            last_used: 0,
        }
    }

    #[test]
    fn test_should_distinguish_state_cache_keys_by_tokens_and_images() {
        let k1 = StateCacheKey::compute(&[1, 2, 3], &[]);
        let k1_dup = StateCacheKey::compute(&[1, 2, 3], &[]);
        let k2 = StateCacheKey::compute(&[1, 2, 4], &[]);
        assert_eq!(k1, k1_dup);
        assert_ne!(k1, k2);

        let img_a = PreparedImage {
            patches_bf16: vec![bf16::from_f32(0.5); 4],
            patch_w: 2,
            patch_h: 2,
            num_soft_tokens: 1,
            span_start: 1,
        };
        let mut img_b = img_a.clone();
        img_b.patches_bf16[3] = bf16::from_f32(-0.5);
        assert_ne!(
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_a)),
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_b))
        );
        assert_ne!(
            StateCacheKey::compute(&[1, 2, 3], std::slice::from_ref(&img_a)),
            StateCacheKey::compute(&[1, 2, 3], &[])
        );
    }

    #[test]
    fn test_should_evict_lru_entries_within_byte_and_count_budgets() {
        let mut cache = StateKvCache::<()>::new(200, 2);
        let ka = StateCacheKey::compute(&[1], &[]);
        let kb = StateCacheKey::compute(&[2], &[]);
        let kc = StateCacheKey::compute(&[3], &[]);
        let k_big = StateCacheKey::compute(&[4], &[]);

        // Oversized entry is rejected cleanly without disturbing existing entries.
        cache.insert(k_big.clone(), dummy_entry(500));
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.total_bytes, 0);

        cache.insert(ka.clone(), dummy_entry(80));
        cache.insert(kb.clone(), dummy_entry(80));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.total_bytes, 160);

        // Touch `ka` so `kb` becomes the LRU victim.
        assert!(cache.get(&ka).is_some());

        // Inserting `kc` exceeds both byte (160 + 80 > 200) and count (max 2) limits -> evicts
        // `kb`.
        cache.insert(kc.clone(), dummy_entry(80));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.total_bytes, 160);
        assert!(cache.get(&ka).is_some());
        assert!(cache.get(&kb).is_none());
        assert!(cache.get(&kc).is_some());

        cache.clear();
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.total_bytes, 0);
    }
}
