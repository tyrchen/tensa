//! GPU scratch workspaces and RoPE tables owned by [`super::Gemma4Backbone`].

use tensa_core::{Backend, Placement};
use tensa_ops::LM_HEAD_ARGMAX_MAX_TGS;

use super::SamplingParams;
use crate::{
    config::{Gemma4TextConfig, LayerAttentionType},
    error::{Gemma4Error, Result},
    kernels::{HISTOGRAM_BYTES, sdpa_split_partial_bytes},
    vision::VisionScratch,
};

/// Pre-computed GPU RoPE `(cos, sin)` tables grown monotonically on demand.
pub struct RopeCache<B: Backend> {
    /// Current capacity in sequence positions.
    pub capacity: usize,
    /// Sliding-attention cosine table `[capacity, head_dim / 2]` FP32.
    pub sl_cos: B::Buffer,
    /// Sliding-attention sine table `[capacity, head_dim / 2]` FP32.
    pub sl_sin: B::Buffer,
    /// Full-attention cosine table `[capacity, global_head_dim / 2]` FP32.
    pub fl_cos: B::Buffer,
    /// Full-attention sine table `[capacity, global_head_dim / 2]` FP32.
    pub fl_sin: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for RopeCache<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RopeCache")
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> RopeCache<B> {
    /// Alias for [`Self::allocate`], preserved for downstream consumers such as `strands-decider`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn build(dev: &B, tc: &Gemma4TextConfig, max_pos: usize) -> Result<Self> {
        Self::allocate(dev, tc, max_pos)
    }

    /// Allocates and populates RoPE tables up to `capacity` positions.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn allocate(dev: &B, tc: &Gemma4TextConfig, capacity: usize) -> Result<Self> {
        let cap = capacity.max(64);
        let (sl_c, sl_s) = tc.build_rope_tables(LayerAttentionType::SlidingAttention, cap);
        let (fl_c, fl_s) = tc.build_rope_tables(LayerAttentionType::FullAttention, cap);
        Ok(Self {
            capacity: cap,
            sl_cos: dev.device_buffer_from_slice(&sl_c)?,
            sl_sin: dev.device_buffer_from_slice(&sl_s)?,
            fl_cos: dev.device_buffer_from_slice(&fl_c)?,
            fl_sin: dev.device_buffer_from_slice(&fl_s)?,
        })
    }

    /// Ensures the tables hold at least `needed_pos` positions.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4TextConfig,
        needed_pos: usize,
    ) -> Result<()> {
        if needed_pos <= self.capacity {
            return Ok(());
        }
        let next = needed_pos.next_power_of_two().max(self.capacity * 2);
        *self = Self::allocate(dev, tc, next)?;
        Ok(())
    }
}

pub(crate) struct ChunkScratch<B: Backend> {
    pub(crate) hidden: B::Buffer,
    pub(crate) hidden_last: B::Buffer,
    pub(crate) norm: B::Buffer,
    pub(crate) qkv: B::Buffer,
    pub(crate) q: B::Buffer,
    pub(crate) attn_out: B::Buffer,
    pub(crate) o_out: B::Buffer,
    pub(crate) gate_up: B::Buffer,
    pub(crate) ff_mid: B::Buffer,
    pub(crate) ple_tok: Option<B::Buffer>,
    pub(crate) ple_ctx: Option<B::Buffer>,
    pub(crate) ple_layer_major: Option<B::Buffer>,
    pub(crate) ple_last: Option<B::Buffer>,
    pub(crate) ple_gate: Option<B::Buffer>,
    pub(crate) sdpa_partials: B::Buffer,
    pub(crate) last_row_idx_buf: B::Buffer,
}

impl<B: Backend> ChunkScratch<B> {
    pub(super) fn allocate(dev: &B, tc: &Gemma4TextConfig, cap_chunk: usize) -> Result<Self> {
        let s = cap_chunk.max(1);
        let d = tc.hidden_size;
        let max_hd = tc.head_dim.max(tc.global_head_dim);
        let max_q_dim = tc.num_attention_heads * max_hd;
        let max_qkv_dim = (0..tc.first_kv_shared_layer())
            .map(|l| {
                let (hd, kvh, k_eq_v) = tc.layer_attn_dims(l);
                (tc.num_attention_heads + if k_eq_v { kvh } else { 2 * kvh }) * hd
            })
            .max()
            .unwrap_or(max_q_dim);
        let max_inter = (0..tc.num_hidden_layers)
            .map(|l| tc.layer_intermediate_size(l))
            .max()
            .unwrap_or(tc.intermediate_size);

        let ple_dim = tc.hidden_size_per_layer_input;
        let num_layers = tc.num_hidden_layers;
        let (ple_tok, ple_ctx, ple_layer_major, ple_last, ple_gate) = if ple_dim > 0 {
            let total_ple = s * num_layers * ple_dim * 2;
            (
                Some(dev.alloc_buffer(total_ple, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(total_ple, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(total_ple, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(num_layers * ple_dim * 2, Placement::DeviceUntracked)?),
                Some(dev.alloc_buffer(s * ple_dim * 2, Placement::DeviceUntracked)?),
            )
        } else {
            (None, None, None, None, None)
        };

        Ok(Self {
            hidden: dev.alloc_buffer(s * d * 2, Placement::DeviceUntracked)?,
            hidden_last: dev.alloc_buffer(d * 2, Placement::DeviceUntracked)?,
            norm: dev.alloc_buffer(s * d * 2, Placement::DeviceUntracked)?,
            qkv: dev.alloc_buffer(s * max_qkv_dim * 2, Placement::DeviceUntracked)?,
            q: dev.alloc_buffer(s * max_q_dim * 2, Placement::DeviceUntracked)?,
            attn_out: dev.alloc_buffer(s * max_q_dim * 2, Placement::DeviceUntracked)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::DeviceUntracked)?,
            gate_up: dev.alloc_buffer(s * 2 * max_inter * 2, Placement::DeviceUntracked)?,
            ff_mid: dev.alloc_buffer(s * max_inter * 2, Placement::DeviceUntracked)?,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_last,
            ple_gate,
            sdpa_partials: dev.alloc_buffer(
                sdpa_split_partial_bytes(tc.num_attention_heads, max_hd),
                Placement::DeviceUntracked,
            )?,
            last_row_idx_buf: dev.alloc_buffer(4, Placement::Host)?,
        })
    }
}

pub(crate) struct ReadoutScratch<B: Backend> {
    pub(super) decode_id_buf: B::Buffer,
    pub(super) last_hidden_norm: B::Buffer,
    pub(super) hidden_host: B::Buffer,
    pub(super) partial_vals: B::Buffer,
    pub(super) partial_idxs: B::Buffer,
    pub(super) token_id_slots: [B::Buffer; 2],
    pub(super) logits: Option<B::Buffer>,
    pub(super) histogram: Option<B::Buffer>,
    pub(super) mask: Option<B::Buffer>,
}

impl<B: Backend> ReadoutScratch<B> {
    pub(super) fn allocate(dev: &B, hidden_size: usize) -> Result<Self> {
        Ok(Self {
            decode_id_buf: dev.alloc_buffer(4, Placement::Host)?,
            last_hidden_norm: dev.alloc_buffer(hidden_size * 2, Placement::Device)?,
            hidden_host: dev.alloc_buffer(hidden_size * 2, Placement::Host)?,
            partial_vals: dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?,
            partial_idxs: dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?,
            token_id_slots: [
                dev.alloc_buffer(4, Placement::Host)?,
                dev.alloc_buffer(4, Placement::Host)?,
            ],
            logits: None,
            histogram: None,
            mask: None,
        })
    }

    // Masked submissions are synchronous. The scratch lock spans upload through
    // commit_and_wait, so a single reusable buffer suffices for all constrained slots.
    pub(super) fn prepare_sampling(
        &mut self,
        dev: &B,
        vocab: usize,
        sampling: SamplingParams,
        mask: Option<&[u32]>,
    ) -> Result<()> {
        if let Some(words) = mask {
            validate_mask(words, vocab)?;
            if self.mask.is_none() {
                self.mask = Some(dev.alloc_buffer(size_of_val(words), Placement::Device)?);
            }
            if let Some(buffer) = self.mask.as_mut() {
                dev.write_device_slice(buffer, words)?;
            }
        }
        if sampling.temperature > 0.0 || mask.is_some() {
            self.ensure_sampling_buffers(dev, vocab)?;
        }
        Ok(())
    }

    pub(super) fn ensure_sampling_buffers(&mut self, dev: &B, vocab_size: usize) -> Result<()> {
        if self.logits.is_none() {
            self.logits = Some(dev.alloc_buffer(vocab_size * 2, Placement::Device)?);
        }
        if self.histogram.is_none() {
            self.histogram = Some(dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?);
        }
        Ok(())
    }
}

pub(crate) struct BackboneScratch<B: Backend> {
    pub(crate) rope: RopeCache<B>,
    pub(crate) chunk: ChunkScratch<B>,
    pub(crate) readout: ReadoutScratch<B>,
    pub(crate) batch_readout: Option<crate::batch_decode::BatchReadoutScratch<B>>,
    pub(super) vision: Option<VisionScratch<B>>,
}

fn validate_mask(words: &[u32], vocab: usize) -> Result<()> {
    if words.len() != vocab.div_ceil(32) {
        return Err(Gemma4Error::InvalidRequest(
            "token mask width mismatch".into(),
        ));
    }
    if !words
        .iter()
        .enumerate()
        .any(|(i, w)| i * 32 + (w.trailing_zeros() as usize) < vocab && *w != 0)
    {
        return Err(Gemma4Error::InvalidRequest("empty token mask".into()));
    }
    Ok(())
}

#[cfg(test)]
mod mask_tests {
    use super::validate_mask;

    #[test]
    fn test_should_reject_empty_short_and_padding_only_masks() {
        assert!(validate_mask(&[0, 0], 33).is_err());
        assert!(validate_mask(&[1], 33).is_err());
        assert!(validate_mask(&[0, 2], 33).is_err());
        assert!(validate_mask(&[0, 1], 33).is_ok());
    }
}
