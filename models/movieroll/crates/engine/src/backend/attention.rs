//! Attention execution primitives: pre-RoPE [`KvChunk`], interleaved 3D RoPE rotation,
//! multi-head scaled dot-product attention, FBCA block-wise causal attention (`P2`), and
//! Sparge-style protected sparse policy (`clade:DES-578` §3).

use crate::core::{
    error::{MovieRollError, Result},
    rope::RopeSlice,
};

/// Pre-RoPE key/value payload for a single clean chunk stored inside `HieraKvCache`.
///
/// Layout: `[num_tokens, heads_num * head_dim]` (NHD flattened).
/// Keys are stored **after QK-RMSNorm and before 3D RoPE** so compact re-indexing works cleanly.
#[derive(Debug, Clone)]
pub struct KvChunk {
    /// Number of spatial-temporal tokens in this chunk (`frames * H * W`).
    pub num_tokens: usize,
    /// Number of attention heads (`16`).
    pub heads_num: usize,
    /// Dimension per head (`128`).
    pub head_dim: usize,
    /// Pre-RoPE keys (`num_tokens * heads_num * head_dim`).
    pub key: Vec<f32>,
    /// Values (`num_tokens * heads_num * head_dim`).
    pub value: Vec<f32>,
}

impl KvChunk {
    /// Constructs a validated pre-RoPE [`KvChunk`].
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on shape mismatch.
    pub fn new(
        num_tokens: usize,
        heads_num: usize,
        head_dim: usize,
        key: Vec<f32>,
        value: Vec<f32>,
    ) -> Result<Self> {
        let expected = num_tokens
            .checked_mul(heads_num)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| MovieRollError::Invariant("KvChunk size overflow".to_owned()))?;
        if key.len() != expected || value.len() != expected {
            return Err(MovieRollError::Invariant(format!(
                "KvChunk length mismatch: key={}, value={}, expected={expected}",
                key.len(),
                value.len()
            )));
        }
        Ok(Self {
            num_tokens,
            heads_num,
            head_dim,
            key,
            value,
        })
    }
}

/// Mandatory dense-attention guard reasons matching MovieRoll's Sparge `stable` mode
/// (`clade:RFC-170`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseReason {
    /// Timestep-0 clean chunk KV cache write (must never be sparsified).
    KvWrite,
    /// Periodic or event-boundary FBCA KV recomputation.
    KvRecompute,
    /// First `N` rolling windows after an event prompt switch.
    EventTransition,
    /// Text-stream queries (always attend densely to current-window `[img, txt]`).
    TextQuery,
}

/// Attention execution policy controlling dense vs protected block-sparse evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttentionPolicy {
    /// Exact dense FlashAttention / SDPA on every block.
    Dense,
    /// Block-sparse attention on denoising image queries, automatically falling back to exact dense
    /// whenever a [`DenseReason`] applies.
    ProtectedBlockSparse {
        /// Fraction of key blocks retained per query block in `(0.0, 1.0]`.
        topk_ratio: f32,
        /// Number of windows kept dense after an event transition.
        dense_transition_windows: usize,
    },
}

impl AttentionPolicy {
    /// Returns `true` when this call must execute exact dense attention.
    #[must_use]
    pub const fn must_run_dense(&self, reason: Option<DenseReason>) -> bool {
        match self {
            Self::Dense => true,
            Self::ProtectedBlockSparse { .. } => reason.is_some(),
        }
    }
}

/// Applies interleaved 3D RoPE (`(x_{2d}, x_{2d+1}) -> (x_{2d} cos - x_{2d+1} sin, x_{2d} sin +
/// x_{2d+1} cos)`) to an NHD tensor of shape `[num_tokens, heads_num, head_dim]`.
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] on shape mismatch.
pub fn apply_rope_3d_interleaved(
    x: &[f32],
    num_tokens: usize,
    heads_num: usize,
    head_dim: usize,
    rope: RopeSlice<'_>,
) -> Result<Vec<f32>> {
    if rope.num_tokens != num_tokens || rope.half_head_dim * 2 != head_dim {
        return Err(MovieRollError::Invariant(format!(
            "RoPE shape mismatch: tokens=({num_tokens} vs {}), head_dim=({head_dim} vs {})",
            rope.num_tokens,
            rope.half_head_dim * 2
        )));
    }
    let hidden = heads_num * head_dim;
    if x.len() != num_tokens * hidden {
        return Err(MovieRollError::Invariant(format!(
            "RoPE input length ({}) != {}",
            x.len(),
            num_tokens * hidden
        )));
    }
    let half = rope.half_head_dim;
    let mut out = vec![0.0_f32; x.len()];
    for t in 0..num_tokens {
        let cos_row = rope
            .cos
            .get(t * half..(t + 1) * half)
            .ok_or_else(|| MovieRollError::Invariant("RoPE cos row OOB".to_owned()))?;
        let sin_row = rope
            .sin
            .get(t * half..(t + 1) * half)
            .ok_or_else(|| MovieRollError::Invariant("RoPE sin row OOB".to_owned()))?;
        for h in 0..heads_num {
            let base = t * hidden + h * head_dim;
            if let (Some(src), Some(dst)) = (
                x.get(base..base + head_dim),
                out.get_mut(base..base + head_dim),
            ) {
                for d in 0..half {
                    let x0 = src.get(2 * d).copied().unwrap_or(0.0);
                    let x1 = src.get(2 * d + 1).copied().unwrap_or(0.0);
                    let c = cos_row.get(d).copied().unwrap_or(1.0);
                    let s = sin_row.get(d).copied().unwrap_or(0.0);
                    if let Some(o0) = dst.get_mut(2 * d) {
                        *o0 = x0 * c - x1 * s;
                    }
                    if let Some(o1) = dst.get_mut(2 * d + 1) {
                        *o1 = x0 * s + x1 * c;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Exact multi-head scaled dot-product attention over NHD flattened buffers:
/// `q: [q_len, H * D]`, `k: [k_len, H * D]`, `v: [k_len, H * D]` -> `[q_len, H * D]`.
///
/// Softmax accumulation runs strictly in FP32 (`clade:DES-578` §3).
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] on shape mismatch or empty `k_len`.
pub fn multi_head_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    k_len: usize,
    heads_num: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let hidden = heads_num
        .checked_mul(head_dim)
        .ok_or_else(|| MovieRollError::Invariant("attention hidden overflow".to_owned()))?;
    if heads_num == 0
        || head_dim == 0
        || k_len == 0
        || q.len() != q_len * hidden
        || k.len() != k_len * hidden
        || v.len() != k_len * hidden
    {
        return Err(MovieRollError::Invariant(format!(
            "SDPA shape mismatch: q={}, k={}, v={}, q_len={q_len}, k_len={k_len}, H={heads_num}, \
             D={head_dim}",
            q.len(),
            k.len(),
            v.len()
        )));
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; q_len * hidden];
    let mut scores = vec![0.0_f32; k_len];

    for h in 0..heads_num {
        let h_off = h * head_dim;
        for qi in 0..q_len {
            let q_base = qi * hidden + h_off;
            let q_vec = q
                .get(q_base..q_base + head_dim)
                .ok_or_else(|| MovieRollError::Invariant("q slice OOB".to_owned()))?;
            let mut max_score = f32::NEG_INFINITY;
            for (ki, score_slot) in scores.iter_mut().enumerate() {
                let k_base = ki * hidden + h_off;
                let k_vec = k
                    .get(k_base..k_base + head_dim)
                    .ok_or_else(|| MovieRollError::Invariant("k slice OOB".to_owned()))?;
                let mut dot = 0.0_f32;
                for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                    dot += qv * kv;
                }
                let s = dot * scale;
                *score_slot = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut sum_exp = 0.0_f32;
            for s in &mut scores {
                let e = (*s - max_score).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-20);
            let out_base = qi * hidden + h_off;
            if let Some(o_vec) = out.get_mut(out_base..out_base + head_dim) {
                for (ki, &w_raw) in scores.iter().enumerate() {
                    let w = w_raw * inv_sum;
                    let v_base = ki * hidden + h_off;
                    if let Some(v_vec) = v.get(v_base..v_base + head_dim) {
                        for (o_slot, &vv) in o_vec.iter_mut().zip(v_vec.iter()) {
                            *o_slot += w * vv;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Flash Block-wise Causal Attention (FBCA, `P2`) for KV recomputation (`P4`).
///
/// Each block `b` in `block_token_counts` attends bidirectionally within itself and causally to
/// all prior blocks `0..=b` without materialising an `[N, N]` attention mask.
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] if `sum(block_token_counts)` does not match tensor
/// lengths.
pub fn block_causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    block_token_counts: &[usize],
    heads_num: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let total_tokens: usize = block_token_counts.iter().sum();
    let hidden = heads_num * head_dim;
    if total_tokens == 0
        || q.len() != total_tokens * hidden
        || k.len() != total_tokens * hidden
        || v.len() != total_tokens * hidden
    {
        return Err(MovieRollError::Invariant(
            "FBCA block_token_counts does not match Q/K/V lengths".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity(q.len());
    let mut prefix_tokens = 0usize;
    for &blk_tokens in block_token_counts {
        if blk_tokens == 0 {
            continue;
        }
        let q_start = prefix_tokens * hidden;
        let q_end = (prefix_tokens + blk_tokens) * hidden;
        let kv_end = q_end;
        let q_slice = q
            .get(q_start..q_end)
            .ok_or_else(|| MovieRollError::Invariant("FBCA q block OOB".to_owned()))?;
        let k_slice = k
            .get(0..kv_end)
            .ok_or_else(|| MovieRollError::Invariant("FBCA k prefix OOB".to_owned()))?;
        let v_slice = v
            .get(0..kv_end)
            .ok_or_else(|| MovieRollError::Invariant("FBCA v prefix OOB".to_owned()))?;
        let blk_out = multi_head_sdpa(
            q_slice,
            k_slice,
            v_slice,
            blk_tokens,
            prefix_tokens + blk_tokens,
            heads_num,
            head_dim,
        )?;
        out.extend_from_slice(&blk_out);
        prefix_tokens += blk_tokens;
    }
    Ok(out)
}
