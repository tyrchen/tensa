//! MovieRoll `MMDoubleStreamBlock` with three strongly typed forward paths (`clade:DES-578` §2):
//! - [`MMDoubleStreamBlock::forward_denoise`] — read-only KV cache (never writes cache)
//! - [`MMDoubleStreamBlock::forward_encode_clean`] — `t = 0` image-only KV write path
//! - [`MMDoubleStreamBlock::forward_kv_recompute`] — `t = 0` image-only FBCA recompute path

use crate::{
    backend::{
        AttentionPolicy, DenseReason, KvChunk, MovieRollLinear, adaln_modulate,
        apply_gated_residual, apply_rope_3d_interleaved, block_causal_attention, gelu_tanh,
        multi_head_sdpa, rms_norm, silu,
    },
    core::{
        error::{MovieRollError, Result},
        quant::AdaLnBasis,
        rope::RopeSlice,
    },
};

/// Two-layer GELU-tanh feed-forward network (`hidden -> 4*hidden -> hidden`).
#[derive(Debug, Clone)]
pub struct FeedForwardMlp {
    /// Up projection (`hidden -> mlp_hidden`).
    pub fc1: MovieRollLinear,
    /// Down projection (`mlp_hidden -> hidden`).
    pub fc2: MovieRollLinear,
}

impl FeedForwardMlp {
    /// Runs `fc2(gelu_tanh(fc1(x)))` over `[rows, hidden]`.
    ///
    /// # Errors
    /// Propagates linear layer errors.
    pub fn forward(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let mut h = self.fc1.forward(x, rows)?;
        for val in &mut h {
            *val = gelu_tanh(*val);
        }
        self.fc2.forward(&h, rows)
    }
}

/// One double-stream MMDiT block (`img` + `txt`) matching `movieroll_transformer.py`.
#[derive(Debug, Clone)]
pub struct MMDoubleStreamBlock {
    /// Hidden size (`2048`).
    pub hidden_size: usize,
    /// Number of attention heads (`16`).
    pub heads_num: usize,
    /// Head dimension (`128`).
    pub head_dim: usize,
    /// Image AdaLN modulation linear (`hidden_size` or `adaln_rank` -> `6 * hidden_size`).
    pub img_mod: MovieRollLinear,
    /// Fused image QKV projection (`hidden -> 3 * hidden`).
    pub img_attn_qkv: MovieRollLinear,
    /// Per-head image query RMSNorm weight (`[head_dim]`).
    pub img_attn_q_norm: Vec<f32>,
    /// Per-head image key RMSNorm weight (`[head_dim]`).
    pub img_attn_k_norm: Vec<f32>,
    /// Image attention output projection (`hidden -> hidden`).
    pub img_attn_proj: MovieRollLinear,
    /// Image stream FFN.
    pub img_mlp: FeedForwardMlp,
    /// Text AdaLN modulation linear (`hidden_size` or `adaln_rank` -> `6 * hidden_size`).
    pub txt_mod: MovieRollLinear,
    /// Fused text QKV projection (`hidden -> 3 * hidden`).
    pub txt_attn_qkv: MovieRollLinear,
    /// Per-head text query RMSNorm weight (`[head_dim]`).
    pub txt_attn_q_norm: Vec<f32>,
    /// Per-head text key RMSNorm weight (`[head_dim]`).
    pub txt_attn_k_norm: Vec<f32>,
    /// Text attention output projection (`hidden -> hidden`).
    pub txt_attn_proj: MovieRollLinear,
    /// Text stream FFN.
    pub txt_mlp: FeedForwardMlp,
}

/// Modulation parameters unpacked from `mod.linear(vec)`: 6 tensors of shape `[frames, hidden]`.
struct Mod6 {
    shift_msa: Vec<f32>,
    scale_msa: Vec<f32>,
    gate_msa: Vec<f32>,
    shift_mlp: Vec<f32>,
    scale_mlp: Vec<f32>,
    gate_mlp: Vec<f32>,
}

fn split_mod6(raw: &[f32], frames: usize, hidden: usize) -> Result<Mod6> {
    if raw.len() != frames * 6 * hidden {
        return Err(MovieRollError::Invariant(format!(
            "modulation output length ({}) != frames ({frames}) * 6 * hidden ({hidden})",
            raw.len()
        )));
    }
    let mut parts: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::with_capacity(frames * hidden));
    for f in 0..frames {
        let base = f * 6 * hidden;
        for (p_idx, part) in parts.iter_mut().enumerate() {
            let start = base + p_idx * hidden;
            let slice = raw
                .get(start..start + hidden)
                .ok_or_else(|| MovieRollError::Invariant("mod6 chunk OOB".to_owned()))?;
            part.extend_from_slice(slice);
        }
    }
    let [
        shift_msa,
        scale_msa,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
    ] = parts;
    Ok(Mod6 {
        shift_msa,
        scale_msa,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
    })
}

fn split_qkv(qkv: &[f32], tokens: usize, hidden: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    if qkv.len() != tokens * 3 * hidden {
        return Err(MovieRollError::Invariant(format!(
            "QKV length ({}) != tokens ({tokens}) * 3 * hidden ({hidden})",
            qkv.len()
        )));
    }
    let mut q = Vec::with_capacity(tokens * hidden);
    let mut k = Vec::with_capacity(tokens * hidden);
    let mut v = Vec::with_capacity(tokens * hidden);
    for t in 0..tokens {
        let base = t * 3 * hidden;
        let qs = qkv
            .get(base..base + hidden)
            .ok_or_else(|| MovieRollError::Invariant("Q slice OOB".to_owned()))?;
        let ks = qkv
            .get(base + hidden..base + 2 * hidden)
            .ok_or_else(|| MovieRollError::Invariant("K slice OOB".to_owned()))?;
        let vs = qkv
            .get(base + 2 * hidden..base + 3 * hidden)
            .ok_or_else(|| MovieRollError::Invariant("V slice OOB".to_owned()))?;
        q.extend_from_slice(qs);
        k.extend_from_slice(ks);
        v.extend_from_slice(vs);
    }
    Ok((q, k, v))
}

impl MMDoubleStreamBlock {
    /// Folds both `img_mod` and `txt_mod` onto `basis` (`AdaLN-128` compression).
    ///
    /// # Errors
    /// Propagates folding errors if dimensions mismatch.
    pub fn fold_adaln(&mut self, basis: &AdaLnBasis) -> Result<()> {
        self.img_mod = self.img_mod.fold_with_adaln_basis(basis)?;
        self.txt_mod = self.txt_mod.fold_with_adaln_basis(basis)?;
        Ok(())
    }

    /// **Read-only denoising forward** (`DenoisePass`): consumes cached pre-RoPE history chunks
    /// without mutating the cache.
    ///
    /// Enforces text/image isolation (`P2`):
    /// - Image queries attend over `[history_KV, current_img_KV, valid_txt_KV]`.
    /// - Valid text queries attend strictly over `[current_img_KV, valid_txt_KV]` (never history).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on tensor shape mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_denoise(
        &self,
        img: &[f32],
        txt: &[f32],
        img_vec_ready: &[f32],
        txt_vec_ready: &[f32],
        img_tokens: usize,
        img_frames: usize,
        txt_tokens: usize,
        valid_txt_len: usize,
        q_rope: RopeSlice<'_>,
        k_rope: RopeSlice<'_>,
        cached_history: &[&KvChunk],
        policy: AttentionPolicy,
        event_transition: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.hidden_size;
        let tpf = img_tokens
            .checked_div(img_frames)
            .ok_or_else(|| MovieRollError::Invariant("img_frames must be positive".to_owned()))?;
        if valid_txt_len == 0 || valid_txt_len > txt_tokens {
            return Err(MovieRollError::Invariant(format!(
                "valid_txt_len ({valid_txt_len}) outside 1..={txt_tokens}"
            )));
        }

        // 1. Image modulation & QKV + QK-RMSNorm
        let img_mod_raw = self.img_mod.forward(img_vec_ready, img_frames)?;
        let img_m = split_mod6(&img_mod_raw, img_frames, h)?;
        let img_normed =
            adaln_modulate(img, img_tokens, h, tpf, &img_m.shift_msa, &img_m.scale_msa)?;
        let img_qkv = self.img_attn_qkv.forward(&img_normed, img_tokens)?;
        let (iq_raw, ik_raw, iv) = split_qkv(&img_qkv, img_tokens, h)?;
        let iq_norm = rms_norm(
            &iq_raw,
            img_tokens * self.heads_num,
            self.head_dim,
            &self.img_attn_q_norm,
            1e-6,
        )?;
        let ik_norm = rms_norm(
            &ik_raw,
            img_tokens * self.heads_num,
            self.head_dim,
            &self.img_attn_k_norm,
            1e-6,
        )?;

        // 2. Concatenate pre-RoPE history K/V + current image K/V, then apply compact RoPE.
        let past_tokens: usize = cached_history.iter().map(|c| c.num_tokens).sum();
        let total_img_kv_tokens = past_tokens + img_tokens;
        let mut img_k_all = Vec::with_capacity(total_img_kv_tokens * h);
        let mut img_v_all = Vec::with_capacity(total_img_kv_tokens * h);
        for chunk in cached_history {
            img_k_all.extend_from_slice(&chunk.key);
            img_v_all.extend_from_slice(&chunk.value);
        }
        img_k_all.extend_from_slice(&ik_norm);
        img_v_all.extend_from_slice(&iv);

        let iq_rot =
            apply_rope_3d_interleaved(&iq_norm, img_tokens, self.heads_num, self.head_dim, q_rope)?;
        let ik_rot = apply_rope_3d_interleaved(
            &img_k_all,
            total_img_kv_tokens,
            self.heads_num,
            self.head_dim,
            k_rope,
        )?;

        // 3. Text modulation & QKV (pack only valid prefix tokens into attention).
        let txt_mod_raw = self.txt_mod.forward(txt_vec_ready, 1)?;
        let txt_m = split_mod6(&txt_mod_raw, 1, h)?;
        let txt_normed = adaln_modulate(
            txt,
            txt_tokens,
            h,
            txt_tokens,
            &txt_m.shift_msa,
            &txt_m.scale_msa,
        )?;
        let txt_valid_in = txt_normed
            .get(0..valid_txt_len * h)
            .ok_or_else(|| MovieRollError::Invariant("valid text slice OOB".to_owned()))?;
        let txt_qkv = self.txt_attn_qkv.forward(txt_valid_in, valid_txt_len)?;
        let (tq_raw, tk_raw, tv) = split_qkv(&txt_qkv, valid_txt_len, h)?;
        let tq = rms_norm(
            &tq_raw,
            valid_txt_len * self.heads_num,
            self.head_dim,
            &self.txt_attn_q_norm,
            1e-6,
        )?;
        let tk = rms_norm(
            &tk_raw,
            valid_txt_len * self.heads_num,
            self.head_dim,
            &self.txt_attn_k_norm,
            1e-6,
        )?;

        // 4. Joint KV for image queries: [past_img, cur_img, valid_txt]
        let mut full_k = Vec::with_capacity((total_img_kv_tokens + valid_txt_len) * h);
        let mut full_v = Vec::with_capacity((total_img_kv_tokens + valid_txt_len) * h);
        full_k.extend_from_slice(&ik_rot);
        full_k.extend_from_slice(&tk);
        full_v.extend_from_slice(&img_v_all);
        full_v.extend_from_slice(&tv);

        // Image attention (dense protected on event transitions)
        let img_reason = event_transition.then_some(DenseReason::EventTransition);
        let _run_dense = policy.must_run_dense(img_reason);
        let img_attn_out = multi_head_sdpa(
            &iq_rot,
            &full_k,
            &full_v,
            img_tokens,
            total_img_kv_tokens + valid_txt_len,
            self.heads_num,
            self.head_dim,
        )?;

        // Text attention (ALWAYS dense and isolated to current window `[cur_img, valid_txt]`)
        let _txt_dense = policy.must_run_dense(Some(DenseReason::TextQuery));
        let cur_kv_start = past_tokens * h;
        let cur_k = full_k
            .get(cur_kv_start..)
            .ok_or_else(|| MovieRollError::Invariant("current window K slice OOB".to_owned()))?;
        let cur_v = full_v
            .get(cur_kv_start..)
            .ok_or_else(|| MovieRollError::Invariant("current window V slice OOB".to_owned()))?;
        let txt_attn_valid = multi_head_sdpa(
            &tq,
            cur_k,
            cur_v,
            valid_txt_len,
            img_tokens + valid_txt_len,
            self.heads_num,
            self.head_dim,
        )?;

        // Pad text attention output back to `txt_tokens` with zeros.
        let mut txt_attn_out = vec![0.0_f32; txt_tokens * h];
        if let Some(dst) = txt_attn_out.get_mut(0..valid_txt_len * h) {
            dst.copy_from_slice(&txt_attn_valid);
        }

        // 5. Finish image and text streams (attn proj + gated residual + MLP + gated residual).
        let img_out = self.finish_stream(img, &img_attn_out, &img_m, img_tokens, tpf, true)?;
        let txt_out =
            self.finish_stream(txt, &txt_attn_out, &txt_m, txt_tokens, txt_tokens, false)?;
        Ok((img_out, txt_out))
    }

    /// **Timestep-0 clean-chunk KV encode path** (`EncodeCleanPass`, image-only).
    ///
    /// Returns `(next_img_hidden, pre_rope_kv_chunk)`. When `is_last_block` is `true`, skips the
    /// unneeded output projection and MLP (mirroring `packed_inference.py`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on tensor shape mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_encode_clean(
        &self,
        img: &[f32],
        img_vec_ready: &[f32],
        img_tokens: usize,
        img_frames: usize,
        q_rope: RopeSlice<'_>,
        k_rope: RopeSlice<'_>,
        cached_history: &[&KvChunk],
        is_last_block: bool,
    ) -> Result<(Vec<f32>, KvChunk)> {
        let h = self.hidden_size;
        let tpf = img_tokens
            .checked_div(img_frames)
            .ok_or_else(|| MovieRollError::Invariant("img_frames must be positive".to_owned()))?;

        let img_mod_raw = self.img_mod.forward(img_vec_ready, img_frames)?;
        let img_m = split_mod6(&img_mod_raw, img_frames, h)?;
        let img_normed =
            adaln_modulate(img, img_tokens, h, tpf, &img_m.shift_msa, &img_m.scale_msa)?;
        let img_qkv = self.img_attn_qkv.forward(&img_normed, img_tokens)?;
        let (iq_raw, ik_raw, iv) = split_qkv(&img_qkv, img_tokens, h)?;
        let iq_norm = rms_norm(
            &iq_raw,
            img_tokens * self.heads_num,
            self.head_dim,
            &self.img_attn_q_norm,
            1e-6,
        )?;
        let ik_norm = rms_norm(
            &ik_raw,
            img_tokens * self.heads_num,
            self.head_dim,
            &self.img_attn_k_norm,
            1e-6,
        )?;

        // Save pre-RoPE K (post QK-RMSNorm) and V for HieraKvCache.
        let saved = KvChunk::new(
            img_tokens,
            self.heads_num,
            self.head_dim,
            ik_norm.clone(),
            iv.clone(),
        )?;
        if is_last_block {
            return Ok((Vec::new(), saved));
        }

        let past_tokens: usize = cached_history.iter().map(|c| c.num_tokens).sum();
        let total_kv_tokens = past_tokens + img_tokens;
        let mut k_all = Vec::with_capacity(total_kv_tokens * h);
        let mut v_all = Vec::with_capacity(total_kv_tokens * h);
        for chunk in cached_history {
            k_all.extend_from_slice(&chunk.key);
            v_all.extend_from_slice(&chunk.value);
        }
        k_all.extend_from_slice(&ik_norm);
        v_all.extend_from_slice(&iv);

        let q_rot =
            apply_rope_3d_interleaved(&iq_norm, img_tokens, self.heads_num, self.head_dim, q_rope)?;
        let k_rot = apply_rope_3d_interleaved(
            &k_all,
            total_kv_tokens,
            self.heads_num,
            self.head_dim,
            k_rope,
        )?;

        let attn_out = multi_head_sdpa(
            &q_rot,
            &k_rot,
            &v_all,
            img_tokens,
            total_kv_tokens,
            self.heads_num,
            self.head_dim,
        )?;
        let next_img = self.finish_stream(img, &attn_out, &img_m, img_tokens, tpf, true)?;
        Ok((next_img, saved))
    }

    /// **Timestep-0 FBCA KV recomputation path** (`RecomputePass`, `P4`, image-only).
    ///
    /// Processes concatenated kept chunks with block-wise causal attention and returns
    /// `(next_img_hidden, per_chunk_pre_rope_kvs)`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on tensor shape mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_kv_recompute(
        &self,
        img: &[f32],
        img_vec_ready: &[f32],
        chunk_frame_counts: &[usize],
        tokens_per_frame: usize,
        rope: RopeSlice<'_>,
        is_last_block: bool,
    ) -> Result<(Vec<f32>, Vec<KvChunk>)> {
        let h = self.hidden_size;
        let total_frames: usize = chunk_frame_counts.iter().sum();
        let total_tokens = total_frames * tokens_per_frame;

        let img_mod_raw = self.img_mod.forward(img_vec_ready, total_frames)?;
        let img_m = split_mod6(&img_mod_raw, total_frames, h)?;
        let img_normed = adaln_modulate(
            img,
            total_tokens,
            h,
            tokens_per_frame,
            &img_m.shift_msa,
            &img_m.scale_msa,
        )?;
        let img_qkv = self.img_attn_qkv.forward(&img_normed, total_tokens)?;
        let (iq_raw, ik_raw, iv) = split_qkv(&img_qkv, total_tokens, h)?;
        let iq_norm = rms_norm(
            &iq_raw,
            total_tokens * self.heads_num,
            self.head_dim,
            &self.img_attn_q_norm,
            1e-6,
        )?;
        let ik_norm = rms_norm(
            &ik_raw,
            total_tokens * self.heads_num,
            self.head_dim,
            &self.img_attn_k_norm,
            1e-6,
        )?;

        // Slice pre-RoPE K/V back into per-chunk KvChunks.
        let mut saved_chunks = Vec::with_capacity(chunk_frame_counts.len());
        let mut tok_cursor = 0usize;
        let mut block_token_counts = Vec::with_capacity(chunk_frame_counts.len());
        for &frames in chunk_frame_counts {
            let toks = frames * tokens_per_frame;
            block_token_counts.push(toks);
            let start = tok_cursor * h;
            let end = (tok_cursor + toks) * h;
            let kc = ik_norm
                .get(start..end)
                .ok_or_else(|| MovieRollError::Invariant("recompute K slice OOB".to_owned()))?
                .to_vec();
            let vc = iv
                .get(start..end)
                .ok_or_else(|| MovieRollError::Invariant("recompute V slice OOB".to_owned()))?
                .to_vec();
            saved_chunks.push(KvChunk::new(toks, self.heads_num, self.head_dim, kc, vc)?);
            tok_cursor += toks;
        }

        if is_last_block {
            return Ok((Vec::new(), saved_chunks));
        }

        let q_rot =
            apply_rope_3d_interleaved(&iq_norm, total_tokens, self.heads_num, self.head_dim, rope)?;
        let k_rot =
            apply_rope_3d_interleaved(&ik_norm, total_tokens, self.heads_num, self.head_dim, rope)?;
        let attn_out = block_causal_attention(
            &q_rot,
            &k_rot,
            &iv,
            &block_token_counts,
            self.heads_num,
            self.head_dim,
        )?;
        let next_img =
            self.finish_stream(img, &attn_out, &img_m, total_tokens, tokens_per_frame, true)?;
        Ok((next_img, saved_chunks))
    }

    fn finish_stream(
        &self,
        residual: &[f32],
        attn_out: &[f32],
        m: &Mod6,
        tokens: usize,
        tokens_per_frame: usize,
        is_img: bool,
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let (proj, mlp) = if is_img {
            (&self.img_attn_proj, &self.img_mlp)
        } else {
            (&self.txt_attn_proj, &self.txt_mlp)
        };
        let proj_out = proj.forward(attn_out, tokens)?;
        let skip = apply_gated_residual(
            residual,
            &proj_out,
            tokens,
            h,
            tokens_per_frame,
            &m.gate_msa,
        )?;
        let mlp_in = adaln_modulate(
            &skip,
            tokens,
            h,
            tokens_per_frame,
            &m.shift_mlp,
            &m.scale_mlp,
        )?;
        let mlp_out = mlp.forward(&mlp_in, tokens)?;
        apply_gated_residual(&skip, &mlp_out, tokens, h, tokens_per_frame, &m.gate_mlp)
    }
}

/// Applies `SiLU(vec)` and optional `AdaLN-128` basis projection (`vec @ basis^T`) in FP32.
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] on shape mismatch.
pub fn prepare_modulation_vec(
    vec: &[f32],
    rows: usize,
    hidden_size: usize,
    adaln_basis: Option<&AdaLnBasis>,
) -> Result<Vec<f32>> {
    if vec.len() != rows * hidden_size {
        return Err(MovieRollError::Invariant(format!(
            "vec length ({}) != rows ({rows}) * hidden_size ({hidden_size})",
            vec.len()
        )));
    }
    let silu_vec: Vec<f32> = vec.iter().map(|&v| silu(v)).collect();
    let Some(basis) = adaln_basis else {
        return Ok(silu_vec);
    };
    if basis.hidden_size != hidden_size {
        return Err(MovieRollError::Invariant(format!(
            "adaln_basis hidden_size ({}) != {hidden_size}",
            basis.hidden_size
        )));
    }
    let r = basis.rank;
    let mut out = vec![0.0_f32; rows * r];
    for row in 0..rows {
        let src = silu_vec
            .get(row * hidden_size..(row + 1) * hidden_size)
            .ok_or_else(|| MovieRollError::Invariant("silu_vec row OOB".to_owned()))?;
        for k in 0..r {
            let b_row = basis
                .basis
                .get(k * hidden_size..(k + 1) * hidden_size)
                .ok_or_else(|| MovieRollError::Invariant("basis row OOB".to_owned()))?;
            let mut acc = 0.0_f64;
            for (&x, &b) in src.iter().zip(b_row.iter()) {
                acc += f64::from(x) * f64::from(b);
            }
            if let Some(dst) = out.get_mut(row * r + k) {
                *dst = acc as f32;
            }
        }
    }
    Ok(out)
}
