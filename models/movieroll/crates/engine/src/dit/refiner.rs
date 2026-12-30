//! Auxiliary MovieRoll DiT input/output modules: `TimestepEmbedder`, `PatchEmbed1x1x1`,
//! `SingleTokenRefiner`, `ByT5Mapper`, and `FinalLayer` (`clade:DES-578` §2).

use crate::{
    backend::{
        MovieRollLinear, apply_gated_residual, gelu_tanh, layer_norm_affine, layer_norm_no_affine,
        multi_head_sdpa, silu,
    },
    core::{
        error::{MovieRollError, Result},
        quant::sinusoidal_timestep_embedding,
    },
};

/// Maps scalar timesteps `t in [0, 1000]` to `[T, hidden_size]` via sinusoidal embedding + 2-layer
/// SiLU MLP.
#[derive(Debug, Clone)]
pub struct TimestepEmbedder {
    /// Sinusoidal embedding width (`256` in MovieRoll / HunyuanVideo-1.5).
    pub frequency_dim: usize,
    /// First linear layer (`frequency_dim -> hidden_size`).
    pub mlp_0: MovieRollLinear,
    /// Second linear layer (`hidden_size -> hidden_size`).
    pub mlp_2: MovieRollLinear,
}

impl TimestepEmbedder {
    /// Embeds `timesteps` into `[timesteps.len(), hidden_size]`.
    ///
    /// # Errors
    /// Propagates embedding or linear errors.
    pub fn forward(&self, timesteps: &[f32]) -> Result<Vec<f32>> {
        let sin_emb = sinusoidal_timestep_embedding(timesteps, self.frequency_dim)?;
        let mut h = self.mlp_0.forward(&sin_emb, timesteps.len())?;
        for v in &mut h {
            *v = silu(*v);
        }
        self.mlp_2.forward(&h, timesteps.len())
    }
}

/// `patch_size = [1, 1, 1]` latent patch embedding (`Conv3d(2 * C + 1, hidden, kernel=1)` =
/// pointwise linear).
#[derive(Debug, Clone)]
pub struct PatchEmbed1x1x1 {
    /// Raw latent channels (`32`).
    pub in_channels: usize,
    /// Pointwise projection (`2 * in_channels + 1 -> hidden_size`).
    pub proj: MovieRollLinear,
}

impl PatchEmbed1x1x1 {
    /// Packs `[latents, zeros_cond, zero_mask]` (`2 * C + 1` channels) per token and projects to
    /// `hidden_size`.
    ///
    /// Matches MovieRoll's `prepare_latent_concat` + `PatchEmbed`: both T2V and I2V pass zeros in
    /// the condition & mask channels (I2V anchors live in KV cache chunk 0).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on shape mismatch.
    pub fn forward_latents(&self, latents: &[f32], num_tokens: usize) -> Result<Vec<f32>> {
        let c = self.in_channels;
        if latents.len() != num_tokens * c {
            return Err(MovieRollError::Invariant(format!(
                "PatchEmbed input length ({}) != num_tokens ({num_tokens}) * in_channels ({c})",
                latents.len()
            )));
        }
        let concat_c = 2 * c + 1;
        let mut packed = vec![0.0_f32; num_tokens * concat_c];
        for t in 0..num_tokens {
            if let (Some(src), Some(dst)) = (
                latents.get(t * c..(t + 1) * c),
                packed.get_mut(t * concat_c..t * concat_c + c),
            ) {
                dst.copy_from_slice(src);
            }
        }
        self.proj.forward(&packed, num_tokens)
    }
}

/// One block inside `SingleTokenRefiner` (`IndividualTokenRefinerBlock`).
#[derive(Debug, Clone)]
pub struct TokenRefinerBlock {
    /// Hidden size (`2048`).
    pub hidden_size: usize,
    /// Head count (`16`).
    pub heads_num: usize,
    /// Pre-attention affine LayerNorm weight & bias.
    pub norm1_w: Vec<f32>,
    /// Pre-attention affine LayerNorm bias.
    pub norm1_b: Vec<f32>,
    /// Self-attention QKV linear.
    pub qkv: MovieRollLinear,
    /// Self-attention output linear.
    pub proj: MovieRollLinear,
    /// Pre-MLP affine LayerNorm weight.
    pub norm2_w: Vec<f32>,
    /// Pre-MLP affine LayerNorm bias.
    pub norm2_b: Vec<f32>,
    /// MLP up projection.
    pub mlp_fc1: MovieRollLinear,
    /// MLP down projection.
    pub mlp_fc2: MovieRollLinear,
    /// Zero-initialized 2-gate AdaLN modulation (`hidden -> 2 * hidden`).
    pub adaln_mod: MovieRollLinear,
}

impl TokenRefinerBlock {
    /// Runs one token-refiner self-attention + FFN block over `[valid_len, hidden_size]`.
    ///
    /// # Errors
    /// Propagates norm/linear/attention errors.
    pub fn forward(&self, x: &[f32], c: &[f32], valid_len: usize) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let head_dim = h / self.heads_num;
        let c_silu: Vec<f32> = c.iter().map(|&v| silu(v)).collect();
        let gates = self.adaln_mod.forward(&c_silu, 1)?;
        let gate_msa = gates
            .get(0..h)
            .ok_or_else(|| MovieRollError::Invariant("refiner gate_msa OOB".to_owned()))?;
        let gate_mlp = gates
            .get(h..2 * h)
            .ok_or_else(|| MovieRollError::Invariant("refiner gate_mlp OOB".to_owned()))?;

        let n1 = layer_norm_affine(x, valid_len, h, &self.norm1_w, Some(&self.norm1_b), 1e-6)?;
        let qkv = self.qkv.forward(&n1, valid_len)?;
        let mut q = Vec::with_capacity(valid_len * h);
        let mut k = Vec::with_capacity(valid_len * h);
        let mut v = Vec::with_capacity(valid_len * h);
        for t in 0..valid_len {
            let base = t * 3 * h;
            if let (Some(qs), Some(ks), Some(vs)) = (
                qkv.get(base..base + h),
                qkv.get(base + h..base + 2 * h),
                qkv.get(base + 2 * h..base + 3 * h),
            ) {
                q.extend_from_slice(qs);
                k.extend_from_slice(ks);
                v.extend_from_slice(vs);
            }
        }
        let attn = multi_head_sdpa(&q, &k, &v, valid_len, valid_len, self.heads_num, head_dim)?;
        let proj = self.proj.forward(&attn, valid_len)?;
        let skip = apply_gated_residual(x, &proj, valid_len, h, valid_len, gate_msa)?;

        let n2 = layer_norm_affine(
            &skip,
            valid_len,
            h,
            &self.norm2_w,
            Some(&self.norm2_b),
            1e-6,
        )?;
        let mut mlp_h = self.mlp_fc1.forward(&n2, valid_len)?;
        for val in &mut mlp_h {
            *val = silu(*val);
        }
        let mlp_out = self.mlp_fc2.forward(&mlp_h, valid_len)?;
        apply_gated_residual(&skip, &mlp_out, valid_len, h, valid_len, gate_mlp)
    }
}

/// Refines `Qwen2.5-VL` text embeddings (`3584 -> hidden_size`) conditioned on timestep and
/// masked-mean text context (`SingleTokenRefiner`).
#[derive(Debug, Clone)]
pub struct SingleTokenRefiner {
    /// Hidden size (`2048`).
    pub hidden_size: usize,
    /// Input linear (`text_states_dim -> hidden_size`).
    pub input_embedder: MovieRollLinear,
    /// Timestep embedder for text conditioning.
    pub t_embedder: TimestepEmbedder,
    /// Context MLP (`text_states_dim -> hidden_size -> SiLU -> hidden_size`).
    pub c_linear_1: MovieRollLinear,
    /// Second context MLP layer.
    pub c_linear_2: MovieRollLinear,
    /// Refiner blocks (2 layers in HunyuanVideo-1.5 / MovieRoll).
    pub blocks: Vec<TokenRefinerBlock>,
}

impl SingleTokenRefiner {
    /// Projects and refines `valid_len` text tokens `[valid_len, text_states_dim] -> [valid_len,
    /// hidden_size]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `valid_len == 0` or shapes mismatch.
    pub fn forward(
        &self,
        text_states: &[f32],
        valid_len: usize,
        timestep: f32,
    ) -> Result<Vec<f32>> {
        if valid_len == 0 {
            return Err(MovieRollError::Invariant(
                "SingleTokenRefiner requires valid_len >= 1".to_owned(),
            ));
        }
        let in_dim = self.input_embedder.in_features;
        if text_states.len() < valid_len * in_dim {
            return Err(MovieRollError::Invariant(
                "text_states shorter than valid_len * in_dim".to_owned(),
            ));
        }
        let valid_slice = text_states
            .get(0..valid_len * in_dim)
            .ok_or_else(|| MovieRollError::Invariant("text_states slice OOB".to_owned()))?;
        let mut mean_ctx = vec![0.0_f32; in_dim];
        let inv = 1.0 / (valid_len as f32);
        for t in 0..valid_len {
            if let Some(row) = valid_slice.get(t * in_dim..(t + 1) * in_dim) {
                for (m, &v) in mean_ctx.iter_mut().zip(row.iter()) {
                    *m += v * inv;
                }
            }
        }
        let t_emb = self.t_embedder.forward(&[timestep])?;
        let mut c_h = self.c_linear_1.forward(&mean_ctx, 1)?;
        for v in &mut c_h {
            *v = silu(*v);
        }
        let c_emb = self.c_linear_2.forward(&c_h, 1)?;
        let c: Vec<f32> = t_emb
            .iter()
            .zip(c_emb.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        let mut x = self.input_embedder.forward(valid_slice, valid_len)?;
        for block in &self.blocks {
            x = block.forward(&x, &c, valid_len)?;
        }
        Ok(x)
    }
}

/// Projects optional ByT5 glyph token states (`1472 -> hidden_size`) into the joint text stream.
#[derive(Debug, Clone)]
pub struct ByT5Mapper {
    /// First linear (`in_dim -> hidden_dim`).
    pub fc1: MovieRollLinear,
    /// Second linear (`hidden_dim -> out_dim`).
    pub fc2: MovieRollLinear,
    /// Output projection (`out_dim -> hidden_size`).
    pub fc3: MovieRollLinear,
    /// Final LayerNorm weight.
    pub norm_w: Vec<f32>,
    /// Final LayerNorm bias.
    pub norm_b: Vec<f32>,
}

impl ByT5Mapper {
    /// Maps `[tokens, in_dim]` ByT5 hidden states into `[tokens, hidden_size]`, applying input
    /// `LayerNorm(in_dim)` before `fc1 -> GELU -> fc2 -> GELU -> fc3` (matching HunyuanVideo-1.5 /
    /// MovieRoll `ByT5Mapper`).
    ///
    /// # Errors
    /// Propagates linear/norm errors.
    pub fn forward(&self, x: &[f32], tokens: usize) -> Result<Vec<f32>> {
        if tokens == 0 {
            return Ok(Vec::new());
        }
        let normed = layer_norm_affine(
            x,
            tokens,
            self.fc1.in_features,
            &self.norm_w,
            Some(&self.norm_b),
            1e-6,
        )?;
        let mut h = self.fc1.forward(&normed, tokens)?;
        for v in &mut h {
            *v = gelu_tanh(*v);
        }
        let mut mid = self.fc2.forward(&h, tokens)?;
        for v in &mut mid {
            *v = gelu_tanh(*v);
        }
        self.fc3.forward(&mid, tokens)
    }
}

/// Final AdaLN output head (`LayerNorm -> modulate -> Linear(hidden -> out_channels)`).
#[derive(Debug, Clone)]
pub struct FinalLayer {
    /// Hidden dimension (`2048`).
    pub hidden_size: usize,
    /// Output channel dimension (`32`).
    pub out_channels: usize,
    /// AdaLN modulation linear (`hidden_size -> 2 * hidden_size`, predicts `[shift, scale]`).
    pub adaln_mod: MovieRollLinear,
    /// Output linear projection (`hidden_size -> out_channels`).
    pub linear: MovieRollLinear,
}

impl FinalLayer {
    /// Produces velocity predictions `[img_tokens, out_channels]` from final image hidden states.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on shape mismatch.
    pub fn forward(
        &self,
        img: &[f32],
        vec: &[f32],
        img_tokens: usize,
        img_frames: usize,
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let tpf = img_tokens
            .checked_div(img_frames)
            .ok_or_else(|| MovieRollError::Invariant("img_frames must be positive".to_owned()))?;
        let vec_silu: Vec<f32> = vec.iter().map(|&v| silu(v)).collect();
        let mod_out = self.adaln_mod.forward(&vec_silu, img_frames)?;
        let mut normed = layer_norm_no_affine(img, img_tokens, h, 1e-6)?;
        for r in 0..img_tokens {
            let f = r / tpf;
            let shift_base = f * 2 * h;
            let scale_base = shift_base + h;
            if let (Some(row), Some(sh), Some(sc)) = (
                normed.get_mut(r * h..(r + 1) * h),
                mod_out.get(shift_base..shift_base + h),
                mod_out.get(scale_base..scale_base + h),
            ) {
                for ((v, &s_val), &sh_val) in row.iter_mut().zip(sc.iter()).zip(sh.iter()) {
                    *v = *v * (1.0 + s_val) + sh_val;
                }
            }
        }
        self.linear.forward(&normed, img_tokens)
    }
}
