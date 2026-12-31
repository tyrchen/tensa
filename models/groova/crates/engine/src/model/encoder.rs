//! Bidirectional 12-layer local acoustic patch encoder (`AudioFeatureEncoder`) and projection
//! into `base_lm` space (`clade:DES-597` §4).

use crate::{
    core::{config::Qwen25Config, error::Result},
    gpu::{BufferSlice, GroovaGpu, PackedLinear, ScopedBatch, SharedBuffer, WeightLoader},
    model::qwen_lm::{Qwen25Layer, RopeTables},
};

/// Pre-allocated static scratch buffers for [`AudioFeatureEncoder`] (fixed `seq_len = patch_size +
/// 1`).
#[derive(Debug)]
pub struct EncoderScratch {
    /// Projected patch frames `[patch_size, hidden]` BF16.
    pub patch_proj: SharedBuffer,
    /// `[CLS, patch_0..patch_{P-1}]` hidden state `[P+1, hidden]` BF16.
    pub hidden: SharedBuffer,
    /// Post-RMSNorm buffer `[P+1, hidden]` BF16.
    pub norm_out: SharedBuffer,
    /// Fused QKV output `[P+1, 3 * hidden]` BF16.
    pub qkv: SharedBuffer,
    /// Split Q / K / V `[P+1, hidden]` BF16.
    pub q: SharedBuffer,
    /// Split K `[P+1, hidden]` BF16.
    pub k: SharedBuffer,
    /// Split V `[P+1, hidden]` BF16.
    pub v: SharedBuffer,
    /// Attention output `[P+1, hidden]` BF16.
    pub attn_out: SharedBuffer,
    /// Residual delta `[P+1, hidden]` BF16.
    pub delta: SharedBuffer,
    /// Fused GateUp `[P+1, 2 * ffn_dim]` BF16.
    pub gate_up: SharedBuffer,
    /// SwiGLU output `[P+1, ffn_dim]` BF16.
    pub swiglu: SharedBuffer,
    /// Final normed sequence `[P+1, hidden]` BF16 (row 0 is CLS).
    pub final_out: SharedBuffer,
}

impl EncoderScratch {
    /// Allocates reusable scratch buffers for `cfg` and `patch_size`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on allocation failure.
    pub fn new(gpu: &GroovaGpu, cfg: &Qwen25Config, patch_size: usize) -> Result<Self> {
        let seq = patch_size + 1;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        Ok(Self {
            patch_proj: gpu.alloc_buffer(patch_size * h * 2)?,
            hidden: gpu.alloc_buffer(seq * h * 2)?,
            norm_out: gpu.alloc_buffer(seq * h * 2)?,
            qkv: gpu.alloc_buffer(seq * 3 * h * 2)?,
            q: gpu.alloc_buffer(seq * h * 2)?,
            k: gpu.alloc_buffer(seq * h * 2)?,
            v: gpu.alloc_buffer(seq * h * 2)?,
            attn_out: gpu.alloc_buffer(seq * h * 2)?,
            delta: gpu.alloc_buffer(seq * h * 2)?,
            gate_up: gpu.alloc_buffer(seq * 2 * inter * 2)?,
            swiglu: gpu.alloc_buffer(seq * inter * 2)?,
            final_out: gpu.alloc_buffer(seq * h * 2)?,
        })
    }
}

/// 12-layer bidirectional Qwen2 encoder mapping one acoustic patch `[patch_size, feat_dim]` to a
/// single CLS embedding `[1, lm_hidden]` via `enc_to_lm_proj`.
#[derive(Debug)]
pub struct AudioFeatureEncoder {
    /// Encoder Qwen2 config (`h=1024, ffn=4096, heads=16, layers=12`).
    pub cfg: Qwen25Config,
    /// Acoustic latent dimension (`64`).
    pub feat_dim: usize,
    /// Frames per patch (`4`).
    pub patch_size: usize,
    special_token: SharedBuffer,
    in_proj: PackedLinear,
    layers: Vec<Qwen25Layer>,
    final_norm: SharedBuffer,
    enc_to_lm_proj: PackedLinear,
    rope: RopeTables,
}

impl AudioFeatureEncoder {
    /// Loads `feat_encoder.*` and `enc_to_lm_proj.*` from `loader`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing tensor, shape mismatch, or upload failure.
    pub fn load(
        loader: &WeightLoader,
        gpu: &GroovaGpu,
        cfg: Qwen25Config,
        feat_dim: usize,
        patch_size: usize,
        lm_hidden: usize,
        bits: Option<u8>,
    ) -> Result<Self> {
        let (special_token, _) = loader.load_bf16_buffer(gpu, "feat_encoder.special_token")?;
        let in_proj = loader.load_linear(
            gpu,
            "feat_encoder.in_proj",
            feat_dim,
            cfg.hidden_size,
            true,
            bits,
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen25Layer::load(
                loader,
                gpu,
                &format!("feat_encoder.encoder.layers.{i}"),
                &cfg,
                bits,
            )?);
        }
        let (final_norm, _) = loader.load_bf16_buffer(gpu, "feat_encoder.encoder.norm.weight")?;
        let enc_to_lm_proj = loader.load_linear(
            gpu,
            "enc_to_lm_proj",
            cfg.hidden_size,
            lm_hidden,
            true,
            bits,
        )?;
        let rope = RopeTables::build(gpu, patch_size + 1, cfg.resolved_head_dim(), cfg.rope_theta)?;

        Ok(Self {
            cfg,
            feat_dim,
            patch_size,
            special_token,
            in_proj,
            layers,
            final_norm,
            enc_to_lm_proj,
            rope,
        })
    }

    /// Total GPU weight bytes owned by this encoder.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.special_token.byte_len()
            + self.in_proj.byte_len()
            + self.layers.iter().map(Qwen25Layer::byte_len).sum::<usize>()
            + self.final_norm.byte_len()
            + self.enc_to_lm_proj.byte_len()
    }

    /// Encodes `patch_bf16[patch_size, feat_dim]` -> `lm_embed_out[1, lm_hidden]` with zero host
    /// synchronization.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on dispatch error.
    pub fn forward(
        &self,
        gpu: &GroovaGpu,
        batch: &ScopedBatch,
        scratch: &EncoderScratch,
        patch_bf16: BufferSlice<'_>,
        lm_embed_out: BufferSlice<'_>,
    ) -> Result<()> {
        let seq = self.patch_size + 1;
        let h = self.cfg.hidden_size;
        let hd = self.cfg.resolved_head_dim();
        let inter = self.cfg.intermediate_size;

        // 1. Project patch frames & prepend learned CLS token
        self.in_proj.forward(
            gpu,
            batch,
            patch_bf16,
            scratch.patch_proj.as_slice(),
            self.patch_size,
        )?;
        gpu.prepend_cls_bf16(
            batch,
            self.special_token.as_slice(),
            scratch.patch_proj.as_slice(),
            scratch.hidden.as_slice(),
            self.patch_size,
            h,
        );

        // 2. 12 bidirectional Qwen2 layers
        for (idx, layer) in self.layers.iter().enumerate() {
            if idx == 0 {
                gpu.bf16().rmsnorm_bf16(
                    batch,
                    scratch.hidden.as_slice(),
                    &layer.input_norm,
                    scratch.norm_out.as_slice(),
                    seq,
                    h,
                    self.cfg.rms_norm_eps,
                )?;
            } else {
                gpu.bf16().add_rmsnorm_bf16(
                    batch,
                    scratch.hidden.as_slice(),
                    scratch.delta.as_slice(),
                    &layer.input_norm,
                    scratch.hidden.as_slice(),
                    scratch.norm_out.as_slice(),
                    1.0,
                    seq,
                    h,
                    self.cfg.rms_norm_eps,
                )?;
            }

            layer.qkv_proj.forward(
                gpu,
                batch,
                scratch.norm_out.as_slice(),
                scratch.qkv.as_slice(),
                seq,
            )?;
            if seq <= 32 && self.cfg.num_attention_heads == self.cfg.num_key_value_heads {
                gpu.fused_rope_dit_sdpa_bf16(
                    batch,
                    scratch.qkv.as_slice(),
                    self.rope.cos.as_slice(),
                    self.rope.sin.as_slice(),
                    scratch.attn_out.as_slice(),
                    1,
                    seq,
                    self.cfg.num_attention_heads,
                    hd,
                    None,
                );
            } else {
                gpu.split_qkv_rope_kv_bf16(
                    batch,
                    scratch.qkv.as_slice(),
                    scratch.q.as_slice(),
                    scratch.k.as_slice(),
                    scratch.v.as_slice(),
                    self.rope.cos.as_slice(),
                    self.rope.sin.as_slice(),
                    None,
                    1,
                    seq,
                    self.cfg.num_attention_heads,
                    self.cfg.num_key_value_heads,
                    hd,
                    0,
                    true,
                    false,
                );
                gpu.dit_sdpa_bf16(
                    batch,
                    scratch.q.as_slice(),
                    scratch.k.as_slice(),
                    scratch.v.as_slice(),
                    scratch.attn_out.as_slice(),
                    1,
                    seq,
                    self.cfg.num_attention_heads,
                    hd,
                    None,
                );
            }
            layer.o_proj.forward(
                gpu,
                batch,
                scratch.attn_out.as_slice(),
                scratch.delta.as_slice(),
                seq,
            )?;
            gpu.bf16().add_rmsnorm_bf16(
                batch,
                scratch.hidden.as_slice(),
                scratch.delta.as_slice(),
                &layer.post_attn_norm,
                scratch.hidden.as_slice(),
                scratch.norm_out.as_slice(),
                1.0,
                seq,
                h,
                self.cfg.rms_norm_eps,
            )?;
            layer.gate_up_proj.forward(
                gpu,
                batch,
                scratch.norm_out.as_slice(),
                scratch.gate_up.as_slice(),
                seq,
            )?;
            gpu.bf16().swiglu_split_bf16(
                batch,
                scratch.gate_up.as_slice(),
                scratch.swiglu.as_slice(),
                seq,
                inter,
            )?;
            layer.down_proj.forward(
                gpu,
                batch,
                scratch.swiglu.as_slice(),
                scratch.delta.as_slice(),
                seq,
            )?;
        }

        // 3. Final RMSNorm -> CLS token (row 0 = first `h` elements) -> enc_to_lm_proj
        gpu.bf16().add_rmsnorm_bf16(
            batch,
            scratch.hidden.as_slice(),
            scratch.delta.as_slice(),
            &self.final_norm,
            scratch.hidden.as_slice(),
            scratch.final_out.as_slice(),
            1.0,
            seq,
            h,
            self.cfg.rms_norm_eps,
        )?;
        self.enc_to_lm_proj.forward(
            gpu,
            batch,
            scratch.final_out.subslice(0, h * 2)?,
            lm_embed_out,
            1,
        )?;
        Ok(())
    }
}
