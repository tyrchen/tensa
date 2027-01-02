//! Wan 2.2 DiT transformer block (`WanDitBlock`), reusable activation scratch (`WanDitScratch`),
//! split-timestep AdaLN-Zero / gate modulation helpers, and unified BF16 / CUDA-FP8 block runner.
use tensa_core::SafetensorsRepo;

use crate::core::{
    LoraMergeScratch, PreloadedLinear, Result, ScopedBatch, SharedBuffer, WanDitConfig, WanGpu,
    WanLinear, WanLoraSet,
};

/// Modulation slice descriptor supporting optional split-timestep prefix (`t = 0` on frame 0 for
/// `Wan2.2-TI2V-5B` I2V conditioning).
#[derive(Clone, Copy)]
pub(super) struct SplitMod<'a> {
    pub(super) mod_t: &'a SharedBuffer,
    pub(super) base_bytes: usize,
    pub(super) mod_zero: Option<(&'a SharedBuffer, usize)>,
    pub(super) zero_prefix: usize,
    pub(super) seq_len: usize,
    pub(super) dim: usize,
}

impl<'a> SplitMod<'a> {
    fn for_each_segment(
        &self,
        mut f: impl FnMut(usize, usize, usize, &'a SharedBuffer, usize) -> Result<()>,
    ) -> Result<()> {
        if let Some((mz, mz_base)) = self.mod_zero
            && self.zero_prefix > 0
            && self.zero_prefix < self.seq_len
        {
            let z_bytes = self.zero_prefix * self.dim * 2;
            let r_bytes = (self.seq_len - self.zero_prefix) * self.dim * 2;
            f(0, z_bytes, self.zero_prefix, mz, mz_base)?;
            f(
                z_bytes,
                r_bytes,
                self.seq_len - self.zero_prefix,
                self.mod_t,
                self.base_bytes,
            )
        } else {
            f(
                0,
                self.seq_len * self.dim * 2,
                self.seq_len,
                self.mod_t,
                self.base_bytes,
            )
        }
    }

    /// Encodes AdaLN modulation `(shift_slot, scale_slot)` on `x_buf -> out_buf`.
    pub(super) fn encode_adaln(
        &self,
        gpu: &WanGpu,
        batch: &ScopedBatch,
        x_buf: &SharedBuffer,
        out_buf: &SharedBuffer,
        (shift_slot, scale_slot): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let d = self.dim;
        self.for_each_segment(|off, len, rows, m_buf, m_base| {
            let shift = m_buf.subslice(m_base + shift_slot * d * 4, d * 4)?;
            let scale = m_buf.subslice(m_base + scale_slot * d * 4, d * 4)?;
            gpu.adaln_modulate_bf16(
                batch,
                x_buf.subslice(off, len)?,
                shift,
                scale,
                out_buf.subslice(off, len)?,
                rows,
                d,
                eps,
            )
        })
    }

    /// Encodes gated residual `x_buf += gate * h_buf` for `gate_slot`.
    pub(super) fn encode_gate(
        &self,
        gpu: &WanGpu,
        batch: &ScopedBatch,
        x_buf: &SharedBuffer,
        h_buf: &SharedBuffer,
        gate_slot: usize,
    ) -> Result<()> {
        let d = self.dim;
        self.for_each_segment(|off, len, rows, m_buf, m_base| {
            let gate = m_buf.subslice(m_base + gate_slot * d * 4, d * 4)?;
            gpu.gate_residual_bf16(
                batch,
                x_buf.subslice(off, len)?,
                h_buf.subslice(off, len)?,
                gate,
                rows,
                d,
            )
        })
    }
}

/// Uploads contiguous `[blocks.len(), 6 * dim]` block modulation vectors (`block.modulation + e0`).
pub(super) fn upload_block_mods(
    gpu: &WanGpu,
    blocks: &[&WanDitBlock],
    e0_f32: &[f32],
    dim: usize,
) -> Result<SharedBuffer> {
    let n = 6 * dim;
    let mut mods = Vec::with_capacity(blocks.len() * n);
    for block in blocks {
        for i in 0..n {
            mods.push(block.modulation[i] + e0_f32[i]);
        }
    }
    gpu.buffer_from_slice(&mods)
}

/// Encodes `RMSNorm(Q) -> RMSNorm(K) -> optional 3D RoPE(Q, K) -> SDPA(Q, K, V)` for both
/// self-attention and cross-attention inside a single open `ScopedBatch`.
#[allow(clippy::too_many_arguments)]
fn encode_qk_norm_sdpa(
    gpu: &WanGpu,
    batch: &ScopedBatch,
    cfg: &WanDitConfig,
    q: &SharedBuffer,
    k: &SharedBuffer,
    v: &SharedBuffer,
    norm_q: &SharedBuffer,
    norm_k: &SharedBuffer,
    rope: Option<(&SharedBuffer, &SharedBuffer)>,
    attn_out: &SharedBuffer,
    q_len: usize,
    kv_len: usize,
) -> Result<()> {
    let scale = (cfg.head_dim as f32).sqrt().recip();
    gpu.rmsnorm_bf16(
        batch,
        q.as_slice(),
        norm_q,
        q.as_slice(),
        q_len,
        cfg.dim,
        cfg.eps,
    )?;
    gpu.rmsnorm_bf16(
        batch,
        k.as_slice(),
        norm_k,
        k.as_slice(),
        kv_len,
        cfg.dim,
        cfg.eps,
    )?;
    if let Some((cos_buf, sin_buf)) = rope {
        gpu.rope_3d_bf16(
            batch,
            q.as_slice(),
            cos_buf,
            sin_buf,
            q_len,
            cfg.num_heads,
            cfg.head_dim,
        )?;
        gpu.rope_3d_bf16(
            batch,
            k.as_slice(),
            cos_buf,
            sin_buf,
            kv_len,
            cfg.num_heads,
            cfg.head_dim,
        )?;
    }
    gpu.sdpa_bf16(
        batch,
        q.as_slice(),
        k.as_slice(),
        v.as_slice(),
        None,
        None,
        attn_out.as_slice(),
        q_len,
        kv_len,
        cfg.num_heads,
        cfg.head_dim,
        scale,
    )
}

/// Unified execution runner for [`WanDitBlock`] executing either a single coalesced `ScopedBatch`
/// (Metal / small CUDA) or the CUDA FP8 Tensor Core fast path (`#[cfg(feature = "cuda")]`).
enum BlockRunner<'a> {
    SingleBatch {
        gpu: &'a WanGpu,
        batch: ScopedBatch,
    },
    #[cfg(feature = "cuda")]
    FastFp8 {
        gpu: &'a WanGpu,
        batch: Option<ScopedBatch>,
        x_fp8: &'a SharedBuffer,
        x_scale: &'a SharedBuffer,
    },
}

impl<'a> BlockRunner<'a> {
    fn new(
        gpu: &'a WanGpu,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] scratch: &'a WanDitScratch,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] seq_len: usize,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if gpu.has_native_fp8_tensor_cores() || seq_len >= 64 {
            return Ok(Self::FastFp8 {
                gpu,
                batch: None,
                x_fp8: &scratch.x_fp8,
                x_scale: &scratch.x_scale,
            });
        }
        Ok(Self::SingleBatch {
            gpu,
            batch: gpu.begin_batch()?,
        })
    }

    fn with_batch(&mut self, f: impl FnOnce(&ScopedBatch) -> Result<()>) -> Result<()> {
        match self {
            Self::SingleBatch { batch, .. } => f(batch),
            #[cfg(feature = "cuda")]
            Self::FastFp8 { gpu, batch, .. } => {
                let b = match batch {
                    Some(b) => b,
                    None => batch.insert(gpu.begin_batch()?),
                };
                f(b)
            }
        }
    }

    fn linear(
        &mut self,
        w: &WanLinear,
        src: &SharedBuffer,
        dst: &SharedBuffer,
        rows: usize,
    ) -> Result<()> {
        match self {
            Self::SingleBatch { gpu, batch } => {
                w.forward(gpu, batch, src.as_slice(), dst.as_slice(), rows)
            }
            #[cfg(feature = "cuda")]
            Self::FastFp8 {
                gpu,
                batch,
                x_fp8,
                x_scale,
            } => {
                if let Some(b) = batch.take() {
                    let _ = b.commit_async();
                }
                w.forward_fast_fp8_stream(gpu, src, dst, x_fp8, x_scale, rows)
            }
        }
    }

    fn linear_shared_input(
        &mut self,
        src: &SharedBuffer,
        rows: usize,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] cols: usize,
        targets: &[(&WanLinear, &SharedBuffer)],
    ) -> Result<()> {
        match self {
            Self::SingleBatch { gpu, batch } => {
                for &(w, dst) in targets {
                    w.forward(gpu, batch, src.as_slice(), dst.as_slice(), rows)?;
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Self::FastFp8 {
                gpu,
                batch,
                x_fp8,
                x_scale,
            } => {
                if gpu.has_native_fp8_tensor_cores() {
                    let b = match batch {
                        Some(b) => b,
                        None => batch.insert(gpu.begin_batch()?),
                    };
                    gpu.ops().bf16_quant_to_fp8_dynamic(
                        b,
                        src.as_slice(),
                        x_scale.as_slice(),
                        x_fp8.as_slice(),
                        rows * cols,
                    )?;
                }
                if let Some(b) = batch.take() {
                    let _ = b.commit_async();
                }
                for &(w, dst) in targets {
                    w.forward_fast_fp8_prequantized(gpu, src, x_fp8, x_scale, dst, rows)?;
                }
                Ok(())
            }
        }
    }

    fn finish(self, sync: bool) -> Result<()> {
        let batch = match self {
            Self::SingleBatch { batch, .. } => Some(batch),
            #[cfg(feature = "cuda")]
            Self::FastFp8 { batch, .. } => batch,
        };
        if let Some(b) = batch {
            if sync {
                b.commit_and_wait()?;
            } else {
                let _ = b.commit_async();
            }
        }
        Ok(())
    }
}

/// CPU-staged Wan DiT block weights shared between single-block [`WanDitBlock::load_with_scratch`]
/// and the multi-threaded producer-consumer loader in [`super::WanDitModel::load`].
pub(super) struct PreloadedDitBlock {
    pub(super) idx: usize,
    modulation: Vec<f32>,
    self_q: PreloadedLinear,
    self_k: PreloadedLinear,
    self_v: PreloadedLinear,
    self_o: PreloadedLinear,
    self_norm_q: Vec<f32>,
    self_norm_k: Vec<f32>,
    norm3_weight: Vec<f32>,
    norm3_bias: Vec<f32>,
    cross_q: PreloadedLinear,
    cross_k: PreloadedLinear,
    cross_v: PreloadedLinear,
    cross_o: PreloadedLinear,
    cross_norm_q: Vec<f32>,
    cross_norm_k: Vec<f32>,
    ffn_0: PreloadedLinear,
    ffn_2: PreloadedLinear,
}

impl PreloadedDitBlock {
    pub(super) fn read(
        repo: &SafetensorsRepo,
        idx: usize,
        lora: Option<&WanLoraSet>,
    ) -> Result<Self> {
        let p = format!("blocks.{idx}");
        let lin = |sub: &str| PreloadedLinear::read_from_repo(repo, &format!("{p}.{sub}"), lora);
        let vec = |sub: &str| repo.load_f32_vec(&format!("{p}.{sub}"));
        Ok(Self {
            idx,
            modulation: vec("modulation")?,
            self_q: lin("self_attn.q")?,
            self_k: lin("self_attn.k")?,
            self_v: lin("self_attn.v")?,
            self_o: lin("self_attn.o")?,
            self_norm_q: vec("self_attn.norm_q.weight")?,
            self_norm_k: vec("self_attn.norm_k.weight")?,
            norm3_weight: vec("norm3.weight")?,
            norm3_bias: vec("norm3.bias")?,
            cross_q: lin("cross_attn.q")?,
            cross_k: lin("cross_attn.k")?,
            cross_v: lin("cross_attn.v")?,
            cross_o: lin("cross_attn.o")?,
            cross_norm_q: vec("cross_attn.norm_q.weight")?,
            cross_norm_k: vec("cross_attn.norm_k.weight")?,
            ffn_0: lin("ffn.0")?,
            ffn_2: lin("ffn.2")?,
        })
    }

    pub(super) fn upload(
        self,
        gpu: &WanGpu,
        scratch: &mut LoraMergeScratch,
    ) -> Result<WanDitBlock> {
        Ok(WanDitBlock {
            modulation: self.modulation,
            self_q: self.self_q.upload_async(gpu, scratch)?,
            self_k: self.self_k.upload_async(gpu, scratch)?,
            self_v: self.self_v.upload_async(gpu, scratch)?,
            self_o: self.self_o.upload_async(gpu, scratch)?,
            self_norm_q: gpu.buffer_from_f32_as_bf16(&self.self_norm_q)?,
            self_norm_k: gpu.buffer_from_f32_as_bf16(&self.self_norm_k)?,
            norm3_weight: gpu.buffer_from_f32_as_bf16(&self.norm3_weight)?,
            norm3_bias: gpu.buffer_from_f32_as_bf16(&self.norm3_bias)?,
            cross_q: self.cross_q.upload_async(gpu, scratch)?,
            cross_k: self.cross_k.upload_async(gpu, scratch)?,
            cross_v: self.cross_v.upload_async(gpu, scratch)?,
            cross_o: self.cross_o.upload_async(gpu, scratch)?,
            cross_norm_q: gpu.buffer_from_f32_as_bf16(&self.cross_norm_q)?,
            cross_norm_k: gpu.buffer_from_f32_as_bf16(&self.cross_norm_k)?,
            ffn_0: self.ffn_0.upload_async(gpu, scratch)?,
            ffn_2: self.ffn_2.upload_async(gpu, scratch)?,
        })
    }
}

/// One Wan 2.2 transformer block (`blocks.{i}`).
#[derive(Debug)]
pub struct WanDitBlock {
    /// Block modulation parameter `[6, dim]` in `f32` (`shift_msa, scale_msa, gate_msa, shift_mlp,
    /// scale_mlp, gate_mlp`).
    pub modulation: Vec<f32>,
    /// Self-attention projections & full-dim Q/K RMSNorms.
    pub self_q: WanLinear,
    /// Self-attention K projection.
    pub self_k: WanLinear,
    /// Self-attention V projection.
    pub self_v: WanLinear,
    /// Self-attention O projection.
    pub self_o: WanLinear,
    /// Self-attention Q RMSNorm weight `[dim]` (BF16).
    pub self_norm_q: SharedBuffer,
    /// Self-attention K RMSNorm weight `[dim]` (BF16).
    pub self_norm_k: SharedBuffer,
    /// Cross-attention affine LayerNorm weight `[dim]` (BF16).
    pub norm3_weight: SharedBuffer,
    /// Cross-attention affine LayerNorm bias `[dim]` (BF16).
    pub norm3_bias: SharedBuffer,
    /// Cross-attention Q projection.
    pub cross_q: WanLinear,
    /// Cross-attention K projection.
    pub cross_k: WanLinear,
    /// Cross-attention V projection.
    pub cross_v: WanLinear,
    /// Cross-attention O projection.
    pub cross_o: WanLinear,
    /// Cross-attention Q RMSNorm weight `[dim]` (BF16).
    pub cross_norm_q: SharedBuffer,
    /// Cross-attention K RMSNorm weight `[dim]` (BF16).
    pub cross_norm_k: SharedBuffer,
    /// FFN expansion (`dim -> ffn_dim`).
    pub ffn_0: WanLinear,
    /// FFN projection (`ffn_dim -> dim`).
    pub ffn_2: WanLinear,
}

impl WanDitBlock {
    /// Loads block `layer_idx` from a ComfyUI/official Wan 2.2 safetensors repo.
    ///
    /// # Errors
    /// Returns [`crate::core::WanError::Weight`] if any required tensor is missing.
    pub fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        layer_idx: usize,
        lora: Option<&WanLoraSet>,
    ) -> Result<Self> {
        let mut scratch = LoraMergeScratch::default();
        let block = Self::load_with_scratch(gpu, repo, layer_idx, lora, &mut scratch)?;
        scratch.finish(gpu)?;
        Ok(block)
    }

    /// Loads block `layer_idx`, reusing GPU LoRA merge scratch buffers across blocks.
    ///
    /// # Errors
    /// Returns [`crate::core::WanError::Weight`] if any required tensor is missing.
    pub fn load_with_scratch(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        layer_idx: usize,
        lora: Option<&WanLoraSet>,
        scratch: &mut LoraMergeScratch,
    ) -> Result<Self> {
        PreloadedDitBlock::read(repo, layer_idx, lora)?.upload(gpu, scratch)
    }

    /// Runs one Wan 2.2 transformer block in-place on `x_buf` (`[seq_len, dim]` BF16) given
    /// `ctx_buf` (`[text_len, dim]` BF16), precomputed 3D RoPE tables, and `e0` (`[6, dim]` FP32
    /// timestep projection), waiting for completion.
    ///
    /// # Errors
    /// Returns [`crate::core::WanError`] on GPU execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place(
        &self,
        gpu: &WanGpu,
        cfg: &WanDitConfig,
        x_buf: &SharedBuffer,
        ctx_buf: &SharedBuffer,
        cos_buf: &SharedBuffer,
        sin_buf: &SharedBuffer,
        e0_f32: &[f32],
        e0_zero_f32: Option<&[f32]>,
        zero_prefix: usize,
        seq_len: usize,
        text_len: usize,
        scratch: &WanDitScratch,
    ) -> Result<()> {
        let mod_buf = upload_block_mods(gpu, &[self], e0_f32, cfg.dim)?;
        let mod_zero_buf = match e0_zero_f32 {
            Some(ez) if zero_prefix > 0 && zero_prefix < seq_len => {
                Some(upload_block_mods(gpu, &[self], ez, cfg.dim)?)
            }
            _ => None,
        };
        let split_mod = SplitMod {
            mod_t: &mod_buf,
            base_bytes: 0,
            mod_zero: mod_zero_buf.as_ref().map(|b| (b, 0)),
            zero_prefix,
            seq_len,
            dim: cfg.dim,
        };
        self.forward_in_place_preuploaded(
            gpu, cfg, x_buf, ctx_buf, cos_buf, sin_buf, split_mod, text_len, scratch, true,
        )
    }

    /// Runs one Wan 2.2 transformer block using pre-uploaded modulation buffers. When `sync` is
    /// `false`, submits all kernels asynchronously onto the stream so all 30/40 blocks pipeline
    /// without per-layer host synchronization stalls.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_in_place_preuploaded(
        &self,
        gpu: &WanGpu,
        cfg: &WanDitConfig,
        x_buf: &SharedBuffer,
        ctx_buf: &SharedBuffer,
        cos_buf: &SharedBuffer,
        sin_buf: &SharedBuffer,
        split_mod: SplitMod<'_>,
        text_len: usize,
        scratch: &WanDitScratch,
        sync: bool,
    ) -> Result<()> {
        let (d, ffn_d, seq_len) = (cfg.dim, cfg.ffn_dim, split_mod.seq_len);
        let mut runner = BlockRunner::new(gpu, scratch, seq_len)?;

        // 1. Self-Attention: AdaLN -> Q/K/V -> QK-Norm + 3D RoPE + SDPA -> O
        runner.with_batch(|b| {
            split_mod.encode_adaln(gpu, b, x_buf, &scratch.norm, (0, 1), cfg.eps)
        })?;
        runner.linear_shared_input(
            &scratch.norm,
            seq_len,
            d,
            &[
                (&self.self_q, &scratch.q),
                (&self.self_k, &scratch.k),
                (&self.self_v, &scratch.v),
            ],
        )?;
        runner.with_batch(|b| {
            encode_qk_norm_sdpa(
                gpu,
                b,
                cfg,
                &scratch.q,
                &scratch.k,
                &scratch.v,
                &self.self_norm_q,
                &self.self_norm_k,
                Some((cos_buf, sin_buf)),
                &scratch.attn,
                seq_len,
                seq_len,
            )
        })?;
        runner.linear(&self.self_o, &scratch.attn, &scratch.proj, seq_len)?;

        // 2. Cross-Attention: gate residual + norm3(x) -> Q(x), K/V(ctx) -> QK-Norm + SDPA -> O
        runner.with_batch(|b| {
            split_mod.encode_gate(gpu, b, x_buf, &scratch.proj, 2)?;
            gpu.layernorm_bf16(
                b,
                x_buf.as_slice(),
                Some(&self.norm3_weight),
                Some(&self.norm3_bias),
                scratch.norm.as_slice(),
                seq_len,
                d,
                cfg.eps,
            )
        })?;
        runner.linear(&self.cross_q, &scratch.norm, &scratch.q, seq_len)?;
        runner.linear_shared_input(
            ctx_buf,
            text_len,
            d,
            &[
                (&self.cross_k, &scratch.ctx_k),
                (&self.cross_v, &scratch.ctx_v),
            ],
        )?;
        runner.with_batch(|b| {
            encode_qk_norm_sdpa(
                gpu,
                b,
                cfg,
                &scratch.q,
                &scratch.ctx_k,
                &scratch.ctx_v,
                &self.cross_norm_q,
                &self.cross_norm_k,
                None,
                &scratch.attn,
                seq_len,
                text_len,
            )
        })?;
        runner.linear(&self.cross_o, &scratch.attn, &scratch.proj, seq_len)?;

        // 3. Feed-Forward: residual + AdaLN -> ffn.0 -> GELU(tanh) -> ffn.2 -> gate residual
        runner.with_batch(|b| {
            gpu.add_bf16(
                b,
                x_buf.as_slice(),
                scratch.proj.as_slice(),
                x_buf.as_slice(),
                seq_len * d,
            )?;
            split_mod.encode_adaln(gpu, b, x_buf, &scratch.norm, (3, 4), cfg.eps)
        })?;
        runner.linear(&self.ffn_0, &scratch.norm, &scratch.ffn, seq_len)?;
        runner.with_batch(|b| {
            gpu.gelu_tanh_bf16(
                b,
                scratch.ffn.as_slice(),
                scratch.ffn.as_slice(),
                seq_len * ffn_d,
            )
        })?;
        runner.linear(&self.ffn_2, &scratch.ffn, &scratch.proj, seq_len)?;
        runner.with_batch(|b| split_mod.encode_gate(gpu, b, x_buf, &scratch.proj, 5))?;

        runner.finish(sync)
    }

    /// Total GPU memory bytes held by this block.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.self_q.memory_bytes()
            + self.self_k.memory_bytes()
            + self.self_v.memory_bytes()
            + self.self_o.memory_bytes()
            + self.self_norm_q.byte_len()
            + self.self_norm_k.byte_len()
            + self.norm3_weight.byte_len()
            + self.norm3_bias.byte_len()
            + self.cross_q.memory_bytes()
            + self.cross_k.memory_bytes()
            + self.cross_v.memory_bytes()
            + self.cross_o.memory_bytes()
            + self.cross_norm_q.byte_len()
            + self.cross_norm_k.byte_len()
            + self.ffn_0.memory_bytes()
            + self.ffn_2.memory_bytes()
    }
}

/// Reusable GPU scratch buffers shared across all 30/40 Wan DiT blocks during one forward pass.
#[derive(Debug)]
pub struct WanDitScratch {
    /// `[seq_len, dim]` BF16 normalized hidden state.
    pub norm: SharedBuffer,
    /// `[seq_len, dim]` BF16 Q buffer.
    pub q: SharedBuffer,
    /// `[seq_len, dim]` BF16 K buffer.
    pub k: SharedBuffer,
    /// `[seq_len, dim]` BF16 V buffer.
    pub v: SharedBuffer,
    /// `[seq_len, dim]` BF16 attention output buffer.
    pub attn: SharedBuffer,
    /// `[seq_len, dim]` BF16 projection output buffer.
    pub proj: SharedBuffer,
    /// `[text_len, dim]` BF16 cross-attention K buffer.
    pub ctx_k: SharedBuffer,
    /// `[text_len, dim]` BF16 cross-attention V buffer.
    pub ctx_v: SharedBuffer,
    /// `[seq_len, ffn_dim]` BF16 FFN intermediate buffer.
    pub ffn: SharedBuffer,
    /// Dynamic FP8 activation scratch buffer for native SM89+ `cublasLtMatmul`.
    #[cfg(feature = "cuda")]
    pub x_fp8: SharedBuffer,
    /// Dynamic FP8 activation scale scratch buffer (`[1]` f32).
    #[cfg(feature = "cuda")]
    pub x_scale: SharedBuffer,
}

impl WanDitScratch {
    /// Allocates reusable scratch buffers for a forward pass of `(seq_len, text_len)`.
    ///
    /// # Errors
    /// Returns [`crate::core::WanError::Backend`] on GPU allocation failure.
    pub fn alloc(
        gpu: &WanGpu,
        cfg: &WanDitConfig,
        seq_len: usize,
        text_len: usize,
    ) -> Result<Self> {
        let d = cfg.dim;
        Ok(Self {
            norm: gpu.alloc_buffer(seq_len * d * 2)?,
            q: gpu.alloc_buffer(seq_len * d * 2)?,
            k: gpu.alloc_buffer(seq_len * d * 2)?,
            v: gpu.alloc_buffer(seq_len * d * 2)?,
            attn: gpu.alloc_buffer(seq_len * d * 2)?,
            proj: gpu.alloc_buffer(seq_len * d * 2)?,
            ctx_k: gpu.alloc_buffer(text_len * d * 2)?,
            ctx_v: gpu.alloc_buffer(text_len * d * 2)?,
            ffn: gpu.alloc_buffer(seq_len * cfg.ffn_dim * 2)?,
            #[cfg(feature = "cuda")]
            x_fp8: if gpu.has_native_fp8_tensor_cores() {
                gpu.alloc_buffer(seq_len.max(text_len) * d.max(cfg.ffn_dim))?
            } else {
                gpu.alloc_buffer(16)?
            },
            // 2048 B accommodates scale_out[0] + up to 256 partial block absmaxes for multi-block
            // vectorized dynamic FP8 quantization (`bf16_absmax_fp8_partial`).
            #[cfg(feature = "cuda")]
            x_scale: gpu.alloc_buffer(2048)?,
        })
    }
}
