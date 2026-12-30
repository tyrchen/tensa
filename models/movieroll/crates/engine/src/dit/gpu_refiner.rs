//! GPU-resident `SingleTokenRefiner` (`txt_in`) and `ByT5Mapper` (`byt5_in`) encoding directly
//! into the active DiT `ScopedBatch` (`clade:DES-578` §4).
#![forbid(unsafe_code)]

use crate::{
    backend::silu,
    core::error::{MovieRollError, Result},
    dit::{
        ByT5Mapper, SingleTokenRefiner, TimestepEmbedder, TokenRefinerBlock,
        gpu_block::{upload_linear_full, upload_linear_row_slice},
    },
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, ScopedBatch, SharedBuffer},
};

#[derive(Debug)]
struct GpuTokenRefinerBlock {
    hidden_size: usize,
    heads_num: usize,
    head_dim: usize,
    mlp_hidden: usize,
    norm1_w: SharedBuffer,
    norm1_b: SharedBuffer,
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    proj: GpuLinear,
    norm2_w: SharedBuffer,
    norm2_b: SharedBuffer,
    mlp_fc1: GpuLinear,
    mlp_fc2: GpuLinear,
    gate_msa: GpuLinear,
    gate_mlp: GpuLinear,
}

impl GpuTokenRefinerBlock {
    fn from_cpu(gpu: &MovieRollGpu, blk: &TokenRefinerBlock) -> Result<Self> {
        let h = blk.hidden_size;
        Ok(Self {
            hidden_size: h,
            heads_num: blk.heads_num,
            head_dim: h / blk.heads_num,
            mlp_hidden: blk.mlp_fc1.out_features,
            norm1_w: gpu.buffer_from_f32_as_bf16(&blk.norm1_w)?,
            norm1_b: gpu.buffer_from_f32_as_bf16(&blk.norm1_b)?,
            q: upload_linear_row_slice(gpu, &blk.qkv, 0, h)?,
            k: upload_linear_row_slice(gpu, &blk.qkv, h, 2 * h)?,
            v: upload_linear_row_slice(gpu, &blk.qkv, 2 * h, 3 * h)?,
            proj: upload_linear_full(gpu, &blk.proj)?,
            norm2_w: gpu.buffer_from_f32_as_bf16(&blk.norm2_w)?,
            norm2_b: gpu.buffer_from_f32_as_bf16(&blk.norm2_b)?,
            mlp_fc1: upload_linear_full(gpu, &blk.mlp_fc1)?,
            mlp_fc2: upload_linear_full(gpu, &blk.mlp_fc2)?,
            gate_msa: upload_linear_row_slice(gpu, &blk.adaln_mod, 0, h)?,
            gate_mlp: upload_linear_row_slice(gpu, &blk.adaln_mod, h, 2 * h)?,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.norm1_w.byte_len()
            + self.norm1_b.byte_len()
            + self.q.memory_bytes()
            + self.k.memory_bytes()
            + self.v.memory_bytes()
            + self.proj.memory_bytes()
            + self.norm2_w.byte_len()
            + self.norm2_b.byte_len()
            + self.mlp_fc1.memory_bytes()
            + self.mlp_fc2.memory_bytes()
            + self.gate_msa.memory_bytes()
            + self.gate_mlp.memory_bytes()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        x_in: BufferSlice<'_>,
        c_silu: BufferSlice<'_>,
        x_out: BufferSlice<'_>,
        valid_len: usize,
        keep_alive: &mut Vec<SharedBuffer>,
    ) -> Result<()> {
        let h = self.hidden_size;
        let tok_bytes = valid_len * h * 2;
        let mlp_bytes = valid_len * self.mlp_hidden * 2;
        let gate_msa = gpu.alloc_buffer(h * 2)?;
        let gate_mlp = gpu.alloc_buffer(h * 2)?;
        let norm1 = gpu.alloc_buffer(tok_bytes)?;
        let q = gpu.alloc_buffer(tok_bytes)?;
        let k = gpu.alloc_buffer(tok_bytes)?;
        let v = gpu.alloc_buffer(tok_bytes)?;
        let attn = gpu.alloc_buffer(tok_bytes)?;
        let proj = gpu.alloc_buffer(tok_bytes)?;
        let skip = gpu.alloc_buffer(tok_bytes)?;
        let norm2 = gpu.alloc_buffer(tok_bytes)?;
        let mlp_h = gpu.alloc_buffer(mlp_bytes)?;
        let mlp_out = gpu.alloc_buffer(tok_bytes)?;

        self.gate_msa
            .forward(gpu, batch, c_silu, BufferSlice::whole(&gate_msa), 1)?;
        self.gate_mlp
            .forward(gpu, batch, c_silu, BufferSlice::whole(&gate_mlp), 1)?;
        gpu.layernorm_affine_bf16(
            batch,
            x_in,
            BufferSlice::whole(&self.norm1_w),
            BufferSlice::whole(&self.norm1_b),
            BufferSlice::whole(&norm1),
            valid_len,
            h,
            1e-6,
        )?;
        self.q.forward(
            gpu,
            batch,
            BufferSlice::whole(&norm1),
            BufferSlice::whole(&q),
            valid_len,
        )?;
        self.k.forward(
            gpu,
            batch,
            BufferSlice::whole(&norm1),
            BufferSlice::whole(&k),
            valid_len,
        )?;
        self.v.forward(
            gpu,
            batch,
            BufferSlice::whole(&norm1),
            BufferSlice::whole(&v),
            valid_len,
        )?;
        gpu.sdpa_bf16(
            batch,
            BufferSlice::whole(&q),
            BufferSlice::whole(&k),
            BufferSlice::whole(&v),
            BufferSlice::whole(&attn),
            valid_len,
            valid_len,
            self.heads_num,
            self.head_dim,
        )?;
        self.proj.forward(
            gpu,
            batch,
            BufferSlice::whole(&attn),
            BufferSlice::whole(&proj),
            valid_len,
        )?;
        gpu.gate_residual_bf16(
            batch,
            x_in,
            BufferSlice::whole(&proj),
            BufferSlice::whole(&gate_msa),
            BufferSlice::whole(&skip),
            valid_len,
            h,
            valid_len,
        )?;
        gpu.layernorm_affine_bf16(
            batch,
            BufferSlice::whole(&skip),
            BufferSlice::whole(&self.norm2_w),
            BufferSlice::whole(&self.norm2_b),
            BufferSlice::whole(&norm2),
            valid_len,
            h,
            1e-6,
        )?;
        self.mlp_fc1.forward(
            gpu,
            batch,
            BufferSlice::whole(&norm2),
            BufferSlice::whole(&mlp_h),
            valid_len,
        )?;
        gpu.silu_bf16(
            batch,
            BufferSlice::whole(&mlp_h),
            BufferSlice::whole(&mlp_h),
            valid_len * self.mlp_hidden,
        )?;
        self.mlp_fc2.forward(
            gpu,
            batch,
            BufferSlice::whole(&mlp_h),
            BufferSlice::whole(&mlp_out),
            valid_len,
        )?;
        gpu.gate_residual_bf16(
            batch,
            BufferSlice::whole(&skip),
            BufferSlice::whole(&mlp_out),
            BufferSlice::whole(&gate_mlp),
            x_out,
            valid_len,
            h,
            valid_len,
        )?;

        keep_alive.extend([
            gate_msa, gate_mlp, norm1, q, k, v, attn, proj, skip, norm2, mlp_h, mlp_out,
        ]);
        Ok(())
    }
}

/// GPU-resident `SingleTokenRefiner` executing inside the DiT command batch.
#[derive(Debug)]
pub(crate) struct GpuSingleTokenRefiner {
    hidden_size: usize,
    in_dim: usize,
    input_embedder: GpuLinear,
    t_embedder: TimestepEmbedder,
    c_linear_1: GpuLinear,
    c_linear_2: GpuLinear,
    blocks: Vec<GpuTokenRefinerBlock>,
}

impl GpuSingleTokenRefiner {
    pub(crate) fn from_cpu(gpu: &MovieRollGpu, cpu: &SingleTokenRefiner) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for blk in &cpu.blocks {
            blocks.push(GpuTokenRefinerBlock::from_cpu(gpu, blk)?);
        }
        Ok(Self {
            hidden_size: cpu.hidden_size,
            in_dim: cpu.input_embedder.in_features,
            input_embedder: upload_linear_full(gpu, &cpu.input_embedder)?,
            t_embedder: cpu.t_embedder.clone(),
            c_linear_1: upload_linear_full(gpu, &cpu.c_linear_1)?,
            c_linear_2: upload_linear_full(gpu, &cpu.c_linear_2)?,
            blocks,
        })
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let blk_bytes: usize = self
            .blocks
            .iter()
            .map(GpuTokenRefinerBlock::memory_bytes)
            .sum();
        self.input_embedder.memory_bytes()
            + self.c_linear_1.memory_bytes()
            + self.c_linear_2.memory_bytes()
            + blk_bytes
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        text_states: &[f32],
        valid_len: usize,
        timestep: f32,
        cond_type_emb: &SharedBuffer,
        out_slice: BufferSlice<'_>,
        keep_alive: &mut Vec<SharedBuffer>,
    ) -> Result<()> {
        if valid_len == 0 {
            return Err(MovieRollError::Invariant(
                "GpuSingleTokenRefiner requires valid_len >= 1".to_owned(),
            ));
        }
        let in_dim = self.in_dim;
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

        let h = self.hidden_size;
        let x_raw = gpu.buffer_from_f32_as_bf16(valid_slice)?;
        let mean_buf = gpu.buffer_from_f32_as_bf16(&mean_ctx)?;
        let t_emb_buf = gpu.buffer_from_f32_as_bf16(&t_emb)?;
        let c_h = gpu.alloc_buffer(h * 2)?;
        let c_emb = gpu.alloc_buffer(h * 2)?;
        let c_sum = gpu.alloc_buffer(h * 2)?;
        let c_silu = gpu.alloc_buffer(h * 2)?;

        self.c_linear_1.forward(
            gpu,
            batch,
            BufferSlice::whole(&mean_buf),
            BufferSlice::whole(&c_h),
            1,
        )?;
        gpu.silu_bf16(batch, BufferSlice::whole(&c_h), BufferSlice::whole(&c_h), h)?;
        self.c_linear_2.forward(
            gpu,
            batch,
            BufferSlice::whole(&c_h),
            BufferSlice::whole(&c_emb),
            1,
        )?;
        gpu.add_bf16(
            batch,
            BufferSlice::whole(&t_emb_buf),
            BufferSlice::whole(&c_emb),
            BufferSlice::whole(&c_sum),
            h,
        )?;
        gpu.silu_bf16(
            batch,
            BufferSlice::whole(&c_sum),
            BufferSlice::whole(&c_silu),
            h,
        )?;

        let tok_bytes = valid_len * h * 2;
        let ping = gpu.alloc_buffer(tok_bytes)?;
        let pong = gpu.alloc_buffer(tok_bytes)?;
        self.input_embedder.forward(
            gpu,
            batch,
            BufferSlice::whole(&x_raw),
            BufferSlice::whole(&ping),
            valid_len,
        )?;

        let mut src_is_ping = true;
        for blk in &self.blocks {
            let (src, dst) = if src_is_ping {
                (BufferSlice::whole(&ping), BufferSlice::whole(&pong))
            } else {
                (BufferSlice::whole(&pong), BufferSlice::whole(&ping))
            };
            blk.encode(
                gpu,
                batch,
                src,
                BufferSlice::whole(&c_silu),
                dst,
                valid_len,
                keep_alive,
            )?;
            src_is_ping = !src_is_ping;
        }
        let final_src = if src_is_ping {
            BufferSlice::whole(&ping)
        } else {
            BufferSlice::whole(&pong)
        };
        gpu.add_row_bias_bf16(
            batch,
            final_src,
            BufferSlice::whole(cond_type_emb),
            out_slice,
            valid_len,
            h,
        )?;

        keep_alive.extend([
            x_raw, mean_buf, t_emb_buf, c_h, c_emb, c_sum, c_silu, ping, pong,
        ]);
        Ok(())
    }
}

/// GPU-resident `ByT5Mapper` executing inside the DiT command batch.
#[derive(Debug)]
pub(crate) struct GpuByT5Mapper {
    fc1: GpuLinear,
    fc2: GpuLinear,
    fc3: GpuLinear,
    norm_w: SharedBuffer,
    norm_b: SharedBuffer,
}

impl GpuByT5Mapper {
    pub(crate) fn from_cpu(gpu: &MovieRollGpu, cpu: &ByT5Mapper) -> Result<Self> {
        Ok(Self {
            fc1: upload_linear_full(gpu, &cpu.fc1)?,
            fc2: upload_linear_full(gpu, &cpu.fc2)?,
            fc3: upload_linear_full(gpu, &cpu.fc3)?,
            norm_w: gpu.buffer_from_f32_as_bf16(&cpu.norm_w)?,
            norm_b: gpu.buffer_from_f32_as_bf16(&cpu.norm_b)?,
        })
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.fc1.memory_bytes()
            + self.fc2.memory_bytes()
            + self.fc3.memory_bytes()
            + self.norm_w.byte_len()
            + self.norm_b.byte_len()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        byt5_states: &[f32],
        tokens: usize,
        cond_type_emb: &SharedBuffer,
        out_slice: BufferSlice<'_>,
        keep_alive: &mut Vec<SharedBuffer>,
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let in_dim = self.fc1.in_features;
        let valid_slice = byt5_states
            .get(0..tokens * in_dim)
            .ok_or_else(|| MovieRollError::Invariant("byt5_states slice OOB".to_owned()))?;
        let x_raw = gpu.buffer_from_f32_as_bf16(valid_slice)?;
        let h1 = gpu.alloc_buffer(tokens * self.fc1.out_features * 2)?;
        let h2 = gpu.alloc_buffer(tokens * self.fc2.out_features * 2)?;
        let h3 = gpu.alloc_buffer(tokens * self.fc3.out_features * 2)?;
        let normed = gpu.alloc_buffer(tokens * self.fc3.out_features * 2)?;

        self.fc1.forward(
            gpu,
            batch,
            BufferSlice::whole(&x_raw),
            BufferSlice::whole(&h1),
            tokens,
        )?;
        gpu.gelu_tanh_bf16(
            batch,
            BufferSlice::whole(&h1),
            BufferSlice::whole(&h1),
            tokens * self.fc1.out_features,
        )?;
        self.fc2.forward(
            gpu,
            batch,
            BufferSlice::whole(&h1),
            BufferSlice::whole(&h2),
            tokens,
        )?;
        gpu.gelu_tanh_bf16(
            batch,
            BufferSlice::whole(&h2),
            BufferSlice::whole(&h2),
            tokens * self.fc2.out_features,
        )?;
        self.fc3.forward(
            gpu,
            batch,
            BufferSlice::whole(&h2),
            BufferSlice::whole(&h3),
            tokens,
        )?;
        gpu.layernorm_affine_bf16(
            batch,
            BufferSlice::whole(&h3),
            BufferSlice::whole(&self.norm_w),
            BufferSlice::whole(&self.norm_b),
            BufferSlice::whole(&normed),
            tokens,
            self.fc3.out_features,
            1e-6,
        )?;
        gpu.add_row_bias_bf16(
            batch,
            BufferSlice::whole(&normed),
            BufferSlice::whole(cond_type_emb),
            out_slice,
            tokens,
            self.fc3.out_features,
        )?;

        keep_alive.extend([x_raw, h1, h2, h3, normed]);
        Ok(())
    }
}

/// Applies SiLU on CPU to tiny timestep vectors (`[frames * hidden]`) before GPU upload.
pub(crate) fn silu_vec(v: &[f32]) -> Vec<f32> {
    v.iter().copied().map(silu).collect()
}
