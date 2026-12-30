//! GPU-resident `MMDoubleStreamBlock` execution (`DenoisePass`, `EncodeCleanPass`,
//! `KvRecomputePass`) and `GpuKvChunk` storage (`clade:DES-578` §4).
#![forbid(unsafe_code)]

use crate::{
    backend::{MovieRollLinear, WeightStorage},
    core::{
        error::{MovieRollError, Result},
        rope::RopeSlice,
    },
    dit::MMDoubleStreamBlock,
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, ScopedBatch, SharedBuffer},
};

/// GPU-resident BF16 KV cache chunk for one layer (pre-RoPE `K` and `V`, `[num_tokens, hidden]`).
#[derive(Debug)]
pub struct GpuKvChunk {
    /// Number of image tokens (`frames * h_lat * w_lat`).
    pub num_tokens: usize,
    /// Number of latent frames covered by this chunk.
    pub num_frames: usize,
    /// Pre-RoPE normalized keys on device (`BF16`, `[num_tokens, hidden]`).
    pub key: SharedBuffer,
    /// Values on device (`BF16`, `[num_tokens, hidden]`).
    pub value: SharedBuffer,
}

#[derive(Debug)]
pub(crate) struct GpuMod6 {
    shift_msa: GpuLinear,
    scale_msa: GpuLinear,
    gate_msa: GpuLinear,
    shift_mlp: GpuLinear,
    scale_mlp: GpuLinear,
    gate_mlp: GpuLinear,
}

struct Mod6Bufs {
    sh_msa: SharedBuffer,
    sc_msa: SharedBuffer,
    ga_msa: SharedBuffer,
    sh_mlp: SharedBuffer,
    sc_mlp: SharedBuffer,
    ga_mlp: SharedBuffer,
}

impl GpuMod6 {
    fn from_cpu(gpu: &MovieRollGpu, lin: &MovieRollLinear, hidden: usize) -> Result<Self> {
        Ok(Self {
            shift_msa: upload_linear_row_slice(gpu, lin, 0, hidden)?,
            scale_msa: upload_linear_row_slice(gpu, lin, hidden, 2 * hidden)?,
            gate_msa: upload_linear_row_slice(gpu, lin, 2 * hidden, 3 * hidden)?,
            shift_mlp: upload_linear_row_slice(gpu, lin, 3 * hidden, 4 * hidden)?,
            scale_mlp: upload_linear_row_slice(gpu, lin, 4 * hidden, 5 * hidden)?,
            gate_mlp: upload_linear_row_slice(gpu, lin, 5 * hidden, 6 * hidden)?,
        })
    }

    fn alloc_and_compute(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        vec_ready: &SharedBuffer,
        frames: usize,
        hidden: usize,
    ) -> Result<Mod6Bufs> {
        let bytes = frames * hidden * 2;
        let bufs = Mod6Bufs {
            sh_msa: gpu.alloc_buffer(bytes)?,
            sc_msa: gpu.alloc_buffer(bytes)?,
            ga_msa: gpu.alloc_buffer(bytes)?,
            sh_mlp: gpu.alloc_buffer(bytes)?,
            sc_mlp: gpu.alloc_buffer(bytes)?,
            ga_mlp: gpu.alloc_buffer(bytes)?,
        };
        let x = BufferSlice::whole(vec_ready);
        self.shift_msa
            .forward(gpu, batch, x, BufferSlice::whole(&bufs.sh_msa), frames)?;
        self.scale_msa
            .forward(gpu, batch, x, BufferSlice::whole(&bufs.sc_msa), frames)?;
        self.gate_msa
            .forward(gpu, batch, x, BufferSlice::whole(&bufs.ga_msa), frames)?;
        self.shift_mlp
            .forward(gpu, batch, x, BufferSlice::whole(&bufs.sh_mlp), frames)?;
        self.scale_mlp
            .forward(gpu, batch, x, BufferSlice::whole(&bufs.sc_mlp), frames)?;
        self.gate_mlp
            .forward(gpu, batch, x, BufferSlice::whole(&bufs.ga_mlp), frames)?;
        Ok(bufs)
    }

    fn memory_bytes(&self) -> usize {
        self.shift_msa.memory_bytes()
            + self.scale_msa.memory_bytes()
            + self.gate_msa.memory_bytes()
            + self.shift_mlp.memory_bytes()
            + self.scale_mlp.memory_bytes()
            + self.gate_mlp.memory_bytes()
    }
}

#[derive(Debug)]
struct StreamWeights {
    mod6: GpuMod6,
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    q_norm: SharedBuffer,
    k_norm: SharedBuffer,
    proj: GpuLinear,
    fc1: GpuLinear,
    fc2: GpuLinear,
}

impl StreamWeights {
    fn memory_bytes(&self) -> usize {
        self.mod6.memory_bytes()
            + self.q.memory_bytes()
            + self.k.memory_bytes()
            + self.v.memory_bytes()
            + self.q_norm.byte_len()
            + self.k_norm.byte_len()
            + self.proj.memory_bytes()
            + self.fc1.memory_bytes()
            + self.fc2.memory_bytes()
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_stream(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        res_in: &SharedBuffer,
        attn_out: &SharedBuffer,
        m: &Mod6Bufs,
        tokens: usize,
        hidden: usize,
        mlp_hidden: usize,
        tpf: usize,
        scratch_norm: &SharedBuffer,
        scratch_proj: &SharedBuffer,
        scratch_mid: &SharedBuffer,
        scratch_mlp: &SharedBuffer,
        out: &SharedBuffer,
    ) -> Result<()> {
        self.proj.forward(
            gpu,
            batch,
            BufferSlice::whole(attn_out),
            BufferSlice::whole(scratch_proj),
            tokens,
        )?;
        gpu.gate_residual_bf16(
            batch,
            BufferSlice::whole(res_in),
            BufferSlice::whole(scratch_proj),
            BufferSlice::whole(&m.ga_msa),
            BufferSlice::whole(scratch_mid),
            tokens,
            hidden,
            tpf,
        )?;
        gpu.adaln_modulate_bf16(
            batch,
            BufferSlice::whole(scratch_mid),
            BufferSlice::whole(&m.sh_mlp),
            BufferSlice::whole(&m.sc_mlp),
            BufferSlice::whole(scratch_norm),
            tokens,
            hidden,
            tpf,
            1e-6,
        )?;
        self.fc1.forward(
            gpu,
            batch,
            BufferSlice::whole(scratch_norm),
            BufferSlice::whole(scratch_mlp),
            tokens,
        )?;
        gpu.gelu_tanh_bf16(
            batch,
            BufferSlice::whole(scratch_mlp),
            BufferSlice::whole(scratch_mlp),
            tokens * mlp_hidden,
        )?;
        self.fc2.forward(
            gpu,
            batch,
            BufferSlice::whole(scratch_mlp),
            BufferSlice::whole(scratch_proj),
            tokens,
        )?;
        gpu.gate_residual_bf16(
            batch,
            BufferSlice::whole(scratch_mid),
            BufferSlice::whole(scratch_proj),
            BufferSlice::whole(&m.ga_mlp),
            BufferSlice::whole(out),
            tokens,
            hidden,
            tpf,
        )
    }
}

#[derive(Debug)]
pub(crate) struct GpuDoubleBlock {
    hidden_size: usize,
    heads_num: usize,
    head_dim: usize,
    mlp_hidden: usize,
    img: StreamWeights,
    txt: StreamWeights,
}

impl GpuDoubleBlock {
    pub(crate) fn from_cpu(gpu: &MovieRollGpu, blk: &MMDoubleStreamBlock) -> Result<Self> {
        let h = blk.hidden_size;
        let img = StreamWeights {
            mod6: GpuMod6::from_cpu(gpu, &blk.img_mod, h)?,
            q: upload_linear_row_slice(gpu, &blk.img_attn_qkv, 0, h)?,
            k: upload_linear_row_slice(gpu, &blk.img_attn_qkv, h, 2 * h)?,
            v: upload_linear_row_slice(gpu, &blk.img_attn_qkv, 2 * h, 3 * h)?,
            q_norm: gpu.buffer_from_f32_as_bf16(&blk.img_attn_q_norm)?,
            k_norm: gpu.buffer_from_f32_as_bf16(&blk.img_attn_k_norm)?,
            proj: upload_linear_full(gpu, &blk.img_attn_proj)?,
            fc1: upload_linear_full(gpu, &blk.img_mlp.fc1)?,
            fc2: upload_linear_full(gpu, &blk.img_mlp.fc2)?,
        };
        let txt = StreamWeights {
            mod6: GpuMod6::from_cpu(gpu, &blk.txt_mod, h)?,
            q: upload_linear_row_slice(gpu, &blk.txt_attn_qkv, 0, h)?,
            k: upload_linear_row_slice(gpu, &blk.txt_attn_qkv, h, 2 * h)?,
            v: upload_linear_row_slice(gpu, &blk.txt_attn_qkv, 2 * h, 3 * h)?,
            q_norm: gpu.buffer_from_f32_as_bf16(&blk.txt_attn_q_norm)?,
            k_norm: gpu.buffer_from_f32_as_bf16(&blk.txt_attn_k_norm)?,
            proj: upload_linear_full(gpu, &blk.txt_attn_proj)?,
            fc1: upload_linear_full(gpu, &blk.txt_mlp.fc1)?,
            fc2: upload_linear_full(gpu, &blk.txt_mlp.fc2)?,
        };
        Ok(Self {
            hidden_size: h,
            heads_num: blk.heads_num,
            head_dim: blk.head_dim,
            mlp_hidden: blk.img_mlp.fc1.out_features,
            img,
            txt,
        })
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.img.memory_bytes() + self.txt.memory_bytes()
    }

    /// Read-only denoising forward (`DenoisePass`) with strict P2 text/image isolation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_denoise(
        &self,
        gpu: &MovieRollGpu,
        img: &SharedBuffer,
        txt: &SharedBuffer,
        img_vec_ready: &SharedBuffer,
        txt_vec_ready: &SharedBuffer,
        img_tokens: usize,
        img_frames: usize,
        txt_tokens: usize,
        q_rope: RopeSlice<'_>,
        k_rope: RopeSlice<'_>,
        history: &[&GpuKvChunk],
    ) -> Result<(SharedBuffer, SharedBuffer)> {
        let h = self.hidden_size;
        let tpf = img_tokens
            .checked_div(img_frames)
            .ok_or_else(|| MovieRollError::Invariant("img_frames must be positive".to_owned()))?;
        let past_tokens: usize = history.iter().map(|c| c.num_tokens).sum();
        let total_img_kv = past_tokens + img_tokens;
        let total_kv = total_img_kv + txt_tokens;

        let q_cos = gpu.buffer_from_slice(q_rope.cos)?;
        let q_sin = gpu.buffer_from_slice(q_rope.sin)?;
        let k_cos = gpu.buffer_from_slice(k_rope.cos)?;
        let k_sin = gpu.buffer_from_slice(k_rope.sin)?;

        let img_normed = gpu.alloc_buffer(img_tokens * h * 2)?;
        let iq = gpu.alloc_buffer(img_tokens * h * 2)?;
        let ik = gpu.alloc_buffer(img_tokens * h * 2)?;
        let iv = gpu.alloc_buffer(img_tokens * h * 2)?;
        let txt_normed = gpu.alloc_buffer(txt_tokens * h * 2)?;
        let tq = gpu.alloc_buffer(txt_tokens * h * 2)?;
        let tk = gpu.alloc_buffer(txt_tokens * h * 2)?;
        let tv = gpu.alloc_buffer(txt_tokens * h * 2)?;

        let k_all = gpu.alloc_buffer(total_kv * h * 2)?;
        let v_all = gpu.alloc_buffer(total_kv * h * 2)?;
        let img_attn_out = gpu.alloc_buffer(img_tokens * h * 2)?;
        let txt_attn_out = gpu.alloc_buffer(txt_tokens * h * 2)?;
        let img_proj = gpu.alloc_buffer(img_tokens * h * 2)?;
        let txt_proj = gpu.alloc_buffer(txt_tokens * h * 2)?;
        let img_mid = gpu.alloc_buffer(img_tokens * h * 2)?;
        let txt_mid = gpu.alloc_buffer(txt_tokens * h * 2)?;
        let img_mlp = gpu.alloc_buffer(img_tokens * self.mlp_hidden * 2)?;
        let txt_mlp = gpu.alloc_buffer(txt_tokens * self.mlp_hidden * 2)?;
        let img_out = gpu.alloc_buffer(img_tokens * h * 2)?;
        let txt_out = gpu.alloc_buffer(txt_tokens * h * 2)?;

        let batch = gpu.begin_batch()?;
        let im = self
            .img
            .mod6
            .alloc_and_compute(gpu, &batch, img_vec_ready, img_frames, h)?;
        let tm = self
            .txt
            .mod6
            .alloc_and_compute(gpu, &batch, txt_vec_ready, 1, h)?;

        self.encode_qkv(
            gpu,
            &batch,
            &self.img,
            img,
            &im,
            &img_normed,
            &iq,
            &ik,
            &iv,
            img_tokens,
            tpf,
        )?;
        self.encode_qkv(
            gpu,
            &batch,
            &self.txt,
            txt,
            &tm,
            &txt_normed,
            &tq,
            &tk,
            &tv,
            txt_tokens,
            txt_tokens,
        )?;

        // Assemble `[history_img_KV | cur_img_KV | txt_KV]`.
        let mut cursor = copy_history_kv(gpu, &batch, history, &k_all, &v_all, h)?;
        copy_kv_pair(
            gpu,
            &batch,
            &ik,
            &iv,
            &k_all,
            &v_all,
            cursor,
            img_tokens * h,
        )?;
        cursor += img_tokens * h;
        copy_kv_pair(
            gpu,
            &batch,
            &tk,
            &tv,
            &k_all,
            &v_all,
            cursor,
            txt_tokens * h,
        )?;

        gpu.rope_3d_bf16(
            &batch,
            BufferSlice::whole(&iq),
            BufferSlice::whole(&q_cos),
            BufferSlice::whole(&q_sin),
            BufferSlice::whole(&iq),
            img_tokens,
            self.heads_num,
            self.head_dim,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            BufferSlice::whole(&k_all).subslice(0, total_img_kv * h * 2)?,
            BufferSlice::whole(&k_cos),
            BufferSlice::whole(&k_sin),
            BufferSlice::whole(&k_all).subslice(0, total_img_kv * h * 2)?,
            total_img_kv,
            self.heads_num,
            self.head_dim,
        )?;

        gpu.sdpa_bf16(
            &batch,
            BufferSlice::whole(&iq),
            BufferSlice::whole(&k_all),
            BufferSlice::whole(&v_all),
            BufferSlice::whole(&img_attn_out),
            img_tokens,
            total_kv,
            self.heads_num,
            self.head_dim,
        )?;
        let txt_kv_off = past_tokens * h * 2;
        let txt_kv_len = img_tokens + txt_tokens;
        gpu.sdpa_bf16(
            &batch,
            BufferSlice::whole(&tq),
            BufferSlice::whole(&k_all).subslice(txt_kv_off, txt_kv_len * h * 2)?,
            BufferSlice::whole(&v_all).subslice(txt_kv_off, txt_kv_len * h * 2)?,
            BufferSlice::whole(&txt_attn_out),
            txt_tokens,
            txt_kv_len,
            self.heads_num,
            self.head_dim,
        )?;

        self.img.finish_stream(
            gpu,
            &batch,
            img,
            &img_attn_out,
            &im,
            img_tokens,
            h,
            self.mlp_hidden,
            tpf,
            &img_normed,
            &img_proj,
            &img_mid,
            &img_mlp,
            &img_out,
        )?;
        self.txt.finish_stream(
            gpu,
            &batch,
            txt,
            &txt_attn_out,
            &tm,
            txt_tokens,
            h,
            self.mlp_hidden,
            txt_tokens,
            &txt_normed,
            &txt_proj,
            &txt_mid,
            &txt_mlp,
            &txt_out,
        )?;

        batch.commit_and_wait()?;
        Ok((img_out, txt_out))
    }

    /// `t = 0` image-only clean-chunk KV encoding pass (`EncodeCleanPass`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_encode_clean(
        &self,
        gpu: &MovieRollGpu,
        img: &SharedBuffer,
        img_vec_ready: &SharedBuffer,
        img_tokens: usize,
        img_frames: usize,
        q_rope: RopeSlice<'_>,
        k_rope: RopeSlice<'_>,
        history: &[&GpuKvChunk],
        is_last_layer: bool,
    ) -> Result<(SharedBuffer, GpuKvChunk)> {
        let h = self.hidden_size;
        let tpf = img_tokens / img_frames.max(1);
        let past_tokens: usize = history.iter().map(|c| c.num_tokens).sum();
        let total_kv = past_tokens + img_tokens;

        let img_normed = gpu.alloc_buffer(img_tokens * h * 2)?;
        let iq = gpu.alloc_buffer(img_tokens * h * 2)?;
        let ik = gpu.alloc_buffer(img_tokens * h * 2)?;
        let iv = gpu.alloc_buffer(img_tokens * h * 2)?;

        let batch = gpu.begin_batch()?;
        let im = self
            .img
            .mod6
            .alloc_and_compute(gpu, &batch, img_vec_ready, img_frames, h)?;
        gpu.adaln_modulate_bf16(
            &batch,
            BufferSlice::whole(img),
            BufferSlice::whole(&im.sh_msa),
            BufferSlice::whole(&im.sc_msa),
            BufferSlice::whole(&img_normed),
            img_tokens,
            h,
            tpf,
            1e-6,
        )?;
        self.img.k.forward(
            gpu,
            &batch,
            BufferSlice::whole(&img_normed),
            BufferSlice::whole(&ik),
            img_tokens,
        )?;
        self.img.v.forward(
            gpu,
            &batch,
            BufferSlice::whole(&img_normed),
            BufferSlice::whole(&iv),
            img_tokens,
        )?;
        gpu.rmsnorm_head_bf16(
            &batch,
            BufferSlice::whole(&ik),
            BufferSlice::whole(&self.img.k_norm),
            BufferSlice::whole(&ik),
            img_tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;

        if is_last_layer {
            batch.commit_and_wait()?;
            let dummy = gpu.alloc_buffer(16)?;
            return Ok((
                dummy,
                GpuKvChunk {
                    num_tokens: img_tokens,
                    num_frames: img_frames,
                    key: ik,
                    value: iv,
                },
            ));
        }

        let q_cos = gpu.buffer_from_slice(q_rope.cos)?;
        let q_sin = gpu.buffer_from_slice(q_rope.sin)?;
        let k_cos = gpu.buffer_from_slice(k_rope.cos)?;
        let k_sin = gpu.buffer_from_slice(k_rope.sin)?;
        let k_all = gpu.alloc_buffer(total_kv * h * 2)?;
        let v_all = gpu.alloc_buffer(total_kv * h * 2)?;
        let attn_out = gpu.alloc_buffer(img_tokens * h * 2)?;
        let proj = gpu.alloc_buffer(img_tokens * h * 2)?;
        let mid = gpu.alloc_buffer(img_tokens * h * 2)?;
        let mlp = gpu.alloc_buffer(img_tokens * self.mlp_hidden * 2)?;
        let img_out = gpu.alloc_buffer(img_tokens * h * 2)?;

        self.img.q.forward(
            gpu,
            &batch,
            BufferSlice::whole(&img_normed),
            BufferSlice::whole(&iq),
            img_tokens,
        )?;
        gpu.rmsnorm_head_bf16(
            &batch,
            BufferSlice::whole(&iq),
            BufferSlice::whole(&self.img.q_norm),
            BufferSlice::whole(&iq),
            img_tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;
        let cursor = copy_history_kv(gpu, &batch, history, &k_all, &v_all, h)?;
        copy_kv_pair(
            gpu,
            &batch,
            &ik,
            &iv,
            &k_all,
            &v_all,
            cursor,
            img_tokens * h,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            BufferSlice::whole(&iq),
            BufferSlice::whole(&q_cos),
            BufferSlice::whole(&q_sin),
            BufferSlice::whole(&iq),
            img_tokens,
            self.heads_num,
            self.head_dim,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            BufferSlice::whole(&k_all),
            BufferSlice::whole(&k_cos),
            BufferSlice::whole(&k_sin),
            BufferSlice::whole(&k_all),
            total_kv,
            self.heads_num,
            self.head_dim,
        )?;
        gpu.sdpa_bf16(
            &batch,
            BufferSlice::whole(&iq),
            BufferSlice::whole(&k_all),
            BufferSlice::whole(&v_all),
            BufferSlice::whole(&attn_out),
            img_tokens,
            total_kv,
            self.heads_num,
            self.head_dim,
        )?;
        self.img.finish_stream(
            gpu,
            &batch,
            img,
            &attn_out,
            &im,
            img_tokens,
            h,
            self.mlp_hidden,
            tpf,
            &img_normed,
            &proj,
            &mid,
            &mlp,
            &img_out,
        )?;
        batch.commit_and_wait()?;
        Ok((
            img_out,
            GpuKvChunk {
                num_tokens: img_tokens,
                num_frames: img_frames,
                key: ik,
                value: iv,
            },
        ))
    }

    /// `t = 0` block-causal KV recomputation pass (`KvRecomputePass`, FBCA).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_kv_recompute(
        &self,
        gpu: &MovieRollGpu,
        img: &SharedBuffer,
        img_vec_ready: &SharedBuffer,
        chunk_frame_counts: &[usize],
        tpf: usize,
        full_rope: RopeSlice<'_>,
        is_last_layer: bool,
    ) -> Result<(SharedBuffer, Vec<GpuKvChunk>)> {
        let h = self.hidden_size;
        let total_frames: usize = chunk_frame_counts.iter().sum();
        let total_tokens = total_frames * tpf;

        let img_normed = gpu.alloc_buffer(total_tokens * h * 2)?;
        let iq = gpu.alloc_buffer(total_tokens * h * 2)?;
        let ik = gpu.alloc_buffer(total_tokens * h * 2)?;
        let iv = gpu.alloc_buffer(total_tokens * h * 2)?;
        let mut saved_chunks = Vec::with_capacity(chunk_frame_counts.len());
        for &f in chunk_frame_counts {
            let ct = f * tpf;
            saved_chunks.push(GpuKvChunk {
                num_tokens: ct,
                num_frames: f,
                key: gpu.alloc_buffer(ct * h * 2)?,
                value: gpu.alloc_buffer(ct * h * 2)?,
            });
        }

        let batch = gpu.begin_batch()?;
        let im = self
            .img
            .mod6
            .alloc_and_compute(gpu, &batch, img_vec_ready, total_frames, h)?;
        gpu.adaln_modulate_bf16(
            &batch,
            BufferSlice::whole(img),
            BufferSlice::whole(&im.sh_msa),
            BufferSlice::whole(&im.sc_msa),
            BufferSlice::whole(&img_normed),
            total_tokens,
            h,
            tpf,
            1e-6,
        )?;
        self.img.k.forward(
            gpu,
            &batch,
            BufferSlice::whole(&img_normed),
            BufferSlice::whole(&ik),
            total_tokens,
        )?;
        self.img.v.forward(
            gpu,
            &batch,
            BufferSlice::whole(&img_normed),
            BufferSlice::whole(&iv),
            total_tokens,
        )?;
        gpu.rmsnorm_head_bf16(
            &batch,
            BufferSlice::whole(&ik),
            BufferSlice::whole(&self.img.k_norm),
            BufferSlice::whole(&ik),
            total_tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;

        let mut cursor = 0usize;
        for chunk in &saved_chunks {
            let elems = chunk.num_tokens * h;
            gpu.copy_bf16(
                &batch,
                BufferSlice::whole(&ik).subslice(cursor * 2, elems * 2)?,
                BufferSlice::whole(&chunk.key),
                elems,
            )?;
            gpu.copy_bf16(
                &batch,
                BufferSlice::whole(&iv).subslice(cursor * 2, elems * 2)?,
                BufferSlice::whole(&chunk.value),
                elems,
            )?;
            cursor += elems;
        }
        if is_last_layer {
            batch.commit_and_wait()?;
            return Ok((gpu.alloc_buffer(16)?, saved_chunks));
        }

        let cos_buf = gpu.buffer_from_slice(full_rope.cos)?;
        let sin_buf = gpu.buffer_from_slice(full_rope.sin)?;
        let attn_out = gpu.alloc_buffer(total_tokens * h * 2)?;
        let proj = gpu.alloc_buffer(total_tokens * h * 2)?;
        let mid = gpu.alloc_buffer(total_tokens * h * 2)?;
        let mlp = gpu.alloc_buffer(total_tokens * self.mlp_hidden * 2)?;
        let img_out = gpu.alloc_buffer(total_tokens * h * 2)?;

        self.img.q.forward(
            gpu,
            &batch,
            BufferSlice::whole(&img_normed),
            BufferSlice::whole(&iq),
            total_tokens,
        )?;
        gpu.rmsnorm_head_bf16(
            &batch,
            BufferSlice::whole(&iq),
            BufferSlice::whole(&self.img.q_norm),
            BufferSlice::whole(&iq),
            total_tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            BufferSlice::whole(&iq),
            BufferSlice::whole(&cos_buf),
            BufferSlice::whole(&sin_buf),
            BufferSlice::whole(&iq),
            total_tokens,
            self.heads_num,
            self.head_dim,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            BufferSlice::whole(&ik),
            BufferSlice::whole(&cos_buf),
            BufferSlice::whole(&sin_buf),
            BufferSlice::whole(&ik),
            total_tokens,
            self.heads_num,
            self.head_dim,
        )?;

        // Block-causal FBCA: chunk `c` attends to prefix `[0 .. end_c]`.
        let mut tok_start = 0usize;
        for &f in chunk_frame_counts {
            let ct = f * tpf;
            let tok_end = tok_start + ct;
            gpu.sdpa_bf16(
                &batch,
                BufferSlice::whole(&iq).subslice(tok_start * h * 2, ct * h * 2)?,
                BufferSlice::whole(&ik).subslice(0, tok_end * h * 2)?,
                BufferSlice::whole(&iv).subslice(0, tok_end * h * 2)?,
                BufferSlice::whole(&attn_out).subslice(tok_start * h * 2, ct * h * 2)?,
                ct,
                tok_end,
                self.heads_num,
                self.head_dim,
            )?;
            tok_start = tok_end;
        }
        self.img.finish_stream(
            gpu,
            &batch,
            img,
            &attn_out,
            &im,
            total_tokens,
            h,
            self.mlp_hidden,
            tpf,
            &img_normed,
            &proj,
            &mid,
            &mlp,
            &img_out,
        )?;
        batch.commit_and_wait()?;
        Ok((img_out, saved_chunks))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qkv(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        sw: &StreamWeights,
        x: &SharedBuffer,
        m: &Mod6Bufs,
        normed: &SharedBuffer,
        q: &SharedBuffer,
        k: &SharedBuffer,
        v: &SharedBuffer,
        tokens: usize,
        tpf: usize,
    ) -> Result<()> {
        gpu.adaln_modulate_bf16(
            batch,
            BufferSlice::whole(x),
            BufferSlice::whole(&m.sh_msa),
            BufferSlice::whole(&m.sc_msa),
            BufferSlice::whole(normed),
            tokens,
            self.hidden_size,
            tpf,
            1e-6,
        )?;
        sw.q.forward(
            gpu,
            batch,
            BufferSlice::whole(normed),
            BufferSlice::whole(q),
            tokens,
        )?;
        sw.k.forward(
            gpu,
            batch,
            BufferSlice::whole(normed),
            BufferSlice::whole(k),
            tokens,
        )?;
        sw.v.forward(
            gpu,
            batch,
            BufferSlice::whole(normed),
            BufferSlice::whole(v),
            tokens,
        )?;
        gpu.rmsnorm_head_bf16(
            batch,
            BufferSlice::whole(q),
            BufferSlice::whole(&sw.q_norm),
            BufferSlice::whole(q),
            tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;
        gpu.rmsnorm_head_bf16(
            batch,
            BufferSlice::whole(k),
            BufferSlice::whole(&sw.k_norm),
            BufferSlice::whole(k),
            tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )
    }
}

#[derive(Debug)]
pub(crate) enum GpuBlockSlot {
    Resident(Box<GpuDoubleBlock>),
    HostStaged(Box<MMDoubleStreamBlock>),
}

impl GpuBlockSlot {
    pub(crate) fn with_gpu_block<T, F>(&self, gpu: &MovieRollGpu, f: F) -> Result<T>
    where
        F: FnOnce(&GpuDoubleBlock) -> Result<T>,
    {
        match self {
            Self::Resident(blk) => f(blk),
            Self::HostStaged(host) => {
                let staged = GpuDoubleBlock::from_cpu(gpu, host)?;
                f(&staged)
            }
        }
    }

    pub(crate) fn vram_bytes(&self) -> usize {
        match self {
            Self::Resident(blk) => blk.memory_bytes(),
            Self::HostStaged(_) => 0,
        }
    }
}

fn copy_history_kv(
    gpu: &MovieRollGpu,
    batch: &ScopedBatch,
    history: &[&GpuKvChunk],
    k_all: &SharedBuffer,
    v_all: &SharedBuffer,
    hidden: usize,
) -> Result<usize> {
    let mut cursor = 0usize;
    for chunk in history {
        let elems = chunk.num_tokens * hidden;
        copy_kv_pair(
            gpu,
            batch,
            &chunk.key,
            &chunk.value,
            k_all,
            v_all,
            cursor,
            elems,
        )?;
        cursor += elems;
    }
    Ok(cursor)
}

#[allow(clippy::too_many_arguments)]
fn copy_kv_pair(
    gpu: &MovieRollGpu,
    batch: &ScopedBatch,
    k_src: &SharedBuffer,
    v_src: &SharedBuffer,
    k_dst: &SharedBuffer,
    v_dst: &SharedBuffer,
    dst_elem_offset: usize,
    elems: usize,
) -> Result<()> {
    let byte_off = dst_elem_offset * 2;
    let byte_len = elems * 2;
    gpu.copy_bf16(
        batch,
        BufferSlice::whole(k_src),
        BufferSlice::whole(k_dst).subslice(byte_off, byte_len)?,
        elems,
    )?;
    gpu.copy_bf16(
        batch,
        BufferSlice::whole(v_src),
        BufferSlice::whole(v_dst).subslice(byte_off, byte_len)?,
        elems,
    )
}

pub(crate) fn upload_linear_full(gpu: &MovieRollGpu, lin: &MovieRollLinear) -> Result<GpuLinear> {
    upload_linear_row_slice(gpu, lin, 0, lin.out_features)
}

pub(crate) fn upload_linear_row_slice(
    gpu: &MovieRollGpu,
    lin: &MovieRollLinear,
    row_start: usize,
    row_end: usize,
) -> Result<GpuLinear> {
    if row_end > lin.out_features || row_start >= row_end {
        return Err(MovieRollError::InvalidConfig(format!(
            "invalid row slice {row_start}..{row_end} for out_features={}",
            lin.out_features
        )));
    }
    let out_f = row_end - row_start;
    let in_f = lin.in_features;
    let bias_slice = match lin.bias.as_deref() {
        Some(b) => Some(
            b.get(row_start..row_end)
                .ok_or_else(|| MovieRollError::Invariant("bias row slice OOB".to_owned()))?,
        ),
        None => None,
    };
    match &lin.storage {
        WeightStorage::DenseF32(w) => {
            let slice = w
                .get(row_start * in_f..row_end * in_f)
                .ok_or_else(|| MovieRollError::Invariant("weight row slice OOB".to_owned()))?;
            GpuLinear::from_f32_as_bf16(gpu, out_f, in_f, slice, bias_slice)
        }
        WeightStorage::Int8Rowwise { weight, scales } => {
            let w_i8 = weight
                .get(row_start * in_f..row_end * in_f)
                .ok_or_else(|| MovieRollError::Invariant("int8 weight row slice OOB".to_owned()))?;
            let w_u8: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();
            let s_slice = scales
                .get(row_start..row_end)
                .ok_or_else(|| MovieRollError::Invariant("int8 scale row slice OOB".to_owned()))?;
            GpuLinear::from_int8_rowwise(gpu, out_f, in_f, &w_u8, s_slice, bias_slice)
        }
    }
}
