//! GPU-resident `MMDoubleStreamBlock` execution (`DenoisePass`, `EncodeCleanPass`,
//! `KvRecomputePass`), reusable `DitStepScratch`, and [`GpuKvChunk`] storage
//! (`clade:DES-578` §4).
#![forbid(unsafe_code)]

use crate::{
    backend::{MovieRollLinear, WeightStorage},
    core::error::{MovieRollError, Result},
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

/// Pre-uploaded `f32` cosine & sine tables for one RoPE window slice.
#[derive(Debug)]
pub(crate) struct RopeGpuBufs {
    pub(crate) cos: SharedBuffer,
    pub(crate) sin: SharedBuffer,
}

/// Reusable 6-tensor AdaLN modulation scratch buffers (`shift/scale/gate` for MSA and MLP).
#[derive(Debug)]
pub(crate) struct Mod6Scratch {
    sh_msa: SharedBuffer,
    sc_msa: SharedBuffer,
    ga_msa: SharedBuffer,
    sh_mlp: SharedBuffer,
    sc_mlp: SharedBuffer,
    ga_mlp: SharedBuffer,
}

impl Mod6Scratch {
    fn alloc(gpu: &MovieRollGpu, bytes: usize) -> Result<Self> {
        Ok(Self {
            sh_msa: gpu.alloc_buffer(bytes)?,
            sc_msa: gpu.alloc_buffer(bytes)?,
            ga_msa: gpu.alloc_buffer(bytes)?,
            sh_mlp: gpu.alloc_buffer(bytes)?,
            sc_mlp: gpu.alloc_buffer(bytes)?,
            ga_mlp: gpu.alloc_buffer(bytes)?,
        })
    }

    fn capacity_bytes(&self) -> usize {
        self.sh_msa.byte_len()
    }
}

/// Reusable per-step DiT scratch arena shared across all 54 blocks in a single `ScopedBatch`.
///
/// Eliminates ~1,900 Metal/CUDA buffer allocations and 54 CPU-GPU synchronization stalls per
/// denoising step by reusing ping-pong activation buffers and intermediate workspace slices.
#[derive(Debug)]
pub(crate) struct DitStepScratch {
    pub(crate) img_a: SharedBuffer,
    pub(crate) img_b: SharedBuffer,
    pub(crate) txt_a: SharedBuffer,
    pub(crate) txt_b: SharedBuffer,
    pub(crate) img_normed: SharedBuffer,
    pub(crate) iq: SharedBuffer,
    pub(crate) ik: SharedBuffer,
    pub(crate) iv: SharedBuffer,
    pub(crate) txt_normed: SharedBuffer,
    pub(crate) tq: SharedBuffer,
    pub(crate) tk: SharedBuffer,
    pub(crate) tv: SharedBuffer,
    pub(crate) k_all: SharedBuffer,
    pub(crate) v_all: SharedBuffer,
    pub(crate) img_attn_out: SharedBuffer,
    pub(crate) txt_attn_out: SharedBuffer,
    pub(crate) img_proj: SharedBuffer,
    pub(crate) txt_proj: SharedBuffer,
    pub(crate) img_mid: SharedBuffer,
    pub(crate) txt_mid: SharedBuffer,
    pub(crate) img_mlp: SharedBuffer,
    pub(crate) txt_mlp: SharedBuffer,
    pub(crate) im: Mod6Scratch,
    pub(crate) tm: Mod6Scratch,
}

impl DitStepScratch {
    /// Allocates or grows every buffer in the arena to fit at least the requested geometry.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        gpu: &MovieRollGpu,
        img_tokens: usize,
        img_frames: usize,
        txt_tokens: usize,
        max_total_kv: usize,
        hidden: usize,
        mlp_hidden: usize,
    ) -> Result<&'a Self> {
        let img_bytes = (img_tokens * hidden * 2).max(16);
        let txt_bytes = (txt_tokens.max(1) * hidden * 2).max(16);
        let kv_bytes = (max_total_kv.max(img_tokens) * hidden * 2).max(16);
        let img_mlp_bytes = (img_tokens * mlp_hidden * 2).max(16);
        let txt_mlp_bytes = (txt_tokens.max(1) * mlp_hidden * 2).max(16);
        let im_bytes = (img_frames.max(1) * hidden * 2).max(16);
        let tm_bytes = (hidden * 2).max(16);

        let needs_grow = slot.as_ref().is_none_or(|s| {
            s.img_a.byte_len() < img_bytes
                || s.txt_a.byte_len() < txt_bytes
                || s.k_all.byte_len() < kv_bytes
                || s.img_mlp.byte_len() < img_mlp_bytes
                || s.txt_mlp.byte_len() < txt_mlp_bytes
                || s.im.capacity_bytes() < im_bytes
                || s.tm.capacity_bytes() < tm_bytes
        });

        if needs_grow {
            let prev = slot.as_ref();
            let img_cap = img_bytes.max(prev.map_or(0, |s| s.img_a.byte_len()));
            let txt_cap = txt_bytes.max(prev.map_or(0, |s| s.txt_a.byte_len()));
            let kv_cap = kv_bytes.max(prev.map_or(0, |s| s.k_all.byte_len()));
            let img_mlp_cap = img_mlp_bytes.max(prev.map_or(0, |s| s.img_mlp.byte_len()));
            let txt_mlp_cap = txt_mlp_bytes.max(prev.map_or(0, |s| s.txt_mlp.byte_len()));
            let im_cap = im_bytes.max(prev.map_or(0, |s| s.im.capacity_bytes()));
            let tm_cap = tm_bytes.max(prev.map_or(0, |s| s.tm.capacity_bytes()));

            *slot = Some(Self {
                img_a: gpu.alloc_buffer(img_cap)?,
                img_b: gpu.alloc_buffer(img_cap)?,
                txt_a: gpu.alloc_buffer(txt_cap)?,
                txt_b: gpu.alloc_buffer(txt_cap)?,
                img_normed: gpu.alloc_buffer(img_cap)?,
                iq: gpu.alloc_buffer(img_cap)?,
                ik: gpu.alloc_buffer(img_cap)?,
                iv: gpu.alloc_buffer(img_cap)?,
                txt_normed: gpu.alloc_buffer(txt_cap)?,
                tq: gpu.alloc_buffer(txt_cap)?,
                tk: gpu.alloc_buffer(txt_cap)?,
                tv: gpu.alloc_buffer(txt_cap)?,
                k_all: gpu.alloc_buffer(kv_cap)?,
                v_all: gpu.alloc_buffer(kv_cap)?,
                img_attn_out: gpu.alloc_buffer(img_cap)?,
                txt_attn_out: gpu.alloc_buffer(txt_cap)?,
                img_proj: gpu.alloc_buffer(img_cap)?,
                txt_proj: gpu.alloc_buffer(txt_cap)?,
                img_mid: gpu.alloc_buffer(img_cap)?,
                txt_mid: gpu.alloc_buffer(txt_cap)?,
                img_mlp: gpu.alloc_buffer(img_mlp_cap)?,
                txt_mlp: gpu.alloc_buffer(txt_mlp_cap)?,
                im: Mod6Scratch::alloc(gpu, im_cap)?,
                tm: Mod6Scratch::alloc(gpu, tm_cap)?,
            });
        }

        slot.as_ref()
            .ok_or_else(|| MovieRollError::Invariant("DitStepScratch missing".to_owned()))
    }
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

    fn compute_into(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        vec_ready: &SharedBuffer,
        bufs: &Mod6Scratch,
        frames: usize,
        hidden: usize,
    ) -> Result<()> {
        let bytes = frames * hidden * 2;
        let x = BufferSlice::whole(vec_ready);
        self.shift_msa.forward(
            gpu,
            batch,
            x,
            BufferSlice::whole(&bufs.sh_msa).subslice(0, bytes)?,
            frames,
        )?;
        self.scale_msa.forward(
            gpu,
            batch,
            x,
            BufferSlice::whole(&bufs.sc_msa).subslice(0, bytes)?,
            frames,
        )?;
        self.gate_msa.forward(
            gpu,
            batch,
            x,
            BufferSlice::whole(&bufs.ga_msa).subslice(0, bytes)?,
            frames,
        )?;
        self.shift_mlp.forward(
            gpu,
            batch,
            x,
            BufferSlice::whole(&bufs.sh_mlp).subslice(0, bytes)?,
            frames,
        )?;
        self.scale_mlp.forward(
            gpu,
            batch,
            x,
            BufferSlice::whole(&bufs.sc_mlp).subslice(0, bytes)?,
            frames,
        )?;
        self.gate_mlp.forward(
            gpu,
            batch,
            x,
            BufferSlice::whole(&bufs.ga_mlp).subslice(0, bytes)?,
            frames,
        )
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
        res_in: BufferSlice<'_>,
        attn_out: BufferSlice<'_>,
        m: &Mod6Scratch,
        frames: usize,
        tokens: usize,
        hidden: usize,
        mlp_hidden: usize,
        tpf: usize,
        scratch_norm: BufferSlice<'_>,
        scratch_proj: BufferSlice<'_>,
        scratch_mid: BufferSlice<'_>,
        scratch_mlp: BufferSlice<'_>,
        out: BufferSlice<'_>,
    ) -> Result<()> {
        let mod_bytes = frames * hidden * 2;
        let ga_msa = BufferSlice::whole(&m.ga_msa).subslice(0, mod_bytes)?;
        let sh_mlp = BufferSlice::whole(&m.sh_mlp).subslice(0, mod_bytes)?;
        let sc_mlp = BufferSlice::whole(&m.sc_mlp).subslice(0, mod_bytes)?;
        let ga_mlp = BufferSlice::whole(&m.ga_mlp).subslice(0, mod_bytes)?;

        self.proj
            .forward(gpu, batch, attn_out, scratch_proj, tokens)?;
        gpu.gate_residual_bf16(
            batch,
            res_in,
            scratch_proj,
            ga_msa,
            scratch_mid,
            tokens,
            hidden,
            tpf,
        )?;
        gpu.adaln_modulate_bf16(
            batch,
            scratch_mid,
            sh_mlp,
            sc_mlp,
            scratch_norm,
            tokens,
            hidden,
            tpf,
            1e-6,
        )?;
        self.fc1
            .forward(gpu, batch, scratch_norm, scratch_mlp, tokens)?;
        gpu.gelu_tanh_bf16(batch, scratch_mlp, scratch_mlp, tokens * mlp_hidden)?;
        self.fc2
            .forward(gpu, batch, scratch_mlp, scratch_proj, tokens)?;
        gpu.gate_residual_bf16(
            batch,
            scratch_mid,
            scratch_proj,
            ga_mlp,
            out,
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

    /// Encodes one read-only denoising block (`DenoisePass`) directly into `batch` using `s`
    /// with zero buffer allocations and zero inter-layer CPU-GPU syncs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_denoise(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        s: &DitStepScratch,
        img_in: BufferSlice<'_>,
        txt_in: BufferSlice<'_>,
        img_out: BufferSlice<'_>,
        txt_out: BufferSlice<'_>,
        img_vec_ready: &SharedBuffer,
        txt_vec_ready: &SharedBuffer,
        img_tokens: usize,
        img_frames: usize,
        txt_tokens: usize,
        q_rope: &RopeGpuBufs,
        k_rope: &RopeGpuBufs,
        history: &[&GpuKvChunk],
    ) -> Result<()> {
        let h = self.hidden_size;
        let tpf = img_tokens
            .checked_div(img_frames)
            .ok_or_else(|| MovieRollError::Invariant("img_frames must be positive".to_owned()))?;
        let past_tokens: usize = history.iter().map(|c| c.num_tokens).sum();
        let total_img_kv = past_tokens + img_tokens;
        let total_kv = total_img_kv + txt_tokens;

        let img_bytes = img_tokens * h * 2;
        let txt_bytes = txt_tokens * h * 2;
        let kv_bytes = total_kv * h * 2;
        let img_mlp_bytes = img_tokens * self.mlp_hidden * 2;
        let txt_mlp_bytes = txt_tokens * self.mlp_hidden * 2;

        let img_normed = BufferSlice::whole(&s.img_normed).subslice(0, img_bytes)?;
        let iq = BufferSlice::whole(&s.iq).subslice(0, img_bytes)?;
        let ik = BufferSlice::whole(&s.ik).subslice(0, img_bytes)?;
        let iv = BufferSlice::whole(&s.iv).subslice(0, img_bytes)?;
        let txt_normed = BufferSlice::whole(&s.txt_normed).subslice(0, txt_bytes)?;
        let tq = BufferSlice::whole(&s.tq).subslice(0, txt_bytes)?;
        let tk = BufferSlice::whole(&s.tk).subslice(0, txt_bytes)?;
        let tv = BufferSlice::whole(&s.tv).subslice(0, txt_bytes)?;
        let k_all = BufferSlice::whole(&s.k_all).subslice(0, kv_bytes)?;
        let v_all = BufferSlice::whole(&s.v_all).subslice(0, kv_bytes)?;
        let img_attn_out = BufferSlice::whole(&s.img_attn_out).subslice(0, img_bytes)?;
        let txt_attn_out = BufferSlice::whole(&s.txt_attn_out).subslice(0, txt_bytes)?;
        let img_proj = BufferSlice::whole(&s.img_proj).subslice(0, img_bytes)?;
        let txt_proj = BufferSlice::whole(&s.txt_proj).subslice(0, txt_bytes)?;
        let img_mid = BufferSlice::whole(&s.img_mid).subslice(0, img_bytes)?;
        let txt_mid = BufferSlice::whole(&s.txt_mid).subslice(0, txt_bytes)?;
        let img_mlp = BufferSlice::whole(&s.img_mlp).subslice(0, img_mlp_bytes)?;
        let txt_mlp = BufferSlice::whole(&s.txt_mlp).subslice(0, txt_mlp_bytes)?;

        self.img
            .mod6
            .compute_into(gpu, batch, img_vec_ready, &s.im, img_frames, h)?;
        self.txt
            .mod6
            .compute_into(gpu, batch, txt_vec_ready, &s.tm, 1, h)?;

        self.encode_qkv(
            gpu, batch, &self.img, img_in, &s.im, img_frames, img_normed, iq, ik, iv, img_tokens,
            tpf,
        )?;
        self.encode_qkv(
            gpu, batch, &self.txt, txt_in, &s.tm, 1, txt_normed, tq, tk, tv, txt_tokens, txt_tokens,
        )?;

        let mut cursor = copy_history_kv(gpu, batch, history, &s.k_all, &s.v_all, h)?;
        copy_kv_pair_slices(
            gpu,
            batch,
            ik,
            iv,
            &s.k_all,
            &s.v_all,
            cursor,
            img_tokens * h,
        )?;
        cursor += img_tokens * h;
        copy_kv_pair_slices(
            gpu,
            batch,
            tk,
            tv,
            &s.k_all,
            &s.v_all,
            cursor,
            txt_tokens * h,
        )?;

        gpu.rope_3d_bf16(
            batch,
            iq,
            BufferSlice::whole(&q_rope.cos),
            BufferSlice::whole(&q_rope.sin),
            iq,
            img_tokens,
            self.heads_num,
            self.head_dim,
        )?;
        gpu.rope_3d_bf16(
            batch,
            BufferSlice::whole(&s.k_all).subslice(0, total_img_kv * h * 2)?,
            BufferSlice::whole(&k_rope.cos),
            BufferSlice::whole(&k_rope.sin),
            BufferSlice::whole(&s.k_all).subslice(0, total_img_kv * h * 2)?,
            total_img_kv,
            self.heads_num,
            self.head_dim,
        )?;

        gpu.sdpa_bf16(
            batch,
            iq,
            k_all,
            v_all,
            img_attn_out,
            img_tokens,
            total_kv,
            self.heads_num,
            self.head_dim,
        )?;
        let txt_kv_off = past_tokens * h * 2;
        let txt_kv_len = img_tokens + txt_tokens;
        gpu.sdpa_bf16(
            batch,
            tq,
            BufferSlice::whole(&s.k_all).subslice(txt_kv_off, txt_kv_len * h * 2)?,
            BufferSlice::whole(&s.v_all).subslice(txt_kv_off, txt_kv_len * h * 2)?,
            txt_attn_out,
            txt_tokens,
            txt_kv_len,
            self.heads_num,
            self.head_dim,
        )?;

        self.img.finish_stream(
            gpu,
            batch,
            img_in,
            img_attn_out,
            &s.im,
            img_frames,
            img_tokens,
            h,
            self.mlp_hidden,
            tpf,
            img_normed,
            img_proj,
            img_mid,
            img_mlp,
            img_out,
        )?;
        self.txt.finish_stream(
            gpu,
            batch,
            txt_in,
            txt_attn_out,
            &s.tm,
            1,
            txt_tokens,
            h,
            self.mlp_hidden,
            txt_tokens,
            txt_normed,
            txt_proj,
            txt_mid,
            txt_mlp,
            txt_out,
        )
    }

    /// Encodes `t = 0` image-only clean-chunk KV pass (`EncodeCleanPass`) into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_clean(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        s: &DitStepScratch,
        img_in: BufferSlice<'_>,
        img_out: BufferSlice<'_>,
        img_vec_ready: &SharedBuffer,
        img_tokens: usize,
        img_frames: usize,
        q_rope: &RopeGpuBufs,
        k_rope: &RopeGpuBufs,
        history: &[&GpuKvChunk],
        is_last_layer: bool,
    ) -> Result<GpuKvChunk> {
        let h = self.hidden_size;
        let tpf = img_tokens / img_frames.max(1);
        let past_tokens: usize = history.iter().map(|c| c.num_tokens).sum();
        let total_kv = past_tokens + img_tokens;
        let img_bytes = img_tokens * h * 2;
        let mod_bytes = img_frames * h * 2;

        let img_normed = BufferSlice::whole(&s.img_normed).subslice(0, img_bytes)?;
        let iq = BufferSlice::whole(&s.iq).subslice(0, img_bytes)?;
        let key_out = gpu.alloc_buffer(img_bytes)?;
        let val_out = gpu.alloc_buffer(img_bytes)?;

        self.img
            .mod6
            .compute_into(gpu, batch, img_vec_ready, &s.im, img_frames, h)?;
        gpu.adaln_modulate_bf16(
            batch,
            img_in,
            BufferSlice::whole(&s.im.sh_msa).subslice(0, mod_bytes)?,
            BufferSlice::whole(&s.im.sc_msa).subslice(0, mod_bytes)?,
            img_normed,
            img_tokens,
            h,
            tpf,
            1e-6,
        )?;
        self.img.k.forward(
            gpu,
            batch,
            img_normed,
            BufferSlice::whole(&key_out),
            img_tokens,
        )?;
        self.img.v.forward(
            gpu,
            batch,
            img_normed,
            BufferSlice::whole(&val_out),
            img_tokens,
        )?;
        gpu.rmsnorm_head_bf16(
            batch,
            BufferSlice::whole(&key_out),
            BufferSlice::whole(&self.img.k_norm),
            BufferSlice::whole(&key_out),
            img_tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;

        if !is_last_layer {
            let kv_bytes = total_kv * h * 2;
            let k_all = BufferSlice::whole(&s.k_all).subslice(0, kv_bytes)?;
            let v_all = BufferSlice::whole(&s.v_all).subslice(0, kv_bytes)?;
            let attn_out = BufferSlice::whole(&s.img_attn_out).subslice(0, img_bytes)?;
            let proj = BufferSlice::whole(&s.img_proj).subslice(0, img_bytes)?;
            let mid = BufferSlice::whole(&s.img_mid).subslice(0, img_bytes)?;
            let mlp =
                BufferSlice::whole(&s.img_mlp).subslice(0, img_tokens * self.mlp_hidden * 2)?;

            self.img.q.forward(gpu, batch, img_normed, iq, img_tokens)?;
            gpu.rmsnorm_head_bf16(
                batch,
                iq,
                BufferSlice::whole(&self.img.q_norm),
                iq,
                img_tokens * self.heads_num,
                self.head_dim,
                1e-6,
            )?;
            let cursor = copy_history_kv(gpu, batch, history, &s.k_all, &s.v_all, h)?;
            copy_kv_pair_slices(
                gpu,
                batch,
                BufferSlice::whole(&key_out),
                BufferSlice::whole(&val_out),
                &s.k_all,
                &s.v_all,
                cursor,
                img_tokens * h,
            )?;
            gpu.rope_3d_bf16(
                batch,
                iq,
                BufferSlice::whole(&q_rope.cos),
                BufferSlice::whole(&q_rope.sin),
                iq,
                img_tokens,
                self.heads_num,
                self.head_dim,
            )?;
            gpu.rope_3d_bf16(
                batch,
                k_all,
                BufferSlice::whole(&k_rope.cos),
                BufferSlice::whole(&k_rope.sin),
                k_all,
                total_kv,
                self.heads_num,
                self.head_dim,
            )?;
            gpu.sdpa_bf16(
                batch,
                iq,
                k_all,
                v_all,
                attn_out,
                img_tokens,
                total_kv,
                self.heads_num,
                self.head_dim,
            )?;
            self.img.finish_stream(
                gpu,
                batch,
                img_in,
                attn_out,
                &s.im,
                img_frames,
                img_tokens,
                h,
                self.mlp_hidden,
                tpf,
                img_normed,
                proj,
                mid,
                mlp,
                img_out,
            )?;
        }

        Ok(GpuKvChunk {
            num_tokens: img_tokens,
            num_frames: img_frames,
            key: key_out,
            value: val_out,
        })
    }

    /// Encodes `t = 0` block-causal KV recomputation pass (`KvRecomputePass`, FBCA) into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_kv_recompute(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        s: &DitStepScratch,
        img_in: BufferSlice<'_>,
        img_out: BufferSlice<'_>,
        img_vec_ready: &SharedBuffer,
        chunk_frame_counts: &[usize],
        tpf: usize,
        full_rope: &RopeGpuBufs,
        is_last_layer: bool,
    ) -> Result<Vec<GpuKvChunk>> {
        let h = self.hidden_size;
        let total_frames: usize = chunk_frame_counts.iter().sum();
        let total_tokens = total_frames * tpf;
        let img_bytes = total_tokens * h * 2;
        let mod_bytes = total_frames * h * 2;

        let img_normed = BufferSlice::whole(&s.img_normed).subslice(0, img_bytes)?;
        let iq = BufferSlice::whole(&s.iq).subslice(0, img_bytes)?;
        let ik = BufferSlice::whole(&s.ik).subslice(0, img_bytes)?;
        let iv = BufferSlice::whole(&s.iv).subslice(0, img_bytes)?;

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

        self.img
            .mod6
            .compute_into(gpu, batch, img_vec_ready, &s.im, total_frames, h)?;
        gpu.adaln_modulate_bf16(
            batch,
            img_in,
            BufferSlice::whole(&s.im.sh_msa).subslice(0, mod_bytes)?,
            BufferSlice::whole(&s.im.sc_msa).subslice(0, mod_bytes)?,
            img_normed,
            total_tokens,
            h,
            tpf,
            1e-6,
        )?;
        self.img
            .k
            .forward(gpu, batch, img_normed, ik, total_tokens)?;
        self.img
            .v
            .forward(gpu, batch, img_normed, iv, total_tokens)?;
        gpu.rmsnorm_head_bf16(
            batch,
            ik,
            BufferSlice::whole(&self.img.k_norm),
            ik,
            total_tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;

        let mut cursor = 0usize;
        for chunk in &saved_chunks {
            let elems = chunk.num_tokens * h;
            gpu.copy_bf16(
                batch,
                BufferSlice::whole(&s.ik).subslice(cursor * 2, elems * 2)?,
                BufferSlice::whole(&chunk.key),
                elems,
            )?;
            gpu.copy_bf16(
                batch,
                BufferSlice::whole(&s.iv).subslice(cursor * 2, elems * 2)?,
                BufferSlice::whole(&chunk.value),
                elems,
            )?;
            cursor += elems;
        }
        if is_last_layer {
            return Ok(saved_chunks);
        }

        let attn_out = BufferSlice::whole(&s.img_attn_out).subslice(0, img_bytes)?;
        let proj = BufferSlice::whole(&s.img_proj).subslice(0, img_bytes)?;
        let mid = BufferSlice::whole(&s.img_mid).subslice(0, img_bytes)?;
        let mlp = BufferSlice::whole(&s.img_mlp).subslice(0, total_tokens * self.mlp_hidden * 2)?;

        self.img
            .q
            .forward(gpu, batch, img_normed, iq, total_tokens)?;
        gpu.rmsnorm_head_bf16(
            batch,
            iq,
            BufferSlice::whole(&self.img.q_norm),
            iq,
            total_tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;
        gpu.rope_3d_bf16(
            batch,
            iq,
            BufferSlice::whole(&full_rope.cos),
            BufferSlice::whole(&full_rope.sin),
            iq,
            total_tokens,
            self.heads_num,
            self.head_dim,
        )?;
        gpu.rope_3d_bf16(
            batch,
            ik,
            BufferSlice::whole(&full_rope.cos),
            BufferSlice::whole(&full_rope.sin),
            ik,
            total_tokens,
            self.heads_num,
            self.head_dim,
        )?;

        let mut tok_start = 0usize;
        for &f in chunk_frame_counts {
            let ct = f * tpf;
            let tok_end = tok_start + ct;
            gpu.sdpa_bf16(
                batch,
                BufferSlice::whole(&s.iq).subslice(tok_start * h * 2, ct * h * 2)?,
                BufferSlice::whole(&s.ik).subslice(0, tok_end * h * 2)?,
                BufferSlice::whole(&s.iv).subslice(0, tok_end * h * 2)?,
                BufferSlice::whole(&s.img_attn_out).subslice(tok_start * h * 2, ct * h * 2)?,
                ct,
                tok_end,
                self.heads_num,
                self.head_dim,
            )?;
            tok_start = tok_end;
        }
        self.img.finish_stream(
            gpu,
            batch,
            img_in,
            attn_out,
            &s.im,
            total_frames,
            total_tokens,
            h,
            self.mlp_hidden,
            tpf,
            img_normed,
            proj,
            mid,
            mlp,
            img_out,
        )?;
        Ok(saved_chunks)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qkv(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        sw: &StreamWeights,
        x: BufferSlice<'_>,
        m: &Mod6Scratch,
        frames: usize,
        normed: BufferSlice<'_>,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        tokens: usize,
        tpf: usize,
    ) -> Result<()> {
        let mod_bytes = frames * self.hidden_size * 2;
        gpu.adaln_modulate_bf16(
            batch,
            x,
            BufferSlice::whole(&m.sh_msa).subslice(0, mod_bytes)?,
            BufferSlice::whole(&m.sc_msa).subslice(0, mod_bytes)?,
            normed,
            tokens,
            self.hidden_size,
            tpf,
            1e-6,
        )?;
        sw.q.forward(gpu, batch, normed, q, tokens)?;
        sw.k.forward(gpu, batch, normed, k, tokens)?;
        sw.v.forward(gpu, batch, normed, v, tokens)?;
        gpu.rmsnorm_head_bf16(
            batch,
            q,
            BufferSlice::whole(&sw.q_norm),
            q,
            tokens * self.heads_num,
            self.head_dim,
            1e-6,
        )?;
        gpu.rmsnorm_head_bf16(
            batch,
            k,
            BufferSlice::whole(&sw.k_norm),
            k,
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
        copy_kv_pair_slices(
            gpu,
            batch,
            BufferSlice::whole(&chunk.key),
            BufferSlice::whole(&chunk.value),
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
fn copy_kv_pair_slices(
    gpu: &MovieRollGpu,
    batch: &ScopedBatch,
    k_src: BufferSlice<'_>,
    v_src: BufferSlice<'_>,
    k_dst: &SharedBuffer,
    v_dst: &SharedBuffer,
    dst_elem_offset: usize,
    elems: usize,
) -> Result<()> {
    let byte_off = dst_elem_offset * 2;
    let byte_len = elems * 2;
    gpu.copy_bf16(
        batch,
        k_src,
        BufferSlice::whole(k_dst).subslice(byte_off, byte_len)?,
        elems,
    )?;
    gpu.copy_bf16(
        batch,
        v_src,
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
