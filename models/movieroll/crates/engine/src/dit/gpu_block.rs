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

/// Reusable fused 6-slot AdaLN modulation buffer (`[frames, 6 * hidden]`).
#[derive(Debug)]
pub(crate) struct Mod6Scratch {
    buf: SharedBuffer,
}

impl Mod6Scratch {
    fn alloc(gpu: &MovieRollGpu, bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: gpu.alloc_buffer(bytes)?,
        })
    }

    fn capacity_bytes(&self) -> usize {
        self.buf.byte_len()
    }

    /// Returns a slice starting at slot `slot_idx` (`0..6`) of row 0 with sufficient length to
    /// cover `frames` strided rows (`stride = 6 * hidden`).
    fn slot_slice(&self, slot_idx: usize, frames: usize, hidden: usize) -> Result<BufferSlice<'_>> {
        let start = slot_idx * hidden * 2;
        let len = ((frames.saturating_sub(1)) * 6 * hidden + hidden) * 2;
        Ok(BufferSlice::whole(&self.buf).subslice(start, len)?)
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
    pub(crate) img_qkv: SharedBuffer,
    pub(crate) iq: SharedBuffer,
    pub(crate) ik: SharedBuffer,
    pub(crate) iv: SharedBuffer,
    pub(crate) txt_normed: SharedBuffer,
    pub(crate) txt_qkv: SharedBuffer,
    pub(crate) tq: SharedBuffer,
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
        let img_qkv_bytes = (img_tokens * 3 * hidden * 2).max(16);
        let txt_bytes = (txt_tokens.max(1) * hidden * 2).max(16);
        let txt_qkv_bytes = (txt_tokens.max(1) * 3 * hidden * 2).max(16);
        let kv_bytes = (max_total_kv.max(img_tokens) * hidden * 2).max(16);
        let img_mlp_bytes = (img_tokens * mlp_hidden * 2).max(16);
        let txt_mlp_bytes = (txt_tokens.max(1) * mlp_hidden * 2).max(16);
        let im_bytes = (img_frames.max(1) * 6 * hidden * 2).max(16);
        let tm_bytes = (6 * hidden * 2).max(16);

        // Grow each buffer group independently so growing `k_all`/`v_all` as HieraKV history
        // accumulates never reallocates all 24 scratch buffers simultaneously (saves ~3 GiB peak).
        if let Some(s) = slot.as_mut() {
            if s.img_a.byte_len() < img_bytes {
                s.img_a = gpu.alloc_buffer(img_bytes)?;
                s.img_b = gpu.alloc_buffer(img_bytes)?;
                s.img_normed = gpu.alloc_buffer(img_bytes)?;
                s.iq = gpu.alloc_buffer(img_bytes)?;
                s.ik = gpu.alloc_buffer(img_bytes)?;
                s.iv = gpu.alloc_buffer(img_bytes)?;
                s.img_attn_out = gpu.alloc_buffer(img_bytes)?;
                s.img_proj = gpu.alloc_buffer(img_bytes)?;
                s.img_mid = gpu.alloc_buffer(img_bytes)?;
            }
            if s.img_qkv.byte_len() < img_qkv_bytes {
                s.img_qkv = gpu.alloc_buffer(img_qkv_bytes)?;
            }
            if s.txt_a.byte_len() < txt_bytes {
                s.txt_a = gpu.alloc_buffer(txt_bytes)?;
                s.txt_b = gpu.alloc_buffer(txt_bytes)?;
                s.txt_normed = gpu.alloc_buffer(txt_bytes)?;
                s.tq = gpu.alloc_buffer(txt_bytes)?;
                s.txt_attn_out = gpu.alloc_buffer(txt_bytes)?;
                s.txt_proj = gpu.alloc_buffer(txt_bytes)?;
                s.txt_mid = gpu.alloc_buffer(txt_bytes)?;
            }
            if s.txt_qkv.byte_len() < txt_qkv_bytes {
                s.txt_qkv = gpu.alloc_buffer(txt_qkv_bytes)?;
            }
            if s.k_all.byte_len() < kv_bytes {
                s.k_all = gpu.alloc_buffer(kv_bytes)?;
                s.v_all = gpu.alloc_buffer(kv_bytes)?;
            }
            if s.img_mlp.byte_len() < img_mlp_bytes {
                s.img_mlp = gpu.alloc_buffer(img_mlp_bytes)?;
            }
            if s.txt_mlp.byte_len() < txt_mlp_bytes {
                s.txt_mlp = gpu.alloc_buffer(txt_mlp_bytes)?;
            }
            if s.im.capacity_bytes() < im_bytes {
                s.im = Mod6Scratch::alloc(gpu, im_bytes)?;
            }
            if s.tm.capacity_bytes() < tm_bytes {
                s.tm = Mod6Scratch::alloc(gpu, tm_bytes)?;
            }
        } else {
            *slot = Some(Self {
                img_a: gpu.alloc_buffer(img_bytes)?,
                img_b: gpu.alloc_buffer(img_bytes)?,
                txt_a: gpu.alloc_buffer(txt_bytes)?,
                txt_b: gpu.alloc_buffer(txt_bytes)?,
                img_normed: gpu.alloc_buffer(img_bytes)?,
                img_qkv: gpu.alloc_buffer(img_qkv_bytes)?,
                iq: gpu.alloc_buffer(img_bytes)?,
                ik: gpu.alloc_buffer(img_bytes)?,
                iv: gpu.alloc_buffer(img_bytes)?,
                txt_normed: gpu.alloc_buffer(txt_bytes)?,
                txt_qkv: gpu.alloc_buffer(txt_qkv_bytes)?,
                tq: gpu.alloc_buffer(txt_bytes)?,
                k_all: gpu.alloc_buffer(kv_bytes)?,
                v_all: gpu.alloc_buffer(kv_bytes)?,
                img_attn_out: gpu.alloc_buffer(img_bytes)?,
                txt_attn_out: gpu.alloc_buffer(txt_bytes)?,
                img_proj: gpu.alloc_buffer(img_bytes)?,
                txt_proj: gpu.alloc_buffer(txt_bytes)?,
                img_mid: gpu.alloc_buffer(img_bytes)?,
                txt_mid: gpu.alloc_buffer(txt_bytes)?,
                img_mlp: gpu.alloc_buffer(img_mlp_bytes)?,
                txt_mlp: gpu.alloc_buffer(txt_mlp_bytes)?,
                im: Mod6Scratch::alloc(gpu, im_bytes)?,
                tm: Mod6Scratch::alloc(gpu, tm_bytes)?,
            });
        }

        slot.as_ref()
            .ok_or_else(|| MovieRollError::Invariant("DitStepScratch missing".to_owned()))
    }
}

/// Fused 6-modulation linear projection (`[6 * hidden, mod_in_dim]`), replacing 6 separate GEMMs
/// per stream with 1 wide GEMM (648 -> 108 launches per denoising step).
#[derive(Debug)]
pub(crate) struct GpuMod6 {
    proj: GpuLinear,
}

impl GpuMod6 {
    fn from_cpu(gpu: &MovieRollGpu, lin: &MovieRollLinear) -> Result<Self> {
        Ok(Self {
            proj: upload_linear_full(gpu, lin)?,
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
        let bytes = frames * 6 * hidden * 2;
        self.proj.forward(
            gpu,
            batch,
            BufferSlice::whole(vec_ready),
            BufferSlice::whole(&bufs.buf).subslice(0, bytes)?,
            frames,
        )
    }

    fn memory_bytes(&self) -> usize {
        self.proj.memory_bytes()
    }
}

#[derive(Debug)]
struct StreamWeights {
    mod6: GpuMod6,
    qkv: GpuLinear,
    q_norm: SharedBuffer,
    k_norm: SharedBuffer,
    proj: GpuLinear,
    fc1: GpuLinear,
    fc2: GpuLinear,
}

impl StreamWeights {
    fn memory_bytes(&self) -> usize {
        self.mod6.memory_bytes()
            + self.qkv.memory_bytes()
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
        let mod_stride = 6 * hidden;
        let ga_msa = m.slot_slice(2, frames, hidden)?;
        let sh_mlp = m.slot_slice(3, frames, hidden)?;
        let sc_mlp = m.slot_slice(4, frames, hidden)?;
        let ga_mlp = m.slot_slice(5, frames, hidden)?;

        #[cfg(feature = "cuda")]
        let fused_proj = gpu.try_linear_gate_residual_int8_w8a8_cuda(
            batch,
            attn_out,
            &self.proj,
            res_in,
            ga_msa,
            scratch_mid,
            tokens,
            tpf,
            mod_stride,
        )?;
        #[cfg(not(feature = "cuda"))]
        let fused_proj = false;
        if !fused_proj {
            self.proj
                .forward(gpu, batch, attn_out, scratch_proj, tokens)?;
            gpu.gate_residual_strided_bf16(
                batch,
                res_in,
                scratch_proj,
                ga_msa,
                scratch_mid,
                tokens,
                hidden,
                tpf,
                mod_stride,
            )?;
        }

        #[cfg(feature = "cuda")]
        let fused_mlp = gpu.try_adaln_mlp_fused_gate_residual_int8_cuda(
            batch,
            scratch_mid,
            sh_mlp,
            sc_mlp,
            ga_mlp,
            &self.fc1,
            &self.fc2,
            out,
            tokens,
            tpf,
            1e-6,
            mod_stride,
        )?;
        #[cfg(not(feature = "cuda"))]
        let fused_mlp = false;
        if fused_mlp {
            return Ok(());
        }

        #[cfg(feature = "cuda")]
        let fused_fc1 = gpu.try_adaln_linear_int8_w8a8_cuda(
            batch,
            scratch_mid,
            sh_mlp,
            sc_mlp,
            &self.fc1,
            scratch_mlp,
            tokens,
            hidden,
            tpf,
            1e-6,
            mod_stride,
        )?;
        #[cfg(not(feature = "cuda"))]
        let fused_fc1 = false;
        if !fused_fc1 {
            gpu.adaln_modulate_strided_bf16(
                batch,
                scratch_mid,
                sh_mlp,
                sc_mlp,
                scratch_norm,
                tokens,
                hidden,
                tpf,
                1e-6,
                mod_stride,
            )?;
            self.fc1
                .forward(gpu, batch, scratch_norm, scratch_mlp, tokens)?;
        }

        #[cfg(feature = "cuda")]
        let fused_fc2 = gpu.try_gelu_linear_int8_w8a8_cuda(
            batch,
            scratch_mlp,
            &self.fc2,
            scratch_proj,
            tokens,
        )?;
        #[cfg(not(feature = "cuda"))]
        let fused_fc2 = false;
        if !fused_fc2 {
            gpu.gelu_tanh_bf16(batch, scratch_mlp, scratch_mlp, tokens * mlp_hidden)?;
            self.fc2
                .forward(gpu, batch, scratch_mlp, scratch_proj, tokens)?;
        }
        gpu.gate_residual_strided_bf16(
            batch,
            scratch_mid,
            scratch_proj,
            ga_mlp,
            out,
            tokens,
            hidden,
            tpf,
            mod_stride,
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
            mod6: GpuMod6::from_cpu(gpu, &blk.img_mod)?,
            qkv: upload_linear_full(gpu, &blk.img_attn_qkv)?,
            q_norm: gpu.buffer_from_f32_as_bf16(&blk.img_attn_q_norm)?,
            k_norm: gpu.buffer_from_f32_as_bf16(&blk.img_attn_k_norm)?,
            proj: upload_linear_full(gpu, &blk.img_attn_proj)?,
            fc1: upload_linear_full(gpu, &blk.img_mlp.fc1)?,
            fc2: upload_linear_full(gpu, &blk.img_mlp.fc2)?,
        };
        let txt = StreamWeights {
            mod6: GpuMod6::from_cpu(gpu, &blk.txt_mod)?,
            qkv: upload_linear_full(gpu, &blk.txt_attn_qkv)?,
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
    ///
    /// Historical KV chunks in `history` are already 3D-RoPE rotated at their compact frame
    /// offsets (`clade:DES-592` §4.1), so only the active window's Q and K require RoPE.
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
        history: &[&GpuKvChunk],
        sage_sparge_topk: Option<f32>,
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
        let txt_normed = BufferSlice::whole(&s.txt_normed).subslice(0, txt_bytes)?;
        let tq = BufferSlice::whole(&s.tq).subslice(0, txt_bytes)?;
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

        let img_qkv = BufferSlice::whole(&s.img_qkv).subslice(0, img_bytes * 3)?;
        let txt_qkv = BufferSlice::whole(&s.txt_qkv).subslice(0, txt_bytes * 3)?;
        let _ = copy_history_kv(gpu, batch, history, &s.k_all, &s.v_all, h)?;
        let img_k_dst = BufferSlice::whole(&s.k_all).subslice(past_tokens * h * 2, img_bytes)?;
        let img_v_dst = BufferSlice::whole(&s.v_all).subslice(past_tokens * h * 2, img_bytes)?;
        let txt_k_dst = BufferSlice::whole(&s.k_all).subslice(total_img_kv * h * 2, txt_bytes)?;
        let txt_v_dst = BufferSlice::whole(&s.v_all).subslice(total_img_kv * h * 2, txt_bytes)?;
        self.encode_qkv(
            gpu,
            batch,
            &self.img,
            img_in,
            &s.im,
            img_frames,
            img_normed,
            img_qkv,
            iq,
            img_k_dst,
            img_v_dst,
            img_tokens,
            tpf,
            Some((q_rope, true, true)),
        )?;
        self.encode_qkv(
            gpu, batch, &self.txt, txt_in, &s.tm, 1, txt_normed, txt_qkv, tq, txt_k_dst, txt_v_dst,
            txt_tokens, txt_tokens, None,
        )?;

        #[cfg(feature = "cuda")]
        let used_sage_sparge = if let Some(topk) = sage_sparge_topk {
            gpu.try_sdpa_sage_sparge_d128_cuda(
                batch,
                iq,
                k_all,
                v_all,
                img_attn_out,
                img_tokens,
                total_kv,
                total_img_kv,
                past_tokens,
                tpf,
                self.heads_num,
                self.head_dim,
                topk,
            )?
        } else {
            false
        };
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let used_sage_sparge = if let Some(topk) = sage_sparge_topk {
            gpu.try_sdpa_sparge_d128_metal(
                batch,
                iq,
                k_all,
                v_all,
                img_attn_out,
                img_tokens,
                total_kv,
                total_img_kv,
                past_tokens,
                tpf,
                self.heads_num,
                self.head_dim,
                topk,
            )?
        } else {
            false
        };
        #[cfg(not(any(feature = "cuda", target_os = "macos")))]
        let used_sage_sparge = {
            let _ = sage_sparge_topk;
            false
        };
        if !used_sage_sparge {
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
        }
        // Text-stream queries always attend densely (`DenseReason::TextQuery`).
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
    ///
    /// Stores `key_out` already 3D-RoPE rotated at its compact frame offset (`q_rope`) so
    /// subsequent denoising steps never redundantly re-rotate cached history (`clade:DES-592`).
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
        history: &[&GpuKvChunk],
        is_last_layer: bool,
        use_sage_dense: bool,
    ) -> Result<GpuKvChunk> {
        let h = self.hidden_size;
        let tpf = img_tokens / img_frames.max(1);
        let past_tokens: usize = history.iter().map(|c| c.num_tokens).sum();
        let total_kv = past_tokens + img_tokens;
        let img_bytes = img_tokens * h * 2;

        let img_normed = BufferSlice::whole(&s.img_normed).subslice(0, img_bytes)?;
        let img_qkv = BufferSlice::whole(&s.img_qkv).subslice(0, img_bytes * 3)?;
        let iq = BufferSlice::whole(&s.iq).subslice(0, img_bytes)?;
        let key_out = gpu.alloc_buffer(img_bytes)?;
        let val_out = gpu.alloc_buffer(img_bytes)?;

        self.img
            .mod6
            .compute_into(gpu, batch, img_vec_ready, &s.im, img_frames, h)?;
        self.encode_qkv(
            gpu,
            batch,
            &self.img,
            img_in,
            &s.im,
            img_frames,
            img_normed,
            img_qkv,
            iq,
            BufferSlice::whole(&key_out),
            BufferSlice::whole(&val_out),
            img_tokens,
            tpf,
            Some((q_rope, !is_last_layer, true)),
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
            #[cfg(feature = "cuda")]
            let used_sage = if use_sage_dense {
                gpu.try_sdpa_sage_sparge_d128_cuda(
                    batch,
                    iq,
                    k_all,
                    v_all,
                    attn_out,
                    img_tokens,
                    total_kv,
                    total_kv,
                    past_tokens,
                    tpf,
                    self.heads_num,
                    self.head_dim,
                    1.0,
                )?
            } else {
                false
            };
            #[cfg(not(feature = "cuda"))]
            let used_sage = {
                let _ = use_sage_dense;
                false
            };
            if !used_sage {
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
            }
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
        use_sage_dense: bool,
    ) -> Result<Vec<GpuKvChunk>> {
        let h = self.hidden_size;
        let total_frames: usize = chunk_frame_counts.iter().sum();
        let total_tokens = total_frames * tpf;
        let img_bytes = total_tokens * h * 2;

        let img_normed = BufferSlice::whole(&s.img_normed).subslice(0, img_bytes)?;
        let img_qkv = BufferSlice::whole(&s.img_qkv).subslice(0, img_bytes * 3)?;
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
        self.encode_qkv(
            gpu,
            batch,
            &self.img,
            img_in,
            &s.im,
            total_frames,
            img_normed,
            img_qkv,
            iq,
            ik,
            iv,
            total_tokens,
            tpf,
            Some((full_rope, !is_last_layer, true)),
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

        let mut tok_start = 0usize;
        for &f in chunk_frame_counts {
            let ct = f * tpf;
            let tok_end = tok_start + ct;
            let q_sl = BufferSlice::whole(&s.iq).subslice(tok_start * h * 2, ct * h * 2)?;
            let k_sl = BufferSlice::whole(&s.ik).subslice(0, tok_end * h * 2)?;
            let v_sl = BufferSlice::whole(&s.iv).subslice(0, tok_end * h * 2)?;
            let o_sl =
                BufferSlice::whole(&s.img_attn_out).subslice(tok_start * h * 2, ct * h * 2)?;
            #[cfg(feature = "cuda")]
            let used_sage = if use_sage_dense {
                gpu.try_sdpa_sage_sparge_d128_cuda(
                    batch,
                    q_sl,
                    k_sl,
                    v_sl,
                    o_sl,
                    ct,
                    tok_end,
                    tok_end,
                    tok_start,
                    tpf,
                    self.heads_num,
                    self.head_dim,
                    1.0,
                )?
            } else {
                false
            };
            #[cfg(not(feature = "cuda"))]
            let used_sage = {
                let _ = use_sage_dense;
                false
            };
            if !used_sage {
                gpu.sdpa_bf16(
                    batch,
                    q_sl,
                    k_sl,
                    v_sl,
                    o_sl,
                    ct,
                    tok_end,
                    self.heads_num,
                    self.head_dim,
                )?;
            }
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
        qkv_tmp: BufferSlice<'_>,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        tokens: usize,
        tpf: usize,
        rope: Option<(&RopeGpuBufs, bool, bool)>,
    ) -> Result<()> {
        let h = self.hidden_size;
        let sh_msa = m.slot_slice(0, frames, h)?;
        let sc_msa = m.slot_slice(1, frames, h)?;
        #[cfg(feature = "cuda")]
        let fused_qkv_all = gpu.try_adaln_qkv_split_qknorm_rope_int8_cuda(
            batch,
            x,
            sh_msa,
            sc_msa,
            &sw.qkv,
            BufferSlice::whole(&sw.q_norm),
            BufferSlice::whole(&sw.k_norm),
            rope.map(|(r, aq, ak)| {
                (
                    BufferSlice::whole(&r.cos),
                    BufferSlice::whole(&r.sin),
                    aq,
                    ak,
                )
            }),
            q,
            k,
            v,
            tokens,
            self.heads_num,
            self.head_dim,
            tpf,
            1e-6,
            6 * h,
        )?;
        #[cfg(not(feature = "cuda"))]
        let fused_qkv_all = false;
        if fused_qkv_all {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        let fused_qkv = gpu.try_adaln_linear_int8_w8a8_cuda(
            batch,
            x,
            sh_msa,
            sc_msa,
            &sw.qkv,
            qkv_tmp,
            tokens,
            h,
            tpf,
            1e-6,
            6 * h,
        )?;
        #[cfg(not(feature = "cuda"))]
        let fused_qkv = false;
        if !fused_qkv {
            gpu.adaln_modulate_strided_bf16(
                batch,
                x,
                sh_msa,
                sc_msa,
                normed,
                tokens,
                h,
                tpf,
                1e-6,
                6 * h,
            )?;
            sw.qkv.forward(gpu, batch, normed, qkv_tmp, tokens)?;
        }
        gpu.split_qkv_qk_norm_bf16(
            batch,
            qkv_tmp,
            BufferSlice::whole(&sw.q_norm),
            BufferSlice::whole(&sw.k_norm),
            q,
            k,
            v,
            tokens,
            self.heads_num,
            self.head_dim,
            1e-6,
        )?;
        if let Some((r, apply_q, apply_k)) = rope {
            if apply_q {
                gpu.rope_3d_bf16(
                    batch,
                    q,
                    BufferSlice::whole(&r.cos),
                    BufferSlice::whole(&r.sin),
                    q,
                    tokens,
                    self.heads_num,
                    self.head_dim,
                )?;
            }
            if apply_k {
                gpu.rope_3d_bf16(
                    batch,
                    k,
                    BufferSlice::whole(&r.cos),
                    BufferSlice::whole(&r.sin),
                    k,
                    tokens,
                    self.heads_num,
                    self.head_dim,
                )?;
            }
        }
        Ok(())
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
