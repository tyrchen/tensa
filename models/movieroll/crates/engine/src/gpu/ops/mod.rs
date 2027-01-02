//! GPU kernel dispatchers and `SafetensorsRepo` BF16 weight upload helpers for `MovieRollGpu`.
#![forbid(unsafe_code)]

use tensa_core::SafetensorsRepo;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{
        ActiveKernel, BufferSlice, GpuLinear, GpuWeightStorage, MovieRollGpu, ScopedBatch,
        SharedBuffer,
    },
};

/// Lazily initializes or grows each `SharedBuffer` field inside a scratch struct.
macro_rules! ensure_scratch {
    ($gpu:expr, $guard:expr, $ty:ident, $name:literal, { $( $field:ident : $bytes:expr ),+ $(,)? }) => {{
        if let Some(s) = $guard.as_mut() {
            $(
                let _req: usize = $bytes;
                if s.$field.byte_len() < _req {
                    s.$field = $gpu.alloc_buffer(_req)?;
                }
            )+
        } else {
            *$guard = Some($ty {
                $( $field: $gpu.alloc_buffer($bytes)?, )+
            });
        }
        $guard
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant(concat!($name, " missing").to_owned()))
    }};
}

mod common;
#[cfg(feature = "cuda")]
mod cuda_sage;
#[cfg(feature = "cuda")]
mod cuda_w8a8;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal;
mod vae;

/// Inline 4-byte scalar kernel parameter (`u32` or `f32`).
#[derive(Clone, Copy)]
pub(super) enum Scalar {
    U(u32),
    F(f32),
}

#[inline]
pub(super) fn to_u32(val: usize, name: &str) -> Result<u32> {
    u32::try_from(val).map_err(|_| MovieRollError::Invariant(format!("{name} overflows u32")))
}

#[inline]
pub(super) fn u32s<const N: usize>(vals: [usize; N], ctx: &str) -> Result<[u32; N]> {
    let mut out = [0u32; N];
    for (dst, v) in out.iter_mut().zip(vals) {
        *dst = u32::try_from(v)
            .map_err(|_| MovieRollError::Invariant(format!("{ctx} dim {v} overflows u32")))?;
    }
    Ok(out)
}

impl MovieRollGpu {
    #[inline]
    pub(super) fn opt_slice<'a>(&'a self, s: Option<BufferSlice<'a>>) -> BufferSlice<'a> {
        s.unwrap_or_else(|| BufferSlice::whole(&self.dummy_buf))
    }

    #[inline]
    pub(super) fn opt_buf<'a>(&'a self, b: Option<&'a SharedBuffer>) -> BufferSlice<'a> {
        BufferSlice::whole(b.unwrap_or(&self.dummy_buf))
    }

    #[inline]
    pub(super) fn dispatch_u32(
        &self,
        batch: &ScopedBatch,
        pipe: &ActiveKernel,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
        bufs: &[BufferSlice<'_>],
        params: &[u32],
    ) {
        batch.set_pipeline(pipe);
        for (i, &s) in bufs.iter().enumerate() {
            batch.set_slice(i, s);
        }
        for (j, v) in params.iter().enumerate() {
            batch.set_bytes(bufs.len() + j, v);
        }
        batch.dispatch_threadgroups(grid, tg);
    }

    #[inline]
    pub(super) fn dispatch_1d(
        &self,
        batch: &ScopedBatch,
        pipe: &ActiveKernel,
        items: usize,
        bufs: &[BufferSlice<'_>],
        params: &[u32],
    ) {
        self.dispatch_u32(
            batch,
            pipe,
            (items.div_ceil(256), 1, 1),
            (256, 1, 1),
            bufs,
            params,
        );
    }

    #[inline]
    pub(super) fn dispatch_rows(
        &self,
        batch: &ScopedBatch,
        pipe: &ActiveKernel,
        rows: usize,
        bufs: &[BufferSlice<'_>],
        params: &[u32],
    ) {
        self.dispatch_u32(batch, pipe, (rows, 1, 1), (256, 1, 1), bufs, params);
    }

    #[inline]
    pub(super) fn dispatch_scalars(
        &self,
        batch: &ScopedBatch,
        pipe: &ActiveKernel,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
        bufs: &[BufferSlice<'_>],
        params: &[Scalar],
    ) {
        batch.set_pipeline(pipe);
        for (i, &s) in bufs.iter().enumerate() {
            batch.set_slice(i, s);
        }
        for (j, s) in params.iter().enumerate() {
            match s {
                Scalar::U(v) => batch.set_bytes(bufs.len() + j, v),
                Scalar::F(v) => batch.set_bytes(bufs.len() + j, v),
            }
        }
        batch.dispatch_threadgroups(grid, tg);
    }

    /// Streams a tensor from `repo` (`BF16`, `F16`, or `F32`) directly into a GPU `BF16` buffer.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] if the tensor is missing or cannot be converted/uploaded.
    pub fn load_bf16_tensor(&self, repo: &SafetensorsRepo, name: &str) -> Result<SharedBuffer> {
        let inner = repo.load_bf16_converting(self.rt.backend(), name)?;
        Ok(SharedBuffer::from_inner(inner))
    }

    /// Streams a dense linear layer (`{prefix}.weight` + optional `{prefix}.bias`) from `repo`
    /// into a BF16 [`GpuLinear`] on device, validating dimensions `[out_features, in_features]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on missing weight, shape mismatch, or GPU allocation failure.
    pub fn load_gpu_linear_from_repo(
        &self,
        repo: &SafetensorsRepo,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        require_bias: bool,
    ) -> Result<GpuLinear> {
        let w_key = format!("{prefix}.weight");
        let meta = repo
            .meta(&w_key)
            .ok_or_else(|| MovieRollError::Weight(format!("missing tensor `{w_key}`")))?;
        let total_elems: usize = meta.shape.iter().product();
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| MovieRollError::Weight(format!("shape overflow for `{w_key}`")))?;
        if total_elems != expected {
            return Err(MovieRollError::Weight(format!(
                "tensor `{w_key}` shape {:?} ({total_elems} elems) != [{out_features}, \
                 {in_features}]",
                meta.shape
            )));
        }
        let w_buf = self.load_bf16_tensor(repo, &w_key)?;
        let b_key = format!("{prefix}.bias");
        let bias = if repo.contains(&b_key) {
            let b_meta = repo
                .meta(&b_key)
                .ok_or_else(|| MovieRollError::Weight(format!("missing bias meta `{b_key}`")))?;
            let b_elems: usize = b_meta.shape.iter().product();
            if b_elems != out_features {
                return Err(MovieRollError::Weight(format!(
                    "bias `{b_key}` shape {:?} ({b_elems} elems) != [{out_features}]",
                    b_meta.shape
                )));
            }
            Some(self.load_bf16_tensor(repo, &b_key)?)
        } else if require_bias {
            return Err(MovieRollError::Weight(format!("missing bias `{b_key}`")));
        } else {
            None
        };
        Ok(GpuLinear {
            out_features,
            in_features,
            storage: GpuWeightStorage::Bf16(w_buf),
            bias,
        })
    }

    /// Borrows or grows one of the two ping-ponged BF16 dequantization scratch buffers (`min_bytes`
    /// minimum), avoiding WAR hazard stalls across back-to-back GEMMs in a single `ScopedBatch`.
    pub(crate) fn with_dequant_scratch<F>(&self, min_bytes: usize, f: F) -> Result<()>
    where
        F: FnOnce(&SharedBuffer) -> Result<()>,
    {
        let slot = self
            .dequant_slot
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            & 1;
        let mut guard = self
            .dequant_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("dequant_scratch mutex poisoned".to_owned()))?;
        if guard[slot]
            .as_ref()
            .is_none_or(|buf| buf.byte_len() < min_bytes)
        {
            guard[slot] = Some(self.alloc_buffer(min_bytes)?);
        }
        let buf = guard[slot]
            .as_ref()
            .ok_or_else(|| MovieRollError::Invariant("dequant_scratch missing".to_owned()))?;
        f(buf)
    }

    /// Shared SpargeAttn protected Top-K K-block selector used by both Metal NAX and CUDA Sage2.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_sparge_select_kblocks(
        &self,
        batch: &ScopedBatch,
        q_mean: &SharedBuffer,
        k_mean: &SharedBuffer,
        active_k_blocks: &SharedBuffer,
        active_k_counts: &SharedBuffer,
        n_qb: usize,
        n_kb: usize,
        max_k: usize,
        img_k_len: usize,
        past_tokens: usize,
        tpf: usize,
        heads_num: usize,
        topk_ratio: f32,
    ) -> Result<()> {
        let target_k = (((n_kb as f32) * topk_ratio).ceil() as usize).clamp(1, n_kb);
        // Floor division ensures any partially-text K-block is marked mandatory.
        let img_k_blocks = (img_k_len / 64).min(n_kb);
        let sink_protect = if past_tokens > 0 && tpf > 0 {
            tpf.div_ceil(64).min(n_kb)
        } else {
            0
        };
        let params = u32s(
            [
                n_qb,
                n_kb,
                max_k,
                target_k,
                img_k_blocks,
                sink_protect,
                past_tokens,
                tpf,
                heads_num,
            ],
            "sparge_select",
        )?;
        self.dispatch_u32(
            batch,
            &self.sparge_select_kblocks,
            (heads_num, n_qb, 1),
            (128, 1, 1),
            &[
                BufferSlice::whole(q_mean),
                BufferSlice::whole(k_mean),
                BufferSlice::whole(active_k_blocks),
                BufferSlice::whole(active_k_counts),
            ],
            &params,
        );
        Ok(())
    }
}
