//! Dense causal/full FlashAttention SDPA forward and 2-pass backward dispatchers.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{SdpaBwdParams, SdpaFwdParams, SharedTrainOps};

impl<B: Backend> SharedTrainOps<B> {
    /// Encodes Pass A of SDPA backward: computes FP32 `lse`, FP32 `delta = sum(dO * O)`, and
    /// `dq` (`[q_len, n_heads, head_dim]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 512` or `n_heads % kv_heads != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_dq_lse_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        dq: B::View<'_>,
        lse_out: B::View<'_>,
        delta_out: B::View<'_>,
        params: &SdpaBwdParams,
    ) -> Result<()> {
        validate_sdpa_params(params)?;
        if params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        let fa2_dq = if params.head_dim <= 64 {
            self.sdpa_bwd_dq_fa2_d64_bf16.as_ref()
        } else if params.head_dim <= 128 {
            self.sdpa_bwd_dq_fa2_d128_bf16.as_ref()
        } else {
            None
        };
        if let Some(k_fa2) = fa2_dq {
            enc.set_kernel(k_fa2)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, do_in)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, lse_out)?;
            enc.set_buffer(7, delta_out)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    params.n_heads as usize,
                    (params.q_len as usize).div_ceil(64),
                    1,
                ),
                (128, 1, 1),
            );
        }
        if params.q_len >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 512
            && let Some(nax) = &self.sdpa_bwd_dq_lse_nax_bf16
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, do_in)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, lse_out)?;
            enc.set_buffer(7, delta_out)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    (params.head_dim as usize).div_ceil(256),
                    (params.q_len as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        if params.head_dim.is_multiple_of(128)
            && params.head_dim <= 512
            && let Some(vec4) = &self.sdpa_bwd_dq_lse_bf16_vec4
        {
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, do_in)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, lse_out)?;
            enc.set_buffer(7, delta_out)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    1,
                    (params.q_len as usize).div_ceil(4),
                    params.n_heads as usize,
                ),
                (32, 4, 1),
            );
        }
        enc.set_kernel(&self.sdpa_bwd_dq_lse_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, o)?;
        enc.set_buffer(4, do_in)?;
        enc.set_buffer(5, dq)?;
        enc.set_buffer(6, lse_out)?;
        enc.set_buffer(7, delta_out)?;
        enc.set_bytes(8, params)?;
        enc.dispatch_threadgroups(
            (1, params.q_len as usize, params.n_heads as usize),
            (256, 1, 1),
        )
    }

    /// Encodes Pass B of SDPA backward: computes FP32 `dk_f32` and `dv_f32`
    /// (`[kv_len, kv_heads, head_dim]`) with zero atomics and optional `accumulate_kv`.
    ///
    /// Must run after [`Self::sdpa_bwd_dq_lse_bf16`] (with a barrier if in a concurrent batch).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_dkv_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        do_in: B::View<'_>,
        lse_in: B::View<'_>,
        delta_in: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaBwdParams,
    ) -> Result<()> {
        validate_sdpa_params(params)?;
        if params.kv_len == 0 || params.kv_heads == 0 {
            return Ok(());
        }
        let gqa = params.n_heads / params.kv_heads;
        let fa2_dkv_splith = if gqa > 1 && params.q_len >= 256 {
            if params.head_dim <= 64 {
                self.sdpa_bwd_dkv_fa2_d64_splith_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_bwd_dkv_fa2_d128_splith_bf16.as_ref()
            } else {
                None
            }
        } else {
            None
        };
        if let Some(k_splith) = fa2_dkv_splith {
            if params.accumulate_kv == 0 {
                let kv_elems = (params.kv_len as usize)
                    * (params.kv_heads as usize)
                    * (params.head_dim as usize);
                self.zero_u32(enc, B::reborrow(dk_f32), kv_elems)?;
                self.zero_u32(enc, B::reborrow(dv_f32), kv_elems)?;
                enc.encoder_barrier()?;
            }
            enc.set_kernel(k_splith)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    params.n_heads as usize,
                    (params.kv_len as usize).div_ceil(64),
                    1,
                ),
                (128, 1, 1),
            );
        }
        let fa2_dkv = if params.head_dim <= 64 {
            self.sdpa_bwd_dkv_fa2_d64_bf16.as_ref()
        } else if params.head_dim <= 128 {
            self.sdpa_bwd_dkv_fa2_d128_bf16.as_ref()
        } else {
            None
        };
        if let Some(k_fa2) = fa2_dkv {
            enc.set_kernel(k_fa2)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    params.kv_heads as usize,
                    (params.kv_len as usize).div_ceil(64),
                    1,
                ),
                (128, 1, 1),
            );
        }
        if params.q_len >= 16
            && params.kv_len >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 512
            && let Some(nax) = &self.sdpa_bwd_dkv_nax_bf16
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    (params.head_dim as usize).div_ceil(256),
                    (params.kv_len as usize).div_ceil(16),
                    params.kv_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        if params.head_dim.is_multiple_of(128)
            && params.head_dim <= 512
            && let Some(vec4) = &self.sdpa_bwd_dkv_bf16_vec4
        {
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    1,
                    (params.kv_len as usize).div_ceil(4),
                    params.kv_heads as usize,
                ),
                (32, 4, 1),
            );
        }
        enc.set_kernel(&self.sdpa_bwd_dkv_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, do_in)?;
        enc.set_buffer(4, lse_in)?;
        enc.set_buffer(5, delta_in)?;
        enc.set_buffer(6, dk_f32)?;
        enc.set_buffer(7, dv_f32)?;
        enc.set_bytes(8, params)?;
        enc.dispatch_threadgroups(
            (1, params.kv_len as usize, params.kv_heads as usize),
            (256, 1, 1),
        )
    }

    /// Encodes combined SDPA backward (`dQ` + `dK` + `dV`) in ONE single fused 5-GEMM
    /// FlashAttention-2 pass on SM80+ CUDA when precomputed `lse` (`params._pad0 != 0`) and
    /// opaque FP32 `dq_f32_scratch` (`q_len * n_heads * head_dim * 4` bytes; internally laid out
    /// in BHSD `[n_heads, q_len, head_dim]` order for contiguous L2 atomics — callers MUST NOT
    /// read `dq_f32_scratch` directly as BSHD `dQ`) are provided, eliminating the redundant
    /// `Q@K^T` / `dO@V^T` / `exp2f` recomputation of 2-pass backward (`7 -> 5 GEMMs`).
    ///
    /// Automatically falls back to the 2-pass (`sdpa_bwd_dq_lse_bf16` + `encoder_barrier` +
    /// `sdpa_bwd_dkv_bf16`) path on Metal, CPU, SM75, `head_dim > 128`, or when `lse` is not
    /// precomputed.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        dq: B::View<'_>,
        dq_f32_scratch: Option<B::View<'_>>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaBwdParams,
    ) -> Result<()> {
        validate_sdpa_params(params)?;
        if params.q_len == 0 || params.kv_len == 0 || params.n_heads == 0 || params.kv_heads == 0 {
            return Ok(());
        }
        let gqa = params.n_heads / params.kv_heads;
        static NO_SPLITH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static NO_144K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static NO_96K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static FORCE_96K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static FORCE_2PASS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_splith =
            *NO_SPLITH.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_NO_SPLITH").is_some());
        let no_144k = *NO_144K.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_NO_144K").is_some());
        let no_96k = *NO_96K.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_NO_96K").is_some());
        let force_96k =
            *FORCE_96K.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_FORCE_96K").is_some());
        let use_splith = !no_splith && gqa > 1 && params.q_len >= 256;
        let force_2pass =
            *FORCE_2PASS.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_2PASS").is_some());
        const FA2_BWD_144K_SMEM: usize = 147_968;
        const FA2_BWD_96K_SMEM: usize = 98_816;
        let use_144k = !no_144k
            && !force_96k
            && params.head_dim > 64
            && params.head_dim <= 128
            && self.max_dynamic_smem_bytes >= FA2_BWD_144K_SMEM;
        let use_96k = !use_144k
            && !no_96k
            && params.head_dim > 64
            && params.head_dim <= 128
            && self.max_dynamic_smem_bytes >= FA2_BWD_96K_SMEM;
        let (fused_kernel, dynamic_smem_bytes, bk_tile, cta_threads) = if params._pad0 != 0
            && !force_2pass
        {
            match (params.head_dim <= 64, params.head_dim <= 128, use_splith) {
                (true, _, true) => (
                    self.sdpa_bwd_fused_fa2_d64_splith_bf16.as_ref(),
                    0,
                    64_usize,
                    128_usize,
                ),
                (true, _, false) => (
                    self.sdpa_bwd_fused_fa2_d64_bf16.as_ref(),
                    0,
                    64_usize,
                    128_usize,
                ),
                (false, true, true) if use_144k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_144k_splith_bf16.as_ref() {
                        (Some(k), FA2_BWD_144K_SMEM, 128, 256)
                    } else {
                        (
                            self.sdpa_bwd_fused_fa2_d128_splith_bf16.as_ref(),
                            0,
                            64,
                            128,
                        )
                    }
                }
                (false, true, false) if use_144k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_144k_bf16.as_ref() {
                        (Some(k), FA2_BWD_144K_SMEM, 128, 256)
                    } else {
                        (self.sdpa_bwd_fused_fa2_d128_bf16.as_ref(), 0, 64, 128)
                    }
                }
                (false, true, true) if use_96k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_96k_splith_bf16.as_ref() {
                        (Some(k), FA2_BWD_96K_SMEM, 64, 256)
                    } else {
                        (
                            self.sdpa_bwd_fused_fa2_d128_splith_bf16.as_ref(),
                            0,
                            64,
                            128,
                        )
                    }
                }
                (false, true, false) if use_96k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_96k_bf16.as_ref() {
                        (Some(k), FA2_BWD_96K_SMEM, 64, 256)
                    } else {
                        (self.sdpa_bwd_fused_fa2_d128_bf16.as_ref(), 0, 64, 128)
                    }
                }
                (false, true, true) => (
                    self.sdpa_bwd_fused_fa2_d128_splith_bf16.as_ref(),
                    0,
                    64,
                    128,
                ),
                (false, true, false) => (self.sdpa_bwd_fused_fa2_d128_bf16.as_ref(), 0, 64, 128),
                _ => (None, 0, 64, 128),
            }
        } else {
            (None, 0, 64, 128)
        };
        if let (Some(dq_f32), Some(k_delta), Some(k_dq_cast), Some(k_fused)) = (
            dq_f32_scratch,
            self.sdpa_bwd_delta_zero_dq_bf16.as_ref(),
            self.dq_f32_bhsd_to_bf16_bshd_vec4.as_ref(),
            fused_kernel,
        ) {
            let need_zero_kv = use_splith && params.accumulate_kv == 0;
            let fuse_zero_kv = need_zero_kv && params.q_len >= params.kv_len;
            let mut delta_params = *params;
            delta_params._pad1 = u32::from(fuse_zero_kv);
            enc.set_kernel(k_delta)?;
            enc.set_buffer(0, o)?;
            enc.set_buffer(1, B::reborrow(do_in))?;
            enc.set_buffer(2, B::reborrow(delta_buf))?;
            enc.set_buffer(3, B::reborrow(dq_f32))?;
            enc.set_buffer(4, B::reborrow(dk_f32))?;
            enc.set_buffer(5, B::reborrow(dv_f32))?;
            enc.set_bytes(6, &delta_params)?;
            enc.dispatch_threadgroups(
                (
                    1,
                    (params.q_len as usize).div_ceil(4),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            )?;
            if need_zero_kv && !fuse_zero_kv {
                let kv_elems = (params.kv_len as usize)
                    * (params.kv_heads as usize)
                    * (params.head_dim as usize);
                self.zero_u32(enc, B::reborrow(dk_f32), kv_elems)?;
                self.zero_u32(enc, B::reborrow(dv_f32), kv_elems)?;
            }
            enc.encoder_barrier()?;

            enc.set_kernel(k_fused)?;
            if dynamic_smem_bytes > 0 {
                enc.set_dynamic_smem_bytes(dynamic_smem_bytes)?;
            }
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_buf)?;
            enc.set_buffer(5, delta_buf)?;
            enc.set_buffer(6, B::reborrow(dq_f32))?;
            enc.set_buffer(7, dk_f32)?;
            enc.set_buffer(8, dv_f32)?;
            enc.set_bytes(9, params)?;
            let grid_h = if use_splith {
                params.n_heads as usize
            } else {
                params.kv_heads as usize
            };
            enc.dispatch_threadgroups(
                (grid_h, (params.kv_len as usize).div_ceil(bk_tile), 1),
                (cta_threads, 1, 1),
            )?;
            enc.encoder_barrier()?;

            enc.set_kernel(k_dq_cast)?;
            enc.set_buffer(0, dq_f32)?;
            enc.set_buffer(1, dq)?;
            enc.set_bytes(2, params)?;
            return enc.dispatch_threadgroups(
                (
                    1,
                    (params.q_len as usize).div_ceil(4),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }

        self.sdpa_bwd_dq_lse_bf16(
            enc,
            B::reborrow(q),
            B::reborrow(k),
            B::reborrow(v),
            o,
            B::reborrow(do_in),
            dq,
            B::reborrow(lse_buf),
            B::reborrow(delta_buf),
            params,
        )?;
        enc.encoder_barrier()?;
        self.sdpa_bwd_dkv_bf16(
            enc, q, k, v, do_in, lse_buf, delta_buf, dk_f32, dv_f32, params,
        )
    }

    /// Encodes warp-synchronous online-softmax Causal GQA SDPA forward (supports both full
    /// sequence prefill/training `q_pos_offset=0` and single-token KV-cached decode).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 256` or `n_heads % kv_heads != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fwd_causal_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        lse_out: B::View<'_>,
        params: &SdpaFwdParams,
    ) -> Result<()> {
        if params.head_dim == 0 || params.head_dim > 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "sdpa_fwd_causal_bf16",
                reason: format!("requires 1 <= head_dim <= 256, got {}", params.head_dim),
            });
        }
        if params.kv_heads == 0 || !params.n_heads.is_multiple_of(params.kv_heads) {
            return Err(BackendError::InvalidArgs {
                kernel: "sdpa_fwd_causal_bf16",
                reason: format!(
                    "n_heads ({}) must be divisible by kv_heads ({})",
                    params.n_heads, params.kv_heads
                ),
            });
        }
        if params.q_len == 0 || params.kv_len == 0 {
            return Ok(());
        }
        if B::NAME == "Metal" {
            let fa2_metal = if params.q_len < 8 {
                None
            } else if params.head_dim <= 64 {
                self.sdpa_fwd_causal_fa2_d64_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_fwd_causal_fa2_d128_bf16.as_ref()
            } else {
                None
            };
            if let Some(k_fa2) = fa2_metal {
                enc.set_kernel(k_fa2)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, lse_out)?;
                enc.set_bytes(5, params)?;
                return enc.dispatch_threadgroups(
                    (
                        params.n_heads as usize,
                        (params.q_len as usize).div_ceil(64),
                        1,
                    ),
                    (128, 1, 1),
                );
            }
        } else {
            const FA2_FWD_80K_SMEM: usize = 81_920;
            static NO_80K_FWD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let no_80k =
                *NO_80K_FWD.get_or_init(|| std::env::var_os("TENSA_SDPA_FWD_NO_64K").is_some());
            // Require >= 2x 80 KiB SMEM per SM (A100 164 KiB / H100 228 KiB) so the 80 KiB kernel
            // keeps 2 CTAs/SM; 100 KiB SMEM GPUs (Blackwell SM 12.0 / Ada SM 8.9) run the 48 KiB
            // kernel for 2 CTAs/SM occupancy and 2x grid parallelism (`clade:RES-312`).
            let use_80k_fwd = !no_80k
                && params.head_dim > 64
                && params.head_dim <= 128
                && self.max_dynamic_smem_bytes >= 2 * FA2_FWD_80K_SMEM
                && self.sdpa_fwd_causal_fa2_d128_64k_bf16.is_some();
            let fa2_kernel = if params.head_dim <= 64 {
                self.sdpa_fwd_causal_fa2_d64_bf16.as_ref()
            } else if use_80k_fwd {
                self.sdpa_fwd_causal_fa2_d128_64k_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_fwd_causal_fa2_d128_bf16.as_ref()
            } else {
                None
            };
            if let Some(k_fa2) = fa2_kernel {
                let gqa = (params.n_heads / params.kv_heads) as usize;
                let heads_per_cta = if gqa.is_multiple_of(4) {
                    4
                } else if gqa.is_multiple_of(2) {
                    2
                } else {
                    1
                };
                let bq_rows = if use_80k_fwd { 128 } else { 64 };
                let q_toks_per_cta = bq_rows / heads_per_cta;
                enc.set_kernel(k_fa2)?;
                if use_80k_fwd {
                    enc.set_dynamic_smem_bytes(FA2_FWD_80K_SMEM)?;
                }
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, lse_out)?;
                enc.set_bytes(5, params)?;
                return enc.dispatch_threadgroups(
                    (
                        (params.n_heads as usize) / heads_per_cta,
                        (params.q_len as usize).div_ceil(q_toks_per_cta),
                        1,
                    ),
                    (128, 1, 1),
                );
            }
        }
        enc.set_kernel(&self.sdpa_fwd_causal_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_buffer(4, lse_out)?;
        enc.set_bytes(5, params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.q_len as usize, 1),
            (32, 1, 1),
        )
    }
}

fn validate_sdpa_params(p: &SdpaBwdParams) -> Result<()> {
    if p.head_dim == 0 || p.head_dim > 512 {
        return Err(BackendError::InvalidArgs {
            kernel: "sdpa_bwd",
            reason: format!("requires 1 <= head_dim <= 512, got {}", p.head_dim),
        });
    }
    if p.kv_heads == 0 || !p.n_heads.is_multiple_of(p.kv_heads) {
        return Err(BackendError::InvalidArgs {
            kernel: "sdpa_bwd",
            reason: format!(
                "requires n_heads ({}) divisible by kv_heads ({})",
                p.n_heads, p.kv_heads
            ),
        });
    }
    Ok(())
}
