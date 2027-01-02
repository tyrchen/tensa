//! GPU kernel wrappers and [`FishAudioBackend`] trait for `fish-audio-encoder` (`clade:RFC-134`).
//!
//! Works identically on Apple Metal (`tensa-metal`) and NVIDIA CUDA (`tensa-cuda`) via
//! [`tensa_core::Backend`] and [`tensa_qwen4_backend::Qwen4Backend`].

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement, QuantWeight, Result as CoreResult, SafetensorsRepo,
};
use tensa_ops::{
    ActivationDType, AudioInferBiasActParams, AudioInferNormParams, GatherRowsParams,
    SharedAudioInferOps, SharedDenseBf16Ops,
};
use tensa_qwen4_backend::{Qwen4Backend, Qwen4Kernels};

use crate::audio_encoder::{
    error::{FishAudioError, Result},
    params::{
        AudioRopeParams, AudioSdpaParams, Conv2dParams, ConvPackParams, ElemParams, LinearParams,
    },
};

/// Backend extension loading the Fish Audio shader/kernel library on Metal and CUDA.
pub trait FishAudioBackend: Qwen4Backend {
    /// Loads the crate's Fish Audio kernel library on this GPU device.
    ///
    /// # Errors
    ///
    /// Propagates backend library load/compile errors.
    fn load_fish_audio_library(&self) -> CoreResult<Self::Library>;

    /// Loads the shared `tensa-ops` kernel library on this GPU device.
    ///
    /// # Errors
    ///
    /// Propagates backend library load/compile errors.
    fn load_shared_ops_library(&self) -> CoreResult<Self::Library>;
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use tensa_core::Result;
    use tensa_metal::{MetalContext, MetalLibrary};

    use super::FishAudioBackend;

    include!(concat!(env!("OUT_DIR"), "/fish_audio_metallib.rs"));

    impl FishAudioBackend for MetalContext {
        fn load_fish_audio_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&FISH_AUDIO_METALLIB)
        }

        fn load_shared_ops_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&tensa_ops::TENSA_OPS_METALLIB)
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use tensa_core::{CudaSourceBundle, Result};
    use tensa_cuda::{CudaContext, CudaLibrary};
    use tensa_qwen4_backend::qwen4_backend::CUDA_PRELUDE;

    use super::FishAudioBackend;

    /// Embedded Fish Audio CUDA C++ kernel bundle compiled via NVRTC on first load.
    pub const FISH_AUDIO_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "fish_audio_kernels.cu",
        prelude_name: "common.cuh",
        prelude: CUDA_PRELUDE,
        sources: &[("fish_audio.cu", include_str!("../../kernels/fish_audio.cu"))],
    };

    impl FishAudioBackend for CudaContext {
        fn load_fish_audio_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&FISH_AUDIO_CUDA_BUNDLE)
        }

        fn load_shared_ops_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&tensa_ops::TENSA_OPS_CUDA_BUNDLE)
        }
    }
}

/// Linear projection weight supporting both official BF16 checkpoints and MLX affine quantized
/// checkpoints (`4/6/8-bit`).
#[derive(Debug)]
pub enum FishLinear<B: Backend> {
    /// Native BF16 weight `[out_dim, in_dim]` with optional BF16 bias `[out_dim]`.
    Bf16 {
        /// Row-major BF16 weight matrix.
        weight: B::Buffer,
        /// Optional BF16 bias vector.
        bias: Option<B::Buffer>,
        /// Output dimension `N`.
        out_dim: u32,
        /// Input dimension `K`.
        in_dim: u32,
    },
    /// MLX affine-quantized weight (`3/4/6/8-bit`) with optional BF16 bias `[out_dim]`.
    Quant {
        /// Affine quantized weight buffers.
        weight: QuantWeight<B>,
        /// Optional BF16 bias vector.
        bias: Option<B::Buffer>,
    },
}

impl<B: Backend> FishLinear<B> {
    /// Loads a linear projection from `repo` at `prefix` (`{prefix}.weight` + optional
    /// `{prefix}.scales`/`{prefix}.biases` + optional `{prefix}.bias`).
    ///
    /// Automatically detects MLX affine-quantized tensors vs native BF16/F32 tensors.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::Weight`] if required tensors are missing or dimensions mismatch.
    pub fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        prefix: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        let bias_key = format!("{prefix}.bias");

        let bias = if repo.contains(&bias_key) {
            Some(load_bf16_tensor(dev, repo, &bias_key)?)
        } else {
            None
        };

        if repo.contains(&s_key) {
            let w_meta = repo.meta(&w_key).ok_or_else(|| FishAudioError::Weight {
                name: w_key.clone(),
                reason: "missing quantized weight tensor".to_owned(),
            })?;
            let s_meta = repo.meta(&s_key).ok_or_else(|| FishAudioError::Weight {
                name: s_key.clone(),
                reason: "missing scales tensor".to_owned(),
            })?;
            if w_meta.shape.len() != 2 || s_meta.shape.len() != 2 {
                return Err(FishAudioError::Weight {
                    name: w_key,
                    reason: format!("expected 2D quantized weight, got {:?}", w_meta.shape),
                });
            }
            let out_dim = w_meta.shape[0];
            let packed_cols = w_meta.shape[1];
            let num_groups = s_meta.shape[1];
            if out_dim != expected_out || num_groups == 0 || !expected_in.is_multiple_of(num_groups)
            {
                return Err(FishAudioError::Weight {
                    name: w_key,
                    reason: format!(
                        "shape mismatch: out_dim={out_dim} (expected {expected_out}), \
                         num_groups={num_groups}, expected_in={expected_in}"
                    ),
                });
            }
            let group_size = expected_in / num_groups;
            let bits = (packed_cols * 32) / expected_in;
            let (_, w_q) = repo.load_buffer(dev, &w_key)?;
            let scales = load_bf16_tensor(dev, repo, &s_key)?;
            let biases = load_bf16_tensor(dev, repo, &b_key)?;
            Ok(Self::Quant {
                weight: QuantWeight {
                    w_q,
                    scales,
                    biases,
                    out_dim: out_dim as u32,
                    in_dim: expected_in as u32,
                    bits: bits as u32,
                    group_size: group_size as u32,
                },
                bias,
            })
        } else {
            let meta = repo.meta(&w_key).ok_or_else(|| FishAudioError::Weight {
                name: w_key.clone(),
                reason: "missing BF16/F32 weight tensor".to_owned(),
            })?;
            if meta.shape != [expected_out, expected_in] {
                return Err(FishAudioError::Weight {
                    name: w_key,
                    reason: format!(
                        "shape mismatch: got {:?}, expected [{expected_out}, {expected_in}]",
                        meta.shape
                    ),
                });
            }
            let weight = load_bf16_tensor(dev, repo, &w_key)?;
            Ok(Self::Bf16 {
                weight,
                bias,
                out_dim: expected_out as u32,
                in_dim: expected_in as u32,
            })
        }
    }

    /// Loads and vertically concatenates multiple linear projections sharing the same `in_dim`
    /// (e.g., fusing `[in_proj_qkv, in_proj_z, in_proj_b, in_proj_a]` or `[q_proj, k_proj,
    /// v_proj]`).
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::Weight`] if any projection is missing or formats are mixed.
    pub fn load_fused_concat(
        dev: &B,
        repo: &SafetensorsRepo,
        prefixes: &[(&str, usize)],
        expected_in: usize,
    ) -> Result<Self> {
        if prefixes.is_empty() {
            return Err(FishAudioError::InvalidArg {
                field: "prefixes",
                reason: "load_fused_concat requires at least one projection".to_owned(),
            });
        }
        let first_scales = format!("{}.scales", prefixes[0].0);
        let is_quant = repo.contains(&first_scales);
        let total_out: usize = prefixes.iter().map(|(_, n)| *n).sum();

        if is_quant {
            let mut weights = Vec::with_capacity(prefixes.len());
            for &(pfx, out_n) in prefixes {
                match Self::load(dev, repo, pfx, out_n, expected_in)? {
                    Self::Quant { weight, bias: None } => weights.push(weight),
                    _ => {
                        return Err(FishAudioError::Weight {
                            name: pfx.to_owned(),
                            reason: "mixed quantized/BF16 or biased projections in fused concat"
                                .to_owned(),
                        });
                    }
                }
            }
            let refs: Vec<&QuantWeight<B>> = weights.iter().collect();
            let merged = QuantWeight::concat_rows(dev, &refs)?;
            Ok(Self::Quant {
                weight: merged,
                bias: None,
            })
        } else {
            let mut w_names = Vec::with_capacity(prefixes.len());
            for &(pfx, out_n) in prefixes {
                let w_key = format!("{pfx}.weight");
                let meta = repo.meta(&w_key).ok_or_else(|| FishAudioError::Weight {
                    name: w_key.clone(),
                    reason: "missing weight tensor".to_owned(),
                })?;
                if meta.shape != [out_n, expected_in] {
                    return Err(FishAudioError::Weight {
                        name: w_key,
                        reason: format!(
                            "shape mismatch: got {:?}, expected [{out_n}, {expected_in}]",
                            meta.shape
                        ),
                    });
                }
                w_names.push(w_key);
            }
            let merged = load_concat_bf16_tensors(dev, repo, &w_names)?;
            Ok(Self::Bf16 {
                weight: merged,
                bias: None,
                out_dim: total_out as u32,
                in_dim: expected_in as u32,
            })
        }
    }

    /// Output dimension `N`.
    #[must_use]
    pub const fn out_dim(&self) -> u32 {
        match self {
            Self::Bf16 { out_dim, .. } => *out_dim,
            Self::Quant { weight, .. } => weight.out_dim,
        }
    }

    /// Input dimension `K`.
    #[must_use]
    pub const fn in_dim(&self) -> u32 {
        match self {
            Self::Bf16 { in_dim, .. } => *in_dim,
            Self::Quant { weight, .. } => weight.in_dim,
        }
    }

    /// Approximate GPU memory footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                weight.len_bytes() + bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            }
            Self::Quant { weight, bias } => {
                weight.w_q.len_bytes()
                    + weight.scales.len_bytes()
                    + weight.biases.len_bytes()
                    + bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            }
        }
    }

    /// Appends all GPU weight buffers owned by this projection for `Backend::wire_buffers`.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                out.push(weight);
                if let Some(b) = bias {
                    out.push(b);
                }
            }
            Self::Quant { weight, bias } => {
                out.push(&weight.w_q);
                out.push(&weight.scales);
                out.push(&weight.biases);
                if let Some(b) = bias {
                    out.push(b);
                }
            }
        }
    }
}

/// Loads any BF16 or F32 safetensors tensor into a GPU BF16 buffer (converting F32 -> BF16 on host
/// if needed).
///
/// # Errors
///
/// Returns [`FishAudioError::Weight`] if missing or unsupported dtype.
pub fn load_bf16_tensor<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<B::Buffer> {
    let meta = repo.meta(name).ok_or_else(|| FishAudioError::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    match meta.dtype {
        StDtype::BF16 => Ok(repo.load_buffer(dev, name)?.1),
        StDtype::F32 => {
            let (_, raw) = repo.read_vec(name)?;
            let out: Vec<u16> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| bf16::from_f32(f32::from_le_bytes(b)).to_bits())
                .collect();
            Ok(dev.buffer_from_slice(&out)?)
        }
        other => Err(FishAudioError::Weight {
            name: name.to_owned(),
            reason: format!("expected BF16 or F32 tensor, got {other:?}"),
        }),
    }
}

/// Concatenates multiple BF16 or F32 tensors along axis 0 into one contiguous GPU BF16 buffer.
fn load_concat_bf16_tensors<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[String],
) -> Result<B::Buffer> {
    let all_bf16 = names
        .iter()
        .all(|n| repo.meta(n).is_some_and(|m| m.dtype == StDtype::BF16));
    if all_bf16 {
        return Ok(repo.load_concat_parallel(dev, names)?);
    }
    let mut out = Vec::new();
    for name in names {
        let (meta, raw) = repo.read_vec(name)?;
        match meta.dtype {
            StDtype::BF16 => {
                for &chunk in raw.as_chunks::<2>().0 {
                    out.push(u16::from_le_bytes(chunk));
                }
            }
            StDtype::F32 => {
                for &chunk in raw.as_chunks::<4>().0 {
                    out.push(bf16::from_f32(f32::from_le_bytes(chunk)).to_bits());
                }
            }
            other => {
                return Err(FishAudioError::Weight {
                    name: name.clone(),
                    reason: format!("expected BF16 or F32 tensor, got {other:?}"),
                });
            }
        }
    }
    Ok(dev.buffer_from_slice(&out)?)
}

/// Maximum feature width supported by the zero-bias buffer when `apply_gelu` runs without bias.
const ZERO_BIAS_BF16_ELEMS: usize = 32_768;

/// Compiled GPU kernel handles for `fish-audio-encoder` and shared BF16 ops.
#[derive(Debug)]
pub struct FishAudioKernels<B: Backend> {
    _library: B::Library,
    _shared_ops_library: B::Library,
    dense_ops: SharedDenseBf16Ops<B>,
    audio_ops: SharedAudioInferOps<B>,
    paged_gather_rows_bf16: B::Kernel,
    conv2d_3x3_s2_gelu_bf16: B::Kernel,
    im2col_3x3_s2_bf16: B::Kernel,
    col2chw_bf16: B::Kernel,
    conv2d_permute_pack_bf16: B::Kernel,
    bf16_gemm_m16n16_splitk_tc: Option<B::Kernel>,
    audio_rope_interleaved_bf16: B::Kernel,
    audio_window_sdpa_bf16: B::Kernel,
    splice_rows_bf16: B::Kernel,
    /// Shared zeroed BF16 buffer bound when bias is absent on fused bias+GELU ops.
    zero_bias: B::Buffer,
}

impl<B: FishAudioBackend> FishAudioKernels<B> {
    /// Loads and caches all Fish Audio GPU kernels on `dev`.
    ///
    /// # Errors
    ///
    /// Propagates shader compilation or pipeline lookup errors.
    pub fn load(dev: &B) -> CoreResult<Self> {
        let lib = dev.load_fish_audio_library()?;
        let shared_lib = dev.load_shared_ops_library()?;
        let dense_ops = SharedDenseBf16Ops::from_library(dev, &shared_lib)?;
        let audio_ops = SharedAudioInferOps::from_library(&shared_lib, ActivationDType::Bf16)?;
        let paged_gather_rows_bf16 = shared_lib.kernel("paged_gather_rows_bf16")?;
        let zero_bias = dev.alloc_zeroed_buffer(ZERO_BIAS_BF16_ELEMS * 2, Placement::Device)?;
        Ok(Self {
            dense_ops,
            audio_ops,
            paged_gather_rows_bf16,
            conv2d_3x3_s2_gelu_bf16: lib.kernel("conv2d_3x3_s2_gelu_bf16")?,
            im2col_3x3_s2_bf16: lib.kernel("im2col_3x3_s2_bf16")?,
            col2chw_bf16: lib.kernel("col2chw_bf16")?,
            conv2d_permute_pack_bf16: lib.kernel("conv2d_permute_pack_bf16")?,
            bf16_gemm_m16n16_splitk_tc: lib.kernel("bf16_gemm_m16n16_splitk_tc").ok(),
            audio_rope_interleaved_bf16: lib.kernel("audio_rope_interleaved_bf16")?,
            audio_window_sdpa_bf16: lib.kernel("audio_window_sdpa_bf16")?,
            splice_rows_bf16: lib.kernel("splice_rows_bf16")?,
            _library: lib,
            _shared_ops_library: shared_lib,
            zero_bias,
        })
    }

    /// Encodes 3×3 stride-2 pad-1 Conv2d + bias + exact GELU.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn conv2d_3x3_s2_gelu(
        &self,
        batch: &mut B::Batch,
        input: B::View<'_>,
        weight: B::View<'_>,
        bias: B::View<'_>,
        output: B::View<'_>,
        params: Conv2dParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.conv2d_3x3_s2_gelu_bf16)?;
        batch.set_buffer(0, input)?;
        batch.set_buffer(1, weight)?;
        batch.set_buffer(2, bias)?;
        batch.set_buffer(3, output)?;
        batch.set_bytes(4, &params)?;
        let grid_z = (params.batch as usize)
            .checked_mul(params.c_out as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "conv2d_3x3_s2_gelu_bf16",
                reason: "batch * c_out overflow".to_owned(),
            })?;
        batch.dispatch_threads(
            (params.w_out as usize, params.h_out as usize, grid_z),
            (8, 8, 1),
        )
    }

    /// Encodes `im2col_3x3_s2_bf16` (`[B, C_in, H_in, W_in]` -> `[B * H_out * W_out, C_in * 9]`).
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn im2col_3x3_s2(
        &self,
        batch: &mut B::Batch,
        input: B::View<'_>,
        col: B::View<'_>,
        params: Conv2dParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.im2col_3x3_s2_bf16)?;
        batch.set_buffer(0, input)?;
        batch.set_buffer(1, col)?;
        batch.set_bytes(2, &params)?;
        let k_dim = (params.c_in as usize) * 9;
        let hw_out = (params.h_out as usize) * (params.w_out as usize);
        batch.dispatch_threads((k_dim, hw_out, params.batch as usize), (64, 1, 1))
    }

    /// Encodes `col2chw_bf16` (`[B * H_out * W_out, C_out]` -> `[B, C_out, H_out, W_out]`).
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn col2chw(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        params: Conv2dParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.col2chw_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let hw_out = (params.h_out as usize) * (params.w_out as usize);
        batch.dispatch_threads(
            (hw_out, params.c_out as usize, params.batch as usize),
            (64, 1, 1),
        )
    }

    /// Encodes Conv2d `[B_blk, C, F, T_pad]` -> packed `[TotalFrames, C * F]` layout conversion.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn conv2d_permute_pack(
        &self,
        batch: &mut B::Batch,
        input: B::View<'_>,
        block_out_lens: B::View<'_>,
        block_out_offs: B::View<'_>,
        output: B::View<'_>,
        params: ConvPackParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.conv2d_permute_pack_bf16)?;
        batch.set_buffer(0, input)?;
        batch.set_buffer(1, block_out_lens)?;
        batch.set_buffer(2, block_out_offs)?;
        batch.set_buffer(3, output)?;
        batch.set_bytes(4, &params)?;
        let feat_dim = (params.channels as usize) * (params.freq_dim as usize);
        batch.dispatch_threads(
            (
                feat_dim,
                params.t_padded as usize,
                params.num_blocks as usize,
            ),
            (64, 1, 1),
        )
    }

    /// Encodes a linear projection (`BF16` or MLX affine quantized) with optional bias and GELU.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        qwen_kernels: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        linear: &FishLinear<B>,
        out: B::View<'_>,
        m: u32,
        apply_gelu: bool,
    ) -> CoreResult<()> {
        match linear {
            FishLinear::Bf16 {
                weight,
                bias,
                out_dim,
                in_dim,
            } => {
                let (bias_view, has_bias) = match bias {
                    Some(b) => (b.view(), 1_u32),
                    None => (self.zero_bias.view(), 0_u32),
                };
                self.bf16_linear_raw(
                    batch,
                    x,
                    weight.view(),
                    bias_view,
                    out,
                    LinearParams {
                        m,
                        n: *out_dim,
                        k: *in_dim,
                        has_bias,
                        apply_gelu: u32::from(apply_gelu),
                    },
                )
            }
            FishLinear::Quant { weight, bias } => {
                qwen_kernels.qmv_or_qmm(batch, x, weight.as_view(), out, m)?;
                if let Some(b) = bias {
                    batch.barrier()?;
                    self.bias_gelu(batch, out, b.view(), m, weight.out_dim, apply_gelu)?;
                } else if apply_gelu {
                    batch.barrier()?;
                    self.bias_gelu(batch, out, self.zero_bias.view(), m, weight.out_dim, true)?;
                }
                Ok(())
            }
        }
    }

    /// Encodes a raw BF16 matrix multiply `out[m, n] = x[m, k] @ w[n, k]^T (+ bias)` with optional
    /// GELU.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn bf16_linear_raw(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        out: B::View<'_>,
        params: LinearParams,
    ) -> CoreResult<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        if params.m <= 64
            && params.m >= 2
            && params.n >= 32
            && params.k >= 32
            && let Some(tc) = &self.bf16_gemm_m16n16_splitk_tc
        {
            batch.set_kernel(tc)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, bias)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            let tg_x = (params.n as usize).div_ceil(16);
            let tg_y = (params.m as usize).div_ceil(16);
            return batch.dispatch_threadgroups((tg_x, tg_y, 1), (128, 1, 1));
        }
        let apply_gelu = params.apply_gelu != 0;
        let linear_bias = if !apply_gelu && params.has_bias != 0 {
            Some(bias)
        } else {
            None
        };
        self.dense_ops.linear_bf16(
            batch,
            x,
            w,
            linear_bias,
            out,
            params.m as usize,
            params.k as usize,
            params.n as usize,
            true,
        )?;
        if apply_gelu {
            batch.barrier()?;
            if params.has_bias != 0 {
                self.bias_gelu(batch, out, bias, params.m, params.n, true)?;
            } else {
                if (params.n as usize) > ZERO_BIAS_BF16_ELEMS {
                    return Err(BackendError::InvalidArgs {
                        kernel: "FishAudioKernels::bf16_linear_raw",
                        reason: format!(
                            "n={} exceeds zero_bias capacity {ZERO_BIAS_BF16_ELEMS}",
                            params.n
                        ),
                    });
                }
                self.bias_gelu(batch, out, self.zero_bias.view(), params.m, params.n, true)?;
            }
        }
        Ok(())
    }

    /// Encodes standard LayerNorm (`eps = 1e-5`) via `tensa-ops` `audio_infer_layer_norm_bf16`.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> CoreResult<()> {
        self.audio_ops
            .layer_norm(batch, x, w, b, out, AudioInferNormParams { m: s, d, eps })
    }

    /// Encodes in-place interleaved complex RoPE on `q` and `k`.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn audio_rope_interleaved(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        pos_ids: B::View<'_>,
        params: AudioRopeParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.audio_rope_interleaved_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, pos_ids)?;
        batch.set_bytes(3, &params)?;
        let half_d = (params.head_dim as usize) / 2;
        batch.dispatch_threads(
            (half_d, params.num_heads as usize, params.s as usize),
            (half_d.min(32), 1, 1),
        )
    }

    /// Encodes per-segment sliding-window multi-head SDPA.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn audio_window_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        seg_bounds: B::View<'_>,
        out: B::View<'_>,
        params: AudioSdpaParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.audio_window_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, seg_bounds)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups(
            (1, params.num_heads as usize, params.s as usize),
            (32, 1, 1),
        )
    }

    /// Encodes in-place bias add with optional exact GELU via `tensa-ops`
    /// `audio_infer_add_bias_act_bf16`.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn bias_gelu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        bias: B::View<'_>,
        s: u32,
        d: u32,
        apply_gelu: bool,
    ) -> CoreResult<()> {
        self.audio_ops.add_bias_act(
            batch,
            x,
            bias,
            self.zero_bias.view(),
            AudioInferBiasActParams {
                m: s,
                n: d,
                mode: u32::from(apply_gelu),
            },
        )
    }

    /// Encodes in-place `dst += src` over `[s, d]` BF16 tensors via `tensa-ops` `add_scaled_bf16`.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn residual_add(
        &self,
        batch: &mut B::Batch,
        dst: B::View<'_>,
        src: B::View<'_>,
        s: u32,
        d: u32,
    ) -> CoreResult<()> {
        let count =
            (s as usize)
                .checked_mul(d as usize)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "FishAudioKernels::residual_add",
                    reason: "s * d overflow".to_owned(),
                })?;
        self.dense_ops
            .add_scaled_bf16(batch, dst, src, dst, 1.0, count)
    }

    /// Gathers `row_ids[0..s]` from `table[*, d]` into `out[s, d]` via `tensa-ops`
    /// `paged_gather_rows_bf16`.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    pub fn gather_rows(
        &self,
        batch: &mut B::Batch,
        table: B::View<'_>,
        row_ids: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
    ) -> CoreResult<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let row_bytes = (d as usize)
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "FishAudioKernels::gather_rows",
                reason: "row byte length overflow".to_owned(),
            })?;
        let total_rows = u32::try_from(table.len_bytes() / row_bytes).map_err(|_| {
            BackendError::InvalidArgs {
                kernel: "FishAudioKernels::gather_rows",
                reason: "total_rows overflows u32".to_owned(),
            }
        })?;
        let params = GatherRowsParams {
            total_rows,
            out_rows: s,
            cols: d,
            _pad: 0,
        };
        batch.set_kernel(&self.paged_gather_rows_bf16)?;
        batch.set_buffer(0, table)?;
        batch.set_buffer(1, row_ids)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((d as usize, s as usize, 1), ((d as usize).min(64), 1, 1))
    }

    /// Splices `src[src_rows[i], :]` into `dst[dst_rows[i], :]` for `i in 0..count`.
    ///
    /// # Errors
    ///
    /// Propagates kernel encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn splice_rows(
        &self,
        batch: &mut B::Batch,
        dst: B::View<'_>,
        src: B::View<'_>,
        dst_rows: B::View<'_>,
        src_rows: B::View<'_>,
        count: u32,
        d: u32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            s: count,
            d,
            apply_gelu: 0,
        };
        batch.set_kernel(&self.splice_rows_bf16)?;
        batch.set_buffer(0, dst)?;
        batch.set_buffer(1, src)?;
        batch.set_buffer(2, dst_rows)?;
        batch.set_buffer(3, src_rows)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((d as usize, count as usize, 1), (64, 1, 1))
    }
}
