//! GPU-resident BF16 and rowwise `INT8 W8A8` linear layer executing on Metal / CUDA Tensor Cores
//! (`clade:DES-578` §4).

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, MovieRollGpu, ScopedBatch, SharedBuffer},
};

/// On-device weight representation for a [`GpuLinear`] layer.
#[derive(Debug)]
pub enum GpuWeightStorage {
    /// BF16 row-major `[out_features, in_features]` device buffer.
    Bf16(SharedBuffer),
    /// Rowwise symmetric INT8 weights (`[out_features, in_features]` `i8`) + per-row `f32` scales
    /// (`[out_features]`), keeping `distilled/*-int8` at ~5.70 GiB resident in VRAM.
    Int8Rowwise {
        /// Signed 8-bit weight matrix on device.
        weight_i8: SharedBuffer,
        /// Per-row `f32` scales on device.
        scales_f32: SharedBuffer,
    },
    /// Rowwise FP8 E4M3 weights (`[out_features, in_features]` `u8`) + per-row `f32` scales
    /// (`[out_features]`) for SM89+/SM120 native `cuBLASLt` FP8 Tensor Core GEMMs
    /// (`clade:DES-592`).
    #[cfg(feature = "cuda")]
    Fp8Rowwise {
        /// FP8 E4M3 weight matrix on device (1 byte/param, zero extra VRAM vs INT8).
        weight_fp8: SharedBuffer,
        /// Per-row `f32` scales on device.
        scales_f32: SharedBuffer,
    },
}

/// GPU-resident linear layer (`Y[M, N] = X[M, K] @ W[N, K]^T + bias`).
#[derive(Debug)]
pub struct GpuLinear {
    /// Output dimension `N`.
    pub out_features: usize,
    /// Input dimension `K`.
    pub in_features: usize,
    /// Device weight buffer (`Bf16` or `Int8Rowwise`).
    pub storage: GpuWeightStorage,
    /// Optional BF16 bias of length `out_features`.
    pub bias: Option<SharedBuffer>,
}

impl GpuLinear {
    /// Uploads a dense `f32` weight matrix (and optional bias) as BF16 on `gpu`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on shape mismatch or GPU upload failure.
    pub fn from_f32_as_bf16(
        gpu: &MovieRollGpu,
        out_features: usize,
        in_features: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| MovieRollError::InvalidConfig("GpuLinear shape overflow".to_owned()))?;
        if weight.len() != expected {
            return Err(MovieRollError::InvalidConfig(format!(
                "GpuLinear weight length ({}) != {out_features} * {in_features}",
                weight.len()
            )));
        }
        let w_buf = gpu.buffer_from_f32_as_bf16(weight)?;
        let b_buf = match bias {
            Some(b) => {
                if b.len() != out_features {
                    return Err(MovieRollError::InvalidConfig(format!(
                        "GpuLinear bias length ({}) != {out_features}",
                        b.len()
                    )));
                }
                Some(gpu.buffer_from_f32_as_bf16(b)?)
            }
            None => None,
        };
        Ok(Self {
            out_features,
            in_features,
            storage: GpuWeightStorage::Bf16(w_buf),
            bias: b_buf,
        })
    }

    /// Uploads raw BF16 bytes (`u16` LE) directly into VRAM without `f32` conversion.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on byte length mismatch or GPU upload failure.
    pub fn from_bf16_bytes(
        gpu: &MovieRollGpu,
        out_features: usize,
        in_features: usize,
        weight_bytes: &[u8],
        bias_bytes: Option<&[u8]>,
    ) -> Result<Self> {
        let expected_bytes = out_features
            .checked_mul(in_features)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| MovieRollError::InvalidConfig("GpuLinear shape overflow".to_owned()))?;
        if weight_bytes.len() != expected_bytes {
            return Err(MovieRollError::InvalidConfig(format!(
                "GpuLinear bf16 weight bytes ({}) != {expected_bytes}",
                weight_bytes.len()
            )));
        }
        let w_buf = gpu.buffer_from_slice(weight_bytes)?;
        let b_buf = match bias_bytes {
            Some(b) => {
                if b.len() != out_features * 2 {
                    return Err(MovieRollError::InvalidConfig(format!(
                        "GpuLinear bf16 bias bytes ({}) != {}",
                        b.len(),
                        out_features * 2
                    )));
                }
                Some(gpu.buffer_from_slice(b)?)
            }
            None => None,
        };
        Ok(Self {
            out_features,
            in_features,
            storage: GpuWeightStorage::Bf16(w_buf),
            bias: b_buf,
        })
    }

    /// Uploads a rowwise `INT8` weight matrix (`raw_i8` bytes + `scales_f32` + optional BF16 bias).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on shape mismatch or GPU upload failure.
    pub fn from_int8_rowwise(
        gpu: &MovieRollGpu,
        out_features: usize,
        in_features: usize,
        weight_i8_bytes: &[u8],
        scales_f32: &[f32],
        bias_f32: Option<&[f32]>,
    ) -> Result<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| MovieRollError::InvalidConfig("GpuLinear shape overflow".to_owned()))?;
        if weight_i8_bytes.len() != expected || scales_f32.len() != out_features {
            return Err(MovieRollError::InvalidConfig(format!(
                "GpuLinear int8 mismatch: w={}, scales={}, shape=[{out_features}, {in_features}]",
                weight_i8_bytes.len(),
                scales_f32.len()
            )));
        }
        let b_buf = match bias_f32 {
            Some(b) => {
                if b.len() != out_features {
                    return Err(MovieRollError::InvalidConfig(format!(
                        "GpuLinear int8 bias length ({}) != {out_features}",
                        b.len()
                    )));
                }
                Some(gpu.buffer_from_f32_as_bf16(b)?)
            }
            None => None,
        };
        #[cfg(feature = "cuda")]
        if gpu.supports_cuda_fp8_tensor_cores()
            && std::env::var_os("MOVIEROLL_DISABLE_FP8_DIT").is_none()
            && out_features >= 16
            && in_features >= 16
            && out_features.is_multiple_of(16)
            && in_features.is_multiple_of(16)
            && expected >= 262_144
        {
            const I8_TO_E4M3_GAIN: f32 = tensa_core::F8E4M3_MAX / 127.0;
            const E4M3_TO_I8_INV: f32 = 127.0 / tensa_core::F8E4M3_MAX;
            let w_fp8: Vec<u8> = weight_i8_bytes
                .iter()
                .map(|&b| tensa_core::f32_to_f8e4m3(f32::from(b as i8) * I8_TO_E4M3_GAIN))
                .collect();
            let s_fp8: Vec<f32> = scales_f32.iter().map(|&s| s * E4M3_TO_I8_INV).collect();
            let weight_fp8 = gpu.buffer_from_slice(&w_fp8)?;
            let scales_buf = gpu.buffer_from_slice(&s_fp8)?;
            return Ok(Self {
                out_features,
                in_features,
                storage: GpuWeightStorage::Fp8Rowwise {
                    weight_fp8,
                    scales_f32: scales_buf,
                },
                bias: b_buf,
            });
        }
        let weight_i8 = gpu.buffer_from_slice(weight_i8_bytes)?;
        let scales_buf = gpu.buffer_from_slice(scales_f32)?;
        Ok(Self {
            out_features,
            in_features,
            storage: GpuWeightStorage::Int8Rowwise {
                weight_i8,
                scales_f32: scales_buf,
            },
            bias: b_buf,
        })
    }

    /// Executes `y = x @ W^T + bias` inside `batch` for BF16 `x: [m, in_features]`.
    ///
    /// For [`GpuWeightStorage::Int8Rowwise`], streams rowwise dequantization into `gpu`'s
    /// reusable scratch buffer immediately before invoking `SharedBf16Ops::linear_bf16` Tensor
    /// Cores, keeping resident weight VRAM at 1 byte/param.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dispatch error.
    pub fn forward(
        &self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let bias = self.bias.as_ref();
        match &self.storage {
            GpuWeightStorage::Bf16(w) => {
                gpu.linear_bf16(batch, x, w, bias, y, m, self.in_features, self.out_features)
            }
            GpuWeightStorage::Int8Rowwise {
                weight_i8,
                scales_f32,
            } => {
                #[cfg(all(target_os = "macos", not(feature = "cuda")))]
                {
                    gpu.linear_int8_rowwise_metal(
                        batch,
                        x,
                        weight_i8,
                        scales_f32,
                        bias,
                        y,
                        m,
                        self.in_features,
                        self.out_features,
                    )
                }
                #[cfg(feature = "cuda")]
                {
                    if gpu.try_linear_int8_w8a8_cuda(
                        batch,
                        x,
                        weight_i8,
                        scales_f32,
                        bias,
                        y,
                        m,
                        self.in_features,
                        self.out_features,
                    )? {
                        return Ok(());
                    }
                    let bytes = self.out_features * self.in_features * 2;
                    gpu.with_dequant_scratch(bytes, |scratch| {
                        gpu.dequant_i8_rowwise_bf16(
                            batch,
                            BufferSlice::whole(weight_i8),
                            BufferSlice::whole(scales_f32),
                            BufferSlice::whole(scratch),
                            self.out_features,
                            self.in_features,
                        )?;
                        gpu.linear_bf16(
                            batch,
                            x,
                            scratch,
                            bias,
                            y,
                            m,
                            self.in_features,
                            self.out_features,
                        )
                    })
                }
            }
            #[cfg(feature = "cuda")]
            GpuWeightStorage::Fp8Rowwise {
                weight_fp8,
                scales_f32,
            } => {
                if gpu.try_linear_fp8_w8a8_cuda(
                    batch,
                    x,
                    weight_fp8,
                    scales_f32,
                    bias,
                    y,
                    m,
                    self.in_features,
                    self.out_features,
                )? {
                    return Ok(());
                }
                let bytes = self.out_features * self.in_features * 2;
                gpu.with_dequant_scratch(bytes, |scratch| {
                    gpu.dequant_fp8_rowwise_bf16(
                        batch,
                        BufferSlice::whole(weight_fp8),
                        BufferSlice::whole(scales_f32),
                        BufferSlice::whole(scratch),
                        self.out_features,
                        self.in_features,
                    )?;
                    gpu.linear_bf16(
                        batch,
                        x,
                        scratch,
                        bias,
                        y,
                        m,
                        self.in_features,
                        self.out_features,
                    )
                })
            }
        }
    }

    /// Device VRAM footprint of this layer in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let w = match &self.storage {
            GpuWeightStorage::Bf16(b) => b.byte_len(),
            GpuWeightStorage::Int8Rowwise {
                weight_i8,
                scales_f32,
            } => weight_i8.byte_len() + scales_f32.byte_len(),
            #[cfg(feature = "cuda")]
            GpuWeightStorage::Fp8Rowwise {
                weight_fp8,
                scales_f32,
            } => weight_fp8.byte_len() + scales_f32.byte_len(),
        };
        let b = self.bias.as_ref().map_or(0, SharedBuffer::byte_len);
        w + b
    }
}
